import argparse
import json
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
from mlx_lm import load

from chained_head_model import (
    ChainedEagleHydraHead,
    PrunedLMHead,
    build_frspec_vocab,
    install_layer_taps,
    forward_with_taps,
    project_lm_head,
    make_compiled_drafter,
    generate_baseline_greedy,
    generate_chained_spec_greedy,
)


def clear_mlx_cache():
    fn = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
    if fn is not None:
        fn()


def extract_multilayer_dataset(target, tap_ctx, tap_indices, records: list[dict], k: int):
    """Caches [early, mid, final] hidden states once per sequence without duplicating future targets."""
    he_list, hm_list, hf_list, tok_list = [], [], [], []
    valid_anchors = []
    offset = 0
    t0 = time.perf_counter()

    for idx, rec in enumerate(records):
        prompt_ids = rec["prompt_ids"]
        gen_ids = rec["gen_ids"]
        p_len = len(prompt_ids)
        g_len = len(gen_ids)
        if g_len <= k:
            continue

        full_ids = prompt_ids + gen_ids
        x = mx.array([full_ids[:-1]], dtype=mx.int32)
        h_e, h_m, h_f = forward_with_taps(target, x, tap_ctx, tap_indices, cache=None)

        s0 = p_len - 1
        s1 = s0 + g_len
        he_s = h_e[0, s0:s1]
        hm_s = h_m[0, s0:s1]
        hf_s = h_f[0, s0:s1]
        mx.eval(he_s, hm_s, hf_s)

        if idx == 0:
            preds0 = mx.argmax(project_lm_head(target, hf_s), axis=-1).tolist()
            matches = sum(a == b for a, b in zip(preds0, gen_ids))
            print(f"Alignment sanity check (sample 0): {matches}/{g_len} anchor tokens match ({matches/g_len*100:.1f}%)")

        he_list.append(he_s)
        hm_list.append(hm_s)
        hf_list.append(hf_s)
        tok_list.append(np.array(gen_ids, dtype=np.int32))
        valid_anchors.append(np.arange(offset, offset + g_len - k, dtype=np.int32))
        offset += g_len

        if (idx + 1) % 75 == 0 or idx == len(records) - 1:
            print(f"  Extracted {idx+1}/{len(records)} sequences ({time.perf_counter() - t0:.1f}s)")
            clear_mlx_cache()

    H_e = mx.concatenate(he_list, axis=0)
    H_m = mx.concatenate(hm_list, axis=0)
    H_f = mx.concatenate(hf_list, axis=0)
    Toks = np.concatenate(tok_list, axis=0)
    Anchors = np.concatenate(valid_anchors, axis=0)
    mx.eval(H_e, H_m, H_f)
    return H_e, H_m, H_f, Toks, Anchors


def evaluate_rollout(
    head: ChainedEagleHydraHead,
    target,
    pruned_lm: PrunedLMHead,
    H_e,
    H_m,
    H_f,
    Toks: np.ndarray,
    Anchors: np.ndarray,
    act_dtype,
    k: int,
    batch_size: int = 256,
):
    """Evaluates true unforced autoregressive rollout accuracy & expected greedy Tau."""
    head.eval()
    n = len(Anchors)
    head_correct = np.zeros(k, dtype=np.int64)
    total_tau_sum = 0.0
    total_count = 0

    for start in range(0, n, batch_size):
        anc_np = Anchors[start : start + batch_size]
        anc_mx = mx.array(anc_np, dtype=mx.int32)

        h_e = H_e[anc_mx].astype(mx.float32)
        h_m = H_m[anc_mx].astype(mx.float32)
        h_f = H_f[anc_mx].astype(mx.float32)

        s_cur = head.init_state(h_e, h_m, h_f)
        h_cur = h_f
        tok_mx = mx.array(Toks[anc_np], dtype=mx.int32)

        preds_cols = []
        for j in range(k):
            e_tok = target.model.embed_tokens(tok_mx).astype(mx.float32)
            h_cur, s_cur = head.step(h_cur, s_cur, e_tok, j)
            sub_logits = pruned_lm(h_cur.astype(act_dtype))
            tok_mx = pruned_lm.vocab_ids[mx.argmax(sub_logits, axis=-1)]
            preds_cols.append(tok_mx)

        preds = mx.stack(preds_cols, axis=-1)
        mx.eval(preds)

        gt = np.stack([Toks[anc_np + 1 + j] for j in range(k)], axis=-1)
        match = np.array(preds.tolist(), dtype=np.int32) == gt
        head_correct += match.sum(axis=0)
        cum_match = np.cumprod(match, axis=1)
        total_tau_sum += (1.0 + cum_match.sum(axis=1)).sum()
        total_count += len(anc_np)

    accs = (head_correct / max(total_count, 1)) * 100.0
    val_tau = total_tau_sum / max(total_count, 1)
    return accs, val_tau


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/Users/kiyo/transformers/distill_qwen3_4b.jsonl")
    parser.add_argument("--out", default="/Users/kiyo/transformers/chained_head_k7.safetensors")
    parser.add_argument("--vocab-out", default="/Users/kiyo/transformers/frspec_vocab_16k.npy")
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--state-dim", type=int, default=1024)
    parser.add_argument("--vocab-k", type=int, default=16384)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    with open(args.data, "r") as f:
        records = [json.loads(line) for line in f if line.strip()]

    n_val_seq = max(15, len(records) // 10)
    train_recs = records[:-n_val_seq]
    val_recs = records[-n_val_seq:]
    print(f"Loaded {len(records)} sequences -> {len(train_recs)} train / {len(val_recs)} val")

    print("Loading frozen Qwen3-4B-4bit...")
    target, tokenizer = load("mlx-community/Qwen3-4B-4bit")
    hidden_size = target.args.hidden_size
    vocab_size = target.args.vocab_size

    # Fix 1: Build FR-Spec 16K vocab strictly from train_recs (zero val leakage)
    vocab_ids_np = build_frspec_vocab(train_recs, vocab_size, keep_k=args.vocab_k)
    np.save(args.vocab_out, vocab_ids_np)
    vocab_ids_mx = mx.array(vocab_ids_np, dtype=mx.int32)
    pruned_lm = PrunedLMHead(target, vocab_ids_mx)

    full_to_sub = np.full(vocab_size, -1, dtype=np.int32)
    full_to_sub[vocab_ids_np] = np.arange(args.vocab_k, dtype=np.int32)

    tap_ctx, tap_indices = install_layer_taps(target)
    print(f"Installed multi-layer taps at layers {tap_indices} + final norm | FR-Spec vocab: {args.vocab_k:,} (train-only)")

    print("\nStep 1/3: Caching multi-layer hidden states once in RAM...")
    He_tr, Hm_tr, Hf_tr, Tok_tr, Anc_tr = extract_multilayer_dataset(target, tap_ctx, tap_indices, train_recs, args.k)
    He_va, Hm_va, Hf_va, Tok_va, Anc_va = extract_multilayer_dataset(target, tap_ctx, tap_indices, val_recs, args.k)
    act_dtype = Hf_tr.dtype

    SubTok_tr = full_to_sub[Tok_tr]
    SubTok_va = full_to_sub[Tok_va]
    tr_cov = (SubTok_tr >= 0).mean() * 100.0
    va_cov = (SubTok_va >= 0).mean() * 100.0
    ram_gb = (He_tr.nbytes + Hm_tr.nbytes + Hf_tr.nbytes + He_va.nbytes + Hm_va.nbytes + Hf_va.nbytes) / (1024 ** 3)
    print(
        f"Cached {len(Anc_tr):,} train + {len(Anc_va):,} val anchors ({ram_gb:.2f} GB in {act_dtype}) | "
        f"16K coverage: train={tr_cov:.2f}%, val={va_cov:.2f}%"
    )

    mx.random.seed(42)
    head = ChainedEagleHydraHead(
        hidden_size=hidden_size,
        state_dim=args.state_dim,
        max_steps=args.k,
        dropout=0.05,
    )
    n_params = sum(v.size for _, v in nn.utils.tree_flatten(head.parameters()))
    print(f"\nStep 2/3: Training ChainedEagleHydraHead ({n_params/1e6:.2f}M params, K={args.k}, KL+CE+Feat)")

    step_weights = [0.85 ** j for j in range(args.k)]
    weight_sum = sum(step_weights)

    n_train = len(Anc_tr)
    steps_per_epoch = (n_train + args.batch_size - 1) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    lr_schedule = optim.cosine_decay(args.lr, total_steps, end=5e-5)
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=0.05)

    def loss_fn(model, h_e, h_m, h_f, gt_toks, gt_sub, tgt_hf_steps, self_masks):
        s_cur = model.init_state(h_e, h_m, h_f)
        h_cur = h_f
        tok_in = gt_toks[:, 0]

        total_kl = mx.array(0.0, dtype=mx.float32)
        total_ce = mx.array(0.0, dtype=mx.float32)
        total_feat = mx.array(0.0, dtype=mx.float32)

        for j in range(args.k):
            e_tok = target.model.embed_tokens(tok_in).astype(mx.float32)
            h_cur, s_cur = model.step(h_cur, s_cur, e_tok, j)

            sub_logits = pruned_lm(h_cur.astype(act_dtype)).astype(mx.float32)
            tgt_h = tgt_hf_steps[j]

            # 1. Free Soft-Target KL-Divergence Distillation (EAGLE-3)
            tgt_logits = mx.stop_gradient(pruned_lm(tgt_h.astype(act_dtype)).astype(mx.float32))
            tgt_log_p = nn.log_softmax(tgt_logits, axis=-1)
            tgt_p = mx.exp(tgt_log_p)
            pred_log_p = nn.log_softmax(sub_logits, axis=-1)
            kl_j = mx.mean(mx.sum(mx.where(tgt_p > 0.0, tgt_p * (tgt_log_p - pred_log_p), 0.0), axis=-1))

            # 2. Hard FR-Spec 16K Cross-Entropy anchor
            y_sub = gt_sub[:, j]
            valid = (y_sub >= 0).astype(mx.float32)
            safe_y = mx.maximum(y_sub, 0)
            ce_per = nn.losses.cross_entropy(sub_logits, safe_y, reduction="none")
            ce_j = mx.sum(ce_per * valid) / mx.maximum(mx.sum(valid), 1.0)

            # 3. Feature Regression (Smooth-L1 + Cosine)
            diff = mx.abs(h_cur - tgt_h)
            smooth_l1 = mx.mean(mx.where(diff < 1.0, 0.5 * diff * diff, diff - 0.5))
            p_norm = h_cur / (mx.linalg.norm(h_cur, axis=-1, keepdims=True) + 1e-6)
            t_norm = tgt_h / (mx.linalg.norm(tgt_h, axis=-1, keepdims=True) + 1e-6)
            cos_loss = mx.mean(1.0 - mx.sum(p_norm * t_norm, axis=-1))
            feat_j = smooth_l1 + 2.0 * cos_loss

            w = step_weights[j]
            total_kl = total_kl + w * kl_j
            total_ce = total_ce + w * ce_j
            total_feat = total_feat + w * feat_j

            # 4. Scheduled Self-Rollout (EAGLE-3 Training-Time Testing)
            if j + 1 < args.k:
                pred_tok = mx.stop_gradient(pruned_lm.vocab_ids[mx.argmax(sub_logits, axis=-1)])
                tok_in = mx.where(self_masks[:, j], pred_tok, gt_toks[:, j + 1])

        kl_avg = total_kl / weight_sum
        ce_avg = total_ce / weight_sum
        feat_avg = total_feat / weight_sum
        return kl_avg + 0.25 * ce_avg + 0.5 * feat_avg, (kl_avg, ce_avg, feat_avg)

    loss_and_grad_fn = nn.value_and_grad(head, loss_fn)
    rng = np.random.default_rng(42)
    best_val_tau = 0.0

    for epoch in range(1, args.epochs + 1):
        head.train()
        p_self = 0.0 if epoch <= 2 else min(0.50, 0.0625 * (epoch - 2))

        perm = rng.permutation(n_train)
        ep_kl = ep_ce = ep_feat = 0.0
        n_batches = 0
        t_ep = time.perf_counter()

        for start in range(0, n_train, args.batch_size):
            anc_np = Anc_tr[perm[start : start + args.batch_size]]
            bsz = len(anc_np)
            anc_mx = mx.array(anc_np, dtype=mx.int32)

            h_e = He_tr[anc_mx].astype(mx.float32)
            h_m = Hm_tr[anc_mx].astype(mx.float32)
            h_f = Hf_tr[anc_mx].astype(mx.float32)

            gt_toks = mx.array(np.stack([Tok_tr[anc_np + j] for j in range(args.k)], axis=-1), dtype=mx.int32)
            gt_sub = mx.array(np.stack([SubTok_tr[anc_np + 1 + j] for j in range(args.k)], axis=-1), dtype=mx.int32)
            tgt_hf_steps = [Hf_tr[mx.array(anc_np + 1 + j, dtype=mx.int32)].astype(mx.float32) for j in range(args.k)]

            if p_self > 0.0:
                self_masks = mx.array(rng.random((bsz, args.k - 1)) < p_self)
            else:
                self_masks = mx.zeros((bsz, args.k - 1), dtype=mx.bool_)

            (loss, (kl_v, ce_v, feat_v)), grads = loss_and_grad_fn(
                head, h_e, h_m, h_f, gt_toks, gt_sub, tgt_hf_steps, self_masks
            )
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(head, grads)
            mx.eval(head.parameters(), optimizer.state, loss, kl_v, ce_v, feat_v)

            ep_kl += float(kl_v.item())
            ep_ce += float(ce_v.item())
            ep_feat += float(feat_v.item())
            n_batches += 1

        accs, val_tau = evaluate_rollout(
            head, target, pruned_lm, He_va, Hm_va, Hf_va, Tok_va, Anc_va, act_dtype, args.k
        )
        acc_str = " | ".join([f"H{j+1}:{accs[j]:4.1f}%" for j in range(args.k)])
        saved_tag = ""
        if val_tau > best_val_tau:
            best_val_tau = val_tau
            head.save_weights(args.out)
            with open(args.out.replace(".safetensors", "_config.json"), "w") as cf:
                json.dump({
                    "hidden_size": hidden_size,
                    "state_dim": args.state_dim,
                    "max_steps": args.k,
                    "vocab_k": args.vocab_k,
                    "tap_indices": tap_indices,
                    "best_val_tau": round(float(best_val_tau), 3),
                    "val_rollout_acc": [round(float(a), 2) for a in accs],
                    "val_vocab_cov_pct": round(float(va_cov), 2),
                }, cf, indent=2)
            saved_tag = " *saved*"

        print(
            f"Epoch {epoch:2d}/{args.epochs} ({time.perf_counter()-t_ep:5.1f}s, p_self={p_self:.2f}) | "
            f"KL: {ep_kl/n_batches:.3f} | CE: {ep_ce/n_batches:.3f} | Feat: {ep_feat/n_batches:.3f} | "
            f"Val {acc_str} | Val Tau: {val_tau:.2f}{saved_tag}"
        )
        clear_mlx_cache()

    # Free cached features before benchmarking
    del He_tr, Hm_tr, Hf_tr, He_va, Hm_va, Hf_va
    clear_mlx_cache()

    # Step 3: Compile drafters for K=4..7 and benchmark pure neural vs N-gram hybrid
    print("\nStep 3/3: 6-Prompt Multi-Domain Benchmark (256 tokens each, greedy T=0.0)...")
    head.load_weights(args.out)
    head.eval()
    head.update(tree_map(lambda x: x.astype(act_dtype) if isinstance(x, mx.array) else x, head.parameters()))
    mx.eval(head.parameters())

    sweep_ks = [k for k in [4, 5, 6, 7] if k <= args.k]
    compiled_drafters = {k: make_compiled_drafter(head, target, pruned_lm, k) for k in sweep_ks}

    test_prompts = [
        ("code", "Write a Python function to detect cycles in a directed graph."),
        ("code", "Implement a binary search tree with insert and search methods in Python."),
        ("math", "A store sells notebooks for $4 and pens for $1.50. If Maya buys 3 times as many pens as notebooks and spends $42.50, how many of each did she buy?"),
        ("math", "Find all integer solutions to x^2 - y^2 = 45. Show your steps."),
        ("general", "Explain the difference between TCP and UDP with two real-world examples each."),
        ("general", "Summarize how photosynthesis converts sunlight into chemical energy in 4 clear steps."),
    ]

    def encode_prompt(text: str) -> list[int]:
        s = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(s)

    # Warmup baseline + every compiled draft graph so trace time is excluded
    p0 = encode_prompt(test_prompts[0][1])
    generate_baseline_greedy(target, p0, max_tokens=16)
    for k in sweep_ks:
        generate_chained_spec_greedy(target, compiled_drafters[k], tap_ctx, tap_indices, p0, max_tokens=16, num_steps=k)

    modes = ["base"] + [f"k{k}" for k in sweep_ks] + [f"k{sweep_ks[-1]}_ng"]
    totals = {m: {"tps": [], "tau": [], "draft": [], "verify": [], "ng": []} for m in modes}
    all_exact = True

    for idx, (domain, text) in enumerate(test_prompts, start=1):
        pids = encode_prompt(text)
        b_tok, b_s = generate_baseline_greedy(target, pids, max_tokens=256)
        b_tps = (len(b_tok) - 1) / b_s
        totals["base"]["tps"].append(b_tps)

        row_parts = [f"[{idx}/6 {domain:7s}] Base:{b_tps:5.1f}"]
        prompt_exact = True

        for k in sweep_ks:
            tk, st = generate_chained_spec_greedy(
                target, compiled_drafters[k], tap_ctx, tap_indices, pids, max_tokens=256, num_steps=k, use_ngram=False
            )
            prompt_exact = prompt_exact and (b_tok == tk)
            key = f"k{k}"
            totals[key]["tps"].append(st["tps"])
            totals[key]["tau"].append(st["tau"])
            totals[key]["draft"].append(st["avg_draft_ms"])
            totals[key]["verify"].append(st["avg_verify_ms"])
            row_parts.append(f"K={k}:{st['tps']:5.1f}({st['tau']:.2f})")

        k_top = sweep_ks[-1]
        t_ng, s_ng = generate_chained_spec_greedy(
            target, compiled_drafters[k_top], tap_ctx, tap_indices, pids, max_tokens=256, num_steps=k_top, use_ngram=True
        )
        prompt_exact = prompt_exact and (b_tok == t_ng)
        all_exact = all_exact and prompt_exact
        ng_key = f"k{k_top}_ng"
        totals[ng_key]["tps"].append(s_ng["tps"])
        totals[ng_key]["tau"].append(s_ng["tau"])
        totals[ng_key]["draft"].append(s_ng["avg_draft_ms"])
        totals[ng_key]["verify"].append(s_ng["avg_verify_ms"])
        totals[ng_key]["ng"].append(s_ng["ngram_rate"])
        row_parts.append(f"K={k_top}+NG:{s_ng['tps']:5.1f}({s_ng['tau']:.2f},{s_ng['tps']/b_tps:.2f}x) exact={prompt_exact}")
        print(" | ".join(row_parts))

    avg = lambda xs: sum(xs) / len(xs)
    base_avg = avg(totals["base"]["tps"])
    print(f"\n=== STEP 2 BENCHMARK SUMMARY (6-Prompt Average, All Exact={all_exact}) ===")
    print(f"{'Method':<32} | {'Speed':>9} | {'Speedup':>7} | {'Avg Tau':>7} | {'Draft ms':>8} | {'Verify ms':>9}")
    print("-" * 86)
    print(f"{'Standalone 4B Baseline':<32} | {base_avg:6.2f} t/s |   1.00x |    1.00 |     0.00 | {1000/base_avg:9.2f}")
    for k in sweep_ks:
        key = f"k{k}"
        sp = avg(totals[key]["tps"])
        print(
            f"{f'Chained EAGLE-Hydra K={k} (16K)':<32} | {sp:6.2f} t/s | {sp/base_avg:6.2f}x | "
            f"{avg(totals[key]['tau']):7.2f} | {avg(totals[key]['draft']):8.2f} | {avg(totals[key]['verify']):9.2f}"
        )
    ng_key = f"k{sweep_ks[-1]}_ng"
    sp_ng = avg(totals[ng_key]["tps"])
    ng_pct = avg(totals[ng_key]["ng"])
    print(
        f"{f'Chained K={sweep_ks[-1]} + N-Gram ({ng_pct:.0f}% hit)':<32} | {sp_ng:6.2f} t/s | {sp_ng/base_avg:6.2f}x | "
        f"{avg(totals[ng_key]['tau']):7.2f} | {avg(totals[ng_key]['draft']):8.2f} | {avg(totals[ng_key]['verify']):9.2f}"
    )


if __name__ == "__main__":
    main()
