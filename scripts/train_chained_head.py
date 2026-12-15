import argparse
import json
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load

from specdecode.frspec import PrunedLMHead, build_frspec_vocab
from specdecode.heads.chained import ChainedEagleHydraHead, forward_with_taps, install_layer_taps
from specdecode.heads.common import project_lm_head
from specdecode.utils import (
    CHAINED_WEIGHTS, DATA_PATH, TARGET_MODEL, VOCAB_PATH, clear_mlx_cache, config_path, load_records, split_records,
)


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
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--out", default=str(CHAINED_WEIGHTS))
    parser.add_argument("--vocab-out", default=str(VOCAB_PATH))
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--state-dim", type=int, default=1024)
    parser.add_argument("--vocab-k", type=int, default=16384)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    records = load_records(args.data)
    train_recs, val_recs = split_records(records)
    print(f"Loaded {len(records)} sequences -> {len(train_recs)} train / {len(val_recs)} val")

    print("Loading frozen Qwen3-4B-4bit...")
    target, _ = load(TARGET_MODEL)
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

    print("\nStep 1/2: Caching multi-layer hidden states once in RAM...")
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
    print(f"\nStep 2/2: Training ChainedEagleHydraHead ({n_params/1e6:.2f}M params, K={args.k}, KL+CE+Feat)")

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
            with open(config_path(args.out), "w") as cf:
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

    print(f"\nSaved best checkpoint to {args.out} (val tau {best_val_tau:.3f})")


if __name__ == "__main__":
    main()
