import argparse
import json
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load

from draft_head_model import (
    TokenConditionedDraftHead,
    project_lm_head,
    generate_baseline_greedy,
    generate_parallel_spec_greedy,
)


def clear_mlx_cache():
    fn = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
    if fn is not None:
        fn()


def extract_features(target, records: list[dict], k: int):
    """Runs frozen Qwen3-4B once per sequence and stores anchor states compactly in RAM."""
    h_list, conf_list, tgt_list = [], [], []
    t0 = time.perf_counter()

    for idx, rec in enumerate(records):
        prompt_ids = rec["prompt_ids"]
        gen_ids = rec["gen_ids"]
        p_len = len(prompt_ids)
        g_len = len(gen_ids)
        n_pos = g_len - k
        if n_pos <= 0:
            continue

        full_ids = prompt_ids + gen_ids
        # Only need hidden states up to the last valid anchor position
        x = mx.array([full_ids[:-k]], dtype=mx.int32)
        h_full = target.model(x)
        h_slice = h_full[0, p_len - 1 : p_len - 1 + n_pos]
        mx.eval(h_slice)

        # Alignment sanity check on sample 0 (T=0.0)
        if idx == 0:
            preds0 = mx.argmax(project_lm_head(target, h_slice), axis=-1).tolist()
            matches = sum(a == b for a, b in zip(preds0, gen_ids[:n_pos]))
            print(f"Alignment sanity check (sample 0): {matches}/{n_pos} anchor tokens match ({matches/n_pos*100:.1f}%)")

        h_list.append(h_slice)
        conf_list.append(np.array(gen_ids[:n_pos], dtype=np.int32))
        targets_np = np.stack([gen_ids[1 + j : 1 + j + n_pos] for j in range(k)], axis=-1).astype(np.int32)
        tgt_list.append(targets_np)

        if (idx + 1) % 100 == 0 or idx == len(records) - 1:
            print(f"  Extracted {idx+1}/{len(records)} sequences ({time.perf_counter() - t0:.1f}s)")
            clear_mlx_cache()

    H = mx.concatenate(h_list, axis=0)
    C = np.concatenate(conf_list, axis=0)
    Y = np.concatenate(tgt_list, axis=0)
    mx.eval(H)
    return H, C, Y


def evaluate(head, target, H_val, C_val, Y_val, act_dtype, batch_size=128):
    head.eval()
    k = head.num_heads
    n = H_val.shape[0]
    head_correct = np.zeros(k, dtype=np.int64)
    total_tau_sum = 0.0
    total_count = 0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        h_b = H_val[start:end]
        c_b = mx.array(C_val[start:end], dtype=mx.int32)
        e_b = target.model.embed_tokens(c_b)
        y_b = Y_val[start:end]

        draft_h = head(h_b, e_b).astype(act_dtype)  # (B, K, D)
        preds_cols = []
        for j in range(k):
            logits_j = project_lm_head(target, draft_h[:, j, :])
            preds_cols.append(mx.argmax(logits_j, axis=-1))
        preds = mx.stack(preds_cols, axis=-1)
        mx.eval(preds)

        match = np.array(preds.tolist(), dtype=np.int32) == y_b
        head_correct += match.sum(axis=0)
        # Exact consecutive prefix matches -> expected greedy tokens/pass
        cum_match = np.cumprod(match, axis=1)
        total_tau_sum += (1.0 + cum_match.sum(axis=1)).sum()
        total_count += end - start

    accs = (head_correct / max(total_count, 1)) * 100.0
    val_tau = total_tau_sum / max(total_count, 1)
    return accs, val_tau


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/Users/kiyo/transformers/distill_qwen3_4b.jsonl")
    parser.add_argument("--out", default="/Users/kiyo/transformers/parallel_head_k5.safetensors")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--bottleneck", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    with open(args.data, "r") as f:
        records = [json.loads(line) for line in f if line.strip()]

    # Last 10% held out (balanced across code/math/general because data is interleaved)
    n_val_seq = max(15, len(records) // 10)
    train_recs = records[:-n_val_seq]
    val_recs = records[-n_val_seq:]
    print(f"Loaded {len(records)} sequences -> {len(train_recs)} train / {len(val_recs)} val")

    print("Loading frozen Qwen3-4B-4bit...")
    target, tokenizer = load("mlx-community/Qwen3-4B-4bit")
    hidden_size = target.args.hidden_size

    print("\nStep 1/3: Caching frozen hidden states once in RAM...")
    H_tr, C_tr, Y_tr = extract_features(target, train_recs, args.k)
    H_va, C_va, Y_va = extract_features(target, val_recs, args.k)
    act_dtype = H_tr.dtype
    n_train = H_tr.shape[0]
    ram_mb = (H_tr.nbytes + H_va.nbytes) / (1024 ** 2)
    print(f"Cached {n_train:,} train positions + {H_va.shape[0]:,} val positions ({ram_mb:.1f} MB in {act_dtype})")

    head = TokenConditionedDraftHead(
        hidden_size=hidden_size,
        num_heads=args.k,
        bottleneck_dim=args.bottleneck,
        dropout=0.05,
    )
    n_params = sum(v.size for _, v in nn.utils.tree_flatten(head.parameters()))
    print(f"\nStep 2/3: Training TokenConditionedDraftHead ({n_params/1e6:.2f}M params, K={args.k})")

    # Prioritize earlier heads (0.8^j) since Head 2 only helps when Head 1 is accepted
    head_weights = [0.8 ** j for j in range(args.k)]
    weight_sum = sum(head_weights)

    steps_per_epoch = (n_train + args.batch_size - 1) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    lr_schedule = optim.cosine_decay(args.lr, total_steps, end=5e-5)
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=0.05)

    def loss_fn(model, h_b, e_b, y_b):
        draft_h = model(h_b, e_b)  # (B, K, D) float32
        total_loss = mx.array(0.0, dtype=mx.float32)
        for j in range(args.k):
            h_j = draft_h[:, j, :].astype(act_dtype)
            logits_j = project_lm_head(target, h_j).astype(mx.float32)
            loss_j = nn.losses.cross_entropy(logits_j, y_b[:, j], reduction="mean")
            total_loss = total_loss + head_weights[j] * loss_j
        return total_loss / weight_sum

    loss_and_grad_fn = nn.value_and_grad(head, loss_fn)
    rng = np.random.default_rng(42)
    best_val_tau = 0.0

    for epoch in range(1, args.epochs + 1):
        head.train()
        perm = rng.permutation(n_train)
        ep_loss = 0.0
        n_batches = 0
        t_ep = time.perf_counter()

        for start in range(0, n_train, args.batch_size):
            idx_np = perm[start : start + args.batch_size]
            idx_mx = mx.array(idx_np, dtype=mx.int32)
            h_b = H_tr[idx_mx]
            c_b = mx.array(C_tr[idx_np], dtype=mx.int32)
            e_b = target.model.embed_tokens(c_b)
            y_b = mx.array(Y_tr[idx_np], dtype=mx.int32)

            loss, grads = loss_and_grad_fn(head, h_b, e_b, y_b)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(head, grads)
            mx.eval(head.parameters(), optimizer.state, loss)

            ep_loss += float(loss.item())
            n_batches += 1

        accs, val_tau = evaluate(head, target, H_va, C_va, Y_va, act_dtype, batch_size=args.batch_size)
        acc_str = " | ".join([f"H{j+1}:{accs[j]:4.1f}%" for j in range(args.k)])
        saved_tag = ""
        if val_tau > best_val_tau:
            best_val_tau = val_tau
            head.save_weights(args.out)
            with open(args.out.replace(".safetensors", "_config.json"), "w") as cf:
                json.dump({
                    "hidden_size": hidden_size,
                    "num_heads": args.k,
                    "bottleneck_dim": args.bottleneck,
                    "best_val_tau": round(float(best_val_tau), 3),
                    "val_head_acc": [round(float(a), 2) for a in accs],
                }, cf, indent=2)
            saved_tag = " *saved*"

        print(
            f"Epoch {epoch}/{args.epochs} ({time.perf_counter()-t_ep:4.1f}s) | "
            f"Loss: {ep_loss/n_batches:.3f} | Val {acc_str} | Val Tau: {val_tau:.2f}{saved_tag}"
        )
        clear_mlx_cache()

    # Reload best weights and run a real end-to-end 256-token speed benchmark
    print("\nStep 3/3: End-to-End 256-Token Speed Benchmark (Unseen Prompt)...")
    head.load_weights(args.out)
    messages = [{"role": "user", "content": "Write a Python function to detect cycles in a directed graph."}]
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_str)

    # Warmup
    generate_baseline_greedy(target, prompt_ids, max_tokens=16)
    generate_parallel_spec_greedy(target, head, prompt_ids, max_tokens=16)

    base_tokens, base_s = generate_baseline_greedy(target, prompt_ids, max_tokens=256)
    spec_tokens, stats = generate_parallel_spec_greedy(target, head, prompt_ids, max_tokens=256)

    base_tps = (len(base_tokens) - 1) / base_s
    speedup = stats["tps"] / base_tps
    print(f"Exact token-for-token match vs baseline: {base_tokens == spec_tokens}")
    print(f"Standalone 4B Baseline : {base_tps:6.2f} tok/s (1.00x)")
    print(f"Sequential 0.6B Ref    :  38.38 tok/s (1.09x)")
    print(
        f"Your Parallel Head K={args.k} : {stats['tps']:6.2f} tok/s ({speedup:.2f}x) | "
        f"Tau: {stats['tau']:.2f} | Alpha: {stats['alpha']*100:.1f}% | "
        f"Draft: {stats['avg_draft_ms']:.2f} ms | Verify: {stats['avg_verify_ms']:.2f} ms"
    )


if __name__ == "__main__":
    main()
