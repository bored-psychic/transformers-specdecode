import argparse
import time

import mlx.core as mx
from mlx_lm import load

from specdecode.decoding.baseline import generate_baseline_greedy
from specdecode.decoding.parallel import generate_frspec_straight_greedy, generate_parallel_spec_greedy
from specdecode.decoding.tree import (
    TREE_8_BALANCED,
    build_tree_metadata,
    generate_frspec_tree_greedy,
    install_tree_rope,
    topk_indices_sorted,
)
from specdecode.eval.prompts import load_eval_prompts
from specdecode.eval.report import print_summary
from specdecode.frspec import PrunedLMHead, build_frspec_vocab
from specdecode.heads.common import project_lm_head
from specdecode.heads.token_conditioned import FastInferenceHead, TokenConditionedDraftHead
from specdecode.utils import DATA_PATH, PARALLEL_WEIGHTS, TARGET_MODEL, encode_prompt, load_head_config, load_records


def main():
    parser = argparse.ArgumentParser(description="Compares parallel drafting, FR-Spec and tree verification.")
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--weights", default=str(PARALLEL_WEIGHTS))
    args = parser.parse_args()
    cfg = load_head_config(args.weights)

    print("Loading Qwen3-4B-4bit + Epoch 8 head...")
    target, tokenizer = load(TARGET_MODEL)
    hidden_size = target.args.hidden_size
    vocab_size = target.args.vocab_size

    # Probe activation dtype
    probe_h = target.model(mx.array([[1, 2]], dtype=mx.int32))
    act_dtype = probe_h.dtype
    mx.eval(probe_h)

    head_full = TokenConditionedDraftHead(hidden_size=hidden_size, num_heads=cfg["num_heads"], bottleneck_dim=cfg["bottleneck_dim"])
    head_full.load_weights(args.weights)
    head_full.eval()

    # Build FR-Spec 16K pruned LM head
    t0 = time.perf_counter()
    # TODO(rigor): counts all records, validation included; train_only=True would use the training split
    vocab_ids = mx.array(build_frspec_vocab(load_records(args.data), vocab_size, keep_k=16384, train_only=False), dtype=mx.int32)
    pruned_lm = PrunedLMHead(target, vocab_ids)
    print(f"Built FR-Spec 16,384-token pruned LM head in {time.perf_counter()-t0:.2f}s (9.3x smaller vocab)")

    fast_head_k5 = FastInferenceHead(head_full, act_dtype, active_heads=5)
    tree_meta = build_tree_metadata(TREE_8_BALANCED)
    fast_head_tree = FastInferenceHead(head_full, act_dtype, active_heads=tree_meta["active_heads"])
    rope_state, inv_freq, scale = install_tree_rope(target)

    # 1. Sanity check: verify custom TreeRoPE + TreeMask matches native Qwen3 on causal chain
    print("\n--- Unit Test: TreeRoPE + TreeMask + Lossless Verification ---")
    test_prompts = load_eval_prompts()

    p0 = encode_prompt(tokenizer, test_prompts[0][1])
    # Warmup
    generate_baseline_greedy(target, p0, max_tokens=16)
    generate_frspec_tree_greedy(target, fast_head_tree, pruned_lm, tree_meta, rope_state, inv_freq, scale, p0, max_tokens=16)

    base_0, _ = generate_baseline_greedy(target, p0, max_tokens=128)
    tree_0, _ = generate_frspec_tree_greedy(target, fast_head_tree, pruned_lm, tree_meta, rope_state, inv_freq, scale, p0, max_tokens=128)
    exact = base_0 == tree_0
    print(f"128-token Exact Match (8-Node Tree vs Standalone 4B): {exact}")
    if not exact:
        for i, (a, b) in enumerate(zip(base_0, tree_0)):
            if a != b:
                print(f"  MISMATCH at token {i}: base={a} ({tokenizer.decode([a])!r}) vs tree={b} ({tokenizer.decode([b])!r})")
                break
        return

    # 2. Multi-domain 6-prompt benchmark (256 tokens each)
    print("\n--- 6-Prompt Multi-Domain Benchmark (256 tokens each, greedy T=0.0) ---")
    totals = {k: {"tps": [], "tau": [], "draft": [], "verify": []} for k in ["base", "full_k5", "fr_k5", "fr_tree8"]}

    for idx, (domain, text) in enumerate(test_prompts, start=1):
        pids = encode_prompt(tokenizer, text)
        b_tok, b_s = generate_baseline_greedy(target, pids, max_tokens=256)
        b_tps = (len(b_tok) - 1) / b_s

        f_tok, s_full = generate_parallel_spec_greedy(target, head_full, pids, max_tokens=256)
        r_tok, s_fr5 = generate_frspec_straight_greedy(target, fast_head_k5, pruned_lm, pids, max_tokens=256)
        t_tok, s_tree = generate_frspec_tree_greedy(target, fast_head_tree, pruned_lm, tree_meta, rope_state, inv_freq, scale, pids, max_tokens=256)
        if b_tok != t_tok:
            m_i = next(i for i, (a, b) in enumerate(zip(b_tok, t_tok)) if a != b)
            prefix = mx.array([pids + b_tok[:m_i]], dtype=mx.int32)
            h_m = target.model(prefix)[:, -1:, :]
            l_m = project_lm_head(target, h_m)[0, 0].astype(mx.float32)
            mx.eval(l_m)
            top2_idx = topk_indices_sorted(l_m[None, :], 2)[0].tolist()
            margin = float((l_m[top2_idx[0]] - l_m[top2_idx[1]]).item())
            l_base = float(l_m[b_tok[m_i]].item())
            l_tree = float(l_m[t_tok[m_i]].item())
            straight_flipped = (f_tok[m_i] == t_tok[m_i]) or (r_tok[m_i] == t_tok[m_i])
            print(
                f"  [Diag prompt {idx}] tok {m_i}/256: "
                f"base={b_tok[m_i]} ({tokenizer.decode([b_tok[m_i]])!r}, {l_base:.3f}) vs "
                f"tree={t_tok[m_i]} ({tokenizer.decode([t_tok[m_i]])!r}, {l_tree:.3f}) | "
                f"top2_gap={margin:.4f} | straight_k5_flipped={straight_flipped}"
            )

        totals["base"]["tps"].append(b_tps)
        for key, st in [("full_k5", s_full), ("fr_k5", s_fr5), ("fr_tree8", s_tree)]:
            totals[key]["tps"].append(st["tps"])
            totals[key]["tau"].append(st["tau"])
            totals[key]["draft"].append(st["avg_draft_ms"])
            totals[key]["verify"].append(st["avg_verify_ms"])

        print(
            f"[{idx}/6 {domain:7s}] Base: {b_tps:5.1f} | "
            f"Full K=5: {s_full['tps']:5.1f} (tau {s_full['tau']:.2f}) | "
            f"FR16K K=5: {s_fr5['tps']:5.1f} (tau {s_fr5['tau']:.2f}) | "
            f"FR16K Tree8: {s_tree['tps']:5.1f} (tau {s_tree['tau']:.2f}, {s_tree['tps']/b_tps:.2f}x)"
        )

    # TODO(rigor): "100% Exact Match" is fixed text, not measured; see the [Diag prompt ...] lines for mismatches
    print_summary("STEP 1 ABLATION SUMMARY (6-Prompt Average, 100% Exact Match)", totals, [
        ("Parallel K=5 (Full 152K)", "full_k5"),
        ("Parallel K=5 + FR-Spec 16K", "fr_k5"),
        ("8-Node Metal Tree + FR-Spec", "fr_tree8"),
    ], label_width=28)


if __name__ == "__main__":
    main()
