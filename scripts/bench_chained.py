import argparse

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map
from mlx_lm import load

from specdecode.decoding.baseline import generate_baseline_greedy
from specdecode.decoding.chained import generate_chained_spec_greedy, make_compiled_drafter
from specdecode.eval.prompts import load_eval_prompts
from specdecode.eval.report import avg, print_summary
from specdecode.frspec import PrunedLMHead
from specdecode.heads.chained import ChainedEagleHydraHead, install_layer_taps
from specdecode.utils import CHAINED_WEIGHTS, TARGET_MODEL, VOCAB_PATH, encode_prompt, load_head_config


def main():
    parser = argparse.ArgumentParser(description="Six-prompt benchmark of a trained chained head for K = 4 to 7.")
    parser.add_argument("--weights", default=str(CHAINED_WEIGHTS))
    parser.add_argument("--vocab", default=str(VOCAB_PATH), help="Reduced vocabulary saved with the head")
    args = parser.parse_args()

    cfg = load_head_config(args.weights)
    target, tokenizer = load(TARGET_MODEL)
    vocab_ids_np = np.load(args.vocab)
    if len(vocab_ids_np) != cfg["vocab_k"]:
        raise SystemExit(f"{args.vocab} has {len(vocab_ids_np)} tokens; the head was trained with {cfg['vocab_k']}.")
    pruned_lm = PrunedLMHead(target, mx.array(vocab_ids_np, dtype=mx.int32))

    # Same dtype training saw in the cached hidden states
    act_dtype = target.model(mx.array([[1, 2]], dtype=mx.int32)).dtype
    tap_ctx, tap_indices = install_layer_taps(target)
    if tap_indices != cfg["tap_indices"]:
        raise SystemExit(f"Layer taps {tap_indices} do not match the trained head's {cfg['tap_indices']}.")

    print("6-Prompt Multi-Domain Benchmark (256 tokens each, greedy T=0.0)...")
    head = ChainedEagleHydraHead(hidden_size=cfg["hidden_size"], state_dim=cfg["state_dim"], max_steps=cfg["max_steps"])
    head.load_weights(args.weights)
    head.eval()
    head.update(tree_map(lambda x: x.astype(act_dtype) if isinstance(x, mx.array) else x, head.parameters()))
    mx.eval(head.parameters())

    sweep_ks = [k for k in [4, 5, 6, 7] if k <= cfg["max_steps"]]
    compiled_drafters = {k: make_compiled_drafter(head, target, pruned_lm, k) for k in sweep_ks}

    test_prompts = load_eval_prompts()

    # Warmup baseline + every compiled draft graph so trace time is excluded
    p0 = encode_prompt(tokenizer, test_prompts[0][1])
    generate_baseline_greedy(target, p0, max_tokens=16)
    for k in sweep_ks:
        generate_chained_spec_greedy(target, compiled_drafters[k], tap_ctx, tap_indices, p0, max_tokens=16, num_steps=k)

    modes = ["base"] + [f"k{k}" for k in sweep_ks] + [f"k{sweep_ks[-1]}_ng"]
    totals = {m: {"tps": [], "tau": [], "draft": [], "verify": [], "ng": []} for m in modes}
    all_exact = True

    for idx, (domain, text) in enumerate(test_prompts, start=1):
        pids = encode_prompt(tokenizer, text)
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

    methods = [(f"Chained EAGLE-Hydra K={k} (16K)", f"k{k}") for k in sweep_ks]
    ng_key = f"k{sweep_ks[-1]}_ng"
    ng_pct = avg(totals[ng_key]["ng"])
    methods.append((f"Chained K={sweep_ks[-1]} + N-Gram ({ng_pct:.0f}% hit)", ng_key))
    print_summary(f"STEP 2 BENCHMARK SUMMARY (6-Prompt Average, All Exact={all_exact})", totals, methods, label_width=32)


if __name__ == "__main__":
    main()
