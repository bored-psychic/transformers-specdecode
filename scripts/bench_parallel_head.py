import argparse

from mlx_lm import load

from specdecode.decoding.baseline import generate_baseline_greedy
from specdecode.decoding.parallel import generate_parallel_spec_greedy
from specdecode.eval.prompts import load_eval_prompts
from specdecode.heads.token_conditioned import TokenConditionedDraftHead
from specdecode.utils import PARALLEL_WEIGHTS, TARGET_MODEL, encode_prompt, load_head_config


def main():
    parser = argparse.ArgumentParser(description="One-prompt speed test of a trained parallel head.")
    parser.add_argument("--weights", default=str(PARALLEL_WEIGHTS))
    args = parser.parse_args()

    cfg = load_head_config(args.weights)
    k = cfg["num_heads"]
    target, tokenizer = load(TARGET_MODEL)
    head = TokenConditionedDraftHead(hidden_size=cfg["hidden_size"], num_heads=k, bottleneck_dim=cfg["bottleneck_dim"])
    head.load_weights(args.weights)

    print("End-to-End 256-Token Speed Benchmark (Unseen Prompt)...")
    prompt_ids = encode_prompt(tokenizer, load_eval_prompts()[0][1])

    # Warmup
    generate_baseline_greedy(target, prompt_ids, max_tokens=16)
    generate_parallel_spec_greedy(target, head, prompt_ids, max_tokens=16)

    base_tokens, base_s = generate_baseline_greedy(target, prompt_ids, max_tokens=256)
    spec_tokens, stats = generate_parallel_spec_greedy(target, head, prompt_ids, max_tokens=256)

    base_tps = (len(base_tokens) - 1) / base_s
    speedup = stats["tps"] / base_tps
    print(f"Exact token-for-token match vs baseline: {base_tokens == spec_tokens}")
    print(f"Standalone 4B Baseline : {base_tps:6.2f} tok/s (1.00x)")
    # TODO(rigor): fixed reference figure, not measured in this run
    print(f"Sequential 0.6B Ref    :  38.38 tok/s (1.09x)")
    print(
        f"Your Parallel Head K={k} : {stats['tps']:6.2f} tok/s ({speedup:.2f}x) | "
        f"Tau: {stats['tau']:.2f} | Alpha: {stats['alpha']*100:.1f}% | "
        f"Draft: {stats['avg_draft_ms']:.2f} ms | Verify: {stats['avg_verify_ms']:.2f} ms"
    )


if __name__ == "__main__":
    main()
