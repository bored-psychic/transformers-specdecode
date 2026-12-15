"""Reference benchmark: a separate Qwen3-0.6B draft model with mlx-lm's built-in speculative decoding."""
import argparse

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from specdecode.eval.prompts import load_eval_prompts
from specdecode.utils import DRAFT_MODEL, TARGET_MODEL, format_prompt

DEFAULT_KS = {
    TARGET_MODEL: [2, 3, 4, 5, 6, 7, 8],
    "mlx-community/Qwen3-14B-4bit": [3, 5, 7],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default=TARGET_MODEL)
    parser.add_argument("--draft", default=DRAFT_MODEL)
    parser.add_argument("--k", type=int, nargs="+", help="Draft lengths (default: 2 to 8, or 3 5 7 for Qwen3-14B)")
    args = parser.parse_args()
    ks = args.k or DEFAULT_KS.get(args.target, DEFAULT_KS[TARGET_MODEL])

    target, tokenizer = load(args.target)
    draft, _ = load(args.draft)
    prompt = format_prompt(tokenizer, load_eval_prompts()[0][1])
    greedy = make_sampler(temp=0.0)

    def run(model, max_tokens=256, **kwargs):
        total, accepted, last = 0, 0, None
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=greedy, **kwargs):
            total += 1
            if resp.from_draft:
                accepted += 1
            last = resp
        return total, accepted, last

    # Warmup so Metal shader compilation doesn't skew the first timings
    run(draft, max_tokens=16)
    run(target, max_tokens=16)
    run(target, max_tokens=16, draft_model=draft, num_draft_tokens=4)

    ms_per_tok = {}
    for label, model in [("Standalone draft", draft), ("Standalone target", target)]:
        _, _, last = run(model)
        ms_per_tok[label] = 1000.0 / last.generation_tps
        print(
            f"{label:18s} | {last.generation_tps:6.2f} tok/s | {ms_per_tok[label]:5.2f} ms/tok | "
            f"Peak RAM: {last.peak_memory:.2f} GB"
        )
    base_tps = last.generation_tps
    ratio = ms_per_tok["Standalone draft"] / ms_per_tok["Standalone target"]
    print(f"--> Draft/Target Latency Ratio: {ratio:.2f} (need <= 0.20 for big speedups)\n")

    print(f"{'K':<4} | {'Speed (tok/s)':<14} | {'Speedup':<8} | {'From Draft':<16} | {'Passes':<7} | {'Avg Toks/Pass'}")
    print("-" * 78)
    for k in ks:
        total, accepted, last = run(target, draft_model=draft, num_draft_tokens=k)
        passes = max(total - accepted, 1)
        tau = total / passes
        acc_pct = (accepted / max(total, 1)) * 100
        speedup = last.generation_tps / base_tps
        print(f"K={k:<2} | {last.generation_tps:10.2f}     | {speedup:5.2f}x   | {accepted:3d}/{total} ({acc_pct:4.1f}%) | {passes:5d}   | {tau:5.2f}")


if __name__ == "__main__":
    main()
