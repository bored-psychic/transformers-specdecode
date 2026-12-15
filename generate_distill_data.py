import argparse
import json
import os
import time
from datasets import load_dataset
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler


def collect_prompts(n_per_domain: int) -> list[dict]:
    prompts = []

    print(f"Fetching {n_per_domain} prompts per domain (code, math, general)...")
    code_ds = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    for row in code_ds.select(range(min(n_per_domain, len(code_ds)))):
        text = row["instruction"]
        if row.get("input"):
            text += f"\n\nInput:\n{row['input']}"
        prompts.append({"domain": "code", "prompt": text})

    math_ds = load_dataset("openai/gsm8k", "main", split="train")
    for row in math_ds.select(range(min(n_per_domain, len(math_ds)))):
        prompts.append({"domain": "math", "prompt": row["question"]})

    gen_ds = load_dataset("yahma/alpaca-cleaned", split="train")
    for row in gen_ds.select(range(min(n_per_domain, len(gen_ds)))):
        text = row["instruction"]
        if row.get("input"):
            text += f"\n\nContext:\n{row['input']}"
        prompts.append({"domain": "general", "prompt": text})

    # Interleave domains so even a partial run stays balanced
    interleaved = []
    buckets = [
        [p for p in prompts if p["domain"] == "code"],
        [p for p in prompts if p["domain"] == "math"],
        [p for p in prompts if p["domain"] == "general"],
    ]
    for i in range(n_per_domain):
        for b in buckets:
            if i < len(b):
                interleaved.append(b[i])
    return interleaved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/Users/kiyo/transformers/distill_qwen3_4b.jsonl")
    parser.add_argument("--per-domain", type=int, default=500, help="Samples per domain (x3 total)")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    # Resume support if stopped and restarted
    done = 0
    if os.path.exists(args.out):
        with open(args.out, "r") as f:
            done = sum(1 for _ in f)
        print(f"Resuming from existing file: {done} samples already saved.")

    items = collect_prompts(args.per_domain)
    total = len(items)
    if done >= total:
        print(f"Already completed {done}/{total} samples.")
        return

    print("Loading Qwen3-4B-4bit...")
    model, tokenizer = load("mlx-community/Qwen3-4B-4bit")
    greedy = make_sampler(temp=0.0)
    diverse = make_sampler(temp=0.6, top_p=0.95)

    t_start = time.perf_counter()
    with open(args.out, "a") as f:
        for idx in range(done, total):
            item = items[idx]
            messages = [{"role": "user", "content": item["prompt"]}]
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompt_ids = tokenizer.encode(formatted)

            # Cap unusually long prompts to keep training memory flat
            if len(prompt_ids) > 512:
                prompt_ids = prompt_ids[:512]
                formatted = tokenizer.decode(prompt_ids)

            # 80% greedy for sharp alignment, 20% T=0.6 for sampling robustness
            temp = 0.6 if (idx % 5 == 4) else 0.0
            sampler = diverse if temp > 0 else greedy

            gen_ids = []
            last_tps = 0.0
            for resp in stream_generate(
                model, tokenizer, prompt=formatted, max_tokens=args.max_tokens, sampler=sampler
            ):
                gen_ids.append(int(resp.token))
                last_tps = resp.generation_tps

            record = {
                "idx": idx,
                "domain": item["domain"],
                "temp": temp,
                "prompt_ids": prompt_ids,
                "gen_ids": gen_ids,
            }
            f.write(json.dumps(record) + "\n")
            f.flush()

            completed = idx - done + 1
            if completed <= 3 or completed % 25 == 0 or idx == total - 1:
                elapsed_m = (time.perf_counter() - t_start) / 60.0
                rate = completed / max(elapsed_m, 1e-6)
                eta_m = (total - idx - 1) / max(rate, 1e-6)
                print(
                    f"[{idx+1:4d}/{total}] {item['domain']:7s} | T={temp:.1f} | "
                    f"gen={len(gen_ids):3d} tok | {last_tps:5.1f} tok/s | ETA: {eta_m:5.1f} min"
                )

    print(f"Done! Saved {total} sequences to {args.out}")


if __name__ == "__main__":
    main()
