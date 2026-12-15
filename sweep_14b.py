from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

target, tokenizer = load("mlx-community/Qwen3-14B-4bit")
draft, _ = load("mlx-community/Qwen3-0.6B-4bit")

messages = [{"role": "user", "content": "Write a Python function to detect cycles in a directed graph."}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
greedy = make_sampler(temp=0.0)

# Warmup to compile Metal kernels
for _ in stream_generate(target, tokenizer, prompt=prompt, max_tokens=16, sampler=greedy):
    pass

# Standalone 14B baseline
last = None
for resp in stream_generate(target, tokenizer, prompt=prompt, max_tokens=256, sampler=greedy):
    last = resp
base_tps = last.generation_tps
print(f"Baseline 14B | {base_tps:6.2f} tok/s | {1000.0/base_tps:5.2f} ms/tok | Peak RAM: {last.peak_memory:.2f} GB\n")

print(f"{'K':<4} | {'Speed (tok/s)':<14} | {'Speedup':<8} | {'From Draft':<16} | {'Passes':<7} | {'Avg Toks/Pass'}")
print("-" * 78)

for k in [3, 5, 7]:
    total, accepted, last = 0, 0, None
    for resp in stream_generate(
        target, tokenizer, prompt=prompt,
        draft_model=draft, num_draft_tokens=k,
        max_tokens=256, sampler=greedy,
    ):
        total += 1
        if resp.from_draft:
            accepted += 1
        last = resp

    passes = max(total - accepted, 1)
    tau = total / passes
    acc_pct = (accepted / max(total, 1)) * 100
    speedup = last.generation_tps / base_tps
    print(f"K={k:<2} | {last.generation_tps:10.2f}     | {speedup:5.2f}x   | {accepted:3d}/{total} ({acc_pct:4.1f}%) | {passes:5d}   | {tau:5.2f}")
