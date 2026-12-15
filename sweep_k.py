from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

target, tokenizer = load("mlx-community/Qwen3-4B-4bit")
draft, _ = load("mlx-community/Qwen3-0.6B-4bit")

messages = [{"role": "user", "content": "Write a Python function to detect cycles in a directed graph."}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
greedy = make_sampler(temp=0.0)

# Warmup run so Metal shader compilation doesn't skew K=4
for _ in stream_generate(target, tokenizer, prompt=prompt, draft_model=draft, num_draft_tokens=4, max_tokens=16, sampler=greedy):
    pass

print(f"{'K':<4} | {'Speed (tok/s)':<14} | {'From Draft':<16} | {'Target Passes':<14} | {'Avg Toks/Pass'}")
print("-" * 74)

for k in [4, 5, 6, 7, 8]:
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
    print(f"K={k:<2} | {last.generation_tps:10.2f}     | {accepted:3d}/{total} ({acc_pct:4.1f}%) | {passes:8d}       | {tau:5.2f}")
