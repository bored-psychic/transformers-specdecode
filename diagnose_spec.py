from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

target, tokenizer = load("mlx-community/Qwen3-4B-4bit")
draft, _ = load("mlx-community/Qwen3-0.6B-4bit")

messages = [{"role": "user", "content": "Write a Python function to detect cycles in a directed graph."}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
greedy = make_sampler(temp=0.0)

def run_standalone(model, label):
    last = None
    for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=256, sampler=greedy):
        last = resp
    ms_per_tok = 1000.0 / last.generation_tps
    print(f"{label:18s} | {last.generation_tps:6.2f} tok/s | {ms_per_tok:5.2f} ms/tok")
    return ms_per_tok

t_draft = run_standalone(draft, "Standalone 0.6B")
t_target = run_standalone(target, "Standalone 4B")
print(f"--> Draft/Target Latency Ratio: {t_draft / t_target:.2f} (need <= 0.20 for big speedups)\n")

for k in [2, 3, 5, 8]:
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
    acc_pct = (accepted / max(total, 1)) * 100
    print(f"Speculative K={k}    | {last.generation_tps:6.2f} tok/s | From Draft: {accepted:3d}/{total} ({acc_pct:4.1f}%)")
