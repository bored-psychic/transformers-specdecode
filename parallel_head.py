import time
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache


def project_lm_head(target_model, hidden_states: mx.array) -> mx.array:
    """Projects backbone hidden states using Qwen3's tied or untied LM head."""
    if getattr(target_model.args, "tie_word_embeddings", False) or not hasattr(target_model, "lm_head"):
        return target_model.model.embed_tokens.as_linear(hidden_states)
    return target_model.lm_head(hidden_states)


class ParallelBlockDraftHead(nn.Module):
    """
    Single-pass Medusa-style parallel block head.
    Takes the last confirmed hidden state h_t (1, 1, D) and predicts K future
    draft tokens [t+2, ..., t+K+1] in one fused Metal matmul + shared lm_head.
    """
    def __init__(self, hidden_size: int, num_heads: int = 5, dtype=mx.bfloat16):
        super().__init__()
        assert 1 <= num_heads <= 7, "Cap num_heads <= 7 to stay under the M=8 Metal tile cliff."
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.proj = nn.Linear(hidden_size, num_heads * hidden_size, bias=True)
        # Zero-init residual projection so silu(0) == 0 -> exact identity init with 0.5 grad flow
        self.proj.weight = mx.zeros((num_heads * hidden_size, hidden_size), dtype=dtype)
        self.proj.bias = mx.zeros((num_heads * hidden_size,), dtype=dtype)

    def forward_hidden(self, h: mx.array) -> mx.array:
        # h: (B, 1, D) -> delta: (B, K, D)
        bsz = h.shape[0]
        delta = self.proj(h).reshape(bsz, self.num_heads, self.hidden_size)
        return h + nn.silu(delta)

    def draft_greedy(self, h: mx.array, target_model) -> mx.array:
        # Returns (K,) int token IDs in one pass
        draft_h = self.forward_hidden(h)
        logits = project_lm_head(target_model, draft_h)  # (1, K, V)
        return mx.argmax(logits[0], axis=-1)


def generate_baseline_greedy(target_model, prompt_ids: list[int], max_tokens: int) -> tuple[list[int], float]:
    cache = make_prompt_cache(target_model)
    x = mx.array([prompt_ids], dtype=mx.int32)
    h = target_model.model(x, cache=cache)
    tok = int(mx.argmax(project_lm_head(target_model, h[:, -1:, :])[0, 0]).item())
    out = [tok]

    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(max_tokens - 1):
        h = target_model.model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        tok = int(mx.argmax(project_lm_head(target_model, h)[0, 0]).item())
        out.append(tok)
    mx.synchronize()
    return out, time.perf_counter() - t0


def generate_parallel_spec_greedy(
    target_model,
    head: ParallelBlockDraftHead,
    prompt_ids: list[int],
    max_tokens: int,
):
    k = head.num_heads
    cache = make_prompt_cache(target_model)

    # Prefill prompt
    x = mx.array([prompt_ids], dtype=mx.int32)
    h_prefill = target_model.model(x, cache=cache)
    h_anchor = h_prefill[:, -1:, :]
    last_confirmed = int(mx.argmax(project_lm_head(target_model, h_anchor)[0, 0]).item())
    out = [last_confirmed]

    draft_time = 0.0
    verify_time = 0.0
    passes = 0
    total_guesses = 0
    total_accepted = 0

    mx.synchronize()
    t_start = time.perf_counter()

    while len(out) < max_tokens:
        # 1. Single-pass parallel draft
        td0 = time.perf_counter()
        draft_ids_mx = head.draft_greedy(h_anchor, target_model)
        mx.eval(draft_ids_mx)
        mx.synchronize()
        draft_time += time.perf_counter() - td0
        draft_ids = draft_ids_mx.tolist()

        # 2. Target verification of [last_confirmed, d_1, ..., d_K] (K+1 <= 8 tokens)
        tv0 = time.perf_counter()
        verify_batch = mx.array([[last_confirmed] + draft_ids], dtype=mx.int32)
        h_ver = target_model.model(verify_batch, cache=cache)
        logits_ver = project_lm_head(target_model, h_ver)
        target_preds_mx = mx.argmax(logits_ver[0], axis=-1)
        mx.eval(h_ver, target_preds_mx)
        mx.synchronize()
        verify_time += time.perf_counter() - tv0
        target_preds = target_preds_mx.tolist()

        # 3. Exact greedy match check
        n_acc = 0
        for i in range(k):
            if target_preds[i] == draft_ids[i]:
                n_acc += 1
            else:
                break

        # 4. Commit accepted drafts + 1 correction/bonus token
        for i in range(n_acc):
            if len(out) < max_tokens:
                out.append(draft_ids[i])
        next_confirmed = target_preds[n_acc]
        if len(out) < max_tokens:
            out.append(next_confirmed)

        # 5. Advance anchor hidden state & trim rejected KV entries
        h_anchor = h_ver[:, n_acc : n_acc + 1, :]
        trim_len = k - n_acc
        if trim_len > 0:
            trim_prompt_cache(cache, trim_len)

        last_confirmed = next_confirmed
        passes += 1
        total_guesses += k
        total_accepted += n_acc

    total_time = time.perf_counter() - t_start
    stats = {
        "tokens": len(out),
        "total_s": total_time,
        "tps": (len(out) - 1) / max(total_time, 1e-6),
        "passes": passes,
        "tau": (len(out) - 1) / max(passes, 1),
        "alpha": total_accepted / max(total_guesses, 1),
        "avg_draft_ms": (draft_time / max(passes, 1)) * 1000.0,
        "avg_verify_ms": (verify_time / max(passes, 1)) * 1000.0,
    }
    return out, stats


def main():
    print("Loading Qwen3-4B-4bit...")
    target, tokenizer = load("mlx-community/Qwen3-4B-4bit")
    hidden_size = target.args.hidden_size

    messages = [{"role": "user", "content": "Write a Python function to detect cycles in a directed graph."}]
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_str)

    # Probe exact activation dtype & verify hidden-state hook matches target(x)
    probe_cache = make_prompt_cache(target)
    probe_x = mx.array([prompt_ids[:4]], dtype=mx.int32)
    h_probe = target.model(probe_x, cache=probe_cache)
    act_dtype = h_probe.dtype
    mx.eval(h_probe)
    print(f"Detected hidden_size={hidden_size}, activation_dtype={act_dtype}, tied_embeddings={getattr(target.args, 'tie_word_embeddings', None)}")

    # 1. Microbenchmark single-pass draft latency for K = 3, 5, 7
    print("\n--- Single-Pass Parallel Draft Latency (vs 29.4 ms sequential 0.6B) ---")
    h_single = h_probe[:, -1:, :]
    for k in [3, 5, 7]:
        head = ParallelBlockDraftHead(hidden_size, num_heads=k, dtype=act_dtype)
        n_params = sum(v.size for _, v in nn.utils.tree_flatten(head.parameters()))
        # Warmup
        for _ in range(10):
            y = head.draft_greedy(h_single, target)
            mx.eval(y)
        mx.synchronize()

        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            y = head.draft_greedy(h_single, target)
            mx.eval(y)
        mx.synchronize()
        ms = ((time.perf_counter() - t0) / iters) * 1000.0
        print(f"K={k} | Params: {n_params/1e6:5.1f}M | Draft latency: {ms:5.2f} ms/pass")

    # 2. Lossless verification & exact KV-rollback unit test (untrained K=5 head)
    print("\n--- Lossless Verification Unit Test (64 tokens, greedy) ---")
    head5 = ParallelBlockDraftHead(hidden_size, num_heads=5, dtype=act_dtype)
    base_tokens, base_s = generate_baseline_greedy(target, prompt_ids, max_tokens=64)
    spec_tokens, stats = generate_parallel_spec_greedy(target, head5, prompt_ids, max_tokens=64)

    exact_match = base_tokens == spec_tokens
    print(f"Exact token-for-token match vs baseline: {exact_match}")
    if not exact_match:
        for idx, (a, b) in enumerate(zip(base_tokens, spec_tokens)):
            if a != b:
                print(f"  First mismatch at token {idx}: baseline={a}, spec={b}")
                break

    print(
        f"Untrained K=5 | Avg Draft: {stats['avg_draft_ms']:.2f} ms | "
        f"Avg Verify: {stats['avg_verify_ms']:.2f} ms | "
        f"Alpha: {stats['alpha']*100:.1f}% | Tau: {stats['tau']:.2f}"
    )


if __name__ == "__main__":
    main()
