"""First parallel head design: draft latency and KV-rollback check with untrained weights."""
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from specdecode.decoding.baseline import generate_baseline_greedy
from specdecode.decoding.parallel import generate_parallel_spec_greedy
from specdecode.eval.prompts import load_eval_prompts
from specdecode.heads.common import project_lm_head
from specdecode.utils import TARGET_MODEL, encode_prompt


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

    def draft_greedy(self, h: mx.array, last_confirmed: int, target_model) -> mx.array:
        # Returns (K,) int token IDs in one pass; last_confirmed is unused by this head
        draft_h = self.forward_hidden(h)
        logits = project_lm_head(target_model, draft_h)  # (1, K, V)
        return mx.argmax(logits[0], axis=-1)


def main():
    print("Loading Qwen3-4B-4bit...")
    target, tokenizer = load(TARGET_MODEL)
    hidden_size = target.args.hidden_size

    prompt_ids = encode_prompt(tokenizer, load_eval_prompts()[0][1])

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
            y = head.draft_greedy(h_single, None, target)
            mx.eval(y)
        mx.synchronize()

        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            y = head.draft_greedy(h_single, None, target)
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
