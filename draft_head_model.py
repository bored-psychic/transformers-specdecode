import time
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache


def project_lm_head(target_model, hidden_states: mx.array) -> mx.array:
    """Projects hidden states to vocabulary logits using Qwen3's frozen LM head."""
    if getattr(target_model.args, "tie_word_embeddings", False) or not hasattr(target_model, "lm_head"):
        return target_model.model.embed_tokens.as_linear(hidden_states)
    return target_model.lm_head(hidden_states)


class TokenConditionedDraftHead(nn.Module):
    """
    Single-pass parallel block draft head (~19.4M params at K=5).
    Fuses the anchor hidden state h_t with the embedding of the last confirmed
    token y_{t+1} to predict the next K tokens [y_{t+2}, ..., y_{t+K+1}] in one pass.
    """
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 5,
        bottleneck_dim: int = 1024,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert 1 <= num_heads <= 7, "Cap num_heads <= 7 to stay under the M=8 Metal tile cliff."
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.bottleneck_dim = bottleneck_dim

        self.norm_h = nn.RMSNorm(hidden_size)
        self.norm_e = nn.RMSNorm(hidden_size)
        self.fuse = nn.Linear(2 * hidden_size, bottleneck_dim, bias=True)
        self.norm_c = nn.RMSNorm(bottleneck_dim)
        self.mid = nn.Linear(bottleneck_dim, bottleneck_dim, bias=True)
        self.drop = nn.Dropout(dropout)
        self.head_proj = nn.Linear(bottleneck_dim, num_heads * hidden_size, bias=True)

        # Zero-init output projection so each head starts safely on the residual manifold
        self.head_proj.weight = mx.zeros((num_heads * hidden_size, bottleneck_dim), dtype=mx.float32)
        self.head_proj.bias = mx.zeros((num_heads * hidden_size,), dtype=mx.float32)

    def __call__(self, h: mx.array, e: mx.array) -> mx.array:
        # h, e: (..., D) -> returns (..., K, D) in float32
        h_f = h.astype(mx.float32)
        e_f = e.astype(mx.float32)
        x = mx.concatenate([self.norm_h(h_f), self.norm_e(e_f)], axis=-1)
        ctx = self.drop(nn.silu(self.fuse(x)))
        ctx = ctx + self.drop(nn.silu(self.mid(self.norm_c(ctx))))
        delta = self.head_proj(ctx).reshape(*h_f.shape[:-1], self.num_heads, self.hidden_size)
        return mx.expand_dims(h_f, axis=-2) + delta

    def draft_greedy(self, h_anchor: mx.array, last_confirmed: int, target_model) -> mx.array:
        # Returns (K,) int32 token IDs in one pass
        h_2d = h_anchor[:, 0, :] if h_anchor.ndim == 3 else h_anchor
        e_2d = target_model.model.embed_tokens(mx.array([last_confirmed], dtype=mx.int32))
        draft_h = self(h_2d, e_2d).astype(h_anchor.dtype)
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
    head: TokenConditionedDraftHead,
    prompt_ids: list[int],
    max_tokens: int,
):
    head.eval()
    k = head.num_heads
    cache = make_prompt_cache(target_model)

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
        draft_ids_mx = head.draft_greedy(h_anchor, last_confirmed, target_model)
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

        # 3. Exact greedy prefix match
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

        # 5. Update anchor hidden state & trim rejected KV entries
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
