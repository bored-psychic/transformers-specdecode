import time
from collections import Counter
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache


def project_lm_head(target_model, hidden_states: mx.array) -> mx.array:
    """Projects hidden states to full vocabulary logits using Qwen3's frozen LM head."""
    if getattr(target_model.args, "tie_word_embeddings", False) or not hasattr(target_model, "lm_head"):
        return target_model.model.embed_tokens.as_linear(hidden_states)
    return target_model.lm_head(hidden_states)


def build_frspec_vocab(records: list[dict], vocab_size: int, keep_k: int = 16384) -> np.ndarray:
    """Selects top frequent tokens strictly from training records, padded with lowest BPE IDs."""
    counts = Counter()
    for rec in records:
        counts.update(rec["gen_ids"])
        counts.update(rec["prompt_ids"])

    selected = [tok for tok, _ in counts.most_common(keep_k)]
    seen = set(selected)
    for tok in range(vocab_size):
        if len(selected) >= keep_k:
            break
        if tok not in seen:
            selected.append(tok)
            seen.add(tok)

    return np.array(selected, dtype=np.int32)


class PrunedLMHead:
    """FR-Spec pruned 4-bit output projection over a frequent token subset."""
    def __init__(self, target_model, vocab_ids: mx.array):
        self.vocab_ids = vocab_ids
        if getattr(target_model.args, "tie_word_embeddings", False) or not hasattr(target_model, "lm_head"):
            src = target_model.model.embed_tokens
        else:
            src = target_model.lm_head

        self.is_quantized = hasattr(src, "scales")
        self.weight = mx.take(src.weight, vocab_ids, axis=0)
        if self.is_quantized:
            self.scales = mx.take(src.scales, vocab_ids, axis=0)
            self.biases = mx.take(src.biases, vocab_ids, axis=0)
            self.group_size = src.group_size
            self.bits = src.bits
            mx.eval(self.weight, self.scales, self.biases, self.vocab_ids)
        else:
            mx.eval(self.weight, self.vocab_ids)

    def __call__(self, h: mx.array) -> mx.array:
        if self.is_quantized:
            return mx.quantized_matmul(
                h,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        return h @ self.weight.T


class LayerTapWrapper(nn.Module):
    """Transparent forward hook on a single Qwen3 layer to capture intermediate hidden states."""
    def __init__(self, layer: nn.Module, tap_idx: int, tap_ctx: dict):
        super().__init__()
        self.layer = layer
        object.__setattr__(self, "_tap_idx", tap_idx)
        object.__setattr__(self, "_tap_ctx", tap_ctx)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "layer" in self:
                return getattr(self["layer"], name)
            raise

    def __call__(self, *args, **kwargs):
        out = self.layer(*args, **kwargs)
        if self._tap_ctx["active"]:
            self._tap_ctx["taps"][self._tap_idx] = out
        return out


def install_layer_taps(target_model) -> tuple[dict, list[int]]:
    """Wraps early and mid layers of Qwen3 without altering KVCache or native RoPE."""
    n_layers = len(target_model.model.layers)
    tap_indices = [2, n_layers // 2]
    tap_ctx = {"active": False, "taps": {}}
    for idx in tap_indices:
        if not isinstance(target_model.model.layers[idx], LayerTapWrapper):
            target_model.model.layers[idx] = LayerTapWrapper(
                target_model.model.layers[idx], idx, tap_ctx
            )
    return tap_ctx, tap_indices


def forward_with_taps(target_model, x: mx.array, tap_ctx: dict, tap_indices: list[int], cache=None):
    """Runs target.model(x, cache) and returns (h_early, h_mid, h_final)."""
    tap_ctx["taps"].clear()
    tap_ctx["active"] = True
    try:
        h_final = target_model.model(x, cache=cache)
        h_early = tap_ctx["taps"][tap_indices[0]]
        h_mid = tap_ctx["taps"][tap_indices[1]]
    finally:
        tap_ctx["active"] = False
        tap_ctx["taps"].clear()
    return h_early, h_mid, h_final


class ChainedEagleHydraHead(nn.Module):
    """
    Multi-layer fused, sequentially chained feature-level draft head (~23.1M params).
    - Fuses early, mid, and final target hidden states into an initial recurrent state.
    - Autoregressively updates (h_cur, s_cur) up to K=7 steps (full M=8 Metal tile).
    - Uses small Gaussian init (std=0.01) on to_hidden to avoid dead step-0 gradients.
    """
    def __init__(
        self,
        hidden_size: int,
        state_dim: int = 1024,
        max_steps: int = 7,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.state_dim = state_dim
        self.max_steps = max_steps

        # Multi-layer anchor fusion
        self.norm_l1 = nn.RMSNorm(hidden_size)
        self.norm_l2 = nn.RMSNorm(hidden_size)
        self.norm_l3 = nn.RMSNorm(hidden_size)
        self.fuse_layers = nn.Linear(3 * hidden_size, state_dim, bias=True)

        # Per-step recurrent cell
        self.norm_h = nn.RMSNorm(hidden_size)
        self.norm_e = nn.RMSNorm(hidden_size)
        self.step_in = nn.Linear(2 * hidden_size, state_dim, bias=True)
        self.step_emb = nn.Embedding(max_steps, state_dim)
        self.step_emb.weight = mx.zeros((max_steps, state_dim), dtype=mx.float32)

        self.gru_zr = nn.Linear(2 * state_dim, 2 * state_dim, bias=True)
        self.gru_cand = nn.Linear(2 * state_dim, state_dim, bias=True)

        self.norm_s = nn.RMSNorm(state_dim)
        self.mid = nn.Linear(state_dim, state_dim, bias=True)
        self.drop = nn.Dropout(dropout)

        # Near-identity residual start without blocking step-0 backprop
        self.to_hidden = nn.Linear(state_dim, hidden_size, bias=True)
        self.to_hidden.weight = mx.random.normal((hidden_size, state_dim), dtype=mx.float32) * 0.01
        self.to_hidden.bias = mx.zeros((hidden_size,), dtype=mx.float32)

    def init_state(self, h_early: mx.array, h_mid: mx.array, h_final: mx.array) -> mx.array:
        x = mx.concatenate(
            [self.norm_l1(h_early), self.norm_l2(h_mid), self.norm_l3(h_final)],
            axis=-1,
        )
        return self.drop(nn.silu(self.fuse_layers(x)))

    def step(self, h_cur: mx.array, s_cur: mx.array, e_tok: mx.array, step_idx: int):
        u = self.step_in(mx.concatenate([self.norm_h(h_cur), self.norm_e(e_tok)], axis=-1))
        u = u + self.step_emb.weight[step_idx]

        su = mx.concatenate([s_cur, u], axis=-1)
        zr = mx.sigmoid(self.gru_zr(su))
        z = zr[..., : self.state_dim]
        r = zr[..., self.state_dim :]

        cand = nn.silu(self.gru_cand(mx.concatenate([r * s_cur, u], axis=-1)))
        s_next = (1.0 - z) * s_cur + z * cand

        s_mid = s_next + self.drop(nn.silu(self.mid(self.norm_s(s_next))))
        h_next = h_cur + self.to_hidden(s_mid)
        return h_next, s_next


def make_compiled_drafter(
    head: ChainedEagleHydraHead,
    target_model,
    pruned_lm: PrunedLMHead,
    num_steps: int,
):
    """Compiles the K-step recurrent draft rollout into a fused MLX graph for static shapes."""
    head.eval()
    embed = target_model.model.embed_tokens

    @mx.compile
    def _draft_fn(h_e: mx.array, h_m: mx.array, h_f: mx.array, last_tok: mx.array) -> mx.array:
        s_cur = head.init_state(h_e, h_m, h_f)
        h_cur = h_f
        tok_mx = last_tok
        draft_tokens = []
        for j in range(num_steps):
            e_tok = embed(tok_mx)
            h_cur, s_cur = head.step(h_cur, s_cur, e_tok, j)
            sub_logits = pruned_lm(h_cur)
            tok_mx = pruned_lm.vocab_ids[mx.argmax(sub_logits, axis=-1)]
            draft_tokens.append(tok_mx[0])
        return mx.stack(draft_tokens)

    return _draft_fn


class NGramLookup:
    """O(1) 3-gram / 4-gram suffix matcher over prompt + confirmed generation history."""
    def __init__(self, initial_tokens: list[int], max_n: int = 4, min_n: int = 3):
        self.max_n = max_n
        self.min_n = min_n
        self.history = list(initial_tokens)
        self.index: dict[tuple[int, ...], int] = {}
        self._index_range(0, len(self.history))

    def _index_range(self, start_end_pos: int, new_len: int):
        for end in range(max(self.min_n, start_end_pos), new_len):
            for n in range(self.min_n, self.max_n + 1):
                if end >= n:
                    self.index[tuple(self.history[end - n : end])] = end

    def extend(self, new_tokens: list[int]):
        old_len = len(self.history)
        self.history.extend(new_tokens)
        self._index_range(old_len, len(self.history))

    def lookup(self, num_steps: int, min_draft: int = 2) -> list[int] | None:
        L = len(self.history)
        for n in range(self.max_n, self.min_n - 1, -1):
            if L < n:
                continue
            next_pos = self.index.get(tuple(self.history[L - n : L]))
            if next_pos is not None and next_pos < L:
                cand = self.history[next_pos : min(next_pos + num_steps, L)]
                if len(cand) >= min_draft:
                    return cand
        return None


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


def generate_chained_spec_greedy(
    target_model,
    draft_fn,
    tap_ctx: dict,
    tap_indices: list[int],
    prompt_ids: list[int],
    max_tokens: int,
    num_steps: int = 7,
    use_ngram: bool = False,
):
    assert 1 <= num_steps <= 7, "Keep num_steps <= 7 to stay under the M=8 Metal tile cliff."
    cache = make_prompt_cache(target_model)

    x = mx.array([prompt_ids], dtype=mx.int32)
    h_e, h_m, h_f = forward_with_taps(target_model, x, tap_ctx, tap_indices, cache=cache)
    a_e = h_e[:, -1, :]
    a_m = h_m[:, -1, :]
    a_f = h_f[:, -1, :]
    last_confirmed = int(mx.argmax(project_lm_head(target_model, a_f[:, None, :])[0, 0]).item())
    out = [last_confirmed]

    ngram = NGramLookup(prompt_ids + out, max_n=4, min_n=3) if use_ngram else None
    draft_time = verify_time = 0.0
    passes = total_acc = total_guesses = ngram_hits = 0

    mx.synchronize()
    t_start = time.perf_counter()

    while len(out) < max_tokens:
        # 1. Zero-cost N-gram lookup (when enabled) with compiled neural head fallback
        td0 = time.perf_counter()
        draft_ids = ngram.lookup(num_steps, min_draft=2) if ngram is not None else None
        if draft_ids is not None:
            ngram_hits += 1
            draft_time += time.perf_counter() - td0
        else:
            last_tok_mx = mx.array([last_confirmed], dtype=mx.int32)
            draft_ids_mx = draft_fn(a_e, a_m, a_f, last_tok_mx)
            mx.eval(draft_ids_mx)
            mx.synchronize()
            draft_time += time.perf_counter() - td0
            draft_ids = draft_ids_mx.tolist()

        cur_k = len(draft_ids)

        # 2. Native single-tile M=(cur_k + 1) <= 8 verification with layer taps
        tv0 = time.perf_counter()
        verify_batch = mx.array([[last_confirmed] + draft_ids], dtype=mx.int32)
        ve, vm, vf = forward_with_taps(target_model, verify_batch, tap_ctx, tap_indices, cache=cache)
        target_preds_mx = mx.argmax(project_lm_head(target_model, vf)[0], axis=-1)
        mx.eval(ve, vm, vf, target_preds_mx)
        mx.synchronize()
        verify_time += time.perf_counter() - tv0
        target_preds = target_preds_mx.tolist()

        # 3. Exact greedy prefix match
        n_acc = 0
        for i in range(cur_k):
            if target_preds[i] == draft_ids[i]:
                n_acc += 1
            else:
                break

        committed = []
        for i in range(n_acc):
            if len(out) < max_tokens:
                out.append(draft_ids[i])
                committed.append(draft_ids[i])
        next_confirmed = target_preds[n_acc]
        if len(out) < max_tokens:
            out.append(next_confirmed)
            committed.append(next_confirmed)

        if ngram is not None and committed:
            ngram.extend(committed)

        # 4. Advance multi-layer anchor & trim rejected KV entries
        a_e = ve[:, n_acc, :]
        a_m = vm[:, n_acc, :]
        a_f = vf[:, n_acc, :]
        trim_len = cur_k - n_acc
        if trim_len > 0:
            trim_prompt_cache(cache, trim_len)

        last_confirmed = next_confirmed
        passes += 1
        total_acc += n_acc
        total_guesses += cur_k

    total_s = time.perf_counter() - t_start
    return out, {
        "tps": (len(out) - 1) / max(total_s, 1e-6),
        "tau": (len(out) - 1) / max(passes, 1),
        "alpha": total_acc / max(total_guesses, 1),
        "avg_draft_ms": (draft_time / max(passes, 1)) * 1000.0,
        "avg_verify_ms": (verify_time / max(passes, 1)) * 1000.0,
        "ngram_rate": (ngram_hits / max(passes, 1)) * 100.0,
    }
