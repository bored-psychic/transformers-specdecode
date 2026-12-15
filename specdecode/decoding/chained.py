import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from specdecode.frspec import PrunedLMHead
from specdecode.heads.chained import ChainedEagleHydraHead, forward_with_taps
from specdecode.heads.common import project_lm_head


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
