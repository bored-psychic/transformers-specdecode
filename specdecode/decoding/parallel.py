import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from specdecode.frspec import PrunedLMHead
from specdecode.heads.common import project_lm_head
from specdecode.heads.token_conditioned import FastInferenceHead


def generate_parallel_spec_greedy(
    target_model,
    head,
    prompt_ids: list[int],
    max_tokens: int,
):
    """head needs num_heads and draft_greedy(h_anchor, last_confirmed, target_model)."""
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


def generate_frspec_straight_greedy(
    target_model,
    fast_head: FastInferenceHead,
    pruned_lm: PrunedLMHead,
    prompt_ids: list[int],
    max_tokens: int,
):
    k = fast_head.active_heads
    cache = make_prompt_cache(target_model)

    x = mx.array([prompt_ids], dtype=mx.int32)
    h_prefill = target_model.model(x, cache=cache)
    h_anchor = h_prefill[:, -1:, :]
    last_confirmed = int(mx.argmax(project_lm_head(target_model, h_anchor)[0, 0]).item())
    out = [last_confirmed]

    draft_time = verify_time = 0.0
    passes = total_acc = 0

    mx.synchronize()
    t_start = time.perf_counter()

    while len(out) < max_tokens:
        td0 = time.perf_counter()
        e_2d = target_model.model.embed_tokens(mx.array([last_confirmed], dtype=mx.int32))
        draft_h = fast_head.forward_hidden(h_anchor[:, 0, :], e_2d)
        sub_logits = pruned_lm(draft_h)[0]  # (K, V_sub)
        draft_ids_mx = pruned_lm.vocab_ids[mx.argmax(sub_logits, axis=-1)]
        mx.eval(draft_ids_mx)
        mx.synchronize()
        draft_time += time.perf_counter() - td0
        draft_ids = draft_ids_mx.tolist()

        tv0 = time.perf_counter()
        verify_batch = mx.array([[last_confirmed] + draft_ids], dtype=mx.int32)
        h_ver = target_model.model(verify_batch, cache=cache)
        target_preds_mx = mx.argmax(project_lm_head(target_model, h_ver)[0], axis=-1)
        mx.eval(h_ver, target_preds_mx)
        mx.synchronize()
        verify_time += time.perf_counter() - tv0
        target_preds = target_preds_mx.tolist()

        n_acc = 0
        for i in range(k):
            if target_preds[i] == draft_ids[i]:
                n_acc += 1
            else:
                break

        for i in range(n_acc):
            if len(out) < max_tokens:
                out.append(draft_ids[i])
        next_confirmed = target_preds[n_acc]
        if len(out) < max_tokens:
            out.append(next_confirmed)

        h_anchor = h_ver[:, n_acc : n_acc + 1, :]
        if k - n_acc > 0:
            trim_prompt_cache(cache, k - n_acc)

        last_confirmed = next_confirmed
        passes += 1
        total_acc += n_acc

    total_s = time.perf_counter() - t_start
    return out, {
        "tps": (len(out) - 1) / max(total_s, 1e-6),
        "tau": (len(out) - 1) / max(passes, 1),
        "avg_draft_ms": (draft_time / max(passes, 1)) * 1000.0,
        "avg_verify_ms": (verify_time / max(passes, 1)) * 1000.0,
    }
