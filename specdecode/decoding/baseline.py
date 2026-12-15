import time

import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache

from specdecode.heads.common import project_lm_head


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
