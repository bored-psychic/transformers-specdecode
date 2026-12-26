"""Quality and latency of different ways to store a healed drafter (20L, one-epoch adapter)."""
import json
import statistics as st
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, "scripts")
from heal_pruned_drafter import evaluate, teacher_cache
from specdecode.frspec import PrunedLMHead
from specdecode.pruned import adapter_path, build_drafter
from specdecode.utils import DATA_PATH, ROOT, VOCAB_PATH, load_records, split_records

depth = int(sys.argv[1]) if len(sys.argv) > 1 else 20
vnp = np.load(VOCAB_PATH)
vocab = mx.array(vnp)
val = teacher_cache(split_records(load_records(DATA_PATH))[1], vocab, ROOT / "checkpoints" / "teacher_top64_val.safetensors")


def ms_per_token(model, head):
    cache = make_prompt_cache(model)
    mx.eval(model.model(mx.arange(40)[None], cache=cache))
    x, times = mx.array([[100]]), []
    for _ in range(14):
        t = time.perf_counter()
        for _ in range(4):
            x = head.vocab_ids[mx.argmax(head(model.model(x, cache=cache)), axis=-1)]
        mx.eval(x)
        times.append(1000 * (time.perf_counter() - t) / 4)
    return st.median(times[3:])


def make(bits, group):
    m = build_drafter(depth, lora=True)
    m.load_weights(str(adapter_path(depth)), strict=False)
    if bits:
        new = []
        for name, l in m.named_modules():
            if hasattr(l, "lora_a"):
                f = l.fuse(dequantize=True)
                new.append((name, nn.QuantizedLinear.from_linear(f, group, bits) if bits < 16 else f))
        m.update_modules(nn.utils.tree_unflatten(new))
    mx.eval(m.parameters())
    return m


rows = []
for bits, group in [(None, 0), (4, 64), (4, 32), (5, 64), (6, 64), (8, 64)]:
    m = make(bits, group)
    head = PrunedLMHead(m, vocab)
    q, ms = evaluate(m, head, val, vnp), ms_per_token(m, head)
    name = "LoRA kept separate" if bits is None else f"{bits}-bit, group {group}"
    rows.append({"format": name, "ms": round(ms, 2), **{k: round(v, 3) for k, v in q.items()}})
    print(rows[-1], flush=True)
    del m, head
    mx.clear_cache()
(ROOT / "probe" / f"fuse_formats_{depth}L.json").write_text(json.dumps(rows, indent=1))
