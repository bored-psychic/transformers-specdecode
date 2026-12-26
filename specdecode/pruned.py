"""Depth-pruned, LoRA-healed Qwen3-0.6B drafter: loading and decoding.

Healing is quantization-aware. Merging an ordinary LoRA back into 4-bit weights rounds most of it away
(probe/fuse_formats_20L.json), so training runs on the same 4-bit, group-32 weights that inference uses."""
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from specdecode.decoding.chained import NGramLookup
from specdecode.utils import DRAFT_MODEL, ROOT

# Order in which probe/layer_probe.py removed layers (cheapest first, chosen on training sequences only).
DROP_ORDER = [8, 14, 24, 7, 13, 15, 22, 16, 9, 12, 27, 6, 3, 5, 23, 26]
RANK, SCALE = 16, 2.0
BITS, GROUP = 4, 32


class QATLoRALinear(nn.Module):
    """Linear layer with weight round(W + scale * B^T A^T) on the 4-bit grid; gradients skip the rounding."""

    def __init__(self, base: nn.QuantizedLinear):
        super().__init__()
        self.weight = mx.dequantize(base.weight, base.scales, base.biases, group_size=base.group_size, bits=base.bits)
        out_dims, in_dims = self.weight.shape
        bound = 1 / in_dims ** 0.5
        self.lora_a = mx.random.uniform(-bound, bound, (in_dims, RANK))
        self.lora_b = mx.zeros((RANK, out_dims))

    def merged(self):
        return self.weight.astype(mx.float32) + SCALE * (self.lora_b.T @ self.lora_a.T)

    def __call__(self, x):
        w = self.merged()
        q = mx.dequantize(*mx.quantize(w.astype(x.dtype), GROUP, BITS), group_size=GROUP, bits=BITS)
        w = w + mx.stop_gradient(q.astype(mx.float32) - w)
        return x @ w.astype(x.dtype).T

    def fuse(self, dtype):
        out_dims, in_dims = self.weight.shape
        lin = nn.Linear(in_dims, out_dims, bias=False)
        lin.weight = self.merged().astype(dtype)
        return nn.QuantizedLinear.from_linear(lin, GROUP, BITS)


def kept_layers(depth: int) -> list[int]:
    return [i for i in range(28) if i not in DROP_ORDER[:28 - depth]]


def adapter_path(depth: int) -> Path:
    return ROOT / "checkpoints" / f"pruned_{depth}L_qat_lora.safetensors"


def build_drafter(depth: int, lora: bool = False):
    model, _ = load(DRAFT_MODEL)
    model.model.layers = [model.model.layers[i] for i in kept_layers(depth)]
    model.freeze()
    if lora:
        for layer in model.model.layers:
            layer.update_modules(nn.utils.tree_unflatten(
                [(n, QATLoRALinear(m)) for n, m in layer.named_modules() if isinstance(m, nn.QuantizedLinear)]))
        for m in model.modules():
            if isinstance(m, QATLoRALinear):
                m.freeze()
                m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
    return model


def fuse(model):
    """Replaces the training layers with plain 4-bit ones, so healing adds no kernels at inference."""
    dtype = model.model.norm.weight.dtype
    merged = [(name, m.fuse(dtype)) for name, m in model.named_modules() if isinstance(m, QATLoRALinear)]
    model.update_modules(nn.utils.tree_unflatten(merged))
    mx.eval(model.parameters())
    return model


def load_healed(depth: int):
    model = build_drafter(depth, lora=True)
    model.load_weights(str(adapter_path(depth)), strict=False)
    return fuse(model)


def pick(logits: mx.array, temp: float) -> mx.array:
    return mx.argmax(logits, axis=-1) if temp == 0 else mx.random.categorical(logits.astype(mx.float32) / temp)


def generate_baseline(target, prompt: list[int], max_tokens: int, temp: float = 0.0):
    cache = make_prompt_cache(target)
    tok = int(pick(target(mx.array([prompt]), cache=cache)[0, -1], temp).item())
    out, steps = [tok], []
    for _ in range(max_tokens - 1):
        t = time.perf_counter()
        tok = int(pick(target(mx.array([[tok]]), cache=cache)[0, -1], temp).item())
        steps.append(time.perf_counter() - t)
        out.append(tok)
    return out, {"tps": len(steps) / sum(steps), "tau": 1.0, "draft_ms": 0.0, "verify_ms": 1000 * sum(steps) / len(steps)}


def generate_pruned_spec(target, draft, head, prompt: list[int], max_tokens: int, k: int = 7, gate: float = 0.0,
                         ngram: bool = False, temp: float = 0.0):
    """Speculative decoding with a chain draft of at most k <= 7 tokens (M <= 8 verify tile).

    Every emitted token is the target's own pick (argmax, or a sample at temp > 0) given the text so far.
    A draft token only counts when it equals that pick, so the output distribution is the target's."""
    assert 1 <= k <= 7
    cache, dcache = make_prompt_cache(target), make_prompt_cache(draft)
    tok = int(pick(target(mx.array([prompt]), cache=cache)[0, -1], temp).item())
    mx.eval(draft.model(mx.array([prompt]), cache=dcache))
    seq, start, in_draft = prompt + [tok], len(prompt), len(prompt)
    lookup = NGramLookup(seq) if ngram else None
    draft_s, verify_s, drafted, accepted, hits = [], [], 0, 0, 0

    while len(seq) - start < max_tokens:
        t0 = time.perf_counter()
        ids = lookup.lookup(k) if ngram else None
        if ids:
            hits += 1
        else:
            x, toks = mx.array([seq[in_draft:]]), []
            for _ in range(k):
                logits = head(draft.model(x, cache=dcache)[:, -1:])
                x = head.vocab_ids[mx.argmax(logits, axis=-1)]
                toks.append(x)
                if gate > 0:
                    conf = mx.softmax(logits.astype(mx.float32), axis=-1).max()
                    mx.eval(x, conf)
                    if conf.item() < gate:
                        break
            ids = mx.concatenate(toks, axis=1)[0].tolist()
            in_draft = len(seq) + len(ids) - 1
        t1 = time.perf_counter()
        picks = pick(target(mx.array([[seq[-1]] + ids]), cache=cache)[0], temp).tolist()
        n = 0
        while n < len(ids) and picks[n] == ids[n]:
            n += 1
        new = ids[:n] + [picks[n]]
        for c in cache:
            c.trim(len(ids) - n)
        stale = in_draft - (len(seq) + n)
        if stale > 0:
            for c in dcache:
                c.trim(stale)
            in_draft -= stale
        seq += new
        if ngram:
            lookup.extend(new)
        draft_s.append(t1 - t0)
        verify_s.append(time.perf_counter() - t1)
        drafted += len(ids)
        accepted += n

    passes, n_tok = len(draft_s), len(seq) - start - 1
    return seq[start:], {
        "tps": n_tok / (sum(draft_s) + sum(verify_s)), "tau": n_tok / passes,
        "draft_ms": 1000 * sum(draft_s) / passes, "verify_ms": 1000 * sum(verify_s) / passes,
        "mean_k": drafted / passes, "accept_rate": accepted / drafted, "ngram_rate": hits / passes,
    }
