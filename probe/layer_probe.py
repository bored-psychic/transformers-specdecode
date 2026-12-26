"""Zero-training probe: pruned Qwen3-0.6B (path 1) vs layer-skipping Qwen3-4B (path 2) as drafters.

Layers are chosen on training sequences only (lazy greedy elimination, cost = cross-entropy against
the target's greedy token). Tau, draft ms and verify ms come from real decoding on the 6 eval prompts.
"""
import argparse
import json
import statistics as st
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from specdecode.decoding.baseline import generate_baseline_greedy
from specdecode.eval.prompts import load_eval_prompts
from specdecode.frspec import PrunedLMHead
from specdecode.utils import (DATA_PATH, DRAFT_MODEL, TARGET_MODEL, VOCAB_PATH, clear_mlx_cache, encode_prompt,
                              load_records, split_records)

OUT = Path(__file__).resolve().parent / "results.json"
RESULTS = {}


def save(key, value):
    RESULTS[key] = value
    OUT.write_text(json.dumps(RESULTS, indent=1))


def run_layers(model, x, idxs, mask, cache=None):
    for i in idxs:
        x = model.model.layers[i](x, mask, None if cache is None else cache[i])
    return x


# ---------------------------------------------------------------- calibration / layer selection

def calibration_batch(target, n_seq, length):
    train, _ = split_records(load_records(DATA_PATH))
    rows, starts = [], []
    for domain in sorted({r["domain"] for r in train}):
        picked = [r for r in train if r["domain"] == domain and r["temp"] == 0.0
                  and len(r["prompt_ids"]) + len(r["gen_ids"]) >= length and len(r["prompt_ids"]) < length // 2]
        for r in picked[:n_seq]:
            rows.append((r["prompt_ids"] + r["gen_ids"])[:length])
            starts.append(len(r["prompt_ids"]) - 1)
    ids = mx.array(rows, dtype=mx.int32)
    labels = mx.concatenate([mx.argmax(target(ids[i:i + 1]), axis=-1) for i in range(len(rows))])
    keep = mx.arange(length)[None, :] >= mx.array(starts)[:, None]
    mx.eval(labels, keep)
    return ids, labels, keep


class Scorer:
    """Cost of running `model` with only some layers. shared_kv=True mimics path 2, where the draft
    attends to the full model's KV for past tokens and to its own KV for the current one."""

    def __init__(self, model, head, ids, labels, keep, shared_kv):
        self.model, self.head, self.keep, self.shared_kv = model, head, keep, shared_kv
        lookup = np.full(model.args.vocab_size, -1, dtype=np.int32)
        lookup[np.array(head.vocab_ids)] = np.arange(head.vocab_ids.shape[0])
        local = mx.array(lookup)[labels]
        self.scored = keep & (local >= 0)
        self.local = mx.maximum(local, 0)
        self.n = len(model.model.layers)
        self.x0 = model.model.embed_tokens(ids)
        mx.eval(self.scored, self.local, self.x0)
        if shared_kv:
            t = ids.shape[1]
            causal = mx.tril(mx.ones((t, t), dtype=mx.bool_), k=-1)
            self.mask = mx.concatenate([causal, mx.eye(t, dtype=mx.bool_)], axis=1)
            self.kv, x = [], self.x0
            for layer in model.model.layers:
                _, k, v = self._qkv(layer.self_attn, layer.input_layernorm(x))
                self.kv.append((k, v))
                x = layer(x, "causal", None)
                mx.eval(k, v, x)

    @staticmethod
    def _qkv(a, x):
        b, t, _ = x.shape
        q = a.q_norm(a.q_proj(x).reshape(b, t, a.n_heads, -1)).transpose(0, 2, 1, 3)
        k = a.k_norm(a.k_proj(x).reshape(b, t, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = a.v_proj(x).reshape(b, t, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
        return a.rope(q), a.rope(k), v

    def layer(self, i, x):
        layer = self.model.model.layers[i]
        if not self.shared_kv:
            return layer(x, "causal", None)
        a = layer.self_attn
        q, k, v = self._qkv(a, layer.input_layernorm(x))
        fk, fv = self.kv[i]
        o = mx.fast.scaled_dot_product_attention(
            q, mx.concatenate([fk, k], axis=2), mx.concatenate([fv, v], axis=2), scale=a.scale, mask=self.mask)
        b, _, t, _ = o.shape
        h = x + a.o_proj(o.transpose(0, 2, 1, 3).reshape(b, t, -1))
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def states(self, kept):
        x, out = self.x0, {}
        for i in kept:
            out[i] = x
            x = self.layer(i, x)
            mx.eval(x)
        return out

    def cost(self, x, rest):
        """Returns (cross-entropy, top-1 agreement over all scored positions, misses included)."""
        for i in rest:
            x = self.layer(i, x)
        logits = self.head(self.model.model.norm(x)).astype(mx.float32)
        ce = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, self.local[..., None], axis=-1)[..., 0]
        hit = (mx.argmax(logits, axis=-1) == self.local) & self.scored
        ce, acc = (ce * self.scored).sum() / self.scored.sum(), hit.sum() / self.keep.sum()
        mx.eval(ce, acc)
        return ce.item(), acc.item()

    def subset(self, kept):
        return self.cost(self.x0, kept)

    def greedy_prune(self, targets, width=8):
        kept, snaps = list(range(self.n)), {}
        est = {}
        while len(kept) > min(targets):
            cands = kept if not est else sorted(kept, key=est.get)[:width]
            h = self.states(kept)
            accs = {}
            for i in cands:
                est[i], accs[i] = self.cost(h[i], [j for j in kept if j > i])
            if len(kept) == self.n:
                snaps["single_layer"] = {i: (round(est[i], 4), round(accs[i], 4)) for i in kept}
            drop = min(cands, key=est.get)
            kept.remove(drop)
            print(f"  keep {len(kept):2d}: dropped {drop:2d}  CE {est[drop]:.3f}  top1 {accs[drop]*100:.1f}%", flush=True)
            if len(kept) in targets:
                snaps[len(kept)] = {"kept": list(kept), "ce": est[drop], "top1": accs[drop]}
            clear_mlx_cache()
        return snaps


# ---------------------------------------------------------------- real decoding

def accept(target_tokens, drafts):
    n = 0
    while n < len(drafts) and drafts[n] == target_tokens[n]:
        n += 1
    return n


def spec_decode(target, prompt, max_tokens, k, draft_round):
    """draft_round(last, k) -> (drafts list, verify_fn() -> greedy target tokens, finish_fn(n, bonus))."""
    cache = make_prompt_cache(target)
    tok = int(mx.argmax(target(mx.array([prompt]), cache=cache)[0, -1]).item())
    drafter = draft_round(cache, prompt, tok)
    out, passes, t_draft, t_verify, ds, vs = [tok], 0, 0.0, 0.0, [], []
    mx.synchronize()
    t0 = time.perf_counter()
    while len(out) < max_tokens:
        a = time.perf_counter()
        drafts = drafter.draft(k)
        b = time.perf_counter()
        greedy = drafter.verify()
        n = accept(greedy, drafts)
        drafter.finish(n, greedy[n])
        out += drafts[:n] + [greedy[n]]
        passes += 1
        ds.append(b - a)
        vs.append(time.perf_counter() - b)
        t_draft += ds[-1]
        t_verify += vs[-1]
    total = time.perf_counter() - t0
    return out, {"tps": (len(out) - 1) / total, "tau": (len(out) - 1) / passes,
                 "draft": 1000 * t_draft / passes, "verify": 1000 * t_verify / passes,
                 "draft_med": 1000 * st.median(ds), "verify_med": 1000 * st.median(vs), "passes": passes}


class PrunedDrafter:
    """Path 1: separate small model restricted to `kept` layers with its own KV cache."""

    def __init__(self, target, draft, kept, head, cache, prompt, tok):
        self.target, self.draft_model, self.kept, self.head, self.cache = target, draft, kept, head, cache
        self.dcache = make_prompt_cache(draft)
        x = run_layers(draft, draft.model.embed_tokens(mx.array([prompt])), kept, "causal", self.dcache)
        mx.eval(x)
        self.pending = [tok]

    def draft(self, k):
        x, toks = mx.array([self.pending]), []
        for _ in range(k):
            h = run_layers(self.draft_model, self.draft_model.model.embed_tokens(x), self.kept,
                           "causal" if x.shape[1] > 1 else None, self.dcache)
            x = self.head.vocab_ids[mx.argmax(self.head(self.draft_model.model.norm(h[:, -1:])), axis=-1)]
            toks.append(x)
        self.toks = mx.concatenate(toks, axis=1)
        self.k = k
        return self.toks[0].tolist()

    def verify(self):
        x = mx.concatenate([mx.array([self.pending[-1:]]), self.toks.astype(mx.int32)], axis=1)
        return mx.argmax(self.target(x, cache=self.cache), axis=-1)[0].tolist()

    def finish(self, n, bonus):
        for c in self.cache:
            c.trim(self.k - n)
        for i in self.kept:
            self.dcache[i].trim(max(self.k - 1 - n, 0))
        self.pending = [bonus] if n < self.k else [int(self.toks[0, -1].item()), bonus]


class SkipDrafter:
    """Path 2: the target itself minus some layers, sharing its KV cache. Layers before the first
    skipped one are exact, so verification restarts from their saved hidden states."""

    def __init__(self, target, kept, head, cache, tok):
        self.target, self.head, self.cache, self.tok = target, head, cache, tok
        n = len(target.model.layers)
        self.first = next(i for i in range(n) if i not in kept)
        self.prefix = list(range(self.first))
        self.rest = [i for i in kept if i > self.first]
        self.suffix = list(range(self.first, n))

    def draft(self, k):
        m, x, toks, self.hs = self.target.model, mx.array([[self.tok]]), [], []
        for step in range(k + 1):
            h = run_layers(self.target, m.embed_tokens(x), self.prefix, None, self.cache)
            self.hs.append(h)
            if step < k:
                h = run_layers(self.target, h, self.rest, None, self.cache)
                x = self.head.vocab_ids[mx.argmax(self.head(m.norm(h)), axis=-1)]
                toks.append(x)
        self.k = k
        toks = mx.concatenate(toks, axis=1)
        mx.eval(toks, self.hs[-1])
        return toks[0].tolist()

    def verify(self):
        for i in self.rest:
            self.cache[i].trim(self.k)
        h = run_layers(self.target, mx.concatenate(self.hs, axis=1), self.suffix, "causal", self.cache)
        return mx.argmax(self.target.model.embed_tokens.as_linear(self.target.model.norm(h)), axis=-1)[0].tolist()

    def finish(self, n, bonus):
        for c in self.cache:
            c.trim(self.k - n)
        self.tok = bonus


# ---------------------------------------------------------------- latency

def latency(target, draft, dhead, prompt):
    """Draft ms per token by depth and head size, and target ms per pass by width. Cold of any accept logic."""
    def per_token(model, n_layers, head, ids, steps=7, rounds=12):
        cache = make_prompt_cache(model)
        kept = list(range(n_layers))
        mx.eval(run_layers(model, model.model.embed_tokens(mx.array([prompt])), kept, "causal", cache))
        x, times = mx.array([[prompt[-1]]]), []
        for _ in range(rounds):
            t = time.perf_counter()
            for _ in range(steps):
                h = run_layers(model, model.model.embed_tokens(x), kept, None, cache)
                x = mx.argmax(head(model.model.norm(h)), axis=-1)
                x = x if ids is None else ids[x]
            mx.eval(x)
            times.append(1000 * (time.perf_counter() - t) / steps)
        return round(st.median(times[2:]), 2)

    out = {"draft_0.6b": {}, "target_pass": {}}
    for n in (28, 20, 16, 14, 12, 8):
        out["draft_0.6b"][n] = {"full_vocab": per_token(draft, n, draft.model.embed_tokens.as_linear, None),
                                "frspec_16k": per_token(draft, n, dhead, dhead.vocab_ids)}
    cache = make_prompt_cache(target)
    mx.eval(target(mx.array([prompt]), cache=cache))
    for m in (1, 2, 4, 6, 8, 9):
        times = []
        for _ in range(10):
            t = time.perf_counter()
            mx.eval(mx.argmax(target(mx.array([prompt[:m]]), cache=cache), axis=-1))
            times.append(1000 * (time.perf_counter() - t))
            for c in cache:
                c.trim(m)
        out["target_pass"][m] = round(st.median(times[2:]), 2)
    return out


# ---------------------------------------------------------------- main

def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--calib-per-domain", type=int, default=2)
    ap.add_argument("--calib-len", type=int, default=208)
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--keep1", type=int, nargs="+", default=[14, 12])
    ap.add_argument("--keep2", type=int, nargs="+", default=[12, 10])
    args = ap.parse_args()
    OUT = Path(args.out)

    target, tok = load(TARGET_MODEL)
    draft, _ = load(DRAFT_MODEL)
    vocab = mx.array(np.load(VOCAB_PATH))
    dhead, thead = PrunedLMHead(draft, vocab), PrunedLMHead(target, vocab)
    prompts = [(d, encode_prompt(tok, p)) for d, p in load_eval_prompts()][:args.prompts]

    t0 = time.time()
    lat = latency(target, draft, dhead, prompts[0][1])
    save("latency", lat)
    print("LATENCY", json.dumps(lat), flush=True)

    ids, labels, keep = calibration_batch(target, args.calib_per_domain, args.calib_len)
    print(f"calibration {ids.shape}, scored positions {int(keep.sum().item())}", flush=True)

    print("PATH 1 pruning", flush=True)
    s1 = Scorer(draft, dhead, ids, labels, keep, shared_kv=False)
    full1 = s1.subset(list(range(s1.n)))
    prune1 = s1.greedy_prune(args.keep1)
    save("path1_layers", {"full": full1, **prune1})

    print("PATH 2 pruning", flush=True)
    s2 = Scorer(target, thead, ids, labels, keep, shared_kv=True)
    full2 = s2.subset(list(range(s2.n)))
    prune2 = s2.greedy_prune(args.keep2)
    blocks = {}
    for n_keep in args.keep2:
        gap = s2.n - n_keep
        scored = []
        for s in range(1, n_keep):
            kept = list(range(s)) + list(range(s + gap, s2.n))
            scored.append((s2.subset(kept), kept))
        (ce, top1), kept = min(scored, key=lambda t: t[0][0])
        blocks[n_keep] = {"kept": kept, "ce": ce, "top1": top1}
        print(f"  best contiguous skip, keep {n_keep}: first {kept[0]}..skip at "
              f"{next(i for i in range(36) if i not in kept)}  CE {ce:.3f}  top1 {top1*100:.1f}%", flush=True)
    save("path2_layers", {"full": full2, "greedy": prune2, "block": blocks})
    print(f"full-depth top1: 0.6B {full1[1]*100:.1f}%, 4B {full2[1]*100:.1f}%", flush=True)
    del s1, s2
    clear_mlx_cache()
    print(f"selection done at {time.time()-t0:.0f}s", flush=True)

    configs = {}
    for k in (4, 7):
        configs[f"P1 0.6B full 28L K={k}"] = (k, lambda c, p, t: PrunedDrafter(target, draft, list(range(28)), dhead, c, p, t))
        for n in args.keep1:
            kept = prune1[n]["kept"]
            configs[f"P1 0.6B pruned {n}L K={k}"] = (k, lambda c, p, t, kept=kept: PrunedDrafter(target, draft, kept, dhead, c, p, t))
    for k in (3, 7):
        for n in args.keep2:
            for kind, src in (("greedy", prune2), ("block", blocks)):
                kept = src[n]["kept"]
                configs[f"P2 4B {kind} {n}L K={k}"] = (k, lambda c, p, t, kept=kept: SkipDrafter(target, kept, thead, c, t))

    rows = {name: [] for name in configs}
    base = []
    for domain, p in prompts:
        # Baseline before and after each prompt's runs, so thermal drift is averaged into it
        ref, secs = generate_baseline_greedy(target, p, args.max_tokens)
        before = (args.max_tokens - 1) / secs
        for name, (k, make) in configs.items():
            out, stats = spec_decode(target, p, args.max_tokens, k, make)
            same = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), args.max_tokens)
            rows[name].append({"domain": domain, "match_until": same, **stats})
            clear_mlx_cache()
        _, secs = generate_baseline_greedy(target, p, args.max_tokens)
        after = (args.max_tokens - 1) / secs
        base.append((before, after))
        save("baseline_tps", base)
        save("runs", rows)
        print(f"{domain}: baseline {before:.1f} -> {after:.1f} tok/s at {time.time()-t0:.0f}s", flush=True)

    b = st.mean(x for pair in base for x in pair)
    print(f"\nbaseline {b:.2f} tok/s")
    print(f"{'config':<30} {'tok/s':>6} {'speedup':>7} {'tau':>5} {'draft':>6} {'verify':>6} {'tau@1.4x':>8} {'max':>5}  match")
    for name, rs in rows.items():
        m = {key: st.mean(r[key] for r in rs) for key in ("tps", "tau", "draft", "verify")}
        cost = (m["draft"] + m["verify"]) * b / 1000
        k = configs[name][0]
        print(f"{name:<30} {m['tps']:6.2f} {m['tps']/b:6.2f}x {m['tau']:5.2f} {m['draft']:6.1f} {m['verify']:6.1f} "
              f"{1.4*cost:8.2f} {(k+1)/cost:4.2f}x  {[r['match_until'] for r in rs]}")


if __name__ == "__main__":
    main()
