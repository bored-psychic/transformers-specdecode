"""Benchmarks the healed, depth-pruned Qwen3-0.6B drafter.

tune: picks depth, K, gate and n-gram use on prompts held out from training (never the eval prompts).
eval: runs the full ablation ladder on configs/eval_prompts_30.json at T=0.0 and the main methods at T=0.6.
Every run is appended to a JSONL log, so an interrupted run continues where it stopped.
"""
import argparse
import json
import statistics as st
import time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

from specdecode.eval.prompts import load_eval_prompts
from specdecode.frspec import PrunedLMHead
from specdecode.pruned import adapter_path, build_drafter, generate_baseline, generate_pruned_spec, load_healed
from specdecode.utils import (CHAINED_WEIGHTS, DATA_PATH, PARALLEL_WEIGHTS, ROOT, TARGET_MODEL, VOCAB_PATH,
                              clear_mlx_cache, encode_prompt, load_head_config, load_records, split_records)

RESULTS = ROOT / "results"


class Log:
    def __init__(self, path):
        self.path = path
        self.rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
        self.done = {(r["method"], r["prompt"], r["temp"]) for r in self.rows}

    def add(self, **row):
        self.rows.append(row)
        self.done.add((row["method"], row["prompt"], row["temp"]))
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")


def run_all(log, methods, prompts, target, max_tokens, temp):
    """Each method is timed right after its own short baseline, so slow drift cancels in the speedup."""
    for i, (domain, ids) in enumerate(prompts):
        ref = None
        for name, fn in methods.items():
            if (name, i, temp) in log.done:
                continue
            if ref is None and temp == 0:
                ref, _ = generate_baseline(target, ids, max_tokens)
            _, b = generate_baseline(target, ids, 48, temp)
            mx.random.seed(1000 + i)
            out, s = fn(ids)
            match = None
            if temp == 0:
                match = next((j for j, (a, c) in enumerate(zip(out, ref)) if a != c), max_tokens)
            s = {k: round(v, 4) for k, v in s.items()}
            log.add(method=name, prompt=i, domain=domain, temp=temp, base_tps=round(b["tps"], 3),
                    speedup=round(s["tps"] / b["tps"], 4), match_until=match, **s)
            clear_mlx_cache()
        print(f"T={temp} prompt {i+1}/{len(prompts)} {domain} {time.strftime('%H:%M')}", flush=True)


def table(rows, temp):
    print(f"\nT={temp}\n{'method':<34} {'speedup':>8} {'+-sd':>5} {'tau':>5} {'draft':>6} {'verify':>6}  by domain")
    for name in dict.fromkeys(r["method"] for r in rows if r["temp"] == temp):
        rs = [r for r in rows if r["method"] == name and r["temp"] == temp]
        sp = [r["speedup"] for r in rs]
        dom = {d: round(st.mean(r["speedup"] for r in rs if r["domain"] == d), 2) for d in sorted({r["domain"] for r in rs})}
        print(f"{name:<34} {st.mean(sp):7.3f}x {st.stdev(sp) if len(sp) > 1 else 0:5.2f} {st.mean(r['tau'] for r in rs):5.2f} "
              f"{st.mean(r['draft_ms'] for r in rs):6.1f} {st.mean(r['verify_ms'] for r in rs):6.1f}  {dom}", flush=True)


def spec(target, draft, head, max_tokens, temp=0.0, **kw):
    return lambda ids: generate_pruned_spec(target, draft, head, ids, max_tokens, temp=temp, **kw)


def tune(args):
    target, _ = load(TARGET_MODEL)
    vocab = mx.array(np.load(VOCAB_PATH))
    _, val = split_records(load_records(DATA_PATH))
    prompts = []
    for d in ("code", "math", "general"):
        prompts += [(d, r["prompt_ids"]) for r in val if r["domain"] == d and r["temp"] == 0.0][:args.per_domain]
    log = Log(RESULTS / "tune_pruned.jsonl")
    settings = [dict(k=3), dict(k=4), dict(k=5), dict(k=7, gate=0.4), dict(k=7, gate=0.6), dict(k=7, gate=0.8)]
    for depth in args.depths:
        if not adapter_path(depth).exists():
            continue
        draft = load_healed(depth)
        head = PrunedLMHead(draft, vocab)
        methods = {f"{depth}L {json.dumps({**s, 'ngram': ng})}": spec(target, draft, head, args.max_tokens, ngram=ng, **s)
                   for s in settings for ng in (False, True)}
        generate_pruned_spec(target, draft, head, prompts[0][1], 16)
        run_all(log, methods, prompts, target, args.max_tokens, 0.0)
        del draft, head, methods
        clear_mlx_cache()
    table(log.rows, 0.0)
    best = max(dict.fromkeys(r["method"] for r in log.rows),
               key=lambda m: st.mean(r["speedup"] for r in log.rows if r["method"] == m))
    depth, cfg = best.split("L ", 1)
    (RESULTS / "pruned_best.json").write_text(json.dumps({"depth": int(depth), **json.loads(cfg)}))
    print("best:", best)


def mlx_lm_baseline(target, max_tokens, temp):
    """mlx-lm's own async generation loop: the strongest plain-decoding baseline."""
    def fn(ids):
        out, t0 = [], 0.0
        for tok, _ in generate_step(mx.array(ids), target, max_tokens=max_tokens, sampler=make_sampler(temp=temp)):
            out.append(int(tok))
            if len(out) == 1:
                t0 = time.perf_counter()
        sec = time.perf_counter() - t0
        return out, {"tps": (len(out) - 1) / sec, "tau": 1.0, "draft_ms": 0.0, "verify_ms": 1000 * sec / (len(out) - 1)}
    return fn


def old(fn):
    """Adapts the earlier generators' stats to this script's names."""
    def wrapped(ids):
        out, s = fn(ids)
        return out, {"tps": s["tps"], "tau": s["tau"], "draft_ms": s["avg_draft_ms"], "verify_ms": s["avg_verify_ms"]}
    return wrapped


class FullHead:
    def __init__(self, model):
        self.vocab_ids = mx.arange(model.args.vocab_size)
        self.model = model

    def __call__(self, h):
        return self.model.model.embed_tokens.as_linear(h)


def evaluate(args):
    from specdecode.decoding.chained import generate_chained_spec_greedy, make_compiled_drafter
    from specdecode.decoding.parallel import generate_frspec_straight_greedy, generate_parallel_spec_greedy
    from specdecode.decoding.tree import TREE_8_BALANCED, build_tree_metadata, generate_frspec_tree_greedy, install_tree_rope
    from specdecode.heads.chained import ChainedEagleHydraHead, install_layer_taps
    from specdecode.heads.token_conditioned import FastInferenceHead, TokenConditionedDraftHead

    best = json.loads((RESULTS / "pruned_best.json").read_text())
    depth, cfg = best.pop("depth"), best
    target, tok = load(TARGET_MODEL)
    vocab = mx.array(np.load(VOCAB_PATH))  # training split only
    prompts = [(d, encode_prompt(tok, p)) for d, p in load_eval_prompts(ROOT / "configs" / "eval_prompts_30.json")][:args.prompts]
    log = Log(RESULTS / "eval_30.jsonl")
    n = args.max_tokens

    raw = build_drafter(28)
    healed = load_healed(depth)
    h_raw, h_healed, h_full = PrunedLMHead(raw, vocab), PrunedLMHead(healed, vocab), FullHead(raw)
    unhealed = build_drafter(depth)

    def main_methods(t):
        plain = {"k": min(cfg["k"], 4) if cfg.get("gate") else cfg["k"]}
        m = {"baseline (sync loop)": lambda ids: generate_baseline(target, ids, n, t),
             "baseline (mlx-lm async)": mlx_lm_baseline(target, n, t),
             "0.6B ref, 152K vocab, K=4": spec(target, raw, h_full, n, t, k=4),
             "0.6B + 16K vocab, K=4": spec(target, raw, h_raw, n, t, k=4)}
        if depth < 28:
            m[f"{depth}L unhealed"] = spec(target, unhealed, h_healed, n, t, **plain)
        m[f"{depth}L healed"] = spec(target, healed, h_healed, n, t, **plain)
        if cfg.get("gate"):
            m[f"{depth}L healed + gate"] = spec(target, healed, h_healed, n, t, k=cfg["k"], gate=cfg["gate"])
        m[f"{depth}L healed, full system"] = spec(target, healed, h_healed, n, t, **{**cfg, "ngram": True})
        return m

    for fn in main_methods(0.0).values():
        fn(prompts[0][1][:32])  # compile kernels
    run_all(log, main_methods(0.0), prompts, target, n, 0.0)
    run_all(log, main_methods(0.6), prompts, target, n, 0.6)

    dtype = target.model(mx.array([[1, 2]])).dtype
    pc = load_head_config(PARALLEL_WEIGHTS)
    par = TokenConditionedDraftHead(hidden_size=pc["hidden_size"], num_heads=pc["num_heads"], bottleneck_dim=pc["bottleneck_dim"])
    par.load_weights(str(PARALLEL_WEIGHTS))
    par.eval()
    lm16 = PrunedLMHead(target, vocab)
    fast5 = FastInferenceHead(par, dtype, active_heads=5)
    run_all(log, {"parallel head K=5": old(lambda ids: generate_parallel_spec_greedy(target, par, ids, max_tokens=n)),
                  "parallel head + 16K vocab": old(lambda ids: generate_frspec_straight_greedy(target, fast5, lm16, ids, max_tokens=n))},
            prompts, target, n, 0.0)

    cc = load_head_config(CHAINED_WEIGHTS)
    taps, idx = install_layer_taps(target)
    ch = ChainedEagleHydraHead(hidden_size=cc["hidden_size"], state_dim=cc["state_dim"], max_steps=cc["max_steps"])
    ch.load_weights(str(CHAINED_WEIGHTS))
    ch.eval()
    ch.update(tree_map(lambda x: x.astype(dtype) if isinstance(x, mx.array) else x, ch.parameters()))
    drafter = make_compiled_drafter(ch, target, lm16, 7)
    run_all(log, {"chained GRU K=7": old(lambda ids: generate_chained_spec_greedy(target, drafter, taps, idx, ids, n, 7, False)),
                  "chained GRU K=7 + n-gram": old(lambda ids: generate_chained_spec_greedy(target, drafter, taps, idx, ids, n, 7, True))},
            prompts, target, n, 0.0)

    meta = build_tree_metadata(TREE_8_BALANCED)
    fast_tree = FastInferenceHead(par, dtype, active_heads=meta["active_heads"])
    rope = install_tree_rope(target)
    run_all(log, {"parallel head, 8-node tree": old(lambda ids: generate_frspec_tree_greedy(
        target, fast_tree, lm16, meta, *rope, ids, max_tokens=n))}, prompts, target, n, 0.0)
    for t in (0.0, 0.6):
        table(log.rows, t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["tune", "eval"])
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--depths", type=int, nargs="+", default=[28, 24, 20, 16])
    ap.add_argument("--per-domain", type=int, default=3)
    ap.add_argument("--prompts", type=int, default=30)
    a = ap.parse_args()
    (tune if a.mode == "tune" else evaluate)(a)
