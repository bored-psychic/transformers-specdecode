"""Clean re-timing of the main probe configs, plus milder pruning (24 and 20 layers) and a confidence gate.

Speed is taken from median per-pass times against the median baseline step, measured next to each other,
so short bursts of other work on the machine do not skew it. Layer sets come from layer_probe.py.
"""
import json
import statistics as st
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

import layer_probe as lp
from specdecode.eval.prompts import load_eval_prompts
from specdecode.frspec import PrunedLMHead
from specdecode.utils import DRAFT_MODEL, TARGET_MODEL, VOCAB_PATH, clear_mlx_cache, encode_prompt

HERE = Path(__file__).resolve().parent
DROP_ORDER = [8, 14, 24, 7, 13, 15, 22, 16, 9, 12, 27, 6, 3, 5]  # from run.log, path 1
GATE = 0.5


class GatedDrafter(lp.PrunedDrafter):
    """Stops drafting once the draft's top probability (over the 16K vocab) falls below GATE."""

    def draft(self, k):
        x, toks = mx.array([self.pending]), []
        for _ in range(k):
            h = lp.run_layers(self.draft_model, self.draft_model.model.embed_tokens(x), self.kept,
                              "causal" if x.shape[1] > 1 else None, self.dcache)
            p = mx.softmax(self.head(self.draft_model.model.norm(h[:, -1:])).astype(mx.float32), axis=-1)
            x = self.head.vocab_ids[mx.argmax(p, axis=-1)]
            conf = p.max()
            mx.eval(x, conf)
            toks.append(x)
            if conf.item() < GATE:
                break
        self.toks, self.k = mx.concatenate(toks, axis=1), len(toks)
        return self.toks[0].tolist()


def baseline(target, prompt, n):
    cache = make_prompt_cache(target)
    tok = int(mx.argmax(target(mx.array([prompt]), cache=cache)[0, -1]).item())
    out, times = [tok], []
    for _ in range(n - 1):
        t = time.perf_counter()
        tok = int(mx.argmax(target(mx.array([[tok]]), cache=cache)[0, -1]).item())
        times.append(1000 * (time.perf_counter() - t))
        out.append(tok)
    return out, st.median(times)


def main(n_prompts=6, max_tokens=256):
    target, tok = load(TARGET_MODEL)
    draft, _ = load(DRAFT_MODEL)
    vocab = mx.array(np.load(VOCAB_PATH))
    dhead, thead = PrunedLMHead(draft, vocab), PrunedLMHead(target, vocab)
    sel = json.loads((HERE / "results.json").read_text())["path2_layers"]

    configs = {}
    for depth in (28, 24, 20, 14):
        kept = [i for i in range(28) if i not in DROP_ORDER[:28 - depth]]
        for k in (4, 7):
            configs[f"P1 {depth}L K={k}"] = (k, lambda c, p, t, kept=kept: lp.PrunedDrafter(target, draft, kept, dhead, c, p, t))
        if depth >= 20:
            configs[f"P1 {depth}L K<=7 gated"] = (7, lambda c, p, t, kept=kept: GatedDrafter(target, draft, kept, dhead, c, p, t))
    for kind in ("greedy", "block"):
        kept = sel[kind]["12"]["kept"]
        configs[f"P2 {kind} 12L K=3"] = (3, lambda c, p, t, kept=kept: lp.SkipDrafter(target, kept, thead, c, t))

    rows = {name: [] for name in configs}
    for domain, text in load_eval_prompts()[:n_prompts]:
        prompt = encode_prompt(tok, text)
        ref, base = baseline(target, prompt, max_tokens)
        bases = [base]
        for name, (k, make) in configs.items():
            out, s = lp.spec_decode(target, prompt, max_tokens, k, make)
            s["match_until"] = next((i for i, (a, b) in enumerate(zip(out, ref)) if a != b), max_tokens)
            s["base_before"] = bases[-1]
            rows[name].append({"domain": domain, **s})
            clear_mlx_cache()
            bases.append(baseline(target, prompt, 48)[1])
            s = rows[name][-1]
            s["base_med"] = (s["base_before"] + bases[-1]) / 2
            s["speedup"] = s["base_med"] * s["tau"] / (s["draft_med"] + s["verify_med"])
        (HERE / "timing_results.json").write_text(json.dumps(rows, indent=1))
        print(domain, "baseline ms:", [round(b, 1) for b in bases], flush=True)

    print(f"{'config':<22} {'speedup':>7} {'tau':>5} {'base':>5} {'draft':>6} {'verify':>6} {'tau@1.4':>7}  per prompt speedup | match")
    for name, rs in rows.items():
        m = {key: st.mean(r[key] for r in rs) for key in ("speedup", "tau", "base_med", "draft_med", "verify_med")}
        print(f"{name:<22} {m['speedup']:6.2f}x {m['tau']:5.2f} {m['base_med']:5.1f} {m['draft_med']:6.1f} {m['verify_med']:6.1f} "
              f"{1.4 * (m['draft_med'] + m['verify_med']) / m['base_med']:7.2f}  "
              f"{[round(r['speedup'], 2) for r in rs]} | {[r['match_until'] for r in rs]}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
