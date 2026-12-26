"""(1) Target's top-2 logit gap wherever an eval run left the plain-decoding text. (2) Verify latency for M=1..16."""
import json
import statistics as st
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from specdecode.eval.prompts import load_eval_prompts
from specdecode.pruned import generate_baseline
from specdecode.utils import ROOT, TARGET_MODEL, encode_prompt

target, tok = load(TARGET_MODEL)
rows = [json.loads(l) for l in open(ROOT / "results" / "eval_30.jsonl")]
rows = [r for r in rows if r["temp"] == 0]
out = []
for i, (domain, text) in enumerate(load_eval_prompts(ROOT / "configs" / "eval_prompts_30.json")):
    cuts = sorted({r["match_until"] for r in rows if r["prompt"] == i} - {256})
    if not cuts:
        continue
    p = encode_prompt(tok, text)
    ref, _ = generate_baseline(target, p, max(cuts) + 1)
    logits = target(mx.array([p + ref]))[0]
    for c in cuts:
        top = mx.sort(logits[len(p) + c - 1].astype(mx.float32))[-2:].tolist()
        out.append({"prompt": i, "token": c, "gap": top[1] - top[0], "logit": top[1],
                    "methods": [r["method"] for r in rows if r["prompt"] == i and r["match_until"] == c]})
    mx.clear_cache()
(ROOT / "results" / "divergence.json").write_text(json.dumps(out, indent=1))
gaps = [o["gap"] for o in out]
print(f"{len(out)} divergence points, gaps: " + str({g: gaps.count(g) for g in sorted(set(gaps))}))

cache = make_prompt_cache(target)
p = encode_prompt(tok, load_eval_prompts()[0][1])
mx.eval(target(mx.array([p]), cache=cache))
cliff = {}
for m in range(1, 17):
    times = []
    for _ in range(25):
        t = time.perf_counter()
        mx.eval(mx.argmax(target(mx.array([p[:m]]), cache=cache), axis=-1))
        times.append(1000 * (time.perf_counter() - t))
        for c in cache:
            c.trim(m)
    cliff[m] = round(st.median(times[5:]), 2)
(ROOT / "results" / "tile_cliff.json").write_text(json.dumps(cliff))
print("tile cliff ms:", cliff)
