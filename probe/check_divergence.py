"""Top-2 logit gap of the target at the positions where a probe run left the baseline text."""
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

from specdecode.decoding.baseline import generate_baseline_greedy
from specdecode.eval.prompts import load_eval_prompts
from specdecode.utils import TARGET_MODEL, encode_prompt

runs = json.loads((Path(__file__).parent / "results.json").read_text())["runs"]
target, tok = load(TARGET_MODEL)
for i, (domain, text) in enumerate(load_eval_prompts()):
    cuts = sorted({rs[i]["match_until"] for rs in runs.values()} - {256})
    if not cuts:
        continue
    p = encode_prompt(tok, text)
    out, _ = generate_baseline_greedy(target, p, max(cuts) + 1)
    logits = target(mx.array([p + out]))[0]
    for c in cuts:
        top = mx.sort(logits[len(p) + c - 1].astype(mx.float32))[-2:].tolist()
        print(f"prompt {i} {domain} token {c}: top-2 logits {top[1]:.3f} {top[0]:.3f} gap {top[1]-top[0]:.3f}")
