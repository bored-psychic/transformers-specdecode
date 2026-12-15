import json

from specdecode.utils import ROOT

PROMPTS_PATH = ROOT / "configs" / "eval_prompts.json"


def load_eval_prompts(path=PROMPTS_PATH) -> list[tuple[str, str]]:
    """Returns the benchmark prompts as (domain, text) pairs."""
    with open(path, "r") as f:
        return [(p["domain"], p["prompt"]) for p in json.load(f)]
