"""Paths, model ids and small helpers shared by the scripts."""
import json
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "distill_qwen3_4b.jsonl"
VOCAB_PATH = ROOT / "data" / "frspec_vocab_16k.npy"
PARALLEL_WEIGHTS = ROOT / "checkpoints" / "parallel_head_k5.safetensors"
CHAINED_WEIGHTS = ROOT / "checkpoints" / "chained_head_k7.safetensors"

TARGET_MODEL = "mlx-community/Qwen3-4B-4bit"
DRAFT_MODEL = "mlx-community/Qwen3-0.6B-4bit"


def clear_mlx_cache():
    fn = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
    if fn is not None:
        fn()


def load_records(path) -> list[dict]:
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_records(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Holds out the last 10% (balanced across domains because the data is interleaved)."""
    n_val_seq = max(15, len(records) // 10)
    return records[:-n_val_seq], records[-n_val_seq:]


def config_path(weights_path) -> str:
    """Training writes the head's settings next to its weights as <name>_config.json."""
    return str(weights_path).replace(".safetensors", "_config.json")


def load_head_config(weights_path) -> dict:
    with open(config_path(weights_path), "r") as f:
        return json.load(f)


def format_prompt(tokenizer, text: str) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def encode_prompt(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(format_prompt(tokenizer, text))
