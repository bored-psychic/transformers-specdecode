"""FR-Spec: draft scoring over a reduced vocabulary of frequent tokens."""
from collections import Counter

import mlx.core as mx
import numpy as np

from specdecode.utils import split_records


def build_frspec_vocab(records: list[dict], vocab_size: int, keep_k: int = 16384, train_only: bool = False) -> np.ndarray:
    """
    Selects top frequent tokens from the given records, padded with lowest BPE IDs.
    train_only=True drops the held-out validation records first.
    """
    if train_only:
        records, _ = split_records(records)
    counts = Counter()
    for rec in records:
        counts.update(rec["gen_ids"])
        counts.update(rec["prompt_ids"])

    selected = [tok for tok, _ in counts.most_common(keep_k)]
    seen = set(selected)
    for tok in range(vocab_size):
        if len(selected) >= keep_k:
            break
        if tok not in seen:
            selected.append(tok)
            seen.add(tok)

    return np.array(selected, dtype=np.int32)


class PrunedLMHead:
    """FR-Spec pruned 4-bit output projection over a frequent token subset."""
    def __init__(self, target_model, vocab_ids: mx.array):
        self.vocab_ids = vocab_ids
        if getattr(target_model.args, "tie_word_embeddings", False) or not hasattr(target_model, "lm_head"):
            src = target_model.model.embed_tokens
        else:
            src = target_model.lm_head

        self.is_quantized = hasattr(src, "scales")
        self.weight = mx.take(src.weight, vocab_ids, axis=0)
        if self.is_quantized:
            self.scales = mx.take(src.scales, vocab_ids, axis=0)
            self.biases = mx.take(src.biases, vocab_ids, axis=0)
            self.group_size = src.group_size
            self.bits = src.bits
            mx.eval(self.weight, self.scales, self.biases, self.vocab_ids)
        else:
            mx.eval(self.weight, self.vocab_ids)

    def __call__(self, h: mx.array) -> mx.array:
        if self.is_quantized:
            return mx.quantized_matmul(
                h,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        return h @ self.weight.T
