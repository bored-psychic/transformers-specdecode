import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from specdecode.frspec import PrunedLMHead
from specdecode.heads.common import project_lm_head
from specdecode.heads.token_conditioned import FastInferenceHead

# 8-node Metal-aligned tree (node 0 = root; nodes 1..7 defined by (parent, head_idx, rank))
TREE_8_BALANCED = [
    (0, 0, 0),  # node 1: depth 1, H1 #1
    (0, 0, 1),  # node 2: depth 1, H1 #2
    (0, 0, 2),  # node 3: depth 1, H1 #3
    (1, 1, 0),  # node 4: depth 2, H2 #1 after H1 #1
    (1, 1, 1),  # node 5: depth 2, H2 #2 after H1 #1
    (2, 1, 0),  # node 6: depth 2, H2 #1 after H1 #2
    (4, 2, 0),  # node 7: depth 3, H3 #1 after H1 #1 -> H2 #1
]


def build_tree_metadata(tree_spec: list[tuple[int, int, int]]):
    n_nodes = 1 + len(tree_spec)
    parents = [-1] + [p for p, _, _ in tree_spec]
    depths = [0] * n_nodes
    children = [[] for _ in range(n_nodes)]
    for idx, (p, _, _) in enumerate(tree_spec, start=1):
        depths[idx] = depths[p] + 1
        children[p].append(idx)

    # Boolean ancestor mask: mask[i, j] is True iff j is an ancestor of i (or j == i)
    mask_rows = []
    for i in range(n_nodes):
        row = [False] * n_nodes
        cur = i
        while cur != -1:
            row[cur] = True
            cur = parents[cur]
        mask_rows.append(row)

    active_heads = max(h for _, h, _ in tree_spec) + 1
    max_rank_per_head = [0] * active_heads
    for _, h, r in tree_spec:
        max_rank_per_head[h] = max(max_rank_per_head[h], r + 1)

    return {
        "spec": tree_spec,
        "n_nodes": n_nodes,
        "parents": parents,
        "depths": mx.array(depths, dtype=mx.float32),
        "depths_list": depths,
        "children": children,
        "bool_mask": mx.array(mask_rows, dtype=mx.bool_),
        "active_heads": active_heads,
        "max_rank_per_head": max_rank_per_head,
    }


def topk_indices_sorted(logits_2d: mx.array, k: int) -> mx.array:
    """Fast GPU top-k returning exact descending indices of shape (H, k)."""
    if k == 1:
        return mx.argmax(logits_2d, axis=-1, keepdims=True)
    part_idx = mx.argpartition(-logits_2d, kth=k, axis=-1)[:, :k]
    part_vals = mx.take_along_axis(logits_2d, part_idx, axis=-1)
    order = mx.argsort(-part_vals, axis=-1)
    return mx.take_along_axis(part_idx, order, axis=-1)


class TreeRoPEWrapper(nn.Module):
    """Delegates to native fast RoPE normally; uses precomputed tree cos/sin during tree verify."""
    def __init__(self, orig_rope, state: dict):
        super().__init__()
        self.orig_rope = orig_rope
        object.__setattr__(self, "_rope_ctx", state)
        self.dims = orig_rope.dims
        self.traditional = orig_rope.traditional

    def __call__(self, x: mx.array, offset: int = 0) -> mx.array:
        cos = self._rope_ctx["cos"]
        if cos is None:
            return self.orig_rope(x, offset=offset)
        sin = self._rope_ctx["sin"]
        x_f = x.astype(mx.float32)
        d = self.dims
        if not self.traditional:
            x1 = x_f[..., : d // 2]
            x2 = x_f[..., d // 2 : d]
            rx = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
        else:
            x1 = x_f[..., 0:d:2]
            x2 = x_f[..., 1:d:2]
            rx = mx.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).reshape(*x_f.shape[:-1], d)
        if d < x_f.shape[-1]:
            rx = mx.concatenate([rx, x_f[..., d:]], axis=-1)
        return rx.astype(x.dtype)


def install_tree_rope(target_model):
    rope_state = {"cos": None, "sin": None}
    ref_rope = target_model.model.layers[0].self_attn.rope
    dims = ref_rope.dims
    scale = ref_rope.scale
    freqs = getattr(ref_rope, "_freqs", None)
    if freqs is not None:
        inv_freq = 1.0 / freqs.astype(mx.float32)
    else:
        inv_freq = 1.0 / (ref_rope.base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims))
    mx.eval(inv_freq)

    for layer in target_model.model.layers:
        layer.self_attn.rope = TreeRoPEWrapper(layer.self_attn.rope, rope_state)

    return rope_state, inv_freq, scale


def tree_forward(target_model, input_ids: mx.array, cache, depths: mx.array, tree_bool_mask: mx.array, rope_state, inv_freq, scale):
    """Single M=8 forward pass through Qwen3 with custom tree attention mask & depth RoPE."""
    prev_offset = cache[0].offset
    n_nodes = input_ids.shape[1]

    positions = (float(prev_offset) + depths) * scale
    angles = positions[:, None] * inv_freq[None, :]
    rope_state["cos"] = mx.cos(angles)[None, None, :, :]
    rope_state["sin"] = mx.sin(angles)[None, None, :, :]

    past_mask = mx.ones((n_nodes, prev_offset), dtype=mx.bool_)
    full_mask = mx.concatenate([past_mask, tree_bool_mask], axis=1)[None, None, :, :]

    try:
        h = target_model.model.embed_tokens(input_ids)
        for layer, c in zip(target_model.model.layers, cache):
            h = layer(h, full_mask, c)
        h = target_model.model.norm(h)
    finally:
        rope_state["cos"] = None
        rope_state["sin"] = None
    return h


def compact_tree_cache(cache, prev_offset: int, n_nodes: int, accepted_nodes: list[int]):
    """Keeps only the winning tree path in KVCache without leaving rejected branches behind."""
    n_keep = len(accepted_nodes)
    if accepted_nodes == list(range(n_keep)):
        trim_len = n_nodes - n_keep
        if trim_len > 0:
            trim_prompt_cache(cache, trim_len)
        return

    src_idx = mx.array([prev_offset + idx for idx in accepted_nodes], dtype=mx.int32)
    for c in cache:
        k_sel = mx.take(c.keys, src_idx, axis=2)
        v_sel = mx.take(c.values, src_idx, axis=2)
        c.keys[:, :, prev_offset : prev_offset + n_keep, :] = k_sel
        c.values[:, :, prev_offset : prev_offset + n_keep, :] = v_sel
        c.offset = prev_offset + n_keep


def generate_frspec_tree_greedy(
    target_model,
    fast_head: FastInferenceHead,
    pruned_lm: PrunedLMHead,
    tree_meta: dict,
    rope_state,
    inv_freq,
    scale,
    prompt_ids: list[int],
    max_tokens: int,
):
    n_nodes = tree_meta["n_nodes"]
    spec = tree_meta["spec"]
    children = tree_meta["children"]
    depths = tree_meta["depths"]
    tree_mask = tree_meta["bool_mask"]
    max_k = max(tree_meta["max_rank_per_head"])

    cache = make_prompt_cache(target_model)
    x = mx.array([prompt_ids], dtype=mx.int32)
    h_prefill = target_model.model(x, cache=cache)
    h_anchor = h_prefill[:, -1:, :]
    last_confirmed = int(mx.argmax(project_lm_head(target_model, h_anchor)[0, 0]).item())
    out = [last_confirmed]

    draft_time = verify_time = 0.0
    passes = 0

    mx.synchronize()
    t_start = time.perf_counter()

    while len(out) < max_tokens:
        # 1. Single-pass FR-Spec top-k draft
        td0 = time.perf_counter()
        e_2d = target_model.model.embed_tokens(mx.array([last_confirmed], dtype=mx.int32))
        draft_h = fast_head.forward_hidden(h_anchor[:, 0, :], e_2d)  # (1, 3, D)
        sub_logits = pruned_lm(draft_h)[0]                           # (3, 16384)
        top_sub = topk_indices_sorted(sub_logits, max_k)             # (3, max_k)
        top_tok = pruned_lm.vocab_ids[top_sub]
        mx.eval(top_tok)
        mx.synchronize()
        draft_time += time.perf_counter() - td0
        top_tok_list = top_tok.tolist()

        tree_tokens = [last_confirmed] + [top_tok_list[h_idx][rank] for _, h_idx, rank in spec]

        # 2. Single M=8 Tree Attention verification pass
        tv0 = time.perf_counter()
        prev_offset = cache[0].offset
        verify_batch = mx.array([tree_tokens], dtype=mx.int32)
        h_ver = tree_forward(target_model, verify_batch, cache, depths, tree_mask, rope_state, inv_freq, scale)
        target_preds_mx = mx.argmax(project_lm_head(target_model, h_ver)[0], axis=-1)
        mx.eval(h_ver, target_preds_mx)
        mx.synchronize()
        verify_time += time.perf_counter() - tv0
        target_preds = target_preds_mx.tolist()

        # 3. Walk winning branch from root
        cur = 0
        accepted_nodes = [0]
        while True:
            pred = target_preds[cur]
            matched_child = None
            for ch in children[cur]:
                if tree_tokens[ch] == pred:
                    matched_child = ch
                    break
            if matched_child is None:
                break
            if len(out) < max_tokens:
                out.append(pred)
            accepted_nodes.append(matched_child)
            cur = matched_child

        next_confirmed = target_preds[cur]
        if len(out) < max_tokens:
            out.append(next_confirmed)

        # 4. Advance anchor & compact KV cache to winning path
        h_anchor = h_ver[:, cur : cur + 1, :]
        compact_tree_cache(cache, prev_offset, n_nodes, accepted_nodes)
        last_confirmed = next_confirmed
        passes += 1

    total_s = time.perf_counter() - t_start
    return out, {
        "tps": (len(out) - 1) / max(total_s, 1e-6),
        "tau": (len(out) - 1) / max(passes, 1),
        "avg_draft_ms": (draft_time / max(passes, 1)) * 1000.0,
        "avg_verify_ms": (verify_time / max(passes, 1)) * 1000.0,
    }
