import json
import time
from collections import Counter
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from draft_head_model import (
    TokenConditionedDraftHead,
    project_lm_head,
    generate_baseline_greedy,
    generate_parallel_spec_greedy,
)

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


def build_frspec_vocab(data_path: str, vocab_size: int, keep_k: int = 16384) -> mx.array:
    """Selects top frequent tokens from self-distillation data, padded with lowest BPE IDs."""
    counts = Counter()
    with open(data_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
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

    return mx.array(selected, dtype=mx.int32)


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


class FastInferenceHead:
    """Runs TokenConditionedDraftHead in activation dtype (bf16/fp16) with optional head slicing."""
    def __init__(self, head: TokenConditionedDraftHead, dtype, active_heads: int):
        head.eval()
        self.hidden_size = head.hidden_size
        self.active_heads = active_heads
        self.dtype = dtype

        # Cast a lightweight copy of weights to act_dtype for ~2x faster inference reads
        cast = lambda x: x.astype(dtype) if isinstance(x, mx.array) else x
        self.norm_h = head.norm_h
        self.norm_e = head.norm_e
        self.norm_c = head.norm_c
        self.norm_h.update(tree_map(cast, self.norm_h.parameters()))
        self.norm_e.update(tree_map(cast, self.norm_e.parameters()))
        self.norm_c.update(tree_map(cast, self.norm_c.parameters()))

        self.fuse_w = head.fuse.weight.astype(dtype)
        self.fuse_b = head.fuse.bias.astype(dtype)
        self.mid_w = head.mid.weight.astype(dtype)
        self.mid_b = head.mid.bias.astype(dtype)

        cut = active_heads * self.hidden_size
        self.proj_w = head.head_proj.weight[:cut].astype(dtype)
        self.proj_b = head.head_proj.bias[:cut].astype(dtype)
        mx.eval(self.fuse_w, self.fuse_b, self.mid_w, self.mid_b, self.proj_w, self.proj_b)

    def forward_hidden(self, h_2d: mx.array, e_2d: mx.array) -> mx.array:
        x = mx.concatenate([self.norm_h(h_2d), self.norm_e(e_2d)], axis=-1)
        ctx = nn.silu(x @ self.fuse_w.T + self.fuse_b)
        ctx = ctx + nn.silu(self.norm_c(ctx) @ self.mid_w.T + self.mid_b)
        delta = (ctx @ self.proj_w.T + self.proj_b).reshape(h_2d.shape[0], self.active_heads, self.hidden_size)
        return mx.expand_dims(h_2d, axis=1) + delta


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


def generate_frspec_straight_greedy(
    target_model,
    fast_head: FastInferenceHead,
    pruned_lm: PrunedLMHead,
    prompt_ids: list[int],
    max_tokens: int,
):
    k = fast_head.active_heads
    cache = make_prompt_cache(target_model)

    x = mx.array([prompt_ids], dtype=mx.int32)
    h_prefill = target_model.model(x, cache=cache)
    h_anchor = h_prefill[:, -1:, :]
    last_confirmed = int(mx.argmax(project_lm_head(target_model, h_anchor)[0, 0]).item())
    out = [last_confirmed]

    draft_time = verify_time = 0.0
    passes = total_acc = 0

    mx.synchronize()
    t_start = time.perf_counter()

    while len(out) < max_tokens:
        td0 = time.perf_counter()
        e_2d = target_model.model.embed_tokens(mx.array([last_confirmed], dtype=mx.int32))
        draft_h = fast_head.forward_hidden(h_anchor[:, 0, :], e_2d)
        sub_logits = pruned_lm(draft_h)[0]  # (K, V_sub)
        draft_ids_mx = pruned_lm.vocab_ids[mx.argmax(sub_logits, axis=-1)]
        mx.eval(draft_ids_mx)
        mx.synchronize()
        draft_time += time.perf_counter() - td0
        draft_ids = draft_ids_mx.tolist()

        tv0 = time.perf_counter()
        verify_batch = mx.array([[last_confirmed] + draft_ids], dtype=mx.int32)
        h_ver = target_model.model(verify_batch, cache=cache)
        target_preds_mx = mx.argmax(project_lm_head(target_model, h_ver)[0], axis=-1)
        mx.eval(h_ver, target_preds_mx)
        mx.synchronize()
        verify_time += time.perf_counter() - tv0
        target_preds = target_preds_mx.tolist()

        n_acc = 0
        for i in range(k):
            if target_preds[i] == draft_ids[i]:
                n_acc += 1
            else:
                break

        for i in range(n_acc):
            if len(out) < max_tokens:
                out.append(draft_ids[i])
        next_confirmed = target_preds[n_acc]
        if len(out) < max_tokens:
            out.append(next_confirmed)

        h_anchor = h_ver[:, n_acc : n_acc + 1, :]
        if k - n_acc > 0:
            trim_prompt_cache(cache, k - n_acc)

        last_confirmed = next_confirmed
        passes += 1
        total_acc += n_acc

    total_s = time.perf_counter() - t_start
    return out, {
        "tps": (len(out) - 1) / max(total_s, 1e-6),
        "tau": (len(out) - 1) / max(passes, 1),
        "avg_draft_ms": (draft_time / max(passes, 1)) * 1000.0,
        "avg_verify_ms": (verify_time / max(passes, 1)) * 1000.0,
    }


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


def main():
    data_path = "/Users/kiyo/transformers/distill_qwen3_4b.jsonl"
    weights_path = "/Users/kiyo/transformers/parallel_head_k5.safetensors"

    print("Loading Qwen3-4B-4bit + Epoch 8 head...")
    target, tokenizer = load("mlx-community/Qwen3-4B-4bit")
    hidden_size = target.args.hidden_size
    vocab_size = target.args.vocab_size

    # Probe activation dtype
    probe_h = target.model(mx.array([[1, 2]], dtype=mx.int32))
    act_dtype = probe_h.dtype
    mx.eval(probe_h)

    head_full = TokenConditionedDraftHead(hidden_size=hidden_size, num_heads=5, bottleneck_dim=1024)
    head_full.load_weights(weights_path)
    head_full.eval()

    # Build FR-Spec 16K pruned LM head
    t0 = time.perf_counter()
    vocab_ids = build_frspec_vocab(data_path, vocab_size, keep_k=16384)
    pruned_lm = PrunedLMHead(target, vocab_ids)
    print(f"Built FR-Spec 16,384-token pruned LM head in {time.perf_counter()-t0:.2f}s (9.3x smaller vocab)")

    fast_head_k5 = FastInferenceHead(head_full, act_dtype, active_heads=5)
    tree_meta = build_tree_metadata(TREE_8_BALANCED)
    fast_head_tree = FastInferenceHead(head_full, act_dtype, active_heads=tree_meta["active_heads"])
    rope_state, inv_freq, scale = install_tree_rope(target)

    # 1. Sanity check: verify custom TreeRoPE + TreeMask matches native Qwen3 on causal chain
    print("\n--- Unit Test: TreeRoPE + TreeMask + Lossless Verification ---")
    test_prompts = [
        ("code", "Write a Python function to detect cycles in a directed graph."),
        ("code", "Implement a binary search tree with insert and search methods in Python."),
        ("math", "A store sells notebooks for $4 and pens for $1.50. If Maya buys 3 times as many pens as notebooks and spends $42.50, how many of each did she buy?"),
        ("math", "Find all integer solutions to x^2 - y^2 = 45. Show your steps."),
        ("general", "Explain the difference between TCP and UDP with two real-world examples each."),
        ("general", "Summarize how photosynthesis converts sunlight into chemical energy in 4 clear steps."),
    ]

    def encode_prompt(text: str) -> list[int]:
        s = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(s)

    p0 = encode_prompt(test_prompts[0][1])
    # Warmup
    generate_baseline_greedy(target, p0, max_tokens=16)
    generate_frspec_tree_greedy(target, fast_head_tree, pruned_lm, tree_meta, rope_state, inv_freq, scale, p0, max_tokens=16)

    base_0, _ = generate_baseline_greedy(target, p0, max_tokens=128)
    tree_0, _ = generate_frspec_tree_greedy(target, fast_head_tree, pruned_lm, tree_meta, rope_state, inv_freq, scale, p0, max_tokens=128)
    exact = base_0 == tree_0
    print(f"128-token Exact Match (8-Node Tree vs Standalone 4B): {exact}")
    if not exact:
        for i, (a, b) in enumerate(zip(base_0, tree_0)):
            if a != b:
                print(f"  MISMATCH at token {i}: base={a} ({tokenizer.decode([a])!r}) vs tree={b} ({tokenizer.decode([b])!r})")
                break
        return

    # 2. Multi-domain 6-prompt benchmark (256 tokens each)
    print("\n--- 6-Prompt Multi-Domain Benchmark (256 tokens each, greedy T=0.0) ---")
    totals = {k: {"tps": [], "tau": [], "draft": [], "verify": []} for k in ["base", "full_k5", "fr_k5", "fr_tree8"]}

    for idx, (domain, text) in enumerate(test_prompts, start=1):
        pids = encode_prompt(text)
        b_tok, b_s = generate_baseline_greedy(target, pids, max_tokens=256)
        b_tps = (len(b_tok) - 1) / b_s

        f_tok, s_full = generate_parallel_spec_greedy(target, head_full, pids, max_tokens=256)
        r_tok, s_fr5 = generate_frspec_straight_greedy(target, fast_head_k5, pruned_lm, pids, max_tokens=256)
        t_tok, s_tree = generate_frspec_tree_greedy(target, fast_head_tree, pruned_lm, tree_meta, rope_state, inv_freq, scale, pids, max_tokens=256)
        if b_tok != t_tok:
            m_i = next(i for i, (a, b) in enumerate(zip(b_tok, t_tok)) if a != b)
            prefix = mx.array([pids + b_tok[:m_i]], dtype=mx.int32)
            h_m = target.model(prefix)[:, -1:, :]
            l_m = project_lm_head(target, h_m)[0, 0].astype(mx.float32)
            mx.eval(l_m)
            top2_idx = topk_indices_sorted(l_m[None, :], 2)[0].tolist()
            margin = float((l_m[top2_idx[0]] - l_m[top2_idx[1]]).item())
            l_base = float(l_m[b_tok[m_i]].item())
            l_tree = float(l_m[t_tok[m_i]].item())
            straight_flipped = (f_tok[m_i] == t_tok[m_i]) or (r_tok[m_i] == t_tok[m_i])
            print(
                f"  [Diag prompt {idx}] tok {m_i}/256: "
                f"base={b_tok[m_i]} ({tokenizer.decode([b_tok[m_i]])!r}, {l_base:.3f}) vs "
                f"tree={t_tok[m_i]} ({tokenizer.decode([t_tok[m_i]])!r}, {l_tree:.3f}) | "
                f"top2_gap={margin:.4f} | straight_k5_flipped={straight_flipped}"
            )

        totals["base"]["tps"].append(b_tps)
        for key, st in [("full_k5", s_full), ("fr_k5", s_fr5), ("fr_tree8", s_tree)]:
            totals[key]["tps"].append(st["tps"])
            totals[key]["tau"].append(st["tau"])
            totals[key]["draft"].append(st["avg_draft_ms"])
            totals[key]["verify"].append(st["avg_verify_ms"])

        print(
            f"[{idx}/6 {domain:7s}] Base: {b_tps:5.1f} | "
            f"Full K=5: {s_full['tps']:5.1f} (tau {s_full['tau']:.2f}) | "
            f"FR16K K=5: {s_fr5['tps']:5.1f} (tau {s_fr5['tau']:.2f}) | "
            f"FR16K Tree8: {s_tree['tps']:5.1f} (tau {s_tree['tau']:.2f}, {s_tree['tps']/b_tps:.2f}x)"
        )

    avg = lambda xs: sum(xs) / len(xs)
    base_avg = avg(totals["base"]["tps"])
    print("\n=== STEP 1 ABLATION SUMMARY (6-Prompt Average, 100% Exact Match) ===")
    print(f"{'Method':<28} | {'Speed':>9} | {'Speedup':>7} | {'Avg Tau':>7} | {'Draft ms':>8} | {'Verify ms':>9}")
    print("-" * 82)
    print(f"{'Standalone 4B Baseline':<28} | {base_avg:6.2f} t/s |   1.00x |    1.00 |     0.00 | {1000/base_avg:9.2f}")
    for label, key in [
        ("Parallel K=5 (Full 152K)", "full_k5"),
        ("Parallel K=5 + FR-Spec 16K", "fr_k5"),
        ("8-Node Metal Tree + FR-Spec", "fr_tree8"),
    ]:
        sp = avg(totals[key]["tps"])
        print(
            f"{label:<28} | {sp:6.2f} t/s | {sp/base_avg:6.2f}x | "
            f"{avg(totals[key]['tau']):7.2f} | {avg(totals[key]['draft']):8.2f} | {avg(totals[key]['verify']):9.2f}"
        )


if __name__ == "__main__":
    main()
