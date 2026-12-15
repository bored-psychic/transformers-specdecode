import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map

from specdecode.heads.common import project_lm_head


class TokenConditionedDraftHead(nn.Module):
    """
    Single-pass parallel block draft head (~19.4M params at K=5).
    Fuses the anchor hidden state h_t with the embedding of the last confirmed
    token y_{t+1} to predict the next K tokens [y_{t+2}, ..., y_{t+K+1}] in one pass.
    """
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 5,
        bottleneck_dim: int = 1024,
        dropout: float = 0.05,
    ):
        super().__init__()
        assert 1 <= num_heads <= 7, "Cap num_heads <= 7 to stay under the M=8 Metal tile cliff."
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.bottleneck_dim = bottleneck_dim

        self.norm_h = nn.RMSNorm(hidden_size)
        self.norm_e = nn.RMSNorm(hidden_size)
        self.fuse = nn.Linear(2 * hidden_size, bottleneck_dim, bias=True)
        self.norm_c = nn.RMSNorm(bottleneck_dim)
        self.mid = nn.Linear(bottleneck_dim, bottleneck_dim, bias=True)
        self.drop = nn.Dropout(dropout)
        self.head_proj = nn.Linear(bottleneck_dim, num_heads * hidden_size, bias=True)

        # Zero-init output projection so each head starts safely on the residual manifold
        self.head_proj.weight = mx.zeros((num_heads * hidden_size, bottleneck_dim), dtype=mx.float32)
        self.head_proj.bias = mx.zeros((num_heads * hidden_size,), dtype=mx.float32)

    def __call__(self, h: mx.array, e: mx.array) -> mx.array:
        # h, e: (..., D) -> returns (..., K, D) in float32
        h_f = h.astype(mx.float32)
        e_f = e.astype(mx.float32)
        x = mx.concatenate([self.norm_h(h_f), self.norm_e(e_f)], axis=-1)
        ctx = self.drop(nn.silu(self.fuse(x)))
        ctx = ctx + self.drop(nn.silu(self.mid(self.norm_c(ctx))))
        delta = self.head_proj(ctx).reshape(*h_f.shape[:-1], self.num_heads, self.hidden_size)
        return mx.expand_dims(h_f, axis=-2) + delta

    def draft_greedy(self, h_anchor: mx.array, last_confirmed: int, target_model) -> mx.array:
        # Returns (K,) int32 token IDs in one pass
        h_2d = h_anchor[:, 0, :] if h_anchor.ndim == 3 else h_anchor
        e_2d = target_model.model.embed_tokens(mx.array([last_confirmed], dtype=mx.int32))
        draft_h = self(h_2d, e_2d).astype(h_anchor.dtype)
        logits = project_lm_head(target_model, draft_h)  # (1, K, V)
        return mx.argmax(logits[0], axis=-1)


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
