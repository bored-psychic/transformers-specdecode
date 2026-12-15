import mlx.core as mx
import mlx.nn as nn


class LayerTapWrapper(nn.Module):
    """Transparent forward hook on a single Qwen3 layer to capture intermediate hidden states."""
    def __init__(self, layer: nn.Module, tap_idx: int, tap_ctx: dict):
        super().__init__()
        self.layer = layer
        object.__setattr__(self, "_tap_idx", tap_idx)
        object.__setattr__(self, "_tap_ctx", tap_ctx)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "layer" in self:
                return getattr(self["layer"], name)
            raise

    def __call__(self, *args, **kwargs):
        out = self.layer(*args, **kwargs)
        if self._tap_ctx["active"]:
            self._tap_ctx["taps"][self._tap_idx] = out
        return out


def install_layer_taps(target_model) -> tuple[dict, list[int]]:
    """Wraps early and mid layers of Qwen3 without altering KVCache or native RoPE."""
    n_layers = len(target_model.model.layers)
    tap_indices = [2, n_layers // 2]
    tap_ctx = {"active": False, "taps": {}}
    for idx in tap_indices:
        if not isinstance(target_model.model.layers[idx], LayerTapWrapper):
            target_model.model.layers[idx] = LayerTapWrapper(
                target_model.model.layers[idx], idx, tap_ctx
            )
    return tap_ctx, tap_indices


def forward_with_taps(target_model, x: mx.array, tap_ctx: dict, tap_indices: list[int], cache=None):
    """Runs target.model(x, cache) and returns (h_early, h_mid, h_final)."""
    tap_ctx["taps"].clear()
    tap_ctx["active"] = True
    try:
        h_final = target_model.model(x, cache=cache)
        h_early = tap_ctx["taps"][tap_indices[0]]
        h_mid = tap_ctx["taps"][tap_indices[1]]
    finally:
        tap_ctx["active"] = False
        tap_ctx["taps"].clear()
    return h_early, h_mid, h_final


class ChainedEagleHydraHead(nn.Module):
    """
    Multi-layer fused, sequentially chained feature-level draft head (~23.1M params).
    - Fuses early, mid, and final target hidden states into an initial recurrent state.
    - Autoregressively updates (h_cur, s_cur) up to K=7 steps (full M=8 Metal tile).
    - Uses small Gaussian init (std=0.01) on to_hidden to avoid dead step-0 gradients.
    """
    def __init__(
        self,
        hidden_size: int,
        state_dim: int = 1024,
        max_steps: int = 7,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.state_dim = state_dim
        self.max_steps = max_steps

        # Multi-layer anchor fusion
        self.norm_l1 = nn.RMSNorm(hidden_size)
        self.norm_l2 = nn.RMSNorm(hidden_size)
        self.norm_l3 = nn.RMSNorm(hidden_size)
        self.fuse_layers = nn.Linear(3 * hidden_size, state_dim, bias=True)

        # Per-step recurrent cell
        self.norm_h = nn.RMSNorm(hidden_size)
        self.norm_e = nn.RMSNorm(hidden_size)
        self.step_in = nn.Linear(2 * hidden_size, state_dim, bias=True)
        self.step_emb = nn.Embedding(max_steps, state_dim)
        self.step_emb.weight = mx.zeros((max_steps, state_dim), dtype=mx.float32)

        self.gru_zr = nn.Linear(2 * state_dim, 2 * state_dim, bias=True)
        self.gru_cand = nn.Linear(2 * state_dim, state_dim, bias=True)

        self.norm_s = nn.RMSNorm(state_dim)
        self.mid = nn.Linear(state_dim, state_dim, bias=True)
        self.drop = nn.Dropout(dropout)

        # Near-identity residual start without blocking step-0 backprop
        self.to_hidden = nn.Linear(state_dim, hidden_size, bias=True)
        self.to_hidden.weight = mx.random.normal((hidden_size, state_dim), dtype=mx.float32) * 0.01
        self.to_hidden.bias = mx.zeros((hidden_size,), dtype=mx.float32)

    def init_state(self, h_early: mx.array, h_mid: mx.array, h_final: mx.array) -> mx.array:
        x = mx.concatenate(
            [self.norm_l1(h_early), self.norm_l2(h_mid), self.norm_l3(h_final)],
            axis=-1,
        )
        return self.drop(nn.silu(self.fuse_layers(x)))

    def step(self, h_cur: mx.array, s_cur: mx.array, e_tok: mx.array, step_idx: int):
        u = self.step_in(mx.concatenate([self.norm_h(h_cur), self.norm_e(e_tok)], axis=-1))
        u = u + self.step_emb.weight[step_idx]

        su = mx.concatenate([s_cur, u], axis=-1)
        zr = mx.sigmoid(self.gru_zr(su))
        z = zr[..., : self.state_dim]
        r = zr[..., self.state_dim :]

        cand = nn.silu(self.gru_cand(mx.concatenate([r * s_cur, u], axis=-1)))
        s_next = (1.0 - z) * s_cur + z * cand

        s_mid = s_next + self.drop(nn.silu(self.mid(self.norm_s(s_next))))
        h_next = h_cur + self.to_hidden(s_mid)
        return h_next, s_next
