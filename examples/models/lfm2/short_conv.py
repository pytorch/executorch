from typing import Optional

import torch
from executorch.examples.models.llama.attention import ForwardOptions
from executorch.examples.models.llama.feed_forward import FeedForward

from executorch.examples.models.llama.norm import RMSNorm
from torch import nn


class ShortConv(nn.Module):
    """Causal depthwise convolution with a (batch, time, channel) history.

    Position-based sequence reset assumes finite cached activations: multiplying
    by zero does not clear NaN/Inf. Use reset_cache() to recover nonfinite state.
    """

    def __init__(
        self,
        dim: int,
        L_cache: int = 3,
        bias: bool = False,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.dim = dim
        self.L_cache = L_cache
        self.device = device
        self.dtype = dtype
        self.bias = bias

        self.conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=L_cache,
            padding=0,  ## we don't need padding since we handle it manually
            groups=dim,
            bias=bias,
        )

        conv_state = torch.zeros(
            1,  ## batch size is assumed to be 1 for now
            L_cache - 1,
            dim,
            device="cpu",
        )
        self.register_buffer("conv_state", conv_state)

        ## better performance in Executorch with separate projections
        self.B_proj = nn.Linear(dim, dim, bias=bias)
        self.C_proj = nn.Linear(dim, dim, bias=bias)
        self.x_proj = nn.Linear(dim, dim, bias=bias)

        self.out_proj = nn.Linear(dim, dim, bias=bias)

    def forward(
        self, x: torch.Tensor, input_pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size, seqlen, dim = x.size()
        assert batch_size == 1, "batch_size must be 1"

        self._maybe_reset_state(input_pos)

        B = self.B_proj(x)  # (batch_size, seq_len, dim)
        C = self.C_proj(x)
        x = self.x_proj(x)

        # The history supplies causal left padding and survives chunk boundaries.
        Bx = torch.cat([self.conv_state, B * x], dim=1)
        new_conv_state = Bx[:, seqlen:, :]  # (batch_size, L_cache - 1, dim)
        with torch.no_grad():
            self.conv_state.copy_(new_conv_state)

        conv_out = self.conv(Bx.transpose(-1, -2)).transpose(-1, -2)
        return self.out_proj((C * conv_out).contiguous())

    def _maybe_reset_state(self, input_pos: Optional[torch.Tensor]) -> None:
        # Without input_pos every call is a whole sequence.
        if input_pos is None:
            self.conv_state.zero_()
            return
        keep = 1.0 - (input_pos[0] == 0).to(self.conv_state.dtype)
        self.conv_state.mul_(keep)

    def reset_cache(self):
        self.conv_state.zero_()


class ShortConvBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        norm_eps: float,
        L_cache: int = 3,
        post_norms: bool = False,
    ):
        super().__init__()
        self.L_cache = L_cache
        self.conv = ShortConv(dim, self.L_cache, bias=False)
        self.feed_forward = FeedForward(dim, hidden_dim)
        self.ffn_norm = RMSNorm(dim, norm_eps)
        # use attention_norm norm instead of operator_norm to unify with TransformerBlock
        self.attention_norm = RMSNorm(dim, norm_eps)
        # Sandwich norm (LFM3): normalize conv and FFN outputs before each residual.
        if post_norms:
            self.post_attention_norm = RMSNorm(dim, norm_eps)
            self.post_ffn_norm = RMSNorm(dim, norm_eps)

    def forward(
        self,
        x,
        freqs_cos=None,
        freqs_sin=None,
        attn_options: Optional[ForwardOptions] = None,
    ):  # x: 1xN
        input_pos = attn_options.get("input_pos") if attn_options else None
        h = self.conv.forward(self.attention_norm(x), input_pos)
        if hasattr(self, "post_attention_norm"):
            h = self.post_attention_norm(h)
        h = x + h
        ffn_out = self.feed_forward(self.ffn_norm(h))
        if hasattr(self, "post_ffn_norm"):
            ffn_out = self.post_ffn_norm(ffn_out)
        out = h + ffn_out
        return out, None

    def reset_cache(self):
        self.conv.reset_cache()
