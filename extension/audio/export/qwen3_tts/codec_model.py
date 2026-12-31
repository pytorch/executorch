# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
# Adapted from Qwen3-TTS (Apache-2.0). See NOTICE.

from dataclasses import dataclass
from math import prod

import torch
from torch import nn, Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class CodecConfig:
    latent_dim: int = 1024
    codebook_dim: int = 512
    codebook_size: int = 2048
    decoder_dim: int = 1536
    hidden_size: int = 512
    intermediate_size: int = 1024
    head_dim: int = 64
    num_attention_heads: int = 16
    num_hidden_layers: int = 8
    num_quantizers: int = 16
    max_position_embeddings: int = 8000
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000
    sliding_window: int = 72
    upsample_rates: tuple[int, ...] = (8, 5, 4, 3)
    upsampling_ratios: tuple[int, ...] = (2, 2)

    @property
    def samples_per_frame(self) -> int:
        return prod(self.upsample_rates) * prod(self.upsampling_ratios)


class _CausalConv(nn.Module):
    def __init__(self, cin, cout, kernel, *, dilation=1, groups=1):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, kernel, dilation=dilation, groups=groups)
        self.left = dilation * (kernel - 1)

    def forward(self, x):
        return self.conv(F.pad(x, (self.left, 0))).contiguous()


class _CausalTranspose(nn.Module):
    def __init__(self, cin, cout, kernel, stride):
        super().__init__()
        self.conv = nn.ConvTranspose1d(cin, cout, kernel, stride=stride)
        self.trim = kernel - stride

    def forward(self, x):
        y = self.conv(x)
        return (y[..., : -self.trim] if self.trim else y).contiguous()


class _ConvNeXt(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = _CausalConv(dim, dim, 7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-6))

    def forward(self, x):
        y = self.dwconv(x).transpose(1, 2)
        y = self.pwconv2(F.gelu(self.pwconv1(self.norm(y))))
        return x + (self.gamma * y).transpose(1, 2)


class _RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return self.weight * (
            x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        )


class _LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), 0.01))

    def forward(self, x):
        return self.scale * x


def _rotate(x, cosine, sine, half_dim):
    first, second = x[..., :half_dim], x[..., half_dim:]
    return x * cosine + torch.cat((-second, first), dim=-1) * sine


class _Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.heads = cfg.num_attention_heads
        width = self.heads * self.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, width, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, width, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, width, bias=False)
        self.o_proj = nn.Linear(width, cfg.hidden_size, bias=False)
        self.scale = self.head_dim**-0.5

    def forward(self, x, cosine, sine, mask):
        b, t, _ = x.shape
        shape = (b, t, self.heads, self.head_dim)
        q = _rotate(
            self.q_proj(x).reshape(shape).transpose(1, 2),
            cosine,
            sine,
            self.head_dim // 2,
        )
        k = _rotate(
            self.k_proj(x).reshape(shape).transpose(1, 2),
            cosine,
            sine,
            self.head_dim // 2,
        )
        v = self.v_proj(x).reshape(shape).transpose(1, 2)
        weights = torch.softmax((q @ k.transpose(-2, -1)) * self.scale + mask, dim=-1)
        return self.o_proj(
            (weights @ v).transpose(1, 2).reshape(b, t, self.heads * self.head_dim)
        )


class _MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TransformerLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = _Attention(cfg)
        self.mlp = _MLP(cfg)
        self.input_layernorm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn_layer_scale = _LayerScale(cfg.hidden_size)
        self.mlp_layer_scale = _LayerScale(cfg.hidden_size)

    def forward(self, x, cosine, sine, mask):
        x = x + self.self_attn_layer_scale(
            self.self_attn(self.input_layernorm(x), cosine, sine, mask)
        )
        return x + self.mlp_layer_scale(self.mlp(self.post_attention_layernorm(x)))


class _Positions(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.sliding_window = cfg.sliding_window
        self.register_buffer(
            "inv_freq",
            (
                cfg.rope_theta
                ** (
                    torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim
                )
            ).reciprocal(),
            persistent=False,
        )

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device)
        distance = positions.unsqueeze(-1) - positions.unsqueeze(0)
        valid = (distance >= 0) & (distance < self.sliding_window)
        mask = torch.where(valid, 0.0, float("-inf"))
        freqs = positions.float().unsqueeze(-1) * self.inv_freq
        phases = torch.cat((freqs, freqs), dim=-1)
        return phases.cos(), phases.sin(), mask


class _Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList(
            _TransformerLayer(cfg) for _ in range(cfg.num_hidden_layers)
        )
        self.norm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary_emb = _Positions(cfg)
        self.input_proj = nn.Linear(cfg.latent_dim, cfg.hidden_size)
        self.output_proj = nn.Linear(cfg.hidden_size, cfg.latent_dim)

    def forward(self, x):
        x = self.input_proj(x)
        cosine, sine, mask = self.rotary_emb(x)
        for layer in self.layers:
            x = layer(x, cosine, sine, mask)
        return self.output_proj(self.norm(x))


class _EuclideanCodebook(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.cluster_usage = nn.Parameter(torch.ones(size))
        self.embedding_sum = nn.Parameter(torch.zeros(size, dim))

    def forward(self, codes):
        usage = torch.where(self.cluster_usage < 1e-5, 1e-5, self.cluster_usage)
        return F.embedding(codes, self.embedding_sum / usage[:, None])


class _QuantizerLayer(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self._codebook = _EuclideanCodebook(dim, size)

    def forward(self, codes):
        return self._codebook(codes).transpose(1, 2)


class _RVQ(nn.Module):
    def __init__(self, dim, size, num_quantizers):
        super().__init__()
        self.layers = nn.ModuleList(
            _QuantizerLayer(dim, size) for _ in range(num_quantizers)
        )

    def forward(self, codes):
        quantized = self.layers[0](codes[:, 0])
        for index, layer in enumerate(self.layers[1:], 1):
            quantized = quantized + layer(codes[:, index])
        return quantized


class _ProjectedRVQ(nn.Module):
    def __init__(self, cfg, num_quantizers):
        super().__init__()
        dim = cfg.codebook_dim // 2
        self.vq = _RVQ(dim, cfg.codebook_size, num_quantizers)
        self.output_proj = nn.Conv1d(dim, cfg.codebook_dim, 1, bias=False)

    def forward(self, codes):
        return self.output_proj(self.vq(codes))


class _SplitRVQ(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.rvq_first = _ProjectedRVQ(cfg, 1)
        self.rvq_rest = _ProjectedRVQ(cfg, cfg.num_quantizers - 1)

    def forward(self, codes):
        return self.rvq_first(codes[:, :1]) + self.rvq_rest(codes[:, 1:])


class SnakeBeta(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        alpha = self.alpha.exp()[None, :, None]
        beta_inv = (self.beta.exp() + 1e-9).reciprocal()[None, :, None]
        return x + beta_inv * torch.sin(x * alpha).square()


class _ResidualUnit(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.act1 = SnakeBeta(dim)
        self.conv1 = _CausalConv(dim, dim, 7, dilation=dilation)
        self.act2 = SnakeBeta(dim)
        self.conv2 = _CausalConv(dim, dim, 1)

    def forward(self, x):
        return x + self.conv2(self.act2(self.conv1(self.act1(x))))


class _DecoderBlock(nn.Module):
    def __init__(self, cin, cout, rate):
        super().__init__()
        self.block = nn.Sequential(
            SnakeBeta(cin),
            _CausalTranspose(cin, cout, 2 * rate, rate),
            *(_ResidualUnit(cout, dilation) for dilation in (1, 3, 9)),
        )

    def forward(self, x):
        return self.block(x)


class CodecDecoder(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        self.config = cfg
        self.pre_transformer = _Transformer(cfg)
        self.quantizer = _SplitRVQ(cfg)
        self.pre_conv = _CausalConv(cfg.codebook_dim, cfg.latent_dim, 3)
        self.upsample = nn.ModuleList(
            nn.Sequential(
                _CausalTranspose(cfg.latent_dim, cfg.latent_dim, factor, factor),
                _ConvNeXt(cfg.latent_dim),
            )
            for factor in cfg.upsampling_ratios
        )
        decoder = [_CausalConv(cfg.latent_dim, cfg.decoder_dim, 7)]
        dim = cfg.decoder_dim
        for rate in cfg.upsample_rates:
            decoder.append(_DecoderBlock(dim, dim // 2, rate))
            dim //= 2
        self.decoder = nn.Sequential(*decoder, SnakeBeta(dim), _CausalConv(dim, 1, 7))

    def forward(self, codes: Tensor) -> Tensor:
        hidden = self.pre_conv(self.quantizer(codes)).transpose(1, 2)
        hidden = self.pre_transformer(hidden).transpose(1, 2)
        for block in self.upsample:
            hidden = block(hidden)
        return F.hardtanh(self.decoder(hidden), -1.0, 1.0)
