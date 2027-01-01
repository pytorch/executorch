# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from executorch.extension.llm.modules.rope import hf_rope
from torch import nn
from torchao.utils import TorchAOBaseTensor
from transformers import AttentionInterface

from ..transforms import (
    ConvTranspose1dAs2d,
    ConvTranspose1dAsConv1d,
    decompose_elu,
    decompose_silu,
    DepthwiseConvTranspose1dAsMul,
    LayerNormFromRMSNorm,
)
from .config import MimiConfig
from .mimi import StreamingConvTranspose1d
from .mimi_step import MimiDecodeStep, MimiRoPE, StatefulMimiDecode
from .step import FlowLMStep, StaticAttentionInputs


def _custom_sdpa(
    module, query, key, value, attention_mask, *, cache_position, start, **kwargs
):
    k_cache, v_cache = module.k_cache, module.v_cache
    if not torch.compiler.is_compiling():
        # Eager execution lacks the fused kernel's runtime scratch memory.
        k_cache.index_copy_(1, cache_position, key.transpose(1, 2))
        v_cache.index_copy_(1, cache_position, value.transpose(1, 2))
        out = F.scaled_dot_product_attention(
            query,
            k_cache.transpose(1, 2),
            v_cache.transpose(1, 2),
            attn_mask=attention_mask,
        )
        return out.transpose(1, 2), None
    out = torch.ops.llama.sdpa_with_kv_cache(
        query.transpose(1, 2).contiguous(),
        key.transpose(1, 2).contiguous(),
        value.transpose(1, 2).contiguous(),
        k_cache,
        v_cache,
        start,
        query.shape[2],
        None,
        0.0,
        True,
        None,
    )
    return out, None


class _FusedAttentionInputs(nn.Module):
    def __init__(self, max_context: int):
        super().__init__()
        # Slicing FP32 positions avoids a runtime arange and cast on WebGPU.
        self.register_buffer(
            "rope_positions", torch.arange(max_context, dtype=torch.float32)
        )

    def forward(self, layers, cache_position):
        if not torch.compiler.is_compiling():
            keys = torch.arange(
                self.rope_positions.numel(), device=cache_position.device
            )
            mask = keys[None, :] <= cache_position[:, None]
            return cache_position, {
                "attention_mask": mask,
                "cache_position": cache_position,
                "start": None,
            }
        start = cache_position[0].item()
        seq = cache_position.shape[0]
        torch._check(start >= 0)
        torch._check(start + seq <= self.rope_positions.numel())
        pos = self.rope_positions.narrow(0, start, seq)
        return pos, {"cache_position": cache_position, "start": start}


def fuse_sdpa_with_kv_cache(programs: Sequence[nn.Module]) -> int:
    count = 0
    for program in programs:
        if not isinstance(program, FlowLMStep) or not isinstance(
            program.attention_inputs, StaticAttentionInputs
        ):
            continue
        from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401

        AttentionInterface.register("executorch_flow_lm", _custom_sdpa)
        program.attention_inputs = _FusedAttentionInputs(program.cfg.max_context).eval()
        for layer in program.layers:
            attn = layer.self_attn
            attn.config._attn_implementation = "executorch_flow_lm"
            attn.k_cache = attn.k_cache.transpose(1, 2).contiguous()
            attn.v_cache = attn.v_cache.transpose(1, 2).contiguous()
            count += 1
    return count


def conv_transpose1d_as_2d(programs: Sequence[nn.Module]) -> int:
    count = 0
    for program in programs:
        for module in program.modules():
            if isinstance(module, StreamingConvTranspose1d) and isinstance(
                module.convtr, nn.ConvTranspose1d
            ):
                module.convtr = ConvTranspose1dAs2d(module.convtr)
                count += 1
    return count


def conv_transpose1d_as_conv1d(programs: Sequence[nn.Module]) -> int:
    count = 0
    for program in programs:
        for module in program.modules():
            if not isinstance(module, StreamingConvTranspose1d):
                continue
            convtr = module.convtr
            if (
                isinstance(convtr, nn.ConvTranspose1d)
                and convtr.groups == 1
                and convtr.kernel_size[0] == 2 * convtr.stride[0]
            ):
                module.convtr = ConvTranspose1dAsConv1d(convtr)
                count += 1
    return count


def depthwise_conv_transpose_as_mul(programs: Sequence[nn.Module]) -> int:
    count = 0
    for program in programs:
        for module in program.modules():
            convtr = (
                getattr(module, "convtr", None)
                if isinstance(module, StreamingConvTranspose1d)
                else None
            )
            if (
                isinstance(convtr, nn.ConvTranspose1d)
                and convtr.bias is None
                and convtr.groups == convtr.in_channels == convtr.out_channels
                and convtr.kernel_size[0] == 2 * convtr.stride[0]
            ):
                module.convtr = DepthwiseConvTranspose1dAsMul(convtr)
                count += 1
    return count


def decompose_dynamic_layer_norm(programs: Sequence[nn.Module]) -> int:
    count = 0
    for program in programs:
        if isinstance(program, FlowLMStep):
            for layer in program.layers:
                layer.input_layernorm = LayerNormFromRMSNorm(layer.input_layernorm)
                layer.post_attention_layernorm = LayerNormFromRMSNorm(
                    layer.post_attention_layernorm
                )
                count += 2
    return count


def use_webgpu_compat_ops(programs: Sequence[nn.Module]) -> int:
    return sum(
        swap(programs)
        for swap in (
            decompose_dynamic_layer_norm,
            decompose_elu,
            decompose_silu,
            conv_transpose1d_as_2d,
        )
    )


class _WindowRoPE(MimiRoPE):
    uses_offset = False

    def __init__(self, cfg: MimiConfig):
        super().__init__(cfg)
        self.steps = torch.arange(cfg.mimi_context + cfg.upsample_stride)[None]

    def forward(self, q, k, k_state, positions):
        # Cache unrotated keys so each window can reuse the same RoPE positions.
        _, t, h, hd = q.shape
        keys = torch.cat(
            [k_state.reshape(h, -1, hd), k.reshape(t, h, hd).permute(1, 0, 2)], 1
        )
        q = hf_rope(q.transpose(1, 2), positions[:, -t:], self.inv_freq)[0]
        rotated = hf_rope(keys[None], positions, self.inv_freq)[0]
        return q.transpose(0, 1), rotated, keys


def use_window_rope(mimi: MimiDecodeStep) -> None:
    mimi.rope = _WindowRoPE(mimi.cfg)


class _Conv1dAs2d(nn.Module):
    """The Native CPU convolution takes a constant 4-D weight."""

    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        self.weight = nn.Parameter(
            conv.weight.detach().unsqueeze(2), requires_grad=False
        )
        self.bias = conv.bias
        self.stride = (1, conv.stride[0])
        self.padding = (0, conv.padding[0])
        self.dilation = (1, conv.dilation[0])
        self.groups = conv.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, n = x.shape
        y = F.conv2d(
            x.reshape(b, c, 1, n),
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        return y.reshape(b, y.shape[1], y.shape[3])


class _UpsampleConv2d(nn.Module):
    def __init__(self, conv: ConvTranspose1dAsConv1d):
        super().__init__()
        self.weight = nn.Parameter(
            conv.weight.detach().unsqueeze(2), requires_grad=False
        )
        self.bias = conv.bias
        self.out_channels = conv.out_channels
        self.stride = conv.stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, n = x.shape
        y = F.conv2d(x.reshape(b, c, 1, n), self.weight, padding=(0, 1))
        y = y.reshape(b, self.out_channels, self.stride, n + 1).transpose(2, 3)
        y = y.reshape(b, self.out_channels, (n + 1) * self.stride)
        return y if self.bias is None else y + self.bias.view(1, -1, 1)


def conv1d_as_2d(mimi: MimiDecodeStep) -> None:
    for name, module in list(mimi.named_modules()):
        if isinstance(module, nn.Conv1d):
            mimi.set_submodule(name, _Conv1dAs2d(module))
        elif isinstance(module, ConvTranspose1dAsConv1d):
            mimi.set_submodule(name, _UpsampleConv2d(module))


class _EmbeddingWithBos(nn.Module):
    def __init__(self, embedding: nn.Embedding, bos: torch.Tensor):
        super().__init__()
        self.embedding = embedding
        self.register_buffer("bos", bos)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        is_bos = tokens == self.embedding.num_embeddings
        embedded = self.embedding(torch.where(is_bos, 0, tokens))
        return torch.where(is_bos.unsqueeze(-1), self.bos, embedded)


def embedding_with_bos(embed: nn.Embedding, bos: torch.Tensor) -> nn.Module:
    bos = bos.reshape(1, embed.embedding_dim)
    if isinstance(embed.weight, TorchAOBaseTensor):
        return _EmbeddingWithBos(embed, bos)
    return nn.Embedding.from_pretrained(torch.cat((embed.weight.detach(), bos)))


def rewrite_modules(modules, target, options, bos):
    programs = tuple(modules.values())
    if target.backend in ("portable", "xnnpack", "vulkan", "webgpu"):
        fuse_sdpa_with_kv_cache(programs)
    if options.webgpu_compat_ops:
        use_webgpu_compat_ops(programs)
        return
    if target.backend in ("mlx", "vulkan"):
        decompose_elu(programs)
    dense = target.backend in ("mlx", "vulkan", "cuda", "native")
    if dense or target.backend == "xnnpack":
        depthwise_conv_transpose_as_mul(programs)
    if dense:
        conv_transpose1d_as_conv1d(programs)
    if target.backend == "native":
        modules["text_embed"] = embedding_with_bos(modules["text_embed"], bos)
        use_window_rope(modules["mimi_decode"])
        conv1d_as_2d(modules["mimi_decode"])
    if target.backend in ("native", "cuda"):
        modules["mimi_decode"] = StatefulMimiDecode(modules["mimi_decode"])
