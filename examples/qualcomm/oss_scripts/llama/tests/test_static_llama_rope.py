# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.examples.models.llama.model_args import ModelArgs

try:
    from executorch.examples.qualcomm.oss_scripts.llama.model.static_llama import (
        LlamaAttention,
    )
except ModuleNotFoundError as exc:
    if not (
        exc.name == "executorch.backends.qualcomm.python"
        or (exc.name or "").startswith("executorch.backends.qualcomm.python.")
    ):
        raise
    raise unittest.SkipTest("QNN Python bindings are not installed") from exc

BSZ, SEQ, CTX, DIM, N_HEADS, N_KV_HEADS, HEAD_DIM = 1, 128, 256, 64, 4, 2, 16
START_POS = 7


class _R3ModelArgs(ModelArgs):
    enable_r3: bool = True


def _attention(
    conv: bool,
    *,
    partial_rotary_factor: float = 1.0,
    use_qk_norm: bool = False,
    qk_norm_before_rope: bool = False,
    enable_r3: bool = False,
    rope_before_head_transpose: bool = False,
) -> LlamaAttention:
    torch.manual_seed(0)
    args_cls = _R3ModelArgs if enable_r3 else ModelArgs
    args = args_cls(
        dim=DIM,
        n_heads=N_HEADS,
        n_kv_heads=N_KV_HEADS,
        head_dim=HEAD_DIM,
        max_seq_len=CTX,
        max_context_len=CTX,
        use_kv_cache=True,
        partial_rotary_factor=partial_rotary_factor,
        use_qk_norm=use_qk_norm,
        qk_norm_before_rope=qk_norm_before_rope,
        rope_before_head_transpose=rope_before_head_transpose,
    )
    attention = LlamaAttention(layer_idx=1, config=args, output_new_cache_only=True)
    for linear in (attention.wq, attention.wk, attention.wv, attention.wo):
        torch.nn.init.normal_(linear.weight, std=0.1)
    if use_qk_norm:
        torch.nn.init.normal_(attention.q_norm_fn.weight, mean=1.0, std=0.2)
        torch.nn.init.normal_(attention.k_norm_fn.weight, mean=1.0, std=0.2)
    if conv:
        attention.prepare_attention_conv()
    return attention.eval()


def _inputs(
    seq: int, rotary_dim: int = HEAD_DIM, start_pos: int = START_POS
) -> tuple[torch.Tensor, ...]:
    hidden = torch.randn(BSZ, seq, DIM)
    positions = torch.arange(start_pos, start_pos + seq).float()
    angles = torch.outer(positions, torch.rand(rotary_dim // 2) + 0.1)
    mask = torch.zeros(BSZ, 1, seq, CTX)
    k_cache = torch.randn(BSZ, N_KV_HEADS, HEAD_DIM, CTX - seq)
    v_cache = torch.randn(BSZ, N_KV_HEADS, CTX - seq, HEAD_DIM)
    return hidden, angles.cos(), angles.sin(), mask, k_cache, v_cache


def _project(attention: LlamaAttention, name: str, x: torch.Tensor) -> torch.Tensor:
    conv = getattr(attention, f"w{name}_conv", None)
    weight = (
        conv.weight[:, :, 0, 0]
        if conv is not None
        else getattr(attention, f"w{name}").weight
    )
    return x @ weight.T


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1] * 2
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_r, x_i = x_rot[..., : rotary_dim // 2], x_rot[..., rotary_dim // 2 :]
    x_rotated = torch.cat([x_r * cos - x_i * sin, x_r * sin + x_i * cos], dim=-1)
    if rotary_dim < x.shape[-1]:
        return torch.cat([x_rotated, x_pass], dim=-1)
    return x_rotated


def _reference(
    attention: LlamaAttention,
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention output and new K cache rows, with RoPE applied in (bsz, n_heads, seq_len, head_dim)."""
    seq = hidden.shape[1]
    q = (
        _project(attention, "q", hidden)
        .view(BSZ, seq, N_HEADS, HEAD_DIM)
        .transpose(1, 2)
    )
    k = (
        _project(attention, "k", hidden)
        .view(BSZ, seq, N_KV_HEADS, HEAD_DIM)
        .transpose(1, 2)
    )
    v = (
        _project(attention, "v", hidden)
        .view(BSZ, seq, N_KV_HEADS, HEAD_DIM)
        .transpose(1, 2)
    )
    if attention.use_qk_norm and attention.qk_norm_before_rope:
        q, k = attention.q_norm_fn(q), attention.k_norm_fn(k)
    q, k = _rope(q, cos, sin), _rope(k, cos, sin)
    if attention.use_qk_norm and not attention.qk_norm_before_rope:
        q, k = attention.q_norm_fn(q), attention.k_norm_fn(k)
    if getattr(attention.config, "enable_r3", False):
        q = torch.matmul(q, attention.r3_weight)
        k = torch.matmul(k, attention.r3_weight)
    groups = N_HEADS // N_KV_HEADS
    kh = torch.cat([k_cache, k.transpose(2, 3)], dim=-1).repeat_interleave(
        groups, dim=1
    )
    vh = torch.cat([v_cache, v], dim=2).repeat_interleave(groups, dim=1)
    attn = torch.softmax(q @ kh / HEAD_DIM**0.5 + mask, dim=-1)
    y = (attn @ vh).transpose(1, 2).reshape(BSZ, seq, -1)
    return _project(attention, "o", y), k.transpose(2, 3)


class StaticLlamaRopeTest(unittest.TestCase):
    def test_matches_reference_attention(self) -> None:
        configs = [
            {"partial_rotary_factor": 1.0},
            {"partial_rotary_factor": 0.5},
            {"use_qk_norm": True, "qk_norm_before_rope": True},
            {"use_qk_norm": True, "qk_norm_before_rope": False},
            {"enable_r3": True},
        ]
        for rope_before_head_transpose in (False, True):
            for cfg in configs:
                rotary_dim = int(HEAD_DIM * cfg.get("partial_rotary_factor", 1.0))
                for conv in (False, True):
                    for seq in (1, SEQ):
                        with self.subTest(
                            rope_before_head_transpose=rope_before_head_transpose,
                            cfg=cfg,
                            conv=conv,
                            seq=seq,
                        ):
                            attention = _attention(
                                conv,
                                rope_before_head_transpose=rope_before_head_transpose,
                                **cfg,
                            )
                            inputs = _inputs(seq, rotary_dim=rotary_dim)
                            with torch.no_grad():
                                y, k, _ = attention(*inputs)
                                expected_y, expected_k = _reference(attention, *inputs)
                            torch.testing.assert_close(
                                y, expected_y, rtol=1e-4, atol=1e-4
                            )
                            torch.testing.assert_close(
                                k[0], expected_k, rtol=1e-4, atol=1e-4
                            )

    def test_rope_layout_option(self) -> None:
        for rope_before_head_transpose in (False, True):
            for partial_rotary_factor in (1.0, 0.5):
                rotary_dim = int(HEAD_DIM * partial_rotary_factor)
                with self.subTest(
                    rope_before_head_transpose=rope_before_head_transpose,
                    partial_rotary_factor=partial_rotary_factor,
                ):
                    attention = _attention(
                        conv=True,
                        partial_rotary_factor=partial_rotary_factor,
                        rope_before_head_transpose=rope_before_head_transpose,
                    )
                    program = torch.export.export(
                        attention, _inputs(SEQ, rotary_dim=rotary_dim), strict=True
                    )
                    mul_shapes = [
                        tuple(node.meta["val"].shape)
                        for node in program.graph.nodes
                        if node.op == "call_function"
                        and node.target == torch.ops.aten.mul.Tensor
                    ]
                    for heads in (N_HEADS, N_KV_HEADS):
                        before_shape = (BSZ, SEQ, heads, rotary_dim // 2)
                        after_shape = (BSZ, heads, SEQ, rotary_dim // 2)
                        expected_before = 4 if rope_before_head_transpose else 0
                        expected_after = 0 if rope_before_head_transpose else 4
                        self.assertEqual(
                            mul_shapes.count(before_shape), expected_before
                        )
                        self.assertEqual(mul_shapes.count(after_shape), expected_after)
