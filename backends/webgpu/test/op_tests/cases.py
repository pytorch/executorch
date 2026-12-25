# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""WebGPU op-test cases.

Declarative per-op suites for the manifest-driven op-test framework, mirroring the
Vulkan op-test authoring ergonomics. Each op reuses its `nn.Module` + generators from
the per-op `test_*.py`; new ops append a `@register_op_test` entry in their own tests-diff.
"""

import torch

from executorch.backends.webgpu.test.op_tests.test_suite import (
    Case,
    InputSpec,
    M1,
    M2,
    register_op_test,
    S,
    S1,
    S2,
    WebGPUTestSuite,
    XS,
)
from executorch.backends.webgpu.test.ops.test_add import (
    AddChainedModule,
    AddModule,
    AddSelfModule,
)
from executorch.backends.webgpu.test.ops.test_arange import ArangeModule
from executorch.backends.webgpu.test.ops.test_argmax import (
    argmax_tie_gen,
    ArgmaxModule,
    argmin_tie_gen,
    ArgminModule,
)
from executorch.backends.webgpu.test.ops.test_avg_pool2d import AvgPool2dModule
from executorch.backends.webgpu.test.ops.test_bitwise import (
    BITWISE_NOT_SHAPES,
    BitwiseAndModule,
    BitwiseNotModule,
    bw_gen_a,
)
from executorch.backends.webgpu.test.ops.test_bool_reduce import (
    ANY_CONFIGS as _ANY_CONFIGS,
    AnyDimModule,
    bool_pattern,
    BoolSumModule,
    SUM_CONFIGS as _BOOL_SUM_CONFIGS,
)
from executorch.backends.webgpu.test.ops.test_cat import (
    CatModule,
    CONFIGS as _CAT_CONFIGS,
)
from executorch.backends.webgpu.test.ops.test_compare import (
    _det_input as _compare_scalar_input,
    compare_gen_a,
    compare_gen_b,
    CompareModule,
    int_ramp as _compare_int_ramp,
    SCALAR_OPS as _COMPARE_SCALAR_OPS,
    ScalarCompareModule,
)
from executorch.backends.webgpu.test.ops.test_conv1d_dw import Conv1dDWModule
from executorch.backends.webgpu.test.ops.test_conv1d_pw import (
    Conv1dModule,
    Conv1dPwModule,
    GENERAL_CONFIGS as _CONV1D_CONFIGS,
)
from executorch.backends.webgpu.test.ops.test_conv_transpose1d import (
    CLAMP_CONFIGS as CONV_TRANSPOSE1D_CLAMP_CONFIGS,
    CONFIGS as CONV_TRANSPOSE1D_CONFIGS,
    ConvTranspose1dModule,
)
from executorch.backends.webgpu.test.ops.test_conv_with_clamp import ConvWithClampModule
from executorch.backends.webgpu.test.ops.test_elu_silu import (
    ELU_CONFIGS,
    EluModule,
    extreme_values,
    signed_ramp,
    SiluModule,
)
from executorch.backends.webgpu.test.ops.test_erf import (
    ErfGeluModule,
    ErfModule,
    signed_small,
    wide_ramp,
)
from executorch.backends.webgpu.test.ops.test_expand_copy import (
    CONFIGS as _EXPAND_COPY_CONFIGS,
    ExpandCopyModule,
    TYPED_CONFIGS as _EXPAND_COPY_TYPED_CONFIGS,
    typed_input as _expand_typed_input,
)
from executorch.backends.webgpu.test.ops.test_fill import (
    TYPED_CONFIGS as _FILL_TYPED_CONFIGS,
    TypedFullLikeModule,
)
from executorch.backends.webgpu.test.ops.test_flip import FlipModule
from executorch.backends.webgpu.test.ops.test_floor_divide import FloorDivideModule
from executorch.backends.webgpu.test.ops.test_grid_priors import GridPriorsModule
from executorch.backends.webgpu.test.ops.test_grid_sampler_2d import GridSampler2dModule
from executorch.backends.webgpu.test.ops.test_group_norm import GroupNormModule
from executorch.backends.webgpu.test.ops.test_index_select import IndexSelectModule
from executorch.backends.webgpu.test.ops.test_linear_dq8ca_q4gsw import (
    make_linear_dq8ca_q4gsw_module,
)
from executorch.backends.webgpu.test.ops.test_linear_q8ta_q8csw import (
    make_linear_q8ta_q8csw_module,
)
from executorch.backends.webgpu.test.ops.test_linear_qcs4w import (
    make_qcs4w_linear_module,
)
from executorch.backends.webgpu.test.ops.test_logical_and import (
    LOGICAL_BINARY_CASES,
    logical_binary_gen_a,
    logical_binary_gen_b,
    LogicalAndModule,
)
from executorch.backends.webgpu.test.ops.test_logical_or import (
    BitwiseOrModule,
    LogicalOrModule,
)
from executorch.backends.webgpu.test.ops.test_minimum import MinimumModule
from executorch.backends.webgpu.test.ops.test_mul import (
    CONFIGS as _MUL_CONFIGS,
    MulModule,
    MulScalarModule,
    SCALAR_CONFIGS as _MUL_SCALAR_CONFIGS,
)
from executorch.backends.webgpu.test.ops.test_permute import (
    CONFIGS as _PERMUTE_CONFIGS,
    PermuteModule,
)
from executorch.backends.webgpu.test.ops.test_pixel_shuffle import PixelShuffleModule
from executorch.backends.webgpu.test.ops.test_pow import PowModule
from executorch.backends.webgpu.test.ops.test_q8ta_add import Q8taAddModule
from executorch.backends.webgpu.test.ops.test_q8ta_conv2d import make_q8ta_conv2d_module
from executorch.backends.webgpu.test.ops.test_q8ta_conv2d_dw import (
    make_q8ta_conv2d_dw_module,
)
from executorch.backends.webgpu.test.ops.test_q8ta_conv2d_pw import (
    make_q8ta_conv2d_pw_module,
)
from executorch.backends.webgpu.test.ops.test_q8ta_conv2d_transposed import (
    make_q8ta_conv2d_transposed_module,
)
from executorch.backends.webgpu.test.ops.test_q8ta_linear import make_q8ta_linear_module
from executorch.backends.webgpu.test.ops.test_q8ta_pixel_shuffle import (
    Q8taPixelShuffleModule,
)
from executorch.backends.webgpu.test.ops.test_q8ta_relu import Q8taReluModule
from executorch.backends.webgpu.test.ops.test_quant import (
    DequantizeConstModule,
    QuantizeModule,
)
from executorch.backends.webgpu.test.ops.test_reduce import (
    amax_sign_trap_input,
    amax_tie_input,
    AmaxModule,
    amin_sign_trap_input,
    amin_tie_input,
    AminModule,
    EXTREMA_CONFIGS,
)
from executorch.backends.webgpu.test.ops.test_repeat import RepeatModule
from executorch.backends.webgpu.test.ops.test_rms_norm import (
    _CASES,
    _linspace_weight,
    _ramp,
    RmsNormModule,
)
from executorch.backends.webgpu.test.ops.test_rope_interleaved import (
    RopeInterleavedModule,
)
from executorch.backends.webgpu.test.ops.test_select import (
    CONFIGS as _SELECT_CONFIGS,
    SelectModule,
)
from executorch.backends.webgpu.test.ops.test_sigmoid import (
    _det_input as _sigmoid_det_input,
    _wide_det_input as _sigmoid_wide_det_input,
    N as _SIGMOID_N,
    SigmoidChainedModule,
    SigmoidModule,
)

from executorch.backends.webgpu.test.ops.test_slice import (
    CONFIGS as _SLICE_CONFIGS,
    SliceModule,
)

from executorch.backends.webgpu.test.ops.test_squeeze import (
    CONFIGS as _SQUEEZE_CONFIGS,
    SqueezeModule,
)

from executorch.backends.webgpu.test.ops.test_to_copy import (
    bool_tail_input,
    compare_to_copy_input_a,
    compare_to_copy_input_b,
    CompareToCopyBoolToFloatModule,
    to_copy_float_input,
    to_copy_int_input,
    ToCopyBoolToFloatModule,
    ToCopyFloatToIntToFloatModule,
    ToCopyIntToFloatModule,
)

from executorch.backends.webgpu.test.ops.test_unary_activations import (
    _lin as _unary_lin,
    CLAMP_CONFIGS,
    ClampModule,
    HARDTANH_CONFIGS,
    HardtanhModule,
    POW_SCALAR_CONFIGS,
    PowScalarModule,
    rope_angles,
    TRIG_LARGE,
    UNARY_G1,
    UnaryModule,
)
from executorch.backends.webgpu.test.ops.test_unsqueeze import (
    CONFIGS as _UNSQUEEZE_CONFIGS,
    UnsqueezeModule,
)
from executorch.backends.webgpu.test.ops.test_view_copy import (
    BOOL_CONFIGS as _VIEW_BOOL_CONFIGS,
    bool_input as _view_bool_input,
    CONFIGS as _VIEW_CONFIGS,
    ViewModule,
)
from executorch.backends.webgpu.test.ops.test_where import (
    _fp64_golden as _where_fp64_golden,
    WhereModule,
)

# rms_norm coverage is exactly the 15 cases the native test covered.
RMS_NORM_CASES = _CASES


def _add_factory(variant: str = "regular") -> torch.nn.Module:
    return {
        "regular": AddModule,
        "self": AddSelfModule,
        "chained": AddChainedModule,
    }[variant]()


@register_op_test("to_copy_bool_to_float")
def _to_copy_bool_to_float_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=CompareToCopyBoolToFloatModule,
        cases=[
            Case(
                inputs=(
                    InputSpec((n,), gen=compare_to_copy_input_a),
                    InputSpec((n,), gen=compare_to_copy_input_b),
                ),
                name=f"length_{n}",
            )
            for n in (1, 4, 5, 67)
        ],
        golden_dtype="float32",
    )


@register_op_test("to_copy_bool_input_to_float")
def _to_copy_bool_input_to_float_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=ToCopyBoolToFloatModule,
        cases=[
            Case(
                inputs=(InputSpec((n,), gen=bool_tail_input),),
                name=f"length_{n}",
            )
            for n in (1, 4, 5, 67)
        ],
        golden_dtype="float32",
    )


@register_op_test("add")
def _add_suite() -> WebGPUTestSuite:
    # Same-shape numeric coverage only: broadcast adds stay export-smoke in
    # ops/test_add.py because the kernel can't broadcast.
    return WebGPUTestSuite(
        module_factory=_add_factory,
        cases=[
            Case(
                name="regular_2d",
                construct={"variant": "regular"},
                inputs=((M1, M2), (M1, M2)),
            ),
            Case(
                name="regular_3d",
                construct={"variant": "regular"},
                inputs=((S, S1, S2), (S, S1, S2)),
            ),
            Case(
                name="regular_4d",
                construct={"variant": "regular"},
                inputs=((XS, S, S1, S2), (XS, S, S1, S2)),
            ),
            Case(name="self", construct={"variant": "self"}, inputs=((M1, M2),)),
            # "scalar" (x+3.0) is intentionally OMITTED — the WebGPU add kernel can't
            # do scalar/broadcast adds (0x30 at runtime); it stays export-smoke.
            Case(
                name="chained",
                construct={"variant": "chained"},
                inputs=((M1, M2), (M1, M2)),
            ),
        ],
    )


def _rms_norm_factory(hidden: int, eps: float, weight_fn) -> torch.nn.Module:
    model = RmsNormModule(hidden, eps=eps)
    with torch.no_grad():
        model.weight.copy_(weight_fn(hidden))
    return model


@register_op_test("rms_norm")
def _rms_norm_suite() -> WebGPUTestSuite:
    cases = []
    for c in RMS_NORM_CASES:
        shape = c["shape"]
        hidden = shape[-1]
        weight_fn = c.get("weight_fn", _linspace_weight)
        input_fn = c.get("input_fn", _ramp)
        cases.append(
            Case(
                name=c["name"],
                construct={"hidden": hidden, "eps": 1e-6, "weight_fn": weight_fn},
                inputs=(InputSpec(shape=shape, gen=input_fn),),
            )
        )
    return WebGPUTestSuite(module_factory=_rms_norm_factory, cases=cases)


@register_op_test("mul")
def _mul_suite() -> WebGPUTestSuite:
    # Full binary_op-family numeric coverage, including broadcast.
    return WebGPUTestSuite(
        module_factory=lambda: MulModule(),
        cases=[
            Case(name=name, inputs=(sa, sb)) for name, (sa, sb) in _MUL_CONFIGS.items()
        ],
    )


@register_op_test("mul_scalar")
def _mul_scalar_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=MulScalarModule,
        cases=[
            Case(name=name, construct={"scalar": scalar}, inputs=((4, 257),))
            for name, scalar in _MUL_SCALAR_CONFIGS.items()
        ]
        + [
            Case(name="rank4", construct={"scalar": 0.125}, inputs=((S1, S2, S2, M2),)),
            Case(
                name="param_input",
                construct={"scalar": -1.5, "param_shape": (4, 257)},
                inputs=((4, 257),),
            ),
        ],
        atol=1e-6,
        rtol=1e-6,
    )


def _fn_config_suite(module_cls, configs) -> WebGPUTestSuite:
    """Builder for ops whose per-case spec is a (shape, fn) pair (view/select/slice).
    The fn is a `construct` kwarg baked into the .pte module, never a serialized input.
    """
    return WebGPUTestSuite(
        module_factory=lambda fn: module_cls(fn),
        cases=[
            Case(name=n, construct={"fn": fn}, inputs=(shape,))
            for n, (shape, fn) in configs.items()
        ],
        golden_dtype="float32",  # gather/copy: fp64 bit-identical, skip dual-oracle
    )


@register_op_test("minimum")
def _minimum_suite() -> WebGPUTestSuite:
    # Same-shape and mixed-rank broadcast numeric coverage.
    return WebGPUTestSuite(
        module_factory=lambda: MinimumModule(),
        cases=[
            Case(name="2d", inputs=((M1, M2), (M1, M2))),
            Case(name="3d", inputs=((S, S1, S2), (S, S1, S2))),
            Case(
                name="broadcast_3d_2d",
                inputs=(
                    InputSpec(shape=(2, 3, 8), gen=_unary_lin(-3.0, 3.0)),
                    InputSpec(shape=(3, 1), gen=_unary_lin(-2.0, 4.0)),
                ),
            ),
        ],
    )


@register_op_test("compare_scalar")
def _compare_scalar_suite() -> WebGPUTestSuite:
    # aten.<op>.Scalar on fp32 and int32 inputs (int64 inputs, e.g. token ids,
    # are downcast to int32 on device) -> byte-packed bool.
    cases = []
    for op in _COMPARE_SCALAR_OPS:
        cases.append(
            Case(
                name=f"{op}_fp32",
                construct={"op": op, "scalar": 0.0},
                inputs=(InputSpec(shape=(3, 5), gen=_compare_scalar_input),),
            )
        )
        for label, scalar in (("int", 3), ("token", 32), ("float", 2.5)):
            cases.append(
                Case(
                    name=f"{op}_int32_{label}_scalar",
                    construct={"op": op, "scalar": scalar},
                    inputs=(InputSpec(shape=(2, 37), gen=_compare_int_ramp),),
                )
            )
    # One output word per thread: past 64 * 65535 words the grid must fold
    # into 2D (export-gated: ~67 MB input).
    cases.append(
        Case(
            name="eq_fp32_dispatch_2d_boundary",
            construct={"op": "eq", "scalar": 0.0},
            inputs=(InputSpec(shape=(4 * 64 * 65535 + 4,), gen=_compare_scalar_input),),
            heavy=True,
        )
    )
    return WebGPUTestSuite(
        module_factory=ScalarCompareModule, cases=cases, golden_dtype="float32"
    )


def _compare_suite(op: str) -> WebGPUTestSuite:
    # Distinct inputs and tail shapes cover byte-exact packed BOOL output.
    def case(name, shape):
        return Case(
            name=name,
            inputs=(
                InputSpec(shape=shape, gen=compare_gen_a),
                InputSpec(shape=shape, gen=compare_gen_b),
            ),
        )

    return WebGPUTestSuite(
        module_factory=lambda: CompareModule(op),
        cases=[
            case("tail_1", (1,)),
            case("tail_5", (5,)),
            case("tail_67", (67,)),
            case("2d", (4, 8)),
            case("3d", (2, 3, 8)),
            case("sq", (16, 16)),
        ],
        golden_dtype="bool",
    )


@register_op_test("eq")
def _eq_suite() -> WebGPUTestSuite:
    return _compare_suite("eq")


@register_op_test("lt")
def _lt_suite() -> WebGPUTestSuite:
    return _compare_suite("lt")


@register_op_test("le")
def _le_suite() -> WebGPUTestSuite:
    return _compare_suite("le")


@register_op_test("gt")
def _gt_suite() -> WebGPUTestSuite:
    return _compare_suite("gt")


@register_op_test("ge")
def _ge_suite() -> WebGPUTestSuite:
    return _compare_suite("ge")


def _logical_binary_suite(module_factory) -> WebGPUTestSuite:
    # Every packed u32 receives all four Boolean pairs in byte order.
    def case(name, shape):
        return Case(
            name=name,
            construct={"shape": shape},
            inputs=(
                InputSpec(shape=shape, gen=logical_binary_gen_a),
                InputSpec(shape=shape, gen=logical_binary_gen_b),
            ),
        )

    return WebGPUTestSuite(
        module_factory=module_factory,
        cases=[case(name, shape) for name, shape in LOGICAL_BINARY_CASES],
        golden_dtype="float32",
    )


@register_op_test("logical_and")
def _logical_and_suite() -> WebGPUTestSuite:
    return _logical_binary_suite(lambda shape: LogicalAndModule(shape))


@register_op_test("bitwise_and")
def _bitwise_and_suite() -> WebGPUTestSuite:
    return _logical_binary_suite(lambda shape: BitwiseAndModule(shape))


@register_op_test("bitwise_not")
def _bitwise_not_suite() -> WebGPUTestSuite:
    # bool NOT (1-x): one mask derived on-GPU from a float input via gt.Tensor
    # (baked zeros), inverted -> bool (~50% True); all shapes numel % 4 == 0.
    def case(name, shape):
        return Case(
            name=name,
            construct={"shape": shape},
            inputs=(InputSpec(shape=shape, gen=bw_gen_a),),
        )

    return WebGPUTestSuite(
        module_factory=lambda shape: BitwiseNotModule(shape),
        cases=[
            case(name, shape)
            for name, shape in zip(("2d", "3d", "sq"), BITWISE_NOT_SHAPES)
        ],
        golden_dtype="float32",
    )


@register_op_test("logical_or")
def _logical_or_suite() -> WebGPUTestSuite:
    return _logical_binary_suite(lambda shape: LogicalOrModule(shape))


@register_op_test("bitwise_or")
def _bitwise_or_suite() -> WebGPUTestSuite:
    return _logical_binary_suite(lambda shape: BitwiseOrModule(shape))


@register_op_test("pow")
def _pow_suite() -> WebGPUTestSuite:
    # Positive base avoids pow(neg, frac)=NaN; exponent spans negative+positive.
    return WebGPUTestSuite(
        module_factory=lambda: PowModule(),
        cases=[
            Case(
                name="2d",
                inputs=(
                    InputSpec(shape=(M1, M2), gen=_unary_lin(0.1, 3.0)),
                    InputSpec(shape=(M1, M2), gen=_unary_lin(-2.0, 3.0)),
                ),
            ),
            Case(
                name="3d",
                inputs=(
                    InputSpec(shape=(S, S1, S2), gen=_unary_lin(0.1, 3.0)),
                    InputSpec(shape=(S, S1, S2), gen=_unary_lin(-2.0, 3.0)),
                ),
            ),
            Case(
                name="broadcast_3d_2d",
                inputs=(
                    InputSpec(shape=(2, 3, 8), gen=_unary_lin(0.1, 3.0)),
                    InputSpec(shape=(3, 1), gen=_unary_lin(-2.0, 3.0)),
                ),
            ),
        ],
    )


def _floor_div_golden(module, inputs):
    # Vulkan-faithful oracle: floor(a/b) in fp32 (Vulkan glsl OPERATOR floor(X/Y)),
    # NOT torch's fmod-corrected div_floor which can differ by 1 at fp boundaries.
    return torch.floor(inputs[0] / inputs[1])


@register_op_test("floor_divide")
def _floor_divide_suite() -> WebGPUTestSuite:
    # aten.div.Tensor_mode; divisor bounded away from zero. golden_fn = the
    # Vulkan floor(a/b) formula (same formula as the fp32 kernel).
    return WebGPUTestSuite(
        module_factory=lambda: FloorDivideModule(),
        cases=[
            Case(
                name="2d",
                inputs=(
                    InputSpec(shape=(M1, M2), gen=_unary_lin(-8.0, 8.0)),
                    InputSpec(shape=(M1, M2), gen=_unary_lin(0.5, 4.0)),
                ),
                golden_fn=_floor_div_golden,
            ),
            Case(
                name="3d",
                inputs=(
                    InputSpec(shape=(S, S1, S2), gen=_unary_lin(-8.0, 8.0)),
                    InputSpec(shape=(S, S1, S2), gen=_unary_lin(0.5, 4.0)),
                ),
                golden_fn=_floor_div_golden,
            ),
            Case(
                name="broadcast_3d_2d",
                inputs=(
                    InputSpec(shape=(2, 3, 8), gen=_unary_lin(-8.0, 8.0)),
                    InputSpec(shape=(3, 1), gen=_unary_lin(0.5, 4.0)),
                ),
                golden_fn=_floor_div_golden,
            ),
        ],
    )


def _reduce_suite(module_cls, op: str) -> WebGPUTestSuite:
    generators = {
        ("amax", "sign_trap"): amax_sign_trap_input,
        ("amax", "tie"): amax_tie_input,
        ("amin", "sign_trap"): amin_sign_trap_input,
        ("amin", "tie"): amin_tie_input,
    }
    cases = []
    for name, shape, dim, keepdim, input_class in EXTREMA_CONFIGS:
        inputs = (shape,)
        kwargs = {}
        if input_class != "default":
            inputs = (InputSpec(shape=shape, gen=generators[(op, input_class)]),)
            kwargs = {"atol": 0.0, "rtol": 0.0}
        cases.append(
            Case(
                name=name,
                construct={"keepdim": keepdim, "dim": dim},
                inputs=inputs,
                **kwargs,
            )
        )
    return WebGPUTestSuite(
        module_factory=module_cls,
        cases=cases,
    )


@register_op_test("any_dim")
def _any_dim_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=AnyDimModule,
        cases=[
            Case(
                name=name,
                construct={"dim": dim, "keepdim": keepdim},
                inputs=(InputSpec(shape=shape, gen=bool_pattern),),
            )
            for name, (shape, dim, keepdim) in _ANY_CONFIGS.items()
        ],
        golden_dtype="float32",
    )


@register_op_test("sum_bool")
def _sum_bool_suite() -> WebGPUTestSuite:
    # Counts are exact: int64 goldens compare exactly, the fp32 one with atol=0.
    return WebGPUTestSuite(
        module_factory=BoolSumModule,
        cases=[
            Case(
                name=name,
                construct={"dim": dim, "keepdim": keepdim, "dtype": dtype},
                inputs=(InputSpec(shape=shape, gen=bool_pattern),),
            )
            for name, (shape, dim, keepdim, dtype) in _BOOL_SUM_CONFIGS.items()
        ],
        atol=0.0,
        rtol=0.0,
        golden_dtype="float32",
    )


@register_op_test("amax")
def _amax_suite() -> WebGPUTestSuite:
    return _reduce_suite(AmaxModule, "amax")


@register_op_test("amin")
def _amin_suite() -> WebGPUTestSuite:
    return _reduce_suite(AminModule, "amin")


@register_op_test("fill_typed")
def _fill_typed_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=TypedFullLikeModule,
        cases=[
            Case(name=name, construct={"val": val, "dtype": dtype}, inputs=(shape,))
            for name, (shape, val, dtype) in _FILL_TYPED_CONFIGS.items()
        ],
        atol=0.0,
        rtol=0.0,
        golden_dtype="float32",
    )


@register_op_test("flip")
def _flip_suite() -> WebGPUTestSuite:
    # Reverse various dims; pure data movement -> float32 oracle.
    return WebGPUTestSuite(
        module_factory=lambda dims: FlipModule(dims),
        cases=[
            Case(name="last", construct={"dims": [-1]}, inputs=((M1, M2),)),
            Case(name="dim0", construct={"dims": [0]}, inputs=((M1, M2),)),
            Case(name="both_3d", construct={"dims": [0, 2]}, inputs=((S, S1, S2),)),
            Case(name="mid_3d", construct={"dims": [1]}, inputs=((S, S1, S2),)),
            Case(
                name="multi_4d",
                construct={"dims": [1, 3]},
                inputs=((XS, S, S1, S2),),
            ),
        ],
        golden_dtype="float32",
    )


@register_op_test("repeat")
def _repeat_suite() -> WebGPUTestSuite:
    # Tile along dims; pure data movement -> float32 oracle.
    return WebGPUTestSuite(
        module_factory=lambda repeats: RepeatModule(repeats),
        cases=[
            Case(name="tile_1d", construct={"repeats": [2]}, inputs=((XS,),)),
            Case(name="tile_2d", construct={"repeats": [2, 2]}, inputs=((XS, S),)),
            Case(
                name="prepend_3d",
                construct={"repeats": [1, 3, 2]},
                inputs=((XS, S),),
            ),
            Case(
                name="prepend_ext",
                construct={"repeats": [2, 3, 1]},
                inputs=((XS, S),),
            ),
            Case(
                name="tile_3d",
                construct={"repeats": [2, 1, 2]},
                inputs=((XS, S, S1),),
            ),
        ],
        golden_dtype="float32",
    )


@register_op_test("conv1d_pw")
def _conv1d_pw_suite() -> WebGPUTestSuite:
    # Pointwise 1D conv (aten.convolution, K=1 matmul); fp64 oracle.
    def mk(in_channels, out_channels, bias):
        return Conv1dPwModule(in_channels, out_channels, bias)

    def case(name, N, ic, oc, L, bias):
        return Case(
            name=name,
            construct={"in_channels": ic, "out_channels": oc, "bias": bias},
            inputs=((N, ic, L),),
        )

    return WebGPUTestSuite(
        module_factory=mk,
        cases=[
            case("ic4_oc6", 1, 4, 6, 5, True),
            case("square", 1, 3, 3, 7, True),
            case("oc2_nobias", 1, 5, 2, 4, False),
            case("ic8_oc8", 1, 8, 8, 3, True),
            case("batch2", 2, 3, 4, 5, True),
        ],
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("conv1d_dw")
def _conv1d_dw_suite() -> WebGPUTestSuite:
    # Depthwise 1D conv (aten.convolution, depthwise config); fp64 oracle.
    def mk(C, kernel, stride, padding, dilation, bias):
        return Conv1dDWModule(C, kernel, stride, padding, dilation, bias)

    def case(name, C, L, kernel, stride, padding, dilation, bias):
        return Case(
            name=name,
            construct={
                "C": C,
                "kernel": kernel,
                "stride": stride,
                "padding": padding,
                "dilation": dilation,
                "bias": bias,
            },
            inputs=((1, C, L),),
        )

    return WebGPUTestSuite(
        module_factory=mk,
        cases=[
            case("k3s1p1", 4, 8, 3, 1, 1, 1, True),
            case("k3s2p1", 4, 8, 3, 2, 1, 1, True),
            case("dil2", 3, 10, 3, 1, 2, 2, True),
            case("k5_nobias", 5, 7, 5, 1, 0, 1, False),
            case("single_channel_route", 1, 8, 3, 1, 1, 1, True),
        ],
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("conv1d")
def _conv1d_suite() -> WebGPUTestSuite:
    # General NCL conv1d; neighboring suites cover the retained fast paths.
    def case(name, cfg):
        n, ic, oc, length, kernel, stride, padding, dilation, bias = cfg
        return Case(
            name=name,
            construct={
                "in_channels": ic,
                "out_channels": oc,
                "kernel_size": kernel,
                "stride": stride,
                "padding": padding,
                "dilation": dilation,
                "bias": bias,
            },
            inputs=((n, ic, length),),
        )

    dynamic_cfg = _CONV1D_CONFIGS["voxtral_stride1"]
    n, ic, oc, length, kernel, stride, padding, dilation, bias = dynamic_cfg
    dynamic_length = torch.export.Dim("manifest_conv1d_length", min=7, max=length)
    return WebGPUTestSuite(
        module_factory=Conv1dModule,
        cases=[
            *[case(name, cfg) for name, cfg in _CONV1D_CONFIGS.items()],
            Case(
                name="dynamic_length_10_to_7",
                construct={
                    "in_channels": ic,
                    "out_channels": oc,
                    "kernel_size": kernel,
                    "stride": stride,
                    "padding": padding,
                    "dilation": dilation,
                    "bias": bias,
                },
                export_inputs=((n, ic, length),),
                inputs=((n, ic, 7),),
                dynamic_shapes=({2: dynamic_length},),
            ),
        ],
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("apply_rotary_emb_interleaved")
def _rope_interleaved_suite() -> WebGPUTestSuite:
    # Pair-interleaved rope (direct custom-op call); CPU eager golden.
    def case(name, in_shape, freqs_shape):
        return Case(name=name, construct={}, inputs=(in_shape, freqs_shape))

    return WebGPUTestSuite(
        module_factory=lambda: RopeInterleavedModule(),
        cases=[
            case("bnc", (1, 4, 8), (4, 8)),
            case("batch", (2, 3, 8), (3, 8)),
            case("c4", (1, 5, 4), (5, 4)),
            case("c16", (1, 2, 16), (2, 16)),
        ],
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("grid_sampler_2d")
def _grid_sampler_2d_suite() -> WebGPUTestSuite:
    # Bilinear grid sample (border, align_corners); real fp math -> fp64 oracle.
    return WebGPUTestSuite(
        module_factory=lambda: GridSampler2dModule(),
        cases=[
            Case(name="sq", construct={}, inputs=((1, 2, 4, 4), (1, 3, 3, 2))),
            Case(
                name="wide_in",
                construct={},
                inputs=((1, 1, 3, 5), (1, 4, 4, 2)),
            ),
            Case(name="batch", construct={}, inputs=((2, 3, 4, 4), (2, 2, 6, 2))),
        ],
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("pixel_shuffle")
def _pixel_shuffle_suite() -> WebGPUTestSuite:
    # Channel->space rearrange; pure data movement -> float32 oracle.
    return WebGPUTestSuite(
        module_factory=lambda r: PixelShuffleModule(r),
        cases=[
            Case(name="r2", construct={"r": 2}, inputs=((1, 8, 2, 3),)),
            Case(name="r2_batch", construct={"r": 2}, inputs=((2, 4, 3, 3),)),
            Case(name="r3", construct={"r": 3}, inputs=((1, 9, 2, 2),)),
            Case(name="r2_3d", construct={"r": 2}, inputs=((4, 2, 2),)),
        ],
        golden_dtype="float32",
    )


@register_op_test("avg_pool2d")
def _avg_pool2d_suite() -> WebGPUTestSuite:
    # Windowed spatial average; real fp math -> float64 oracle at 1e-3.
    def mk(kernel, stride, padding, count_include_pad, ceil_mode, divisor):
        return AvgPool2dModule(
            kernel, stride, padding, count_include_pad, ceil_mode, divisor
        )

    def case(name, k, s, p, cip, ceil_mode, divisor, shape):
        return Case(
            name=name,
            construct={
                "kernel": k,
                "stride": s,
                "padding": p,
                "count_include_pad": cip,
                "ceil_mode": ceil_mode,
                "divisor": divisor,
            },
            inputs=(shape,),
        )

    return WebGPUTestSuite(
        module_factory=mk,
        cases=[
            case("basic", [2, 2], [2, 2], [0, 0], True, False, None, (1, 2, 4, 4)),
            case("pad_cip", [3, 3], [2, 2], [1, 1], True, False, None, (1, 2, 5, 5)),
            case("pad_nocip", [3, 3], [2, 2], [1, 1], False, False, None, (1, 2, 5, 5)),
            case("asym", [3, 2], [2, 3], [1, 1], True, False, None, (2, 3, 5, 7)),
            case("divisor", [2, 2], [2, 2], [0, 0], True, False, 3, (1, 1, 4, 4)),
            # ceil_mode: last window overhangs -> exercises the overhang divisor
            # branch (beh/bew > 0) + the ceil output-size (3x3 vs floor 2x2).
            case("ceil_cip", [2, 2], [2, 2], [0, 0], True, True, None, (1, 1, 5, 5)),
            case("ceil_nocip", [3, 3], [2, 2], [0, 0], False, True, None, (1, 2, 5, 5)),
        ],
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("native_group_norm")
def _group_norm_suite() -> WebGPUTestSuite:
    # 2-pass norm returning (out, mean, rstd); the multi-output golden verifies
    # both the reduce (mean/rstd) and normalize (out) passes. float64 oracle.
    return WebGPUTestSuite(
        module_factory=lambda num_channels, num_groups: GroupNormModule(
            num_channels, num_groups
        ),
        cases=[
            Case(
                name="c4_g2",
                construct={"num_channels": 4, "num_groups": 2},
                inputs=((2, 4, 3, 5),),
            ),
            Case(
                name="c6_g3",
                construct={"num_channels": 6, "num_groups": 3},
                inputs=((1, 6, 2, 2),),
            ),
            Case(
                name="c4_g1",
                construct={"num_channels": 4, "num_groups": 1},
                inputs=((1, 4, 3, 3),),
            ),
        ],
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("index_select")
def _index_select_suite() -> WebGPUTestSuite:
    # Gather rows along dim via a baked int index; float32 oracle. Only the float
    # input is a runtime tensor (the index is a graph constant).
    return WebGPUTestSuite(
        module_factory=lambda dim, index: IndexSelectModule(dim, index),
        cases=[
            Case(
                name="dim0_1d",
                construct={"dim": 0, "index": [0, 2, 4, 1]},
                inputs=((S,),),
            ),
            Case(
                name="dim0_2d",
                construct={"dim": 0, "index": [3, 0, 1]},
                inputs=((XS + 1, S1),),
            ),
            Case(
                name="dim1_2d",
                construct={"dim": 1, "index": [5, 2, 0, 2]},
                inputs=((XS + 1, S1),),
            ),
            Case(
                name="dim1_3d",
                construct={"dim": 1, "index": [4, 0, 2]},
                inputs=((XS, S, S1),),
            ),
            Case(
                name="dim2_3d",
                construct={"dim": 2, "index": [6, 1, 4]},
                inputs=((XS, S, S1),),
            ),
        ],
        golden_dtype="float32",
    )


@register_op_test("conv_with_clamp")
def _conv_with_clamp_suite() -> WebGPUTestSuite:
    # nn.Conv2d + F.relu6 / F.relu -> delegated et_vk.conv_with_clamp (fp32 conv
    # + clamp [0,6] / [0,inf)). Golden = fp32 eager. groups==1 convs large enough
    # for a tiled kernel run on it with the clamp fused: pw_relu6_large (1x1,
    # inputs scaled so both bounds clip), huge_dilation/huge_footprint (footprint
    # too big for shared memory) and wide_grid_limit on the GEMM; wide_relu_large
    # (no upper bound, multi-tile OC), saturate_large and asym_large on
    # conv2d_shmem. Smaller convs (the rest, incl. oc3_large), grouped (groups=2)
    # and outputs too large for the GEMM grid stay on the direct conv_with_clamp
    # kernel.
    def case(
        name,
        shape,
        ic,
        oc,
        k,
        stride,
        padding,
        dilation,
        bias=True,
        groups=1,
        act="relu6",
        heavy=False,
    ):
        return Case(
            name=name,
            construct={
                "ic": ic,
                "oc": oc,
                "k": k,
                "stride": stride,
                "padding": padding,
                "dilation": dilation,
                "bias": bias,
                "groups": groups,
                "act": act,
            },
            inputs=(shape,),
            heavy=heavy,
        )

    return WebGPUTestSuite(
        module_factory=lambda **kw: ConvWithClampModule(**kw),
        cases=[
            case("k3p1", (1, 4, 8, 8), 4, 8, 3, 1, 1, 1),
            case("stride2", (1, 3, 10, 10), 3, 6, 3, 2, 1, 1),
            case("dil2", (2, 3, 9, 9), 3, 5, 3, 1, 2, 2),
            case("no_bias", (1, 4, 8, 8), 4, 8, 3, 1, 1, 1, bias=False),
            # Fully axis-asymmetric (Kh!=Kw, H!=W, sh!=sw, ph!=pw, dh!=dw) so an
            # H<->W index swap would diverge from the golden.
            case("asym", (1, 3, 7, 9), 3, 5, (2, 3), (1, 2), (1, 0), (2, 1)),
            case("wide_relu", (1, 16, 12, 12), 16, 40, 3, 1, 1, 1, act="relu"),
            case(
                "saturate",
                InputSpec(
                    shape=(1, 8, 10, 10),
                    gen=lambda s: 20
                    * torch.randn(s, generator=torch.Generator().manual_seed(0)),
                ),
                8,
                8,
                3,
                1,
                1,
                1,
            ),
            case("pw_relu6", (1, 16, 9, 7), 16, 24, 1, 1, 0, 1),
            case("grouped", (1, 8, 8, 8), 8, 8, 3, 1, 1, 1, groups=2),
            # GEMM tiles would be mostly padding (OC and reduction tiny) -> direct.
            case("tiny_relu", (1, 1, 32, 32), 1, 1, 1, 1, 0, 1, act="relu"),
            case("wide_relu_large", (1, 16, 66, 130), 16, 40, 3, 1, 1, 1, act="relu"),
            case(
                "pw_relu6_large",
                InputSpec(
                    shape=(1, 16, 65, 127),
                    gen=lambda s: 20
                    * torch.randn(s, generator=torch.Generator().manual_seed(0)),
                ),
                16,
                24,
                1,
                1,
                0,
                1,
            ),
            # Passes the GEMM fill gate but needs more tiles than one dispatch
            # dimension allows -> direct kernel.
            case(
                "pw_relu_grid_limit",
                (1, 16, 2048, 1024),
                16,
                8,
                1,
                1,
                0,
                1,
                act="relu",
                heavy=True,
            ),
            case(
                "saturate_large",
                InputSpec(
                    shape=(1, 8, 70, 118),
                    gen=lambda s: 20
                    * torch.randn(s, generator=torch.Generator().manual_seed(0)),
                ),
                8,
                24,
                3,
                1,
                1,
                1,
            ),
            case("asym_large", (1, 8, 70, 240), 8, 24, (2, 3), (1, 2), (1, 0), (2, 1)),
            # Footprint too large for shared memory (no 32-bit wrap) -> GEMM.
            case("huge_dilation", (1, 2, 70, 118), 2, 24, 3, 1, 16379, 16379),
            # Each footprint side ~2^32 (no 64-bit wrap either) -> GEMM.
            case(
                "huge_footprint",
                (1, 2, 70, 118),
                2,
                24,
                3,
                1,
                (2147483646, 2147483640),
                (2147483646, 2147483640),
            ),
            # Large enough for conv2d_shmem, but the small-OC decline runs first
            # -> direct kernel.
            case("oc3_large", (1, 8, 258, 260), 8, 3, 3, 1, 1, 1),
            # Shared-memory grid exceeds one dispatch dimension -> GEMM.
            case(
                "wide_grid_limit",
                (1, 8, 2, 16369),
                8,
                2017,
                (2, 1),
                1,
                0,
                1,
                heavy=True,
            ),
        ],
        golden_dtype="float32",
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("grid_priors")
def _grid_priors_suite() -> WebGPUTestSuite:
    # Detection anchor-grid op: out [H*W, 2] from the input's H/W (values unused)
    # + baked stride/offset. Pure computed output -> float32 oracle. `offset0`
    # covers offset=0; the shapes span square + non-square H/W.
    def case(name, shape, stride, offset):
        return Case(
            name=name,
            construct={"stride": stride, "offset": offset},
            inputs=(shape,),
        )

    return WebGPUTestSuite(
        module_factory=lambda stride, offset: GridPriorsModule(stride, offset),
        cases=[
            case("s8", (1, 3, 8, 10), 8, 0.5),
            case("s16", (1, 3, 4, 4), 16, 0.0),
            case("offset0", (1, 3, 5, 7), 4, 0.0),
        ],
        golden_dtype="float32",
    )


@register_op_test("view_copy")
def _view_copy_suite() -> WebGPUTestSuite:
    return _fn_config_suite(ViewModule, _VIEW_CONFIGS)


@register_op_test("view_bool")
def _view_bool_suite() -> WebGPUTestSuite:
    # view / unsqueeze / squeeze / clone flat copies of byte-packed bool tensors.
    return WebGPUTestSuite(
        module_factory=lambda fn: ViewModule(fn),
        cases=[
            Case(
                name=n,
                construct={"fn": fn},
                inputs=(InputSpec(shape=shape, gen=_view_bool_input),),
            )
            for n, (shape, fn) in _VIEW_BOOL_CONFIGS.items()
        ],
        golden_dtype="float32",
    )


def _to_copy_factory(variant: str) -> torch.nn.Module:
    return {
        "int_to_float": ToCopyIntToFloatModule,
        "float_roundtrip": ToCopyFloatToIntToFloatModule,
    }[variant]()


@register_op_test("to_copy")
def _to_copy_suite() -> WebGPUTestSuite:
    cases = []
    for n in (63, 64, 65, 257):
        cases.extend(
            [
                Case(
                    name=f"int_to_float_{n}",
                    construct={"variant": "int_to_float"},
                    inputs=(InputSpec(shape=(n,), gen=to_copy_int_input),),
                ),
                Case(
                    name=f"float_roundtrip_{n}",
                    construct={"variant": "float_roundtrip"},
                    inputs=(InputSpec(shape=(n,), gen=to_copy_float_input),),
                ),
            ]
        )
    return WebGPUTestSuite(
        module_factory=_to_copy_factory,
        cases=cases,
        golden_dtype="float32",
    )


@register_op_test("select")
def _select_suite() -> WebGPUTestSuite:
    return _fn_config_suite(SelectModule, _SELECT_CONFIGS)


def _sigmoid_full_range(_shape) -> torch.Tensor:
    # Reuses the monolith's saturation-tail input (linspace(-12, 12)).
    return _sigmoid_det_input()


def _sigmoid_wide_range(_shape) -> torch.Tensor:
    return _sigmoid_wide_det_input()


def _sigmoid_factory(variant: str = "regular") -> torch.nn.Module:
    return {
        "regular": SigmoidModule,
        "chained": SigmoidChainedModule,
    }[variant]()


@register_op_test("sigmoid")
def _sigmoid_suite() -> WebGPUTestSuite:
    # sigmoid has no CONFIGS table; cover unary shapes directly (tol 1e-4).
    return WebGPUTestSuite(
        module_factory=_sigmoid_factory,
        cases=[
            Case(name="vec", inputs=((M1,),)),
            Case(name="mat", inputs=((M1, M2),)),
            Case(name="rank3", inputs=((S1, M1, M2),)),
            Case(name="rank4", inputs=((S1, S2, S2, M2),)),
            # Saturation tails sigmoid(+-12) (~6e-6 / 0.999994) that randn shapes miss.
            Case(
                name="saturation",
                inputs=(InputSpec(shape=(_SIGMOID_N,), gen=_sigmoid_full_range),),
            ),
            Case(
                name="wide_saturation",
                inputs=(InputSpec(shape=(_SIGMOID_N,), gen=_sigmoid_wide_range),),
            ),
            Case(
                name="chained",
                construct={"variant": "chained"},
                inputs=(InputSpec(shape=(_SIGMOID_N,), gen=_sigmoid_full_range),),
            ),
        ],
        atol=1e-4,
        rtol=1e-4,
    )


@register_op_test("squeeze")
def _squeeze_suite() -> WebGPUTestSuite:
    # CONFIGS: name -> (shape, dim) where dim is an int or a tuple.
    return WebGPUTestSuite(
        module_factory=lambda dim: SqueezeModule(dim),
        cases=[
            Case(name=n, construct={"dim": dim}, inputs=(shape,))
            for n, (shape, dim) in _SQUEEZE_CONFIGS.items()
        ],
        golden_dtype="float32",  # reshape copies values; fp64 bit-identical
    )


@register_op_test("unsqueeze")
def _unsqueeze_suite() -> WebGPUTestSuite:
    # CONFIGS: name -> (shape, dim).
    return WebGPUTestSuite(
        module_factory=lambda dim: UnsqueezeModule(dim),
        cases=[
            Case(name=n, construct={"dim": dim}, inputs=(shape,))
            for n, (shape, dim) in _UNSQUEEZE_CONFIGS.items()
        ],
        golden_dtype="float32",  # reshape copies values; fp64 bit-identical
    )


@register_op_test("slice")
def _slice_suite() -> WebGPUTestSuite:
    suite = _fn_config_suite(SliceModule, _SLICE_CONFIGS)
    # Output past the 65535 x 64 1D dispatch limit -> 2D-folded grid.
    suite.cases.append(
        Case(
            name="grid_limit",
            construct={"fn": lambda x: x[:, :1]},
            inputs=((1, 2, 2100, 2100),),
            heavy=True,
        )
    )
    return suite


@register_op_test("permute")
def _permute_suite() -> WebGPUTestSuite:
    # CONFIGS: name -> (shape, perm-tuple).
    return WebGPUTestSuite(
        module_factory=lambda perm: PermuteModule(perm),
        cases=[
            Case(name=n, construct={"perm": perm}, inputs=(shape,))
            for n, (shape, perm) in _PERMUTE_CONFIGS.items()
        ],
        golden_dtype="float32",  # permutation reorders values; fp64 bit-identical
    )


@register_op_test("cat")
def _cat_suite() -> WebGPUTestSuite:
    # CONFIGS: name -> (list_of_input_shapes, dim). Variadic input count per case.
    return WebGPUTestSuite(
        module_factory=lambda dim: CatModule(dim),
        cases=[
            Case(name=n, construct={"dim": dim}, inputs=tuple(shapes))
            for n, (shapes, dim) in _CAT_CONFIGS.items()
        ]
        + [
            # Per-input dispatch past the 65535 x 64 1D limit -> 2D-folded grid.
            Case(
                name="grid_limit",
                construct={"dim": 1},
                inputs=((1, 1, 2100, 2100), (1, 1, 2100, 2100)),
                heavy=True,
            )
        ],
        golden_dtype="float32",  # concatenation copies values; fp64 bit-identical
    )


from executorch.backends.webgpu.test.ops.test_gelu import (
    _det_input as _gelu_det_input,
    GeluModule,
    N as _GELU_N,
)

_GELU_2D_DISPATCH_BOUNDARY = 4 * 64 * 65535 + 1
_EXPAND_COPY_2D_DISPATCH_BOUNDARY = 64 * 65535 + 1


def _gelu_full_range(_shape) -> torch.Tensor:
    # Reuse the deterministic linspace(-6, 6) spanning negatives/zero/positives.
    return _gelu_det_input()


@register_op_test("expand_copy")
def _expand_copy_suite() -> WebGPUTestSuite:
    cases = [
        Case(name=name, construct={"shape": out_shape}, inputs=(in_shape,))
        for name, (in_shape, out_shape) in _EXPAND_COPY_CONFIGS.items()
    ]
    cases += [
        Case(
            name=name,
            construct={"shape": out_shape, "as_float": dtype == torch.int32},
            inputs=(InputSpec(shape=in_shape, gen=_expand_typed_input(dtype)),),
        )
        for name, (dtype, in_shape, out_shape) in _EXPAND_COPY_TYPED_CONFIGS.items()
    ]
    cases.append(
        Case(
            name="dispatch_2d_boundary",
            construct={"shape": (_EXPAND_COPY_2D_DISPATCH_BOUNDARY,)},
            inputs=((1,),),
            heavy=True,
        )
    )
    return WebGPUTestSuite(
        module_factory=ExpandCopyModule,
        cases=cases,
        golden_dtype="float32",
    )


@register_op_test("gelu")
def _gelu_suite() -> WebGPUTestSuite:
    # erf ("none") is the Florence-2/BART + PyTorch default; tanh is the approx.
    return WebGPUTestSuite(
        module_factory=lambda approximate: GeluModule(approximate),
        cases=[
            Case(name="erf_vec", construct={"approximate": "none"}, inputs=((M1,),)),
            Case(name="erf_mat", construct={"approximate": "none"}, inputs=((M1, M2),)),
            Case(
                name="erf_rank3",
                construct={"approximate": "none"},
                inputs=((S1, M1, M2),),
            ),
            Case(
                name="tanh_mat", construct={"approximate": "tanh"}, inputs=((M1, M2),)
            ),
            Case(
                name="erf_range",
                construct={"approximate": "none"},
                inputs=(InputSpec(shape=(_GELU_N,), gen=_gelu_full_range),),
            ),
            Case(
                name="erf_dispatch_2d_boundary",
                construct={"approximate": "none"},
                inputs=(InputSpec(shape=(_GELU_2D_DISPATCH_BOUNDARY,), gen="ramp"),),
                heavy=True,
            ),
        ],
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_layer_norm import (
    _ramp as _ln_ramp,
    make_layer_norm,
)
from executorch.backends.webgpu.test.ops.test_lfm3_layers import (
    AddNormLinearModule,
    AttentionPrepModule,
    PREP_HEAD_DIM,
    RmsNormAddModule,
    RmsNormAddNormModule,
    ShortConvModule,
    SigmoidGateModule,
    SwaMaskModule,
)
from executorch.backends.webgpu.test.ops.test_lfm3_sample import (
    const_gen,
    EosDoneModule,
    hist_gen,
    HIST_W,
    HistPushModule,
    int_gen,
    logits_gen,
    samp,
    SampleModule,
    StepFlagsModule,
)


@register_op_test("layer_norm")
def _layer_norm_suite() -> WebGPUTestSuite:
    # LayerNorm over the last dim (BART + DaViT); affine + no-affine, widths
    # below/equal/above the 64-wide workgroup reduction.
    return WebGPUTestSuite(
        module_factory=make_layer_norm,
        cases=[
            Case(
                name="affine_mat",
                construct={"normalized_shape": 128},
                inputs=((4, 128),),
            ),
            Case(
                name="affine_rank3",
                construct={"normalized_shape": 768},
                inputs=((1, 16, 768),),
            ),
            Case(
                name="no_affine",
                construct={"normalized_shape": 128, "affine": False},
                inputs=((4, 128),),
            ),
            Case(
                name="width_lt_wg",
                construct={"normalized_shape": 32},
                inputs=((8, 32),),
            ),
            Case(
                name="width_gt_wg",
                construct={"normalized_shape": 132},
                inputs=((4, 132),),
            ),
            Case(
                name="bart_hidden",
                construct={"normalized_shape": 1024},
                inputs=(InputSpec(shape=(1, 8, 1024), gen=_ln_ramp),),
            ),
            # Built at 128 rows, run at 125.
            Case(
                name="dynamic_rows_128_to_125",
                construct={"normalized_shape": 512},
                export_inputs=(InputSpec(shape=(1, 128, 512), gen=_ln_ramp),),
                inputs=(InputSpec(shape=(1, 125, 512), gen=_ln_ramp),),
                dynamic_shapes=({1: torch.export.Dim("ln_rows", min=1, max=128)},),
            ),
        ],
        atol=1e-4,
        rtol=1e-3,
    )


def _where_cond(shape):
    return (torch.arange(torch.Size(shape).numel()).reshape(shape) % 2) == 0


def _where_a(shape):
    return torch.linspace(-1.0, 1.0, torch.Size(shape).numel()).reshape(shape)


def _where_b(shape):
    return torch.linspace(1.0, -1.0, torch.Size(shape).numel()).reshape(shape)


def _where_golden(_module, inputs):
    return _where_fp64_golden(*inputs)


@register_op_test("where")
def _where_suite() -> WebGPUTestSuite:
    def case(name, shape):
        return Case(
            name=name,
            construct={},
            inputs=(
                InputSpec(shape=shape, gen=_where_cond),
                InputSpec(shape=shape, gen=_where_a),
                InputSpec(shape=shape, gen=_where_b),
            ),
            golden_fn=_where_golden,
        )

    return WebGPUTestSuite(
        module_factory=WhereModule,
        cases=[
            case("equal", (4, 8)),
            case("large_2d_dispatch", (16, 576, 576)),
        ],
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_linear_fp32 import (
    _ramp as _lin_ramp,
    make_linear,
)


@register_op_test("linear_fp32")
def _linear_fp32_suite() -> WebGPUTestSuite:
    # fp32 linear (BART, DaViT, and vision-encoder projections); bias +
    # no-bias, rank-2/3/4 inputs, and shapes whose M*N exceeds the 65535 1D
    # ceiling to exercise the 2D-dispatch spill.
    dynamic_batch = torch.export.Dim("linear_rank4_batch", min=1, max=2)
    return WebGPUTestSuite(
        module_factory=make_linear,
        cases=[
            Case(
                name="bias_mat",
                construct={"in_features": 64, "out_features": 32},
                inputs=((4, 64),),
            ),
            Case(
                name="no_bias",
                construct={"in_features": 64, "out_features": 32, "bias": False},
                inputs=((4, 64),),
            ),
            Case(
                name="rank3",
                construct={"in_features": 768, "out_features": 768},
                inputs=(InputSpec(shape=(1, 16, 768), gen=_lin_ramp),),
            ),
            Case(
                name="rank4_bias",
                construct={"in_features": 64, "out_features": 96},
                inputs=(InputSpec(shape=(2, 3, 4, 64), gen=_lin_ramp),),
            ),
            Case(
                name="rank4_no_bias",
                construct={"in_features": 64, "out_features": 96, "bias": False},
                inputs=(InputSpec(shape=(2, 3, 4, 64), gen=_lin_ramp),),
            ),
            Case(
                name="dynamic_rank4_batch_2_to_1",
                construct={"in_features": 64, "out_features": 96},
                export_inputs=(InputSpec(shape=(2, 3, 4, 64), gen=_lin_ramp),),
                inputs=(InputSpec(shape=(1, 3, 4, 64), gen=_lin_ramp),),
                dynamic_shapes=({0: dynamic_batch},),
            ),
            Case(
                name="tall_m",
                construct={"in_features": 128, "out_features": 64},
                inputs=((256, 128),),
            ),
            Case(
                name="bart_proj",
                construct={"in_features": 1024, "out_features": 1024},
                inputs=(InputSpec(shape=(1, 8, 1024), gen=_lin_ramp),),
            ),
            Case(
                name="odd_k",
                construct={"in_features": 63, "out_features": 32},
                inputs=((4, 63),),
            ),
        ],
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_conv2d import _chw_ramp, make_conv


@register_op_test("conv2d")
def _conv2d_suite() -> WebGPUTestSuite:
    # DaViT patch-embed / downsample convs + conv_transpose2d (same registration,
    # folded by the `transposed` arg). NCHW fp32. Routing coverage (all vs the
    # same fp64 golden): groups==1 multi-tap convs with enough output for the
    # shared-memory kernel to fill the GPU → conv2d_shmem: conv3x3_ic12 (partial
    # last input-channel chunk, two output-channel tiles),
    # conv3x3_oc12/conv3x3_oc6/conv5x5_oc3 (every channel tile height),
    # conv3x3_s2 (stride); all with ragged tile edges.
    # Smaller ones (conv3x3_pad1, strided, conv3x3_c128) and patch_embed
    # (footprint too big for shared memory) and conv1x1 → im2col tiled GEMM;
    # grouped_vec4 (groups=2, icpg=4) → direct vec4 kernel; depthwise (groups=8,
    # icpg=1) → direct scalar; transpose2x_tiled/transpose3x (stride == kernel)
    # → conv_transpose2d_gemm; transpose2x (too small for the GEMM) and
    # transpose_overlap → conv_transpose2d gather.
    # No batched (B>1) case: check_conv_node in backends/vulkan/op_registry.py
    # refuses to delegate a 4-D convolution whose batch is not 1, so the export
    # would fall back to CPU and test nothing. Add one back once it is accepted.
    return WebGPUTestSuite(
        module_factory=make_conv,
        cases=[
            Case(
                name="conv3x3_pad1",
                construct={"in_ch": 8, "out_ch": 16, "kernel": 3, "padding": 1},
                inputs=(InputSpec(shape=(1, 8, 16, 16), gen=_chw_ramp),),
            ),
            Case(
                name="patch_embed",
                construct={"in_ch": 3, "out_ch": 64, "kernel": 16, "stride": 16},
                inputs=(InputSpec(shape=(1, 3, 32, 32), gen=_chw_ramp),),
            ),
            Case(
                name="strided",
                construct={
                    "in_ch": 3,
                    "out_ch": 8,
                    "kernel": 3,
                    "stride": 2,
                    "padding": 1,
                },
                inputs=(InputSpec(shape=(1, 3, 16, 16), gen=_chw_ramp),),
            ),
            Case(
                name="conv3x3_ic12",
                construct={"in_ch": 12, "out_ch": 40, "kernel": 3, "padding": 1},
                inputs=(InputSpec(shape=(1, 12, 66, 118), gen=_chw_ramp),),
            ),
            Case(
                name="conv3x3_oc12",
                construct={"in_ch": 8, "out_ch": 12, "kernel": 3, "padding": 1},
                inputs=(InputSpec(shape=(1, 8, 122, 130), gen=_chw_ramp),),
            ),
            Case(
                name="conv3x3_oc6",
                construct={"in_ch": 4, "out_ch": 6, "kernel": 3, "padding": 1},
                inputs=(InputSpec(shape=(1, 4, 130, 260), gen=_chw_ramp),),
            ),
            Case(
                name="conv5x5_oc3",
                construct={"in_ch": 4, "out_ch": 3, "kernel": 5, "padding": 2},
                inputs=(InputSpec(shape=(1, 4, 258, 260), gen=_chw_ramp),),
            ),
            Case(
                name="conv3x3_s2",
                construct={
                    "in_ch": 4,
                    "out_ch": 24,
                    "kernel": 3,
                    "stride": 2,
                    "padding": 1,
                },
                inputs=(InputSpec(shape=(1, 4, 132, 236), gen=_chw_ramp),),
            ),
            Case(
                name="conv3x3_c128",
                construct={"in_ch": 128, "out_ch": 128, "kernel": 3, "padding": 1},
                inputs=(InputSpec(shape=(1, 128, 28, 28), gen=_chw_ramp),),
            ),
            Case(
                name="conv1x1",
                construct={"in_ch": 16, "out_ch": 8, "kernel": 1},
                inputs=(InputSpec(shape=(1, 16, 7, 9), gen=_chw_ramp),),
            ),
            Case(
                name="depthwise",
                construct={
                    "in_ch": 8,
                    "out_ch": 8,
                    "kernel": 3,
                    "padding": 1,
                    "groups": 8,
                },
                inputs=(InputSpec(shape=(1, 8, 8, 8), gen=_chw_ramp),),
            ),
            Case(
                name="grouped_vec4",
                construct={
                    "in_ch": 8,
                    "out_ch": 8,
                    "kernel": 3,
                    "padding": 1,
                    "groups": 2,
                },
                inputs=(InputSpec(shape=(1, 8, 8, 8), gen=_chw_ramp),),
            ),
            Case(
                name="transpose2x",
                construct={
                    "in_ch": 4,
                    "out_ch": 4,
                    "kernel": 2,
                    "stride": 2,
                    "transposed": True,
                },
                inputs=(InputSpec(shape=(1, 4, 4, 4), gen=_chw_ramp),),
            ),
            Case(
                name="transpose2x_tiled",
                construct={
                    "in_ch": 40,
                    "out_ch": 12,
                    "kernel": 2,
                    "stride": 2,
                    "transposed": True,
                },
                inputs=(InputSpec(shape=(1, 40, 63, 67), gen=_chw_ramp),),
            ),
            Case(
                name="transpose3x",
                construct={
                    "in_ch": 16,
                    "out_ch": 5,
                    "kernel": 3,
                    "stride": 3,
                    "transposed": True,
                },
                inputs=(InputSpec(shape=(1, 16, 61, 71), gen=_chw_ramp),),
            ),
            # Large enough for the GEMM, but needs more tiles than one dispatch
            # dimension allows -> gather.
            Case(
                name="transpose2x_grid_limit",
                construct={
                    "in_ch": 16,
                    "out_ch": 2,
                    "kernel": 2,
                    "stride": 2,
                    "transposed": True,
                },
                inputs=(InputSpec(shape=(1, 16, 2048, 1024), gen=_chw_ramp),),
                heavy=True,
            ),
            Case(
                name="transpose_overlap",
                construct={
                    "in_ch": 4,
                    "out_ch": 4,
                    "kernel": 3,
                    "stride": 2,
                    "padding": 1,
                    "transposed": True,
                },
                inputs=(InputSpec(shape=(1, 4, 5, 5), gen=_chw_ramp),),
            ),
        ],
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_et_vk_sdpa import SdpaModule


def _sdpa_randn(shape):
    g = torch.Generator().manual_seed(sum(int(x) for x in shape))
    return torch.randn(*shape, generator=g)


def _sdpa_mask(b, h, sq, skv):
    g = torch.Generator().manual_seed(7)
    return torch.randn(b, h, sq, skv, generator=g).clamp(-1.0, 0.0)


@register_op_test("et_vk_sdpa")
def _et_vk_sdpa_suite() -> WebGPUTestSuite:
    # Non-causal fused attention (Florence-2 vision + BART, via the et_vk source
    # transform). Covers self-attn, an asymmetric S_q != S_kv (cross-attn) case,
    # an additive mask (BART), and D=128 (Voxtral/DaViT). The QK dispatch is
    # occupancy-routed: chattn_davit (num_rows = B*H*S_q = 256 < the 4096 floor)
    # exercises the per-entry QK kernel; selfattn_siglip (num_rows = 6912) is the
    # per-row guard. Both branches must match the same fp32 golden.
    def qkv(b, h, sq, skv, d):
        return (
            InputSpec(shape=(b, h, sq, d), gen=_sdpa_randn),
            InputSpec(shape=(b, h, skv, d), gen=_sdpa_randn),
            InputSpec(shape=(b, h, skv, d), gen=_sdpa_randn),
        )

    return WebGPUTestSuite(
        module_factory=lambda mask=None: SdpaModule(mask),
        cases=[
            Case(name="selfattn_small", inputs=qkv(1, 4, 8, 8, 16)),
            Case(name="selfattn_siglip", inputs=qkv(1, 12, 576, 576, 64)),
            Case(name="asym_qpool", inputs=qkv(1, 8, 4, 16, 16)),
            Case(
                name="masked_bart",
                construct={"mask": _sdpa_mask(1, 4, 8, 8)},
                inputs=qkv(1, 4, 8, 8, 16),
            ),
            Case(name="d128_voxtral", inputs=qkv(1, 4, 6, 6, 128)),
            Case(name="chattn_davit", inputs=qkv(1, 8, 32, 256, 64)),
        ],
        golden_dtype="float32",
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_embedding import (
    _det_weight as _emb_det_weight,
    EmbeddingModule,
)


def _emb_idx_small(_shape):
    return torch.tensor([0, 3, 15, 7], dtype=torch.long)


def _emb_idx_bart(_shape):
    return torch.tensor([[1, 5, 1023, 0, 42]], dtype=torch.long)


@register_op_test("embedding")
def _embedding_suite() -> WebGPUTestSuite:
    # fp32 token/pos embedding lookup (BART). int32 indices via the op-test
    # framework's int-input path.
    return WebGPUTestSuite(
        module_factory=lambda num_embeddings, embed_dim: EmbeddingModule(
            _emb_det_weight(num_embeddings, embed_dim)
        ),
        cases=[
            Case(
                name="small",
                construct={"num_embeddings": 16, "embed_dim": 8},
                inputs=(InputSpec(shape=(4,), gen=_emb_idx_small),),
            ),
            Case(
                name="bart_tok",
                construct={"num_embeddings": 1024, "embed_dim": 768},
                inputs=(InputSpec(shape=(1, 5), gen=_emb_idx_bart),),
            ),
        ],
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_addmm import (
    _randn as _addmm_randn,
    AddmmModule,
)


@register_op_test("addmm")
def _addmm_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=lambda n: AddmmModule(n),
        cases=[
            Case(
                name="small",
                construct={"n": 32},
                inputs=(
                    InputSpec(shape=(4, 16), gen=_addmm_randn),
                    InputSpec(shape=(16, 32), gen=_addmm_randn),
                ),
            ),
            Case(
                name="bart",
                construct={"n": 768},
                inputs=(
                    InputSpec(shape=(16, 768), gen=_addmm_randn),
                    InputSpec(shape=(768, 768), gen=_addmm_randn),
                ),
            ),
            Case(
                name="odd_k",
                construct={"n": 32},
                inputs=(
                    InputSpec(shape=(4, 15), gen=_addmm_randn),
                    InputSpec(shape=(15, 32), gen=_addmm_randn),
                ),
            ),
        ],
        golden_dtype="float32",
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_constant_pad_nd import (
    _randn as _pad_randn,
    PadModule,
)


@register_op_test("constant_pad_nd")
def _constant_pad_nd_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=lambda pad: PadModule(pad),
        cases=[
            Case(
                name="last2",
                construct={"pad": [1, 2]},
                inputs=(InputSpec(shape=(3, 8), gen=_pad_randn),),
            ),
            Case(
                name="rank3",
                construct={"pad": [1, 1, 2, 0]},
                inputs=(InputSpec(shape=(2, 4, 8), gen=_pad_randn),),
            ),
        ],
        golden_dtype="float32",
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_upsample_nearest2d import (
    _det_input as _upsample_det_input,
    UpsampleNearest2dModule,
)


@register_op_test("upsample_nearest2d")
def _upsample_nearest2d_suite() -> WebGPUTestSuite:
    # SAM2 FPN 2x upsample chain (36->72->144) + a cheap tiny eyeball case.
    return WebGPUTestSuite(
        module_factory=lambda scale_factor: UpsampleNearest2dModule(scale_factor),
        cases=[
            Case(
                name="fpn_36_72",
                construct={"scale_factor": 2.0},
                inputs=(InputSpec(shape=(1, 8, 36, 36), gen=_upsample_det_input),),
            ),
            Case(
                name="fpn_72_144",
                construct={"scale_factor": 2.0},
                inputs=(InputSpec(shape=(1, 8, 72, 72), gen=_upsample_det_input),),
            ),
            Case(
                name="tiny",
                construct={"scale_factor": 2.0},
                inputs=(InputSpec(shape=(1, 4, 5, 7), gen=_upsample_det_input),),
            ),
            Case(
                # Non-integer, non-2x ratio (5->8): floor(oh*5/8) and the
                # half-pixel-center formula round((oh+0.5)*5/8-0.5) diverge at
                # oh=3,6 (1 vs 2, 3 vs 4) — locks in the legacy "nearest"
                # formula (see upsample_nearest2d.wgsl) against a genuinely
                # discriminating ratio, not just the 2x cases above where both
                # formulas happen to agree.
                name="non_2x_ratio",
                construct={"scale_factor": 1.6},
                inputs=(InputSpec(shape=(1, 2, 5, 5), gen=_upsample_det_input),),
            ),
        ],
        golden_dtype="float32",
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_leaky_relu import LeakyReluModule


@register_op_test("leaky_relu")
def _leaky_relu_suite() -> WebGPUTestSuite:
    # Real-ESRGAN SRVGGNetCompact body activation. The det input spans negatives,
    # exercising the negative_slope branch; a 4D and a 2D case.
    return WebGPUTestSuite(
        module_factory=lambda negative_slope: LeakyReluModule(negative_slope),
        cases=[
            Case(
                name="default_slope",
                construct={"negative_slope": 0.01},
                inputs=(InputSpec(shape=(1, 16, 8, 8), gen=_upsample_det_input),),
            ),
            Case(
                name="slope_0_2",
                construct={"negative_slope": 0.2},
                inputs=(InputSpec(shape=(3, 32), gen=_upsample_det_input),),
            ),
        ],
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_upsample_bilinear2d import (
    UpsampleBilinear2dModule,
)


@register_op_test("upsample_bilinear2d")
def _upsample_bilinear2d_suite() -> WebGPUTestSuite:
    # DPT/Depth-Anything bilinear resize head. Both align_corners branches +
    # a non-integer ratio (5->8) that discriminates the two source-index
    # formulas (see upsample_bilinear2d.wgsl).
    return WebGPUTestSuite(
        module_factory=lambda scale_factor, align_corners: UpsampleBilinear2dModule(
            scale_factor, align_corners
        ),
        cases=[
            Case(
                name="af_false_2x",
                construct={"scale_factor": 2.0, "align_corners": False},
                inputs=(InputSpec(shape=(1, 8, 36, 36), gen=_upsample_det_input),),
            ),
            Case(
                name="af_false_non_2x",
                construct={"scale_factor": 1.6, "align_corners": False},
                inputs=(InputSpec(shape=(1, 2, 5, 5), gen=_upsample_det_input),),
            ),
            Case(
                name="af_false_tiny",
                construct={"scale_factor": 2.0, "align_corners": False},
                inputs=(InputSpec(shape=(1, 4, 5, 7), gen=_upsample_det_input),),
            ),
            Case(
                name="af_true_2x",
                construct={"scale_factor": 2.0, "align_corners": True},
                inputs=(InputSpec(shape=(1, 4, 7, 7), gen=_upsample_det_input),),
            ),
            Case(
                name="af_true_non_2x",
                construct={"scale_factor": 1.6, "align_corners": True},
                inputs=(InputSpec(shape=(1, 2, 5, 5), gen=_upsample_det_input),),
            ),
        ],
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_batch_norm import (
    _det_input as _bn_det_input,
    BatchNorm2dModule,
)


@register_op_test("batch_norm")
def _batch_norm_suite() -> WebGPUTestSuite:
    # MODNet decoder / CNN-backbone inference batch norm (eval -> the no-training
    # variant). Covers affine + non-affine (optional weight/bias) and an odd H*W.
    # Only the `out` ValueList entry is compared (out_index 0).
    return WebGPUTestSuite(
        module_factory=lambda num_features, affine: BatchNorm2dModule(
            num_features, affine
        ).eval(),
        cases=[
            Case(
                name="affine_c8",
                construct={"num_features": 8, "affine": True},
                inputs=(InputSpec(shape=(1, 8, 12, 12), gen=_bn_det_input),),
            ),
            Case(
                name="no_affine_c8",
                construct={"num_features": 8, "affine": False},
                inputs=(InputSpec(shape=(1, 8, 12, 12), gen=_bn_det_input),),
            ),
            Case(
                name="c16_odd",
                construct={"num_features": 16, "affine": True},
                inputs=(InputSpec(shape=(1, 16, 5, 7), gen=_bn_det_input),),
            ),
        ],
        atol=1e-3,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_split_with_sizes_copy import (
    _det_input as _split_det_input,
    SplitWithSizesModule,
)


@register_op_test("split_with_sizes_copy")
def _split_with_sizes_copy_suite() -> WebGPUTestSuite:
    # YOLO Detect-head split of concatenated predictions. Multi-output: the
    # framework compares chunk 0 (out_index 0) while each case runs all N
    # per-chunk dispatches. Covers a 3-way channel split, a dim-0 split, and
    # a last-dim split. copy is bit-exact -> float32 golden.
    return WebGPUTestSuite(
        module_factory=lambda sizes, dim, out_order=None: SplitWithSizesModule(
            sizes, dim, out_order
        ),
        cases=[
            Case(
                name="three_dim1",
                construct={"sizes": [2, 3, 3], "dim": 1},
                inputs=(InputSpec(shape=(1, 8, 4, 4), gen=_split_det_input),),
            ),
            Case(
                name="two_dim0",
                construct={"sizes": [3, 2], "dim": 0},
                inputs=(InputSpec(shape=(5, 4), gen=_split_det_input),),
            ),
            Case(
                name="dim_last",
                construct={"sizes": [4, 4], "dim": -1},
                inputs=(InputSpec(shape=(2, 8), gen=_split_det_input),),
            ),
            # Reorder so chunk 1 (running offset > 0) is output 0 -> verifies the
            # per-chunk start accumulation (out_index 0 is all the framework checks).
            Case(
                name="offset_chunk1_first",
                construct={"sizes": [2, 3, 3], "dim": 1, "out_order": [1, 0, 2]},
                inputs=(InputSpec(shape=(1, 8, 4, 4), gen=_split_det_input),),
            ),
        ],
        golden_dtype="float32",
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_max_pool2d import (
    _det_input as _maxpool_det_input,
    MaxPool2dModule,
)


@register_op_test("max_pool2d")
def _max_pool2d_suite() -> WebGPUTestSuite:
    # SAM2 Hiera q_pool (native shape) + real Hiera channel count (ch768) +
    # a padding case + a tiny eyeball case.
    return WebGPUTestSuite(
        module_factory=lambda kernel_size, stride, padding: MaxPool2dModule(
            kernel_size, stride, padding
        ),
        cases=[
            Case(
                name="q_pool",
                construct={"kernel_size": 2, "stride": 2, "padding": 0},
                inputs=(InputSpec(shape=(1, 8, 12, 12), gen=_maxpool_det_input),),
            ),
            Case(
                name="ch768",
                construct={"kernel_size": 2, "stride": 2, "padding": 0},
                inputs=(InputSpec(shape=(1, 768, 14, 14), gen=_maxpool_det_input),),
            ),
            Case(
                name="pad1",
                construct={"kernel_size": 3, "stride": 2, "padding": 1},
                inputs=(InputSpec(shape=(1, 8, 7, 7), gen=_maxpool_det_input),),
            ),
            Case(
                name="tiny",
                construct={"kernel_size": 2, "stride": 2, "padding": 0},
                inputs=(InputSpec(shape=(1, 4, 5, 5), gen=_maxpool_det_input),),
            ),
        ],
        golden_dtype="float32",
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_relu import (
    _det_input as _relu_det_input,
    ReluModule,
)


@register_op_test("relu")
def _relu_suite() -> WebGPUTestSuite:
    # SAM2/SAM3 mask-decoder MLP path; tiny + a decoder_mlp-shaped case.
    return WebGPUTestSuite(
        module_factory=lambda: ReluModule(),
        cases=[
            Case(
                name="tiny",
                construct={},
                inputs=(InputSpec(shape=(1, 4, 8), gen=_relu_det_input),),
            ),
            Case(
                name="decoder_mlp",
                construct={},
                inputs=(InputSpec(shape=(1, 576, 768), gen=_relu_det_input),),
            ),
        ],
        atol=1e-4,
        rtol=1e-3,
    )


from executorch.backends.webgpu.test.ops.test_sub import (
    CONFIGS as _SUB_CONFIGS,
    SubModule,
)


@register_op_test("sub")
def _sub_suite() -> WebGPUTestSuite:
    # Full numeric coverage incl. the spatial broadcast + alpha (binary_sub.wgsl
    # over a TensorMeta UBO); fp64 golden. Mirrors _mul_suite. alpha is a
    # construct kwarg baked into the .pte, never a serialized input.
    return WebGPUTestSuite(
        module_factory=lambda: SubModule(),
        cases=[
            Case(name=name, inputs=(sa, sb)) for name, (sa, sb) in _SUB_CONFIGS.items()
        ],
    )


def _unary_g1_factory(torch_fn, gen):
    # A per-op no-param-activation suite (mat + rank3), reused across UNARY_G1.
    def _suite() -> WebGPUTestSuite:
        return WebGPUTestSuite(
            module_factory=lambda: UnaryModule(torch_fn),
            cases=[
                Case(name="mat", inputs=(InputSpec(shape=(M1, M2), gen=gen),)),
                Case(name="rank3", inputs=(InputSpec(shape=(S1, M1, M2), gen=gen),)),
            ],
        )

    return _suite


for _g1_op, (_g1_fn, _g1_gen) in UNARY_G1.items():
    register_op_test(_g1_op)(_unary_g1_factory(_g1_fn, _g1_gen))


@register_op_test("hardsigmoid_extreme")
def _hardsigmoid_extreme_suite() -> WebGPUTestSuite:
    # +-inf saturates to 1 and 0; computing both arms and mixing them gives NaN.
    return WebGPUTestSuite(
        module_factory=lambda: UnaryModule(UNARY_G1["hardsigmoid"][0]),
        cases=[
            Case(
                name="extreme_values",
                inputs=(InputSpec(shape=(4, 10), gen=extreme_values),),
                equal_nan=True,
            ),
        ],
    )


def _trig_large_factory(torch_fn):
    # sin / cos far outside [-pi, pi]: rotary-embedding angles up to ~1025 rad,
    # a +-1100 ramp, and +-inf / NaN.
    def _suite() -> WebGPUTestSuite:
        return WebGPUTestSuite(
            module_factory=lambda: UnaryModule(torch_fn),
            cases=[
                Case(
                    name="rope_angles",
                    inputs=(InputSpec(shape=(1026, 12), gen=rope_angles),),
                ),
                Case(
                    name="ramp",
                    inputs=(
                        InputSpec(shape=(8, 1000), gen=_unary_lin(-1100.0, 1100.0)),
                    ),
                ),
                Case(
                    name="extreme_values",
                    inputs=(InputSpec(shape=(4, 10), gen=extreme_values),),
                    equal_nan=True,
                ),
            ],
            atol=2e-5,
            rtol=1e-4,
        )

    return _suite


for _trig_op, _trig_fn in TRIG_LARGE.items():
    register_op_test(_trig_op)(_trig_large_factory(_trig_fn))


@register_op_test("clamp")
def _clamp_suite() -> WebGPUTestSuite:
    # min_none exercises the None -> -inf substitution in clamp_impl.
    return WebGPUTestSuite(
        module_factory=lambda lo, hi: ClampModule(lo, hi),
        cases=[
            Case(
                name=n,
                construct={"lo": lo, "hi": hi},
                inputs=(InputSpec(shape=(M1, M2), gen=_unary_lin(-6.0, 6.0)),),
            )
            for n, (lo, hi) in CLAMP_CONFIGS.items()
        ],
    )


@register_op_test("hardtanh")
def _hardtanh_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=lambda lo, hi: HardtanhModule(lo, hi),
        cases=[
            Case(
                name=n,
                construct={"lo": lo, "hi": hi},
                inputs=(InputSpec(shape=(M1, M2), gen=_unary_lin(-6.0, 6.0)),),
            )
            for n, (lo, hi) in HARDTANH_CONFIGS.items()
        ],
    )


@register_op_test("pow_scalar")
def _pow_scalar_suite() -> WebGPUTestSuite:
    # Positive-base configs (exponent baked). Plus a negative-base integer-exponent
    # case: pow(x, 2) == x*x. WGSL pow(neg) is undefined, so the shader special-cases
    # it (fixes F.normalize's q^2 in Swin-V2 cosine attention).
    return WebGPUTestSuite(
        module_factory=lambda exponent: PowScalarModule(exponent),
        cases=[
            Case(
                name=n,
                construct={"exponent": e},
                inputs=(InputSpec(shape=(M1, M2), gen=_unary_lin(0.1, 4.0)),),
            )
            for n, e in POW_SCALAR_CONFIGS.items()
        ]
        + [
            Case(
                name="neg_base_sq",
                construct={"exponent": 2.0},
                inputs=(InputSpec(shape=(M1, M2), gen=_unary_lin(-3.0, 3.0)),),
            )
        ],
    )


# int8 stress: values at the sign-extend edges (-128/127/0/-1), numel % 4 == 0.
_DEQUANT_EDGE = [-128, -127, -1, 0, 1, 63, 126, 127, -64, -50, 50, 100, 7, -8, 42, -42]


@register_op_test("quantize_per_tensor")
def _quantize_suite() -> WebGPUTestSuite:
    # Lone quantize (int8 output), byte-exact vs torch int8 -- a round-trip folds
    # to identity (ET cancels dq(q(x))). golden_dtype float32: golden = int8 eager.
    def case(name, shape, scale, zp):
        return Case(
            name=name,
            construct={"scale": scale, "zero_point": zp},
            inputs=(shape,),
        )

    # scale 0.05 -> inv_scale 20; x = k*0.025 lands on half-integer k*0.5 (ties),
    # where WGSL round() and torch (both ties-to-even) must still agree byte-exact.
    def _ties(shape):
        assert torch.Size(shape).numel() == 16, "ties input requires numel == 16"
        return (torch.arange(-8, 8, dtype=torch.float32) * 0.025).reshape(shape)

    return WebGPUTestSuite(
        module_factory=lambda scale, zero_point: QuantizeModule(scale, zero_point),
        cases=[
            case("basic", (4, 8), 0.05, 0),
            case("zp_nonzero", (2, 2, 4), 0.1, 5),
            case("small_scale", (16,), 0.02, -13),
            Case(
                name="ties",
                construct={"scale": 0.05, "zero_point": 0},
                inputs=(InputSpec(shape=(16,), gen=_ties),),
            ),
        ],
        golden_dtype="float32",
    )


# span the int8 sign-extend + requant-clamp edges (-128/127); numel % 4 == 0.
_Q8_A = [-128, 127, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]
_Q8_B = [-128, 127, 0, 1, -1, 50, -50, 100, -100, 3, -3, 42, -42, 9, -9, 63]


@register_op_test("q8ta_add")
def _q8ta_add_suite() -> WebGPUTestSuite:
    # int8 add (baked int8 consts), byte-exact vs CPU eager. `alpha` case pins the
    # a + alpha*b term (the Vulkan glsl buffer path drops alpha).
    def case(name, **kw):
        return Case(name=name, construct={"a_vals": _Q8_A, "b_vals": _Q8_B, **kw})

    return WebGPUTestSuite(
        module_factory=lambda **kw: Q8taAddModule(**kw),
        cases=[
            case("basic"),
            case("alpha", alpha=2.0),
            case("nonzero_zp", a_zp=5, b_zp=-4, out_zp=7),
        ],
        golden_dtype="float32",
    )


@register_op_test("q8ta_relu")
def _q8ta_relu_suite() -> WebGPUTestSuite:
    # int8 relu (baked int8 const), byte-exact vs CPU eager. Inputs whose dequant
    # is negative are relu-clamped to 0 (pins max(x,0)); edges -128/127 covered.
    def case(name, **kw):
        return Case(name=name, construct={"x_vals": _Q8_A, **kw})

    return WebGPUTestSuite(
        module_factory=lambda **kw: Q8taReluModule(**kw),
        cases=[
            case("basic"),
            case("diff_qparams", output_scale=0.08, output_zp=5),
            case("nonzero_zp", input_zp=10, output_zp=-20),
        ],
        golden_dtype="float32",
    )


@register_op_test("q8ta_pixel_shuffle")
def _q8ta_pixel_shuffle_suite() -> WebGPUTestSuite:
    # int8 pixel_shuffle (baked int8 const), byte-exact vs CPU eager. Same-qparams
    # is a pure gather; diff_qparams exercises the dequant->requant rescale.
    def case(name, n_ch, h, w, **kw):
        n = n_ch * h * w  # [1, n_ch, h, w], n_ch = C*r*r
        vals = [((i % 251) - 125) for i in range(n)]  # spread across int8 range
        return Case(
            name=name, construct={"x_vals": vals, "shape": (1, n_ch, h, w), **kw}
        )

    return WebGPUTestSuite(
        module_factory=lambda **kw: Q8taPixelShuffleModule(**kw),
        cases=[
            case("basic", 4, 2, 2),  # r=2, C=1 -> [1,1,4,4]
            case("c2", 8, 2, 2),  # r=2, C=2 -> [1,2,4,4]
            case("r3", 9, 2, 2, upscale_factor=3),  # r=3, C=1 -> [1,1,6,6]
            case("diff_qparams", 4, 3, 3, output_scale=0.08, output_zp=5),
            case("nonzero_zp", 4, 2, 2, input_zp=10, output_zp=-20),
        ],
        golden_dtype="float32",
    )


@register_op_test("linear_qcs4w")
def _linear_qcs4w_suite() -> WebGPUTestSuite:
    # VulkanQuantizer weight-only 4-bit nn.Linear -> delegated et_vk.linear_qcs4w.
    # Golden = converted eager (fp32 per-channel fake-quant). K even (2 nibbles/
    # byte), N*ceil(K/2) % 4 == 0 (u32-packed weight). M==1 = decode/gemv shape.
    def case(name, m, k, n, **kw):
        return Case(
            name=name, construct={"k": k, "n": n, "m": m, **kw}, inputs=((m, k),)
        )

    return WebGPUTestSuite(
        module_factory=lambda **kw: make_qcs4w_linear_module(**kw),
        cases=[
            case("basic", 4, 32, 16),
            case("gemv", 1, 32, 16),  # M==1
            case("k64", 2, 64, 8),
            case("n32", 3, 32, 32),
        ],
        golden_dtype="float32",
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("linear_q8ta_q8csw")
def _linear_q8ta_q8csw_suite() -> WebGPUTestSuite:
    # XNNPACK-static nn.Linear with output_activation=None -> delegated
    # quantize_per_tensor -> linear_q8ta_q8csw (fp32 out). Golden = converted
    # eager (fp32 fake-quant). All cases use bias=True: a bias-less TERMINAL
    # linear mis-fuses to an int8 output the schema (no output scale/zp) cannot
    # compute -> the handler fail-louds on it; bias keeps the output fp32. N is a
    # multiple of 4 (the AOT pads the quantized weight's N to a mult of 4).
    def case(name, m, k, n, **kw):
        return Case(
            name=name,
            construct={"k": k, "n": n, "m": m, "bias": True, **kw},
            inputs=((m, k),),
        )

    return WebGPUTestSuite(
        module_factory=lambda **kw: make_linear_q8ta_q8csw_module(**kw),
        cases=[
            case("basic", 4, 32, 16),
            case("gemv", 1, 32, 16),  # M==1
            case("k48", 2, 48, 8),  # different K, smaller N
            case("n32", 3, 32, 32),  # larger N
        ],
        golden_dtype="float32",
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("linear_dq8ca_q4gsw")
def _linear_dq8ca_q4gsw_suite() -> WebGPUTestSuite:
    # torchao Int8DynamicActivationIntxWeightConfig(int4, PerGroup) -> delegated
    # choose_qparams_affine (per-row act scale/zp) -> linear_dq8ca_q4gsw (fp32
    # out). Golden = converted eager (fp32 fake-quant). q4gsw needs K % gs == 0,
    # K % 8 == 0, N % 8 == 0.
    def case(name, m, k, n, **kw):
        return Case(
            name=name, construct={"k": k, "n": n, "m": m, **kw}, inputs=((m, k),)
        )

    return WebGPUTestSuite(
        module_factory=lambda **kw: make_linear_dq8ca_q4gsw_module(**kw),
        cases=[
            case("basic", 4, 64, 16),
            case("gemv", 1, 64, 16),  # M==1 decode
            case("k128", 2, 128, 8),  # more groups, smaller N
            case("n32", 3, 64, 32),  # larger N
        ],
        golden_dtype="float32",
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("q8ta_linear")
def _q8ta_linear_suite() -> WebGPUTestSuite:
    # XNNPACK-static-quantized nn.Linear -> delegated quantize->q8ta_linear->
    # dequantize (C0 + the new op). Golden = converted eager (fp32 fake-quant).
    def case(name, m, k, n, **kw):
        return Case(
            name=name, construct={"k": k, "n": n, "m": m, **kw}, inputs=((m, k),)
        )

    return WebGPUTestSuite(
        module_factory=lambda **kw: make_q8ta_linear_module(**kw),
        cases=[
            case("basic", 4, 16, 8),
            case("gemv", 1, 16, 8),  # M==1
            case("k32", 8, 32, 4),
            case("no_bias", 4, 16, 8, bias=False),
        ],
        golden_dtype="float32",
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("q8ta_conv2d_pw")
def _q8ta_conv2d_pw_suite() -> WebGPUTestSuite:
    # Golden = XNNPACK-static-PT2E converted eager (fp32); W%4==0 for output pack.
    def case(name, ic, oc, h, w, n=1, **kw):
        return Case(
            name=name,
            construct={"ic": ic, "oc": oc, "h": h, "w": w, "n": n, **kw},
            inputs=((n, ic, h, w),),
        )

    return WebGPUTestSuite(
        module_factory=lambda **kw: make_q8ta_conv2d_pw_module(**kw),
        cases=[
            case("basic", 4, 8, 6, 8),
            case("ic8", 8, 4, 4, 4),
            case("no_bias", 4, 8, 6, 8, bias=False),
            case("batch2", 4, 8, 6, 8, n=2),
        ],
        golden_dtype="float32",
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("q8ta_conv2d_dw")
def _q8ta_conv2d_dw_suite() -> WebGPUTestSuite:
    # Golden = XNNPACK-static-PT2E converted eager (fp32); depthwise, C%4==0,
    # W_out%4==0 for output packing.
    def case(name, c, k, h, w, n=1, **kw):
        return Case(
            name=name,
            construct={"c": c, "k": k, "h": h, "w": w, "n": n, **kw},
            inputs=((n, c, h, w),),
        )

    return WebGPUTestSuite(
        module_factory=lambda **kw: make_q8ta_conv2d_dw_module(**kw),
        cases=[
            case("k3", 8, 3, 8, 8),
            case("no_bias", 8, 3, 8, 8, bias=False),
            case("stride2", 8, 3, 8, 8, stride=2),
            case("dil2", 8, 3, 8, 8, dilation=2, padding=2),
            case("batch2", 8, 3, 8, 8, n=2),
        ],
        golden_dtype="float32",
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("q8ta_conv2d")
def _q8ta_conv2d_suite() -> WebGPUTestSuite:
    # Golden = XNNPACK-static-PT2E converted eager (fp32); general (groups==1)
    # conv, full IC reduction. W_out%4==0 for output packing.
    def case(name, ic, oc, k, h, w, n=1, **kw):
        return Case(
            name=name,
            construct={"ic": ic, "oc": oc, "k": k, "h": h, "w": w, "n": n, **kw},
            inputs=((n, ic, h, w),),
        )

    return WebGPUTestSuite(
        module_factory=lambda **kw: make_q8ta_conv2d_module(**kw),
        cases=[
            case("k3", 8, 8, 3, 8, 8),
            case("oc_gt", 4, 8, 3, 8, 8),
            case("no_bias", 8, 8, 3, 8, 8, bias=False),
            case("stride2", 8, 8, 3, 8, 8, stride=2),
            case("dil2", 8, 8, 3, 8, 8, dilation=2, padding=2),
            case("oc6", 8, 6, 3, 8, 8),
            case("ic3", 3, 8, 3, 8, 8),
            case("asym", 8, 8, (3, 5), 8, 8, padding=(1, 2)),
            case("batch2", 8, 8, 3, 8, 8, n=2),
        ],
        golden_dtype="float32",
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("q8ta_conv2d_transposed")
def _q8ta_conv2d_transposed_suite() -> WebGPUTestSuite:
    # Golden = XNNPACK-static-PT2E converted eager (fp32); transposed conv
    # (groups==1, dilation==1). W_out%4==0 for output packing.
    def case(name, ic, oc, k, h, w, n=1, **kw):
        return Case(
            name=name,
            construct={"ic": ic, "oc": oc, "k": k, "h": h, "w": w, "n": n, **kw},
            inputs=((n, ic, h, w),),
        )

    return WebGPUTestSuite(
        module_factory=lambda **kw: make_q8ta_conv2d_transposed_module(**kw),
        cases=[
            case("s2", 8, 8, 2, 8, 8, stride=2),
            case("no_bias", 8, 8, 2, 8, 8, stride=2, bias=False),
            case("k3", 8, 8, 3, 8, 8, stride=2, padding=1, output_padding=1),
            case("oc6", 8, 6, 2, 8, 8, stride=2),
            case("ic3", 3, 8, 3, 8, 8, stride=2, padding=1, output_padding=1),
            case("batch2", 8, 8, 2, 8, 8, stride=2, n=2),
            case("asym", 8, 8, (3, 2), 8, 8, stride=2),
        ],
        golden_dtype="float32",
        atol=1e-3,
        rtol=1e-3,
    )


@register_op_test("dequantize_per_tensor")
def _dequant_const_suite() -> WebGPUTestSuite:
    # Independent GPU dequantize check: baked int8 const vs torch dequant (breaks
    # the round-trip's compensating-bug blind spot). golden = CPU eager.
    return WebGPUTestSuite(
        module_factory=lambda scale, zero_point: DequantizeConstModule(
            scale, zero_point, _DEQUANT_EDGE
        ),
        cases=[
            Case(name="edges", construct={"scale": 0.05, "zero_point": 0}, inputs=()),
            Case(name="zp", construct={"scale": 0.1, "zero_point": 7}, inputs=()),
        ],
        golden_dtype="float32",
    )


@register_op_test("argmax")
def _argmax_suite() -> WebGPUTestSuite:
    # Last-dim argmax -> int64 index. randn puts the max at an INTERIOR index
    # (exercises the walk); the tie case pins the strict-`>` first-occurrence.
    return WebGPUTestSuite(
        module_factory=lambda: ArgmaxModule(),
        cases=[
            Case(name="2d", inputs=((M1, M2),)),
            Case(name="3d", inputs=((S, S1, S2),)),
            Case(name="tie", inputs=(InputSpec(shape=(3, 6), gen=argmax_tie_gen),)),
        ],
        golden_dtype="float32",
    )


@register_op_test("argmin")
def _argmin_suite() -> WebGPUTestSuite:
    # Last-dim argmin -> int64 index; randn interior min + strict-`<` tie case.
    return WebGPUTestSuite(
        module_factory=lambda: ArgminModule(),
        cases=[
            Case(name="2d", inputs=((M1, M2),)),
            Case(name="3d", inputs=((S, S1, S2),)),
            Case(name="tie", inputs=(InputSpec(shape=(3, 6), gen=argmin_tie_gen),)),
        ],
        golden_dtype="float32",
    )


@register_op_test("arange")
def _arange_suite() -> WebGPUTestSuite:
    # Numeric coverage for aten.arange.start_step. The int32 case pins the i32
    # shader variant; the no-dtype case traces as int64 and exercises the
    # downcast path that models actually hit.
    return WebGPUTestSuite(
        module_factory=ArangeModule,
        cases=[
            Case(
                name="float",
                construct={"start": 0.0, "end": 16.0, "step": 1.0},
                inputs=((16,),),
            ),
            Case(
                name="float_step",
                construct={"start": 3.0, "end": 35.0, "step": 2.0},
                inputs=((16,),),
            ),
            Case(
                name="int32",
                construct={"start": 0, "end": 16, "step": 1, "dtype": torch.int32},
                inputs=((16,),),
            ),
            Case(
                name="int_default",
                construct={"start": 0, "end": 16, "step": 1},
                inputs=((16,),),
            ),
            # Fractional scalars with an integer dtype follow torch, which casts
            # start/step before iterating rather than casting each value.
            Case(
                name="int_fractional",
                construct={
                    "start": 0.5,
                    "end": 10.0,
                    "step": 1.5,
                    "dtype": torch.int32,
                },
                inputs=((7,),),
            ),
            Case(
                name="int_fractional_negative",
                construct={
                    "start": -2.7,
                    "end": 3.0,
                    "step": 1.9,
                    "dtype": torch.int32,
                },
                inputs=((4,),),
            ),
        ],
    )


@register_op_test("elu")
def _elu_suite() -> WebGPUTestSuite:
    def construct(cfg):
        alpha, scale, input_scale = cfg
        return {"alpha": alpha, "scale": scale, "input_scale": input_scale}

    return WebGPUTestSuite(
        module_factory=EluModule,
        cases=[
            Case(
                name=name,
                construct=construct(cfg),
                inputs=(InputSpec(shape=(4, 257), gen=signed_ramp),),
            )
            for name, cfg in ELU_CONFIGS.items()
        ]
        + [
            Case(
                name="rank4_randn",
                construct=construct(ELU_CONFIGS["alpha_half"]),
                inputs=((S1, S2, S2, M2),),
            ),
            # A parameter input reaches the kernel through a prepack node.
            Case(
                name="param_input",
                construct={"param_shape": (4, 257)},
                inputs=((4, 257),),
            ),
            Case(
                name="extreme_values",
                construct=construct(ELU_CONFIGS["alpha_scaled"]),
                inputs=(InputSpec(shape=(4, 10), gen=extreme_values),),
                equal_nan=True,
            ),
        ],
        atol=1e-5,
        rtol=1e-4,
    )


@register_op_test("silu")
def _silu_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=SiluModule,
        cases=[
            Case(name="mat", inputs=((M1, M2),)),
            Case(name="rank3", inputs=((S1, M1, M2),)),
            Case(name="range", inputs=(InputSpec(shape=(4, 257), gen=signed_ramp),)),
            Case(
                name="param_input",
                construct={"param_shape": (4, 257)},
                inputs=((4, 257),),
            ),
            Case(
                name="extreme_values",
                inputs=(InputSpec(shape=(4, 10), gen=extreme_values),),
                equal_nan=True,
            ),
        ],
        atol=1e-5,
        rtol=1e-4,
    )


@register_op_test("erf")
def _erf_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=ErfModule,
        cases=[
            Case(name="wide", inputs=(InputSpec(shape=(4, 257), gen=wide_ramp),)),
            # atol=0: near 0 only a relative-accurate kernel passes.
            Case(
                name="small_relative",
                inputs=(InputSpec(shape=(2, 300), gen=signed_small),),
                atol=0.0,
            ),
            Case(name="rank4_randn", inputs=((S1, S2, S2, M2),)),
            Case(
                name="param_input",
                construct={"param_shape": (4, 257)},
                inputs=((4, 257),),
            ),
            Case(
                name="extreme_values",
                inputs=(InputSpec(shape=(4, 10), gen=extreme_values),),
                equal_nan=True,
            ),
        ],
        atol=1e-6,
        rtol=1e-5,
    )


@register_op_test("erf_gelu")
def _erf_gelu_suite() -> WebGPUTestSuite:
    # The hand-written exact GELU of HF ESM-2 / BERT: div, erf, add, mul, mul.
    return WebGPUTestSuite(
        module_factory=ErfGeluModule,
        cases=[
            Case(name="range", inputs=(InputSpec(shape=(3, 480), gen=wide_ramp),)),
            Case(name="randn", inputs=((1, 37, 480),)),
        ],
        atol=1e-5,
        rtol=1e-4,
    )


@register_op_test("conv_transpose1d")
def _conv_transpose1d_suite() -> WebGPUTestSuite:
    # 3-D transposed aten.convolution, run on the transposed 2-D kernels (H = 1).
    # The clamp cases keep the convolution on CPU and check the model still runs.
    configs = {**CONV_TRANSPOSE1D_CONFIGS, **CONV_TRANSPOSE1D_CLAMP_CONFIGS}
    return WebGPUTestSuite(
        module_factory=ConvTranspose1dModule,
        cases=[
            Case(name=name, construct=kwargs, inputs=(shape,))
            for name, (kwargs, shape) in configs.items()
        ],
        atol=1e-4,
        rtol=1e-3,
    )


def _sample_case(name, vocab, sampling, hist_ids=(), seed=0, peak=10.0):
    return Case(
        name=name,
        inputs=(
            InputSpec(shape=(1, 1, vocab), gen=logits_gen(seed=seed, peak=peak)),
            InputSpec(shape=(1, HIST_W), gen=hist_gen(list(hist_ids))),
            InputSpec(shape=(8,), gen=const_gen(sampling)),
        ),
    )


@register_op_test("lfm3.sample")
def _lfm3_sample_suite() -> WebGPUTestSuite:
    # Greedy and top-k/top-p draws (u picks the draw) against the CPU reference,
    # with and without a repetition penalty on the dominant id; 70000 ids span
    # more than one 1024-id chunk per workgroup row.
    return WebGPUTestSuite(
        module_factory=SampleModule,
        cases=[
            _sample_case("greedy", 1000, samp(0.0)),
            _sample_case("greedy_penalty", 1000, samp(0.0, penalty=4.0), [5, 7]),
            _sample_case("greedy_large_vocab", 70000, samp(0.0), seed=1),
            _sample_case("topk_u05", 1000, samp(0.7, u=0.05), peak=None),
            _sample_case("topk_u50", 1000, samp(0.7, u=0.5), seed=2, peak=None),
            _sample_case(
                "topk_u95", 1000, samp(1.3, top_p=0.95, u=0.95), seed=3, peak=None
            ),
            _sample_case(
                "topk_penalty",
                70000,
                samp(1.0, penalty=1.3, u=0.3),
                [5, 9, 11],
                seed=4,
                peak=4.5,
            ),
        ],
        golden_dtype="float32",
    )


@register_op_test("lfm3.step_flags")
def _lfm3_step_flags_suite() -> WebGPUTestSuite:
    def case(name, pos, done, reset):
        return Case(
            name=name,
            inputs=(
                InputSpec(shape=(1,), gen=int_gen([pos])),
                InputSpec(shape=(1,), gen=const_gen([done])),
                InputSpec(shape=(8,), gen=const_gen(samp(0.0, reset=reset))),
            ),
        )

    return WebGPUTestSuite(
        module_factory=StepFlagsModule,
        cases=[
            case("first", 0, 0.0, 0.0),
            case("later_done", 9, 1.0, 0.0),
            case("reset", 9, 1.0, 1.0),
        ],
        golden_dtype="float32",
    )


@register_op_test("lfm3.hist_push")
def _lfm3_hist_push_suite() -> WebGPUTestSuite:
    def case(name, tokens, flags):
        return Case(
            name=name,
            inputs=(
                InputSpec(shape=(1, HIST_W), gen=hist_gen(list(range(40)))),
                InputSpec(shape=(1, len(tokens)), gen=int_gen(tokens)),
                InputSpec(shape=(4,), gen=const_gen(flags)),
            ),
        )

    return WebGPUTestSuite(
        module_factory=HistPushModule,
        cases=[
            case("keep", [101, 102, 103], [1.0, 0.0, 0.0, 0.0]),
            case("reset", [7], [0.0, 0.0, 0.0, 0.0]),
            case("frozen", [9, 9], [1.0, 1.0, 0.0, 0.0]),
        ],
        golden_dtype="float32",
    )


@register_op_test("lfm3.eos_done")
def _lfm3_eos_done_suite() -> WebGPUTestSuite:
    def case(name, token, frozen):
        return Case(
            name=name,
            inputs=(
                InputSpec(shape=(1, 1), gen=int_gen([token])),
                InputSpec(shape=(4,), gen=const_gen([1.0, frozen, 0.0, 0.0])),
                InputSpec(shape=(4,), gen=const_gen([2.0, 7.0, -1.0, -1.0])),
            ),
        )

    return WebGPUTestSuite(
        module_factory=EosDoneModule,
        cases=[case("eos", 7, 0.0), case("other", 3, 0.0), case("frozen", 3, 1.0)],
        golden_dtype="float32",
    )


_SC_H = 64
_SC_K = 3


def _short_conv_case(variant, tokens, flags=None, name=None):
    inputs = [(1, tokens, 3 * _SC_H), (1, _SC_H, _SC_K - 1)]
    if flags is not None:
        inputs.append(InputSpec(shape=flags[0], gen=const_gen(flags[1])))
    return Case(
        name=name or f"{variant}_t{tokens}",
        construct={"variant": variant, "channels": _SC_H, "kernel": _SC_K},
        inputs=tuple(inputs),
    )


@register_op_test("lfm3.short_conv")
def _lfm3_short_conv_suite() -> WebGPUTestSuite:
    # Decode (T == 1) and prefill (T > 1) shapes; keep = 0 resets the state.
    flags_keep = ((4,), [1.0, 0.0, 0.0, 0.0])
    flags_reset = ((4,), [0.0, 0.0, 0.0, 0.0])
    flags_frozen = ((4,), [1.0, 1.0, 0.0, 0.0])
    return WebGPUTestSuite(
        module_factory=ShortConvModule,
        cases=[
            _short_conv_case("conv", 1),
            _short_conv_case("conv", 7),
            _short_conv_case("conv2", 1, ((), [1.0]), "conv2_keep_scalar"),
            _short_conv_case("conv2", 7, flags_reset, "conv2_reset"),
            _short_conv_case("state", 1),
            _short_conv_case("state", 7),
            _short_conv_case("state2", 1, flags_keep, "state2_keep"),
            _short_conv_case("state2", 7, ((), [0.0]), "state2_reset_scalar"),
            _short_conv_case("state3", 1, flags_keep, "state3_keep"),
            _short_conv_case("state3", 1, flags_frozen, "state3_frozen"),
        ],
    )


@register_op_test("lfm3.rms_norm_add")
def _lfm3_rms_norm_add_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=RmsNormAddModule,
        cases=[
            Case(name="t1", inputs=((1, 1, 64), (1, 1, 64))),
            Case(name="t7", inputs=((1, 7, 64), (1, 7, 64))),
            Case(
                name="wide",
                construct={"width": 2048},
                inputs=((1, 3, 2048), (1, 3, 2048)),
            ),
        ],
    )


@register_op_test("lfm3.sigmoid_gate")
def _lfm3_sigmoid_gate_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=SigmoidGateModule,
        cases=[
            Case(name="t1", inputs=((1, 1, 8, 64), (1, 1, 8))),
            Case(name="t5", inputs=((1, 5, 8, 64), (1, 5, 8))),
        ],
    )


@register_op_test("lfm3.swa_mask")
def _lfm3_swa_mask_suite() -> WebGPUTestSuite:
    return WebGPUTestSuite(
        module_factory=SwaMaskModule,
        cases=[
            Case(
                name="prefill",
                construct={"window": 4, "max_len": 16},
                inputs=(InputSpec(shape=(6,), gen=int_gen(list(range(6)))),),
            ),
            Case(
                name="decode",
                construct={"window": 4, "max_len": 16},
                inputs=(InputSpec(shape=(1,), gen=int_gen([11])),),
            ),
        ],
        golden_dtype="float32",
    )


@register_op_test("fusion.rms_norm_add_norm")
def _fusion_rms_norm_add_norm_suite() -> WebGPUTestSuite:
    # lfm3.rms_norm_add + rms_norm of its result, fused into one dispatch with
    # two outputs (the residual sum and its norm).
    return WebGPUTestSuite(
        module_factory=RmsNormAddNormModule,
        cases=[
            Case(name="t1", inputs=((1, 1, 64), (1, 1, 64))),
            Case(name="t9", inputs=((1, 9, 64), (1, 9, 64))),
            Case(
                name="wide",
                construct={"width": 2048},
                inputs=((1, 2, 2048), (1, 2, 2048)),
            ),
        ],
    )


def _prep_case(name, tokens, n_q=4, n_kv=2):
    width = (n_q + 2 * n_kv) * PREP_HEAD_DIM + n_q
    return Case(
        name=name,
        construct={"n_q": n_q, "n_kv": n_kv},
        inputs=(
            (1, tokens, width),
            (tokens, PREP_HEAD_DIM),
            (tokens, PREP_HEAD_DIM),
        ),
    )


@register_op_test("fusion.qk_norm_rope_split")
def _fusion_qk_norm_rope_split_suite() -> WebGPUTestSuite:
    # split(q|k|v|gate) + q/k rms_norm + HF rope, fused into one dispatch.
    return WebGPUTestSuite(
        module_factory=AttentionPrepModule,
        cases=[_prep_case("t2", 2), _prep_case("t6", 6, n_q=8, n_kv=2)],
    )


@register_op_test("fusion.normgemv")
def _fusion_normgemv_suite() -> WebGPUTestSuite:
    # Add-norm folded into the next decode GEMV (plain and gate/up + SwiGLU);
    # the 3-token cases keep the separate add-norm dispatch.
    def case(name, tokens, swiglu):
        return Case(
            name=name,
            construct={"swiglu": swiglu},
            inputs=((1, tokens, 256), (1, tokens, 256)),
        )

    return WebGPUTestSuite(
        module_factory=AddNormLinearModule,
        cases=[
            case("linear_t1", 1, False),
            case("linear_t3", 3, False),
            case("swiglu_t1", 1, True),
            case("swiglu_t3", 3, True),
        ],
        golden_dtype="float32",
        atol=2e-3,
        rtol=2e-3,
    )
