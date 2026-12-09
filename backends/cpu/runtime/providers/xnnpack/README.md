# XNNPACK provider

[`XNNPACKProvider`](XNNPACKProvider.cpp) compiles selected CPU regions into
XNNPACK subgraphs. It is the primary provider in the default CPU composition,
with one implementation, `XNNPACK/subgraph`. Each supported target is one `kOps`
entry that pairs its support check with its subgraph lowering.

FP32 `avg_pool2d` accepts static rank-four NCHW tensors, floor or ceil mode,
and either `count_include_pad` setting. Global pooling uses a mean reduction;
other windows use NHWC average pooling, with declared padding materialized when
it must count toward the divisor. Explicit divisor overrides and kernels larger
than the padded input remain on Reference, as do unsupported tensor metadata
and dynamic arguments.

FP32 fused-quant `convolution_channels_last` accepts NLC and NHWC tensors.
Both NCL `aten.convolution` and NLC `convolution_channels_last` run eligible
Conv1d as a unit-height Conv2d and restore the rank-three output. Regular
channels-last convolutions use `[O, K, I/groups]` or OHWI weights directly.
On the depthwise path (one output per input channel), a weight reorder is
needed when both the channel count and the spatial kernel size exceed one.
Runtime weights, transposed convolutions and 3-D convolutions fall back to
Reference.
`avg_pool2d_channels_last` and `max_pool2d_with_indices_channels_last` consume
NHWC tensors.
Global pooling reduces axes 1 and 2. Max pooling requires unused indices.
No region-wide layout inference or virtual permutation aliases are needed. A
permute that keeps the order of its non-unit axes lowers to a static reshape.

Before lowering a region, [`XNNPACKPasses`](XNNPACKPasses.h) recomposes ATen's
decomposed `hardswish` into one `xnn_unary_hardswish` node when its
intermediates stay inside the region.

The provider shares a workspace and weights cache across its regions. Compatible
convolution-weight conversions are reused within a plan. They and broadcast
linear biases are freed once the weights cache is finalized; weights whose
physical order already matches are borrowed. Region boundaries use buffers managed by
[`CPUPlan`](../../CPUPlan.h).

The `cpu_xnnpack` target in [`targets.bzl`](../../../targets.bzl) exports
[`create_xnnpack_provider()`](XNNPACKProvider.h). Both `cpu_backend` and
`cpu_backend_dwconv7x7` link it. The `provider_test` and `plan_test` targets cover
execution and integration with the planner.

See the [CPU README](../../../README.md) for provider composition and preferences.
