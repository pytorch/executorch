# Reference provider

[`ReferenceProvider`](ReferenceProvider.cpp) maps supported semantic operations
to registered ExecuTorch out kernels. Its implementation is named
`Reference/registry`. Tensor dtypes map by name to ATen scalar types; quantized
tensors are rejected because Reference routes do not interpret quantization metadata. The route table covers the
linked kernel set; factory kernels stack a subset of their inputs
because the kernels read dtype and shape from the output tensor.

The provider resolves registered kernels when it is created and keeps a sorted
table of linked routes for selection and compilation. Kernel registration must
finish before provider creation. Selection and compilation share argument and
tensor validation; dynamic arguments and incomplete tensor lists are rejected
during selection. Static floating-point lists are supported for upsampling.
Integer literals in `float` and `float?` schema positions are boxed as doubles;
`Scalar` arguments preserve their numeric type.

Each executable owns its boxed argument frames and tensor metadata for only the
values it references. Repeated tensor arguments share an entry within that
executable. The shared
[`KernelProvider`](../../KernelProvider.h) interface exposes Native graph metadata
and buffers. FP32 fused-quant channels-last convolution and pooling use the
existing ET kernels. Reference binds the graph buffers with logical
channels-first sizes and channels-last strides. Activations, weights, outputs
and max-pool indices share their original storage. Constant weights remain
bound for execution. Convolution supports one through three spatial dimensions,
including grouped and transposed convolutions.

The `cpu_reference` target in [`targets.bzl`](../../../targets.bzl) exports
[`create_reference_provider()`](ReferenceProvider.h). Applications must link the
kernel libraries for their routes. For channels-last graphs, the registered
`convolution.out` kernel must accept dimension orders `[0,2,1]`, `[0,2,3,1]`
and `[0,2,3,4,1]` for activations, weights and outputs of the corresponding
rank. The registered `avg_pool2d.out` and `max_pool2d_with_indices.out`
kernels must accept NHWC storage for every tensor, including max-pool indices.
The default composition links these kernels through `optimized_native_cpu_ops`.
The `provider_test` and `plan_test` targets cover execution and integration
with the planner.

See the [CPU README](../../../README.md) for provider composition and preferences.
