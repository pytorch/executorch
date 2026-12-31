# Partitioner API

[VulkanPartitioner](https://github.com/pytorch/executorch/blob/main/backends/vulkan/partitioner/vulkan_partitioner.py)
is a Python class that controls what operators in a model can or should be
delegated to the Vulkan backend. It is the primary entrypoint to the Vulkan
backend and is also used to configure the behaviour of the Vulkan backend.

## Usage

For most use-cases, constructing `VulkanPartitioner()` with no arguments is
sufficient. In this case, the partitioner will lower as much of the model to
the Vulkan backend as possible.

```python
etvk_program = to_edge_transform_and_lower(
    exported_program,
    partitioner=[VulkanPartitioner()],
).to_executorch()
```

## Common Config Options

Generally, the Vulkan backend is configured by passing a `compile_options`
dictionary to `VulkanPartitioner()`, i.e.

```python
compile_options = {
  "require_dynamic_shapes": True,
  "force_fp16": True,
}

etvk_program = to_edge_transform_and_lower(
    exported_program,
    partitioner=[VulkanPartitioner(compile_options)],
).to_executorch()
```

### `require_dynamic_shapes`

If a model is expected to use dynamic shapes, then it is recommended to set the
`"require_dynamic_shapes"` key in `compile_options`.

Not all operators in Vulkan support dynamic shapes at the moment, although the
majority do. This flag will prevent operators that don't support dynamic shapes
from being lowered to Vulkan.

### `force_fp16`

This option causes the Vulkan backend to internally convert all FP32 tensors to
FP16. This can improve inference latency and memory footprint at the cost of
model accuracy.

FP32 input tensors will be automatically converted to FP16 upon entering the
Vulkan backend, and FP16 outputs will be automatically be converted to FP32 as
they are returned.

### `alias_buffer_mutations`

This option is **off by default**. Set it when the model updates a registered
buffer in place, for example a KV cache or a recurrent state written with
`self.state.copy_(...)`:

```python
partitioner = VulkanPartitioner(
    compile_options={"alias_buffer_mutations": True}
)
```

With the option enabled, the updated value is written back into the buffer's
own tensor inside the Vulkan graph, so the state carries over from one call to
the next.

With the option disabled, the updated buffer is serialized as an extra graph
output. The delegate call does not pass an argument for that output, so the
export succeeds but execution can fail at every call with an error like:

```
Vulkan graph declares 1 inputs and 2 outputs, but the delegate call supplied 2 arguments
```

If you see this error for a model with mutable buffers, re-export it with
`alias_buffer_mutations` enabled.

### `skip_decode_activation_qparams`

This option is **off by default**. To enable it for dynamically quantized int4
linear layers, pass it in the partitioner's compile options:

```python
partitioner = VulkanPartitioner(
    compile_options={"skip_decode_activation_qparams": True}
)
```

The partitioner encodes the option as
`CompileSpec("skip_decode_activation_qparams", b"\x01")`. Callers that invoke
`VulkanBackend.preprocess` directly can pass that compile spec themselves.
Omitting it or using `b"\x00"` preserves normal activation-qparams computation.

With the option enabled, preprocessing marks a qparams producer only when all
live consumers are `et_vk.linear_dq8ca_q4gsw` using the same activation and the
corresponding scale and zero-point outputs. Other uses, including graph outputs,
prevent the optimization. The runtime skips the marked producer only for a
2D `[1, K]` activation: cooperative GEMV reads the floating-point activation,
not its qparams. Resizing to prefill `[M, K]` with `M > 1` restores qparams
computation. A 3D `[1, 1, K]` input retains normal qparams computation.

This option can be combined with `skip_fusion_patterns` and does not change
which fusion patterns are excluded. Programs exported with it contain
`et_vk.choose_qparams_affine_for_linear` and require a runtime that registers
that operator; older runtimes cannot load them.
