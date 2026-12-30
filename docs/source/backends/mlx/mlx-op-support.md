# Op Support

The MLX backend supports ~90 ATen operators plus multi-node fused patterns and custom ops. The partitioner automatically determines which ops in your model can be delegated to MLX. Unsupported ops fall back to ExecuTorch's portable CPU runtime.

For the current list of supported operators and fused patterns, see the source:

- **[ops.py](https://github.com/pytorch/executorch/blob/main/backends/mlx/ops.py)** — Single-op handlers (ATen op → MLX IR node)
- **[patterns.py](https://github.com/pytorch/executorch/blob/main/backends/mlx/patterns.py)** — Multi-node fused patterns (quantized linear, SDPA, KV cache, etc.)

During lowering, the MLX partitioner prints a summary of supported and unsupported ops so you can see which ones are delegated and which fall back to CPU.

## Out-of-Range Indices

Eager PyTorch raises an error when an index op gets an index outside the tensor. For `gather`, `index_put`, `embedding`, `index_select`, `scatter`, `scatter_add`, and reading `x[idx]` or `x[i, j]` with index tensors, the MLX backend does not, because a check would have to wait for the GPU in the middle of the graph. Instead, it clamps each index to `[-size, size - 1]` on the GPU, where `size` is the length of the indexed axis:

- A negative index counts from the end, so `-1` is the last position. Eager `index_put`, `x[idx]` and `x[i, j]` do the same, but many other eager index ops, such as `gather`, `index_add_`, `embedding`, `index_select`, `scatter` and `scatter_add`, raise an error on a negative index.
- An index past either end reads or writes the first or last position.

For example:

```python
x = torch.arange(4.0).reshape(1, 4)
torch.gather(x, 1, torch.tensor([[9, -1, -7]]))
# eager: raises an error
# MLX:   reads positions 3, 3 and 0, so returns [[3., 3., 0.]]
```

So for these ops a bad index never reads or writes memory outside the tensor, as long as the runtime and the export both come from a current ExecuTorch. The clamp for `embedding`, `index_select`, `scatter_add`, `x[idx]` and `x[i, j]` runs in the runtime, so an app with an older runtime does not have it, even for a newly exported model. A bad index is still a bug in the model:

- `gather` returns values from the wrong place.
- `index_put` overwrites real data at the first or last position, or adds to it with `accumulate=True`. For example, if an 8-slot cache is written as `cache[:, pos] = v` with `pos = torch.tensor([8])`, the write goes to slot 7.
- `index_add_` lowers to `index_put` with `accumulate=True`, so it treats a bad index the same way, but adds instead of overwriting.
- `index_copy` and `index_copy_` with a 1-D index and a source of the same rank as the input raise an error on an index outside `[0, size - 1]`, as eager does when the source is not empty. The exception is a method with an `index_copy` call that the MLX backend does not take, for example a functional `index_copy` with a 0-d source. Then every `index_copy` and `index_copy_` in that method lowers to `index_put` and overwrites the first or last position.
- `embedding`, `index_select`, `x[idx]` and `x[i, j]` read the first or last position. For `embedding`, a bad token id returns a real row of the table, so the model keeps running on the wrong token. GGUF-quantized embeddings do the same, except on their fused Q4_K, Q5_K and Q6_K kernels, which return a row of zeros instead. Export uses these kernels only when `ET_MLX_EMIT_DIRECT_GGUF=1` is set, or for a Q6_K table that cannot be repacked into an MLX quantized format. Their code is saved in the exported `.pte` file, so a model exported with them by an older ExecuTorch keeps the old Q5_K and Q6_K kernels, which can read outside the table. Export it again to get the check.
- `scatter` overwrites the first or last position. With duplicate indices, which write wins is unspecified.
- `scatter_add` adds into the first or last position.

Reading `x[i]` with a Python int behaves differently: it raises an error on an index outside `[-size, size - 1]`. The `gather_mm` and `gather_qmm` custom ops, used for mixture-of-experts layers, do not clamp their indices yet, so keep those in range.

When the tensor that `index_put` or `scatter_add` writes has an 8-byte dtype, such as `int64` or `float64`, the MLX backend does not run it. It runs on the CPU instead. There `index_put` on a non-empty tensor raises an error on an index outside `[-size, size - 1]`, and `scatter_add` on an index outside `[0, size - 1]`. This also applies to `index_add_`, and to `index_copy` and `index_copy_` where they lower to `index_put`, so a negative index there still counts from the end.

Both the tensor and scalar forms of `scatter` run on the CPU for zero-dimensional inputs or inputs with 8-byte elements. On MLX, an empty index leaves the input unchanged. A boolean `.item()` fill must stay in the same MLX partition as all its scatter uses. Sharing that fill with a CPU operation is unsupported.

To find bad indices, run the model in eager PyTorch on the CPU first, where they raise. Keep run-time indices in range too, for example by stopping generation before a cache position reaches the cache size.

On an empty axis there is nothing to clamp to:

- `gather`, `embedding`, `index_select`, `x[idx]` and `x[i, j]` raise when an indexed axis is empty and the index is not empty. For `x[i, j]`, one empty index is enough to avoid this, and the result is empty, as in eager.
- `embedding`, `index_select` and `x[idx]` return an empty result when the index is empty, as in eager. They also return one when a dimension that is not indexed has size 0 and the indexed axis does not. Eager does the same for an index in range, but eager `embedding` and `index_select` raise on an out-of-range one there.
- `x[i, j]` raises whenever a dimension that is not indexed has size 0, where eager returns an empty result.
- On MLX, `index_put` returns the input unchanged. So do `scatter` and `scatter_add` when the index has the same rank as the input.
