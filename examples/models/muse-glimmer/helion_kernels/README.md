# Helion attention kernels for the MLX off-graph cache

These modules pin Helion kernels ("chains") for the off-graph KV cache's
attention on Apple M4 Max and M5 Max. Building their generated sources into
the MLX runtime runs those kernels in place of the cache's own attention for
the calls they cover, on that chip and dtype only. Exports are unchanged: the
same `.pte` runs with or without them.

| Target module | Generated source | Chip | Cache storage | Calls covered |
|---|---|---|---|---|
| `m5_max_offgraph_bf16.py` | `m5_max_offgraph_bf16_kernels.cpp` | M5 Max | BF16 | Row-count ranges at starts in a band, where the sweep measured them faster than MLX's attention |
| `m5_max_offgraph_q4.py` | `m5_max_offgraph_q4_kernels.cpp` | M5 Max | 4-bit full layers | Decode and the DFlash verify (8 or 16 rows) |
| `m4_max_offgraph_q4.py` | `m4_max_offgraph_q4_kernels.cpp` | M4 Max | 4-bit full layers | Decode from 2K live keys and the DFlash verify |
| `m4_max_offgraph_bf16.py` | `m4_max_offgraph_bf16_kernels.cpp` | M4 Max | BF16 | Decode from 2K live keys |

The BF16 chains apply to exports whose activations are BF16, such as the
TorchAO 8da4w checkpoint's. Each chain serves a range of row counts at starts
in a band, over any buffer size of a full-attention layer (up to MLX's 32-bit
limit) or the sliding window's ring. A full layer's starts end near 185K, past
the sweep's 128K. Each module's docstring says how its chains were chosen.

The 4-bit chains attend over full-attention layers kept compressed in 4 bits
(see [4-bit KV cache](../README.md#4-bit-kv-cache)). The M4 chains bind only on
an Apple M4 Max, and their sources are generated on an M4 Max. A chain runs
only on its exact dtype and storage.

## Build and enable

Build the sources into the MLX runtime:

```bash
cmake --preset mlx-release \
  -DET_MLX_CACHE_KERNEL_SOURCES="examples/models/muse-glimmer/helion_kernels/m5_max_offgraph_bf16_kernels.cpp;examples/models/muse-glimmer/helion_kernels/m5_max_offgraph_q4_kernels.cpp;examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_q4_kernels.cpp;examples/models/muse-glimmer/helion_kernels/m4_max_offgraph_bf16_kernels.cpp"
cmake --build --preset mlx-release-install
```

Then rebuild the runner and worker, for example with
`make muse-glimmer-batching-mlx`; CMake keeps the cached
`ET_MLX_CACHE_KERNEL_SOURCES`.

The runtime runs the chains only when `ET_MLX_ENABLE_HELION_CACHE_KERNELS=1`
is set as it loads the program. Without it, every call uses the cache's own
attention:

```bash
ET_MLX_ENABLE_HELION_CACHE_KERNELS=1 <runner, worker or serve_batching command>
```

## Regenerating the sources

Each source records the Helion commit and torch version it was generated with
(Helion `b36ebfa3d` on main; `6b842c2cd` for the 4-bit targets) and a digest
of each input. After editing a target or a kernel it launches,
`examples/models/muse-glimmer/tests/test_helion_kernels.py` fails until the source is generated again with
`backends/mlx/helion/tools/generate_cache_kernels.py` (see its docstring). A
Helion update for other kernels leaves the sources as they are.
