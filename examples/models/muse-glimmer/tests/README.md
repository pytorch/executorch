# Muse Glimmer DFlash tests

## MLX

The native suite loads serialized PTEs through `MuseGlimmerMLXExecutor::create`.
Controlled fixtures use small hidden dimensions and a 200,096-token vocabulary;
no model download or tokenizer is required. The export script generates a synthetic
GGUF in its output directory with Q4_K/Q6_K weights and the production DFlash2
block size, selector rank, top-k, and 202,048-token vocabulary. Layer count,
hidden width, and context are reduced; it does not measure model quality or
acceptance rate.

After `make muse-glimmer-batching-mlx`:

```bash
python -m examples.models.muse_glimmer.tests.export_mlx_dflash_fixture /tmp/muse-glimmer-mlx-fixtures
cmake -S examples/models/muse-glimmer -B cmake-out/examples/models/muse-glimmer-batching \
  -DMUSE_GLIMMER_BUILD_BATCHING_TESTS=ON \
  -DMUSE_GLIMMER_MLX_TEST_FIXTURES=/tmp/muse-glimmer-mlx-fixtures
cmake --build cmake-out/examples/models/muse-glimmer-batching \
  --target muse_glimmer_mlx_dflash_test sampling_test
ctest --test-dir cmake-out/examples/models/muse-glimmer-batching \
  -R '^muse_glimmer_sampling$' --output-on-failure --no-tests=error
ctest --test-dir cmake-out/examples/models/muse-glimmer-batching \
  -R '^muse_glimmer_mlx_dflash$' --output-on-failure --no-tests=error
```

Random and quantized PTE fixtures compare draft numerics against eager references.
Controlled rejection and cache-lifecycle checks assert expected tokens and
acceptance counts; continuation checks compare with target-only execution,
including legacy artifacts. Seeded continuations are compared across
prompt chunking and mixed prefill/decode batches for both draft formats.
Routing-sensitive fixtures also compare per-round tokens and acceptance counts
between solo and packed execution with unequal prompts and reordered owners.
Input-sensitive continuations check shared-payload slices against target-only decoding.
The vision fixture checks that images off (`--no-image`) leaves `vision_encoder`
unloaded and gives the text of the same model exported without one.
A vendored stateless official reference separately checks DFlash2 model semantics,
including sliding-window boundaries. Native sampling checks target-only,
original DFlash, and DFlash2 at temperature 0.8 with top-k/top-p filtering;
a separate temperature control detects ignored settings. The MLX CI job runs
these fixtures; backend cache and primitive suites cover window semantics and TF32.

### Multi-image serving integration tests (opt-in)

`test_multi_image_scheduling.py` uses the released Muse-Glimmer 1.0 vision model
on Apple Silicon. It checks three behaviors that a text-only smoke test cannot:

- Concurrent image and text requests share an actual MLX decoder forward without
  changing a session's answer. With matching batch geometry, each selected logit
  row must be unchanged when both peer requests change.
- Cancellation between native forwards, inside an image span, preserves only
  the committed matching prefix on retry. Another session can finish normally.
- Exact replay and a differently encoded PNG with identical pixels require no
  new vision forwards. Replacing only the second image encodes it once.

Use a **Unix Makefiles** MLX build of `muse_glimmer_batching_worker` configured
with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`. The test builds a separate observer
binary under `GLIMMER_TEST_OUTPUT`; it does not replace the normal worker.
Install NumPy, Pillow and `tokenizers` in the test interpreter. Then run:

```sh
export GLIMMER_SCHEDULING_TEST=1
export GLIMMER_BUILD=/path/to/cmake-build
export GLIMMER_PTE=/path/to/text-image-metal.pte
export GLIMMER_POSITION_TABLE=/path/to/pos_embed.bin
export GLIMMER_TOKENIZER=/path/to/tokenizer.json
export GLIMMER_TEST_OUTPUT="$(mktemp -d)"
export GLIMMER_GPU_LOCK="${TMPDIR:-/tmp}/executorch-mlx-test.lock"
python examples/models/muse-glimmer/tests/test_multi_image_scheduling.py -v
```

Use the matching position table and tokenizer. The generated PNGs are synthetic;
there are no downloads. The observer records the batch layout, sampled logits
and successful vision-encoder calls in the scratch directory. The three cases
are skipped unless explicitly enabled; they are not part of the default CPU CI.

## CUDA off-graph batching

Buck checks exact CUDA top-k ordering, compares the DFlash2 proposal path to
the reference, and exports one controlled fixture for `cuda_dflash_native_test`.
The native smoke test opens the PTE through the production factory and checks
two sessions' tokens and cache positions across two decode rounds. A skipped
case fails the target. The full Python suites are available with `--extended-tests`.

The runtime-column probe exports one model per KV format. For each export, it
compares dynamic column growth and compaction with fixed-width storage using
identical queries and checks logits, sparse history retention, and CUDA graph
reuse. The packed q4 export uses BF16 on its sliding-window layer. The native
CUDA test can reuse both exports from `ET_KV_COLUMNS_TINY_DIR`.

The probe binary is off by default (`MUSE_GLIMMER_BUILD_RUNTIME_KV_PROBE`), and
`make muse-glimmer-batching-cuda` does not build it. Configure the same build
tree with the option on and build the probe target first:

```sh
make muse-glimmer-batching-cuda
cmake -S examples/models/muse-glimmer \
  -B cmake-out/examples/models/muse-glimmer-batching \
  -DMUSE_GLIMMER_BUILD_BATCHING=ON \
  -DMUSE_GLIMMER_BUILD_RUNTIME_KV_PROBE=ON
cmake --build cmake-out/examples/models/muse-glimmer-batching \
  --target muse_glimmer_runtime_kv_probe --parallel
```

Then run the probe for each KV format:

```sh
export ET_KV_COLUMNS_TINY_DIR=$(mktemp -d)
for kv_dtype in bf16 q4_gs32_zpf16 nvfp4; do
  python examples/models/muse-glimmer/tests/check_runtime_kv_columns.py \
    --probe cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_runtime_kv_probe \
    --output-dir "$ET_KV_COLUMNS_TINY_DIR" --kv-cache-dtype "$kv_dtype"
done
```

The CUDA CI job exports the original tiny fixture and a DFlash2 fixture with
the same synthetic Q4_K/Q6_K GGUF used by the MLX tests, each in the default
cell layout and with `--kv-layout sequence`. From the checkout:

```sh
export ET_MUSE_DFLASH_TINY_DIR=/tmp/muse-glimmer-dflash
export ET_MUSE_DFLASH2_TINY_DIR=/tmp/muse-glimmer-dflash2
export ET_MUSE_DFLASH_SEQUENCE_TINY_DIR=/tmp/muse-glimmer-dflash-sequence
export ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR=/tmp/muse-glimmer-dflash2-sequence
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --output-dir "$ET_MUSE_DFLASH_TINY_DIR"
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --dflash2 --output-dir "$ET_MUSE_DFLASH2_TINY_DIR"
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --kv-layout sequence --output-dir "$ET_MUSE_DFLASH_SEQUENCE_TINY_DIR"
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --dflash2 --kv-layout sequence --output-dir "$ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR"
ctest --test-dir cmake-out/examples/models/muse-glimmer-batching -R '^muse_glimmer_cuda_dflash$' --output-on-failure --no-tests=error
```

CUDA loads the quantized DFlash2 export through the production backend factory
and compares two sessions' greedy continuations with target-only execution across
a sliding-window boundary. A second fixture in `controlled/` forces one session
to accept all three proposals and the other to accept one. Only the selected
predecessor's row favors the expected next proposal. The native test checks the
emitted tokens and cache positions, then reverses the packed order for the next
round. The sequence-layout DFlash2 fixture repeats these cases. With both the
original DFlash and DFlash2 sequence fixtures, sessions are admitted while
speculation runs, so the target's and the draft's KV columns grow, then all but
one close and idle compaction moves the survivor's columns in both caches. At
3, 7 and 15 proposals, each session must still match target-only greedy
decoding, and proposal counts and accepted prefixes must match a run whose
caches never resize; for the original DFlash every target and draft logit
must match that run bit for bit. A CUDA numerical test compares the
lowered draft's tiled top-k IDs and all conditional scores with eager execution
across one to four sessions.

`export_cuda_dflash_tiny.py --nvfp4-target` exports the DFlash2 fixture with
an NVFP4 target (BF16 activations on attention and the LM head, NVFP4 on the
FFN) in the sequence layout, marked with an `nvfp4_target` file, and
`--kv-cache-dtype` sets its target KV cache. Buck's `run_cuda_dflash_native.py`
exports it and runs the sequence greedy and grow-and-compact cases on it. By
hand:

```sh
export ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR=/tmp/muse-glimmer-dflash2-nvfp4
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --nvfp4-target --kv-cache-dtype nvfp4 --output-dir "$ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR"
ET_MUSE_DFLASH_NEAR_TIE_GAP=0.1 cmake-out/examples/models/muse-glimmer-batching/muse_glimmer_cuda_dflash_test \
  --gtest_filter='CudaDFlash2Native.SequencePackedGreedyMatchesTargetOnly:CudaDFlash2Native.SequenceColumnsGrowAndCompactDuringSpeculation'
```

`ET_MUSE_DFLASH_NEAR_TIE_GAP=<g>`, with `0 < g <= 0.1`, applies only to a
fixture with that marker: decode-shaped and multi-row target steps run
different kernels, which accumulate in different orders on every GPU. A
sequence may leave target-only greedy decoding once, where the target-only
run's own logit row ranks the DFlash token second, less than `g` standard
deviations below the greedy token; the rest of the sequence must then match
target-only decoding teacher-forced on the DFlash tokens. Otherwise the tokens
must match exactly. `run_cuda_dflash_native.py` sets `g = 0.1` for the
NVFP4-target cases and clears an inherited value for the others.
