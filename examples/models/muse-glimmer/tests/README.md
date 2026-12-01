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
A vendored stateless official reference separately checks DFlash2 model semantics,
including sliding-window boundaries. Native sampling checks target-only,
original DFlash, and DFlash2 at temperature 0.8 with top-k/top-p filtering;
a separate temperature control detects ignored settings. The MLX CI job runs
these fixtures; backend cache and primitive suites cover window semantics and TF32.

## CUDA off-graph batching

Buck checks exact CUDA top-k ordering, compares the DFlash2 proposal path to
the reference, and exports one controlled fixture for `cuda_dflash_native_test`.
The native smoke test opens the PTE through the production factory and checks
two sessions' tokens and cache positions across two decode rounds. A skipped
case fails the target. The full Python suites are available with `--extended-tests`.

The CUDA CI job exports the original tiny fixture and a DFlash2 fixture with
the same synthetic Q4_K/Q6_K GGUF used by the MLX tests, each in the default
cell layout, with `--kv-layout sequence` and with `--kv-layout paged`. From the
checkout:

```sh
export ET_MUSE_DFLASH_TINY_DIR=/tmp/muse-glimmer-dflash
export ET_MUSE_DFLASH2_TINY_DIR=/tmp/muse-glimmer-dflash2
export ET_MUSE_DFLASH_SEQUENCE_TINY_DIR=/tmp/muse-glimmer-dflash-sequence
export ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR=/tmp/muse-glimmer-dflash2-sequence
export ET_MUSE_DFLASH_PAGED_TINY_DIR=/tmp/muse-glimmer-dflash-paged
export ET_MUSE_DFLASH2_PAGED_TINY_DIR=/tmp/muse-glimmer-dflash2-paged
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --output-dir "$ET_MUSE_DFLASH_TINY_DIR"
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --dflash2 --output-dir "$ET_MUSE_DFLASH2_TINY_DIR"
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --kv-layout sequence --output-dir "$ET_MUSE_DFLASH_SEQUENCE_TINY_DIR"
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --dflash2 --kv-layout sequence --output-dir "$ET_MUSE_DFLASH2_SEQUENCE_TINY_DIR"
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --kv-layout paged --output-dir "$ET_MUSE_DFLASH_PAGED_TINY_DIR"
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --dflash2 --kv-layout paged --output-dir "$ET_MUSE_DFLASH2_PAGED_TINY_DIR"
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
must match that run bit for bit. With `ET_MUSE_PAGED_TOY_DIR` set to the CUDA
batching toy decoder exported with `--layout paged`, the suite also checks that
`--dflash` refuses a program without a draft. The paged DFlash2 fixture, whose
target and draft both keep their histories in pages, repeats the first three
cases at 3, 7 and 15 proposals and admits and closes sessions mid-run; its
controlled fixture checks that a rollback margin below the draft block is
refused as an invalid argument. The paged original fixture replays its
captured static drafts over page tables the draft cache rewrites in place,
must compute every target and draft logit bit for bit as the sequence fixture
(same weights) does, and decodes target-only for the steps whose draft its
cache refuses. Its `wide/` variant, whose pools grow in place, checks that idle
release unmaps target and draft pages while a survivor keeps decoding, and
that a rewind below the retained history is refused without failing the
executor. A CUDA numerical test compares the lowered draft's tiled top-k IDs
and all conditional scores with eager execution across one to four sessions.
