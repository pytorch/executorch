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
the same synthetic Q4_K/Q6_K GGUF used by the MLX tests. From the checkout:

```sh
export ET_MUSE_DFLASH_TINY_DIR=/tmp/muse-glimmer-dflash
export ET_MUSE_DFLASH2_TINY_DIR=/tmp/muse-glimmer-dflash2
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --output-dir "$ET_MUSE_DFLASH_TINY_DIR"
python examples/models/muse-glimmer/tests/export_cuda_dflash_tiny.py --dflash2 --output-dir "$ET_MUSE_DFLASH2_TINY_DIR"
ctest --test-dir cmake-out/examples/models/muse-glimmer-batching -R '^muse_glimmer_cuda_dflash$' --output-on-failure --no-tests=error
```

CUDA loads the quantized DFlash2 export through the production backend factory
and compares two sessions' greedy continuations with target-only execution across
a sliding-window boundary. A second fixture in `controlled/` forces one session
to accept all three proposals and the other to accept one. Only the selected
predecessor's row favors the expected next proposal. The native test checks the
emitted tokens and cache positions, then reverses the packed order for the next
round. A CUDA numerical test compares the lowered draft's tiled top-k IDs and
all conditional scores with eager execution across one to four sessions.

## PairTree DFlash2 builder

`dflash2_pairtree_test` checks the tree builder and greedy walk on the CPU
against `data/pairtree_reference.bin`: trees and walks produced by the original
PairTree code (github.com/Eliran-Turgeman/pairtree at b62eb90,
`src/dflash2_tree.py::build_dflash2_verifier_tree` with
`dflash2_pairwise_k16`, `require_checkpoint_shape=False`,
`anchor_final_scores = scores[0, 0]`, `pairwise_final_scores = scores[1:]`,
exact `torch.topk` ties broken by lower index, and its
`compile_ddtree_tree` / `follow_verified_tree` walk given the target's greedy
continuation). The fixture holds four synthetic 6-step tables (random, low
retained mass, flat, and repeated candidates, which the reference refuses) at
budgets 7 and 31, and two 15-step tables recorded from the Muse Glimmer 30B
DFlash2 draft on CUDA at budgets 15, 63 and 255. Tables with exact score ties
are left out: there the builder's double-accumulated float32 reductions may
order candidates within a fraction of an ulp differently from torch's.

The file is little-endian: `PTREE001`, an int32 round count, then per round
int32 steps S and candidates K, int64 ids [S, K], float32 scores [S, K, K],
float32 unary logits and logsumexp [S, K + 1], an int32 length and the int64
greedy continuation, and an int32 budget count. Each budget holds int32 budget,
int32 built (0 = the reference refused) and node count, then per node int64
token and int32 parent and depth; for a built tree, an int32 accepted-path
length (-1 = not walked), the int32 node indices and the int64 next token.

```sh
ctest --test-dir cmake-out/examples/models/muse-glimmer-batching -R '^muse_glimmer_dflash2_pairtree$' --output-on-failure --no-tests=error
```

`gen_pairtree_reference.py` writes the fixture with a PairTree checkout at
b62eb90, using torch and numpy only. With `--tables` it recomputes every
expected tree and walk for the tables already in the file and reproduces it
byte for byte; `--synthetic N --seed S --budgets 7,31` adds new synthetic
tables. The recorded tables came from a Serial DFlash2 run of the 30B draft
and are kept in the fixture.

```sh
git clone https://github.com/Eliran-Turgeman/pairtree /tmp/pairtree
git -C /tmp/pairtree checkout b62eb9020d6e1e6c6125f81876c9ae7df9cd2383
python examples/models/muse-glimmer/tests/gen_pairtree_reference.py --pairtree /tmp/pairtree \
  --tables examples/models/muse-glimmer/tests/data/pairtree_reference.bin \
  --out examples/models/muse-glimmer/tests/data/pairtree_reference.bin
```
