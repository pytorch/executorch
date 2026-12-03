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

The quantized DFlash2 fixture has static target forwards of 1, 4 and 32
tokens, 40-token steps and 1024 cells, enough for 16 sessions. The third
fixture, `pairtree/`, is the same export with `draft_forward_pairtree`
(`--dflash2-pairtree`), and `pairtree/plain/` is it again without the method;
`pairtree/controlled/` is the controlled fixture exported the same way (with
the same forwards and cells, without its NaN row), and
`pairtree/controlled_plain/` is that export without the method. Two packed greedy sessions must decode exactly as
Serial DFlash2 and target-only execution do at tree budgets 1, 4 and 15, and
on the controlled fixture trees must accept the target's tokens that the draft
ranks below its first choice, which Serial DFlash2 rejects. Hand-built trees of
the target's own continuation, with a decoy sibling and nephew at every depth,
must commit each session's whole path, the target's hidden rows of that path
(compared with a linear forward) and its cells, with the argmax split over
several calls; decoding then continues exactly. Further cases cover one
session per round near the context limit, two sessions sharing an 8-row
forward, and four interleaved greedy and sampled sessions, which take one tree
round and one Serial DFlash2 round per batch. One target tree step must give
every node the logits of its own path run alone, up to BF16 rounding, and the
retained path must continue like the linear sequence. As a negative control,
the cell cache's test hook lets tree nodes attend their siblings, and that
comparison must then fail. Sampled sessions must run Serial DFlash2, and
artifacts without `draft_forward_pairtree`, or budgets wider than the widest
static forward, must be refused at startup. Without a budget, the PairTree
exports must run PairTree DFlash2 at 15 nodes, or 31 for one decode sequence,
and the plain ones Serial DFlash2.

`--dflash-serial-only` and a zero tree budget must run a PairTree export bit
for bit like the plain export. For the random pair and the controlled pair,
1, 4 and 16 sessions, every third one sampled, decode; then one session is
closed and replaced, every other one takes a second turn, and then one is
resubmitted from at least three tokens back (a rewind). Both runs on the PairTree
export and Serial DFlash2 on the plain one must emit the same tokens and,
after every execution, leave the same cells in both caches (positions and
owners), the same frontier, pending token and committed hidden rows (BF16
bits) in each session. They must also report identical `CudaDFlashStats` and
target forward calls, and must never load `draft_forward_pairtree`. On the
controlled pair, PairTree DFlash2 on the same script must verify trees and
leave different states, so the comparison tells the modes apart.

This needs both exports of a pair to run the same kernels. Their common
methods trace to identical graphs, but the export picks kernel variants by
timing: Triton autotune configs of the quantized GEMM and attention kernels
and the split-K launch parameters of `backends/cuda/autotune/launch_params.py`
are timed on the device, and both caches live only in the Python process.
Inductor's own autotune results are kept in its on-disk cache. The exporter
therefore writes each pair in one process, where the second export reuses the
first one's picks, and fails with "pair not pinned" unless every common method
is the same compiled library (`check_pinned`); two separate export processes
can pick differently and produce different, equally valid, rounding. Exports that cannot share a
process (the 30B ones) keep Inductor's and Triton's picks when they share
`TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` with `TRITON_CACHE_AUTOTUNING=1`,
but the split-K picks are not saved across processes. The `.ptd` of a pair is byte for
byte the same, since the backend stores every weight once.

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
