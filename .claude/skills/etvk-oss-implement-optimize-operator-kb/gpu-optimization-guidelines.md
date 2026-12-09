# GPU Optimization Guidelines

These concepts apply to GPU compute generally. Measured examples come from A/B
experiments on PowerVR DXT-48-1536 (Pixel 10), Adreno 740/750/830/840, Mali-G715
(Pixel 8/9), and Xclipse 940. They illustrate mechanisms; they are not fresh
benchmarks. A result from one vendor is a hypothesis on another.

Use source and ISA to explain a hypothesis, runtime counters to test it, and
matched on-device timing and correctness to accept it. Every accepted change
needs a same-route on-device A/B on each supported vendor, following the A/B
protocol in the "Benchmarking on Android Devices" section of the `etvk-oss-dev-load` skill.
Prefer the smallest change that addresses a demonstrated bottleneck.

**Everything on this page is a guideline, not a hard rule.**

## Work and Traffic

For a compute-heavy operator, estimate useful operations, minimum bytes, and the
actual bytes the implementation moves. Arithmetic intensity is
`useful operations / bytes transferred` at a stated memory level; an L1 load and
a DRAM read have different costs.

The roofline estimate `min(peak arithmetic throughput, bandwidth * intensity)`
is a bottleneck hypothesis. When it does not explain timing, add occupancy,
dependency, texture/LS issue, launch, barrier, and conversion limits.

**Cut the work the bottleneck depends on.** Before proposing a change, name the
bound unit (load/store, texture, ALU, multiply, conversion) and estimate the
share of busy time the change removes; that share caps the gain. Removing index
math from a load-bound stage tied; skipping three quarters of the multiplies in
a kernel whose multiply share was 10% capped the gain at 0.85x.

Compare complete routes, including materialization, conversions, and extra
dispatches. Dispatch count alone is not a latency metric. On PowerVR DXT a
two-dispatch buffer im2col route beat a fused texture kernel.

Normalize comparisons for equal output: dispatches, overlaunch, iterations,
padded channels, loads and stores, scratch, barriers, and work per thread. A
shader with fewer registers can launch more invocations and duplicate loads.

## Memory Hierarchy and Access

Registers hold per-invocation values; subgroup exchange and shared memory allow
cooperation; caches serve repeated global accesses; external memory is the
expensive backing store. Relative costs depend on GPU, access path, residency,
and contention.

**Reuse.** Load once and reuse across accumulators, output channels, rows, or
neighboring positions, while the live state still fits.

```glsl
// One input value feeds four output-channel accumulators; the weight layout
// makes this vec4 hold four different output channels.
float input_value = input_data[input_index];
vec4 weights = weight_data[weight_index];
acc += vec4(input_value) * weights;
```

**Sliding windows.** In data-movement stages, or on GPUs without an integer dot
product, count issued vs. distinct loads per output. Loading each window once
and reusing it from registers measured 0.56–0.84x of the time.

**Access width.** Use the widest aligned load and store the layout allows;
replacing scalar stores with vector stores measured 0.94–0.96x. Time identical
shapes under each input layout in the baseline: a shape slower only by layout
points at a load-width gap (layout-matched loads measured 0.75–0.77x).

**Coalescing.** Map global X, which varies fastest, to the dimension that gives
adjacent invocations adjacent addresses for the dominant access. When reads and
writes conflict, coalesce the more frequent or expensive one. Transpose of a
row-major `[M, K]` input with four reads and one write per thread:

```
Global WG {ceil(M/4), K, 1}: adjacent threads read stride 4*K   69 us
Global WG {K, ceil(M/4), 1}: adjacent threads read stride 1     33 us
```

**Loop order for the prepacked layout.** Packed q8 conv2d weights are read as
`texelFetch(weight, ivec2(oc4 * KW + kx, ky * IC4 + ic4), 0)`. Making `kx`
(texture X) the innermost loop instead of `ic4` cut latency 30–40% on
weight-bound Adreno 750 convolutions with kernels larger than 3 and many input
channels; pointwise kernels saw no effect. Other texture caches may prefer other
patterns.

**Buffers vs textures.** Benchmark storage for the actual access pattern; do not
assume textures are faster. On PowerVR DXT, reconstructing flattened matrix rows
into texture3d coordinates inside the K loop was slow; buffer scratch is the
first alternative to test. That finding concerned activation access only; choose
weight and output storage independently.

**Weight storage performance may vary based on precision and GPU generation.**
For measured FP16 pointwise convolutions, prepacked texture weights read through
`mediump` samplers took 0.80x (Adreno 830) and 0.83x (Adreno 840) of the
buffer-weight time and helped on every Adreno tested. FP32 texture weights took
0.68x on Adreno 740, 0.76x on Adreno 750, 1.44x on Adreno 830, and 1.16x on
Adreno 840.

**Texture2D vs texture3D.** Compare extents, packing, padding, format, cache
path, and indexing. Texture2D does not guarantee smaller allocations or lower
latency. Exact tensor compute uses discrete texel loads, so interpolation is
usually irrelevant. A load-only probe may overstate the difference.

**Image vs buffer output.** On Adreno 750 one GEMM kernel measured 778 us
writing a buffer vs 754 us writing texture3D, and 871 vs 818 us in another
configuration.

**Shared memory** amortizes repeated global loads but adds synchronization,
capacity and bank pressure, and sometimes copies data the texture/cache path
already broadcasts.

**Hoisting.** Hoist invariant loads only when the longer live range does not
hurt occupancy. Cache UBO parameters used in tight loops (such as
`conv2d_params.stride.x`) in locals; some drivers otherwise reissue the reads.

## Registers and Live Ranges

Registers per thread, shared memory per group, group size, and allocation
granularity jointly limit residency. Crossing an allocation band can drop
resident waves abruptly; reducing registers within a band may change nothing.
Spills add memory traffic and dependencies. Vendor register files and bands are
described with each offline compiler in [offline analysis](offline-analysis.md).

Bands differ per GPU generation, even within one vendor. Selection rules tuned
on one generation flipped direction on the previous and next generation, and
the register-band change that explained one regression was visible offline.
Check every target generation offline with real specialization values. A few
extra ALU ops that cross a band can still pay off where the loop is long and
the grid fills the GPU.

Larger output tiles improve reuse and instruction-level parallelism while
increasing accumulator, input, and address state. When evidence points to a
register cliff or spill, try tile shape, shorter lifetimes, less unrolling, and
narrower arithmetic.

On Adreno, a tiled FP32 GEMM with 20 full registers had 50% fiber occupancy; an
FP16-accumulation variant with 12 full + 23 half registers had 100% and ran
about 30% faster. In another experiment 13 vs 11 full registers dropped
occupancy from about 100% to 75%.

On Mali-G715, a two-slice FP32 direct convolution tile spilled; production uses
one slice for Mali FP32.

Register count, spills, occupancy, instruction count, and div/mod reductions are
hypotheses, not success metrics. On PowerVR DXT, smaller tiles and hoisted
coordinates improved static metrics but slowed execution. On Adreno 840, an FP32
convolution tile with 8 outputs per invocation reached 34% occupancy against 15%
for the 32-output tile, and ran 2.69x slower. The 8-output tile also ran 4x the
invocations, so the comparison does not isolate occupancy.

## Thread Mapping and Workgroup Size

Tune total threads and the X/Y/Z shape independently. Check device limits,
available workgroups, subgroup utilization, registers per group, tails, and
branch coherence. Subgroup width alone does not choose a local size: on PowerVR
DXT a 128-thread group helped one large pointwise shape and regressed smaller
shapes by 33–111%.

**Sweep LWG size by shape class, not uniformly.** One local size swept across
every shape hides shape class dependent optima; a uniform sweep once concluded
that lwg size was not a Mali lever. Per-class sweeps of FP16 pointwise
convolutions on Mali-G715 found that large channel-expanding layers (at least as
many output as input channels, at least 8192 pixel tiles) prefer y = the
channel-tile count (a power of two, 8 to 64) with x a divisor of the row of
pixel tiles, up to 896 threads (0.78–1.0x of the default on the six qualifying
layers). Channel-reducing layers kept the default, and non-power-of-two y
regressed by up to 1.11x. On Adreno 750, local-size sweeps of the multiply-add
form were flat (best size within about 3% of the default).

Encode measured choices, including the held-out-shape check before fitting a
rule, following
[general heuristics](cpp-dispatch-guidelines.md#general-heuristics).

### Branch Coherence

Threads in one subgroup that take different branches execute both paths. Vary
local dimensions along the axis with the most uniform branch behavior. For a
stride-2 transposed convolution mapped X = width blocks, Y = rows, Z = channel
blocks, the validity check `(out_pos + padding - kernel_pos) % stride == 0`
differs between rows but not between width blocks:

```
{4u, 2u, 8u}: a subgroup spans two rows with different branches   1230 us
{8u, 1u, 8u}: every thread in a subgroup shares one row            810 us
```

Uniformity matters within a subgroup; a whole workgroup needs one branch outcome
only when its synchronization requires it.

Together with the weight loop-order fix under
[memory access](#memory-hierarchy-and-access), this took
`q8ta_conv2d_transposed` (OC=128, IC=256, 16x16, k=4, s=2) on Adreno 750 from
2825 to 1396 us.

### Work Supply

**Memory-bound kernels** (transpose, copy, staging) prefer more invocations with
less work each, so the GPU has more waves to hide latency. A 4x4-tile transpose
ran about 2x slower than the 1x1 version at equal bytes per element.
**Compute-bound kernels** (GEMM) can win with tiles, because reuse and amortized
address math dominate the reduced wave supply.

**Fill the GPU.** When the grid has fewer invocations than one wave on one core
and the reduction is long, split the reduction across a workgroup (split-K) and
combine partial sums; integer partial sums keep results exact. Compare grid size
with wave size to detect it. Split-K on a one-invocation grid ran 21–30x faster.

**Small shapes underfill large tiles.** A 2x2-pixel x 8-channel convolution tile
launches 8x fewer invocations than one texel per invocation; tiny shapes (384
invocations) lost 1.4–2.7x. Production falls back to a 1x1 tile below about 1024
estimated invocations.

**Idle invocations cost differs by vendor.** With a full-extent grid where only
some invocations do work:

- Adreno was unaffected while at least 64 lanes per workgroup were active; 32
  active lanes cost 1.7–2.0x and 16 cost 3.4–3.6x.
- Mali cost scaled with the idle fraction: 1.2x at half idle, 2.0–2.2x at three
  quarters idle.
- Xclipse and PowerVR were 1.4–2.0x slower for most idle shapes.

A tile-sized grid with a fitted 64-thread local group fixed a small Adreno case
(1.59x to 0.73–0.76x of legacy), while Mali FP16 kept the full grid because it
already won. Removing idle invocations is not a blanket rule.

**Span the reused dimension.** A workgroup spanning all active output-channel
slices fetches each input texel once for every output channel. For 2x2x8
convolution tiles, 16x1x16 (Adreno, ≥ 32 output slices), 8x1x16 (Adreno, ≥ 16),
or 8x1x8 (others, ≥ 16) measured 0.72–0.95x of 8x2x4 on Adreno, 0.81–0.86x on
Xclipse, 0.94–0.98x on PowerVR, and neutral on Mali. This general rule replaced
device-and-shape rules.

## Control Flow and Loops

Move checks to the outermost level semantics allow; restructure so validity is
checked outside the innermost loop even if some valid-path work is wasted.
Uniform feature flags can be specialized away. Separate interior and border work
only when the extra route cost wins. Every removed check needs a proven
invariant or a correct tail path.

Ways to create an invariant without a separate variant:

- **Pad prepacked data**; see
  [constant prepacking](cpp-dispatch-guidelines.md#constant-prepacking).
- **Tile-level bounds checks.** When a dimension is a validated multiple of 4,
  check once per quad instead of per element:

  ```glsl
  store(m + 0); store(m + 1); store(m + 2); store(m + 3);  // always in bounds
  if (gy_8 + 4 < M) {
    store(m + 4); store(m + 5); store(m + 6); store(m + 7);
  }
  ```

- **Zero-border sampler.** Sample with `textureLod` through a `CLAMP_TO_BORDER`
  sampler with a transparent-black border (integer border color for integer
  formats), nearest filtering, and normalized coordinates; padding taps read 0
  without per-tap checks. `texelFetch` and `imageLoad` ignore the address mode,
  so making this the default sampler did not affect other shaders. Explicit
  masking instead cost 9–11% on a 3x3 FP16 convolution (Adreno 830). It needs
  image extents equal to the logical W, H, and ceil(C/4); the picker must
  re-check sampler properties and extents on every resize and fall back to a
  masked variant otherwise.
- **Valid-tap ranges.** With one output pixel per invocation, normalized
  `textureLod` over every tap dominated low-channel, large-kernel, and strided
  shapes. Computing the valid `[kstart, kend)` range once per invocation and
  `texelFetch`-ing only valid taps took Xclipse small cases from 1.21–1.66x to
  0.87–1.04x of legacy and Pixel 10 from 1.23–1.72x to 1.05–1.30x, despite
  raising Adreno 750 instruction count from 208 to 333. Truncating signed
  division is easy to get wrong; brute-force the range math on the host,
  including empty windows.

Other loop structure lessons:

- A post-tested `do { } while` for a loop that always runs at least once avoids
  the entry check: −6.7% on a 3x3 FP16 convolution.
- Literal `textureLodOffset` offsets from one shared coordinate helped Mali
  1.4–4% but cost 21% on Adreno 830; keep such changes vendor-specific.
- **Specialize loop bounds, group sizes, and feature flags** that are constant
  for a pipeline. A Q4 buffer GEMM slowed from 742 to 867 us when K moved from a
  specialization constant to a UBO on Adreno; the same value as an OpenCL kernel
  argument did not regress, so this is a Vulkan compiler gap. UBOs suit runtime
  metadata and early-exit bounds checks that do not affect trip counts or dead
  code elimination. Check the
  [Xclipse 940 hazard](glsl-yaml-guidelines.md#specialization-constant-loop-bounds-xclipse-940)
  for loop bounds.
- **Unrolling** exposes reuse and independent arithmetic but grows code and live
  state. Do not fully unroll large nested reductions just to remove loop counts;
  check the generated ISA.
- **Address recurrences.** A hand-maintained `addr += stride` adds a
  loop-carried dependency that serializes address math; five such recurrences
  regressed a Q4 GEMM from 752 to 881 us. Prefer independent expressions such as
  `data[base + k * stride]`. Conversely, coordinate reconstruction in a hot loop
  can be expensive; choose from ISA plus on-device A/B.
- **Hoisting** reduces repeated ALU but lengthens live ranges; compare generated
  ISA and accept only after on-device A/B.

## Instruction Details

**Instruction folding (Adreno).** `(rpt3) mad.f16` packs four FMAs into one slot
only when consecutive MADs use consecutive registers. A scalar broadcast across
an `f16vec4` accumulator folds; per-component FMAs do not:

```glsl
acc[n][0] += B_lo * dw;    // folds: acc[n] is f16vec4 over 4 M values
acc[0] += B_lo.x * dw_vec; // does not fold: different source components
acc[1] += B_lo.y * dw_vec;
```

The foldable `[N, M]` accumulator layout was 5–10% faster than `[M, N]` despite
a transpose at store time.

In one FP16 pointwise convolution, summing each output texel's four products in
a temporary (consecutive registers) and starting lane-reversed (`wzyx`)
accumulators from the bias let both the multiply-adds and the accumulating add
fold: the K loop dropped from 153 to 92 ISA slots on Adreno 830. Error shrank to
0.5–0.8x, since each K step rounds the running sum once instead of four times.

**Constant-index stores.** Dynamic indices into accumulator arrays produce
indirect register addressing (`mova`). Explicit constant indices removed about
90 instructions from a GEMM epilogue (~2%). Prefer constant-bound loops with
`[[unroll]]` and check that unrolling happened.

**16-bit nibble unpacking.** Unpacking 4-bit weights with `uint16_t` / `int16_t`
generated `shrm.b16` + `cov.s16f16` instead of 32-bit forms: ~2% on Adreno 750
Q4 GEMM.

```glsl
uint16_t bits = uint16_t(nib_pack.x & 0xFFFFu);
float16_t dw = float16_t(
    int16_t((bits >> int16_t(4 * j)) & uint16_t(0xFu)) - int16_t(8));
```

**Hot loop first.** A GEMM K loop runs hundreds of iterations while the store
runs a handful of times; a 10% inner-loop gain outweighs a 50% epilogue gain.

## Precision and Intrinsics

Distinguish storage dtype, load result dtype, multiply dtype, accumulator dtype,
and output conversion. An FP16 image can still return FP32 from `texelFetch`;
casts and promotion can erase expected FP16 gains. Validate numerical accuracy
on long reductions and model outputs; lower precision is never implicitly
allowed, and accumulation precision is a product decision for the operator
owner.

Check the generated SPIR-V, not the variant name. The legacy `conv2d_half`
declared `highp` samplers and `vec4` math, so it never computed in FP16. The
faster kernel used `f16vec4` accumulators and `mediump` sampler payloads with
`highp` coordinates. Precision is one factor among several: FP16 FMAs with the
old one-texel tile were no faster (20.46 vs 19.88 ms) and a naive FP32 2x2x8
tile took about 254 ms. Combining the tile, load precision, reduction order,
border sampling, and `do/while` took that convolution from 19.88 to 6.12 ms.

### Integer Dot Products

Do not route on extension presence or a generic "dot product supported" bit.
Read `VkPhysicalDeviceShaderIntegerDotProductProperties` and match the exact
operand width, packing, signedness, and operation:

- `integerDotProduct8Bit*Accelerated` for vector 8-bit operands;
  `integerDotProduct4x8BitPacked*Accelerated` for packed 32-bit operands.
- Check signed, unsigned, and mixed signedness independently.
- Check `integerDotProductAccumulatingSaturating*Accelerated` independently;
  plain acceleration does not imply accumulating-saturating acceleration.

Keep hardware and software paths selectable in tests, and benchmark every viable
accelerated form; fewer semantic steps do not imply faster code. Tested Pixel 10
(PowerVR DXT) accelerated unsigned but not signed 8-bit dot products, and
accumulating-saturating dot beat plain dot for the measured convolution. Keep
Mali and Adreno on their independently measured-best routes.

### Cooperative Matrices and Subgroups

They distribute a tile or reduction and use specialized arithmetic, but need
supported shapes and types, collective participation, synchronization, and a
fallback. Include pack and stage costs and small-shape underfill in the
comparison; an intrinsic is not faster than an independently tiled shader at
every size.

## Generalizing a Fast Kernel

Lessons from generalizing a fast direct convolution kernel to every
non-transposed direct convolution:

**Extend the fast kernel; do not add a generic path beside it.** A
general-purpose branch inside the tiled shader (local arrays, per-MAC
`continue`, per-lane group select) ran 1.3–6.8x slower than legacy on Adreno and
up to 11.9x on Mali. Parameterizing the original tile (`TILE_X`, `TILE_Y`,
`OUT_N4`, dtype) won immediately.

**Fallbacks keep the same arithmetic.** A masked fallback should be the same
tiled kernel without border sampling, not a legacy shader; a resize must not
silently switch accumulation precision or weight storage.

**Re-derive routing thresholds when a route gets faster.** An im2col heuristic
tuned against the legacy direct shader kept sending most 128- and 256-channel
shapes to the now-slower route. A paired forced-selector sweep (29 shapes x 7
GPUs) produced one general rule: skip im2col when the tiled FP16 kernel is
eligible and `Hout * Wout >= 1536`. Lower cutoffs lost up to 44% on 256-channel
30x40 shapes. Measure every existing route on every target shape before
writing a kernel; route-selection changes alone gave 10–25%. Re-check routing
after each kernel change.

## Generating Optimization Ideas

Start here when a kernel needs to get faster. The parts below work together:
[Performance levers](#performance-levers) name the aspects of an implementation
a candidate can change; the idea sources below turn each lever into testable
factors; [Replica and ablation](#replica-and-ablation) can be used when there is
a faster reference implementation to compare against.

### Performance Levers

Levers are aspects of an implementation that can change, listed roughly from
largest to smallest scope and cost. Analyze all available opportunities instead
of always starting at one end.

1. **Algorithm** — the overall approach. Requires a new shader, new dispatch
   code, and routing logic. Examples: direct convolution vs im2col + GEMM vs
   Winograd; cooperative GEMV (a workgroup computes one result) vs independent
   threads. When counters show the multiply unit mostly idle, recasting an
   awkward op as a tuned GEMM can win despite redundant math (transposed
   convolution as zero-insertion + GEMM: 0.43–0.48x); check that the
   intermediate fits the cache on every target GPU.
2. **Fusion** — fuse sequential stages into one shader, or split a large stage.
   Cost is similar to a new algorithm. Examples: fused tiled attention that
   avoids materializing the score matrix; bias and activation fused into
   convolution; split-K reduction when the extra parallelism outweighs scratch
   and dispatch costs.
3. **Tensor storage and memory layout** — buffer vs texture, and which dimension
   is contiguous. These affect coalescing, cache reuse, and address math, and
   can be chosen independently per tensor (activations, weights, outputs,
   scratch). Requires prepack or shader changes; activation and output layout
   changes can affect neighboring operators and export metadata. Examples:
   buffer im2col scratch vs reconstructing patches from texture coordinates;
   prepacking weights so the reduction loop reads adjacent values; buffer vs
   image stores for outputs.
4. **Precision and hardware operations** — storage, multiply, accumulate, and
   output precision are separate choices. Integer dot products, subgroup
   operations, and cooperative matrices accelerate work when the device supports
   the exact operand form. Requires capability checks, fallback routing, and
   accuracy validation. See
   [precision and intrinsics](#precision-and-intrinsics).
5. **Shader parameters** — tile shape, vector width, and scratch chunk size.
   Larger tiles raise reuse and arithmetic intensity but also live state and
   tail work; smaller tiles supply more parallelism while duplicating loads.
6. **Thread mapping and workgroup size** — which outputs each invocation
   computes and how invocations group. Affects coalescing, branch coherence,
   subgroup utilization, and residency. See
   [thread mapping](#thread-mapping-and-workgroup-size).
7. **Loop order and scheduling** — which data is accessed consecutively and
   which values are reused. Unrolling and hoisting expose reuse but grow code
   and live state.
8. **Instruction and epilogue details** — individual loads, conversions,
   unpacking, index math, and stores. Optimize the hot loop first; a slightly
   costlier epilogue is worthwhile if it enables a faster inner loop.

A larger algorithmic change is justified when its complete route wins or a
simpler route cannot meet the goal. The sources below produce factors against
these levers.

### Idea Sources

Work through these sources per shape class and per GPU family, cheapest first.
Each yields candidate factors, labeled with the lever it changes from
[Performance levers](#performance-levers) above. Give every factor one cheap
device test, ideally a variant switchable without rebuilding, before dropping
it. A faster reference framework is one more source
([replica and ablation](#replica-and-ablation)), not a prerequisite.

1. **Structural-waste inventory.** Before writing new kernels, record per route
   and shape: grid size vs. wave size, issued vs. distinct loads per output,
   store width, the same shape's time under each input layout, and every
   existing route's time (forced route). Waste visible here predicted every
   large win; see [work supply](#work-supply) and
   [memory access](#memory-hierarchy-and-access).
2. **Headroom map.** For each target shape and GPU, compare achieved FLOP/s and
   bytes/s with the device peaks, weighted by the shape's share of model time.
   Rank shapes and GPUs by weighted headroom.
3. **Instruction-efficiency audit.** Count the ideal instructions per inner-loop
   iteration (multiply-adds divided by vector width, plus loads) and compare
   with the offline ISA. Attribute the excess to math, address math, conversions
   and rounding, control flow, spills, and epilogue; each class maps to an
   experiment in
   [turn a diagnosis into an experiment](#turn-a-diagnosis-into-an-experiment).
   This found the f16 store rounding and the unfolded accumulation above.
4. **Anomaly register.** Record every gap that does not scale with the hardware:
   one kernel ranking very differently across GPU generations, an internal
   kernel that is faster on one GPU only, a numerics change on one driver only.
   Keep each open until a device experiment explains it. Gaps confined to one
   generation point at driver or compiler behavior that offline compilers do not
   model; see
   [Explicit f16 `fma()`](glsl-yaml-guidelines.md#explicit-f16-fma-adreno-750)
   for one example.
5. **Source-form sweep.** Test semantically equivalent hot-loop forms as
   variants switchable without rebuilding, on each GPU generation: `fma()` vs
   multiply-add, vector vs scalar accumulation, precision qualifiers, checked vs
   unchecked loops, fetch forms (`texelFetch`, `textureLod`, buffer), store
   forms, and unrolling.
6. **Primitive costs.** Microbenchmark f16/f32 ALU forms, conversions, loads,
   stores, and local-size curves once per GPU generation. A primitive cost is a
   hypothesis until it shows up in the real kernel.
7. **Parameter sweeps by shape class.** Sweep local size, tile shape, and grid
   dimensionality per class (expanding, square, reducing; small vs large
   dispatches), as in [thread mapping](#thread-mapping-and-workgroup-size).
8. **Internal references.** Find other ET-VK kernels doing similar work faster
   on some GPU, and ablate the difference factor by factor, including small
   factors (accumulation form, rounding, loop checks), not only structural ones
   (grid, tile, footprint).
9. **Numerics fingerprints.** Compare each variant's error growth against the
   baseline per GPU. When drivers disagree on the same source, their code
   generation differs.
10. **Counters.** Classify the bound and pick experiments from the diagnosis
    table. When counters are unavailable, attribute time by ablation instead
    ([runtime profiling](gpu_specific_profiling/runtime-profiling.md#timing-ablation-when-counters-fail)).
11. **Outside the kernel.** Layout conversions, pack/unpack, dispatch overhead,
    fusion, and the reference's timing boundary.

### Replica and Ablation

When a reference framework runs the same operator faster on the same device,
start here, alongside the idea sources above:

1. **Dump the reference** on every target GPU: kernels, local sizes, tuned
   parameters, and storage. Frameworks ship per-vendor kernels; for example,
   LiteRT's Xclipse pointwise kernel (2x2 pixels x 16 channels per thread)
   differs from its Adreno and Mali kernel.
2. **Replicate** the reference kernel in ET-VK and time it in the same session
   against the reference and against the ET-VK kernel, counting the same
   dispatches (exclude pack/unpack the reference never pays), with GPU-dense
   iterations for both (see "Benchmarking on Android Devices" in the
   `etvk-oss-dev-load` skill). The replica bounds the kernel-design headroom on each
   GPU.
3. **Ablate** the replica toward the ET-VK kernel one factor at a time on each
   GPU generation. Port factors that clear the bar, then test each port inside
   the ET-VK kernel ([borrowed factors](#generalizing-a-fast-kernel) do not
   always transfer).
4. **Stop kernel work** when the replica matches the ET-VK kernel but the
   reference is still faster: the residual is the compiler or the timing
   boundary, so measure those directly.

Treat a reference gap as an idea source only when counters explain it. Ported
individual factors rarely reproduce the reference's gain, and a verbatim replica
gets close but rarely wins on held-out shapes; extract the mechanism instead.

The replica shows what the reference does, not what the hardware allows; an
ET-VK kernel can beat the reference on some GPUs, so keep the idea sources above
running.

### Experimentation Tips

- **Breadth first.** Early on, every lever in
  [Performance levers](#performance-levers) above (work decomposition, storage
  and layout, precision, instruction form, control flow, dispatch and local
  size, costs outside the kernel) gets at least one device test per GPU family,
  including families no primary test device represents.
- **Rank by expected value:** expected gain (capped by the targeted share of
  runtime) × share of target shapes affected × likelihood ÷ cost (device minutes
  plus build). Variants switchable without rebuilding go first.
- **Weigh evidence by type.** Structural waste, the bound unit, forced-route
  timings, and reference gaps explained by counters predicted wins. Reference
  gaps without a mechanism, and heuristics transplanted from float kernels
  (larger tiles, software pipelining, buffer weights) into int8 kernels with
  int32 accumulators, consistently lost.
- **Offline output is a veto, not a selector.** Register and occupancy figures,
  compiled with real specialization values for every target generation,
  reliably predicted losses but not winners. They lower priority but cannot
  rule a factor out; see
  [static analysis limits](offline-analysis.md#static-analysis-limits).
- **Compute feasibility first.** For a tuner or search, compare candidates ×
  trials × trial cost with the time budget before building it. Autotuning at
  first execution is usually infeasible on mobile (cold clocks, small trial
  budget); tuning worth doing needs a persistent per-device cache.
- **Scope every refute** to what was tested: "uniform local size refuted" does
  not refute per-class local sizes. Reopen a closed question only with a new
  mechanism stated first.
- **Reconcile periodically.** Compare the headroom map with confirmed gains;
  unexplained headroom with no live experiment is a planning gap.

## Turn a Diagnosis Into an Experiment

| Diagnosis                    | Experiment | Check for counter-effect |
| ---------------------------- | --- | --- |
| High DRAM stalls, poor reuse | Larger tile, weight layout, shared staging | Registers, spills, duplicated tails |
| Texture/LS issue pressure    | Change storage or loop order for one tensor | Materialization, other pipes, cache residency |
| Register cliff or spills     | Shorter lifetimes, smaller tile, partial unroll | More traffic and invocations |
| Dependency stalls            | Independent accumulators, scheduling, address expressions | Added live state |
| Low work supply              | More groups, split reduction, less work per thread | Extra dispatch and reduction traffic |
| Low clock or utilization     | Sustain and match the workload; inspect DVFS | Thermal cap, profiler overhead |
| Fast kernel, slow operator   | Inspect transforms, conversion, staging, fallback | Cost moved outside the measured boundary |
