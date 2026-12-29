# Runtime GPU Profiling

Runtime counters show what the hardware did while a shader ran: clock,
utilization, occupancy, stalls, cache hit rates, and memory traffic.
[Offline analysis](../offline-analysis.md) shows what the compiler did. Together
they separate three causes of a performance gap:

- **Compiler-induced** — visible in offline output.
- **Microarchitecture** — runtime counters disagree with offline projections.
- **Runtime, governor, or DVFS** — visible only in runtime clock and utilization
  counters.

Vendor tools:

- Adreno — [Snapdragon Profiler CLI](mobile_gpus/adreno.md) realtime mode
- Mali — [libGPUCounters `counter-sampler`](mobile_gpus/mali.md)
- Any Android device exposing Perfetto `gpu.counters`, including PowerVR —
  [Perfetto](mobile_gpus/android_perfetto.md)

Latency measurement with `etvk_ops_bench` is covered in
[testing and benchmarking](../implementing-operators.md#testing-and-benchmarking);
device preparation, DVFS, and thermal behavior are covered in the "Benchmarking
on Android Devices" section of the `etvk-oss-dev-load` skill.

## When to Capture Counters

- Offline occupancy or long-latency stall projections do not explain the
  measured time; compare them with the runtime occupancy and stall counters.
- One device is much slower than another with similar offline output; check
  runtime clock and utilization for governor pinning.
- A microbenchmark gap is much larger than the real-model gap; the
  microbenchmark is likely running at a pinned low clock.
- No offline compiler exists for the target (PowerVR).

Whole-model captures can answer whole-model questions, such as whether the clock
stays at boost during inference. Attributing counters to one shader requires
isolation.

## Single-Shader Sustained Replay

Every vendor's counters are system-wide, not per process or per shader, and
sample over periods of 100 ms or more. To attribute counters to one shader, run
**only** that shader, back to back, for several seconds. Do not attach a
profiler to operator cases, gtest binaries, model runners, or other multi-shader
workloads for per-shader questions; the result is a contaminated aggregate.

Use [`etvk_ops_bench`](../implementing-operators.md#etvk_ops_bench); its README
section "Sustained replay for hardware counters" is the reference.

1. **Write a raw shader case** for the dispatch, not an operator case; an
   operator case replays its whole dispatch chain. Derive it from the operator:

   - Shader name and resolved GWG/LWG: the operator case's `shader_breakdown`
     entry.
   - Bindings: the shader's declaration order, with the sizes, dtypes, storage,
     and layouts the operator creates, including intermediates (such as im2col
     tiles) and prepacked weights.
   - Push and specialization constants: the values the C++ dispatch computes,
     with alignment padding written explicitly.

   `examples/conv2d_gemm_sustained.json` and its README walkthrough reproduce
   one `conv2d_gemm_texture2d_half` dispatch of an FP16 im2col convolution.

2. **Check parity.** Time the raw case without `sustain_s` and compare its
   `gpu_timestamp_shader_us` with the matching `shader_breakdown` entry at the
   same clock. On Galaxy S25 the conv2d GEMM example measured 1922.7 us against
   1934.1 us for the operator's dispatch, both at 1200 MHz.
3. **Add `"sustain_s": N`.** The README section describes the replay window, its
   `sustain_begin` / `sustain_end` stderr markers (`CLOCK_MONOTONIC`), and the
   report fields, including the dispatch count for normalizing counter totals.
   Run raw shader cases without a CPU reference with `--validation_mode=none`;
   otherwise validation fails and the run exits 1.
4. **Align the sampler.** Start it when `sustain_begin` appears and stop it
   before `sustain_s` elapses (for example, sustain 12 s and sample 10 s), or
   keep only samples timestamped between the markers.

Capture script, run on the device from a working directory under
`/data/local/tmp/` next to `etvk_ops_bench`. Each vendor page gives its sampler line and thermal nodes:

```sh
#!/system/bin/sh
# Usage: capture.sh <config> <out_dir> [bench_args...]
cfg=$1; out=$2; shift 2
nodes="<thermal and clock nodes from the vendor page>"
rm -rf "$out"; mkdir -p "$out"
cat $nodes > "$out/thermal_before.txt"
./etvk_ops_bench --config="$cfg" "$@" > "$out/bench.json" 2> "$out/bench.err" &
bench_pid=$!
until grep -q sustain_begin "$out/bench.err"; do
  kill -0 "$bench_pid" 2>/dev/null || break
  sleep 0.05
done
<sampler line from the vendor page>
sampler_status=$?
wait "$bench_pid"
bench_status=$?
cat $nodes > "$out/thermal_after.txt"
echo "bench_status=$bench_status sampler_status=$sampler_status"
[ "$bench_status" -eq 0 ] && [ "$sampler_status" -eq 0 ]
```

Push and run it, then retrieve the capture:

```bash
export SERIAL=... DEVICE_DIR=/data/local/tmp/etvk
adb -s $SERIAL push capture.sh case.json "$DEVICE_DIR/"
adb -s $SERIAL shell "cd $DEVICE_DIR && \
  sh capture.sh case.json $DEVICE_DIR/cap --validation_mode=none"
adb -s $SERIAL pull "$DEVICE_DIR/cap"
```

When several sessions share the phone, run the push and capture steps under
`backends/vulkan/tools/android/with_device.sh` and prefix each `adb shell`
command with `DEVICE_LOCK_TOKEN=$DEVICE_LOCK_TOKEN`, as its header describes;
the token is inherited by the benchmark and sampler processes.

## Capture Hygiene

- Prepare the device per the Android benchmarking guidance; anything else using
  the GPU contaminates system-wide counters.
- Read the sampled clock counter for each window rather than assuming boost.
- Run the workload and the sampler in one tracked remote shell, as the capture
  script does: record the workload PID, wait for it, and check both exit
  statuses before pulling data.
- Filter samples to the active compute window and drop counter-overflow
  artifacts before averaging. Keep the raw data and sample counts.
- Collect a focused set of about 12–15 counters; overhead grows with counter
  count and 40+ perturbs sampling. Capture counter families separately if
  simultaneous collection reduces coverage.
- Counters aggregate over each sample period; they are not per-dispatch values.
- Validate a counter's semantics before relying on it.
- The sampler perturbs latency, so treat latency measured during a capture as
  diagnostic.

## Interpreting Counters

- Normalize counters for equal output work, as described in
  [work and traffic](../gpu-optimization-guidelines.md#work-and-traffic).
- Peak clock with low memory-interface load rules out DVFS and DRAM saturation
  for the measured workload.
- Low occupancy and high starvation justify scheduling or live-range
  experiments; they do not prove fewer registers or smaller tiles will be
  faster.

## Timing Ablation When Counters Fail

When no counter tool works on a device, or its counters cannot answer the
question, attribute time by removing work instead:

- Build shader variants that each remove or replace one factor: one load class
  (read a constant instead), the store, part of the arithmetic, or a fraction
  of the loop trip count. Prefer variants switchable without rebuilding, such
  as a specialization constant.
- Time each variant as a raw shader case against the unmodified shader,
  following the A/B protocol, and attribute the delta to the removed factor.
- Ablated variants compute wrong results; run them with
  `--validation_mode=none` and never route production shapes to them.
- Deltas are not additive: removing one bottleneck can expose latency another
  unit was hiding. Ablate one factor at a time; a small delta does not prove a
  factor is cheap.
