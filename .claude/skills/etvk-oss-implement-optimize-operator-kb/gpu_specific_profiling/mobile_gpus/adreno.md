# Adreno Runtime Counters: Snapdragon Profiler CLI

`sdpcli` samples system-wide Adreno GPU counters (clock, utilization,
occupancy, ALU busy, cache hit rates, stall classes, bus traffic) at a fixed
interval. Read [runtime profiling](../runtime-profiling.md) first; it covers
single-shader sustained replay, the capture script, and capture hygiene.

- **Binaries:** `~/ProfilingToolsLinux/sdpcli/<version>/sdpcli`, one directory
  per build (`2025.10.0`, `2026.8.0`). Pick the build per device; see
  [Version Sensitivity](#version-sensitivity). Each is an Android arm64
  executable: push it to the device and run it through `adb shell`.
- No root and no APK install are needed for realtime metrics. The sibling
  `sdpcli-layer-*.apk` files and `libsysmon*.so` libraries are not needed.

## Version Sensitivity

| Build | Retail Samsung user builds |
| --- | --- |
| 2025.10 (2,280,568 B, md5 `b657ba744083211373ab89ac1f70fd65`) | **Works** on S23, S24 |
| 2026.2 (2,431,280 B) | **Broken** on S23, S24 |
| 2026.8 (2,804,480 B, md5 `6cf1c065b0760df19eb1576fbfb466ef`) | **Works** on S25; **all-zero metrics** on S24; S23 untested |

2026.2 unconditionally probes MPAM configfs
(`/config/platform_mpam/noc_bw/cpu_cluster0/enable_monitor`), which requires
userdebug or root, and aborts before any subcommand; there is no override. If a
build aborts this way, use 2025.10. Verify the version after pushing.

2026.8 runs on Galaxy S24 (Adreno 750) but every metric reads 0. Use 2025.10
on S23/S24 and 2026.8 on S25. On any device, check a known-busy metric
(Clocks / Second) before trusting a capture; if both builds fail, use
[timing ablation](../runtime-profiling.md#timing-ablation-when-counters-fail).

Stage it into the device working directory, as in the
[capture script](../runtime-profiling.md#single-shader-sustained-replay):

```bash
v=2025.10.0  # or 2026.8.0
adb -s $SERIAL push ~/ProfilingToolsLinux/sdpcli/$v/sdpcli "$DEVICE_DIR/sdpcli"
adb -s $SERIAL shell "chmod a+x $DEVICE_DIR/sdpcli"
adb -s $SERIAL shell "$DEVICE_DIR/sdpcli --version"
```

## Realtime Commands

Use realtime mode (`sdpcli r`) with `sustain_s`. Trace mode is covered
[below](#trace-mode-not-recommended-for-compute).

| Command                       | Purpose                                                                   |
| ----------------------------- | ------------------------------------------------------------------------- |
| `sdpcli r l -v`               | List metric IDs with descriptions                                         |
| `sdpcli r c <ids>`            | Sample continuously                                                       |
| `sdpcli r c -d <ms> <ids>`    | Sample for a fixed duration                                               |
| `sdpcli r c -c <count> <ids>` | Sample a fixed number of times                                            |
| `sdpcli r c -p <ms> <ids>`    | Sample period (default 1000 ms)                                           |
| `sdpcli r c -o <dir> <ids>`   | Write `<dir>/realtime_results_<timestamp>.csv`; 2025.10 wrote `<dir>.csv` |

Metric IDs accept sets and ranges (`1,3,14`, `1-5,14`) and must come **last**,
after all flags. IDs differ across GPUs and sdpcli versions; resolve them by
name with `sdpcli r l` on each device.

## Curated Metrics

| Metric                               | Use |
| ------------------------------------ | --- |
| Clocks / Second                      | Actual GPU clock; boost or a pinned low step? |
| GPU % Utilization                    | Below 50% likely fails to sustain DCVS escalation; computed against the maximum clock, so it drops with the clock |
| GPU % Bus Busy                       | System memory bus utilization |
| Read Total / Write Total (Bytes/sec) | System memory traffic |
| % Stalled on System Memory           | DRAM-bound test; below 10% is not memory-bound |
| % Shaders Stalled                    | Compare with AOC's projected long-latency stalls |
| % Time Compute                       | 100% for pure compute; filters idle samples |
| % Shader ALU Capacity Utilized       | ALU saturation |
| % Wave Context Occupancy             | Compare with AOC's projected occupancy |
| % Kernel Load Cycles                 | Dispatch overhead from many small dispatches |
| % Image Read L2 Hit                  | Low means the texture working set exceeds L2 |
| Load-Store Utilization               | LDST busy; see caveats |
| % L1 Hit                             | Below 90% suggests texture cache thrash |

Graphics-pipeline counters and redundant ALU metrics are omitted on purpose.

## Capture

Values for the
[capture script](../runtime-profiling.md#single-shader-sustained-replay). The
CSV has no timestamps, so sampling must start at `sustain_begin`:

```sh
nodes="/sys/class/kgsl/kgsl-3d0/thermal_pwrlevel /sys/class/kgsl/kgsl-3d0/devfreq/max_freq /sys/class/kgsl/kgsl-3d0/temp"
./sdpcli r c -d 10000 -p 200 -o "$out/sdp" <ids> > "$out/sdp.log" 2>&1
```

The CSV has one row per sample period with a column per metric. Keep only
samples with `% Time Compute` at least 99.9 (it reads values like 99.999968) and
a plausible clock (`Clocks / Second` occasionally reports values like 36 GHz
from counter wraparound):

```python
import csv, glob

rows = list(csv.DictReader(open(glob.glob("cap/sdp/*.csv")[0])))
active = [
    r for r in rows
    if float(r["% Time Compute"]) >= 99.9
    and 100e6 < float(r["Clocks / Second"]) < 5e9
]
mean_clock = sum(float(r["Clocks / Second"]) for r in active) / len(active)
```

`examples/conv2d_gemm_sustained.json` on a Galaxy S25 (Adreno 830, 12 s sustain,
10 s at 200 ms) gave 50 of 50 compute samples. Medians: 1.127 GHz, 93.8% GPU
utilization, 67.7% ALU capacity, 36.4% wave occupancy, 7.4% shaders stalled,
0.003% stalled on system memory, 78.9% L1 hit, 96.0% image read L2 hit.

## DCVS Governor

| GPU        | Boost (MHz) |
| ---------- | ----------- |
| Adreno 740 | 719         |
| Adreno 750 | 1000        |
| Adreno 830 | 1200        |

Pinning shows as `Clocks / Second` far below boost with low `GPU % Utilization`.
On S23 (Adreno 740) a single-dispatch-per-execute benchmark held the clock at
220 MHz.

## Worked Example

`q8csw_conv2d_pw` showed a 4.18x wall-time gap between S23 (Adreno 740) and S24
(Adreno 750) under a single-dispatch-per-execute benchmark:

| Metric                     | S23 / A740 | S24 / A750 |
| -------------------------- | ---------- | ---------- |
| Clocks / Second            | 254.7 MHz  | 911.6 MHz  |
| GPU % Utilization          | 28.9%      | 64.1%      |
| % Wave Context Occupancy   | 34.2%      | 64.9%      |
| % Shaders Stalled          | 13.7%      | 3.0%       |
| % Stalled on System Memory | 0.5%       | 6.1%       |

The 4.18x decomposed into a 3.58x clock gap times 1.17x per-MHz efficiency.
With dispatch stacking, A740 utilization rose to 99%, its clock reached the
719 MHz boost, and the gap fell to 2.23x (1.26x clock cap times 1.77x per-MHz
hardware delta). About 60% of the apparent gap was governor behavior; AOC alone
would have attributed it all to hardware.

## Trace Mode (Not Recommended for Compute)

Trace mode (`sdpcli t`) runs compute workloads but attributes counters per
command buffer, not per `vkCmdDispatch`. ET-VK records a whole graph in one
command buffer, so trace mode cannot attribute counters per operator. Observed
with sdpcli 2026.8 on Adreno 830:

- The workload must run in a debuggable APK. A `NativeActivity` with
  `hasCode=false` is enough; no surface is needed.
- Launch it suspended with `sdpcli t s -s vk <pkg>/<activity>`, then capture
  with `sdpcli t c -d <ms> -o <dir> <ids>`. Without `-s` the layer attaches
  after `vkCreateInstance`, and the trace holds only CPU "Queue Submit" events.
- `-fd` / `--frame-delimiter` is unusable: sdpcli parses it as `-f` and fails
  with `Error: -f/--format is only valid for compute trace.`

| Compute-stage counters |  |
| ---------------------- | --- |
| Plausible              | Stage duration, Clocks, % Shader ALU Capacity Utilized, % Time ALUs Working, % Wave Context Occupancy, % Texture L1 Miss |
| Broken                 | GPU Average Frequency (equals Clocks / 1e6); % Shaders Busy, % Shaders Stalled, % Texture Fetch Stall, % Texture Pipes Busy (1e3 to 1e7 %) |
| Always 0               | Read/Write Total, SP Memory Read, Texture Memory Read BW, % Stalled on System Memory, % Texture L2 Miss |

## Caveats

- **Load-Store Utilization** is busy time as a share of GPU-busy time, so a
  faster GPU shows higher values without LDST being a bottleneck. Cross-check
  with `% Shaders Stalled` and `% Stalled on System Memory`.
- With a 200 ms period and a 50 us dispatch, each sample averages about 4000
  dispatches.
