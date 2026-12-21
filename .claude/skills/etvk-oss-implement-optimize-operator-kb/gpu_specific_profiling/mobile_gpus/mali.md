# Mali Runtime Counters: libGPUCounters

Arm's libGPUCounters (formerly HWCPipe) is a userspace C++ library that samples
Mali hardware counters: cycles, pipe utilization, external bandwidth, L2 cache
behavior, and dispatch volume. Read [runtime profiling](../runtime-profiling.md)
first; it covers single-shader sustained replay, the capture script, and capture
hygiene.

- **Source:** a local clone of
  <https://github.com/arm-software/libGPUCounters> (MIT), built from source and
  linked into a sampler binary.
- **Tested devices:** Mali-G710 (Tensor G2) with `counter-sampler` and
  `sustain_s`; Pixel 9 Pro XL (Mali-G715, Tensor G4, 7 shader cores).

## Permissions

`/dev/mali0` is world read-write on Pixel 9 Pro XL `user` builds, so a plain
`adb shell` (uid 2000) opens it without root or SELinux denials:

```
$ adb -s <serial> shell ls -la /dev/mali0
crw-rw-rw- 1 system system u:object_r:gpu_device:s0  10, 87 /dev/mali0
```

On EACCES elsewhere, check `ro.build.type` and SELinux.

## Build for Android arm64

```bash
NDK=$ANDROID_NDK
LIBGPC=<path to libGPUCounters clone>

cmake -B "$LIBGPC/build_android" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DHWCPIPE_BUILD_EXAMPLES=ON \
  -DCMAKE_BUILD_TYPE=Release \
  "$LIBGPC"

cmake --build "$LIBGPC/build_android" -j
```

Outputs:

- `libdevice.a` (Mali kbase backend) and `libhwcpipe.a` (counter database and
  sampler); link both into a sampler binary.
- `examples/counter-sampler` — the periodic sampler below.
- `examples/api-example` — Arm's example; prints GPU info, supported counters,
  and 10 timed samples. Use it to confirm the library works on a device.

Binaries are static apart from `linker64`; no extra `.so` files need pushing.

## Counter Sampler

`examples/counter_sampler.cpp` (CMake target `counter-sampler`) is a local
addition to the clone, not upstream:

```
counter-sampler <period_ms> <duration_ms> [CounterSymbol...]
```

- It prints CSV to stdout: `monotonic_ns` (`CLOCK_MONOTONIC` at the end of each
  period), then one column per counter holding that period's value, not a
  running total.
- Without symbols it samples its built-in `CURATED_COUNTERS` list: the table
  below except `MaliLSRdCy` / `MaliLSWrCy`, plus utilization, starvation, and
  register-occupancy counters. Other symbols are ignored; extend the list to
  add them.
- Unsupported counters are skipped with a stderr note (Mali-G710 and G715
  lack `MaliEngInstr`).

## Curated Counters (Mali-G715)

| Symbol                              | Use                                                                    |
| ----------------------------------- | ---------------------------------------------------------------------- |
| `MaliGPUActiveCy`                   | Global active cycles; compare with wall time x boost clock             |
| `MaliAnyActiveCy`                   | Summed per-core active cycles; divide by core count                    |
| `MaliEngInstr`                      | Instructions retired (absent on G710 and G715)                         |
| `MaliEngFMAPipeUtil`                | FMA pipe utilization (rate); G715 has 2 FMA pipes per core             |
| `MaliLSIssueCy`                     | LS issue cycles; ratio to `MaliAnyActiveCy` for LS-bound diagnosis     |
| `MaliLSRdCy` / `MaliLSWrCy`         | LS read / write cycles                                                 |
| `MaliTexIssueCy`                    | Texture issue cycles; compare with LS for image vs buffer pressure     |
| `MaliExtBusRdBy` / `MaliExtBusWrBy` | External memory bytes read / written                                   |
| `MaliL2CacheRdLookup`               | Total L2 read traffic                                                  |
| `MaliL2CacheRdMissRate`             | L2 read miss rate; high means the working set exceeds L2               |
| `MaliL2CacheWrMissRate`             | L2 write miss rate; high on cold output tiles                          |
| `MaliCompQueueJob`                  | Compute jobs; two per dispatch on G715; normalize by dispatch count    |
| `MaliCompQueueActiveCy`             | Compute-queue active cycles; equals `MaliGPUActiveCy` for pure compute |

G715 exposes about 275 counters; skip raw bandwidth counters that duplicate
`ExtBusRd/Wr` and all varying and fragment counters.

## Capture

Values for the
[capture script](../runtime-profiling.md#single-shader-sustained-replay).
Clock nodes are in kHz and differ per device:

- Mali-G710 (Tensor G2):
  `nodes="/sys/devices/platform/28000000.mali/cur_freq /sys/devices/platform/28000000.mali/max_freq /sys/devices/platform/28000000.mali/scaling_max_freq"`
- Mali-G715 (Pixel 8 Pro, 9 Pro XL): `nodes="/sys/devices/platform/1f000000.mali/cur_freq"`.
  No `max_freq` or `scaling_max_freq` node exists; read throttling from the
  `thermal-gpufreq-0` cooling device in `dumpsys thermalservice` before and
  after the capture.

```sh
./counter-sampler 200 10000 > "$out/counters.csv" 2> "$out/sampler.err"
```

Keep rows whose `monotonic_ns` lies inside the report's `sustain_monotonic_ns`.
Perfetto `gpu.counters` also works on Mali-G710; see
[Perfetto](android_perfetto.md#config-and-capture) for its config and SELinux
requirements.

## DVFS

Governor pinning shows as `MaliGPUActiveCy` far below elapsed time x boost
clock.

## Worked Example

A historical depthwise-convolution probe over 120 cases (31 s wall):

| Counter                             | Delta           | Interpretation |
| ----------------------------------- | --------------- | --- |
| `MaliGPUActiveCy`                   | 6.93e9          | ~223 MHz average; DVFS did not escalate across the mixed suite |
| `MaliAnyActiveCy` / cores           | 6.27e9 per core | ~90% per-core activity |
| `MaliCompQueueJob`                  | 9,391           | ≈ 78 dispatches x 120 cases |
| `MaliExtBusRdBy` / `MaliExtBusWrBy` | 52.4 / 54.3 GB  | 1.69 GB/s read; symmetric as expected for conv |
| `MaliL2CacheRdMissRate`             | 7.5%            | Good reuse |
| `MaliL2CacheWrMissRate`             | 17.9%           | Write-allocate on cold output tiles |
| `MaliLSIssueCy / MaliAnyActiveCy`   | 29.5%           | LS issuing ~30% of core-active time |
| `MaliTexIssueCy / MaliAnyActiveCy`  | 8.3%            | Texture ~3.5x less than LS |
| `MaliEngFMAPipeUtil`                | ~56% per pipe   | Meaningful ALU headroom |

malioc reported these shaders LS-bound at 22 cycles, but runtime LS issue was
only 29.5%: arithmetic-leaning with significant LS pressure. The scheduler hid
LS latency behind ALU work, so LS-only optimizations (shared memory, fewer input
loads) could not close the gap.

## Caveats

- Each `sample_now()` returns activity since the previous sample, so sum
  `counter-sampler` cycle and byte columns over the window; never difference
  them. Rate counters (`MaliEngFMAPipeUtil`, miss rates) are `float64`; check
  `sample.type` before reading `.value.uint64` or `.value.float64`.
- Counter availability varies by Mali generation; handle the `std::error_code`
  from `add_counter()`.
- `MaliGPUActiveCy` counts cycles when any core is active; `MaliAnyActiveCy`
  sums per-core activity and is the right input for occupancy questions. Do not
  compare them directly.
- Per-warp issue-stall breakdowns require the Arm Performance Studio
  (Streamline) GUI; libGPUCounters exposes only aggregate summaries.
