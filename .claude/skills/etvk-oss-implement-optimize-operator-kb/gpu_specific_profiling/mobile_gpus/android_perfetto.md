# Android Runtime Counters: Perfetto

Perfetto's `gpu.counters` data source samples GPU counters on any Android device
whose GPU driver or `/system/bin/gpu_counter_producer` exposes them; it has been
used on PowerVR (Pixel 10) and Mali-G710. It is the primary counter tool for
PowerVR, which has no documented offline compiler, so runtime counters and
on-device A/B are its primary evidence. Read
[runtime profiling](../runtime-profiling.md) first; it covers single-shader
sustained replay, the capture script, and capture hygiene.

Data sources, counter names, and permissions vary by device and build, so query
them at runtime.

## Discover the Counter Producer

1. Run `perfetto --query --long` to list registered data sources.
2. If GPU sources are absent and the producer exists, start it for the capture
   as a long-running background process, and stop it before any timing run:

   ```shell
   adb -s "$SERIAL" shell /system/bin/gpu_counter_producer -f
   ```

3. Query again and use only advertised counter IDs, within their
   simultaneous-counter limits.
4. Capture a sustained raw shader case with `gpu.counters`,
   `gpu.renderstages`, `power/gpu_frequency`, and `power/gpu_work_period` when
   available.
5. Stop the exact producer session and verify the process is gone. The producer
   materially perturbed latency on tested Pixel 10 builds.

## Config and Capture

These apply to any `gpu.counters` producer (validated on Mali-G710):

- Write one `counter_ids:` line per counter; list syntax does not work, and
  omitting `counter_ids` yields no counter data.
- Set `primary_trace_clock: BUILTIN_CLOCK_MONOTONIC` so trace timestamps align
  with the `sustain_begin` / `sustain_end` markers.
- SELinux blocks the perfetto domain from shell-owned files, so shell redirects
  fail. Pipe the config in and the logs out through `cat`, and write the trace
  under `/data/misc/perfetto-traces/`.

```
buffers { size_kb: 65536 fill_policy: DISCARD }
data_sources {
  config {
    name: "gpu.counters"
    gpu_counter_config {
      counter_period_ns: 100000000
      counter_ids: 6
      counter_ids: 65536
    }
  }
}
duration_ms: 10000
builtin_data_sources { primary_trace_clock: BUILTIN_CLOCK_MONOTONIC }
```

Sampler lines for the
[capture script](../runtime-profiling.md#single-shader-sustained-replay); the
`grep` supplies perfetto's exit status:

```sh
(cat perfetto.cfg | perfetto --txt -c - -o /data/misc/perfetto-traces/cap.pftrace; echo "perfetto_status=$?") 2>&1 | cat > "$out/perfetto.log"
grep -q '^perfetto_status=0$' "$out/perfetto.log"
```

## Select Counters

Choose counters that test a specific hypothesis. Names below were advertised by
a PowerVR DXT-48-1536; the live descriptor is authoritative.

| Question          | Example counters                                           |
| ----------------- | ---------------------------------------------------------- |
| Clock / governor  | GPU Clock Speed, GPU Utilization                           |
| Work supply       | USC Active, USC Occupancy, Compute Shader Load             |
| Register pressure | Register Overload: Compute                                 |
| Scheduling stalls | Pipeline Starved, PIP Starved                              |
| Texture pressure  | Texture Unit Active, Texture Read Stall                    |
| External memory   | GPU Memory Interface Load, External Memory Read/s, Write/s |
| Cache path        | MCU L0 to L1, MCU L1 to SLC, SLC USCS Read Requests        |

`Compute Active == 0` and `GPU Utilization > 100%` were unreliable on the tested
PowerVR build.

## Worked Example: Image-Watermarking CNN

The model embeds a binary message into an image by predicting an image-sized
residual. One capture replayed its FP32 pointwise-convolution shapes, with
unique weights, as a RAW-dependent chain of 24 production dispatches on a
Pixel 10 (PowerVR DXT-48-1536) at 1.094 GHz. Median counters: ~22% USC
occupancy, 59% compute register overload, 50% pipeline starvation, 73% PIP
starvation, and 6% memory-interface load.

Stable peak clock and low external-memory activity ruled out DVFS and DRAM
bandwidth as primary limits. Occupancy and starvation made scheduling
experiments reasonable, but did not make register count an optimization target
without an equal-work on-device A/B.
