# Model Benchmarking

Benchmark a `.pte` with `executor_runner` built **without** event tracing (see
[SKILL.md](SKILL.md#runner)). It logs the time of every execution and the
total:

```
Iteration 1 of 10: 23.4 ms
...
Model executed successfully 10 time(s) in 212.8 ms.
```

On Android, stage the runner and model as in [SKILL.md](SKILL.md#runner), then:

```shell
adb -s $SERIAL shell "cd $DEVICE_DIR && LD_LIBRARY_PATH=$DEVICE_DIR \
  ./executor_runner --model_path=$DEVICE_DIR/$(basename ${MODEL_PATH}) \
  --num_executions=10 --print_output=none --cpu_threads=4"
```

**IMPORTANT**: If you are benchmarking a model lowered to the XNNPACK backend,
make sure to benchmark with `--cpu_threads=4` unless explicitly stated.

- Report the first iteration separately: it includes one-time first-execution
  costs (pipeline creation, allocation).
- `executor_runner` does not record GPU clocks. Read the clock and thermal
  nodes before and after each run (see "Clocks and Thermal State" in the
  `etvk-oss-dev-load` skill), and sample them during the run with a separate
  sampler when the run is long enough to throttle. Record them with every
  latency.

## Comparable model A/B

Follow the A/B protocol in the "Benchmarking on Android Devices" section of
the `etvk-oss-dev-load` skill, including its gate before every timed process. For
models also:

- Preserve immutable before/after binaries and record both SHA-256 values and
  source revisions. Keep the `.pte` unchanged unless export code changed.
- Use the per-iteration latencies of a build without event tracing for the
  verdict, after excluding the first iteration. Average only iterations
  without a large clock drop (see "Clocks and Thermal State" in the
  `etvk-oss-dev-load` skill); small variations are acceptable. On devices whose
  clock drifts down within one process (Adreno 8xx drifts within 10–20 s), gate
  before each process and lower `--num_executions` until the drop stays small.
