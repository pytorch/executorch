# Model Profiling

Build `executor_runner` with event tracing: add
`-DEXECUTORCH_BUILD_DEVTOOLS=ON -DEXECUTORCH_ENABLE_EVENT_TRACER=ON` to the
build in [SKILL.md](SKILL.md#runner). Then, on Android:

```shell
adb -s $SERIAL shell "cd $DEVICE_DIR && LD_LIBRARY_PATH=$DEVICE_DIR \
  ./executor_runner --model_path=$DEVICE_DIR/$(basename ${MODEL_PATH}) \
  --num_executions=1 --print_output=none \
  --etdump_path=$DEVICE_DIR/model.etdump"
adb -s $SERIAL pull $DEVICE_DIR/model.etdump .
```

Analyze the ETDump as described below. To compare two builds (for example a
parent revision and a change), profile the same `.pte` with both runners,
export each ETDump with `custom_inspector.py --output_csv`, and compare the
CSVs per operator. Follow
the device preparation rules in the `etvk-oss-dev-load` skill: gate before each
run and record GPU clocks, since per-op times shift with the clock.

When comparing backends, profile both the XNNPACK and Vulkan models and report
the operators and operator categories where Vulkan is slower.

## Profiling Overhead

Profiling builds write three `vkCmdWriteTimestamp` queries per shader dispatch,
place a full pipeline barrier before each dispatch, and log two events per
dispatch. The overhead scales with dispatch count: it is small for models with
few long dispatches (such as LLM decode) and can exceed inference time for fast
models. A fixed-size ETDump buffer needs about twice the space of one event per
dispatch; running out aborts the process.

**Do not use the wall-clock time of a profiling run as inference latency.** Use
a runner built without event tracing (see [benchmarking.md](benchmarking.md)).

`ETVK_COMPUTE_GRAPH_EXECUTE` is the wall time of graph execution alone,
excluding input copies, resizes, and event logging; it still includes
timestamp-query overhead.

Per-op GPU times come from the timestamp queries. Each dispatch event covers
shader execution only. The pipeline barrier before it, which makes earlier
writes visible, is a separate event named
`{"kernel_name": "ETVK_BARRIER", "dispatch": {...}, "dispatch_id": ...}`;
grouping events by `kernel_name` reports all barriers as one `ETVK_BARRIER` row.
Because profiled dispatches are serialized, per-op times describe serialized
execution, and some drivers bucket command-buffer work into rows that do not sum
to wall time. See shader timestamp accuracy in
`etvk-oss-implement-optimize-operator-kb` (`implementing-operators.md`).

## Analyzing Profiling Output

The `backends/vulkan/tools/profiling/custom_inspector.py` script provides
several analysis modes:

```shell
# Default: print all events
python3 backends/vulkan/tools/profiling/custom_inspector.py \
  --etdump_path profile.etdump

# Sorted by operator name then time (useful for comparing ops)
python3 backends/vulkan/tools/profiling/custom_inspector.py \
  --etdump_path profile.etdump --mode debug

# Interactive Python shell with DataFrame loaded
python3 backends/vulkan/tools/profiling/custom_inspector.py \
  --etdump_path profile.etdump --mode interactive

# Export to CSV
python3 backends/vulkan/tools/profiling/custom_inspector.py \
  --etdump_path profile.etdump --output_csv profile.csv
```
