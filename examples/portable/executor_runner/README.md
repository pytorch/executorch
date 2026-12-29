# Executor Runner

`executor_runner` loads an ExecuTorch PTE, prepares its inputs, executes the
selected method, and optionally writes tensor outputs for inspection. Build
with `EXECUTORCH_BUILD_EXECUTOR_RUNNER=ON`.

```bash
./executor_runner --model_path=model.pte --method_name=forward
```

Use `--inputs=input0.bin,input1.bin` to supply raw tensor data matching the
method metadata, and `--output_file=result` to save outputs as `result-0.bin`,
`result-1.bin`, and so on. Run `--help` for the available options.

## Server Mode

`--server_mode` keeps the selected method loaded. Each stdin line triggers one
execution; input files are reread before execution. Set `--output_file` to
retrieve the results. `SERVER MODE DONE` acknowledges execution and output
writes. Closing stdin ends the server normally.

For compatibility, nonempty trigger lines are also accepted in single-method
server mode.

## Multiple Methods

Use `--server_mode --server_methods` to load two or more distinct methods from
one PTE and execute them serially without reloading the model.
`--server_methods` is the complete list of callable methods and cannot be
combined with `--method_name`:

```bash
executor_runner --model_path=model.pte \
  --server_mode --server_methods=prefill,forward \
  --inputs=tokens.bin,positions.bin --output_file=logits
```

Send one bare method name per stdin line:

```text
prefill
forward
```

`prefill\n` executes `prefill`; `forward\n` executes `forward`.
Every request must name a loaded method. Empty lines and unknown method names
are rejected.

## Server I/O

Input files are reread for the selected method before every execution.
Outputs overwrite `<output_file>-<index>.bin`; `SERVER MODE DONE` indicates
that execution and output-file writes have completed. All selected methods
must accept the same number of input files; their shapes may differ.

## Shared Planned Memory

The methods share planned-memory backing by memory ID, sized to the largest
requirement across the selected methods. Their exported memory plans must
therefore agree on the placement of shared mutable buffers. Use
`MemoryPlanningPass(share_mutable_buffers=True)` when exporting methods that
share state. This runner does not infer shared state from names or shapes,
does not make independent memory plans compatible, and does not execute
methods concurrently. Planned-memory device assignments must also agree.

## Tests

To run the portable state-sharing regression tests with a matching build:

```bash
EXECUTORCH_EXECUTOR_RUNNER=/path/to/executor_runner \
  pytest -q examples/portable/executor_runner/test_executor_runner.py
```

## Profiling

Build with `EXECUTORCH_BUILD_DEVTOOLS=ON` and
`EXECUTORCH_ENABLE_EVENT_TRACER=ON`, then pass `--etdump_path=run.etdump`.
Server mode saves the accumulated trace when stdin closes normally, not after
each execution. Terminating the process can lose the trace.

`--num_executions` repeats the supplied inputs; it does not implement
autoregressive generation. Event availability and device-level timing depend
on the linked backend and target driver.
