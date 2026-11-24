# Run pytest through the Zephyr BundleIO sample

Use `--zephyr-bundleio=BOARD` with a supported backend test or flow to run it
through the [BundleIO sample](../../zephyr/samples/bundleio/README.md).
`BOARD` can be a full Zephyr board target or an unambiguous short name from
the sample's [board profiles](../../zephyr/samples/bundleio/boards.yaml).
The flow suite only selects flows that support BundleIO on the chosen board.
Without the flag, tests use their usual runner.

## Setup

Use an editable ExecuTorch install for the checkout you want to test
(`./install_executorch.sh --editable`). Run pytest from that checkout's root.
Follow the [Zephyr development guide](../../zephyr/DEVELOPMENT.md) to
create or reuse a workspace. For physical hardware, follow the sample's
[board preparation](../../zephyr/samples/bundleio/README.md#board-preparation).

Each session selects one board and runs one test at a time. Hardware can be
reset or flashed during the run, so reserve the board for that session. Omit
`-n`, or use `-n 0` if your pytest defaults enable xdist. BundleIO rejects
parallel pytest workers.

## Firmware and captures

The first test that executes on the target builds the sample with west.
The default build cache is `out/zephyr/builds/bundleio/BOARD/TARGET`.
A pytest session builds each firmware variant once. On hardware, it invokes
`west flash` on first use and when switching firmware variants. Each test
transfers its own BPTE separately, so tests using the same variant can reuse
the flashed firmware.

Collection and compile-only tests do not build or flash. Firmware preparation
has its own timeout, so the test retains its execution budget. Tests bundle
their actual inputs and read the output tensors back from the target. Pytest
compares those tensors on the host using the usual Python references and
tolerances. The sample can capture ETDump separately for profiling.

Use `--zephyr-build-root=DIR` to override the build cache and
`--zephyr-output=DIR` to keep captures in a chosen directory. Pytest reports
both paths. Build and flash logs are under the build root's `logs/`
directory. Captures include the test name, BPTE, runtime log, and output
tensors.
