# Run pytest through the Zephyr BundleIO sample

Use `--zephyr-bundleio=BOARD` with a supported backend test or flow to run it
through the [BundleIO sample](../../zephyr/samples/bundleio/README.md).
`BOARD` can be a full Zephyr board target or an unambiguous short name from
the sample's [board profiles](../../zephyr/samples/bundleio/boards.yaml).
Backend tests skip execution when the board lacks the requested target or
MAC count. The flow suite selects only supported flows.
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

## Ethos-U

Use Corstone-300 FVP for a simulator smoke test:

```sh
python -m pytest \
  'backends/arm/test/ops/test_add.py::test_add_tensor_u55_INT[1d_ones]' \
  --zephyr-bundleio=mps3/corstone300/fvp -v
```

Run operator tests and shared operator and model flows on a connected
Ensemble E8 DevKit:

```sh
python -m pytest backends/arm/test/ops -k u55 \
  --zephyr-bundleio=ensemble_e8_dk -n 0 -v
python -m pytest backends/test/suite/operators backends/test/suite/models \
  -m flow_arm_ethos_u55 --zephyr-bundleio=ensemble_e8_dk -n 0 -v
```

For U85, select `u85` or `flow_arm_ethos_u85`. Use
`--zephyr-bundleio=mps4/corstone320/fvp` to simulate U85.
The compile spec selects the NPU.
The board profile supplies the default MAC count. An explicitly requested
incompatible target is rejected before firmware execution. The strict
Ethos-U `use_portable_ops=False` check still rejects CPU fallback operators
unavailable in the minimal runner.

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

## Cortex-M55

Use Corstone-300 FVP for a simulator smoke test:

```sh
python -m pytest \
  'backends/cortex_m/test/ops/test_add.py::test_implementation_add[cortex-m55-broadcast_1]' \
  --zephyr-bundleio=mps3/corstone300/fvp -v
```

Run the implementation tests and shared operator and model flows on a
connected Ensemble E8 DevKit:

```sh
python -m pytest backends/cortex_m/test -k implementation \
  --zephyr-bundleio=ensemble_e8_dk -n 0 -v
python -m pytest backends/test/suite/operators backends/test/suite/models \
  -m flow_cortex_m --zephyr-bundleio=ensemble_e8_dk -n 0 -v
```

Add `--junitxml=out/zephyr/cortex-m-results.xml` to save a test report.

Dialect tests still run in Python. Implementation tests and flows use the
Cortex-M55 firmware with CMSIS-NN and portable kernels. Models must fit the
board's model and activation memory.

### CMSIS-NN version

Use an ExecuTorch Python build with `EXECUTORCH_BUILD_CMSIS_NN_PYBINDS=ON`.
To check the active binding before exporting a model with packed weights:

```sh
python -c 'from executorch.backends.cortex_m.library import cmsis_nn; print(cmsis_nn.is_aot_enabled())'
```

If the binding lacks `aot_enabled`, rebuild it from the matching checkout
or prepend the directory containing a matching standalone extension to
`PYTHONPATH`.

The Cortex-M55 sample uses ExecuTorch's pinned CMSIS-NN revision, which CMake
may download on the first build. To try the workspace's version with a direct
`west build`, append a fragment setting `CONFIG_EXECUTORCH_USE_PINNED_CMSIS_NN=n`
after `cortex-m55.conf` in `EXTRA_CONF_FILE` and use a fresh build directory.
If that version lacks packed convolution support, build the host bindings
with `-DARM_NN_ENABLE_AOT=OFF` to export unpacked weights.
