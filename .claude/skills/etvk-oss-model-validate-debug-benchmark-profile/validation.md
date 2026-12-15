# Model Validation

Model correctness checking has two paths. A `.bpte` file — an exported model
with bundled test cases (input and reference output tensor data computed at
export time) — is one option, not a requirement. The alternative is to run the
model alongside a reference model on a real input and compare outputs with
domain-specific metrics (e.g. cosine similarity, IoU). Prefer the real-input
path for quantized models, where straightforward numerical comparison is less
informative, or whenever no bundled test cases exist.

Build `executor_runner` as described in the skill's [SKILL.md](SKILL.md#runner).
On a Linux host without a GPU, Vulkan runs on SwiftShader
(`.ci/scripts/setup-vulkan-linux-deps.sh` installs it); SwiftShader results are
valid for correctness only.

## Bundled (`.bpte`) path

A `.bpte` file is a bundled program: a standard exported `.pte` model packaged
together with one or more test cases, where each test case holds an input
tensor plus the expected output tensor computed at export time. Export one with
`python -m examples.vulkan.export -m <model> -b` (see
[exporting.md](exporting.md)).

`executor_runner` built with `-DEXECUTORCH_ENABLE_BUNDLE_IO=ON` detects a
bundled program, runs the first bundled test case, and compares outputs with
the reference. It exits 0 and logs `Test_result: PASS` on a match, and exits 1
on a mismatch:

```shell
./cmake-out/executor_runner --model_path=${BPTE_PATH} \
  --bundleio_rtol=0.01 --bundleio_atol=0.01
```

On Android, stage the runner and model as in [SKILL.md](SKILL.md#runner), then:

```shell
adb -s $SERIAL shell "cd $DEVICE_DIR && LD_LIBRARY_PATH=$DEVICE_DIR \
  ./executor_runner --model_path=$DEVICE_DIR/$(basename ${BPTE_PATH})"
```

## Real-input comparison path

Run the Vulkan model and a reference (for example an XNNPACK export of the same
model, or eager PyTorch) on the same inputs, then compare outputs with metrics
suited to the model (cosine similarity, IoU, top-k overlap).

`executor_runner` reads raw input tensors with `--inputs` (comma-separated
files, one per input, raw little-endian data at the method's input dtype and
upper-bound shape) and writes each tensor output `i` to
`<output_file>-<i>.bin`:

```shell
./cmake-out/executor_runner --model_path=${MODEL_PATH} \
  --inputs=input_0.bin --output_file=vulkan_out --print_output=none
./cmake-out/executor_runner --model_path=${REF_MODEL_PATH} \
  --inputs=input_0.bin --output_file=ref_out --print_output=none
```

Then load the matching output files (`vulkan_out-0.bin`, `ref_out-0.bin`, ...)
in Python (`numpy.fromfile` with the output dtype
and shape) and compute the metrics. For dynamic-shape models, pass
`--input_shapes` to run below the upper bound.
