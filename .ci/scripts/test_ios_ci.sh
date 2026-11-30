#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -e

APP_PATH="executorch-examples/mv3/apple/ExecuTorchDemo/ExecuTorchDemo"
MODEL_NAME="mv3"
SIMULATOR_NAME="executorch"

# If this is set, copy the build artifacts to this directory
ARTIFACTS_DIR_NAME="$1"

finish() {
  EXIT_STATUS=$?
  if xcrun simctl list | grep -q "$SIMULATOR_NAME"; then
    say "Deleting Simulator"
    xcrun simctl delete "$SIMULATOR_NAME"
  fi
  if [ $EXIT_STATUS -eq 0 ]; then
    say "SUCCEEDED"
  else
    say "FAILED"
  fi
  exit $EXIT_STATUS
}

trap finish EXIT

say() {
  echo -e "\033[1m\n\t** $1 **\n\033[0m"
}

say "Cloning the Demo App"

git config --global http.postBuffer 524288000
git clone --depth 1 https://github.com/meta-pytorch/executorch-examples.git

say "Installing CoreML Backend Requirements"

./backends/apple/coreml/scripts/install_requirements.sh

say "Exporting Models"

python3 -m examples.portable.scripts.export --model_name="$MODEL_NAME" --segment_alignment=0x4000
python3 -m examples.apple.coreml.scripts.export --model_name="$MODEL_NAME"
python3 -m examples.xnnpack.aot_compiler --model_name="$MODEL_NAME" --delegate

# No generic examples/ entry point takes a model name and lowers it to MLX, so do
# it here. Lowering is ahead of time and imports no mlx runtime package. Assert MLX
# claimed the graph before writing: the partitioner only warns when it delegates
# nothing, so without this a program with no MLX delegate would be staged.
python3 - "$MODEL_NAME" <<'PY'
import sys

import torch
from executorch.backends.mlx import MLXPartitioner
from executorch.examples.models import MODEL_NAME_TO_MODEL
from executorch.examples.models.model_factory import EagerModelFactory
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower

model_name = sys.argv[1]
model, example_inputs, _, _ = EagerModelFactory.create_model(
    *MODEL_NAME_TO_MODEL[model_name]
)
program = to_edge_transform_and_lower(
    torch.export.export(model.eval(), example_inputs),
    partitioner=[MLXPartitioner()],
    compile_config=EdgeCompileConfig(_skip_dim_order=True),
).to_executorch()

segments = sum(
    delegate.id == "MLXBackend"
    for plan in program.executorch_program.execution_plan
    for delegate in plan.delegates
)
if segments == 0:
    raise SystemExit(f"error: {model_name} produced no MLX delegate")

path = f"{model_name}_mlx.pte"
with open(path, "wb") as file:
    program.write_to_file(file)
print(f"{path}: {segments} MLX delegate segment(s)")
PY

mkdir -p "$APP_PATH/Resources/Models/MobileNet/"
mv $MODEL_NAME*.pte "$APP_PATH/Resources/Models/MobileNet/"

say "Downloading Labels"

curl --retry 3 --retry-all-errors https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt \
  -o "$APP_PATH/Resources/Models/MobileNet/imagenet_classes.txt"

say "Creating Simulator"

xcrun simctl create "$SIMULATOR_NAME" "iPhone 15"

say "Running Tests"

# Parallel testing runs on cloned simulators, which intermittently fail to
# launch the app on hosted runners.
#
# The app also intermittently crashes on launch before any test starts:
# xcodebuild relaunches the test bundle, every test then passes, but the run
# is still reported as TEST FAILED. Retry once only in that case, so test
# failures and crashes inside a test still fail CI.
TEST_LOG="$(mktemp)"

run_tests() {
  xcodebuild test \
    -project "$APP_PATH.xcodeproj" \
    -scheme MobileNetClassifierTest \
    -destination name="$SIMULATOR_NAME" \
    -parallel-testing-enabled NO 2>&1 | tee "$TEST_LOG"
  return "${PIPESTATUS[0]}"
}

crashed_on_launch_then_passed() {
  awk '
    /Test Case .* started\./ { exit 1 }
    /Restarting after unexpected exit, crash, or test timeout/ { crashed = 1; exit }
    END { exit !crashed }
  ' "$TEST_LOG" &&
    grep -E 'Executed [0-9]+ tests?, with' "$TEST_LOG" | tail -n 1 |
    grep -qE 'Executed [1-9][0-9]* tests?, with (.* and )?0 failures \(0 unexpected\)'
}

TEST_STATUS=0
run_tests || TEST_STATUS=$?
if [ "$TEST_STATUS" -ne 0 ]; then
  crashed_on_launch_then_passed || exit "$TEST_STATUS"
  say "App crashed on launch, retrying iOS tests once"
  run_tests
fi

# NB: https://docs.aws.amazon.com/devicefarm/latest/developerguide/test-types-ios-xctest-ui.html
say "Package The Test Suite"

DERIVED_DATA_PATH="$(pwd)/cmake-out/ios-demo-derived-data"
BUILD_DIR="${DERIVED_DATA_PATH}/Build/Products"
MODE="Debug"
PLATFORM="iphoneos"

xcodebuild build-for-testing \
  -project "$APP_PATH.xcodeproj" \
  -scheme MobileNetClassifierTest \
  -configuration "${MODE}" \
  -derivedDataPath "${DERIVED_DATA_PATH}" \
  -destination "generic/platform=iOS" \
  -allowProvisioningUpdates \
  DEVELOPMENT_TEAM=78E7V7QP35 \
  CODE_SIGN_STYLE=Manual \
  PROVISIONING_PROFILE_SPECIFIER=ExecuTorchDemo \
  CODE_SIGN_IDENTITY="iPhone Distribution" \
  CODE_SIGNING_REQUIRED=No \
  CODE_SIGNING_ALLOWED=No

# Prepare the demo app
pushd "${BUILD_DIR}/${MODE}-${PLATFORM}"

rm -rf Payload && mkdir Payload
MOCK_APP_NAME=ExecuTorchDemo

ls -lah
cp -r "${MOCK_APP_NAME}.app" Payload && zip -vr "${MOCK_APP_NAME}.ipa" Payload

popd

# Prepare the test suite
pushd "${BUILD_DIR}"

ls -lah
zip -vr "${MOCK_APP_NAME}.xctestrun.zip" *.xctestrun

popd

if [[ -n "${ARTIFACTS_DIR_NAME}" ]]; then
  mkdir -p "${ARTIFACTS_DIR_NAME}"
  # Prepare all the artifacts to upload
  cp "${BUILD_DIR}/${MODE}-${PLATFORM}/${MOCK_APP_NAME}.ipa" "${ARTIFACTS_DIR_NAME}/"
  cp "${BUILD_DIR}/${MOCK_APP_NAME}.xctestrun.zip" "${ARTIFACTS_DIR_NAME}/"

  ls -lah "${ARTIFACTS_DIR_NAME}/"
fi
