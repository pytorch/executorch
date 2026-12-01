#!/bin/bash
# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -ue

OUT_DIR=$(pwd)

pushd "$(dirname "$0")/../../../../.."

./install_executorch.sh
./devtools/install_requirements.sh

pip install -r backends/nxp/requirements-eiq.txt

# A non-editable install does not ship the trained CifarNet weights.
CIFAR_PKG_DIR=$(python3 -c "import os, executorch.examples.nxp.experimental.cifar_net.cifar_net as m; print(os.path.dirname(m.__file__))")
cp examples/nxp/experimental/cifar_net/cifar_net.pth "${CIFAR_PKG_DIR}/"

python3 -m examples.nxp.aot_neutron_compile -m cifar10 -d -q --use_channels_last_dim_order --remove-quant-io-ops --use_sequencer
mv cifar10_nxp_delegate.pte model.pte
MODEL_PTE=$(pwd)/model.pte

popd

# The HiFi4 image is not linked with a model section, so no placement attribute.
cat > "${OUT_DIR}/model_pte.h" <<'HDR'
#define __PLACEMENT

#ifdef __arm__
#include <cmsis_compiler.h>
#else
#define __ALIGNED(x) __attribute__((aligned(x)))
#endif

static const uint8_t model_pte[] __ALIGNED(64) __PLACEMENT = {
HDR

xxd -i "${MODEL_PTE}" | grep -v unsigned >> "${OUT_DIR}/model_pte.h"
