# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

from executorch.backends.qualcomm.serialization.qc_schema import (
    _soc_info_table,
    LpaiHardwareVersion,
    QcomChipset,
    QnnExecuTorchLpaiTargetEnv,
)
from executorch.backends.qualcomm.serialization.qc_schema_serialize import (
    flatbuffer_to_option,
)
from executorch.backends.qualcomm.utils.utils import (
    generate_lpai_compiler_spec,
    generate_qnn_executorch_compiler_spec,
    get_soc_to_lpai_hw_ver_map,
)


class TestLpaiSoc(unittest.TestCase):
    def test_lpai_socs_agree_with_soc_info_table(self):
        for name, hw_ver in get_soc_to_lpai_hw_ver_map().items():
            with self.subTest(soc=name):
                lpai_info = _soc_info_table[QcomChipset[name]].lpai_info
                self.assertIsNotNone(lpai_info)
                self.assertEqual(lpai_info.lpai_hardware_version, hw_ver)

    def test_aspen_is_lpai_v6(self):
        self.assertEqual(get_soc_to_lpai_hw_ver_map()["SW6100"], LpaiHardwareVersion.V6)
        compile_specs = generate_qnn_executorch_compiler_spec(
            soc_model=QcomChipset.SW6100,
            backend_options=generate_lpai_compiler_spec(
                target_env=QnnExecuTorchLpaiTargetEnv.kAdsp
            ),
        )
        options = flatbuffer_to_option(compile_specs[0].value)
        self.assertEqual(options.soc_info.soc_model, QcomChipset.SW6100)
        self.assertEqual(
            options.soc_info.lpai_info.lpai_hardware_version, LpaiHardwareVersion.V6
        )


if __name__ == "__main__":
    unittest.main()
