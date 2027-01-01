# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import re
import unittest
from pathlib import Path

from executorch.backends.vulkan.op_registry import (
    handles_own_prepacking,
    vulkan_supported_ops,
)


class TestPrepackRegistry(unittest.TestCase):
    def test_native_matches_delegate(self):
        expected = set()
        for op in vulkan_supported_ops:
            if handles_own_prepacking(op):
                name = op if isinstance(op, str) else op.name()
                expected.add(
                    name.replace("::", ".") + ("" if "." in name else ".default")
                )

        native = Path(__file__).resolve().parents[3]
        source = Path(
            os.environ.get(
                "ETVK_INSERT_PREPACK_SOURCE",
                native / "runtime/vulkan/passes/InsertPrepack.cpp",
            )
        ).read_text()
        table = source.split("kSelfPrepackingOps[] = {", 1)[1].split("};", 1)[0]
        self.assertEqual(set(re.findall(r'"([^"]+)"', table)), expected)


if __name__ == "__main__":
    unittest.main()
