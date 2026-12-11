import importlib.util
import subprocess
import sys
import unittest


class TestNncfImport(unittest.TestCase):
    def test_partitioner_imports_without_nncf(self):
        # nncf is only needed to quantize, so importing the partitioner must
        # work without it.
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.modules['nncf'] = None; "
                "from executorch.backends.openvino.partitioner import OpenvinoPartitioner",
            ],
            check=True,
        )

    @unittest.skipIf(importlib.util.find_spec("nncf") is None, "nncf is not installed")
    def test_quantizer_is_importable_from_the_package(self):
        from executorch.backends.openvino import OpenVINOQuantizer
        from executorch.backends.openvino.quantizer.quantizer import (
            OpenVINOQuantizer as Direct,
        )

        self.assertIs(OpenVINOQuantizer, Direct)
