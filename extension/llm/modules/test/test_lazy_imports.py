# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import subprocess
import sys
import textwrap
import unittest
from importlib.util import find_spec
from unittest.mock import patch


def _run_in_fresh_process(script: str) -> None:
    subprocess.run([sys.executable, "-c", textwrap.dedent(script)], check=True)


class TestLazyImports(unittest.TestCase):
    def test_leaf_imports_do_not_load_torchtune(self):
        _run_in_fresh_process(
            """
            import sys
            import executorch.extension.llm.modules as modules
            import executorch.extension.llm.modules.rope
            import executorch.extension.llm.modules.turboquant

            submodules = {"_position_embeddings", "attention", "kv_cache"}
            expected = {"__path__", "rope", "turboquant", *submodules, *modules.__all__}
            assert expected <= set(dir(modules))
            for name in submodules:
                assert f"{modules.__name__}.{name}" not in sys.modules
            assert "torchtune" not in sys.modules
            """
        )

    @unittest.skipUnless(
        find_spec("torchtune"), "attention and kv_cache require torchtune"
    )
    def test_submodules_and_reexports(self):
        _run_in_fresh_process(
            """
            from importlib import import_module
            import executorch.extension.llm.modules as modules

            for name in ("kv_cache", "attention", "_position_embeddings"):
                submodule = getattr(modules, name)
                assert submodule is import_module(f"{modules.__name__}.{name}")
            for name in modules.__all__:
                obj = getattr(modules, name)
                assert obj is getattr(import_module(obj.__module__), name)
            """
        )

    def test_from_import_preserves_dependency_error(self):
        from executorch.extension.llm import modules

        error = AttributeError("missing dependency attribute")
        with patch.object(importlib, "import_module", side_effect=error):
            with self.assertRaises(ImportError) as caught:
                from executorch.extension.llm.modules import KVCache  # noqa: F401

        self.assertIs(caught.exception.__cause__, error)
        self.assertFalse(hasattr(modules, "KVCach"))
