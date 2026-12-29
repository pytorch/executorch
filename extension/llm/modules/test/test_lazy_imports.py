# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import sys
import textwrap
import unittest
from importlib.util import find_spec
from types import ModuleType
from unittest.mock import patch


class TestLazyImports(unittest.TestCase):
    def _run_in_fresh_process(self, script: str) -> None:
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_leaf_imports_work_without_torchtune(self):
        self._run_in_fresh_process(
            """
            import logging
            import sys
            sys.modules["torchtune"] = None
            root = logging.getLogger()
            root.handlers.clear()
            initial_level = root.level

            import executorch.extension.llm.modules as modules
            from executorch.extension.llm.modules import rope
            from executorch.extension.llm.modules.turboquant import TurboQuantKVCache

            submodules = {"_position_embeddings", "attention", "kv_cache"}
            expected = {"__path__", "rope", "turboquant", *submodules, *modules.__all__}
            missing = expected.difference(dir(modules))
            assert not missing, f"Missing from dir(modules): {missing}"
            for name in submodules:
                qualified_name = f"{modules.__name__}.{name}"
                assert qualified_name not in sys.modules, f"Loaded {qualified_name} eagerly"

            import executorch.extension.llm.modules._position_embeddings
            assert not root.handlers, f"Installed root handlers: {root.handlers}"
            assert root.level == initial_level, f"Changed root log level to {root.level}"
            """
        )

    @unittest.skipUnless(find_spec("torchtune"), "torchtune is not installed")
    def test_leaf_imports_do_not_load_installed_torchtune(self):
        self._run_in_fresh_process(
            """
            import sys
            from executorch.extension.llm.modules import rope
            from executorch.extension.llm.modules.turboquant import TurboQuantKVCache

            assert "torchtune" not in sys.modules, "Loaded torchtune eagerly"
            """
        )

    @unittest.skipUnless(
        find_spec("torchtune"), "attention and kv_cache require torchtune"
    )
    def test_submodules_and_reexports(self):
        self._run_in_fresh_process(
            """
            from importlib import import_module
            import executorch.extension.llm.modules as modules

            exports = {
                "kv_cache": ("KVCache",),
                "attention": ("MultiHeadAttention", "replace_mha_with_inference_mha"),
                "_position_embeddings": (
                    "TilePositionalEmbedding",
                    "TiledTokenPositionalEmbedding",
                    "replace_tile_positional_embedding",
                    "replace_tiled_token_positional_embedding",
                ),
            }
            expected = set().union(*exports.values())
            assert set(modules.__all__) == expected, modules.__all__
            for owner, names in exports.items():
                submodule = getattr(modules, owner)
                assert submodule is import_module(f"{modules.__name__}.{owner}"), owner
                for name in names:
                    actual = getattr(modules, name)
                    assert actual is getattr(submodule, name), f"{name} should come from {owner}"
            """
        )

    def test_from_import_chains_missing_export_attribute_error(self):
        from executorch.extension.llm import modules

        owner = f"{modules.__name__}.kv_cache"
        with patch.dict(sys.modules, {owner: ModuleType(owner)}):
            with self.assertRaises(ImportError) as caught:
                from executorch.extension.llm.modules import KVCache  # noqa: F401

        self.assertIn(owner, str(caught.exception))
        self.assertIn("KVCache", str(caught.exception))
        self.assertIsInstance(caught.exception.__cause__, AttributeError)

    def test_unknown_attribute(self):
        from executorch.extension.llm import modules

        self.assertFalse(hasattr(modules, "KVCach"))
