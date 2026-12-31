# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from executorch.extension.audio.export import backend_lint
from executorch.extension.audio.export.backend_lint import violations


class BackendLintTest(unittest.TestCase):
    def test_backend_decisions(self):
        source = """\
from executorch.backends.future import Kernel
if target.backend in ("xnnpack", "vulkan"):
    apply_kernel()
if target.runtime == "ptn":
    apply_kernel()
def wrap(module, *, native=False):
    return Wrapper(module, dense_xnnpack_convs=True)
"""
        for name in ("adapter", "model", "step", "methods", "transforms"):
            with self.subTest(name=name):
                errors = violations(Path(f"family/{name}.py"), source)
                self.assertEqual([1, 2, 4, 6, 7], sorted(errors))

    def test_forwarding_and_documentation(self):
        source = '''\
from . import rewrites

def prepare(modules, target):
    """Native and XNNPACK use different layouts."""
    # A backend can replace the module before capture.
    rewrites.rewrite_modules(modules, target)
    return spec.assets(target.runtime)
'''
        self.assertEqual({}, violations(Path("family/adapter.py"), source))

    def test_target_fields(self):
        source = 'a = target.backend == "native"\nb = target.runtime == "ptn"'
        for name, lines in (
            ("family/rewrites.py", [2]),
            ("family/package.py", [1]),
            ("family/lowering.py", []),
            ("family/adapter.py", [1, 2]),
            ("flow_lm/mimi_step.py", [1, 2]),
            ("tests/fixture.py", []),
        ):
            with self.subTest(name=name):
                self.assertEqual(lines, sorted(violations(Path(name), source)))

    def test_file_responsibilities(self):
        declaration = "Keep model loading and preparation out of declarations."
        for name, source, expected in (
            (
                "step",
                "def forward(self, x, target): return x",
                "Pass the target to rewrites from the adapter.",
            ),
            (
                "model",
                "from . import rewrites as changes",
                "Let the adapter call '.rewrites'.",
            ),
            (
                "methods",
                "from .lowering import configure_lowering",
                "Let the adapter call '.lowering.configure_lowering'.",
            ),
            (
                "package",
                "import executorch.extension.audio.export.family.rewrites",
                "Let the adapter call 'executorch.extension.audio.export.family.rewrites'.",
            ),
            (
                "package",
                "model.set_submodule('layer', replacement)",
                "Replace modules in rewrites.py.",
            ),
            ("spec", "from .adapter import Adapter", declaration),
            ("spec", "from ..flow_lm.flow_net import FlowNet", declaration),
            ("options", "from .mimi import MimiDecoder", declaration),
            (
                "spec",
                "selected = target.backend",
                "Declare supported backends and validate options without inspecting the target.",
            ),
            (
                "options",
                "from executorch.backends.future import Kernel",
                "Declare backend names without importing backend implementations.",
            ),
        ):
            with self.subTest(name=name, source=source):
                self.assertEqual(
                    {1: expected}, violations(Path(f"family/{name}.py"), source)
                )

    def test_lintrunner_continues_after_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "export"
            model = root / "family/components/model.py"
            model.parent.mkdir(parents=True)
            model.write_text("x = 1\ny = target.backend\n", encoding="utf-8")
            outside = Path(temp) / "outside.py"
            outside.write_text("x = target.backend\n", encoding="utf-8")
            broken = root / "broken.py"
            broken.write_text("if :\n", encoding="utf-8")
            missing = root / "missing.py"
            paths = Path(temp) / "paths"
            paths.write_text(
                f"{outside}\n{broken}\n{missing}\n{model}\n", encoding="utf-8"
            )

            with (
                patch.object(backend_lint, "__file__", str(root / "backend_lint.py")),
                patch("sys.argv", ["backend_lint.py", f"@{paths}"]),
                redirect_stdout(io.StringIO()) as output,
            ):
                backend_lint.main()

        syntax, unreadable, violation = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(str(broken), syntax["path"])
        self.assertEqual(1, syntax["line"])
        self.assertEqual("Python syntax error", syntax["name"])
        self.assertEqual(str(missing), unreadable["path"])
        self.assertEqual("Cannot read Python source", unreadable["name"])
        self.assertEqual(
            {
                "path": str(model),
                "line": 2,
                "code": "AUDIOBACKEND",
                "severity": "error",
                "name": "Backend decision in audio model code",
                "description": "Handle 'backend' in rewrites.py or lowering.py. "
                "See extension/audio/export/CONTRIBUTING.md.",
            },
            violation,
        )

    def test_model_sources(self):
        root = Path(__file__).parent
        paths = list(root.rglob("*.py"))
        self.assertTrue(any(p.name == "adapter.py" and p.parent != root for p in paths))
        for path in paths:
            relative = path.relative_to(root)
            with self.subTest(path=relative):
                self.assertEqual(
                    {}, violations(relative, path.read_text(encoding="utf-8"))
                )
