# mypy: disable-error-code=import-not-found

import weakref
from unittest import mock

import torch
from executorch.backends.openvino import preprocess
from executorch.backends.openvino.tests.ops.base_openvino_op_test import (
    BaseOpenvinoOpTest,
)
from executorch.exir import to_edge
from executorch.exir.backend.backend_details import CompileSpec
from openvino import compile_model  # type: ignore[import-untyped]
from torch.export import export


class Add(torch.nn.Module):
    def forward(self, x):
        return x + 1


class TestExportMemory(BaseOpenvinoOpTest):

    def test_compiled_model_is_freed_before_the_blob_is_copied(self):
        compiled_models = []
        alive_at_copy = []

        def tracked_compile_model(*args, **kwargs):
            compiled = compile_model(*args, **kwargs)
            compiled_models.append(weakref.ref(compiled))
            return compiled

        class Header(bytes):
            # Adding the header copies the blob, which is about as big as the
            # compiled model, so the compiled model has to be freed by then.
            def __add__(self, blob):
                alive_at_copy.extend(ref() is not None for ref in compiled_models)
                return bytes(self) + blob

        program = to_edge(export(Add(), (torch.randn(2, 3),))).exported_program()
        with (
            mock.patch.object(preprocess, "compile_model", tracked_compile_model),
            mock.patch.object(preprocess, "_HEADER", Header(preprocess._HEADER)),
        ):
            preprocess.OpenvinoBackend.preprocess(
                program, [CompileSpec("device", self.device.encode())]
            )
        self.assertEqual(alive_at_copy, [False])
