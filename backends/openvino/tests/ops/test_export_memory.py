# mypy: disable-error-code=import-not-found

import contextlib
import sys
import weakref
from unittest import mock

import torch
from executorch.backends.openvino.tests.ops.base_openvino_op_test import (
    BaseOpenvinoOpTest,
)
from executorch.exir.backend.backend_details import BackendDetails
from openvino import compile_model  # type: ignore[import-untyped]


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

        with contextlib.ExitStack() as stack:
            # Under pytest the backend can be registered from two module paths.
            for cls in BackendDetails.__subclasses__():
                if cls.__name__ == "OpenvinoBackend":
                    module = sys.modules[cls.__module__]
                    stack.enter_context(
                        mock.patch.object(
                            module, "compile_model", tracked_compile_model
                        )
                    )
                    stack.enter_context(
                        mock.patch.object(module, "_HEADER", Header(module._HEADER))
                    )
            self.execute_layer_test(Add(), (torch.randn(2, 3),))
        self.assertEqual(alive_at_copy, [False])
