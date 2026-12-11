# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""ExecuTorch bindings shared by the FlowLM example runners."""

from typing import List, Optional, Sequence

import torch


class ExecuTorchPrograms:
    """Methods of an exported FlowLM .pte, run with the ExecuTorch pybindings."""

    def __init__(self, model_path: str, data_path: Optional[str] = None):
        # Kernels for llama::sdpa_with_kv_cache (CPU backends) and quantized ops.
        import executorch.extension.llm.custom_ops.custom_ops  # noqa: F401
        from executorch.extension.pybindings.portable_lib import _load_for_executorch

        try:
            import executorch.kernels.quantized  # noqa: F401
        except ImportError:
            pass
        self.module = _load_for_executorch(model_path, data_path=data_path)

    def __call__(self, method: str, inputs: Sequence[torch.Tensor]) -> List:
        return list(self.module.run_method(method, [x.contiguous() for x in inputs]))

    def constant(self, name: str):
        return self.module.run_method(name, [])[0]

    def mimi_zero_state(self) -> List[torch.Tensor]:
        meta = self.module.method_meta("mimi_decode")
        return [
            torch.zeros(tuple(meta.input_tensor_meta(i).sizes()))
            for i in range(1, meta.num_inputs())
        ]
