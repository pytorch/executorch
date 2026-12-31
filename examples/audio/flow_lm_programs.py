# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Optional, Sequence

import torch


class ExecuTorchPrograms:
    def __init__(self, model_path: str, data_path: Optional[str] = None):
        # Register llama::sdpa_with_kv_cache.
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
