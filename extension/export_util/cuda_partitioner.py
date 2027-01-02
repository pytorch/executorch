# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional


def get_cuda_partitioner(
    method_name: str,
    *,
    max_autotune: Optional[bool] = None,
    autotune_at_compile_time: Optional[bool] = None,
    cuda_graph_autotune_timing: Optional[bool] = None,
):
    from executorch.backends.cuda.cuda_backend import (
        CUDA_GRAPH_AUTOTUNE_TIMING_COMPILE_SPEC,
        CudaBackend,
    )
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir.backend.compile_spec_schema import CompileSpec

    specs = [CudaBackend.generate_method_name_compile_spec(method_name)]
    for key, enabled in (
        ("max_autotune", max_autotune),
        ("autotune_at_compile_time", autotune_at_compile_time),
        (CUDA_GRAPH_AUTOTUNE_TIMING_COMPILE_SPEC, cuda_graph_autotune_timing),
    ):
        if enabled is not None:
            specs.append(CompileSpec(key, b"ON" if enabled else b"OFF"))
    return CudaPartitioner(specs)
