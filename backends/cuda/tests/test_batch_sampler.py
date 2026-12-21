# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import tempfile
import unittest
from pathlib import Path

import torch
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.exir import (
    EdgeCompileConfig,
    ExecutorchBackendConfig,
    to_edge_transform_and_lower,
)
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.passes.propagate_device_pass import PropagateDeviceConfig
from executorch.extension.llm.batching.sampler import (
    _argmax_tile,
    BatchArgmax,
    BatchSampler,
    sample_rows,
)


def export_sampler(directory: Path, vocab: int, method: str = "sample", rows: int = 2):
    """Exports ``method`` (``sample`` or ``sample_argmax``), traced at ``rows``."""
    dim = torch.export.Dim("rows", min=1, max=64)
    if method == "sample":
        module = BatchSampler()
        inputs = (
            torch.zeros(rows, vocab),
            torch.zeros(rows, 4),
            torch.zeros(rows, 2, dtype=torch.long),
        )
    else:
        module = BatchArgmax()
        inputs = (torch.zeros(rows, vocab),)
    program = torch.export.export(
        module,
        inputs,
        dynamic_shapes=tuple({0: dim} for _ in inputs),
        strict=True,
    )
    specs = [CudaBackend.generate_method_name_compile_spec(method)]
    edge = to_edge_transform_and_lower(
        {method: program},
        partitioner={method: [CudaPartitioner(specs)]},
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, _skip_dim_order=True
        ),
    )
    result = edge.to_executorch(
        config=ExecutorchBackendConfig(
            extract_delegate_segments=True,
            do_quant_fusion_and_const_prop=True,
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
            propagate_device_config={
                method: PropagateDeviceConfig(skip_h2d_for_method_inputs=True)
            },
        )
    )
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "model.pte").open("wb") as output:
        result.write_to_file(output)
    return directory / "model.pte"


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
@unittest.skipIf(
    torch.version.hip is not None,
    "loads through the Python runtime, which the ROCm build does not include",
)
class CudaBatchSamplerTest(unittest.TestCase):
    def test_dynamic_rows_with_masked_reduction_lanes(self):
        from executorch.runtime import Runtime

        # A vocabulary spanning several reduction tiles exposes padding lanes.
        vocab = 202048
        with tempfile.TemporaryDirectory() as temporary:
            path = export_sampler(Path(temporary), vocab)
            method = Runtime.get().load_program(path).load_method("sample")
            for count in (1, 3, 4, 5, 64):
                with self.subTest(rows=count):
                    logits = torch.full((count, vocab), -20.0)
                    logits[:, :8] = torch.arange(8).float() / 2
                    settings = [(0.0, 1.0, 0.0, 0.0), (0.7, 0.8, 4.0, 0.37)]
                    params = torch.tensor([settings[i % 2] for i in range(count)])
                    if count == 1:
                        params[0] = torch.tensor(settings[1])
                    expected = []
                    for temperature, _, top_k, coin in params.tolist():
                        if temperature == 0:
                            expected.append(7)
                            continue
                        order = list(range(7, 7 - int(top_k), -1))
                        mass = [math.exp((i / 2 - 3.5) / temperature) for i in order]
                        threshold = coin * sum(mass)
                        cumulative = 0.0
                        for token, probability in zip(order, mass):
                            cumulative += probability
                            if cumulative > threshold:
                                expected.append(token)
                                break
                    keys = torch.zeros(count, 2, dtype=torch.long)
                    actual = method.execute(
                        [logits.cuda(), params.cuda(), keys.cuda()]
                    )[0]
                    self.assertEqual(actual.cpu().tolist(), expected)

    def test_untruncated_rows_match_eager_and_mixed_steps_keep_top_k(self):
        from executorch.runtime import Runtime

        vocab = 202048
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as temporary:
            path = export_sampler(Path(temporary), vocab)
            method = Runtime.get().load_program(path).load_method("sample")
            untruncated = [(1.0, 1.0, 0.0), (0.6, 0.0, -1.0), (1.4, 1.0, vocab)]
            mixed = untruncated + [(0.7, 0.8, 4.0), (0.0, 0.5, 2.0)]
            for settings in (untruncated, mixed):
                for count in (1, 5, 64):
                    with self.subTest(rows=count, mixed=settings is mixed):
                        logits = torch.randn(count, vocab) * 3
                        # A top-k row keeps one of tokens 0..3.
                        logits[:, :4] += 40
                        rows = [settings[i % len(settings)] for i in range(count)]
                        params = torch.tensor([row + (0.37,) for row in rows])
                        keys = torch.stack(
                            [torch.arange(count) * 1000003, torch.arange(count) + 9],
                            dim=1,
                        )
                        inputs = [logits.cuda(), params.cuda(), keys.cuda()]
                        self.assertEqual(
                            method.execute(inputs)[0].cpu().tolist(),
                            sample_rows(*inputs).cpu().tolist(),
                        )

    def test_argmax_traced_at_decode_width_matches_torch_at_every_row_count(self):
        from executorch.runtime import Runtime

        vocab = 202048
        tile = _argmax_tile(vocab)
        torch.manual_seed(0)
        logits = torch.randn(64, vocab) * 4
        logits[0, [3, 5]] = 50.0
        logits[1, [tile + 1, 2 * tile + 1, vocab - 1]] = 50.0
        logits[2] = 0.0
        logits[3] = float("-inf")
        logits[4, [tile, vocab - 1]] = float("inf")
        logits[5, [vocab - 1, tile + 2]] = float("nan")
        logits[6, vocab - 1] = 50.0
        logits[7, [1, tile + 3]] = float("inf")
        logits[7, 2 * tile] = float("nan")
        logits[8, [tile + 1, tile + 4]] = torch.tensor([float("inf"), float("nan")])
        with tempfile.TemporaryDirectory() as temporary:
            path = export_sampler(Path(temporary), vocab, "sample_argmax")
            method = Runtime.get().load_program(path).load_method("sample_argmax")
            cases = [logits[i : i + 1] for i in range(9)] + [
                logits[:2],
                logits[:9],
                logits,
            ]
            for rows in cases:
                with self.subTest(rows=rows.shape[0]):
                    actual = method.execute([rows.cuda()])[0]
                    self.assertEqual(
                        actual.cpu().tolist(), torch.argmax(rows, dim=-1).tolist()
                    )
