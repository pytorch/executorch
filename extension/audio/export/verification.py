# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Record eager test vectors and index Bundled PTE cases in replay order."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import torch
from executorch.devtools.bundled_program.config import MethodTestCase, MethodTestSuite
from executorch.devtools.bundled_program.core import BundledProgram
from executorch.devtools.bundled_program.serialize import (
    serialize_from_bundled_program_to_flatbuffer,
)
from executorch.exir.native import Call, Sample, SampleSet
from torch.utils._pytree import tree_leaves, tree_map_only

from .adapter import AudioExportBundle


@torch.no_grad()
def record_test_vectors(bundle: AudioExportBundle) -> SampleSet:
    """Record one fresh sequence per method, including calls that consume prior outputs."""
    sequences = []
    for name, method in bundle.methods.items():
        original = method.module
        module = deepcopy(original, {id(p): p for p in original.parameters()})
        calls = []
        inputs = method.example_inputs
        outputs = []
        for step in (inputs, *method.follow_up_calls):
            inputs = step(inputs, outputs) if callable(step) else step
            recorded_inputs = _snapshot(list(inputs))
            args = tuple(t.clone() for t in inputs)
            outputs = tree_leaves(module(*args))
            # Snapshot before a later call can overwrite an aliased input or buffer.
            calls.append(Call(name, recorded_inputs, _snapshot(outputs)))
        sequences.append(Sample(calls))
        del module
    return SampleSet(sequences, description=f"{bundle.name} export examples")


def _snapshot(values):
    return tree_map_only(
        torch.Tensor, lambda t: t.detach().to("cpu", copy=True), values
    )


def write_bundled_test_vectors(
    program: Path, destination: Path, sets: dict[str, SampleSet]
) -> dict:
    """Bundle the published PTE bytes and map ordered calls to method-local case indices."""
    cases: dict[str, list[MethodTestCase]] = defaultdict(list)
    replay = {}
    for name, vectors in sets.items():
        sequences = []
        for sample in vectors.samples:
            sequence = []
            for call in sample.calls:
                if call.intermediates:
                    raise ValueError(
                        "Bundled PTE supports method inputs and outputs only"
                    )
                method_cases = cases[call.method]
                entry = {"method": call.method, "case": len(method_cases)}
                tolerance = call.tol or sample.tol or vectors.tol
                if tolerance is not None:
                    entry["atol"], entry["rtol"] = tolerance
                sequence.append(entry)
                # The FlatBuffer serializer reads tensor storage on the host.
                inputs, expected = tree_map_only(
                    torch.Tensor,
                    lambda t: t.detach().cpu(),
                    (call.inputs, call.outputs),
                )
                method_cases.append(MethodTestCase(inputs, expected))
            sequences.append(sequence)
        replay[name] = {"sequences": sequences}
        if vectors.description is not None:
            replay[name]["description"] = vectors.description
        if vectors.source is not None:
            replay[name]["source"] = vectors.source
    suites = [MethodTestSuite(method, tests) for method, tests in cases.items()]
    bundled = BundledProgram(
        executorch_program=None, pte_file_path=str(program), method_test_suites=suites
    )
    destination.write_bytes(serialize_from_bundled_program_to_flatbuffer(bundled))
    return replay
