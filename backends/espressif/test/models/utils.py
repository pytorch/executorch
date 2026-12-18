# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from collections import Counter
from importlib.metadata import version

from executorch.backends.espressif.lowering import get_operator_library_report
from executorch.backends.espressif.test.tester import EspTester
from executorch.exir._serialize._program import deserialize_pte_binary
from executorch.exir.dialects.edge._ops import EdgeOpOverload


# TorchAO 0.18 leaves batch norm unfused after decomposition to aten.convolution.
TORCHAO_018 = version("torchao").partition("+")[0] == "0.18.0"


def check_model_coverage(
    tester: EspTester,
    model_name: str,
    expected_ops: dict[EdgeOpOverload, int],
) -> None:
    edge = tester.get_artifact()
    report = get_operator_library_report(edge)
    counts = {
        group: Counter(op["target"] for op in report[group])
        for group in ("cpu_ops", "quantization_ops", "layout_ops")
    }
    esp_ops = Counter(
        node.target.name()
        for node in edge.exported_program().graph.nodes
        if node.op == "call_function"
        and isinstance(node.target, EdgeOpOverload)
        and node.target.namespace == "esp_nn"
    )
    actual_ops = esp_ops.copy()
    for group in counts.values():
        actual_ops.update(group)
    assert actual_ops == Counter(
        {op.name(): count for op, count in expected_ops.items()}
    )

    tester.to_executorch().serialize()
    program = deserialize_pte_binary(tester.get_artifact()).program
    for plan in program.execution_plan:
        assert not plan.delegates
        assert all(not op.name.startswith("fused_quant::") for op in plan.operators)
    print(json.dumps({"model": model_name, "esp_nn_ops": esp_ops, **counts}, indent=2))
