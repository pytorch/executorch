# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lowering of mlx::packed_8da4w_linear_helion over stand-in kernels: no Helion
or GPU needed. The kernels' numerics are checked where they are generated."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from executorch.backends.mlx import MLXPartitioner
from executorch.backends.mlx.custom_kernel_ops import packed_int4_linear_helion as h
from executorch.backends.mlx.custom_kernel_ops.packed_int4_linear import (
    packed_8da4w_linear,
)
from executorch.backends.mlx.test.test_utils import (
    get_mlx_node_counts,
    inspect_pte_file,
)
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from torch import nn

N, K, GROUP = 64, 512, 256


def _launch(name, inputs, outputs):
    """A stand-in launch: ``inputs`` (name, source), ``outputs`` (name, shape,
    dtype)."""
    return {
        "name": name,
        "source": "",
        "header": "",
        "input_names": [n for n, _ in inputs],
        "inputs_from": [s for _, s in inputs],
        "output_names": [n for n, _, _ in outputs],
        "output_shapes": [s for _, s, _ in outputs],
        "output_dtypes": [d for _, _, d in outputs],
        "threadgroup": [32, 1, 1],
        "grid": [512, 1, 1],
    }


def _kernel(name, rows):
    """A stand-in one-launch pipeline on the operator's activation codes."""
    inputs = [
        ("w", "codes"),
        ("scale", "scale"),
        ("xq", "xq"),
        ("offset", "offset"),
        ("s", "s"),
    ]
    return {
        "rows": rows,
        "launches": [_launch(name, inputs, [("out", [rows, N], "bfloat16")])],
        "output": [0, "out"],
    }


EXACT = [_kernel("exact1", 1), _kernel("exact16", 16)]
KERNELS = {f"{N},{K},{GROUP}": {"exact": EXACT, "nax": True}}
KERNEL_NAMES = {"exact1", "exact16"}


#: A two-launch pipeline at 2 rows: a quantizer, then a kernel reading its
#: codes and scales, the weight codes and the group-major coefficients.
PIPELINE2 = {
    "rows": 2,
    "launches": [
        _launch(
            "pipe2_l0",
            [("x", "x")],
            [("xq", [2, K], "int8"), ("sx", [2], "float16")],
        ),
        _launch(
            "pipe2_l1",
            [
                ("xq", "launch0.xq"),
                ("w", "codes"),
                ("sc", "scale"),
                ("off", "offset"),
                ("s", "launch0.sx"),
            ],
            [("out", [2, N], "bfloat16")],
        ),
    ],
    "output": [1, "out"],
}
PIPELINE_NAMES = {"pipe2_l0", "pipe2_l1"}


class Linear(nn.Module):
    def __init__(self, n=N, k=K):
        super().__init__()
        # The same weights for every instance of a shape: the operator's
        # lowering depends on their range.
        g = torch.Generator().manual_seed(0)
        self.register_buffer(
            "codes", torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=g)
        )
        self.register_buffer("scale", torch.rand(n, k // GROUP, generator=g).half())
        self.register_buffer("offset", -torch.rand(n, k // GROUP, generator=g).half())

    def forward(self, x):
        return h.packed_8da4w_linear_helion(x, self.codes, self.scale, self.offset)


class OperatorLinear(Linear):
    def forward(self, x):
        return packed_8da4w_linear(x, self.codes, self.scale, self.offset)


def lowered_graph(module, k=K, rows=None):
    """Lower ``module`` for a dynamic row count, or a static one if ``rows``."""
    x = torch.randn(1, rows or 5, k).bfloat16()
    seq = torch.export.Dim("seq", min=1, max=64)
    dynamic_shapes = None if rows else ({1: seq},)
    ep = torch.export.export(module, (x,), dynamic_shapes=dynamic_shapes, strict=False)
    lowered = to_edge_transform_and_lower(
        ep,
        partitioner=[MLXPartitioner()],
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, _skip_dim_order=True
        ),
    )
    with tempfile.TemporaryDirectory() as d:
        pte = Path(d) / "model.pte"
        pte.write_bytes(lowered.to_executorch().buffer)
        return get_mlx_node_counts(pte), inspect_pte_file(pte)["graph"]


def node_counts(module, k=K):
    return lowered_graph(module, k)[0]


def kernels_reached(graph, chain):
    """The MetalKernelNode names a chain runs, following its IfNodes."""
    chains, seen, names, todo = graph["instruction_chains"], set(), set(), [chain]
    while todo:
        c = todo.pop()
        if c in seen:
            continue
        seen.add(c)
        for node in chains[c]["instructions"]:
            if node.get("op_name") == "MetalKernelNode":
                names.add(node["name"])
            elif node.get("op_name") == "IfNode":
                todo += [node["then_chain_idx"], node["else_chain_idx"]]
    return names


INT_OPS = {
    "AddIntNode": lambda a, b: a + b,
    "SubtractIntNode": lambda a, b: a - b,
    "MultiplyIntNode": lambda a, b: a * b,
    "FloorDivideIntNode": lambda a, b: a // b,
    "ModIntNode": lambda a, b: a % b,
}


def branch_taken(graph, chain, rows):
    """The first chain past the integer checks from ``chain`` for an input of
    ``rows`` rows, and the number of integer ops the checks ran on the way."""
    chains = [c["instructions"] for c in graph["instruction_chains"]]
    env = {}

    def value(v):
        return v["literal"] if "literal" in v else env[v["vid"]]

    def run(ops):
        for n in ops:
            env[n["out"]["vid"]] = INT_OPS[n["op_name"]](value(n["a"]), value(n["b"]))

    for n in chains[graph.get("main_chain_idx", 0)]:
        if n.get("op_name") == "SymSizeNode":
            env[n["out"]["vid"]] = rows
        elif n.get("op_name") in INT_OPS:
            run([n])
    ran = 0
    while True:
        *ops, last = chains[chain] or [{}]
        if last.get("op_name") != "IfNode" or any(
            n.get("op_name") not in INT_OPS for n in ops
        ):
            return chain, ran
        run(ops)
        ran += len(ops)
        taken = value(last["cond"])
        chain = last["then_chain_idx"] if taken else last["else_chain_idx"]


def gates(graph, node_name):
    """The IfNodes on a value a node_name node writes, each with its chain."""
    chains = [c["instructions"] for c in graph["instruction_chains"]]
    values = [n["out"] for c in chains for n in c if n.get("op_name") == node_name]
    return [
        (i, n)
        for i, c in enumerate(chains)
        for n in c
        if n.get("op_name") == "IfNode" and n["cond"] in values
    ]


def switch_gate(graph):
    """The main chain's IfNode on the process's Helion linear kernels switch."""
    main = graph.get("main_chain_idx", 0)
    (gate,) = (
        n for c, n in gates(graph, "HelionLinearKernelsEnabledNode") if c == main
    )
    return gate


def device_gate(graph):
    """The IfNode on the runtime's NAX check that the switch's on side runs."""
    (gate,) = (
        n
        for c, n in gates(graph, "DeviceHasNaxNode")
        if c == switch_gate(graph)["then_chain_idx"]
    )
    return gate


class PackedInt4LinearHelionTest(unittest.TestCase):
    def load(self, kernels):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(kernels, f)
        h.load_kernels(f.name)
        self.addCleanup(h._KERNELS.clear)

    def test_eager_matches_operator(self):
        self.load(KERNELS)
        m = Linear()
        x = torch.randn(3, K).bfloat16()
        torch.testing.assert_close(
            m(x), packed_8da4w_linear(x, m.codes, m.scale, m.offset), rtol=0, atol=0
        )

    def test_rows_branch_to_exact_and_operator_kernels(self):
        # Each Helion branch runs the operator's activation codes, then its
        # kernel, behind the rows check and an exact check per row count.
        # Every other row count jumps to the operator's own lowering of the
        # same linear, emitted once, which the device branch and the process
        # switch also select. At load, on GPUs with NAX, the operator's
        # group-major coefficients.
        operator = node_counts(OperatorLinear())
        self.load(KERNELS)
        counts = node_counts(Linear())
        self.assertEqual(
            counts.get("MetalKernelNode"), 2 * 2 + operator["MetalKernelNode"]
        )
        self.assertEqual(
            counts.get("IfNode"), 1 + 2 + 1 + 1 + 1 + 1 + operator["IfNode"]
        )

    def load_both(self, nax, no_nax):
        """Load a NAX and a non-NAX kernel set for the test shape."""
        files = []
        for exact, kind in ((nax, True), (no_nax, False)):
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump({f"{N},{K},{GROUP}": {"exact": exact, "nax": kind}}, f)
            files.append(f.name)
        h.load_kernels(",".join(files))
        self.addCleanup(h._KERNELS.clear)

    def test_each_row_count_takes_its_kernel_or_the_operator(self):
        # Rows 0-64 on both device sides of one program: a tuned row count
        # reaches its own kernel, any other row count the operator's lowering,
        # and 0 rows the operator's lowering or the reshape (both reshape).
        # The NAX side has a 1-row kernel; the other side's fewest is 2.
        self.load_both(EXACT, [PIPELINE2, _kernel("other4", 4)])
        _, graph = lowered_graph(Linear())
        chains = [c["instructions"] for c in graph["instruction_chains"]]
        operator = switch_gate(graph)["else_chain_idx"]
        gate = device_gate(graph)
        sides = {
            gate["then_chain_idx"]: {1: {"exact1"}, 16: {"exact16"}},
            gate["else_chain_idx"]: {2: PIPELINE_NAMES, 4: {"other4"}},
        }
        every_kernel = KERNEL_NAMES | PIPELINE_NAMES | {"other4"}
        for start, tuned in sides.items():
            for rows in range(65):
                leaf, _ = branch_taken(graph, start, rows)
                names = kernels_reached(graph, leaf)
                if rows in tuned:
                    self.assertEqual(names & every_kernel, tuned[rows], rows)
                elif rows == 0:
                    reshape = [n.get("op_name") for n in chains[leaf]] == [
                        "ReshapeNode"
                    ]
                    self.assertTrue(leaf == operator or reshape)
                else:
                    self.assertEqual(leaf, operator, rows)

    def test_decode_takes_one_check_without_a_1_row_kernel(self):
        # One row reaches the operator's lowering after one integer op where no
        # kernel is tuned for 1 row, instead of a check per tuned row count; a
        # side with a 1-row kernel reaches it at its first check, as before.
        self.load_both(EXACT, [PIPELINE2, _kernel("other4", 4)])
        _, graph = lowered_graph(Linear())
        gate = device_gate(graph)
        leaf, ran = branch_taken(graph, gate["else_chain_idx"], 1)
        self.assertEqual(leaf, switch_gate(graph)["else_chain_idx"])
        self.assertEqual(ran, 1)
        leaf, ran = branch_taken(graph, gate["then_chain_idx"], 1)
        self.assertEqual(kernels_reached(graph, leaf) & KERNEL_NAMES, {"exact1"})
        self.assertEqual(ran, 3)

    def test_static_rows_fold_the_checks(self):
        # A static row count picks its kernel at export: no integer checks run.
        self.load_both(EXACT, [PIPELINE2, _kernel("other4", 4)])
        _, graph = lowered_graph(Linear(), rows=4)
        leaf, ran = branch_taken(graph, device_gate(graph)["else_chain_idx"], 4)
        self.assertEqual(ran, 0)
        self.assertIn("other4", kernels_reached(graph, leaf))

    def test_empty_kernel_set_takes_the_operator(self):
        self.load({f"{N},{K},{GROUP}": {"exact": [], "nax": True}})
        _, graph = lowered_graph(Linear())
        start = device_gate(graph)["then_chain_idx"]
        operator = switch_gate(graph)["else_chain_idx"]
        for rows in range(1, 5):
            self.assertEqual(branch_taken(graph, start, rows)[0], operator, rows)

    def test_kernels_and_operator_read_one_copy_of_the_codes(self):
        _, operator_graph = lowered_graph(OperatorLinear())
        self.load(KERNELS)
        _, graph = lowered_graph(Linear())

        def names(g):
            # Every named slot but the output, which is named for the op.
            names = (s["name"].rsplit("/", 1)[-1] for s in g["named_slots"])
            return sorted(n for n in names if not n.startswith("mlx_packed_8da4w"))

        self.assertEqual(names(graph), names(operator_graph))
        self.assertEqual(names(graph).count("codes.unsigned_int4"), 1)

    def test_helion_kernels_run_only_where_the_runtime_finds_nax(self):
        # The main chain ends in a branch on the runtime's NAX check: Helion's
        # kernels on NAX, else the operator's lowering.
        _, operator_graph = lowered_graph(OperatorLinear())
        self.load(KERNELS)
        _, graph = lowered_graph(Linear())
        gate = device_gate(graph)
        operator_kernels = kernels_reached(graph, gate["else_chain_idx"])
        self.assertEqual(
            operator_kernels,
            kernels_reached(operator_graph, operator_graph.get("main_chain_idx", 0)),
        )
        self.assertFalse(operator_kernels & KERNEL_NAMES)
        helion_kernels = kernels_reached(graph, gate["then_chain_idx"])
        self.assertEqual(helion_kernels & KERNEL_NAMES, KERNEL_NAMES)
        # Nothing reaches a Helion kernel except through the gate's NAX side.
        main = graph.get("main_chain_idx", 0)
        self.assertEqual(
            kernels_reached(graph, main) - operator_kernels,
            helion_kernels - operator_kernels,
        )

    def test_helion_kernels_run_only_where_the_process_enables_them(self):
        # The main chain ends in a branch on the process's switch
        # (ET_MLX_ENABLE_HELION_LINEAR_KERNELS): off, the operator's lowering
        # alone; on, the NAX branch.
        _, operator_graph = lowered_graph(OperatorLinear())
        self.load(KERNELS)
        _, graph = lowered_graph(Linear())
        gate = switch_gate(graph)
        self.assertEqual(
            kernels_reached(graph, gate["else_chain_idx"]),
            kernels_reached(operator_graph, operator_graph.get("main_chain_idx", 0)),
        )
        self.assertLessEqual(
            KERNEL_NAMES, kernels_reached(graph, gate["then_chain_idx"])
        )
        self.assertEqual(
            kernels_reached(graph, graph.get("main_chain_idx", 0)),
            kernels_reached(graph, gate["then_chain_idx"])
            | kernels_reached(graph, gate["else_chain_idx"]),
        )

    def test_load_transposes_for_kernels_without_nax_only_when_enabled(self):
        # The load's transpose of the coefficients for GPUs without NAX runs
        # behind the switch, then on the NAX check's other side.
        self.load({f"{N},{K},{GROUP}": {"exact": [PIPELINE2], "nax": False}})
        _, graph = lowered_graph(Linear())
        chains = graph["instruction_chains"]
        init = graph["init_chain_idx"]

        def transposes(chain):
            return sum(
                n.get("op_name") == "TransposeNode"
                for n in chains[chain]["instructions"]
            )

        (switch,) = (
            n for c, n in gates(graph, "HelionLinearKernelsEnabledNode") if c == init
        )
        (nax,) = (
            n
            for c, n in gates(graph, "DeviceHasNaxNode")
            if c == switch["then_chain_idx"]
        )
        self.assertEqual(transposes(switch["else_chain_idx"]), 0)
        self.assertEqual(transposes(nax["then_chain_idx"]), 0)
        self.assertEqual(transposes(nax["else_chain_idx"]), 2)

    def test_pipeline_launches_read_earlier_launches(self):
        # An exact row count may hold a pipeline: its launches in order, each
        # reading the activation, a weight plane or an earlier launch's
        # outputs, and the last writing the linear's output; no quantizer of
        # the operator's.
        self.load({f"{N},{K},{GROUP}": {"exact": [*EXACT, PIPELINE2], "nax": True}})
        counts, graph = lowered_graph(Linear())
        self.load(KERNELS)
        without = node_counts(Linear())
        self.assertEqual(counts["MetalKernelNode"], without["MetalKernelNode"] + 2)
        gate = device_gate(graph)
        self.assertLessEqual(
            PIPELINE_NAMES, kernels_reached(graph, gate["then_chain_idx"])
        )
        launches = {
            n["name"]: n
            for c in graph["instruction_chains"]
            for n in c["instructions"]
            if n.get("name") in PIPELINE_NAMES
        }
        first, second = launches["pipe2_l0"], launches["pipe2_l1"]
        self.assertEqual(second["inputs"][0], first["outputs"][0])
        self.assertEqual(second["inputs"][4], first["outputs"][1])

    def test_kernels_without_nax_run_where_the_runtime_finds_none(self):
        # Kernels for GPUs without NAX ("nax": false) take the gate's other
        # side, and read group-major coefficients transposed at load there.
        _, operator_graph = lowered_graph(OperatorLinear())
        self.load({f"{N},{K},{GROUP}": {"exact": [PIPELINE2], "nax": False}})
        counts, graph = lowered_graph(Linear())
        gate = device_gate(graph)
        self.assertEqual(
            kernels_reached(graph, gate["then_chain_idx"]),
            kernels_reached(operator_graph, operator_graph.get("main_chain_idx", 0)),
        )
        self.assertLessEqual(
            PIPELINE_NAMES, kernels_reached(graph, gate["else_chain_idx"])
        )
        operator = node_counts(OperatorLinear())
        self.assertEqual(
            counts.get("TransposeNode", 0), operator.get("TransposeNode", 0) + 2
        )

    def test_weights_without_kernels_lower_as_operator(self):
        self.load(KERNELS)
        self.assertEqual(node_counts(Linear(n=128)), node_counts(OperatorLinear(n=128)))

    def test_both_nax_and_non_nax_kernels_in_one_program(self):
        # Loading both a NAX set ("nax": true) and a non-NAX set ("nax": false)
        # emits one program whose DeviceHasNaxNode dispatches NAX kernels on the
        # then branch and non-NAX kernels on the else branch, with each side's
        # load-time coefficient transpose guarded to its own device side and
        # ET_MLX_ENABLE_HELION_LINEAR_KERNELS=0 still falling back to stock.
        _, operator_graph = lowered_graph(OperatorLinear())
        op_kernels = kernels_reached(
            operator_graph, operator_graph.get("main_chain_idx", 0)
        )
        non_nax = {f"{N},{K},{GROUP}": {"exact": [PIPELINE2], "nax": False}}
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False
        ) as f_nax, tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False
        ) as f_no_nax:
            json.dump(KERNELS, f_nax)
            json.dump(non_nax, f_no_nax)
        h.load_kernels(f"{f_nax.name},{f_no_nax.name}")
        self.addCleanup(h._KERNELS.clear)

        _, graph = lowered_graph(Linear())
        sw = switch_gate(graph)
        self.assertEqual(kernels_reached(graph, sw["else_chain_idx"]), op_kernels)

        dev = device_gate(graph)
        then_kernels = kernels_reached(graph, dev["then_chain_idx"])
        else_kernels = kernels_reached(graph, dev["else_chain_idx"])
        self.assertEqual(then_kernels & KERNEL_NAMES, KERNEL_NAMES)
        self.assertFalse(then_kernels & PIPELINE_NAMES)
        self.assertEqual(else_kernels & PIPELINE_NAMES, PIPELINE_NAMES)
        self.assertFalse(else_kernels & KERNEL_NAMES)

        # Load-time transposes stay isolated to each device branch.
        chains = graph["instruction_chains"]
        init = graph["init_chain_idx"]

        def transposes(chain):
            return sum(
                n.get("op_name") == "TransposeNode"
                for n in chains[chain]["instructions"]
            )

        (init_switch,) = (
            n for c, n in gates(graph, "HelionLinearKernelsEnabledNode") if c == init
        )
        (init_no_nax,) = (
            n
            for c, n in gates(graph, "DeviceHasNaxNode")
            if c == init_switch["then_chain_idx"]
        )
        self.assertEqual(transposes(init_switch["else_chain_idx"]), 0)
        self.assertEqual(transposes(init_no_nax["then_chain_idx"]), 0)
        self.assertEqual(transposes(init_no_nax["else_chain_idx"]), 2)

    def test_duplicate_nax_kind_is_rejected(self):
        self.addCleanup(h._KERNELS.clear)
        with self.assertRaisesRegex(ValueError, "duplicate NAX"):
            h.use_kernels(KERNELS, KERNELS)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Test the lowering of mlx::packed_8da4w_linear_helion"
    )
    parser.add_argument("action", choices=["run", "list"])
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    tests = unittest.defaultTestLoader.loadTestsFromTestCase(PackedInt4LinearHelionTest)
    if args.action == "list":
        print(*(test.id() for test in tests), sep="\n")
    else:
        runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
        raise SystemExit(not runner.run(tests).wasSuccessful())
