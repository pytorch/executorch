# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Lowering of mlx::packed_8da4w_linear_helion over stand-in kernels: no Helion
or GPU needed. The kernels' numerics are checked where they are generated."""

import json
import os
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
OTHER4, OTHER16 = _kernel("other4", 4), _kernel("other16", 16)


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
    """Lower ``module`` for a dynamic row count, or for ``rows`` rows if given."""
    x = torch.randn(1, 5 if rows is None else rows, k).bfloat16()
    seq = torch.export.Dim("seq", min=1, max=64)
    dynamic_shapes = ({1: seq},) if rows is None else None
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


def node_counts(module, k=K, rows=None):
    return lowered_graph(module, k, rows)[0]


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
CHECK_OPS = {*INT_OPS, "SymSizeNode", "DeviceHasNaxNode"}


def launch_names(specs):
    return {launch["name"] for spec in specs for launch in spec["launches"]}


def branch_taken(graph, chain, rows, stop=(), nax=1):
    """The first chain from ``chain`` that does more than check integers, or
    the first of ``stop`` reached, for an input of ``rows`` rows; and the
    number of instructions the checks ran on the way, IfNodes included. A
    SymSizeNode gives the input's rows and a DeviceHasNaxNode ``nax``."""
    chains = [c["instructions"] for c in graph["instruction_chains"]]
    env = {}

    def value(v):
        return v["literal"] if "literal" in v else env[v["vid"]]

    def run(ops):
        for n in ops:
            if n["op_name"] == "SymSizeNode":
                env[n["out"]["vid"]] = rows
            elif n["op_name"] == "DeviceHasNaxNode":
                env[n["out"]["vid"]] = nax
            else:
                env[n["out"]["vid"]] = INT_OPS[n["op_name"]](
                    value(n["a"]), value(n["b"])
                )

    main = chains[graph.get("main_chain_idx", 0)]
    run(n for n in main if n.get("op_name") in CHECK_OPS)
    ran = 0
    while chain not in stop:
        *ops, last = chains[chain] or [{}]
        if last.get("op_name") != "IfNode" or any(
            n.get("op_name") not in CHECK_OPS for n in ops
        ):
            break
        run(ops)
        ran += len(ops) + 1
        taken = value(last["cond"])
        chain = last["then_chain_idx"] if taken else last["else_chain_idx"]
    return chain, ran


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
        self.addCleanup(os.unlink, f.name)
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
        self.assertEqual(counts.get("IfNode"), 1 + 2 + 1 + 1 + 1 + operator["IfNode"])

    def load_both(self, nax, no_nax):
        """Load a NAX and a non-NAX kernel set for the test shape."""
        files = []
        for exact, kind in ((nax, True), (no_nax, False)):
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
                json.dump({f"{N},{K},{GROUP}": {"exact": exact, "nax": kind}}, f)
            self.addCleanup(os.unlink, f.name)
            files.append(f.name)
        h.load_kernels(",".join(files))
        self.addCleanup(h._KERNELS.clear)

    def test_each_row_count_takes_its_kernel_or_the_operator(self):
        # Rows 0-64 on both device sides of one program: a tuned row count
        # reaches its own kernel and any other row count the operator's
        # lowering, which reshapes 0 rows. Rows below every kernel take one
        # check (an integer op and its IfNode), a miss every exact check (the
        # one at the fewest tuned rows is an integer op shorter). The NAX side
        # has a 1-row kernel; the other side's fewest tuned rows are 2, then 4.
        every_kernel = launch_names([*EXACT, PIPELINE2, OTHER4, OTHER16])
        for others in ([PIPELINE2, OTHER4], [OTHER4, OTHER16]):
            with self.subTest(fewest=min(spec["rows"] for spec in others)):
                self.load_both(EXACT, others)
                _, graph = lowered_graph(Linear())
                chains = [c["instructions"] for c in graph["instruction_chains"]]
                operator = switch_gate(graph)["else_chain_idx"]
                gate = device_gate(graph)
                for start, specs, nax in (
                    (gate["then_chain_idx"], EXACT, 1),
                    (gate["else_chain_idx"], others, 0),
                ):
                    tuned = {spec["rows"]: launch_names([spec]) for spec in specs}
                    fewest = min(tuned)
                    miss = (1 if fewest == 1 else 2) + 4 * len(tuned) - 2
                    for rows in range(65):
                        leaf, ran = branch_taken(
                            graph, start, rows, stop={operator}, nax=nax
                        )
                        if rows in tuned:
                            names = kernels_reached(graph, leaf) & every_kernel
                            self.assertEqual(names, tuned[rows], rows)
                            continue
                        self.assertEqual(leaf, operator, rows)
                        if rows == 0:
                            end, _ = branch_taken(graph, start, rows, nax=nax)
                            ops = [n.get("op_name") for n in chains[end]]
                            self.assertEqual(ops, ["ReshapeNode"])
                        elif rows < fewest:
                            self.assertEqual(ran, 2, rows)
                        else:
                            self.assertEqual(ran, miss, rows)

    def test_decode_takes_one_check_without_a_1_row_kernel(self):
        # One row reaches the operator's lowering after one integer op and its
        # IfNode where no kernel is tuned for 1 row, instead of a check per
        # tuned row count; a side with a 1-row kernel reaches it after the
        # rows check and the 1-row check (1 // rows and its IfNode).
        self.load_both(EXACT, [PIPELINE2, OTHER4])
        _, graph = lowered_graph(Linear())
        gate = device_gate(graph)
        operator = switch_gate(graph)["else_chain_idx"]
        leaf, ran = branch_taken(
            graph, gate["else_chain_idx"], 1, stop={operator}, nax=0
        )
        self.assertEqual(leaf, operator)
        self.assertEqual(ran, 2)
        leaf, ran = branch_taken(graph, gate["then_chain_idx"], 1, stop={operator})
        self.assertEqual(kernels_reached(graph, leaf) & KERNEL_NAMES, {"exact1"})
        self.assertEqual(ran, 1 + 2)

    def test_branches_jump_straight_to_the_operator(self):
        # A row count without a kernel takes an IfNode's zero side straight to
        # the operator's lowering: no IfNode on a constant, and none whose two
        # sides are the same chain, with dynamic or static rows.
        for rows in (None, 1, 3):
            with self.subTest(rows=rows):
                self.load_both(EXACT, [PIPELINE2, OTHER4])
                _, graph = lowered_graph(Linear(), rows=rows)
                ifs = [
                    n
                    for c in graph["instruction_chains"]
                    for n in c["instructions"]
                    if n.get("op_name") == "IfNode"
                ]
                self.assertTrue(ifs)
                self.assertEqual([n for n in ifs if "literal" in n["cond"]], [])
                same = [n for n in ifs if n["then_chain_idx"] == n["else_chain_idx"]]
                self.assertEqual(same, [])

    def test_static_rows_pick_their_kernel_at_export(self):
        # A static row count runs no checks. A side runs its kernel for that
        # row count; a set without one lowers as if it were not loaded, so with
        # neither the program is the operator's lowering, which reshapes 0 rows.
        others = [PIPELINE2, OTHER4]
        every_kernel = launch_names([*EXACT, *others])
        for rows, nax_kernel, other_kernel in (
            (16, "exact16", None),
            (4, None, "other4"),
            (1, "exact1", None),
            (3, None, None),
            (0, None, None),
        ):
            with self.subTest(rows=rows):
                self.load_both(EXACT, others)
                counts, graph = lowered_graph(Linear(), rows=rows)
                if nax_kernel is None and other_kernel is None:
                    self.assertEqual(counts, node_counts(OperatorLinear(), rows=rows))
                    continue
                chains = [c["instructions"] for c in graph["instruction_chains"]]
                operator = switch_gate(graph)["else_chain_idx"]
                gate = device_gate(graph)
                for side, kernel in (
                    (gate["then_chain_idx"], nax_kernel),
                    (gate["else_chain_idx"], other_kernel),
                ):
                    if kernel is None:
                        self.assertEqual(side, operator)
                    else:
                        ops = {n.get("op_name") for n in chains[side]}
                        self.assertNotIn("IfNode", ops)
                        names = kernels_reached(graph, side) & every_kernel
                        self.assertEqual(names, {kernel})
                self.load_both(
                    EXACT if nax_kernel else [], others if other_kernel else []
                )
                self.assertEqual(counts, node_counts(Linear(), rows=rows))

    def test_empty_kernel_sets_lower_as_if_absent(self):
        # A side without kernels lowers as if it were not loaded: no checks and
        # none of its load-time work. With neither side, the operator alone.
        self.load_both([], [])
        self.assertEqual(node_counts(Linear()), node_counts(OperatorLinear()))
        for nax, no_nax in ((EXACT, []), ([], [PIPELINE2])):
            with self.subTest(nax=bool(nax)):
                self.load_both(nax, no_nax)
                with_empty = node_counts(Linear())
                self.load(
                    {
                        f"{N},{K},{GROUP}": {
                            "exact": nax or no_nax,
                            "nax": bool(nax),
                        }
                    }
                )
                self.assertEqual(with_empty, node_counts(Linear()))

    def test_invalid_row_counts_are_rejected(self):
        # A pipeline's row count must be a positive integer (0 would divide by
        # zero in the checks); a rejected set leaves the loaded kernels as they
        # were.
        self.load(KERNELS)
        loaded = json.dumps(h._KERNELS, sort_keys=True)
        for rows in (0, -1, True, 2.0, "2"):
            kernels = {f"{N},{K},{GROUP}": {"exact": [_kernel("x", rows)], "nax": True}}
            with self.subTest(rows=rows):
                with self.assertRaisesRegex(ValueError, "positive integers"):
                    h.use_kernels(kernels)
                self.assertEqual(json.dumps(h._KERNELS, sort_keys=True), loaded)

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
        self.addCleanup(os.unlink, f_nax.name)
        self.addCleanup(os.unlink, f_no_nax.name)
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

    def test_fused_rmsnorm_prologue_lowers_and_falls_back(self):
        self.addCleanup(h._KERNELS.clear)
        spec = {
            **PIPELINE2,
            "rmsnorm_launch": _launch(
                "pipe2_rmsnorm_l0",
                [("x", "x"), ("w", "norm_w")],
                [("xq", [2, K], "int8"), ("sx", [2], "float16")],
            ),
        }
        h.use_kernels({f"{N},{K},{GROUP}": {"exact": [spec], "nax": True}})
        self.assertTrue(h.has_fused_prologue("rmsnorm"))

        class FusedRMSNormLinear(Linear):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(K, dtype=torch.float32))

            def forward(self, x):
                return h.rmsnorm_packed_8da4w_linear_helion(
                    x, self.weight, 1e-5, self.codes, self.scale, self.offset
                )

        _, graph = lowered_graph(FusedRMSNormLinear())
        dev = device_gate(graph)
        nax_kernels = kernels_reached(graph, dev["then_chain_idx"])
        self.assertIn("pipe2_rmsnorm_l0", nax_kernels)
        self.assertIn("pipe2_l1", nax_kernels)
        self.assertNotIn("pipe2_l0", nax_kernels)

        # Fallback path emits unfused RMSNormNode + operator lowering without Helion kernels.
        sw = switch_gate(graph)
        fallback_ops = {
            n.get("op_name")
            for n in graph["instruction_chains"][sw["else_chain_idx"]]["instructions"]
        }
        self.assertIn("RMSNormNode", fallback_ops)
        h._KERNELS.clear()
        counts, _ = lowered_graph(FusedRMSNormLinear())
        self.assertEqual(counts.get("RMSNormNode", 0), 1)
        self.assertFalse(h.has_fused_prologue("rmsnorm"))

    def test_fused_swiglu_prologue_lowers_and_falls_back(self):
        self.addCleanup(h._KERNELS.clear)
        spec = {
            **PIPELINE2,
            "swiglu_launch": _launch(
                "pipe2_swiglu_l0",
                [("gu", "x")],
                [("xq", [2, K], "int8"), ("sx", [2], "float16")],
            ),
        }
        h.use_kernels({f"{N},{K},{GROUP}": {"exact": [spec], "nax": True}})
        self.assertTrue(h.has_fused_prologue("swiglu"))

        class FusedSwiGLULinear(Linear):
            def forward(self, gate_up):
                return h.swiglu_packed_8da4w_linear_helion(
                    gate_up, self.codes, self.scale, self.offset
                )

        _, graph = lowered_graph(FusedSwiGLULinear(), k=2 * K)
        dev = device_gate(graph)
        nax_kernels = kernels_reached(graph, dev["then_chain_idx"])
        self.assertIn("pipe2_swiglu_l0", nax_kernels)
        self.assertIn("pipe2_l1", nax_kernels)
        self.assertNotIn("pipe2_l0", nax_kernels)

        sw = switch_gate(graph)
        fallback_ops = {
            n.get("op_name")
            for n in graph["instruction_chains"][sw["else_chain_idx"]]["instructions"]
        }
        self.assertIn("SigmoidNode", fallback_ops)
        h._KERNELS.clear()
        counts, _ = lowered_graph(FusedSwiGLULinear(), k=2 * K)
        self.assertEqual(counts.get("SigmoidNode", 0), 1)
        self.assertFalse(h.has_fused_prologue("swiglu"))

    def test_fused_prologue_eps_mismatch_dtype_and_missing_spec_fall_back(self):
        self.addCleanup(h._KERNELS.clear)
        spec2 = {
            **PIPELINE2,
            "rmsnorm_launch": _launch(
                "pipe2_rmsnorm_l0",
                [("x", "x"), ("w", "norm_w")],
                [("xq", [2, K], "int8"), ("sx", [2], "float16")],
            ),
            "swiglu_launch": _launch(
                "pipe2_swiglu_l0",
                [("gu", "x")],
                [("xq", [2, K], "int8"), ("sx", [2], "float16")],
            ),
        }
        # exact1 (rows=1) has no fused prologue; spec2 (rows=2) has both.
        h.use_kernels(
            {f"{N},{K},{GROUP}": {"exact": [_kernel("exact1", 1), spec2], "nax": True}}
        )

        class FusedRMSNormEps(Linear):
            def __init__(self, eps, w_dtype=torch.float32):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(K, dtype=w_dtype))
                self.eps = eps

            def forward(self, x):
                return h.rmsnorm_packed_8da4w_linear_helion(
                    x, self.weight, self.eps, self.codes, self.scale, self.offset
                )

        # 1) eps != 1e-5 falls back to unfused RMSNormNode + pipe2_l0 inside NAX chain.
        _, graph = lowered_graph(FusedRMSNormEps(1e-6))
        dev = device_gate(graph)
        nax_kernels = kernels_reached(graph, dev["then_chain_idx"])
        self.assertNotIn("pipe2_rmsnorm_l0", nax_kernels)
        self.assertIn("pipe2_l0", nax_kernels)
        self.assertIn("pipe2_l1", nax_kernels)

        # 2) Non-FP32 norm_w falls back cleanly (casts norm_w to FP32 before RMSNormNode).
        _, graph_bf16w = lowered_graph(FusedRMSNormEps(1e-5, w_dtype=torch.bfloat16))
        dev_w = device_gate(graph_bf16w)
        nax_w = kernels_reached(graph_bf16w, dev_w["then_chain_idx"])
        self.assertNotIn("pipe2_rmsnorm_l0", nax_w)
        self.assertIn("pipe2_l0", nax_w)

        # 3) Row count matching exact1 (which has no rmsnorm_launch) runs unfused
        # RMSNormNode + activation_codes_fp16 + exact1.
        _, graph_m1 = lowered_graph(FusedRMSNormEps(1e-5), rows=1)
        dev_m1 = device_gate(graph_m1)
        nax_m1 = kernels_reached(graph_m1, dev_m1["then_chain_idx"])
        self.assertIn("packed_int4_linear_activation_codes_fp16", nax_m1)
        self.assertIn("exact1", nax_m1)
        self.assertNotIn("pipe2_rmsnorm_l0", nax_m1)

        # 4) Same for SwiGLU at rows=1 (no swiglu_launch on exact1).
        class FusedSwiGLU(Linear):
            def forward(self, gate_up):
                return h.swiglu_packed_8da4w_linear_helion(
                    gate_up, self.codes, self.scale, self.offset
                )

        _, graph_swi_m1 = lowered_graph(FusedSwiGLU(), rows=1, k=2 * K)
        dev_swi_m1 = device_gate(graph_swi_m1)
        nax_swi_m1 = kernels_reached(graph_swi_m1, dev_swi_m1["then_chain_idx"])
        self.assertIn("packed_int4_linear_activation_codes_fp16", nax_swi_m1)
        self.assertIn("exact1", nax_swi_m1)
        self.assertNotIn("pipe2_swiglu_l0", nax_swi_m1)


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
