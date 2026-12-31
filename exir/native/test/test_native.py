# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json
import operator
import os
import tempfile
import unittest
import warnings
import zipfile
from collections import Counter
from dataclasses import asdict
from unittest import mock

import torch
import torch.nn as nn
from executorch.backends.native import get_default_compile_config
from executorch.backends.native.partitioner import NativePartitioner
from executorch.backends.native.passes import get_default_passes
from executorch.backends.native.serialization.graph_serialize import deserialize_program
from executorch.backends.native.serialization.schema import (
    Graph,
    Method,
    MutableBufferSpec,
    OpKind,
    OutputKind,
    Program,
)
from executorch.exir import to_edge_transform_and_lower
from executorch.exir._serialize._ptn import (
    _PADDING_PREFIX,
    ALIASES_ENTRY,
    METADATA_ENTRY,
    PTG_ENTRY,
    read_imports,
    read_ptn,
    SAFETENSORS_ENTRY,
)
from executorch.exir.lowered_backend_module import (
    executorch_call_delegate,
    get_lowered_submodules,
)
from executorch.exir.native import (
    Call,
    NativeProgramManager,
    read_metadata,
    read_samples,
    Sample,
    SampleSet,
    to_native,
    write_samples,
)
from executorch.exir.native.native import (
    _check_delegate_contract,
    _specialized_dims,
    _validate_merged_program,
)
from torch.export import Dim, ExportedProgram


def _canonical_graph(graph) -> str:
    # Structural, order-stable form of a schema Graph for multiset comparison.
    return json.dumps(asdict(graph), sort_keys=True, default=str)


def _safetensors_keys(blob: bytes) -> set[str]:
    header_len = int.from_bytes(blob[:8], "little")
    header = json.loads(blob[8 : 8 + header_len])
    return {
        k for k in header if k != "__metadata__" and not k.startswith(_PADDING_PREFIX)
    }


def _to_native_retraced_as(program, retraced, **kwargs):
    """to_native(program) with its functionalization re-trace replaced by that of
    `retraced`. Whether re-tracing makes a dynamic dim static depends on the
    torch build (some keep `(x + x).transpose(0, 1)` on a square example
    dynamic), so tests of the check hand to_native a re-trace that did."""
    run_decompositions = ExportedProgram.run_decompositions

    def run(self, *args, **kwargs):
        return run_decompositions(retraced, *args, **kwargs)

    with mock.patch.object(ExportedProgram, "run_decompositions", run):
        return to_native(program, **kwargs)


class ToNativeEquivalenceTest(unittest.TestCase):
    def _test_equivalence(self, programs):
        """Assert to_native's .ptn matches the ET partition/lower flow.

        The per-method native graph (ptg) and the constant key set must agree:
        to_native merges the per-method graphs into one multi-method Program
        and ships constants in a deduped safetensors + alias map, while the ET
        flow keeps one single-method delegate blob per method and would ship the
        same constants in a .ptd. The graphs are compared modulo that wrapping,
        and the full key sets (safetensors owners + aliases) must match the
        delegates' named-data keys after namespacing immutable constants.
        """
        method_programs = (
            programs if isinstance(programs, dict) else {"forward": programs}
        )

        # to_native path: .ptn -> ptg + safetensors + alias map.
        native = to_native(programs)
        self.assertEqual(native.methods, set(method_programs))
        with tempfile.TemporaryDirectory() as td:
            ptn_path = os.path.join(td, "m.ptn")
            native.save(ptn_path)
            with zipfile.ZipFile(ptn_path) as pkg:
                entries = set(pkg.namelist())
                ptg_blob = pkg.read(PTG_ENTRY)
                st_keys = (
                    _safetensors_keys(pkg.read(SAFETENSORS_ENTRY))
                    if SAFETENSORS_ENTRY in entries
                    else set()
                )
                aliases = (
                    json.loads(pkg.read(ALIASES_ENTRY))
                    if ALIASES_ENTRY in entries
                    else {}
                )

        native_program = deserialize_program(ptg_blob)
        mutated_keys = {
            c.data_key
            for method in native_program.methods
            for c in method.constants or []
            if c.mutated
        }
        native_graphs = {m.name: m.graph for m in native_program.methods}
        native_keys = st_keys | set(aliases.keys())

        # ET path: partition and lower, then read each delegate directly -- absent
        # the PTN compile spec, processed_bytes is the native graph flatbuffer --
        # plus the constant keys from its named data store (a .ptd's key set).
        edge = to_edge_transform_and_lower(
            method_programs,
            transform_passes=get_default_passes(),
            partitioner=[NativePartitioner()],
            compile_config=get_default_compile_config(),
        )
        et_keys: set[str] = set()
        et_graphs = []
        for name in method_programs:
            lowered = get_lowered_submodules(edge.exported_program(name).graph_module)
            self.assertEqual(len(lowered), 1)
            module = lowered[0][1]
            et_graphs.append(
                deserialize_program(module.processed_bytes).methods[0].graph
            )
            nds = module.named_data_store_output
            if nds is not None:
                # Constants may be embedded in the .pte (pte_data) or shipped to a
                # .ptd (external_data) depending on external_constants_tag; collect
                # both so the key set matches to_native's .ptn/.safetensors.
                method_keys = set(nds.pte_data.keys())
                for key_to_entry in nds.external_data.values():
                    method_keys |= set(key_to_entry.keys())
                et_keys |= {
                    (
                        f"state/{key}"
                        if f"state/{key}" in mutated_keys
                        else f"{name}/{key}"
                    )
                    for key in method_keys
                }

        # Emission is outside the comparison, but keep proving the ExecuTorch path
        # still completes end to end through the unchanged NamedDataStore branch.
        self.assertTrue(edge.to_executorch().buffer)

        # 1. Same method set, and every ptg graph matches modulo multi-method
        #    wrapping (compared as a multiset, ignoring method names).
        self.assertEqual(set(native_graphs), set(method_programs))
        self.assertEqual(len(et_graphs), len(method_programs))
        self.assertEqual(
            Counter(_canonical_graph(g) for g in native_graphs.values()),
            Counter(_canonical_graph(g) for g in et_graphs),
        )

        # 2. Constant keys match; safetensors holds owners, the alias map redirects
        #    duplicates to a real owner key, and owners are never aliased.
        self.assertEqual(native_keys, et_keys)
        self.assertTrue(set(aliases.values()) <= st_keys)
        self.assertFalse(st_keys & set(aliases.keys()))
        return native_keys, st_keys, aliases

    def test_linear(self):
        ep = torch.export.export(nn.Linear(8, 4), (torch.randn(2, 8),))
        _, st_keys, aliases = self._test_equivalence(ep)
        self.assertTrue(st_keys)  # weight + bias shipped
        self.assertFalse(aliases)  # distinct constants, nothing to dedup

    def test_mlp(self):
        model = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
        ep = torch.export.export(model, (torch.randn(2, 8),))
        _, st_keys, _ = self._test_equivalence(ep)
        self.assertEqual(len(st_keys), 4)  # two linears, weight + bias each

    def test_duplicate_constants_dedup(self):
        class DupConst(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("a", torch.ones(4))
                self.register_buffer("b", torch.ones(4))

            def forward(self, x):
                return x + self.a + self.b

        ep = torch.export.export(DupConst(), (torch.randn(4),))
        native_keys, st_keys, aliases = self._test_equivalence(ep)
        # a and b are byte-identical: one owner entry, one alias to it.
        self.assertEqual(len(native_keys), 2)
        self.assertEqual(len(st_keys), 1)
        self.assertEqual(len(aliases), 1)

    def test_multi_method(self):
        model = nn.Linear(8, 4)
        programs = {
            "prefill": torch.export.export(model, (torch.randn(2, 8),)),
            "decode": torch.export.export(model, (torch.randn(1, 8),)),
        }
        native_keys, st_keys, aliases = self._test_equivalence(programs)
        self.assertEqual(
            native_keys,
            {"prefill/weight", "prefill/bias", "decode/weight", "decode/bias"},
        )
        self.assertEqual(len(st_keys), 2)
        for key in ("weight", "bias"):
            self.assertEqual(
                aliases.get(f"prefill/{key}", f"prefill/{key}"),
                aliases.get(f"decode/{key}", f"decode/{key}"),
            )

    def test_conv_relu(self):
        model = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        ep = torch.export.export(model, (torch.randn(1, 3, 16, 16),))
        _, st_keys, _ = self._test_equivalence(ep)
        self.assertEqual(len(st_keys), 2)  # conv weight + bias

    def test_conv_batch_norm(self):
        for inplace in (False, True):
            with self.subTest(inplace=inplace):
                model = nn.Sequential(
                    nn.Conv2d(3, 4, 3, bias=False),
                    nn.BatchNorm2d(4),
                    nn.ReLU(inplace=inplace),
                ).eval()
                ep = torch.export.export(model, (torch.randn(1, 3, 8, 8),))
                _, st_keys, _ = self._test_equivalence(ep)
                self.assertEqual(len(st_keys), 2)

    def test_tied_weights(self):
        class Tied(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(8, 8, bias=False)
                self.decoder = nn.Linear(8, 8, bias=False)
                self.decoder.weight = self.encoder.weight

            def forward(self, x):
                return self.decoder(self.encoder(x))

        ep = torch.export.export(Tied(), (torch.randn(2, 8),))
        native_keys, st_keys, aliases = self._test_equivalence(ep)
        # The tied weight is byte-identical wherever it is referenced, so it owns
        # a single safetensors entry and any extra fqn aliases to it.
        self.assertTrue(native_keys)
        self.assertEqual(len(st_keys), len(native_keys) - len(aliases))

    def test_matmul_with_parameter(self):
        class MatmulModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.randn(8, 4))

            def forward(self, x):
                # matmul is a non-core op the partitioner opts into and preserves.
                return torch.matmul(x, self.w)

        ep = torch.export.export(MatmulModel(), (torch.randn(2, 8),))
        _, st_keys, _ = self._test_equivalence(ep)
        self.assertTrue(st_keys)

    def test_view_ops(self):
        class ViewModel(nn.Module):
            def forward(self, x, y):
                # transpose + reshape lower to view_copy ops that
                # ReplaceCopyWithAliasPass rewrites to aliasing views in-delegate.
                return x.transpose(1, 2).reshape(x.shape[0], -1) + y

        ep = torch.export.export(
            ViewModel(), (torch.randn(2, 3, 4), torch.randn(2, 12))
        )
        self._test_equivalence(ep)

    def test_lifted_constant(self):
        class ConstAdd(nn.Module):
            def forward(self, x):
                # The scalar 1.0 is materialized as a lifted tensor constant
                # during to_edge; it must still be sourced and shipped.
                return x + 1.0

        ep = torch.export.export(ConstAdd(), (torch.randn(2, 4),))
        _, st_keys, _ = self._test_equivalence(ep)
        self.assertEqual(st_keys, {"forward/_lifted_tensor_constant0"})

    def test_lowered_program_keeps_each_saved_calls_module_stack(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(nn.Linear(8, 8), nn.ReLU())

            def forward(self, x):
                return self.body(x) + 1.0

        package = to_native(torch.export.export(Model(), (torch.randn(2, 8),)))

        lowered = package.lowered_program("forward")

        stacks = {
            node.name: [path for path, _ in node.meta["nn_module_stack"].values()]
            for node in lowered.graph.nodes
            if node.op == "call_function" and "nn_module_stack" in node.meta
        }
        targets = {
            node.name: node.target.removeprefix("torch.ops.aten.")
            for node in package.program.methods[0].graph.nodes
            if node.op_kind == OpKind.CALL_FUNCTION
        }
        self.assertLessEqual(set(targets), set(stacks))
        self.assertEqual(
            {
                target: [p for p in stacks[name] if p]
                for name, target in targets.items()
            },
            {
                "linear.default": ["body", "body.0"],
                # Reinplaced, it keeps the stack of the relu it replaced.
                "relu_.default": ["body", "body.1"],
                "add.Tensor": [],
            },
        )


class ToNativeInputValidationTest(unittest.TestCase):
    def test_a_dim_retracing_makes_static_is_refused(self):
        class AddTranspose(torch.nn.Module):
            def forward(self, x):
                return (x + x).transpose(0, 1)

        dim = Dim("d", min=2, max=8)
        ep = torch.export.export(
            AddTranspose(), (torch.randn(5, 5),), dynamic_shapes=({0: dim},)
        )
        static = torch.export.export(AddTranspose(), (torch.randn(5, 5),))
        with self.assertRaisesRegex(
            ValueError, "method 'forward' input 'x' dim 0 -> 5.*allow_specialized_dims"
        ):
            _to_native_retraced_as(ep, static)
        with self.assertWarnsRegex(
            UserWarning, "method 'forward' input 'x' dim 0 -> 5"
        ):
            _to_native_retraced_as(ep, static, allow_specialized_dims=True)

        ep = torch.export.export(
            AddTranspose(), (torch.randn(3, 5),), dynamic_shapes=({0: dim},)
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            to_native(ep)
        self.assertFalse([w for w in caught if "re-tracing" in str(w.message)])

    def test_a_static_dim_is_reported_on_its_own_input(self):
        class ScaleAndAddTranspose(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.randn(5))

            def forward(self, x, y):
                return x * self.scale, (y + y).transpose(0, 1)

        a, b = Dim("a", min=2, max=8), Dim("b", min=2, max=8)
        examples = (torch.randn(3, 5), torch.randn(5, 5))
        ep = torch.export.export(
            ScaleAndAddTranspose(), examples, dynamic_shapes=({0: a}, {0: b})
        )
        static_y = torch.export.export(
            ScaleAndAddTranspose(), examples, dynamic_shapes=({0: a}, None)
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _to_native_retraced_as(ep, static_y, allow_specialized_dims=True)
        messages = [str(w.message) for w in caught if "re-tracing" in str(w.message)]
        self.assertEqual(len(messages), 1)
        self.assertIn("input 'y' dim 0 -> 5", messages[0])
        self.assertNotIn("input 'x'", messages[0])
        # Flags follow input names, not positions.
        flags = {"y": (True, False), "x": (False, False)}
        self.assertEqual(
            _specialized_dims(flags, static_y.run_decompositions({})), [("y", 0, 5)]
        )

    def test_scalar_and_none_user_inputs_reach_the_native_checks(self):
        class Scaled(torch.nn.Module):
            def forward(self, x, scale, bias=None):
                return x * scale

        ep = torch.export.export(Scaled(), (torch.randn(2, 3), 2.0, None))
        with self.assertRaisesRegex(ValueError, "does not pass its inputs straight"):
            to_native(ep)

    def test_empty_method_mapping_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one method"):
            to_native({})

    def test_wrong_top_level_type_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "must be an ExportedProgram"):
            to_native(object())

    def test_non_string_method_name_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "method name must be str"):
            to_native({1: object()})

    def test_empty_method_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            to_native({"": object()})

    def test_state_namespace_method_name_is_rejected(self):
        for name in ("state", "state/a"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "reserved"):
                    to_native({name: object()})

    def test_wrong_method_value_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "must map to an ExportedProgram"):
            to_native({"forward": object()})


class MergedProgramValidationTest(unittest.TestCase):
    def test_missing_mutable_buffer_metadata_is_rejected(self):
        program = Program(
            methods=[
                Method(
                    name="forward",
                    graph=Graph(nodes=[]),
                    mutable_buffers=[MutableBufferSpec(name="state", fqn="state")],
                )
            ]
        )

        with self.assertRaisesRegex(ValueError, "missing tensor metadata"):
            _validate_merged_program(program, {})

    def test_unresolved_graph_reference_is_rejected(self):
        program = Program(
            methods=[
                Method(
                    name="forward",
                    graph=Graph(nodes=[], outputs=["undefined"]),
                )
            ]
        )

        with self.assertRaisesRegex(ValueError, "unresolved value reference"):
            _validate_merged_program(program, {})


class DelegateContractTest(unittest.TestCase):
    """One delegate is not the same as an identity wrapper around one delegate.

    Real partial delegations are awkward to construct -- they need an op the
    partitioner rejects sitting beside one it claims -- and the outer-graph shapes
    that lose semantics need no ops at all, so drive the check directly.
    """

    def _graph_module(
        self,
        outputs: int = 1,
        residual: bool = False,
        passthrough: bool = False,
        order: list[int] | None = None,
        drop_input: bool = False,
        stray_getitem: bool = False,
        reuse_output: bool = False,
        literal_output: bool = False,
    ) -> torch.fx.GraphModule:
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        y = graph.placeholder("y")
        lowered = graph.get_attr("lowered_module_0")
        args = (lowered, x) if drop_input else (lowered, x, y)
        call = graph.call_function(executorch_call_delegate, args)

        indices = order if order is not None else list(range(outputs))
        leaves = [graph.call_function(operator.getitem, (call, i)) for i in indices]
        if residual:
            leaves[0] = graph.call_function(torch.ops.aten.relu.default, (leaves[0],))
        if stray_getitem:
            # Rooted in another node rather than the delegate call.
            leaves[0] = graph.call_function(operator.getitem, (leaves[0], 0))
        if reuse_output:
            # Reusing one Node is distinct from creating two getitem Nodes with
            # the same index: Node.all_input_nodes collapses this duplicate.
            leaves.append(leaves[0])
        if literal_output:
            # Literals do not appear in Node.all_input_nodes at all.
            leaves.append(7)
        if passthrough:
            leaves.insert(0, x)

        graph.output(tuple(leaves))
        # GraphModule copies attrs its get_attr nodes name out of the root and
        # rejects ones the root lacks, so supply it via a dict root.
        return torch.fx.GraphModule({"lowered_module_0": nn.Module()}, graph)

    def _check(self, graph_module):
        _check_delegate_contract(graph_module, ["x", "y"], "forward")

    def test_identity_wrapper_is_accepted(self):
        self._check(self._graph_module())

    def test_multi_output_identity_projection_is_accepted(self):
        self._check(self._graph_module(outputs=3))

    def test_residual_op_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "did not fully delegate") as ctx:
            self._check(self._graph_module(residual=True))
        # The message has to name the op, or the failure is unactionable.
        self.assertIn("relu", str(ctx.exception))

    def test_passthrough_output_is_rejected(self):
        # Needs no op, so a residual-op scan alone would let it through and the
        # packaged program would quietly lose that output.
        with self.assertRaisesRegex(
            ValueError, "does not come from the native delegate"
        ):
            self._check(self._graph_module(passthrough=True))

    def test_swapped_outputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "in order"):
            self._check(self._graph_module(order=[1, 0]))

    def test_duplicated_output_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "in order"):
            self._check(self._graph_module(order=[0, 0]))

    def test_reused_output_node_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "in order"):
            self._check(self._graph_module(reuse_output=True))

    def test_literal_output_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "returns literal 7"):
            self._check(self._graph_module(literal_output=True))

    def test_output_gap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "in order"):
            self._check(self._graph_module(order=[0, 2]))

    def test_getitem_not_rooted_in_delegate_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "indexes something other than"):
            self._check(self._graph_module(stray_getitem=True))

    def test_dropped_public_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not pass its inputs"):
            self._check(self._graph_module(drop_input=True))


class ConstantNamespaceTest(unittest.TestCase):
    def _scalar_shift(self, offset: float):
        class Shift(nn.Module):
            def forward(self, x):
                return x + offset

        return torch.export.export(Shift(), (torch.randn(2, 4),))

    def _read(self, native) -> tuple[Program, dict[str, torch.Tensor]]:
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.ptn")
            native.save(path)
            ptg, constants = read_ptn(path)
        return deserialize_program(ptg), constants

    def _lifted_keys(self, program: Program, method_name: str) -> list[str]:
        (method,) = [m for m in program.methods if m.name == method_name]
        return [c.data_key for c in method.constants or [] if "lifted" in c.data_key]

    def test_distinct_lifted_constants_are_namespaced(self):
        programs = {"a": self._scalar_shift(1.0), "b": self._scalar_shift(2.0)}
        native = to_native(programs)
        self.assertEqual(native.methods, {"a", "b"})
        program, constants = self._read(native)
        (a_key,) = self._lifted_keys(program, "a")
        (b_key,) = self._lifted_keys(program, "b")
        self.assertEqual(a_key, "a/_lifted_tensor_constant0")
        self.assertEqual(b_key, "b/_lifted_tensor_constant0")
        torch.testing.assert_close(
            constants[a_key], torch.full_like(constants[a_key], 1.0), rtol=0, atol=0
        )
        torch.testing.assert_close(
            constants[b_key], torch.full_like(constants[b_key], 2.0), rtol=0, atol=0
        )

    def test_identical_lifted_constants_dedup_on_save(self):
        programs = {"a": self._scalar_shift(1.0), "b": self._scalar_shift(1.0)}
        native = to_native(programs)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.ptn")
            native.save(path)
            ptg, constants = read_ptn(path)
            with zipfile.ZipFile(path) as pkg:
                owners = _safetensors_keys(pkg.read(SAFETENSORS_ENTRY))
                aliases = json.loads(pkg.read(ALIASES_ENTRY))

        program = deserialize_program(ptg)
        (a_key,) = self._lifted_keys(program, "a")
        (b_key,) = self._lifted_keys(program, "b")
        self.assertEqual(a_key, "a/_lifted_tensor_constant0")
        self.assertEqual(b_key, "b/_lifted_tensor_constant0")
        self.assertEqual(owners, {a_key})
        self.assertEqual(aliases, {b_key: a_key})
        self.assertIs(constants[a_key], constants[b_key])

    def test_save_leaves_imports_to_a_base(self):
        native = to_native(
            {"a": torch.export.export(nn.Linear(4, 4), (torch.randn(1, 4),))}
        )
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.ptn")
            native.save(path, imports={"a/weight": "token_embd.weight"})
            self.assertEqual(read_imports(path), {"a/weight": "token_embd.weight"})
            _, constants = read_ptn(path, allow_imports=True)
            self.assertEqual(set(constants), {"a/bias"})
            with self.assertRaisesRegex(ValueError, "not an immutable constant"):
                native.save(path, imports={"a/missing": "token_embd.weight"})
            with self.assertRaises(TypeError):
                native.save(path, imports=[])

    def test_save_checks_shared_mutable_storage_before_leaving_imports(self):
        class Buffers(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.ones(4))
                self.register_buffer("state", torch.zeros(4))

            def forward(self, x):
                self.state.add_(x)
                return self.state + self.weight

        native = to_native(torch.export.export(Buffers(), (torch.randn(4),)))
        keys = sorted(native._constants)
        source = torch.arange(8, dtype=torch.float32)
        shared = NativeProgramManager(
            native._ptg, {keys[0]: source[:4], keys[1]: source[2:6]}
        )
        immutable = next(key for key in keys if not key.startswith("state/"))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.ptn")
            with self.assertRaisesRegex(ValueError, "share source storage"):
                shared.save(path, imports={immutable: "token_embd.weight"})
            self.assertFalse(os.path.exists(path))

    def test_distinct_parameters_are_namespaced(self):
        programs = {
            "a": torch.export.export(nn.Linear(4, 4), (torch.randn(1, 4),)),
            "b": torch.export.export(nn.Linear(4, 4), (torch.randn(1, 4),)),
        }
        program, constants = self._read(to_native(programs))
        self.assertEqual(set(constants), {"a/weight", "a/bias", "b/weight", "b/bias"})
        for method in program.methods:
            self.assertEqual(
                {c.data_key for c in method.constants},
                {f"{method.name}/weight", f"{method.name}/bias"},
            )
            for key, tensor in programs[method.name].state_dict.items():
                torch.testing.assert_close(constants[f"{method.name}/{key}"], tensor)

    def test_existing_immutable_key_is_also_namespaced(self):
        class ConstWithBuffer(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.ones(4))
                self.register_buffer("forward/weight", torch.zeros(4))

            def forward(self, x):
                return x + self.weight + self.get_buffer("forward/weight")

        ep = torch.export.export(ConstWithBuffer(), (torch.randn(4),))
        program, constants = self._read(to_native(ep))
        self.assertEqual(set(constants), {"forward/weight", "forward/forward/weight"})
        self.assertEqual(
            {c.data_key for c in program.methods[0].constants}, set(constants)
        )
        torch.testing.assert_close(constants["forward/weight"], torch.ones(4))
        torch.testing.assert_close(constants["forward/forward/weight"], torch.zeros(4))

    def test_mutable_key_is_namespaced_as_state(self):
        class ConstWithMutableBuffer(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.ones(4))
                self.register_buffer("forward/weight", torch.zeros(4))

            def forward(self, x):
                buffer = self.get_buffer("forward/weight")
                buffer.add_(x)
                return buffer + self.weight

        ep = torch.export.export(ConstWithMutableBuffer(), (torch.randn(4),))
        _, constants = self._read(to_native(ep))
        self.assertEqual(set(constants), {"forward/weight", "state/forward/weight"})
        torch.testing.assert_close(constants["forward/weight"], torch.ones(4))
        torch.testing.assert_close(constants["state/forward/weight"], torch.zeros(4))

    def test_zero_initialized_mutable_buffer_is_namespaced_as_state(self):
        program, constants = self._read(
            to_native(
                self._buffer_program(torch.zeros(4), mutate=True, persistent=False)
            )
        )
        self.assertEqual(constants, {})
        (method,) = program.methods
        self.assertEqual([b.fqn for b in method.mutable_buffers], ["state/shared"])
        self.assertEqual(self._mutation_targets(method), ["state/shared"])

    def _mutation_targets(self, method: Method) -> list[str]:
        return [
            spec.target
            for spec in method.output_specs or []
            if spec.kind == OutputKind.BUFFER_MUTATION
        ]

    def _buffer_program(self, buffer, mutate, key="shared", persistent=True):
        class Buffer(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(key, buffer, persistent=persistent)

            def forward(self, x):
                value = self.get_buffer(key)
                if mutate:
                    value.add_(x)
                return x + value

        return torch.export.export(Buffer(), (torch.ones(4),))

    def test_namespaced_keys_from_different_methods_must_not_collide(self):
        programs = {
            "a": self._buffer_program(torch.ones(4), mutate=False, key="b/shared"),
            "a/b": self._buffer_program(torch.ones(4), mutate=False),
        }
        with self.assertRaisesRegex(ValueError, "namespaced constant keys"):
            to_native(programs)

    def test_mutable_buffer_stays_shared_with_read_only_method(self):
        shared = torch.zeros(4)
        programs = {
            "read": self._buffer_program(shared, mutate=False),
            "update": self._buffer_program(shared, mutate=True),
        }
        program, constants = self._read(to_native(programs))
        self.assertEqual(set(constants), {"state/shared"})
        torch.testing.assert_close(constants["state/shared"], shared)
        for method in program.methods:
            (constant,) = method.constants
            self.assertEqual(constant.data_key, "state/shared")
            self.assertEqual(constant.mutated, method.name == "update")
            self.assertEqual(
                self._mutation_targets(method),
                ["state/shared"] if method.name == "update" else [],
            )

    def test_non_persistent_reader_uses_persistent_writer_data(self):
        shared = torch.arange(4.0)
        programs = {
            "read": self._buffer_program(shared, mutate=False, persistent=False),
            "write": self._buffer_program(shared, mutate=True),
        }
        program, constants = self._read(to_native(programs))
        torch.testing.assert_close(constants["state/shared"], shared)
        for method in program.methods:
            self.assertFalse(method.mutable_buffers)
            (constant,) = method.constants
            self.assertEqual(constant.data_key, "state/shared")

    def test_rejects_data_backed_reader_of_zero_initialized_state(self):
        programs = {
            "read": self._buffer_program(torch.zeros(4), mutate=False),
            "write": self._buffer_program(
                torch.zeros(4), mutate=True, persistent=False
            ),
        }
        with self.assertRaisesRegex(
            ValueError, "state/shared.*zero-initialized.*data-backed"
        ):
            to_native(programs)

    def test_non_persistent_reader_preserves_buffer_layout(self):
        shared = torch.zeros(4, 2).t()
        programs = {
            "read": self._buffer_program(shared, mutate=False, persistent=False),
            "write": self._buffer_program(shared, mutate=True, persistent=False),
        }
        native = to_native(programs)
        program, constants = self._read(native)
        self.assertEqual(constants, {})
        for method in program.methods:
            (buffer,) = method.mutable_buffers
            graph = native.lowered_program(method.name).graph
            node = next(n for n in graph.nodes if n.name == buffer.name)
            meta = next(
                v.meta for v in method.graph.tensor_values if v.name == buffer.name
            )
            self.assertEqual(meta.dim_order, list(node.meta["val"].dim_order()))

    def test_write_only_buffer_shared_with_reader(self):
        class Write(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("shared", torch.zeros(4), persistent=False)

            def forward(self, x):
                self.shared.copy_(x + x)
                return ()

        programs = {
            "write": torch.export.export(Write(), (torch.ones(4),)),
            "read": self._buffer_program(
                torch.zeros(4), mutate=False, persistent=False
            ),
        }
        program, constants = self._read(to_native(programs))
        self.assertEqual(constants, {})
        for method in program.methods:
            self.assertEqual([b.fqn for b in method.mutable_buffers], ["state/shared"])
        methods = {m.name: m for m in program.methods}
        (write,) = methods["write"].output_specs
        self.assertEqual(write.kind, OutputKind.BUFFER_MUTATION)
        self.assertEqual(write.target, "state/shared")
        (read,) = methods["read"].output_specs
        self.assertEqual(read.kind, OutputKind.USER_OUTPUT)

    def test_reader_keeps_unrelated_non_persistent_constants(self):
        class Read(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("shared", torch.zeros(4), persistent=False)
                self.register_buffer("bias", torch.ones(4), persistent=False)

            def forward(self, x):
                return x + self.shared + self.bias

        programs = {
            "read": torch.export.export(Read(), (torch.ones(4),)),
            "write": self._buffer_program(
                torch.zeros(4), mutate=True, persistent=False
            ),
        }
        program, constants = self._read(to_native(programs))
        self.assertEqual(set(constants), {"read/bias"})
        for method in program.methods:
            self.assertEqual([b.fqn for b in method.mutable_buffers], ["state/shared"])

    def test_conflicting_mutable_buffer_values_are_rejected(self):
        programs = {
            "read": self._buffer_program(torch.ones(4), mutate=False),
            "update": self._buffer_program(torch.zeros(4), mutate=True),
        }
        with self.assertRaisesRegex(
            ValueError, "constant 'state/shared' differs between methods"
        ):
            to_native(programs)


class MutableBufferDedupTest(unittest.TestCase):
    def test_batch_norm_statistics_mutated_by_another_method(self):
        class Classifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 4, 3)
                self.bn = nn.BatchNorm2d(4)

            def forward(self, x):
                return self.bn(self.conv(x))

        class Update(nn.Module):
            def __init__(self, bn):
                super().__init__()
                self.bn = bn

            def forward(self, x):
                self.bn.running_mean.add_(x)
                return self.bn.running_mean + 1

        model = Classifier().eval()
        native = to_native(
            {
                "predict": torch.export.export(model, (torch.randn(1, 3, 8, 8),)),
                "update": torch.export.export(Update(model.bn), (torch.ones(4),)),
            }
        )
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "model.ptn")
            native.save(path)
            with zipfile.ZipFile(path) as package:
                program = deserialize_program(package.read(PTG_ENTRY))
        predict = next(method for method in program.methods if method.name == "predict")
        self.assertTrue(
            any("batch_norm" in (node.target or "") for node in predict.graph.nodes)
        )

    def test_identical_mutable_buffers_stay_separate(self):
        """Equal bytes must not make two independently mutable buffers one.

        Both start as zeros, so content dedup would alias them and a write to one
        would show up in the other.
        """

        class TwoCounters(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("a", torch.zeros(4))
                self.register_buffer("b", torch.zeros(4))

            def forward(self, x):
                self.a.add_(x)
                self.b.add_(x * 2)
                return self.a + self.b

        ep = torch.export.export(TwoCounters(), (torch.ones(4),))
        native = to_native(ep)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.ptn")
            native.save(path)
            with zipfile.ZipFile(path) as pkg:
                entries = set(pkg.namelist())
                owners = _safetensors_keys(pkg.read(SAFETENSORS_ENTRY))
                aliases = (
                    json.loads(pkg.read(ALIASES_ENTRY))
                    if ALIASES_ENTRY in entries
                    else {}
                )

        mutable = {k for k in owners | set(aliases) if k.endswith(("a", "b"))}
        self.assertEqual(len(mutable), 2, f"expected both buffers, got {mutable}")
        self.assertFalse(
            set(aliases) & mutable, f"a mutable buffer was aliased: {aliases}"
        )


class SamplesTest(unittest.TestCase):
    def test_samples_round_trip_on_saved_package(self):
        model = nn.Linear(8, 4)
        prefill_x, decode_x = torch.randn(2, 8), torch.randn(1, 8)
        native = to_native(
            {
                "prefill": torch.export.export(model, (prefill_x,)),
                "decode": torch.export.export(model, (decode_x,)),
            }
        )
        golden = {
            "golden": SampleSet(
                [
                    Sample(
                        [
                            Call("prefill", [prefill_x], [model(prefill_x).detach()]),
                            Call("decode", [decode_x], [model(decode_x).detach()]),
                        ]
                    )
                ],
                tol=(1e-5, 1e-5),
            ),
            "calib": SampleSet([Sample([Call("prefill", [prefill_x])])]),
        }
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "m.ptn")
            native.save(path)
            with zipfile.ZipFile(path) as pkg:
                program = {n: pkg.read(n) for n in pkg.namelist()}
            for name, samples in golden.items():
                write_samples(path, name, samples)
            with zipfile.ZipFile(path) as pkg:
                self.assertEqual({n: pkg.read(n) for n in program}, program)
            read = read_samples(path)
        self.assertEqual(read.keys(), golden.keys())
        for key, expected in golden.items():
            self.assertEqual(read[key].tol, expected.tol)
            for got, want in zip(read[key].samples, expected.samples, strict=True):
                for got_call, want_call in zip(got.calls, want.calls, strict=True):
                    self.assertEqual(got_call.method, want_call.method)
                    torch.testing.assert_close(
                        got_call.inputs, want_call.inputs, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        got_call.outputs, want_call.outputs, rtol=0, atol=0
                    )


class MetadataTest(unittest.TestCase):
    def _save(self, td: str, metadata) -> str:
        path = os.path.join(td, "m.ptn")
        model = nn.Linear(8, 4)
        program = torch.export.export(model, (torch.randn(2, 8),))
        to_native(program, metadata=metadata).save(path)
        return path

    def test_metadata_round_trips(self):
        metadata = {
            "get_n_caches": 2,
            "get_windows": [0, 4096],
            "rope_theta": 5e5,
            "tied": True,
            "arch": "llama",
        }
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(read_metadata(self._save(td, metadata)), metadata)

    def test_no_metadata_writes_no_member(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._save(td, None)
            with zipfile.ZipFile(path) as pkg:
                self.assertNotIn(METADATA_ENTRY, pkg.namelist())
            self.assertEqual(read_metadata(path), {})

    def test_invalid_metadata_is_rejected(self):
        program = torch.export.export(nn.Linear(8, 4), (torch.randn(2, 8),))
        for metadata in (
            {"": 1},
            {"nested": [[1]]},
            {"tensor": torch.tensor([1])},
            {"none": None},
        ):
            with self.subTest(metadata=metadata), self.assertRaises(TypeError):
                to_native(program, metadata=metadata)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            to_native(program, metadata={"nan": float("nan")})


class PackageDeterminismTest(unittest.TestCase):
    def test_identical_exports_write_identical_files(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(8, 8)
                self.register_buffer("a", torch.ones(8))
                self.register_buffer("b", torch.ones(8))

            def forward(self, x):
                return self.linear(x) + self.a + self.b

        x = torch.randn(2, 8)
        golden = SampleSet([Sample([Call("forward", [x])])])
        for metadata in (None, {"get_windows": [0, 8], "arch": "llama"}):
            digests = []
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as td:
                # Saved an hour apart: no writer clock may reach the bytes.
                for i, now in enumerate((1.7e9, 1.7e9 + 3600)):
                    torch.manual_seed(0)
                    ep = torch.export.export(Model().eval(), (x,))
                    path = os.path.join(td, f"{i}.ptn")
                    with mock.patch("time.time", return_value=now):
                        to_native(ep, metadata=metadata).save(path)
                        write_samples(path, "golden", golden)
                    with open(path, "rb") as f:
                        digests.append(hashlib.sha256(f.read()).hexdigest())
                self.assertEqual(digests[0], digests[1])

    def test_buffer_access_order_does_not_reach_the_program(self):
        # Gemma 4 computes one rotary table per layer type in the iteration
        # order of a set of strings, which follows the process's hash seed;
        # strict export lifts the buffers it reads in that order.
        class PerTypeTables(nn.Module):
            def __init__(self, order):
                super().__init__()
                self.order = order
                self.register_buffer("full_inv_freq", torch.rand(4), persistent=False)
                self.register_buffer(
                    "sliding_inv_freq", torch.rand(4), persistent=False
                )
                self.linear = nn.Linear(4, 4)

            def forward(self, x):
                tables = {k: getattr(self, f"{k}_inv_freq") for k in self.order}
                return self.linear(x * tables["sliding"]) + x * tables["full"]

        x = torch.randn(2, 4)
        for strict in (False, True):
            programs = []
            for order in (("full", "sliding"), ("sliding", "full")):
                torch.manual_seed(0)
                ep = torch.export.export(
                    PerTypeTables(order).eval(), (x,), strict=strict
                )
                with tempfile.TemporaryDirectory() as td:
                    path = os.path.join(td, "m.ptn")
                    to_native(ep).save(path)
                    with zipfile.ZipFile(path) as pkg:
                        programs.append(pkg.read(PTG_ENTRY))
            with self.subTest(strict=strict):
                self.assertEqual(programs[0], programs[1])


if __name__ == "__main__":
    unittest.main()
