# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The bounded off-graph KV autotune storage (``cuda_backend._offgraph_kv_storage``)
on a torch.cond branch's inputs, on CPU over hand-built Inductor graphs.

A branch is lowered as a subgraph whose inputs are buffers of its own, bound to
the operands of the parent graph's ``ir.Switch``. An input whose operand views
an off-graph KV storage is that storage (its kernels get the bounded example);
an input whose operand is anything else, a copy of the storage among them, is
not, so a buffer of the storage's byte size there is still rejected as a copy
(``_reject_offgraph_kv_storage_copy``)."""

import gc
import types
import unittest
import weakref

import torch
from executorch.backends.cuda import cuda_backend
from executorch.backends.cuda.passes.lower_offgraph_kv import OFFGRAPH_KV_FQN_PREFIX
from executorch.backends.cuda.triton.kernels.sdpa import AUTOTUNE_MAX_KV_LEN
from torch._inductor import ir
from torch._inductor.graph import GraphLowering
from torch._inductor.virtualized import V

ROWS = 2 * AUTOTUNE_MAX_KV_LEN
SHAPE = (ROWS, 1, 2, 72)  # an NVFP4 pool's [rows, columns, H_kv, D/2 + D/16] storage
STRIDE = (144, 144, 72, 1)


def _graph() -> GraphLowering:
    return GraphLowering(torch.fx.symbolic_trace(torch.nn.Identity()))


def _layout(size=SHAPE, stride=STRIDE, dtype=torch.uint8) -> ir.FixedLayout:
    return ir.FixedLayout(torch.device("cpu"), dtype, list(size), list(stride))


class BranchInputStorageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.parent = _graph()
        # the runtime-owned storage: a [1, rows, ...] constant declared without bytes
        storage = torch.empty((1, *SHAPE), dtype=torch.uint8)
        storage.untyped_storage().resize_(0)
        self.storage = storage
        self.parent.constants["c0"] = storage
        self.parent.allocated_constant_name["c0"] = f"{OFFGRAPH_KV_FQN_PREFIX}layer_3_k"
        with V.set_graph_handler(self.parent):
            self.constant = ir.ConstantBuffer(
                name="c0", layout=_layout((1, *SHAPE), (ROWS * 144, *STRIDE))
            )
            self.view = ir.ReinterpretView(data=self.constant, layout=_layout())
            # a copy of the storage: a buffer of its own, of the storage's bytes
            self.copy = ir.Buffer(name="buf_copy", layout=_layout())
        self.branch = self.parent.make_subgraph(
            torch.fx.symbolic_trace(torch.nn.Identity()), [], "false_graph_3"
        )

    def _switch(self, operands) -> list[ir.InputBuffer]:
        """A torch.cond of the parent whose branch takes ``operands``; the
        branch's inputs, bound to them by position (``graph_input_names``
        holds the placeholders' targets, ``graph_inputs`` their buffers, named
        with the branch's prefix)."""
        switch = object.__new__(ir.Switch)
        switch.branches = [types.SimpleNamespace(graph=self.branch)]
        switch.operands = operands
        self.parent.operations.append(switch)
        inputs = []
        with V.set_graph_handler(self.branch):
            for i, operand in enumerate(operands):
                target = f"arg{i}_1"
                buffer = ir.InputBuffer(
                    name=f"false_graph_3_{target}", layout=operand.get_layout()
                )
                self.branch.graph_input_names.append(target)
                self.branch.graph_inputs[target] = ir.TensorBox.create(buffer)
                inputs.append(buffer)
        return inputs

    def test_branch_input_of_the_storage_is_the_storage(self) -> None:
        (bound,) = self._switch([self.view])
        # the compile writes a branch's kernel calls with the root graph current;
        # the branch's own graph finds it too
        for graph in (self.parent, self.branch):
            with V.set_graph_handler(graph):
                self.assertIs(
                    cuda_backend._offgraph_kv_storage(bound, {}), self.storage
                )
                cuda_backend._reject_offgraph_kv_storage_copy(bound, {}, {})

    def test_branch_input_of_a_copy_is_rejected(self) -> None:
        # same dtype and byte size as the storage, but its operand is a copy
        storage_input, copy_input = self._switch([self.view, self.copy])
        for graph in (self.parent, self.branch):
            with V.set_graph_handler(graph):
                self.assertIs(
                    cuda_backend._offgraph_kv_storage(storage_input, {}), self.storage
                )
                self.assertIsNone(cuda_backend._offgraph_kv_storage(copy_input, {}))
                with self.assertRaisesRegex(
                    RuntimeError, "copies the off-graph KV storage"
                ):
                    cuda_backend._reject_offgraph_kv_storage_copy(copy_input, {}, {})

    def test_input_no_switch_binds_is_not_the_storage(self) -> None:
        # an input buffer of the storage's layout that no Switch of the graph binds
        self._switch([self.view])
        with V.set_graph_handler(self.branch):
            orphan = ir.InputBuffer(name="orphan", layout=_layout())
        with V.set_graph_handler(self.parent):
            self.assertIsNone(cuda_backend._offgraph_kv_storage(orphan, {}))
            with self.assertRaisesRegex(
                RuntimeError, "copies the off-graph KV storage"
            ):
                cuda_backend._reject_offgraph_kv_storage_copy(orphan, {}, {})

    def test_a_graph_without_a_cond_indexes_nothing(self) -> None:
        with V.set_graph_handler(self.branch):
            orphan = ir.InputBuffer(name="orphan", layout=_layout())
        index = {}
        with V.set_graph_handler(self.parent):
            self.assertIsNone(cuda_backend._offgraph_kv_storage(orphan, index))
        self.assertEqual(index[id(self.parent)][2], {})

    def test_the_index_keeps_no_graph_past_its_compile(self) -> None:
        # The branch-input index is the compile's (the bounded autotune
        # storage keeps it while it is entered), not the module's: once the
        # compile drops it, nothing keeps the root graph alive.
        (bound,) = self._switch([self.view])
        index = {}
        with V.set_graph_handler(self.parent):
            self.assertIs(cuda_backend._offgraph_kv_storage(bound, index), self.storage)
        self.assertIs(index[id(self.parent)][0], self.parent)
        root = weakref.ref(self.parent)
        del self.parent, self.branch, self.constant, self.view, self.copy
        del bound, index
        gc.collect()
        self.assertIsNone(root())


if __name__ == "__main__":
    unittest.main()
