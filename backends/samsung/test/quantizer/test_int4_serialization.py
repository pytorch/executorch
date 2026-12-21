# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import types
import unittest
from unittest import mock

import executorch.backends.samsung.builders  # noqa: F401  (before the schema)
import numpy as np
import torch
from executorch.backends.samsung.serialization import enn_graph_schema
from executorch.backends.samsung.serialization.enn_graph_schema import EnnGraph
from executorch.backends.samsung.utils.constants import QuantConstants

KEY = QuantConstants.QUANT_KEY
INT4_QPARAMS = {
    KEY.scale: [0.1],
    KEY.zero_point: [0],
    KEY.quant_min: -8,
    KEY.quant_max: 7,
    KEY.quant_dtype: torch.int8,
}


class _Tensor:
    def __init__(self, name, shape, data_type, layout):
        self.data_type = data_type
        self.q_dtype = None
        self.data = None

    def AddQuantizeParam(self, q_dtype, scales, zero_points):
        self.q_dtype = q_dtype

    def AddData(self, data):
        self.data = data


class _Graph:
    def Init(self):
        pass

    def DefineTensor(self, tensor):
        self.tensor = tensor
        return 0


def _unpack(packed: np.ndarray, numel: int) -> torch.Tensor:
    """Inverse of EnnGraph._pack_int4: low nibble first, sign-extended."""
    flat = torch.from_numpy(packed).to(torch.int64)
    values = torch.stack([flat & 0xF, flat >> 4], dim=-1).reshape(-1)[:numel]
    return torch.where(values > 7, values - 16, values)


class TestInt4Serialization(unittest.TestCase):
    def _define(self, data, pack_int4: bool, shape=(4, 6)):
        wrapper = types.SimpleNamespace(
            PyEnnGraphWrapper=_Graph, PyEnnTensorWrapper=_Tensor
        )
        with mock.patch.object(enn_graph_schema, "PyGraphWrapper", wrapper):
            graph = EnnGraph(pack_int4=pack_int4)
            graph.define_tensor(
                "w", list(shape), "FLOAT32", "CONSTANT", data, dict(INT4_QPARAMS)
            )
        return graph.graph.tensor

    def test_int4_range_is_int8_unless_packing_is_requested(self):
        tensor = self._define(torch.randn(4, 6) * 0.3, pack_int4=False)
        self.assertEqual((tensor.data_type, tensor.q_dtype), ("INT8", "AINT8"))
        self.assertEqual(tensor.data.size, 24)

    def test_float_and_integer_data_are_packed_alike(self):
        values = torch.randint(-8, 8, (4, 6), dtype=torch.int8)
        for data in (values.float() * 0.1, values):
            with self.subTest(dtype=data.dtype):
                tensor = self._define(data, pack_int4=True)
                self.assertEqual((tensor.data_type, tensor.q_dtype), ("INT4", "AINT4"))
                self.assertEqual(tensor.data.size, 12)
                self.assertTrue(
                    torch.equal(_unpack(tensor.data, 24), values.long().reshape(-1))
                )

    def test_odd_rows_are_not_packed(self):
        tensor = self._define(torch.randn(4, 5) * 0.3, pack_int4=True, shape=(4, 5))
        self.assertEqual(tensor.data_type, "INT8")
        self.assertEqual(tensor.data.size, 20)


if __name__ == "__main__":
    unittest.main()
