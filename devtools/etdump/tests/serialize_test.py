# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import difflib
import json
import math
import struct
import unittest
from pprint import pformat
from typing import List

import executorch.devtools.etdump.schema_flatcc as flatcc

from executorch.devtools.etdump.serialize import (
    deserialize_from_etdump_flatcc,
    serialize_to_etdump_flatcc,
)
from executorch.exir._serialize._dataclass import _DataclassEncoder


def diff_jsons(a: str, b: str) -> List[str]:
    data_a = json.loads(a)
    data_b = json.loads(b)

    return list(
        difflib.unified_diff(pformat(data_a).splitlines(), pformat(data_b).splitlines())
    )


def get_sample_etdump_flatcc() -> flatcc.ETDumpFlatCC:
    return flatcc.ETDumpFlatCC(
        version=0,
        run_data=[
            flatcc.RunData(
                name="test_block",
                bundled_input_index=-1,
                allocators=[
                    flatcc.Allocator(
                        name="test_allocator",
                    )
                ],
                events=[
                    flatcc.Event(
                        profile_event=flatcc.ProfileEvent(
                            name="test_profile_event",
                            chain_index=1,
                            instruction_id=1,
                            delegate_debug_id_str="",
                            delegate_debug_id_int=-1,
                            delegate_debug_metadata=bytes(),
                            start_time=1001,
                            end_time=2002,
                        ),
                        allocation_event=None,
                        debug_event=None,
                    ),
                    flatcc.Event(
                        profile_event=flatcc.ProfileEvent(
                            name="test_profile_event_delegated",
                            chain_index=1,
                            instruction_id=1,
                            delegate_debug_id_str="",
                            delegate_debug_id_int=13,
                            delegate_debug_metadata=bytes(),
                            start_time=1001,
                            end_time=2002,
                        ),
                        allocation_event=None,
                        debug_event=None,
                    ),
                    flatcc.Event(
                        profile_event=None,
                        allocation_event=flatcc.AllocationEvent(
                            allocator_id=1,
                            allocation_size=8,
                        ),
                        debug_event=None,
                    ),
                    flatcc.Event(
                        profile_event=None,
                        allocation_event=None,
                        debug_event=flatcc.DebugEvent(
                            name="test_debug_event",
                            chain_index=1,
                            instruction_id=0,
                            delegate_debug_id_str="56",
                            delegate_debug_id_int=-1,
                            debug_entry=flatcc.Value(
                                val=flatcc.ValueType.TENSOR.value,
                                tensor=flatcc.Tensor(
                                    scalar_type=flatcc.ScalarType.INT,
                                    sizes=[1],
                                    strides=[1],
                                    offset=12345,
                                ),
                                tensor_list=flatcc.TensorList(
                                    [
                                        flatcc.Tensor(
                                            scalar_type=flatcc.ScalarType.INT,
                                            sizes=[1],
                                            strides=[1],
                                            offset=12345,
                                        )
                                    ]
                                ),
                                int_value=flatcc.Int(1),
                                float_value=flatcc.Float(1.0),
                                double_value=flatcc.Double(1.0),
                                bool_value=flatcc.Bool(False),
                                output=flatcc.Bool(True),
                            ),
                        ),
                    ),
                ],
            )
        ],
    )


class TestSerializeFlatCC(unittest.TestCase):
    def test_serialize(self) -> None:
        import json

        program = get_sample_etdump_flatcc()

        flatcc_from_py = serialize_to_etdump_flatcc(program)
        deserialized_obj = deserialize_from_etdump_flatcc(
            flatcc_from_py, size_prefixed=False
        )
        self.assertEqual(
            program,
            deserialized_obj,
            msg="\n".join(
                diff_jsons(
                    json.dumps(program, cls=_DataclassEncoder, indent=4),
                    json.dumps(deserialized_obj, cls=_DataclassEncoder, indent=4),
                )
            ),
        )

    def test_serialize_non_finite_floats(self) -> None:
        program = get_sample_etdump_flatcc()
        debug_entry = program.run_data[0].events[3].debug_event.debug_entry
        debug_entry.float_value = flatcc.Float(float("inf"))
        debug_entry.double_value = flatcc.Double(float("-inf"))

        deserialized_obj = deserialize_from_etdump_flatcc(
            serialize_to_etdump_flatcc(program), size_prefixed=False
        )
        self.assertEqual(program, deserialized_obj)

        debug_entry.double_value = flatcc.Double(float("nan"))
        deserialized_obj = deserialize_from_etdump_flatcc(
            serialize_to_etdump_flatcc(program), size_prefixed=False
        )
        deserialized_entry = deserialized_obj.run_data[0].events[3].debug_event
        self.assertTrue(
            math.isnan(deserialized_entry.debug_entry.double_value.double_val)
        )

    def test_size_prefixed_metadata(self) -> None:
        program = get_sample_etdump_flatcc()
        events = program.run_data[0].events
        assert events is not None
        present = events[0].profile_event
        absent = events[1].profile_event
        assert present is not None and absent is not None
        present.delegate_debug_metadata = bytes(range(256)) * 4
        present.name = "délegate"
        absent.delegate_debug_metadata = None
        absent.delegate_debug_id_str = None
        program.run_data.append(
            flatcc.RunData(
                name="empty_run", bundled_input_index=-1, allocators=None, events=[]
            )
        )
        data = serialize_to_etdump_flatcc(program)
        prefixed_data = struct.pack("<I", len(data)) + data
        self.assertEqual(deserialize_from_etdump_flatcc(prefixed_data), program)

    def test_invalid_buffer_header(self) -> None:
        data = serialize_to_etdump_flatcc(get_sample_etdump_flatcc())
        with self.assertRaisesRegex(ValueError, "identifier"):
            deserialize_from_etdump_flatcc(
                data[:4] + b"WRNG" + data[8:], size_prefixed=False
            )
        with self.assertRaisesRegex(ValueError, "size prefix"):
            deserialize_from_etdump_flatcc(struct.pack("<I", len(data) + 1) + data)
        with self.assertRaisesRegex(ValueError, "root offset"):
            deserialize_from_etdump_flatcc(bytes(4) + data[4:], size_prefixed=False)
