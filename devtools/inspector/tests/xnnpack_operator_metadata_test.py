# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import json
import unittest
from unittest.mock import patch

from executorch.devtools.etdump import schema_flatcc as flatcc
from executorch.devtools.inspector import _inspector, Inspector
from executorch.devtools.inspector.xnnpack_operator_metadata import (
    parse_xnnpack_operator_delegate_metadata,
    parse_xnnpack_operator_metadata,
    SCHEMA,
)


def payload(rows=2):
    return {
        "schema": SCHEMA,
        "schema_version": 1,
        "operator_id": 3,
        "runtime_index": 4,
        "inputs": [
            {
                "value_id": 7,
                "shape": [rows, 16],
                "datatype": 9,
                "datatype_name": "qdint8",
            },
            None,
        ],
        "outputs": [
            {
                "value_id": 10,
                "shape": [rows, 32],
                "datatype": 1,
                "datatype_name": "fp32",
            }
        ],
    }


class XNNPackOperatorMetadataTest(unittest.TestCase):
    def test_decode_bytes_bytearray_and_string(self):
        expected = payload()
        encoded = json.dumps(expected)
        for value in (encoded, encoded.encode(), bytearray(encoded.encode())):
            with self.subTest(value_type=type(value)):
                self.assertEqual(parse_xnnpack_operator_metadata(value), expected)

    def test_preserves_missing_samples_and_changing_shapes(self):
        samples = [payload(2), None, payload(4), payload(2)]
        decoded = parse_xnnpack_operator_delegate_metadata(
            [json.dumps(sample).encode() if sample else b"" for sample in samples]
        )
        self.assertEqual(decoded["xnnpack_operator_metadata"], samples)

    def test_timing_only_and_other_delegates(self):
        for samples in ([], [b""], [b"", b"not json"], [b"\xff"], [b'{"inputs":[]}']):
            self.assertEqual(parse_xnnpack_operator_delegate_metadata(samples), {})

    def test_accepts_scalar_zero_dimension_and_new_dtype(self):
        for shape in ([], [0, 16]):
            expected = payload()
            expected["inputs"][0].update(
                shape=shape, datatype=123, datatype_name="future_dtype"
            )
            self.assertEqual(
                parse_xnnpack_operator_metadata(json.dumps(expected)), expected
            )

    def test_rejects_corrupted_own_metadata(self):
        truncated = json.dumps(payload())[:-1]
        invalid_utf8 = b'{"schema":"' + SCHEMA.encode() + b'","note":"\xff"}'
        for sample in (
            truncated,
            truncated.encode(),
            bytearray(truncated.encode()),
            invalid_utf8,
            bytearray(invalid_utf8),
        ):
            for samples in ([sample], [json.dumps(payload()), sample]):
                with self.subTest(sample=sample, samples=len(samples)):
                    with self.assertRaisesRegex(ValueError, "Malformed XNNPACK"):
                        parse_xnnpack_operator_delegate_metadata(samples)

    def test_rejects_unsupported_versions_and_malformed_own_metadata(self):
        invalid = []
        for key, value in (
            ("schema_version", 2),
            ("schema_version", True),
            ("runtime_index", -1),
            ("operator_id", "3"),
            ("inputs", None),
        ):
            sample = payload()
            sample[key] = value
            invalid.append(sample)
        for key, value in (
            ("shape", [-1]),
            ("shape", [True]),
            ("datatype", "fp32"),
            ("datatype_name", None),
            ("value_id", -1),
        ):
            sample = payload()
            sample["inputs"][0][key] = value
            invalid.append(sample)
        for sample in invalid:
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                parse_xnnpack_operator_delegate_metadata([json.dumps(sample)])
        with self.assertRaises(ValueError):
            parse_xnnpack_operator_metadata('{"schema":"another.backend"}')

    def test_inspector_keeps_event_and_sample_association(self):
        runs = []
        expected = [payload(2), None, payload(4), payload(2)]
        for index, sample in enumerate(expected):
            events = []
            for instruction in (0, 1):
                metadata = copy.deepcopy(sample)
                if metadata:
                    metadata["operator_id"] += instruction
                events.append(
                    flatcc.Event(
                        profile_event=flatcc.ProfileEvent(
                            name="",
                            chain_index=0,
                            instruction_id=instruction,
                            delegate_debug_id_int=-1,
                            delegate_debug_id_str="FullyConnected #1",
                            delegate_debug_metadata=(
                                json.dumps(metadata).encode() if metadata else None
                            ),
                            start_time=index * 100,
                            end_time=index * 100 + 10,
                        ),
                        allocation_event=None,
                        debug_event=None,
                    )
                )
            runs.append(
                flatcc.RunData(
                    name="Execute", bundled_input_index=-1, allocators=[], events=events
                )
            )
        dump = flatcc.ETDumpFlatCC(version=0, run_data=runs)
        with patch.object(_inspector, "gen_etdump_object", return_value=dump):
            inspector = Inspector(
                etdump_path="unused.etdp",
                delegate_metadata_parser=parse_xnnpack_operator_delegate_metadata,
            )
        events = inspector.event_blocks[0].events
        self.assertEqual(len(events), 2)
        for instruction, event in enumerate(events):
            samples = event.delegate_debug_metadatas["xnnpack_operator_metadata"]
            self.assertEqual(len(samples), len(event.perf_data.raw))
            self.assertEqual(len(samples), len(event.start_time))
            self.assertEqual(
                [
                    sample["outputs"][0]["shape"] if sample else None
                    for sample in samples
                ],
                [[2, 32], None, [4, 32], [2, 32]],
            )
            self.assertEqual(samples[0]["operator_id"], 3 + instruction)
