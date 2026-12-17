# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import tempfile
import time
import unittest
import zipfile
from unittest import mock

import torch
from executorch.exir._serialize import _ptn
from executorch.exir._serialize._ptn import (
    accepts_annotations_version,
    ANNOTATIONS_ENTRY,
    read_annotations,
    write_ptn,
)

_ANNOTATIONS: dict[str, dict[str, object]] = {
    "llm": {
        "version": "0.1",
        "methods": {
            "forward": {"token_embd.weight": "forward/embed", "blk.0.inp": "add"}
        },
        "ties": {"output.weight": "token_embd.weight"},
    }
}


class PtnAnnotationsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.path: str = os.path.join(self._dir.name, "model.ptn")
        self._write()

    def _write(
        self,
        annotations: dict[str, dict[str, object]] | None = None,
        path: str | None = None,
    ) -> None:
        write_ptn(
            path or self.path,
            b"program",
            {"forward/embed": torch.ones(4, 2)},
            metadata={"get_max_seq_len": 8},
            annotations=annotations,
        )

    def tearDown(self) -> None:
        self._dir.cleanup()

    def _members(self) -> dict[str, bytes]:
        with zipfile.ZipFile(self.path) as pkg:
            return {name: pkg.read(name) for name in pkg.namelist()}

    def test_write_stores_the_member_last(self) -> None:
        self._write(_ANNOTATIONS)

        self.assertEqual(read_annotations(self.path), _ANNOTATIONS)
        with zipfile.ZipFile(self.path) as pkg:
            last = pkg.infolist()[-1]
        self.assertEqual(last.filename, ANNOTATIONS_ENTRY)
        self.assertEqual(last.compress_type, zipfile.ZIP_STORED)

    def test_write_ignores_the_order_names_were_added_in(self) -> None:
        reordered: dict[str, dict[str, object]] = {
            "llm": {
                "ties": {"output.weight": "token_embd.weight"},
                "methods": {
                    "forward": {
                        "blk.0.inp": "add",
                        "token_embd.weight": "forward/embed",
                    }
                },
                "version": "0.1",
            }
        }
        other = os.path.join(self._dir.name, "other.ptn")

        self._write(_ANNOTATIONS)
        self._write(reordered, other)

        with open(self.path, "rb") as a, open(other, "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_read_without_annotations_is_empty(self) -> None:
        self.assertEqual(read_annotations(self.path), {})

    def test_write_without_names_stores_no_member(self) -> None:
        self._write({})

        self.assertNotIn(ANNOTATIONS_ENTRY, self._members())

    def test_write_refuses_malformed_annotations(self) -> None:
        before = self._members()
        malformed: list[object] = [
            {"llm": {"version": "1", "methods": {}}},
            {"llm": {"version": "0.1.0", "methods": {}}},
            {"llm": {"version": "00.1", "methods": {}}},
            {"llm": {"version": 0.1, "methods": {}}},
            # The runtime parses each part into a uint32_t.
            {"llm": {"version": "4294967296.0", "methods": {}}},
            {"llm": {"version": "0.1", "methods": {}, "rows": "all"}},
            {"llm": {"version": "0.1"}},
            {"llm": {"version": "0.1", "methods": {"forward": {"blk.0.inp": 3}}}},
            {"llm": {"version": "0.1", "methods": {}, "ties": {"a": ""}}},
            {"llm": {"version": "0.1", "methods": {"": {"a": "b"}}}},
            # json.dumps would write both as "1", a duplicate key.
            {"llm": {"version": "0.1", "methods": {1: {"a": "b"}, "1": {"c": "d"}}}},
        ]

        for annotations in malformed:
            with self.subTest(annotations=annotations):
                with self.assertRaises((TypeError, ValueError)):
                    self._write(annotations)  # pyre-ignore[6]
        self.assertEqual(self._members(), before)

    def test_write_accepts_a_namespace_that_declares_a_method_by_name(self) -> None:
        vision: dict[str, dict[str, object]] = {
            "vision": {"version": "0.1", "methods": {"vision_encoder": {}}}
        }

        self._write(vision)

        self.assertEqual(read_annotations(self.path), vision)

    def test_accepts_an_older_minor_of_its_major(self) -> None:
        for version, supported, accepted in [
            ("0.1", "0.1", True),
            ("0.0", "0.1", True),
            ("10.3", "10.12", True),
            ("4294967295.0", "4294967295.1", True),
            ("0.2", "0.1", False),
            ("1.0", "0.1", False),
            ("0.1", "1.1", False),
        ]:
            with self.subTest(version=version, supported=supported):
                self.assertEqual(
                    accepts_annotations_version(version, supported), accepted
                )

    def test_never_accepts_a_malformed_version(self) -> None:
        for version in [
            "0.1.0",
            "00.1",
            "0.01",
            "1",
            "0.1 ",
            "+0.1",
            "0x1.0",
            "\u0660.1",
            "4294967296.0",
            "1" * 5000 + ".0",
            0.1,
            None,
        ]:
            with self.subTest(version=version):
                self.assertFalse(accepts_annotations_version(version, "9.9"))
        with self.assertRaises(ValueError):
            accepts_annotations_version("0.1", "0.1.0")

    def test_write_refuses_annotations_over_the_runtime_limits(self) -> None:
        before = self._members()

        for limit in ("_MAX_JSON_BYTES", "_MAX_JSON_VALUES"):
            with self.subTest(limit=limit), mock.patch.object(_ptn, limit, 8):
                with self.assertRaises(ValueError):
                    self._write(_ANNOTATIONS)
        self.assertEqual(self._members(), before)

    def test_write_measures_the_encoded_size(self) -> None:
        # Each NUL escapes to six bytes: past the limit, though 64 characters fit.
        annotations = {"llm": {"version": "0.1", "methods": {"f": {"a": "\0" * 64}}}}

        with mock.patch.object(_ptn, "_MAX_JSON_BYTES", 256):
            with self.assertRaises(ValueError):
                self._write(annotations)

    def _append_member(self, text: str, compression: int = zipfile.ZIP_STORED) -> None:
        with zipfile.ZipFile(self.path, "a") as pkg:
            pkg.writestr(ANNOTATIONS_ENTRY, text, compress_type=compression)

    def test_read_refuses_more_values_than_the_runtime_reads(self) -> None:
        self._append_member("[" + ",".join(["0"] * 100) + "]")

        with mock.patch.object(_ptn, "_MAX_JSON_VALUES", 10):
            with self.assertRaises(ValueError):
                read_annotations(self.path)

    def test_read_refuses_deeper_nesting_than_the_runtime_reads(self) -> None:
        for depth in (70, 100_000):
            with self.subTest(depth=depth):
                self.setUp()
                self._append_member("[" * depth + "]" * depth)

                with self.assertRaises(ValueError):
                    read_annotations(self.path)

    def test_read_refuses_a_compressed_member(self) -> None:
        # A compressed member can inflate past the size its header claims.
        self._append_member('{"llm": {}}', compression=zipfile.ZIP_DEFLATED)

        with self.assertRaisesRegex(ValueError, "not stored"):
            read_annotations(self.path)

    def test_value_limit_counts_an_empty_method_once(self) -> None:
        # Five values: three dicts, the version string and the empty method.
        annotations = {"llm": {"version": "0.1", "methods": {"f": {}}}}

        with mock.patch.object(_ptn, "_MAX_JSON_VALUES", 5):
            self._write(annotations)
            self.assertEqual(read_annotations(self.path), annotations)

    def test_read_is_linear_in_an_unterminated_escaped_string(self) -> None:
        # A quadratic scan of this member, just under the size limit, would take
        # months; it must be refused as malformed within a minute.
        self._append_member('{"a": "' + '\\"' * ((_ptn._MAX_JSON_BYTES - 16) // 2))

        start = time.monotonic()
        with self.assertRaises(ValueError):
            read_annotations(self.path)
        self.assertLess(time.monotonic() - start, 60)

    def test_read_refuses_duplicate_keys(self) -> None:
        self._append_member('{"llm": {"version": "0.1", "version": "0.2"}}')

        with self.assertRaises(ValueError):
            read_annotations(self.path)

    def test_read_refuses_a_member_over_the_runtime_limits(self) -> None:
        self._write(_ANNOTATIONS)

        for limit in ("_MAX_JSON_BYTES", "_MAX_JSON_VALUES", "_MAX_JSON_DEPTH"):
            with self.subTest(limit=limit), mock.patch.object(_ptn, limit, 2):
                with self.assertRaises(ValueError):
                    read_annotations(self.path)
