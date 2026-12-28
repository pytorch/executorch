# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import unittest

from executorch.backends.cuda.tests.glibc_test_utils import library_needing
from executorch.backends.cuda.utils.glibc_version import (
    parse_glibc_version,
    required_glibc_version,
)


class TestGlibcVersion(unittest.TestCase):
    def test_newest_version_of_any_library_is_required(self):
        library = library_needing(
            {
                "libc.so.6": ["GLIBC_2.2.5", "GLIBC_2.38", "GLIBC_2.4"],
                "libstdc++.so.6": ["GLIBCXX_3.4.32", "CXXABI_1.3.9"],
                "libm.so.6": ["GLIBC_2.29"],
            }
        )
        self.assertEqual(required_glibc_version(library), (2, 38))

    def test_versions_compare_as_numbers(self):
        library = library_needing({"libc.so.6": ["GLIBC_2.9", "GLIBC_2.14"]})
        self.assertEqual(required_glibc_version(library), (2, 14))

    def test_packed_relocations_need_glibc_2_36(self):
        library = library_needing({"libc.so.6": ["GLIBC_2.17", "GLIBC_ABI_DT_RELR"]})
        self.assertEqual(required_glibc_version(library), (2, 36))

    def test_unknown_requirement_has_no_version(self):
        library = library_needing({"libc.so.6": ["GLIBC_2.17", "GLIBC_ABI_NEW"]})
        self.assertIsNone(required_glibc_version(library))

    def test_weak_versions_do_not_count(self):
        library = library_needing(
            {"libc.so.6": ["GLIBC_2.17", "GLIBC_2.38"]}, weak=("GLIBC_2.38",)
        )
        self.assertEqual(required_glibc_version(library), (2, 17))

    @unittest.skipUnless(
        "CS_GNU_LIBC_VERSION" in getattr(os, "confstr_names", {}), "needs glibc"
    )
    def test_running_program(self):
        """A real ELF file, which this system's glibc can load."""
        running = os.confstr("CS_GNU_LIBC_VERSION").removeprefix("glibc ")
        with open(os.path.realpath("/proc/self/exe"), "rb") as program:
            needed = required_glibc_version(program.read())
        self.assertIsNotNone(needed)
        self.assertLessEqual(needed, parse_glibc_version(running))

    def test_library_without_glibc_needs_none(self):
        self.assertIsNone(required_glibc_version(library_needing({})))
        self.assertIsNone(required_glibc_version(b"MZ\x90\0 a Windows DLL"))

    def test_invalid_version(self):
        for text in ("", "2", "2.x", "GLIBC_2.34", "2.34.1", " 2.34"):
            with self.subTest(text), self.assertRaisesRegex(ValueError, "glibc"):
                parse_glibc_version(text)
        self.assertEqual(parse_glibc_version("2.34"), (2, 34))


if __name__ == "__main__":
    unittest.main()
