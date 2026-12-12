# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import io
import os
import sys
import tempfile
import unittest

from executorch.exir._serialize._cord import Cord, FileBackedData


class TestCord(unittest.TestCase):
    def test_cord_init(self) -> None:
        cord_empty = Cord()
        self.assertEqual(0, len(cord_empty))

        cord = Cord(b"HelloWorld")
        self.assertEqual(10, len(cord))
        self.assertEqual(b"HelloWorld", bytes(cord))

        cord2 = Cord(cord)
        self.assertEqual(10, len(cord2))
        self.assertEqual(b"HelloWorld", bytes(cord))

        # Confirm no copies were made.
        self.assertEqual(id(cord._buffers[0]), id(cord2._buffers[0]))

    def test_cord_append(self) -> None:
        cord = Cord()
        cord.append(b"Hello")
        self.assertEqual(5, len(cord))
        self.assertEqual(b"Hello", bytes(cord))

        cord.append(b"World")
        self.assertEqual(10, len(cord))
        self.assertEqual(b"HelloWorld", bytes(cord))

    def test_cord_append_cord(self) -> None:
        cord = Cord()
        cord.append(b"Hello")
        cord.append((b"World"))

        cord2 = Cord()
        cord2.append(b"Prefix")
        cord2.append(cord)

        self.assertEqual(16, len(cord2))
        self.assertEqual(b"PrefixHelloWorld", bytes(cord2))

        # Confirm that no copies were made when appending a Cord.
        self.assertEqual(id(cord2._buffers[1]), id(cord._buffers[0]))
        self.assertEqual(id(cord2._buffers[2]), id(cord._buffers[1]))

    def test_cord_write_to_file(self) -> None:
        cord = Cord()
        cord.append(b"Hello")
        cord.append(b"World")

        outfile = io.BytesIO()
        cord.write_to_file(outfile)
        self.assertEqual(b"HelloWorld", outfile.getvalue())

    def test_file_backed_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = os.path.join(directory, "source.bin")
            with open(source_path, "wb") as f:
                f.write(b"FileBacked")

            with FileBackedData.move_from(source_path) as data:
                self.assertFalse(os.path.exists(source_path))
                self.assertEqual(10, len(data))

                cord = Cord(b"Prefix")
                cord.append(data)
                outfile = io.BytesIO()
                cord.write_to_file(outfile)
                self.assertEqual(b"PrefixFileBacked", outfile.getvalue())
                self.assertEqual(b"PrefixFileBacked", bytes(cord))

            self.assertEqual([], os.listdir(directory))

    def test_a_read_raises_once_the_file_changed_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "data")
            with open(path, "wb") as f:
                f.write(b"FileBacked")
            data = FileBackedData(path)
            reads = {
                "to_bytes": data.to_bytes,
                "sha256": data.sha256,
                "prefix": lambda: data.prefix(1),
                "write_to_file": lambda: data.write_to_file(io.BytesIO()),
            }
            # As a consuming save of another program that shares the data leaves it.
            for size in (0, 20):
                os.truncate(path, size)
                for name, read in reads.items():
                    with self.subTest(size=size, read=name):
                        with self.assertRaises(RuntimeError):
                            read()

    @unittest.skipIf(sys.platform != "linux", "data moves only on Linux")
    def test_a_file_swapped_after_the_checks_does_not_move(self) -> None:
        def symlink(path, target):
            os.remove(path)
            os.symlink(target, path)

        def hard_link(path, target):
            os.remove(target)
            os.link(path, target)

        def renamed(path, target):
            os.rename(target, path)

        for swap in (symlink, hard_link, renamed):
            with self.subTest(swap.__name__), tempfile.TemporaryDirectory() as (
                directory
            ):
                path = os.path.join(directory, "data")
                target = os.path.join(directory, "target")
                for name in (path, target):
                    with open(name, "wb") as f:
                        f.write(b"FileBacked")
                data = FileBackedData.move_from(path)
                self.assertTrue(data._can_move())
                swap(data.path, target)
                with self.assertRaises((OSError, ValueError)):
                    data._open_source()
                self.assertFalse(data.moved)
                # The swapped in file, and for a hard link the data, stay whole.
                self.assertEqual(b"FileBacked", data.to_bytes())
