# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import io
import os
import tempfile
import unittest
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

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
                with patch.object(FileBackedData, "_COPY_CHUNK_SIZE", 4):
                    cord.write_to_file(outfile)
                self.assertEqual(b"PrefixFileBacked", outfile.getvalue())
                self.assertEqual(b"PrefixFileBacked", bytes(cord))
                cord.append(data)
                self.assertEqual([data, data], cord.file_backed_buffers())

            self.assertEqual([], os.listdir(directory))

    def test_read_raises_once_the_file_changed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "data")

            def write_unchanged() -> None:
                with open(path, "wb") as f:
                    f.write(b"FileBacked")
                # Written long ago, so a later write gives it a new modification time.
                os.utime(path, (0, 0))

            def rewrite() -> None:
                with open(path, "r+b") as f:
                    f.write(b"Rewritten!")

            write_unchanged()
            data = FileBackedData(path)
            out = io.BytesIO()
            reads = {
                "to_bytes": data.to_bytes,
                "sha256": data.sha256,
                "prefix": lambda: data.prefix(1),
                "write_to_file": lambda: data.write_to_file(out),
                "bytes(Cord)": lambda: bytes(Cord(data)),
                "Cord.write_to_file": lambda: Cord(data).write_to_file(out),
            }
            self.assertEqual(b"File", data.prefix(4))

            class CallAfterRead(io.FileIO):
                # Calls `after` after each read call, so only a check after it sees a
                # change made there.
                def __init__(self, after: Any, *args: Any) -> None:
                    super().__init__(*args)
                    self.after = after

                def read(self, size: int = -1) -> bytes:
                    result = super().read(size)
                    self.after()
                    return result

            def read_with(after: Any) -> Any:
                return patch(
                    f"{FileBackedData.__module__}.open",
                    partial(CallAfterRead, after),
                    create=True,
                )

            def fail() -> None:
                self.fail("read a file that changed before the read")

            for size in (0, 20):
                os.truncate(path, size)
                # The same time, as for a change within the time resolution.
                os.utime(path, (0, 0))
                for name, read in reads.items():
                    with self.subTest(size=size, read=name):
                        with read_with(fail), self.assertRaises(RuntimeError):
                            read()

            changes = {
                "shrink": partial(os.truncate, path, 0),
                "grow": partial(os.truncate, path, 20),
                "rewrite": rewrite,
            }

            for change_name, change in changes.items():
                for name, read in reads.items():
                    write_unchanged()
                    with self.subTest(while_read=change_name, read=name):
                        with read_with(change), self.assertRaises(RuntimeError):
                            read()
                write_unchanged()
                outfile = Mock()
                outfile.write.side_effect = lambda _, change=change: change()
                with self.subTest(after_first_piece=change_name):
                    # Unbuffered, so that the second read sees the change.
                    with patch.object(FileBackedData, "_COPY_CHUNK_SIZE", 4):
                        with read_with(lambda: None), self.assertRaises(RuntimeError):
                            data.write_to_file(outfile)
                    outfile.write.assert_called_once_with(b"File")
            # Nothing is copied once the file has changed.
            self.assertEqual(b"", out.getvalue())

            write_unchanged()
            rewrite()
            for name, read in reads.items():
                with self.subTest(rewritten=name):
                    with self.assertRaises(RuntimeError):
                        read()

            write_unchanged()
            data.sha256()
            rewrite()
            with self.subTest(cached="sha256"):
                with self.assertRaises(RuntimeError):
                    data.sha256()

    def test_read_checks_the_time_but_not_the_inode_number(self) -> None:
        # FAT and many FUSE mounts give an unchanged file a new inode number after a
        # remount, or when the kernel drops the file from its cache.
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "data")
            with open(path, "wb") as f:
                f.write(b"FileBacked")
            os.utime(path, (0, 0))
            data = FileBackedData(path)
            # Cached, so sha256 checks the path with os.stat, not the open file.
            data.sha256()
            stat, fstat = os.stat, os.fstat

            def changed(ino: int = 0, mtime_ns: int = 0) -> Any:
                def change(s: os.stat_result) -> SimpleNamespace:
                    return SimpleNamespace(
                        st_ino=s.st_ino + ino,
                        st_size=s.st_size,
                        st_mtime_ns=s.st_mtime_ns + mtime_ns,
                    )

                return patch.multiple(
                    os,
                    stat=lambda *args, **kwargs: change(stat(*args, **kwargs)),
                    fstat=lambda *args: change(fstat(*args)),
                )

            with changed(ino=1):
                self.assertEqual(b"FileBacked", data.to_bytes())
                data.sha256()
            with changed(mtime_ns=1_000_000):
                for read in (data.to_bytes, data.sha256):
                    with self.subTest(millisecond_later=read.__name__):
                        with self.assertRaises(RuntimeError):
                            read()
