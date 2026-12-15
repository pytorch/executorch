# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import copy
import errno
import functools
import os
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from executorch.exir import to_edge_transform_and_lower
from executorch.exir._serialize._cord import Cord, FileBackedData
from executorch.exir._serialize._named_data_store import NamedDataStore
from executorch.exir.backend.backend_details import PreprocessResult
from executorch.exir.backend.test.backend_with_named_data_map import (
    BackendWithNamedDataMap,
    BackendWithNDMPartitioner,
)
from executorch.exir.program import _consume
from executorch.exir.program._consume import save_consuming

_LINUX_ONLY = unittest.skipUnless(sys.platform == "linux", "Data moves only on Linux")
_HEADER = b"\0\0\0\0ET12" + bytes(8)


class _Spy:
    """A file that save_consuming opened, calling `on_event(kind, name, spy, *args)`
    before each write, flush, truncate and close."""

    def __init__(self, file, name, on_event):
        self.file, self.name, self._on_event = file, name, on_event

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self._on_event("close", self.name, self)
        finally:
            self.file.close()

    def __getattr__(self, attr):
        method = getattr(self.file, attr)
        if attr not in ("write", "flush", "truncate"):
            return method

        def spied(*args):
            self._on_event(attr, self.name, self, *args)
            return method(*args)

        return spied


class Sin(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class TestSaveConsuming(unittest.TestCase):
    def _lower(self, directory, tag, owned=True, deep_copy=False):
        """A program whose delegate payload is file-backed data, in the .pte if `tag`
        is None, else in the .ptd named `tag`."""
        path = os.path.join(directory, "payload")
        with open(path, "wb") as f:
            f.write(random.Random(0).randbytes(100_000))
        data = FileBackedData.move_from(path) if owned else FileBackedData(path)

        def preprocess(edge_program, compile_specs):
            store = NamedDataStore()
            store.add_named_data("payload", data, external_tag=tag)
            return PreprocessResult(
                processed_bytes=b"",
                debug_handle_map={},
                data_store_output=store.get_named_data_store_output(),
            )

        with patch.object(
            BackendWithNamedDataMap, "preprocess", staticmethod(preprocess)
        ):
            edge = to_edge_transform_and_lower(
                torch.export.export(Sin(), (torch.randn(4),), strict=True),
                partitioner=[BackendWithNDMPartitioner()],
            )
        et = (copy.deepcopy(edge) if deep_copy else edge).to_executorch()
        expected = {"model.pte": bytes(et._pte_data)}
        expected.update({f"{n}.ptd": bytes(c) for n, c in et._tensor_data.items()})
        return et, data, expected

    def _owned(self, directory, content):
        path = os.path.join(directory, content.decode())
        with open(path, "wb") as f:
            f.write(content)
        return FileBackedData.move_from(path)

    def _read(self, directory, name):
        with open(os.path.join(directory, name), "rb") as f:
            return f.read()

    def _assert_saved(self, directory, expected):
        # One file at a time, as a diff of dicts of large bytes takes minutes.
        for name, content in expected.items():
            self.assertEqual(content, self._read(directory, name), name)

    def _save_spied(self, on_event, *args):
        """save_consuming(*args), with each file it opens wrapped in a _Spy named
        after the file, and each sync passed to `on_event("fsync", name, None)`."""

        def name(fd):
            return os.path.basename(os.readlink(f"/proc/self/fd/{fd}"))

        def spy_open(*args, **kwargs):
            f = open(*args, **kwargs)
            return _Spy(f, name(f.fileno()), on_event)

        def spy_fsync(fd):
            on_event("fsync", name(fd), None)
            fsync(fd)

        fsync = os.fsync
        with patch.object(_consume, "open", spy_open, create=True):
            with patch.object(os, "fsync", spy_fsync):
                save_consuming(*args)

    @_LINUX_ONLY
    @patch.object(FileBackedData, "_COPY_CHUNK_SIZE", 16_384)
    def test_moves_owned_data_into_the_pte_or_the_ptd(self) -> None:
        for tag in (None, "model"):
            with self.subTest(tag=tag):
                with tempfile.TemporaryDirectory() as directory:
                    et, data, expected = self._lower(directory, tag)
                    path = os.path.join(directory, "model.pte")
                    # Moved data must not be copied first, or it is on disk twice.
                    with patch.object(
                        FileBackedData, "write_to_file", side_effect=AssertionError
                    ):
                        save_consuming(et, path, directory)
                    self._assert_saved(directory, expected)
                    self.assertEqual(0, os.path.getsize(data._path))
                    with self.assertRaises(RuntimeError):
                        save_consuming(et, path, directory)
                    self._assert_saved(directory, expected)

    @_LINUX_ONLY
    @patch.object(FileBackedData, "_COPY_CHUNK_SIZE", 4)
    def test_moves_and_copies_data_in_one_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            names = (b"First", b"Second", b"Twice", b"Held")
            first, second, twice, held = (self._owned(directory, n) for n in names)
            # The .ptd that also uses `held` is not written, but it still holds it.
            program = SimpleNamespace(
                _pte_data=Cord(_HEADER), _tensor_data={"weights": Cord(held)}
            )
            for item in (first, b"middle", second, twice, held, twice):
                program._pte_data.append(item)
            with self.assertLogs(level="WARNING"):
                save_consuming(program, os.path.join(directory, "model.pte"))
            self.assertEqual(
                _HEADER + b"First" + b"middle" + b"Second" + b"TwiceHeldTwice",
                self._read(directory, "model.pte"),
            )
            sizes = [os.path.getsize(d._path) for d in (first, second, twice, held)]
            self.assertEqual([0, 0, 5, 4], sizes)

    def test_copies_data_it_does_not_own_or_off_linux(self) -> None:
        # A deep copy does not own its data either: its finalizer is dead.
        for case in ("not owned", "deep copy", "not Linux"):
            owned, deep_copy = case != "not owned", case == "deep copy"
            platform = "darwin" if case == "not Linux" else sys.platform
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                et, data, expected = self._lower(directory, "model", owned, deep_copy)
                path = os.path.join(directory, "model.pte")
                with patch.object(sys, "platform", platform):
                    with self.assertLogs(level="WARNING"):
                        save_consuming(et, path, directory)
                self._assert_saved(directory, expected)
                self.assertEqual(100_000, os.path.getsize(data._path))

    @_LINUX_ONLY
    def test_copies_data_if_an_output_cannot_be_locked(self) -> None:
        import fcntl

        no_locks = OSError(errno.ENOLCK, "No locks available")
        with tempfile.TemporaryDirectory() as directory:
            et, data, expected = self._lower(directory, "model")
            with patch.object(fcntl, "flock", side_effect=no_locks):
                with self.assertLogs(level="WARNING"):
                    save_consuming(et, os.path.join(directory, "model.pte"), directory)
            self._assert_saved(directory, expected)
            self.assertEqual(100_000, os.path.getsize(data._path))

    @_LINUX_ONLY
    def test_copies_owned_data_that_cannot_move_safely(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            names = (b"Linked", b"ReadOnly", b"FirstData", b"Short")
            linked, read_only, first, short = (self._owned(directory, n) for n in names)
            os.link(linked._path, os.path.join(directory, "another_name"))
            os.chmod(read_only._path, 0o444)
            with open(os.path.join(directory, "target"), "wb") as f:
                f.write(b"Symlinked")
            os.symlink("target", os.path.join(directory, "symlink"))
            symlinked = FileBackedData(os.path.join(directory, "symlink"), cleanup=True)
            # One .ptd starts with data, and one with bytes too short to hold the
            # identifier, so neither has an identifier to write last.
            program = SimpleNamespace(
                _pte_data=Cord(_HEADER),
                _tensor_data={"weights": Cord(first), "short": Cord(b"abc")},
            )
            program._tensor_data["short"].append(short)
            with tempfile.TemporaryDirectory(dir="/dev/shm") as elsewhere:
                # On another file system, unless the tests run in /dev/shm.
                other = self._owned(elsewhere, b"OtherFS")
                for data in (linked, symlinked, read_only, other):
                    program._pte_data.append(data)
                with self.assertLogs(level="WARNING"):
                    save_consuming(
                        program, os.path.join(directory, "model.pte"), directory
                    )
                self.assertEqual(
                    _HEADER + b"LinkedSymlinkedReadOnlyOtherFS",
                    self._read(directory, "model.pte"),
                )
                same_fs = os.stat(elsewhere).st_dev == os.stat(directory).st_dev
                self.assertEqual(0 if same_fs else 7, os.path.getsize(other._path))
            self.assertEqual(b"FirstData", self._read(directory, "weights.ptd"))
            self.assertEqual(b"abcShort", self._read(directory, "short.ptd"))
            sizes = [
                os.path.getsize(d._path) for d in (linked, symlinked, first, short)
            ]
            self.assertEqual([6, 9, 9, 5], sizes)
            # Root can write a read-only file, so for root it moves.
            moved = os.geteuid() == 0
            self.assertEqual(0 if moved else 8, os.path.getsize(read_only._path))

    @_LINUX_ONLY
    def test_moves_more_files_than_can_be_open_at_once(self) -> None:
        import resource

        with tempfile.TemporaryDirectory() as directory:
            contents = [b"%d" % i for i in range(64)]
            datas = [self._owned(directory, content) for content in contents]
            program = SimpleNamespace(_pte_data=Cord(_HEADER), _tensor_data={})
            for data in datas:
                program._pte_data.append(data)
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            # Room for fewer open files than there are files to move.
            limit = len(os.listdir("/proc/self/fd")) + 32
            resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
            try:
                save_consuming(program, os.path.join(directory, "model.pte"))
            finally:
                resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
            self.assertEqual(
                _HEADER + b"".join(contents), self._read(directory, "model.pte")
            )
            self.assertEqual([0] * 64, [os.path.getsize(d._path) for d in datas])

    @_LINUX_ONLY
    def test_raises_if_another_save_uses_an_output_or_the_data(self) -> None:
        import fcntl

        def race(kind, name, spy, *args):
            # Another save of the same data starts while this one moves it.
            if kind == "truncate" and name == os.path.basename(data._path):
                if not raced:
                    raced.append(name)
                    other = os.path.join(directory, "other")
                    os.mkdir(other)
                    with self.assertRaises(RuntimeError) as raised:
                        save_consuming(et, os.path.join(other, "model.pte"), other)
                    self.assertIn("export it again", raised.exception.__notes__[0])

        def no_lock_on_data(fd, operation):
            if os.path.samestat(os.fstat(fd), os.stat(data._path)):
                raise OSError(errno.ENOLCK, "No locks available")
            flock(fd, operation)

        raced, flock = [], fcntl.flock
        with tempfile.TemporaryDirectory() as directory:
            et, data, expected = self._lower(directory, "model")
            path = os.path.join(directory, "model.pte")
            with open(path, "wb") as f:
                f.write(b"old")
            # Another save is writing the .ptd, which comes after the .pte.
            with open(os.path.join(directory, "model.ptd"), "wb") as other:
                fcntl.flock(other.fileno(), fcntl.LOCK_EX)
                with self.assertRaises(RuntimeError):
                    save_consuming(et, path, directory)
            self.assertEqual(b"old", self._read(directory, "model.pte"))
            # Data that can't be locked is not moved.
            with patch.object(fcntl, "flock", no_lock_on_data):
                with self.assertRaises(OSError):
                    save_consuming(et, path, directory)
            self.assertEqual(100_000, os.path.getsize(data._path))
            self._save_spied(race, et, path, directory)
            self._assert_saved(directory, expected)
            self.assertEqual(0, os.path.getsize(data._path))

    @_LINUX_ONLY
    def test_raises_if_an_output_is_the_data_or_another_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            et, data, _ = self._lower(directory, "model")
            path = os.path.join(directory, "model.pte")
            with self.assertRaises(ValueError):
                save_consuming(et, os.path.join(directory, "model.bin"))
            with open(path, "wb") as f:
                f.write(b"old")
            # The .ptd comes after the .pte.
            for target in (data._path, path):
                with self.subTest(target=os.path.basename(target)):
                    os.link(target, os.path.join(directory, "model.ptd"))
                    with self.assertRaises(ValueError):
                        save_consuming(et, path, directory)
                    os.remove(os.path.join(directory, "model.ptd"))
                    self.assertEqual(b"old", self._read(directory, "model.pte"))
                    self.assertEqual(100_000, os.path.getsize(data._path))

    @_LINUX_ONLY
    def test_a_file_size_limit_fails_before_any_data_moves(self) -> None:
        import resource

        with tempfile.TemporaryDirectory() as directory:
            first, second = (self._owned(directory, n) for n in (b"First", b"Second"))
            program = SimpleNamespace(_pte_data=Cord(_HEADER), _tensor_data={})
            program._pte_data.append(first)
            program._pte_data.append(second)
            soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
            # Room for the header and the first data, but not the second.
            resource.setrlimit(resource.RLIMIT_FSIZE, (len(_HEADER) + 8, hard))
            try:
                with self.assertRaises(OSError) as raised:
                    save_consuming(program, os.path.join(directory, "model.pte"))
            finally:
                resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
            self.assertIn("can be saved again", raised.exception.__notes__[0])
            self.assertEqual(
                [5, 6], [os.path.getsize(d._path) for d in (first, second)]
            )

    @_LINUX_ONLY
    def test_raises_if_the_data_shrinks_while_it_moves(self) -> None:
        def shrink_then_move(data, *args):
            os.truncate(data._path, 1)
            move(data, *args)

        move = _consume._move
        with tempfile.TemporaryDirectory() as directory:
            et, _, _ = self._lower(directory, None)
            with patch.object(_consume, "_move", shrink_then_move):
                with self.assertRaises(RuntimeError):
                    save_consuming(et, os.path.join(directory, "model.pte"))
            self.assertEqual(bytes(4), self._read(directory, "model.pte")[4:8])

    @_LINUX_ONLY
    def test_an_output_that_a_failed_move_leaves_has_no_identifier(self) -> None:
        def fail_on_extra(data, *args):
            if data is extra:
                raise OSError("disk failed")
            move(data, *args)

        move = _consume._move
        with tempfile.TemporaryDirectory() as directory:
            et, _, expected = self._lower(directory, None)
            # The .pte's data moves, then the move into this .ptd fails before a cut.
            extra = self._owned(directory, b"Extra")
            et._tensor_data["extra"] = Cord(_HEADER)
            et._tensor_data["extra"].append(extra)
            with patch.object(_consume, "_move", fail_on_extra):
                with self.assertRaises(OSError) as raised:
                    save_consuming(et, os.path.join(directory, "model.pte"), directory)
            self.assertIn("export it again", raised.exception.__notes__[0])
            self._assert_saved(directory, expected)
            self.assertEqual(bytes(4), self._read(directory, "extra.ptd")[4:8])

    @_LINUX_ONLY
    def test_raises_if_a_file_changed_after_it_was_checked(self) -> None:
        def grown(path):
            with open(path, "ab") as f:
                f.write(b"Grown")

        def swapped(path):
            with open(f"{path}.new", "wb") as f:
                f.write(b"Swap")
            # An old time, as a file system that keeps coarse times could give it the
            # same time as the data.
            os.utime(f"{path}.new", (0, 0))
            os.replace(f"{path}.new", path)

        def linked(path):
            os.link(path, f"{path}.link")

        def symlinked(path):
            os.replace(path, f"{path}.moved")
            os.symlink(f"{path}.moved", path)

        def removed(path):
            os.remove(path)

        def change_then_move(change, path, *args):
            change(path)
            move_into(*args)

        move_into = _consume._move_into
        for change in (grown, swapped, linked, symlinked, removed):
            with self.subTest(change=change.__name__):
                with tempfile.TemporaryDirectory() as directory:
                    data = self._owned(directory, b"Data")
                    program = SimpleNamespace(_pte_data=Cord(_HEADER), _tensor_data={})
                    program._pte_data.append(data)
                    hook = functools.partial(change_then_move, change, data._path)
                    with patch.object(_consume, "_move_into", hook):
                        with self.assertRaises((OSError, RuntimeError)) as raised:
                            save_consuming(
                                program, os.path.join(directory, "model.pte")
                            )
                    self.assertTrue(getattr(raised.exception, "__notes__", None))
                    # Nothing was cut, so only the output can be empty.
                    names = set(os.listdir(directory)) - {"model.pte"}
                    sizes = [os.path.getsize(os.path.join(directory, n)) for n in names]
                    self.assertNotIn(0, sizes)

    @_LINUX_ONLY
    def test_can_save_again_after_a_full_disk_that_cut_nothing(self) -> None:
        def full_disk(kind, name, spy, *args):
            # Once the output is synced, its next flush and its close fail, as when
            # its first chunk does not fit.
            if kind == "fsync":
                synced.add(name)
            elif kind in ("flush", "close") and name in synced:
                raise OSError(errno.ENOSPC, "No space left on device")

        synced = set()
        with tempfile.TemporaryDirectory() as directory:
            et, data, expected = self._lower(directory, None)
            path = os.path.join(directory, "model.pte")
            with self.assertRaises(OSError) as raised:
                self._save_spied(full_disk, et, path)
            self.assertIn("can be saved again", raised.exception.__notes__[0])
            self.assertEqual(100_000, os.path.getsize(data._path))
            save_consuming(et, path)
            self._assert_saved(directory, expected)
            self.assertEqual(0, os.path.getsize(data._path))

    @_LINUX_ONLY
    @patch.object(FileBackedData, "_COPY_CHUNK_SIZE", 2)
    def test_writes_and_syncs_the_rest_before_it_moves_data(self) -> None:
        events = []

        def record(kind, name, spy, *args):
            if kind == "write":
                events.append((kind, name, spy.tell(), bytes(args[0])))
            else:
                events.append((kind, name))

        with tempfile.TemporaryDirectory() as directory:
            program = SimpleNamespace(
                _pte_data=Cord(_HEADER), _tensor_data={"weights": Cord(_HEADER)}
            )
            program._pte_data.append(self._owned(directory, b"First"))
            program._tensor_data["weights"].append(self._owned(directory, b"Second"))
            self._save_spied(
                record, program, os.path.join(directory, "model.pte"), directory
            )
        outputs = {"model.pte", "weights.ptd"}
        cuts = [
            i
            for i, e in enumerate(events)
            if e[0] == "truncate" and e[1] not in outputs
        ]
        # Every output is synced before any data is cut.
        synced = {e[1] for e in events[: cuts[0]] if e[0] == "fsync"}
        self.assertEqual(outputs, synced)
        # Each chunk is cut only once it is written and flushed, so a killed
        # process can't lose it.
        self.assertEqual(3 + 3, len(cuts))
        for i in cuts:
            self.assertEqual(("write", "flush"), (events[i - 2][0], events[i - 1][0]))
        for name in outputs:
            # Emptied before anything is written into it.
            first = next(e[:2] for e in events if e[1] == name)
            self.assertEqual(("truncate", name), first)
            ids = [
                (i, e[3][4 - e[2] : 8 - e[2]])
                for i, e in enumerate(events)
                if e[:2] == ("write", name) and e[2] <= 4 and e[2] + len(e[3]) >= 8
            ]
            # The identifier is zero until the last write, after a sync that follows
            # every cut of data that moved into this output.
            self.assertEqual(
                [bytes(4)] * (len(ids) - 1) + [b"ET12"], [b for _, b in ids]
            )
            last = ids[-1][0]
            self.assertEqual(("fsync", name), events[last - 1])
            self.assertEqual(
                [("flush", name), ("fsync", name)], events[last + 1 : last + 3]
            )
            self.assertGreater(last, max(i for i in cuts if events[i - 2][1] == name))

    @_LINUX_ONLY
    @patch.object(FileBackedData, "_COPY_CHUNK_SIZE", 65_536)
    def test_moved_data_is_on_disk_once_plus_one_chunk(self) -> None:
        def measure(kind, name, spy, *args):
            if kind == "truncate" and name != "model.pte":
                blocks = os.stat(output).st_blocks + os.fstat(spy.fileno()).st_blocks
                used.append(blocks * 512)

        used = []
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "payload")
            with open(path, "wb") as f:
                f.write(random.Random(0).randbytes(1 << 20))
            data = FileBackedData.move_from(path)
            program = SimpleNamespace(_pte_data=Cord(_HEADER), _tensor_data={})
            program._pte_data.append(data)
            output = os.path.join(directory, "model.pte")
            self._save_spied(measure, program, output)
        # Blocks round up, so allow one more chunk for that.
        self.assertLessEqual(max(used), len(data) + 2 * 65_536)
