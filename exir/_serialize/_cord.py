# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import errno
import hashlib
import io
import os
import shutil
import sys
import tempfile
import weakref
from typing import Collection, Dict, IO, List, Optional, Union


# Errors that mean a file system can't lock a file with flock.
_NO_FLOCK = (errno.ENOLCK, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP)


def _lock_output(output: IO[bytes], path: str) -> None:
    """Where flock works, hold an exclusive flock on ``output``, the file at ``path``,
    until it is closed, so another consuming save of ``path`` can't empty data that
    this one moves into it. Raises RuntimeError if another save holds the lock."""
    try:
        import fcntl

        fcntl.flock(output.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        # Windows has no flock, and data moves only on Linux.
        pass
    except BlockingIOError:
        raise RuntimeError(f"Another save is writing {path}") from None
    except OSError as e:
        # Without flock on the file system of the output, data copies instead of
        # moving, so no lock is needed.
        if e.errno not in _NO_FLOCK:
            raise


# Where a .pte or .ptd keeps its file identifier, which the runtime checks before it
# uses the file.
_IDENTIFIER = slice(4, 8)


class FileBackedData:
    """A byte buffer kept in a file. If it owns the file, ``close()`` deletes it. After a
    consuming save moves the data, reading it raises. ``copy.copy`` and
    ``copy.deepcopy`` return this object, so ``close()`` on a copy deletes the file for
    every holder."""

    _COPY_CHUNK_SIZE = 8 * 1024 * 1024

    def __init__(
        self,
        path: str,
        cleanup: bool = False,
        sha256: Optional[bytes] = None,
    ) -> None:
        self._path = path
        stat = os.stat(path)
        self._size = stat.st_size
        self._file = (stat.st_dev, stat.st_ino)
        self._sha256 = sha256
        self._moved = False
        self._finalizer = (
            weakref.finalize(self, self._remove, path) if cleanup else None
        )

    @staticmethod
    def _remove(path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass

    @classmethod
    def move_from(cls, path: str, sha256: Optional[bytes] = None) -> "FileBackedData":
        """Take ownership of ``path`` without loading its contents."""
        directory = os.path.dirname(path) or "."
        fd, owned_path = tempfile.mkstemp(
            prefix=".executorch_", suffix=".data", dir=directory
        )
        os.close(fd)
        try:
            os.replace(path, owned_path)
        except Exception:
            os.remove(owned_path)
            raise
        return cls(owned_path, cleanup=True, sha256=sha256)

    def __len__(self) -> int:
        return self._size

    def __copy__(self) -> "FileBackedData":
        return self

    def __deepcopy__(self, memo: Dict[int, object]) -> "FileBackedData":
        # A copy would not own the file, so a program made by to_executorch() on a deep
        # copy of a lowered EdgeProgramManager could not move it. So the "copy" is this
        # object.
        return self

    @property
    def path(self) -> str:
        return self._path

    @property
    def moved(self) -> bool:
        """Whether a consuming save reached its first cut of the file, so the data may
        have moved out of it."""
        return self._moved

    def _check_size(self, size: int) -> None:
        if size != self._size:
            raise RuntimeError(
                f"{self._path} has {size} bytes, expected {self._size}; it changed "
                "after it was wrapped, for example because a consuming save moved it"
            )

    def _checked_stat(self) -> os.stat_result:
        """Stat the file, raising if its size changed, as it does after a move."""
        result = os.stat(self._path)
        self._check_size(result.st_size)
        return result

    def _open(self) -> IO[bytes]:
        f = open(self._path, "rb")
        try:
            self._check_size(os.fstat(f.fileno()).st_size)
        except BaseException:
            f.close()
            raise
        return f

    def prefix(self, size: int) -> bytes:
        with self._open() as f:
            data = f.read(size)
        if len(data) < min(size, self._size):
            self._check_size(len(data))
        return data

    def sha256(self) -> bytes:
        if self._sha256 is None:
            digest = hashlib.sha256()
            with self._open() as f:
                while chunk := f.read(self._COPY_CHUNK_SIZE):
                    digest.update(chunk)
                self._check_size(f.tell())
            self._sha256 = digest.digest()
        return self._sha256

    def to_bytes(self) -> bytes:
        with self._open() as f:
            data = f.read()
        # A consuming save of another program can cut the file while it is read.
        self._check_size(len(data))
        return data

    def write_to_file(self, outfile: io.BufferedIOBase) -> None:
        with self._open() as f:
            shutil.copyfileobj(f, outfile, length=self._COPY_CHUNK_SIZE)
            self._check_size(f.tell())

    def _can_move(self) -> bool:
        """Whether a consuming save can move the data: it is on Linux, owns the file,
        did not start to cut it, and the file is writable, not a link, has one name
        and can be locked. A move stopped at its first cut leaves the data whole but
        ``moved`` True, so a retry copies it."""
        # Only Linux file systems were seen to give the space back. NTFS fills the
        # hole a move leaves in a file that is not sparse, and macOS kept the data on
        # disk twice.
        return (
            sys.platform == "linux"
            and not self._moved
            and self._finalizer is not None
            and self._finalizer.alive
            and not os.path.islink(self._path)
            and os.access(self._path, os.W_OK)
            and os.stat(self._path).st_nlink == 1
            and self._flock_supported()
        )

    def _flock_supported(self) -> bool:
        import fcntl

        with open(self._path, "rb") as f:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError as e:
                # Other errors, such as a lock that another save holds, fail the move
                # at its own lock.
                return e.errno not in _NO_FLOCK
        return True

    def _open_source(self) -> IO[bytes]:
        """Open the file to move the data out of it, holding an exclusive flock on it
        until it is closed. Raises if the data can't move or another save moves it."""
        # Two saves moving this file at once would cut it under each other, and the
        # one that falls behind would raise partway, after it emptied its outputs. So
        # a second save of this object raises here, before it empties any output,
        # once the first one made its first cut. Any other overlapping save, also of
        # another object or in this process, raises at the lock below, or at the size
        # check after it if the first one finished.
        if self._moved:
            raise RuntimeError(f"A save moved {self._path}")
        import fcntl

        # A lock on a file this save opens itself. A flock lock belongs to the open
        # file, so it conflicts with another open in this process too, while a file
        # that a forked process inherited from a running save would share its lock.
        # The checks run on the open file, so a path swapped after ``_can_move`` can't
        # make the move cut another file.
        source = open(
            self._path,
            "r+b",
            opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW),
        )
        try:
            try:
                fcntl.flock(source.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"Another save is moving {self._path}") from None
            opened = os.fstat(source.fileno())
            if (opened.st_dev, opened.st_ino) != self._file or opened.st_nlink != 1:
                raise ValueError(f"{self._path} can't be moved")
            self._check_size(opened.st_size)
        except BaseException:
            source.close()
            raise
        return source

    def _move_to(
        self,
        source: IO[bytes],
        outfile: io.BufferedIOBase,
        offset: int,
        sync: bool = True,
    ) -> None:
        """Move the data from ``source``, its file opened by ``_open_source``, into
        ``outfile`` at ``offset``, from the end back to the start, cutting each chunk
        off the file once it is in ``outfile``, which is synced before the first cut
        if ``sync``. On file systems that leave holes in a file unallocated and give
        back cut blocks at once, such as ext4 and XFS, the data is then on disk once
        plus one chunk, and on btrfs plus up to one extent. The file stays owned, so it
        is deleted on close or exit."""
        end = self._size
        while end > 0:
            begin = max(end - self._COPY_CHUNK_SIZE, 0)
            source.seek(begin)
            chunk = source.read(end - begin)
            if len(chunk) != end - begin:
                raise RuntimeError(f"{self._path} shrank while it was moved")
            outfile.seek(offset + begin)
            outfile.write(chunk)
            # So a process that is killed can't lose a chunk that left the file.
            outfile.flush()
            if not self._moved:
                if sync:
                    # So a write error reported late fails before data moves.
                    os.fsync(outfile.fileno())
                # Before the cut, so a failure can only overstate what moved.
                self._moved = True
                self._sha256 = None
            source.truncate(begin)
            end = begin

    def close(self) -> None:
        if self._finalizer is not None:
            self._finalizer()

    def __enter__(self) -> "FileBackedData":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


CordBuffer = Union[bytes, FileBackedData]


class Cord:
    """A `bytes`-like sequence of bytes, stored non-contiguously.

    Users can use a Cord to assemble large files and data blobs using references
    to and slices of other data, instead of copying and appending that data to a
    `bytes` or `bytearray` object.
    """

    def __init__(self, data: Optional[Union[CordBuffer, "Cord"]] = None) -> None:
        """Initialize Cord data structure."""
        self._buffers: List[CordBuffer] = []
        self._byte_size: int = 0

        if data is not None:
            self.append(data)

    def __len__(self):
        """Number of bytes in the Cord."""
        return self._byte_size

    def __bytes__(self) -> bytes:
        """Return the contents of the Cord as a single `bytes` object."""
        return b"".join(
            item if isinstance(item, bytes) else item.to_bytes()
            for item in self._buffers
        )

    def append(self, data: Union[CordBuffer, "Cord"]) -> None:
        """Append a bytes or Cord to the current Cord."""
        if isinstance(data, (bytes, FileBackedData)):
            self._buffers.append(data)
            self._byte_size += len(data)
        elif isinstance(data, Cord):
            self._buffers.extend(data._buffers)
            self._byte_size += len(data)
        else:
            raise TypeError(
                f"Can only append bytes, FileBackedData, or Cords, received {type(data)}"
            )

    def file_backed_buffers(self) -> List[FileBackedData]:
        """Every use of a FileBackedData in the Cord, in order, repeats included."""
        return [item for item in self._buffers if isinstance(item, FileBackedData)]

    def write_to_file(self, outfile: io.BufferedIOBase) -> None:
        """Write the Cord to a file."""
        for item in self._buffers:
            if isinstance(item, bytes):
                outfile.write(item)
            else:
                item.write_to_file(outfile)

    def _has_identifier(self) -> bool:
        """Whether the Cord starts with a ``bytes`` buffer that holds the file
        identifier, which a move writes last."""
        return (
            bool(self._buffers)
            and isinstance(self._buffers[0], bytes)
            and len(self._buffers[0]) >= _IDENTIFIER.stop
        )

    def _write_unmoved(
        self, outfile: io.BufferedIOBase, move: Collection[FileBackedData]
    ) -> None:
        """Write the Cord to ``outfile``, an empty regular file, except the buffers in
        ``move`` and the file identifier, which stays zero. ``_has_identifier`` must be
        True, and each buffer in ``move`` must appear once and have ``_can_move`` True.
        ``_move_into`` then moves the rest."""
        first = self._buffers[0]
        outfile.write(first[: _IDENTIFIER.start])
        outfile.write(bytes(_IDENTIFIER.stop - _IDENTIFIER.start))
        outfile.write(memoryview(first)[_IDENTIFIER.stop :])
        offset = len(first)
        for item in self._buffers[1:]:
            if not (isinstance(item, FileBackedData) and item in move):
                outfile.seek(offset)
                if isinstance(item, bytes):
                    outfile.write(item)
                else:
                    item.write_to_file(outfile)
            offset += len(item)
        # So a file size limit fails before any data moves.
        outfile.truncate(offset)

    def _move_into(
        self, outfile: io.BufferedIOBase, sources: Dict[FileBackedData, IO[bytes]]
    ) -> None:
        """Move each buffer in ``sources`` from its file, opened by
        ``FileBackedData._open_source``, into ``outfile``, after ``_write_unmoved``
        wrote the rest. The file identifier is written last, once the rest is synced,
        so a write stopped partway leaves a file that the runtime refuses."""
        # After the first cut into this output a failure can't be undone, so one sync
        # is enough. An empty buffer has nothing to cut, so it does not sync.
        sync = True
        offset = 0
        for item in self._buffers:
            if isinstance(item, FileBackedData) and item in sources:
                item._move_to(sources[item], outfile, offset, sync)
                sync = sync and not item.moved
            offset += len(item)
        outfile.flush()
        os.fsync(outfile.fileno())
        outfile.seek(_IDENTIFIER.start)
        outfile.write(self._buffers[0][_IDENTIFIER])
        outfile.flush()
        os.fsync(outfile.fileno())
