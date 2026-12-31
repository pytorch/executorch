# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import io
import os
import tempfile
import weakref
from typing import List, Optional, Union


class FileBackedData:
    """A byte buffer that stays on disk until explicitly closed.

    Every read, and a cached sha256(), raises RuntimeError if the file's size or
    modification time differs from when it was wrapped. Reads check before and after
    reading. A change that keeps the size and time is missed: one within the file
    system's time resolution, one that sets the old time back, or some writes through
    a shared memory map.
    """

    _COPY_CHUNK_SIZE = 8 * 1024 * 1024

    def __init__(
        self,
        path: str,
        cleanup: bool = False,
        sha256: Optional[bytes] = None,
    ) -> None:
        self._path = path
        self._stat = os.stat(path)
        self._sha256 = sha256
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
        return self._stat.st_size

    def _checked_stat(self, result: Optional[os.stat_result] = None) -> os.stat_result:
        """Stat the file, or check `result`, raising if its size or modification
        time changed."""
        if result is None:
            result = os.stat(self._path)
        if result.st_size != len(self):
            raise RuntimeError(
                f"{self._path} has {result.st_size} bytes, expected {len(self)}: it "
                "changed after it was added to the program, so export the program again"
            )
        if result.st_mtime_ns != self._stat.st_mtime_ns:
            raise RuntimeError(
                f"{self._path} changed after it was added to the program, so export "
                "the program again"
            )
        return result

    def prefix(self, size: int) -> bytes:
        with open(self._path, "rb") as f:
            self._checked_stat(os.fstat(f.fileno()))
            data = f.read(size)
            self._checked_stat(os.fstat(f.fileno()))
        return data

    def sha256(self) -> bytes:
        if self._sha256 is None:
            digest = hashlib.sha256()
            with open(self._path, "rb") as f:
                self._checked_stat(os.fstat(f.fileno()))
                while chunk := f.read(self._COPY_CHUNK_SIZE):
                    digest.update(chunk)
                self._checked_stat(os.fstat(f.fileno()))
            self._sha256 = digest.digest()
        else:
            self._checked_stat()
        return self._sha256

    def to_bytes(self) -> bytes:
        with open(self._path, "rb") as f:
            self._checked_stat(os.fstat(f.fileno()))
            data = f.read()
            self._checked_stat(os.fstat(f.fileno()))
        return data

    def write_to_file(self, outfile: io.BufferedIOBase) -> None:
        with open(self._path, "rb") as f:
            self._checked_stat(os.fstat(f.fileno()))
            for _ in range(0, len(self), self._COPY_CHUNK_SIZE):
                chunk = f.read(self._COPY_CHUNK_SIZE)
                # After the read, so no bytes of a changed file are written.
                self._checked_stat(os.fstat(f.fileno()))
                outfile.write(chunk)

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
        """Every use of a FileBackedData in the Cord, repeats included."""
        return [item for item in self._buffers if isinstance(item, FileBackedData)]

    def write_to_file(self, outfile: io.BufferedIOBase) -> None:
        """Write the Cord to a file."""
        for item in self._buffers:
            if isinstance(item, bytes):
                outfile.write(item)
            else:
                item.write_to_file(outfile)
