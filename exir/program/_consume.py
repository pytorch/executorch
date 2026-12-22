# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

"""A save that moves data a program keeps in files it owns, such as a large delegate
payload, into the outputs instead of copying it. Nothing in ExecuTorch calls it
outside its tests."""

import contextlib
import io
import logging
import os
import sys
from collections import Counter
from typing import cast, List, Optional, Set, Tuple

from executorch.exir._serialize._cord import Cord, FileBackedData
from executorch.exir.program._program import ExecutorchProgramManager

# The runtime checks the file identifier of a .pte or .ptd before it uses the file, so
# in an output that data moves into, it is written last: if a move fails, the runtime
# refuses the output.
_IDENTIFIER = slice(4, 8)


def save_consuming(
    program: ExecutorchProgramManager, path: str, data_dir: Optional[str] = None
) -> None:
    """Save `program` like `program.save(path)` and, with `data_dir`, also like
    `program.write_tensor_data_to_file(data_dir)`, but move data that the program
    owns into the outputs instead of copying it. Every output must be a regular file.

    Data moves only on Linux, into an output on the same file system (on btrfs, in
    the same subvolume) that can be locked and whose first bytes hold its file
    identifier, out of a writable file that is not a symlink, that the program owns,
    uses once, and that has one name. Other data is copied, with a warning. Everything
    that does not move is written and synced before any data moves, so a path that
    can't be written fails while the data is still whole. If a write or a move fails,
    the runtime refuses each output whose moved data is not all in place, and a note
    on the error says if the program can be saved again. An output that the save did
    not reach yet keeps what it held before.

    Moved data is on disk once plus one chunk: a move needs free space for one more
    chunk, 8 MiB (on btrfs up to 128 MiB), or the disk can fill up after data started
    to move. It needs room for a second copy on a file system without sparse files,
    such as vfat, and fails there before any data is cut. It also needs that room on
    btrfs or XFS when a snapshot or a reflink copy shares the data's blocks, and there
    a full disk can stop it after data was cut, which loses the program's data.

    Moved data is gone from every object that shares it, and from every process that
    has its file open or mapped, so save an ETRecord that holds the lowered program
    first. Don't run another save into the same outputs at once.

    Raises:
        ValueError: `path` does not end with ".pte", or an output is the file of
            another output or of some data.
        RuntimeError: Data changed after it was wrapped or checked, or another
            consuming save is using a file that this one writes or moves.
        OSError: A file could not be opened, locked or written.
    """
    if not path.endswith(".pte"):
        raise ValueError(f"Path {path} does not end with .pte")
    outputs: List[Tuple[str, Cord]] = [(path, program._pte_data)]
    if data_dir is not None:
        outputs += [
            (os.path.join(data_dir, n if n.endswith(".ptd") else f"{n}.ptd"), cord)
            for n, cord in program._tensor_data.items()
        ]
    # Raises before any output is opened if some data changed size, as moved data does.
    stats = [
        data._checked_stat()
        for cord in [program._pte_data, *program._tensor_data.values()]
        for data in cord.file_backed_buffers()
    ]
    uses = Counter((s.st_dev, s.st_ino) for s in stats)
    with contextlib.ExitStack() as stack:
        # Opened without emptying, so an error before the writes below leaves every
        # existing output as it was.
        files = [
            stack.enter_context(
                open(p, "wb", opener=lambda n, f: os.open(n, f & ~os.O_TRUNC, 0o666))
            )
            for p, _ in outputs
        ]
        for (p, _), f in zip(outputs, files):
            out = os.fstat(f.fileno())
            if any(os.path.samestat(out, s) for s in stats):
                raise ValueError(f"{p} is the file of another output or of some data")
            stats.append(out)
        moves = [_movable(p, cord, f, uses) for (p, cord), f in zip(outputs, files)]
        try:
            for (p, cord), f, move in zip(outputs, files, moves):
                logging.info(f"Writing {p}")
                f.truncate(0)
                _write_unmoved(cord, f, move)
                f.flush()
                os.fsync(f.fileno())
            for (_, cord), f, move in zip(outputs, files, moves):
                if move:
                    _move_into(cord, f, move)
        except BaseException as e:
            # Closed first, so a failed close of an output can't replace this error.
            with contextlib.suppress(OSError):
                stack.close()
            try:
                # A RuntimeError means some data changed or another save is using it.
                whole = not isinstance(e, RuntimeError) and all(
                    os.stat(d._path).st_size == len(d) for m in moves for d in m
                )
            except OSError:
                whole = False
            e.add_note(
                "No data was cut from its files, so the program can be saved again, "
                "for example after freeing disk space."
                if whole
                else "Data may have moved out of its files, so the program can't be "
                "saved again: export it again."
            )
            raise
    logging.info(f"Saved exported program to {path}")


def _movable(
    path: str, cord: Cord, output: io.BufferedIOBase, uses: Counter[Tuple[int, int]]
) -> Set[FileBackedData]:
    """The data in `cord` that can move into `output`, the file at `path`. On Linux
    this locks `output` first."""
    out = os.fstat(output.fileno())
    first = cord._buffers[0] if cord._buffers else None
    # Moves were measured only on Linux file systems.
    can_move = (
        sys.platform == "linux"
        and _lock(output, path)
        and isinstance(first, bytes)
        and len(first) >= _IDENTIFIER.stop
    )
    move = set()
    for data in cord.file_backed_buffers():
        s = os.stat(data._path)
        if (
            can_move
            and data._finalizer is not None
            and data._finalizer.alive
            and s.st_dev == out.st_dev
            and s.st_nlink == 1
            and uses[s.st_dev, s.st_ino] == 1
            and not os.path.islink(data._path)
            and os.access(data._path, os.W_OK)
        ):
            move.add(data)
        else:
            logging.warning(f"Copying {data._path} into {path} instead of moving it")
    return move


def _lock(file: io.BufferedIOBase, path: str) -> bool:
    """Hold a lock on `file` until it is closed, so that two consuming saves can't
    move data into the same output, or out of the same file, at once. False if the
    file system can't lock it."""
    import fcntl

    try:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"Another consuming save is using {path}") from None
    except OSError:
        return False
    return True


def _write_unmoved(
    cord: Cord, outfile: io.BufferedIOBase, move: Set[FileBackedData]
) -> None:
    """Write `cord` to `outfile`, an empty file, leaving a hole for each data in `move`
    and, if there is any, a zero file identifier."""
    offset = 0
    for item in cord._buffers:
        if isinstance(item, bytes):
            if move and offset == 0:
                item = item[: _IDENTIFIER.start] + bytes(4) + item[_IDENTIFIER.stop :]
            outfile.seek(offset)
            outfile.write(item)
        elif item not in move:
            outfile.seek(offset)
            item.write_to_file(outfile)
        offset += len(item)
    # Sized now, so a file size limit fails before any data moves.
    outfile.truncate(offset)


def _move_into(
    cord: Cord, outfile: io.BufferedIOBase, move: Set[FileBackedData]
) -> None:
    offset = 0
    for item in cord._buffers:
        if isinstance(item, FileBackedData) and item in move:
            # Opened only while it moves, to stay under the limit on open files, and
            # checked again, so a file put at this path after the checks is not cut,
            # unless it has the same size and modification time.
            with open(os.open(item._path, os.O_RDWR | os.O_NOFOLLOW), "r+b") as source:
                if not _lock(source, item._path):
                    raise OSError(f"{item._path} could not be locked")
                if item._checked_stat(os.fstat(source.fileno())).st_nlink != 1:
                    raise RuntimeError(f"{item._path} changed after it was checked")
                _move(item, source, outfile, offset)
        offset += len(item)
    outfile.flush()
    os.fsync(outfile.fileno())
    outfile.seek(_IDENTIFIER.start)
    # _movable moves nothing unless the Cord starts with bytes that hold the identifier.
    outfile.write(cast(bytes, cord._buffers[0])[_IDENTIFIER])
    outfile.flush()
    os.fsync(outfile.fileno())


def _move(
    data: FileBackedData,
    source: io.BufferedIOBase,
    outfile: io.BufferedIOBase,
    offset: int,
) -> None:
    """Move `data` from `source`, its open file, into `outfile` at `offset`, from the
    end back, cutting each chunk off the file once it is written."""
    end = len(data)
    while end > 0:
        begin = max(end - data._COPY_CHUNK_SIZE, 0)
        source.seek(begin)
        chunk = source.read(end - begin)
        if len(chunk) != end - begin:
            raise RuntimeError(f"{data._path} shrank while it was moved")
        outfile.seek(offset + begin)
        outfile.write(chunk)
        # So a killed process can't lose a chunk that left the file.
        outfile.flush()
        source.truncate(begin)
        end = begin
