# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Verified immutable model files shared by session workers on Linux."""

import fcntl
import re
import shutil
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import mkdtemp

from ._protocol import MAX_MODEL, transfer


@contextmanager
def _lock(root):
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _reap_abandoned(root):
    # The listener and all its forked workers share the open file description.
    # Even if the listener dies, a surviving worker keeps its directory locked.
    for marker in root.glob(".sessions/endpoint-*/owner"):
        with marker.open("r+b") as owner:
            try:
                fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            shutil.rmtree(marker.parent)


@contextmanager
def server_scratch(root):
    """Reclaim abandoned endpoints and protect this one until its last exit."""
    sessions = root / ".sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    with _lock(root):
        _reap_abandoned(root)
        scratch = Path(mkdtemp(prefix="endpoint-", dir=sessions))
        owner = (scratch / "owner").open("a")
        fcntl.flock(owner, fcntl.LOCK_EX)
    try:
        yield scratch
    finally:
        with _lock(root):
            owner.close()
            # A forked worker may still hold the shared owner descriptor.
            _reap_abandoned(root)


class ArtifactCache:
    """Hard links pin staged and loaded files until their last consumer exits."""

    def __init__(self, root, scratch, limits):
        self.root = root
        self.stage = scratch / "pending"
        self.limits = limits
        self.files = {}

    def reset(self):
        if self.stage.exists():
            shutil.rmtree(self.stage)
        self.files = {}

    def prepare(self, files):
        self.reset()
        if not 1 <= len(files) <= 2 or any(
            not re.fullmatch("[0-9a-f]{64}", key)
            or type(n) is not int
            or not 0 < n <= MAX_MODEL
            for key, n in files.items()
        ):
            raise ValueError("Invalid artifact manifest")
        if sum(files.values()) > self.limits.max_cache_bytes:
            raise ValueError("Artifacts exceed cache budget")
        self.stage.mkdir()
        missing = []
        for key, n in files.items():
            pin = self.stage / key
            with _lock(self.root):
                path = self.root / key
                if not path.is_file():
                    missing.append(key)
                    continue
                pin.hardlink_to(path)
            # The link prevents eviction while other workers use the cache.
            with pin.open("rb") as f:
                if pin.stat().st_size == n and transfer(f, None, n) == key:
                    pin.touch()
                    continue
            with _lock(self.root):
                pin.unlink()
                if path.stat().st_nlink > 1:
                    raise ValueError("A live artifact failed verification")
                path.unlink()
            missing.append(key)
        if missing:
            with _lock(self.root):
                _reap_abandoned(self.root)
                self._reserve({key: files[key] for key in missing})
        self.files = files
        return missing

    def upload_path(self, key, size):
        if self.files.get(key) != size or (self.stage / key).exists():
            raise ValueError("Unexpected upload")
        return self.stage / (key + ".part")

    def publish(self, key, temp):
        with _lock(self.root):
            path = self.root / key
            if not path.exists():
                temp.replace(path)
            # A racing upload can only publish the same verified bytes.
            (self.stage / key).hardlink_to(path)
            temp.unlink(missing_ok=True)

    def _reserve(self, missing):
        # Sparse uploads advertise their full length from prepare until publish.
        # A concurrent disconnect may remove a reservation, never enlarge it.
        staged = sum(missing.values())
        for part in self.root.glob(".sessions/endpoint-*/*/pending/*.part"):
            with suppress(FileNotFoundError):
                staged += part.stat().st_size
        if staged > self.limits.max_staged_bytes:
            raise ValueError("Shared staging budget exceeded")
        entries = [
            (p.stat(), p)
            for p in self.root.iterdir()
            if re.fullmatch("[0-9a-f]{64}", p.name) and p.is_file()
        ]
        needed = (
            staged + sum(s.st_size for s, _ in entries) - self.limits.max_cache_bytes
        )
        free = sorted(
            ((s.st_mtime_ns, p, s.st_size) for s, p in entries if s.st_nlink == 1)
        )
        if sum(n for _, _, n in free) < needed:
            raise ValueError("Cache is full of live programs or pending uploads")
        for _, p, n in free:
            if needed <= 0:
                break
            p.unlink()
            needed -= n
        for key, size in missing.items():
            with (self.stage / (key + ".part")).open("xb") as part:
                part.truncate(size)

    def claim(self, destination, model, data):
        if set(self.files) != {x for x in (model, data) if x is not None} or not all(
            (self.stage / key).is_file() for key in self.files
        ):
            raise ValueError("Missing verified program files")
        self.stage.rename(destination)
        self.files = {}
