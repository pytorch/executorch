# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Synchronous workstation client. Use one session from one thread at a time."""

import hashlib
import http.client
import json
import math
import mmap
import os
import socket
import sys
import threading
import time
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, ExitStack
from dataclasses import fields
from pathlib import Path

from executorch.version import git_version

from . import _signature
from ._protocol import (
    CHUNK,
    MAX_CONTROL,
    MAX_MODEL,
    VERSION,
    Capabilities,
    Frame,
    Limits,
    TensorData,
    TensorSpec,
    check_payload_size,
    encode_values,
    negotiate,
    read_values,
    transfer,
    value_header,
    value_nbytes,
)


class RemoteError(RuntimeError):
    """An operation failed. Inspect outcome before deciding how to recover."""

    def __init__(
        self,
        message,
        *,
        operation,
        method=None,
        slot=None,
        slot_direction=None,
        outcome=None,
        remote_type=None,
    ):
        if slot is None:
            slot_direction = None
        elif operation == "execute":
            slot_direction = {"rejected": "input", "result_unavailable": "output"}.get(
                outcome
            )
        if slot_direction:
            message = f"{message} ({slot_direction} {slot})"
        super().__init__(message)
        self.operation = operation
        self.method = method
        self.slot = slot
        self.slot_direction = slot_direction
        self.outcome = outcome
        self.remote_type = remote_type


def _describe(x, caps):
    import torch

    if (
        not isinstance(x, torch.Tensor)
        or x.layout != torch.strided
        or x.device.type != "cpu"
    ):
        raise TypeError("Expected a strided CPU torch.Tensor")
    spec = TensorSpec(tuple(x.shape), str(x.dtype).removeprefix("torch."))
    if spec.dtype not in caps.dtypes:
        raise TypeError(f"Worker does not support {spec.dtype}")
    spec.check(caps.limits)
    return spec


def _snapshot(x, spec):
    data = x.detach().resolve_neg().contiguous().numpy()
    return TensorData(spec, memoryview(data).cast("B") if spec.nbytes else b"")


def _tensor(value):
    import numpy as np
    import torch

    array = np.frombuffer(value.data, dtype=value.spec.dtype).reshape(value.spec.shape)
    return torch.from_numpy(array)


class Method:
    """One loaded method bound to a program on the target."""

    def __init__(self, program, name, inputs, outputs):
        self._program = program
        self._name = name
        self._inputs = inputs
        self._outputs = outputs

    def execute(self, inputs):
        """Send an ordered sequence of values and return independent CPU results."""
        session = self._program._session
        slot = None
        try:
            self._program._check()
            if not isinstance(inputs, Sequence) or len(inputs) != len(self._inputs):
                raise ValueError(
                    f"Expected a flat sequence of {len(self._inputs)} inputs"
                )
            caps = session.capabilities
            values = []
            for slot, (expected, x) in enumerate(zip(self._inputs, inputs)):
                if expected.tensor is None:
                    value = expected.check(x, input=True)
                else:
                    spec = _describe(x, caps)
                    expected.check(spec)
                    value = _snapshot(x, spec)
                values.append(value)
            slot = None
            fields = {"program": self._program._id, "name": self._name}
            frame = encode_values(fields, values, caps.limits)
        except Exception as exc:
            raise RemoteError(
                str(exc),
                operation="execute",
                method=self._name,
                slot=slot,
                outcome="rejected",
            ) from exc

        values = session._request("execute", frame, method=self._name)
        index = None
        try:
            if len(values) != len(self._outputs):
                raise ValueError("Invalid output count")
            result = []
            for index, (slot, v) in enumerate(zip(self._outputs, values)):
                if slot.tensor is None:
                    result.append(slot.check(v))
                else:
                    if not isinstance(v, TensorData):
                        raise ValueError("Missing tensor data")
                    slot.check(v.spec)
                    result.append(_tensor(v))
            return result
        except Exception as exc:
            raise RemoteError(
                str(exc),
                operation="execute",
                method=self._name,
                slot=index,
                outcome="result_unavailable",
            ) from exc


class Program(AbstractContextManager):
    """A fresh program and its method state, independent of cached files."""

    def __init__(self, session, key, signatures):
        self._session = session
        self._id = key
        self._signatures = signatures
        self._methods = {}

    def _check(self):
        if self._id is None or self._session.closed:
            raise ValueError("Closed program")

    def load_method(self, name):
        """Load a named method once and check its slots before execution."""
        index = None
        direction = None
        try:
            self._check()
            if name in self._methods:
                return self._methods[name]
            if name not in self._signatures:
                raise ValueError(f"Unknown method {name!r}")
            io, backends = self._signatures[name]
            unsupported = set(backends) - {
                "XnnpackBackend",
                "CudaBackend",
                "TensorRTBackend",
            }
            if unsupported:
                raise ValueError(f"Unsupported delegates {sorted(unsupported)}")
            caps = self._session.capabilities
            inputs, outputs = [], []
            for direction, slots, destination in (
                ("input", io.inputs, inputs),
                ("output", io.outputs, outputs),
            ):
                for index, value in enumerate(slots):
                    destination.append(_signature.slot(value, caps))
            # A bounded dimension needs at least one digit in the response
            # header. Using the upper bound could reject a smaller valid result.
            descriptors = []
            minimum_bytes = 0
            for index, slot in enumerate(outputs):
                desc = slot.tensor or slot.kind
                if slot.bounded and slot.tensor is not None:
                    desc = TensorSpec((0,) * len(slot.tensor.shape), slot.tensor.dtype)
                descriptors.append(desc)
                minimum_bytes += value_nbytes(desc, caps.limits)
                check_payload_size(minimum_bytes, caps.limits)
            index = None
            value_header({}, descriptors)
            info = self._session._call("load_method", program=self._id, name=name)
            if info != dict(name=name, inputs=len(inputs), outputs=len(outputs)):
                raise ValueError("Worker method metadata disagrees with PTE")
            self._methods[name] = Method(self, name, inputs, outputs)
            return self._methods[name]
        except RemoteError:
            raise
        except Exception as exc:
            raise RemoteError(
                str(exc),
                operation="load_method",
                method=name,
                slot=index,
                slot_direction=direction,
            ) from exc

    def __exit__(self, *exc):
        """Unload the program on context exit."""
        self.close()

    def close(self):
        """Release this program and invalidate its methods."""
        key = self._id
        self._id = None
        self._methods.clear()
        if key is not None and not self._session.closed:
            self._session._call("unload", program=key)


def _identify_program(stack, path, data_path):
    files = {}

    def identify(filename):
        f = stack.enter_context(Path(filename).open("rb"))
        n = os.fstat(f.fileno()).st_size
        if not 0 < n <= MAX_MODEL:
            raise ValueError("Invalid file size")
        key = transfer(f, None, n)
        f.seek(0)
        files[key] = (f, n)
        return key

    model = identify(path)
    data = identify(data_path) if data_path is not None else None
    with mmap.mmap(files[model][0].fileno(), 0, access=mmap.ACCESS_READ) as pte:
        signatures = _signature.signatures(pte)
        if hashlib.sha256(pte).hexdigest() != model:
            raise ValueError("Workstation PTE changed while reading its signature")
    return model, data, signatures, files


def _upload_chunks(f, size):
    """Never let a changed artifact spill into the next HTTP request."""
    if os.fstat(f.fileno()).st_size != size:
        raise ValueError("Artifact size changed before upload")
    remaining = size
    while remaining:
        count = min(remaining, CHUNK)
        chunk = f.read(count)
        remaining -= count
        # Withhold the last chunk if the open file changed size. The worker
        # cannot publish a partial upload and verifies complete ones by digest.
        if len(chunk) != count or (
            not remaining and os.fstat(f.fileno()).st_size != size
        ):
            raise ValueError("Artifact size changed during upload")
        yield chunk


class RemoteRuntime:
    """The target runtime associated with an open session."""

    def __init__(self, session):
        self._session = session

    def load_program(self, path, *, data_path=None):
        """Stream missing verified artifacts and start a new program instance."""
        session = self._session
        if session.closed:
            raise RemoteError("Closed session", operation="load_program")
        with ExitStack() as stack:
            try:
                # Keep the connection on the calling thread while the workstation
                # reads the files. Fast loads need no extra round trip.
                idle = session.capabilities.idle_timeout
                with ThreadPoolExecutor(max_workers=1) as pool:
                    task = pool.submit(_identify_program, stack, path, data_path)
                    while idle:
                        delay = session._last_reply + idle / 2 - time.monotonic()
                        if wait([task], timeout=max(0, delay)).done:
                            break
                        session._call("ping")
                    model, data, signatures, files = task.result()
                filesizes = {k: n for k, (_, n) in files.items()}
                missing = session._call("prepare", files=filesizes)
                for key in missing:
                    f, n = files[key]
                    session._request("model/" + key, _upload_chunks(f, n), size=n)
                key = session._call("load_program", model=model, data=data)
                return Program(session, key, signatures)
            except Exception as exc:
                raise RemoteError(
                    str(exc),
                    operation="load_program",
                    remote_type=getattr(exc, "remote_type", None),
                ) from exc


def _known_fields(cls, info):
    """Ignore additive fields within the negotiated protocol version."""
    return {f.name: info[f.name] for f in fields(cls) if f.name in info}


class Session(AbstractContextManager):
    """One ordered connection and the target resources associated with it."""

    def __init__(self, endpoint, timeout, transfer_timeout=None):
        self._transfer_timeout = (
            timeout if transfer_timeout is None else transfer_timeout
        )
        if sys.byteorder != "little" or not all(
            math.isfinite(t) and t > 0 for t in (timeout, self._transfer_timeout)
        ):
            raise ValueError("Expected little-endian host and positive timeouts")
        self._conn = http.client.HTTPConnection(
            endpoint, timeout=timeout, blocksize=CHUNK
        )
        self._conn.auto_open = False
        self.closed = False
        try:
            self._conn.connect()
            info = self._call("open", protocols=[VERSION], revision=git_version)
            negotiate([info["protocol"]], git_version, info["revision"])
            if not git_version or git_version != info["revision"]:
                warnings.warn(
                    f"ExecuTorch revisions differ or are unknown ({git_version}, {info['revision']}). Compatibility is not guaranteed.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            info["limits"] = Limits(**_known_fields(Limits, info["limits"]))
            for prop in ("value_kinds", "dtypes"):
                info[prop] = tuple(info[prop])
            self.capabilities = Capabilities(**_known_fields(Capabilities, info))
            self.runtime = RemoteRuntime(self)
        except BaseException as exc:
            self._disconnect()
            if isinstance(exc, Exception) and not isinstance(exc, RemoteError):
                raise RemoteError(str(exc), operation="open") from exc
            raise

    def _call(self, op, **args):
        return self._request(op, args, method=args.get("name"))

    def _request(self, op, body, *, method=None, size=None):
        if self.closed:
            raise RemoteError("Closed session", operation=op, method=method)
        verb = "POST"
        if isinstance(body, Frame):
            size, body = body.length, body.chunks
        elif size is not None:
            verb = "PUT"
        else:
            body = json.dumps(body, allow_nan=False).encode()
            size = len(body)
            if size > MAX_CONTROL:
                raise RemoteError("Request too large", operation=op)
        invocation = op == "execute"
        outcome = "unknown" if invocation else None
        idle = None if op == "open" else self.capabilities.idle_timeout
        idle_gap = idle and time.monotonic() - self._last_reply >= idle
        # A socket timeout alone can be extended indefinitely by a trickling peer.
        sock = self._conn.sock
        expired = False

        def expire():
            nonlocal expired
            expired = True
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        # An upload can make steady progress for longer than a method call.
        transfer_request = verb == "PUT" or op == "prepare"
        timeout_message = (
            "transfer timed out" if transfer_request else "client deadline exceeded"
        )
        timer = None
        try:
            if transfer_request:
                sock.settimeout(self._transfer_timeout)
            else:
                timer = threading.Timer(self._conn.timeout, expire)
                timer.daemon = True
                timer.start()
            try:
                self._conn.request(verb, "/" + op, body, {"Content-Length": str(size)})
            except (BrokenPipeError, ConnectionResetError):
                # A busy listener can send 503 before the open request is written.
                if op != "open":
                    raise
            with self._conn.getresponse() as r:
                self._last_reply = time.monotonic()
                if r.status != 200:
                    if r.length is None or r.length > MAX_CONTROL:
                        raise EOFError("Invalid error response")
                    err = json.loads(r.read())
                    if invocation and err.get("outcome") not in (
                        "rejected",
                        "execution_failed",
                        "result_unavailable",
                    ):
                        raise ValueError("Unconfirmed execution outcome")
                    if r.will_close:
                        self._disconnect()
                    raise RemoteError(
                        f"{op}: {err['type']}: {err['error']}",
                        operation=op,
                        method=method,
                        remote_type=err["type"],
                        outcome=err.get("outcome"),
                        slot=err.get("slot"),
                    )
                if invocation:
                    outcome = "result_unavailable"
                if r.length is None or r.will_close:
                    raise EOFError("Invalid response framing")
                if invocation:
                    _, result = read_values(r, r.length, self.capabilities.limits)
                else:
                    if r.length > MAX_CONTROL:
                        raise ValueError("Control response too large")
                    result = json.loads(r.read())
        except RemoteError:
            raise
        except BaseException as exc:
            self._disconnect()
            if not isinstance(exc, Exception):
                raise
            detail = (
                timeout_message
                if expired or isinstance(exc, TimeoutError)
                else str(exc)
            )
            if idle_gap and not expired and isinstance(exc, ConnectionError):
                detail += f" (the {idle}s worker idle timeout may have expired)"
            raise RemoteError(
                f"{op}: {detail}", operation=op, method=method, outcome=outcome
            ) from exc
        finally:
            if timer is not None and timer.ident is not None:
                timer.cancel()
                # cancel() cannot stop a callback that has already started.
                timer.join()
                if expired:
                    self._disconnect()
            if transfer_request and not self.closed:
                sock.settimeout(self._conn.timeout)
        if expired:
            raise RemoteError(
                f"{op}: {timeout_message}", operation=op, method=method, outcome=outcome
            )
        return result

    def _disconnect(self):
        self.closed = True
        self._conn.close()

    def close(self):
        """End the session and wait for the worker to release its slot."""
        sock = self._conn.sock
        try:
            if sock is not None:
                sock.shutdown(socket.SHUT_WR)
                sock.recv(1)
        except OSError:
            # A peer failure still invalidates every local handle.
            pass
        finally:
            self._disconnect()

    def __exit__(self, *exc):
        """Close the session on context exit."""
        self.close()


def connect(
    target: str, *, timeout: float = 330, transfer_timeout: float | None = None
) -> Session:
    """Open a trusted HOST:PORT session with deadlines in seconds.

    For uploads and cache verification, transfer_timeout limits individual
    socket operations and defaults to timeout. Other requests have a total deadline.

    .. warning::
        This API is experimental and may change or be removed without notice.
    """
    return Session(target, timeout, transfer_timeout)
