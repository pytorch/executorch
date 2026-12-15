# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CUDA streams for running delegates on a stream the caller chooses.

.. warning::

    This API is experimental and subject to change without notice.

Example::

    from executorch.runtime import cuda

    s = cuda.Stream()
    with cuda.stream(s):
        outputs = first.execute(inputs)  # e.g. a TensorRT delegate
        second.execute(outputs)  # e.g. a CUDA delegate in another program
    s.close()

Inside the block, the CUDA and TensorRT delegates queue their work on ``s``
instead of their own streams, and so do a program's copies between host and
GPU memory. A call then waits for ``s``. If ``s`` is non-blocking, as a
``Stream`` is, work that other streams still have queued keeps running. A
blocking ``s``, such as a ``cupy.cuda.Stream()`` with default flags, also
waits for work on the legacy default stream. Some steps still wait for more:
the CUDA delegate copies an output whose memory layout has to change through
the legacy default stream, and loading a method's CUDA weights copies each one
with a plain ``cudaMemcpy``, which waits for the legacy default stream and for
blocking streams. Weights an older export keeps in one blob wait for the whole
GPU. A call with GPU inputs or outputs, and ``ExecuTorchResult.to_host()``,
also wait for the whole GPU, so GPU data written on other streams stays safe.

While ``s`` captures a CUDA graph, a call does not wait. The capture records
the call's GPU work on ``s``, and a replay of the graph runs it. What the call
does on the host, such as copying a CPU input into the program's memory,
happens once, during the capture, so export the method with its inputs and
outputs on the GPU. A program's own copy to host memory fails and ends the
capture. A delegate in the method has to support being captured. The CUDA
delegate does, also in the default ``global`` mode, when its AOTI library has
a single-threaded entry point, as recent torch exports do; otherwise it
refuses the call. It also refuses the call until the method has run
successfully once outside a capture, so run the method once before capturing
it. Once the capture has failed, a call with GPU inputs or outputs is refused,
since it can neither wait nor be recorded.

During a capture, the bindings refuse these calls before they record anything,
and the capture goes on:

- Calls that wait for the GPU, such as ``ExecuTorchResult.to_host()``,
  ``torch.from_dlpack()`` of a result, and a call with a CUDA torch input that
  is not in the exported layout. Pass inputs in that layout.
- Calls with ``clone_outputs=True`` on a method with GPU outputs that are not
  bound with ``set_output()``, since the copy waits. Call with
  ``clone_outputs=False``.
- Calls with a tensor on a GPU other than device 0, since a capture only orders
  work on device 0.
- ``ExecuTorchResult.from_host()`` and other copies into GPU memory.
- Loading a method, even one that runs only on the CPU: ``load_method()`` of
  a method that is not loaded yet and a module method's first call, since
  loading can allocate GPU memory.
- Calls that allocate GPU memory: every call of a module method whose GPU
  output is not memory-planned. A method from ``load_method()`` with such an
  output is refused in its first call, and in a call while results still hold
  both its output and the spare buffer the call would switch to. Make one call
  before the capture and let go of its results, or bind the output with
  ``set_output()``.

A call the bindings refuse leaves the method's inputs and outputs as they were,
with 2 exceptions. The first call of a method from ``load_method()``, when
refused for new GPU memory, has already installed its inputs. A call refused
for a reason other than ``clone_outputs=True``, a tensor on another GPU or a
failed capture lets go of the results kept for ``get_outputs()``, which then
returns new ones.

A call also lets go of the inputs and outputs the bindings kept from the
previous call, so make the last call before the capture with the inputs it
uses. A DLPack input is asked to order its producer's work before ``s``, so
write it on ``s``: a producer that works on another stream makes CUDA end the
capture.

Keep the method loaded, and every input, output and result the graph uses
alive, while the graph is in use, and wait for a replay to finish before
reading its outputs. Once a method call is recorded, ``get_outputs()`` and
calls with ``clone_outputs=True`` copy the method's GPU outputs for the rest of
the method's life, since a replay may write them. On ROCm, where CUDA cannot
report what a capture recorded, every call during a capture that reaches the
delegate counts as recorded, also one the delegate refuses. Outputs bound with
``set_output()`` come back as the bound tensor. What happens to memory dropped
during a capture depends on where it is dropped:

- An ``ExecuTorchResult`` upload or copy, or a method output, dropped in the
  block stays allocated until the graph, and every graph made from it, is
  destroyed. The next wait for the GPU through the bindings after that frees
  it. On ROCm it stays allocated until the process exits.
- An upload or copy dropped outside the block, or on another thread, is freed
  at once in relaxed capture mode, so the capture goes on. On ROCm it is freed
  without relaxed mode, which ends a ``global`` capture. If another library
  got it, through ``__dlpack__`` or as a method output returned without a
  copy, the next wait for the GPU through the bindings, or an allocation that
  runs out of memory, frees it instead. Either way, a replay that still reads
  it reads wrong data.
- A method output dropped outside the block, for example with the last owner
  of the method, is freed with ``cudaFree``, which ends a ``global`` capture.

Limits for now: a stream known to be on a CUDA device other than 0 is refused,
and so is the legacy default stream (handle 0, or 1 for ``cudaStreamLegacy``).
Inside a block, the CUDA delegate refuses a method that uses CUDA graphs, and,
in builds with CUDA 13 or newer, a method loaded on a CUDA device other than
the stream's. Builds with CUDA 12 fail that call with a CUDA error. While the
stream captures, it also refuses a method with an off-graph key/value cache, a
method that rebinds per-session mutable state, every call on a GPU without
memory pools, a method loaded on a CUDA device other than the current one, a
method with a constant in host memory or with constants it cannot list, and a
call with an output whose memory layout has to change. That last call has
already recorded its GPU work, so do not use the graph. On Windows, the
delegate can list a method's constants only if it was exported with torch 2.13
or newer. A call the delegate refuses fails like any other failed call: its
inputs stay installed, and ``get_outputs()`` raises until a call succeeds. A
``Stream`` is checked on the device it was created on, whatever wrapper selects
it. Any other stream is refused if its wrapper reports another device. In
builds with CUDA 13 or newer, ExecuTorch also asks CUDA for the stream's
device, so it is refused even if its wrapper does not say so, except while the
stream captures a CUDA graph, when CUDA cannot be asked. This module does not
need PyTorch; ``torch.cuda.Stream`` works because it has ``__cuda_stream__``.

As in PyTorch, the selection belongs to the thread, not to an asyncio task, so
do not await or yield inside a block. Blocks end on the thread that started
them, innermost first. A block also ends when its thread ends, or when its
scope object is dropped on that thread. A scope object dropped on another
thread cannot end the block, so the stream stays selected until the thread
that started the block ends. A ``Stream`` cannot be closed while any block
selects its handle, and a closed one is refused. A stream given only by its
handle, for example through ``ExternalStream``, must stay alive while
selected: CUDA has no safe way to tell a destroyed handle from a live one, so
this module cannot refuse one, and using one can crash the process.
"""

import contextlib
import operator
import threading
import weakref
from typing import Any, Optional, Tuple, Union

# Every open Stream by handle, so a selection of its handle through any wrapper
# is checked and counted by the Stream itself.
_streams: "weakref.WeakValueDictionary[int, Stream]" = weakref.WeakValueDictionary()


def _bindings() -> Any:
    from executorch.extension.pybindings import _C as native

    if not hasattr(native, "_CallerStreamScope"):
        raise RuntimeError("CUDA streams need ExecuTorch built with CUDA support")
    return native


class Stream:
    """A non-blocking CUDA stream, destroyed by close() or garbage collection.

    ``device`` is the CUDA device to create it on; None means the current one.
    """

    def __init__(self, device: Optional[int] = None) -> None:
        self._native = _bindings()._CudaStream(-1 if device is None else device)
        self.device = self._native.device
        _streams[self._native.handle] = self

    @property
    def cuda_stream(self) -> int:
        """The stream handle, or 0 once closed."""
        return self._native.handle

    def __cuda_stream__(self) -> Tuple[int, int]:
        handle = self.cuda_stream
        if not handle:
            raise RuntimeError("This CUDA stream is closed")
        return (0, handle)

    def close(self) -> None:
        """Destroys the stream. Refused while a block selects its handle."""
        handle = self._native.handle
        self._native.close()
        if _streams.get(handle) is self:
            del _streams[handle]

    def __reduce__(self) -> Any:
        # A copy would only alias this stream and close together with it.
        raise TypeError("A CUDA stream cannot be copied or pickled")


class ExternalStream:
    """A CUDA stream someone else created and keeps alive; never destroyed here.

    ``device`` is the CUDA device it belongs to, if known, as an index or a
    string such as ``"cuda:1"``; stream() refuses a device other than 0.
    """

    def __init__(
        self, stream_ptr: int, device: Optional[Union[int, str]] = None
    ) -> None:
        self.device = device
        self.cuda_stream = stream_ptr

    def __cuda_stream__(self) -> Tuple[int, int]:
        return (0, self.cuda_stream)


def _device_index(s: Any) -> Optional[int]:
    # The device is a torch.device (index), a cuda.core Device (device_id), or
    # for ExternalStream an int or a string such as "cuda:1"; CuPy keeps
    # device_id on the stream, with -1 for unknown.
    device = getattr(s, "device", None)
    if device is None:
        device = getattr(s, "device_id", None)
    if isinstance(device, str):
        device = device.partition(":")[2] or None
        return None if device is None else int(device)
    raw: Any = getattr(device, "index", getattr(device, "device_id", device))
    try:
        return operator.index(raw)
    except TypeError:
        return None


def _target(s: Any) -> Any:
    # An owned stream is checked and counted under its own lock on entry, so a
    # closed one is refused and an entered one cannot be closed.
    if isinstance(s, Stream):
        return s._native
    version, handle = s.__cuda_stream__()
    if version != 0:
        raise ValueError(f"Unsupported __cuda_stream__ protocol version {version}")
    owner = _streams.get(handle)
    if owner is not None:
        return owner._native
    index = _device_index(s)
    if index is not None and index > 0:
        raise RuntimeError("Only a stream on CUDA device 0 can be selected for now")
    # The native scope refuses the legacy default stream, handle 0 or 1.
    return handle


_RESERVED = object()


class _StreamScope:
    def __init__(self, s: Any) -> None:
        if not hasattr(s, "__cuda_stream__"):
            raise TypeError(
                "stream() takes an object with __cuda_stream__, such as "
                "executorch.runtime.cuda.Stream or torch.cuda.Stream"
            )
        self._stream = s
        # One native scope per entering thread, so threads that share this
        # object cannot replace each other's. The native side keeps the
        # ordering and thread rules, and ends a block whose thread ended.
        self._local = threading.local()

    def __enter__(self) -> Any:
        if getattr(self._local, "scope", None) is not None:
            raise RuntimeError("This CUDA stream scope is already active")
        # Reserved before any producer code runs, so a re-entrant
        # __cuda_stream__ cannot enter twice.
        self._local.scope = _RESERVED
        scope = None
        try:
            scope = _bindings()._CallerStreamScope(_target(self._stream))
            scope.__enter__()
            self._local.scope = scope
        except BaseException:
            self._local.scope = None
            if scope is not None:
                with contextlib.suppress(Exception):
                    scope.__exit__(None, None, None)
            raise
        return self._stream

    def __exit__(self, *exc_info: Any) -> None:
        scope = getattr(self._local, "scope", None)
        if scope is None or scope is _RESERVED:
            raise RuntimeError("This CUDA stream scope is not active on this thread")
        try:
            # Refused when blocks end out of order; the native side then ends
            # this block when the blocks started after it end.
            scope.__exit__(None, None, None)
        finally:
            self._local.scope = None


def stream(s: Any) -> _StreamScope:
    """Makes ``s`` the CUDA stream for delegates run by this thread in the block.

    An exit out of order is refused, and that block then ends when the blocks
    started after it end. The module docstring lists the other rules.

    Args:
        s: A Stream, an ExternalStream, or any object with ``__cuda_stream__``.

    Returns:
        A context manager whose ``as`` value is ``s``.
    """
    return _StreamScope(s)


def empty_cache() -> None:
    """Gives GPU memory that the CUDA allocator's pool holds unused back to the GPU.

    The memory of a dropped ``ExecuTorchResult`` upload or copy stays in the
    CUDA allocator's pool, so later results reuse it without asking the driver,
    as torch keeps freed tensors in its cache. Like ``torch.cuda.empty_cache()``,
    this releases everything the pool holds unused, so other processes can use
    it, including results that another library got, through ``__dlpack__`` or
    as a method output returned without a copy, and that were dropped since
    the last wait for the GPU. It also trims unused CUDA graph memory on those
    GPUs, as destroying the last CUDA delegate does. The CUDA delegates share
    the pool, so their next run grows it again. It waits for each GPU it
    releases memory on, so it is refused while the selected stream captures a
    CUDA graph, and it ends a capture running on another thread. It does
    nothing in a build without CUDA support, or on ROCm, where results do not
    use the pool.
    """
    from executorch.extension.pybindings import _C as native

    if hasattr(native, "_empty_cache"):
        native._empty_cache()
