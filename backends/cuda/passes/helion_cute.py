# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compile a Helion CuTe kernel call into a C function AOTInductor links.

The CUDA backend cannot run Helion's CuTe launcher at inference: it needs Python,
Helion and the CuTe DSL. Helion's ahead-of-time C export
(``helion.experimental.cute_export``) compiles the call's launch instead, one
object file with a plain C entry point per config (of fixed shapes, or by ranges
of one runtime size M), and writes a checked C++ launcher for it: the checks of
every tensor's dtype, layout, alignment and overlap, and the dispatch by M. A
generated C shim adapts that launcher to the AOTInductor custom-op ABI. The shim
and the launch objects go into a static library the AOTInductor ``.so`` links, so
the kernel ends up inside the ``.pte`` like the Triton kernels AOTInductor
compiles. The launch is registered as a custom op whose calls AOTInductor lowers
to the shim.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import hashlib
import importlib
import inspect
import itertools
import shutil
import subprocess
import tempfile
import threading
import weakref
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import sympy
import torch
from torch._inductor.cpp_builder import get_cpp_compiler
from torch._inductor.runtime.cache_dir_utils import cache_dir
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.multiprocessing.reductions import StorageWeakRef

_OP_NAMESPACE = "helion_cute"
_EXPORT_REQUIREMENT = (
    "Helion with its ahead-of-time C export (helion.experimental.cute_export: "
    "export by ranges of M, strides in M, write_c_launcher) and "
    "nvidia-cutlass-dsl 4.7 or newer"
)
_RUNTIME_LIBRARY = "helion_cute_runtime"
# The smallest runtime size a dynamic launch serves: Helion specializes sizes 0
# and 1.
_MIN_DYNAMIC_SIZE = 2

_SHIM_TEMPLATE = """\
#include "{prefix}_launch.h"

#include <cstdint>
#include <cstdio>

struct AtenTensorOpaque;
using AtenTensorHandle = AtenTensorOpaque*;
using AOTITorchError = int32_t;
extern "C" AOTITorchError aoti_torch_get_data_ptr(AtenTensorHandle, void**);
extern "C" AOTITorchError aoti_torch_get_dtype(AtenTensorHandle, int32_t*);
extern "C" AOTITorchError aoti_torch_get_dim(AtenTensorHandle, int64_t*);
extern "C" AOTITorchError aoti_torch_get_sizes(AtenTensorHandle, int64_t**);
extern "C" AOTITorchError aoti_torch_get_strides(AtenTensorHandle, int64_t**);
extern "C" AOTITorchError aoti_torch_get_device_index(AtenTensorHandle, int32_t*);
extern "C" AOTITorchError aoti_torch_get_current_cuda_stream(int32_t, void**);

extern "C" AOTITorchError {shim}({parameters}, AtenTensorHandle* /*unused*/) {{
  const AtenTensorHandle handles[{count}] = {{{handles}}};
  helion_cute_tensor tensors[{count}];
  for (int i = 0; i < {count}; ++i) {{
    int64_t* sizes = nullptr;
    int64_t* strides = nullptr;
    if (aoti_torch_get_data_ptr(handles[i], &tensors[i].data) != 0 ||
        aoti_torch_get_dtype(handles[i], &tensors[i].dtype) != 0 ||
        aoti_torch_get_dim(handles[i], &tensors[i].rank) != 0 ||
        aoti_torch_get_sizes(handles[i], &sizes) != 0 ||
        aoti_torch_get_strides(handles[i], &strides) != 0) {{
      fprintf(stderr, "{prefix}: cannot read argument %d\\n", i);
      return 1;
    }}
    tensors[i].sizes = sizes;
    tensors[i].strides = strides;
  }}
  int32_t device = 0;
  void* stream = nullptr;
  if (aoti_torch_get_device_index(handles[0], &device) != 0 ||
      aoti_torch_get_current_cuda_stream(device, &stream) != 0) {{
    fprintf(stderr, "{prefix}: cannot get the current CUDA stream\\n");
    return 1;
  }}
  char error[512] = "";
  const int32_t status = {prefix}_launch(
      tensors, {count}, static_cast<cudaStream_t>(stream), error, sizeof(error));
  if (status != 0) {{
    fprintf(stderr, "{prefix}: %s (status %d)\\n", error, status);
  }}
  return status;
}}
"""


class _ExportedLaunch(NamedTuple):
    op: Any
    shim_declaration: str
    library: str
    library_directory: Path
    # The host function whose launch was exported, and the positions of the
    # launch's arguments a call passes the op (the export's tensors).
    host_function: Callable[..., Any] | None = None
    positions: tuple[int, ...] = ()


class _ProgramLaunches(threading.local):
    def __init__(self) -> None:
        self.launches: dict[str, _ExportedLaunch] = {}
        self.last_had_launches = False


class _ExportState:
    """The launches exported in this process, and those of each thread's program.

    Shim declarations are (re)written on the compiling thread by
    ``link_exported_launches``, because Inductor's config is thread-local.
    The supported fallback kernels and the archive *link* are per program:
    ``AotiBackend.preprocess`` runs ``LowerHelionPass`` and then, on the same
    thread, enters ``link_exported_launches`` for the compile, so a thread's
    program launches are exactly the archives its next compile on that thread
    links. Calling ``LowerHelionPass`` outside that flow leaves the thread's
    launches recorded until the next pass run (``begin_program``) or link.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.library: torch.library.Library | None = None
        self.exported: dict[str, _ExportedLaunch] = {}
        self.prefix_locks: dict[str, threading.Lock] = {}
        self.library_directories: set[Path] = set()
        self.cleanup_registered = False
        self.per_thread = _ProgramLaunches()

    def program_launches(self) -> dict[str, _ExportedLaunch]:
        return self.per_thread.launches

    def prefix_lock(self, prefix: str) -> threading.Lock:
        with self.lock:
            return self.prefix_locks.setdefault(prefix, threading.Lock())

    def track_library_directory(self, directory: Path) -> None:
        self.library_directories.add(directory)
        if not self.cleanup_registered:
            self.cleanup_registered = True
            atexit.register(self._remove_library_directories)

    def _remove_library_directories(self) -> None:
        for directory in self.library_directories:
            shutil.rmtree(directory, ignore_errors=True)


_STATE = _ExportState()


@functools.cache
def cute_export() -> Any:
    """``helion.experimental.cute_export``, checked for what the lowering calls."""
    try:
        module = importlib.import_module("helion.experimental.cute_export")
    except ImportError as error:
        raise RuntimeError(
            f"Helion CuTe lowering needs {_EXPORT_REQUIREMENT}"
        ) from error
    missing = [
        name
        for name in (
            "export_cute_kernel_to_c",
            "symbolic_arguments",
            "build_cuda_runtime_forwards",
            "LAUNCHER_PARAMETER",
        )
        if not hasattr(module, name)
    ]
    if not hasattr(getattr(module, "CuteKernelExport", None), "write_c_launcher"):
        missing.append("CuteKernelExport.write_c_launcher")
    if missing:
        raise RuntimeError(
            f"Helion CuTe lowering needs {_EXPORT_REQUIREMENT}; this Helion's "
            f"cute_export lacks {', '.join(missing)}"
        )
    return module


def _root() -> Path:
    root = Path(cache_dir()) / "executorch_helion_cute"
    root.mkdir(parents=True, exist_ok=True)
    return root


_RUNTIME_LOCK = threading.Lock()


def _runtime_archive_directory() -> Path:
    """The directory of Helion's CUDA runtime forwards archive, built once per
    user and source: every program links it once, however many launches it
    holds."""
    module = cute_export()
    forwards = importlib.import_module("helion.runtime.cute._c_export")
    source = getattr(forwards, "cuda_runtime_forwards_source", lambda: "")()
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    directory = _root() / f"runtime_{digest}"
    with _RUNTIME_LOCK:
        if not (directory / f"lib{_RUNTIME_LIBRARY}.a").is_file():
            module.build_cuda_runtime_forwards(directory, _RUNTIME_LIBRARY)
    return directory


def _register_op(
    prefix: str,
    mutable: Sequence[bool],
    launch: Callable[..., None],
) -> Any:
    arguments = ", ".join(
        f"Tensor(a{i}!) t{i}" if m else f"Tensor t{i}" for i, m in enumerate(mutable)
    )
    with _STATE.lock:
        if _STATE.library is None:
            _STATE.library = torch.library.Library(_OP_NAMESPACE, "FRAGMENT")
        library = _STATE.library
    # The kernel is compiled for the exported sizes and strides.
    library.define(
        f"{prefix}({arguments}) -> ()", tags=(torch.Tag.needs_exact_strides,)
    )

    def fake(*tensors: torch.Tensor) -> None:
        return None

    library.impl(prefix, launch, "CUDA")
    torch.library.register_fake(f"{_OP_NAMESPACE}::{prefix}", fake, lib=library)
    return getattr(getattr(torch.ops, _OP_NAMESPACE), prefix).default


def _build_archive(export: Any, workdir: Path) -> tuple[Path, str]:
    """Write the export's checked launcher and the shim over it, and archive
    the shim with the launch objects. Returns the archive's directory and the
    shim's declaration."""
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        raise RuntimeError("Helion CuTe lowering needs a CUDA toolkit (CUDA_HOME)")
    prefix = export.prefix
    export.write_c_launcher(workdir / f"{prefix}_launch.h")
    shim = f"aoti_torch_cuda_{prefix}"
    count = len(export.tensors)
    parameters = ", ".join(f"AtenTensorHandle t{i}" for i in range(count))
    (workdir / "shim.cpp").write_text(
        _SHIM_TEMPLATE.format(
            prefix=prefix,
            shim=shim,
            parameters=parameters,
            count=count,
            handles=", ".join(f"t{i}" for i in range(count)),
        )
    )
    objects = [str(launch.object_path) for launch in export.launches]
    try:
        subprocess.run(
            [
                get_cpp_compiler(),
                "-c",
                "-fPIC",
                "-O2",
                "-std=c++17",
                *(
                    f"-I{d}"
                    for d in dict.fromkeys(
                        str(launch.header_path.parent) for launch in export.launches
                    )
                ),
                f"-I{workdir}",
                f"-I{CUDA_HOME}/include",
                str(workdir / "shim.cpp"),
                "-o",
                str(workdir / "shim.o"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                shutil.which("ar") or "ar",
                "rcs",
                str(workdir / f"lib{prefix}.a"),
                str(workdir / "shim.o"),
                *objects,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"Helion CuTe lowering failed to build the launch library: {error.stderr}"
        ) from error
    except OSError as error:
        raise RuntimeError(
            f"Helion CuTe lowering cannot run the C++ compiler or ar: {error}"
        ) from error
    # A directory of its own per export, created only once the build
    # succeeded, so a process never links an archive another process wrote
    # under the same name.
    library_directory = Path(tempfile.mkdtemp(prefix=f"{prefix}_", dir=_root()))
    shutil.copyfile(workdir / f"lib{prefix}.a", library_directory / f"lib{prefix}.a")
    _STATE.track_library_directory(library_directory)
    return (
        library_directory,
        f"AOTITorchError {shim}({parameters}, AtenTensorHandle* ret)",
    )


def _hint(size: Any) -> int:
    if isinstance(size, int):
        return size
    value = size.node.hint
    if value is None:
        raise NotImplementedError(
            f"Helion CuTe lowering needs an example value of the size {size}"
        )
    return int(value)


# Device memory left free beside an export's examples: the program being
# lowered holds its own tensors on the export GPU meanwhile.
EXAMPLE_HEADROOM_BYTES = 1 << 30


def example_bytes(fakes: Sequence[torch.Tensor]) -> int:
    """Bytes of real examples of ``fakes``' layouts (``_example``): each one's
    extent, its runtime size at its example value."""
    total = 0
    for fake in fakes:
        shape = tuple(_hint(s) for s in fake.shape)
        stride = tuple(_hint(s) for s in fake.stride())
        if 0 not in shape:
            extent = 1 + sum((n - 1) * s for n, s in zip(shape, stride))
            total += extent * fake.element_size()
    return total


def free_device_bytes(device: torch.device) -> int | None:
    """Free bytes on CUDA ``device``, or None for another device."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return int(torch.cuda.mem_get_info(device)[0])


def example_memory_refusal(needed: int, device: torch.device) -> str | None:
    """Why ``needed`` bytes of examples cannot be backed on ``device`` beside
    ``EXAMPLE_HEADROOM_BYTES``, or None when they can (or the device is not a
    CUDA one)."""
    free = free_device_bytes(device)
    if free is None or needed + EXAMPLE_HEADROOM_BYTES <= free:
        return None
    return (
        f"{needed / 2**20:.0f} MiB of example operands, more than the "
        f"{free / 2**20:.0f} MiB free on the export GPU less "
        f"{EXAMPLE_HEADROOM_BYTES >> 20} MiB of headroom"
    )


def _example(fake: torch.Tensor) -> torch.Tensor:
    """A real tensor with ``fake``'s layout, a runtime size at its example
    value, at the start of its storage; uninitialized, as the host code reads
    no data."""
    shape = tuple(_hint(s) for s in fake.shape)
    stride = tuple(_hint(s) for s in fake.stride())
    extent = 0 if 0 in shape else 1 + sum((n - 1) * s for n, s in zip(shape, stride))
    base = torch.empty(extent, dtype=fake.dtype, device=fake.device)
    return base.as_strided(shape, stride)


def _runtime_symbol(fake_arguments: Sequence[torch.Tensor]) -> Any:
    symbols = {
        symbol
        for fake in fake_arguments
        for size in fake.shape
        if isinstance(size, torch.SymInt)
        for symbol in size.node.expr.free_symbols
    }
    if len(symbols) != 1:
        raise NotImplementedError(
            "Helion CuTe lowering of dynamic shapes takes one runtime size; the "
            f"call's sizes hold {sorted(map(str, symbols))}"
        )
    return next(iter(symbols))


def _finite_bound(bound: Any) -> int | None:
    """A sympy bound as an int, or None when it is unbounded (sympy's oo or
    torch's int_oo, which reports is_finite)."""
    from torch.utils._sympy.numbers import int_oo

    if bound == int_oo or not bool(bound.is_finite):
        return None
    return int(bound)


def _m_bounds(
    fake_arguments: Sequence[torch.Tensor],
    symbol: Any,
    first: int,
    declared_ranges: Any,
) -> tuple[int, int | None]:
    """M's range over the program: its shape environment's, widened to what
    ``declared_ranges`` (the program's ``range_constraints``, for a call every
    M the program admits reaches) declares. Export bounds a backed size below
    by 2 (it specializes sizes 0 and 1), so a dimension declared with
    ``min=1`` has a shape-environment range starting at 2 while the program
    still admits M = 1, which a launch starting at ``first`` cannot serve."""
    size = next(
        s
        for fake in fake_arguments
        for s in fake.shape
        if isinstance(s, torch.SymInt) and symbol in s.node.expr.free_symbols
    )
    shape_env = size.node.shape_env
    assert shape_env is not None
    bounds = shape_env.bound_sympy(symbol)
    low, high = int(bounds.lower), _finite_bound(bounds.upper)
    declared = (declared_ranges or {}).get(symbol)
    if declared is not None:
        declared_low = int(declared.lower)
        if declared_low < low and declared_low < first:
            raise NotImplementedError(
                f"Helion CuTe lowering found a program that declares M >= "
                f"{declared_low}, but the kernel's dynamic launches start at "
                f"M = {first} (Helion specializes sizes 0 and 1): declare "
                f"M >= {first} or keep the call off Helion"
            )
        low = min(low, declared_low)
        declared_high = _finite_bound(declared.upper)
        if declared_high is None or (high is not None and declared_high > high):
            high = declared_high
    return max(low, _MIN_DYNAMIC_SIZE), high


def _in_m(value: Any, symbol: Any) -> int | str:
    """A size or stride of the call: an int, or its expression in M."""
    if isinstance(value, torch.SymInt) and value.node.expr.free_symbols:
        return str(value.node.expr.subs(symbol, sympy.Symbol("M")))
    return int(value)


# A number per Python function a kernel wraps, never reused: the export cache
# keys on it, so two kernels of one source text that bind different module
# globals, closure cells or defaults never share an export. Weak, so a function
# keeps no number past its life.
_KERNEL_TOKENS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_PINNED_KERNEL_TOKENS: dict[int, tuple[Any, int]] = {}
_NEXT_KERNEL_TOKEN = itertools.count()
_KERNEL_TOKENS_LOCK = threading.Lock()


def _kernel_token(fn: Any) -> int:
    """``fn``'s number of its own (``_KERNEL_TOKENS``)."""
    with _KERNEL_TOKENS_LOCK:
        try:
            token = _KERNEL_TOKENS.get(fn)
            if token is None:
                token = _KERNEL_TOKENS[fn] = next(_NEXT_KERNEL_TOKEN)
        except TypeError:
            # not weakly referenceable: held for the process, so its id is
            # never another function's
            token = _PINNED_KERNEL_TOKENS.setdefault(
                id(fn), (fn, next(_NEXT_KERNEL_TOKEN))
            )[1]
    return token


def _kernel_key(kernel: Any) -> str:
    """The kernel's implementation and settings: what, with its configs and the
    call's layouts and alignments, its export depends on. Its source text is
    not all of its implementation (the function's module globals and closure
    are not in it), so the key also names the function itself: kernels of one
    text over different functions never share an export, and a kernel its
    caller keeps (the attention swap's, one per layer kind) still exports once
    per layout."""
    try:
        source = kernel.kernel_source()
    except (OSError, TypeError):
        code = kernel.fn.__code__
        source = repr((code.co_filename, code.co_code, code.co_consts))
    return repr(
        (
            kernel.name,
            _kernel_token(kernel.fn),
            source,
            sorted(kernel.settings.to_dict().items(), key=str),
        )
    )


def _mutable_tensors(
    export: Any,
    examples: tuple[torch.Tensor, ...],
    mutated_arguments: frozenset[int],
) -> list[bool]:
    """Per tensor of the export's calls, whether the kernel writes it: a tensor
    the host code allocates, or an argument the captured call mutates. Runs
    the export's host code on ``examples`` with a launcher that records the
    launch."""
    launches: list[tuple[object, ...]] = []

    def record(cute_kernel: Any, grid: Any, *args: object, **kwargs: Any) -> None:
        launches.append(args)

    host = export.launches[0].host_function
    with torch.no_grad():
        host(*examples, **{cute_export().LAUNCHER_PARAMETER: record})
    (args,) = launches
    argument_of = {
        StorageWeakRef(a.untyped_storage()): i for i, a in enumerate(examples)
    }
    mutable = []
    for tensor in export.tensors:
        launched = args[tensor.index]
        assert isinstance(launched, torch.Tensor)
        index = argument_of.get(StorageWeakRef(launched.untyped_storage()))
        mutable.append(index is None or index in mutated_arguments)
    return mutable


def export_cute_call(
    kernel: Any,
    fake_arguments: tuple[torch.Tensor, ...],
    ranges: Sequence[tuple[int, int | None]] | None,
    mutated_arguments: frozenset[int],
    aligned_arguments: frozenset[int],
    declared_ranges: Any = None,
    disjoint_arguments: frozenset[int] = frozenset(),
) -> tuple[Callable[..., None], Any, Callable[..., Any]]:
    """Export a Helion CuTe call through Helion's ahead-of-time C export.

    A call of static sizes exports its kernel's one config; a call whose sizes
    hold one runtime size M exports one launch per config of its kernel, the
    ``i``-th serving ``ranges[i]`` (first, last or None) of M, over M's range
    in the program (``_m_bounds``). Every call's pointer alignment is 16 bytes
    for an argument in ``aligned_arguments`` and the element size for the
    others; ``mutated_arguments`` are the arguments the call writes.
    ``disjoint_arguments`` are read-only arguments whose declared span may run
    past their allocation over other tensors that the call never reads there
    (the off-graph KV storage views): the launch leaves them out of its
    overlap checks (``_assume_disjoint``).

    Returns a launcher with Helion's launcher signature that calls the custom
    op the export was registered as, that op, and the host function whose
    launch was exported: tracing the host function with the launcher records
    the op in place of the launch.
    """
    module = cute_export()
    alignments = [
        16 if i in aligned_arguments else None for i in range(len(fake_arguments))
    ]
    symbols = {
        symbol
        for fake in fake_arguments
        for size in (*fake.shape, *fake.stride())
        if isinstance(size, torch.SymInt)
        for symbol in size.node.expr.free_symbols
    }
    bounds: tuple[int, int | None] | None = None
    m_dims: list[tuple[int, int]] = []
    m_symbol = None
    configs: Any = kernel.configs[0] if kernel.configs else None
    if symbols:
        symbol = m_symbol = _runtime_symbol(fake_arguments)
        ranges = tuple(ranges or ((_MIN_DYNAMIC_SIZE, None),))
        if len(ranges) != len(kernel.configs):
            raise NotImplementedError(
                f"Helion CuTe lowering found {len(ranges)} M ranges for "
                f"{len(kernel.configs)} configs"
            )
        bounds = _m_bounds(fake_arguments, symbol, ranges[0][0], declared_ranges)
        m_dims = [
            (i, d)
            for i, fake in enumerate(fake_arguments)
            for d, size in enumerate(fake.shape)
            if isinstance(size, torch.SymInt) and size.node.expr == symbol
        ]
        configs = [
            (first, last, config)
            for (first, last), config in zip(ranges, kernel.configs)
        ]
    elif len(kernel.configs) != 1:
        raise ValueError(
            "Select one Helion config offline with @helion.kernel(config=...) "
            "before CUDA lowering"
        )
    layouts = [
        (
            tuple(None if (i, d) in m_dims else int(n) for d, n in enumerate(f.shape)),
            # A size-1 stride never moves an address: one effective layout is
            # one export. A stride computed from M is its expression in M.
            tuple(
                1 if (i, d) not in m_dims and int(n) == 1 else _in_m(st, m_symbol)
                for d, (n, st) in enumerate(zip(f.shape, f.stride()))
            ),
            f.dtype,
        )
        for i, f in enumerate(fake_arguments)
    ]
    key = repr(
        (
            _kernel_key(kernel),
            repr(configs),
            layouts,
            alignments,
            bounds,
            sorted(mutated_arguments),
            sorted(disjoint_arguments),
            torch.cuda.get_device_capability(fake_arguments[0].device),
        )
    )
    prefix = f"helion_cute_{hashlib.sha256(key.encode()).hexdigest()[:24]}"
    # The global lock guards only the exported map; exporting takes the
    # per-prefix lock, so other lowerings are not stuck behind this kernel's
    # CuTe compile and one prefix is still exported once.
    with _STATE.prefix_lock(prefix):
        with _STATE.lock:
            exported = _STATE.exported.get(prefix)
        if (
            exported is None
            or not (exported.library_directory / f"lib{prefix}.a").is_file()
        ):
            with unset_fake_temporarily():
                # the examples back each argument's whole extent (a storage
                # view's is its whole pool): refuse before allocating
                refusal = example_memory_refusal(
                    example_bytes(fake_arguments), fake_arguments[0].device
                )
                if refusal is not None:
                    raise RuntimeError(
                        f"Helion CuTe lowering of {kernel.name!r} would allocate "
                        f"{refusal} for its C export: free memory on the export "
                        "GPU, or keep the call off Helion"
                    )
                examples = tuple(_example(f) for f in fake_arguments)
                args = (
                    examples if bounds is None else _symbolic(examples, m_dims, bounds)
                )
            with tempfile.TemporaryDirectory(dir=_root()) as directory:
                workdir = Path(directory)
                export = module.export_cute_kernel_to_c(
                    kernel,
                    args,
                    configs,
                    workdir,
                    prefix,
                    input_alignment=alignments,
                    **_assume_disjoint(module, disjoint_arguments, mutated_arguments),
                )
                _check_export(export, bounds)
                library_directory, declaration = _build_archive(export, workdir)
            if exported is None:
                with unset_fake_temporarily():
                    mutable = _mutable_tensors(export, examples, mutated_arguments)
                exported = _ExportedLaunch(
                    _register_op(prefix, mutable, export.launch),
                    declaration,
                    prefix,
                    library_directory,
                    export.launches[0].host_function,
                    tuple(tensor.index for tensor in export.tensors),
                )
            else:
                # The cached archive is gone (its cache directory was cleared
                # under a long-lived process): the op is still registered, and
                # defining it again would raise.
                exported = exported._replace(library_directory=library_directory)
            with _STATE.lock:
                _STATE.exported[prefix] = exported
    record_program_launch(exported)
    op, positions = exported.op, exported.positions

    def launch_op(cute_kernel: Any, grid: Any, *args: object, **kwargs: Any) -> None:
        op(*(args[p] for p in positions))

    assert exported.host_function is not None
    return launch_op, op, exported.host_function


def _symbolic(
    examples: tuple[torch.Tensor, ...],
    m_dims: Sequence[tuple[int, int]],
    bounds: tuple[int, int | None],
) -> tuple[object, ...]:
    """Fake tensors of ``examples``' layouts whose ``m_dims`` are one runtime
    size M over ``bounds``, in a shape environment of their own (Helion's
    ``symbolic_arguments``): the program's holds other sizes and guards that
    M's export must not see."""
    low, high = bounds
    m = torch.export.Dim(
        "helion_cute_m", min=low, **({} if high is None else {"max": high})
    )
    dims: dict[int, dict[int, Any]] = {}
    for index, dim in m_dims:
        dims.setdefault(index, {})[dim] = m
    return cute_export().symbolic_arguments(
        examples, tuple(dims.get(i) for i in range(len(examples)))
    )


def _assume_disjoint(
    module: Any, disjoint_arguments: frozenset[int], mutated_arguments: frozenset[int]
) -> dict[str, Any]:
    """The export's ``assume_disjoint`` for ``disjoint_arguments`` (none
    without them): Helion's C export leaves those tensor arguments out of
    every pair its launcher checks for overlap, and keeps their dtype, layout
    and alignment checks. They must be read-only."""
    if not disjoint_arguments:
        return {}
    written = sorted(disjoint_arguments & mutated_arguments)
    if written:
        raise ValueError(
            f"Helion CuTe lowering: disjoint arguments {written} are written; "
            "only read-only arguments may leave the overlap checks"
        )
    parameters = inspect.signature(module.export_cute_kernel_to_c).parameters
    if "assume_disjoint" not in parameters:
        raise RuntimeError(
            "Helion CuTe lowering of a call with disjoint arguments needs "
            "export_cute_kernel_to_c's assume_disjoint: this Helion is too old; "
            "update Helion"
        )
    return {"assume_disjoint": sorted(disjoint_arguments)}


def _check_export(export: Any, bounds: tuple[int, int | None] | None) -> None:
    """Refuse an export a call cannot run: one whose launch takes runtime
    scalars (the op passes tensors), or, by ranges of M, one that serves less
    than the program's M range ``bounds``."""
    if export.scalars:
        raise NotImplementedError(
            "Helion CuTe lowering supports launches whose runtime arguments are "
            "tensors; this launch takes scalars"
        )
    if bounds is None:
        return
    first, last = export.bounds
    if first > bounds[0] or (bounds[1] is None or last < bounds[1]):
        raise NotImplementedError(
            f"Helion CuTe lowering found launches serving M in [{first}, {last}] "
            "(each range up to where its tensors stay within its index type's "
            "reach and its grid within CUDA's limits), short of the program's "
            f"M range [{bounds[0]}, {'unbounded' if bounds[1] is None else bounds[1]}]"
        )


def begin_program() -> None:
    """Forget the launches of the previous program lowered on this thread."""
    _STATE.program_launches().clear()
    _STATE.per_thread.last_had_launches = False


def note_existing_launches(modules: Any) -> None:
    """Record launches a program already contains as this thread's launches.

    A program lowered by an earlier ``LowerHelionPass`` call holds
    ``helion_cute::`` ops but no Helion calls, so nothing new is exported
    when the backend lowers it; its archives must still link (and its PTX
    flag must still be suppressed).
    """
    with _STATE.lock:
        exported = list(_STATE.exported.values())
    if not exported:
        return
    for module in modules:
        for node in module.graph.nodes:
            # Edge conversion rewraps the op target, and functionalization
            # wraps a writing call in auto_functionalized with the op as its
            # first argument, so match the launch's unique prefix in either.
            target = str(node.target)
            if node.args:
                target += str(node.args[0])
            for launch in exported:
                if launch.library in target:
                    record_program_launch(launch)


def record_program_launch(exported: _ExportedLaunch) -> None:
    """Record a launch as part of this thread's program.

    Any number of distinct launches may be recorded: each was exported
    under its own prefix, registered as its own op and archived in its
    own library, and the link adds every recorded archive.
    """
    _STATE.program_launches()[exported.library] = exported


def last_program_had_launches() -> bool:
    """Whether this thread's last completed compile linked CuTe launches."""
    return _STATE.per_thread.last_had_launches


def current_program_launches() -> list[_ExportedLaunch]:
    """The launches recorded for this thread's program so far."""
    return list(_STATE.program_launches().values())


def exported_fallback_kernels() -> dict[str, None]:
    """This thread's program launches, as supported fallback kernels.

    The collector that reads this set records only into the compiling
    thread's collector, so a per-program set cannot fail another thread's
    compile, and an op the program contains but this compile never
    recorded (for example a scan miss) is reported missing at export time
    instead of linking a `.so` with an undefined shim symbol.
    """
    return {
        f"{_OP_NAMESPACE}::{launch.library}": None
        for launch in current_program_launches()
    }


def program_link_options() -> tuple[list[str], list[str]]:
    """Link directories and libraries for this thread's program launches.

    Only this compile's launches (exported or noted by the pass on this
    thread) are linked, so an unrelated compile never sees these archives.
    """
    launches = list(_STATE.program_launches().values())
    if not launches:
        return [], []
    missing = [
        str(e.library_directory / f"lib{e.library}.a")
        for e in launches
        if not (e.library_directory / f"lib{e.library}.a").is_file()
    ]
    if missing:
        raise RuntimeError(
            "Helion CuTe launch archives are missing: " + ", ".join(missing)
        )
    directories = [str(e.library_directory) for e in launches]
    # The one CUDA runtime forwards archive, linked once per delegate.
    directories.append(str(_runtime_archive_directory()))
    libraries = [e.library for e in launches] + [_RUNTIME_LIBRARY]
    return directories, libraries


@contextlib.contextmanager
def link_exported_launches() -> Iterator[None]:
    """Scope this thread's program launches to one AOTInductor compile.

    Inductor's config is thread-local, so declare every exported shim
    on the compiling thread here, from the process-wide export state. The
    archives are added by the CUDA backend's thread-scoped compile patch
    reading ``program_link_options``. On exit the thread's launches are
    forgotten, remembering only whether the compile had any
    (``last_program_had_launches``).
    """
    launches = list(_STATE.program_launches().values())
    with _STATE.lock:
        exported = list(_STATE.exported.values())
    shims = dict(torch._inductor.config.aot_inductor.custom_ops_to_c_shims)
    shims.update({e.op: [e.shim_declaration] for e in exported})
    try:
        if exported:
            with torch._inductor.config.patch(
                {"aot_inductor.custom_ops_to_c_shims": shims}
            ):
                yield
        else:
            yield
    finally:
        _STATE.per_thread.last_had_launches = bool(launches)
        _STATE.program_launches().clear()
