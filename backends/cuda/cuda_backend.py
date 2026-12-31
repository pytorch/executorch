# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import contextlib
import copy
import dataclasses
import functools
import logging
import math
import os
import shutil
import sys
import threading
import time
import typing
import warnings
import weakref
from importlib import resources
from typing import Any, Dict, final, List, Optional

import torch

# Registers torch_attn._varlen_attn, which the decomposition table names.
import torch.nn.attention.varlen  # noqa: F401
from executorch.backends.aoti.aoti_backend import AotiBackend
from executorch.backends.cuda.autotune.cuda_graph_timing import cuda_graph_timing
from executorch.backends.cuda.autotune.inputs import autotune_input_scenarios
from executorch.backends.cuda.autotune.launch_params import autotune_launch_params
from executorch.backends.cuda.cuda_weight_collector import (
    AOTI_DEVICE_TYPE_CPU,
    AOTI_DEVICE_TYPE_CUDA,
    CudaWeightCollector,
    trim_host_memory,
)
from executorch.backends.cuda.helion import helion_attention_swap, q4_zpf16_a8_swap
from executorch.backends.cuda.passes import helion_cute
from executorch.backends.cuda.passes.inline_cond_scalar_constants import (
    InlineCondScalarConstantsPass,
)
from executorch.backends.cuda.passes.lower_helion import LowerHelionPass
from executorch.backends.cuda.passes.lower_nvfp4_kv import LowerNVFP4KVWritePass
from executorch.backends.cuda.passes.lower_offgraph_kv import (
    CheckOffGraphKVStepWidthPass,
    LowerOffGraphKVPass,
    OFFGRAPH_KV_COMPILE_SPEC,
    OFFGRAPH_KV_FQN_PREFIX,
    OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC,
    PACKED_LAYOUTS,
    parse_offgraph_kv_manifest,
)
from executorch.backends.cuda.passes.move_cond_predicate_to_cpu import (
    MoveCondPredicateToCpuPass,
)
from executorch.backends.cuda.passes.remove_assert_async import RemoveAssertAsyncPass
from executorch.backends.cuda.passes.replace_fused_sdpa import (
    ReplaceFusedSdpaWithSdpaPass,
)
from executorch.backends.cuda.passes.replace_int64_floordiv import (
    ReplaceInt64FloorDivWithFloatPass,
)
from executorch.backends.cuda.passes.replace_masked_copy_with_where import (
    ReplaceMaskedCopyWithWherePass,
)
from executorch.backends.cuda.target_smem import target_smem_context
from executorch.backends.cuda.triton.kernels import triton_mutation_cache
from executorch.backends.cuda.triton.kernels.sdpa import AUTOTUNE_MAX_KV_LEN
from executorch.backends.cuda.triton.measured_routing import (
    ApplyChoicesPass,
    MeasureChoicesPass,
    MeasuredRoutingConfig,
)
from executorch.backends.cuda.triton.replacement_pass import (
    ReplaceEdgeOpWithTritonOpPass,
)
from executorch.backends.cuda.utils.glibc_version import (
    format_glibc_version,
    GlibcVersion,
    MIN_GLIBC_VERSION_COMPILE_SPEC,
    parse_glibc_version,
    required_glibc_version,
)
from executorch.exir._serialize._cord import FileBackedData
from executorch.exir._warnings import experimental
from executorch.exir.backend.backend_details import BackendDetails, PreprocessResult
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.constant_inputs import EDGE_LIFTED_TENSOR_CONSTANT_META
from executorch.exir.passes.replace_complex_with_real_pass import (
    ReplaceComplexWithRealPass,
)
from torch._decomp import decomposition_table
from torch._inductor.custom_graph_pass import (
    CustomGraphPass,
    get_custom_graph_passes,
    get_hash_for_files,
)
from torch._inductor.decomposition import conv1d_to_conv2d
from torch._prims_common import suggest_memory_format
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn.attention import SDPBackend

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# AOTI compile-time CPU clones for mutated buffers
# ---------------------------------------------------------------------------
#
# Inductor's `_unlift_graph` clones every mutated buffer that gets lifted into
# the AOTI graph. By default it clones on whatever device the original tensor
# lives on — which after `move_to_device_pass` is CUDA. For Large models like
# Qwen3.5-MoE that means an extra ~18 GB GPU clone during compile, blowing past
# the 24 GB cap we want to honor for consumer GPUs (RTX 4090 and similar).
#
# The patch below side-steps that by:
#   1. Wrapping `torch._inductor.compile_fx.clone_preserve_strides` so every
#      clone the AOTI compile pipeline produces lands on CPU.
#   2. Wrapping `CppWrapperCpu.codegen_device` so the C++ wrapper still records
#      the model's original target device (e.g. cuda) in `constants_info_`,
#      not the now-CPU storage device. Without this the runtime would refuse
#      to load the constants because of a mixed-device mismatch.
#
# The wrappers are scoped via a thread-local guard and are only active while
# `_compile_time_cpu_clones(...)` is on the call stack — they are inert
# anywhere else in the process.

_CPU_CLONE_GUARD = threading.local()


def _is_cpu_clone_active() -> bool:
    return getattr(_CPU_CLONE_GUARD, "active", False)


def _aoti_device_type_for_weight(tensor: torch.Tensor) -> int:
    # Low-memory compilation clones lifted CUDA buffers onto CPU, while the
    # patched wrapper records them as CUDA constants. Mirror that target-device
    # substitution in the metadata. Outside that scoped mode the serialized
    # tensor's actual device is the AOTI constant's device.
    if _is_cpu_clone_active() or tensor.device.type == "cuda":
        return AOTI_DEVICE_TYPE_CUDA
    if tensor.device.type == "cpu":
        return AOTI_DEVICE_TYPE_CPU
    raise RuntimeError(
        f"Unsupported AOTI constant device for CUDA export: {tensor.device}"
    )


@contextlib.contextmanager
def _keep_triton_reduction_loads_loop_scoped():
    """Conservatively treating loads as reduction-masked keeps each definition in its
    own loop to bypass the undefined variable bug in pytorch/pytorch.
    (https://github.com/pytorch/pytorch/issues/193988)

    TODO(gasoonjia): remove this setting once bug fixed in upstream
    """
    from torch._inductor.codegen.triton import IndexingOptions

    orig_has_rmask = IndexingOptions.has_rmask

    def _has_rmask(_self) -> bool:
        return True

    IndexingOptions.has_rmask = _has_rmask
    try:
        yield
    finally:
        IndexingOptions.has_rmask = orig_has_rmask


class _Depth(threading.local):
    def __init__(self) -> None:
        self.value = 0


class _CompilePatch:
    """A patch of Inductor that changes behavior only for the threads inside
    ``scope()``.

    ``install`` applies the patch and returns the function that removes it.
    The patched code calls the ``active`` function it is given to decide, on
    each call, whether the calling thread asked for the change. Threads can
    lower at the same time, so the first scope to enter installs the patch
    and the last one to leave removes it: a thread that leaves first does not
    take the patch away from one still compiling.
    """

    def __init__(self, install: typing.Callable[..., typing.Callable[[], None]]):
        self._install = install
        self._remove: typing.Callable[[], None] = lambda: None
        self._lock = threading.Lock()
        self._scopes = 0
        self._depth = _Depth()

    def _active(self) -> bool:
        return self._depth.value > 0

    @contextlib.contextmanager
    def scope(self) -> typing.Iterator[None]:
        with self._lock:
            if self._scopes == 0:
                self._remove = self._install(self._active)
            self._scopes += 1
        self._depth.value += 1
        try:
            yield
        finally:
            self._depth.value -= 1
            with self._lock:
                self._scopes -= 1
                if self._scopes == 0:
                    self._remove()


def _install_small_gpu_override(active):
    from torch._inductor import utils as inductor_utils

    original = inductor_utils.is_big_gpu

    def is_big_gpu(index_or_device=0) -> bool:
        return active() or original(index_or_device)

    inductor_utils.is_big_gpu = is_big_gpu

    def remove() -> None:
        inductor_utils.is_big_gpu = original

    return remove


_SMALL_GPU_OVERRIDE = _CompilePatch(_install_small_gpu_override)


def _install_grouped_mm_override(active):
    from torch._inductor.kernel import mm_grouped

    original = mm_grouped.has_grouped_mm_triton_support

    def has_grouped_mm_triton_support() -> bool:
        if original():
            return True
        if not active():
            return False
        # The grouped GEMM Triton template uses TMA only on sm_90 and above;
        # its remaining path works on sm_80. Inductor still offers the
        # template only on sm_90 and above, and this backend allows no ATen
        # choice, so below sm_90 a grouped GEMM has nothing to lower to.
        return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (
            8,
            0,
        )

    mm_grouped.has_grouped_mm_triton_support = has_grouped_mm_triton_support

    def remove() -> None:
        mm_grouped.has_grouped_mm_triton_support = original

    return remove


_GROUPED_MM_OVERRIDE = _CompilePatch(_install_grouped_mm_override)


def _allow_grouped_mm_triton_template() -> typing.ContextManager[None]:
    """Let Inductor offer its grouped GEMM Triton template on sm_80 and above.

    Only threads inside this context get the override; other threads get the
    original answer.
    """
    return _GROUPED_MM_OVERRIDE.scope()


def _allow_triton_templates_on_small_gpus() -> typing.ContextManager[None]:
    """Let Inductor use Triton templates on GPUs below its 68-SM floor. This
    backend autotunes with Triton only, so otherwise a matmul or convolution
    has no Triton choices left.

    Only threads inside this context get the override; other threads get the
    original answer.

    TODO: remove once Inductor skips the floor when ATen is not an allowed
    backend (https://github.com/pytorch/pytorch/issues/141690).
    """
    return _SMALL_GPU_OVERRIDE.scope()


def _install_as_needed_links(active):
    from torch._inductor import cpp_builder

    original = cpp_builder.get_cpp_torch_device_options

    def device_options(device_type, aot_mode=False, *args, **kwargs):
        definitions, include_dirs, cflags, ldflags, *rest = original(
            device_type, aot_mode, *args, **kwargs
        )
        if (
            aot_mode
            and active()
            and sys.platform.startswith("linux")
            and not torch._inductor.config.aot_inductor.link_libtorch
            and torch._inductor.config.aot_inductor.cross_target_platform is None
        ):
            ldflags = [*ldflags, "Wl,--as-needed", "Wl,-z,noexecstack"]
        return (definitions, include_dirs, cflags, ldflags, *rest)

    cpp_builder.get_cpp_torch_device_options = device_options

    def remove() -> None:
        cpp_builder.get_cpp_torch_device_options = original

    return remove


def _install_helion_cute_links(active):
    from torch._inductor import cpp_builder

    original = cpp_builder.get_cpp_torch_device_options

    def device_options(device_type, aot_mode=False, *args, **kwargs):
        result = original(device_type, aot_mode, *args, **kwargs)
        if not (
            aot_mode
            and active()
            and sys.platform.startswith("linux")
            and torch._inductor.config.aot_inductor.cross_target_platform is None
        ):
            return result
        # Link the archives of the Helion CuTe launches this thread's program
        # compiled. Reading them per calling thread keeps the link free of
        # process-wide state (no LIBRARY_PATH or custom_op_libs mutation)
        # while other threads lower.
        directories, libraries = helion_cute.program_link_options()
        if not libraries:
            return result
        definitions, include_dirs, cflags, ldflags, lib_dirs, libs, *rest = result
        # Inductor emits fbcode's passthrough cudart before its -l options.
        # Rescan the same static archive after the CuTe runtime, even when
        # the model object itself did not pull in its member.
        if rest and any("-lcudart_static" in arg.split() for arg in rest[0]):
            libraries = [*libraries, ":libcudart_static.a"]
        return (
            definitions,
            include_dirs,
            cflags,
            ldflags,
            [*lib_dirs, *directories],
            [*libs, *libraries],
            *rest,
        )

    cpp_builder.get_cpp_torch_device_options = device_options

    def remove() -> None:
        cpp_builder.get_cpp_torch_device_options = original

    return remove


_HELION_CUTE_LINKS = _CompilePatch(_install_helion_cute_links)


def _link_helion_cute_libraries() -> typing.ContextManager[None]:
    """Link this thread's Helion CuTe launch archives into the AOTI `.so`.

    Only threads inside this context get the libraries; see
    `helion_cute.program_link_options`.
    """
    return _HELION_CUTE_LINKS.scope()


_AS_NEEDED_LINKS = _CompilePatch(_install_as_needed_links)


def _link_libraries_as_needed() -> typing.ContextManager[None]:
    """Record only the shared libraries the compiled program calls into.

    Inductor puts OpenMP on every Linux link. Unless the compiler asks the
    linker to link as needed, as Ubuntu's GCC does by default, the linker
    records libgomp even when nothing in the program calls OpenMP. Torch ships
    a libgomp, which hides this whenever torch is loaded, but a process without
    torch then fails to load the program on a machine with no system libgomp.
    ``--as-needed`` drops only libraries nothing references, so a program that
    does call OpenMP keeps it. Links with libtorch are left alone: a library
    there can be needed without being referenced, because its static
    initializers register something.

    ``-z noexecstack`` marks the program's stack as not executable. Inductor
    embeds the kernels through generated assembly that does not say so, and the
    linker then asks for an executable stack, which glibc 2.41 and newer refuse
    to load.

    Only threads inside this context get the flags.

    TODO: remove once the pinned PyTorch has both in Inductor
    (https://github.com/pytorch/pytorch/pull/202902 and
    https://github.com/pytorch/pytorch/pull/202887).
    """
    return _AS_NEEDED_LINKS.scope()


def _install_float_kernel_args(active):
    from torch._inductor.codegen.cpp_wrapper_gpu import (
        DeferredTritonCallWrapper,
        TRITON_SIGNATURE_TO_CPP,
    )

    original = DeferredTritonCallWrapper._get_cpp_param_type

    def get_cpp_param_type(self, name, arg_type, signature=None):
        param = original(self, name, arg_type, signature)
        # PyTorch 2.14 does not pass the signature on every path.
        kind = (signature or (self.triton_meta or {}).get("signature", {})).get(name)
        if active() and param == f"int64_t {name}" and kind in ("fp32", "fp64"):
            return f"{TRITON_SIGNATURE_TO_CPP[kind]} {name}"
        return param

    DeferredTritonCallWrapper._get_cpp_param_type = get_cpp_param_type

    def remove() -> None:
        DeferredTritonCallWrapper._get_cpp_param_type = original

    return remove


_FLOAT_KERNEL_ARGS = _CompilePatch(_install_float_kernel_args)


def _pass_float_scalars_to_triton_as_floats() -> typing.ContextManager[None]:
    """Declare a float that a Triton kernel takes, such as a value read with
    ``.item()``, as a float in the C++ function that launches the kernel.
    AOTInductor declares every such argument int64_t, so 1.5 reaches the
    kernel as 1.

    TODO: remove once the pinned PyTorch takes the type from the kernel's
    signature (https://github.com/pytorch/pytorch/pull/201882).
    """
    return _FLOAT_KERNEL_ARGS.scope()


def _install_cpp_callable_conv_choices(active):
    from torch._inductor.kernel import conv
    from torch._inductor.select_algorithm import ExternKernelCaller
    from torch._inductor.virtualized import V

    original = conv.autotune_select_algorithm

    def autotune_select_algorithm(name, choices, *args, **kwargs):
        if active() and V.graph.cpp_wrapper:
            choices = [
                c
                for c in choices
                if not (
                    isinstance(c, ExternKernelCaller)
                    and c.choice.cpp_kernel_name is None
                    and not c.choice.use_fallback_kernel
                )
            ]
        return original(name, choices, *args, **kwargs)

    conv.autotune_select_algorithm = autotune_select_algorithm

    def remove() -> None:
        conv.autotune_select_algorithm = original

    return remove


_CPP_CALLABLE_CONV_CHOICES = _CompilePatch(_install_cpp_callable_conv_choices)


def _offer_only_cpp_callable_conv_choices() -> typing.ContextManager[None]:
    """Leave out the convolution autotune choices AOTInductor cannot call.

    With layout optimization off, which Inductor decides for a graph with few
    convolutions (fewer than one per 300 nodes), a 1x1 convolution is lowered
    as a convolution and Inductor offers ``conv1x1_via_mm``, a Python function
    with no C++ shim. The C++ wrapper cannot emit it, so the compile fails with
    "Expected name is not None" whenever it is the fastest choice.

    Only threads inside this context drop the choices.

    Inductor offers Python-only extern conv choices such as ``conv1x1_via_mm``
    under the C++ wrapper (https://github.com/pytorch/pytorch/issues/204342).
    Remove this patch once the PyTorch version ExecuTorch pins includes the fix.
    """
    return _CPP_CALLABLE_CONV_CHOICES.scope()


_CONTIGUITY_HINT_CONDITIONS = {
    "(M >= BLOCK_M and K > 1)": "(M % BLOCK_M == 0 and K > 1)",
    "(N >= BLOCK_N and K > 1)": "(N % BLOCK_N == 0 and K > 1)",
}


def _install_full_block_contiguity_hints(active):
    import hashlib
    import pathlib

    from torch._inductor import select_algorithm
    from torch._inductor.kernel import bmm, mm  # noqa: F401 (registers templates)

    templates_dir = pathlib.Path(mm.__file__).parent / "templates"
    sources = {
        hashlib.sha256(source.encode("utf-8")).hexdigest(): source
        for source in (path.read_text() for path in templates_dir.glob("*.jinja"))
    }
    replacements = {}
    for template in select_algorithm.TritonTemplate.all_templates.values():
        source = patched = sources.get(template.src_hash, "")
        for condition, full_blocks in _CONTIGUITY_HINT_CONDITIONS.items():
            patched = patched.replace(condition, full_blocks)
        if patched != source:
            replacements[id(template.template)] = template._template_from_string(
                patched
            )

    original = select_algorithm.TritonTemplateKernel.render

    def render(self, template, kwargs, *args, **render_kwargs):
        if active():
            template = replacements.get(id(template), template)
        return original(self, template, kwargs, *args, **render_kwargs)

    select_algorithm.TritonTemplateKernel.render = render

    def remove() -> None:
        select_algorithm.TritonTemplateKernel.render = original

    return remove


_FULL_BLOCK_CONTIGUITY_HINTS = _CompilePatch(_install_full_block_contiguity_hints)


def _hint_matmul_contiguity_only_for_full_blocks() -> typing.ContextManager[None]:
    """Claim that a matmul template's rows (or columns) are contiguous only
    when its block size divides M (or N).

    Inductor's mm and bmm templates hint that each block of ``BLOCK_M`` row
    indices ``rm % M`` is contiguous, which is false in the last block when
    ``BLOCK_M`` does not divide M. The template's own loads never vectorize
    along M, so it is harmless there. A fused prologue, though, can read the
    first operand from a buffer contiguous along M, such as a LayerNorm of
    channel-first features seen as tokens; Triton then vectorizes those loads
    across the wrap and the kernel faults with a misaligned address.

    Only threads inside this context render the templates with the change.

    TODO: remove once Inductor's matmul templates hint only contiguity that
    holds.
    """
    return _FULL_BLOCK_CONTIGUITY_HINTS.scope()


def _pin_triton_libdevice(emulate_precision_casts: bool) -> None:
    """Choose Triton's libdevice before any kernel compiles, as Inductor does.

    With ``emulate_precision_casts`` Inductor points Triton at the CUDA
    toolkit's libdevice the first time it compiles one of its own kernels,
    process-wide. A kernel compiled before that uses Triton's bundled
    libdevice, and since the libdevice is part of Triton's cache key, the
    same kernel compiled before and after gets two cache entries and two
    builds. Making the same choice up front, with Inductor's own setter, gives
    every kernel of the process the libdevice Inductor would use. The setter
    also exports ``TRITON_LIBDEVICE_PATH`` for the processes this one starts,
    and does nothing once the path is set.
    """
    from torch._inductor.runtime import compile_tasks

    set_path = getattr(compile_tasks, "_set_triton_libdevice_path", None)
    if set_path is None:
        return
    with torch._inductor.config.patch(emulate_precision_casts=emulate_precision_casts):
        set_path()


def _full_zeros_preserving_strides(x: torch.Tensor, device) -> torch.Tensor:
    """Allocate a zero-filled tensor matching ``x``'s size/stride/dtype on ``device``.

    Used to re-synthesize KV-cache buffers whose storage was freed (``resize_(0)``)
    during the low-memory device move. KV content is all zeros, so this exactly
    reproduces the buffer for both the lifted graph value and serialization.
    """
    needed = 1
    for size, stride in zip(x.size(), x.stride()):
        needed += (size - 1) * stride
    buf = torch.zeros(int(needed), dtype=x.dtype, device=device)
    return torch.as_strided(buf, x.size(), x.stride())


def _is_emptied(x) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.numel() > 0
        and x.untyped_storage().nbytes() == 0
    )


def _tensor_properties_for_low_memory(tensor, original):
    if _is_cpu_clone_active() and _is_emptied(tensor):
        return None
    return original(tensor)


def _required_storage_nbytes(x: torch.Tensor) -> int:
    """Return the backing storage required by ``x``'s logical view."""
    if x.numel() == 0:
        return 0
    last_element = x.storage_offset()
    for size, stride in zip(x.size(), x.stride()):
        last_element += (size - 1) * stride
    return int(last_element + 1) * x.element_size()


@contextlib.contextmanager
def _rehydrate_emptied_tensors(tensors):
    """Temporarily restore zero storage while preserving tensor aliases.

    Low-memory CUDA export keeps KV tensors' sizes and strides but releases
    their backing storage. Inductor autotuning needs those original tensor
    objects throughout cloning, reset-to-zero, and kernel launch. Restoring the
    shared storages in place preserves views/aliases that replacing individual
    arguments with fresh tensors would break.
    """
    emptied = [tensor for tensor in tensors if _is_emptied(tensor)]
    storages = {}
    for tensor in emptied:
        storage = tensor.untyped_storage()
        key = storage._cdata
        required = _required_storage_nbytes(tensor)
        if key not in storages or required > storages[key][1]:
            storages[key] = (storage, required)

    restored = []
    try:
        for storage, required in storages.values():
            storage.resize_(required)
            restored.append(storage)
        for tensor in emptied:
            tensor.zero_()
        yield
    finally:
        # The autotuner finishes with reset_to_zero_args(), whose CUDA zero_
        # launches asynchronously.  Releasing the storage before that work has
        # completed leaves the kernel writing through a freed pointer; the
        # resulting illegal access is then reported by some later CUDA API
        # (often preserve_rng_state's set_rng_state).  All users of storage that
        # is about to be resized away must be complete first.
        cuda_devices = {tensor.device for tensor in emptied if tensor.is_cuda}
        for device in cuda_devices:
            torch.cuda.synchronize(device)
        for storage in reversed(restored):
            storage.resize_(0)


@contextlib.contextmanager
def _compile_time_cpu_clones(target_device: torch.device):  # noqa: C901
    """Force AOTI's mutated-buffer clones onto CPU while preserving the
    serialized constants' target device."""
    from torch._inductor import (
        codecache as _codecache,
        compile_fx as _cfx,
        graph as _graph,
    )
    from torch._inductor.codegen.cpp_wrapper_cpu import CppWrapperCpu as _Cpp
    from torch._inductor.graph import GraphLowering as _GL
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner as _Autotuner

    orig_clone = _cfx.clone_preserve_strides
    orig_codegen_device = _Cpp.codegen_device
    orig_get_const = _GL.get_original_value_of_constant
    orig_is_same = _graph.is_same_tensor
    orig_tensor_properties = _codecache.TensorProperties
    orig_determine_aoti_mmap_flags = _codecache.determine_aoti_mmap_flags

    def _force_external_weights_for_fqn_binding(consts_size):
        # Structured weights are serialized as independently named storages,
        # but the generated AOTI wrapper must still use the external-weights
        # ABI. That mode preserves the original constant view metadata when
        # the runtime replaces the dense blob with user-managed FQN tensors.
        if _is_cpu_clone_active():
            return True, False
        return orig_determine_aoti_mmap_flags(consts_size)

    orig_autotuner_run = _Autotuner.run

    def _is_same_skip_emptied(data, value):
        # KV buffers freed via resize_(0) all have data_ptr 0, so the stock
        # is_same_tensor would treat every same-shape KV constant as a duplicate
        # and collapse the 60 layers' caches into one — the runtime needs each
        # FQN's own buffer, so the collapsed ones load uninitialized garbage.
        # Never dedup an emptied tensor.
        if _is_emptied(data) or _is_emptied(value):
            return False
        return orig_is_same(data, value)

    def _cpu_clone_preserve_strides(x: torch.Tensor) -> torch.Tensor:
        # `clone_preserve_strides` is shared by `_unlift_graph` (clones lifted
        # buffers — can be safely kept on CPU) and by autotuning code in
        # `triton_heuristics.py` (clones for benchmark — must stay on GPU for
        # Triton). Discriminate by caller frame so we only force CPU clones for
        # the buffer-lifting path.
        caller = sys._getframe(1)
        if caller.f_code.co_name == "_unlift_graph":
            # KV-cache buffers are emptied (storage resize_(0)) by the low-memory
            # device move so they never occupy GPU memory during compile. Their
            # content is all zeros, so re-synthesize zeros (on CPU, strides
            # preserved) instead of cloning the now-empty storage. Off-graph
            # KV storage is the runtime's: never serialized nor read, only its
            # size, which the program records. So it gets an allocation that
            # is never touched, which costs no memory at its declared capacity.
            if _is_emptied(x):
                if caller.f_locals.get("buffer_name", "").startswith(
                    OFFGRAPH_KV_FQN_PREFIX
                ):
                    return torch.empty_strided(
                        x.shape, x.stride(), dtype=x.dtype, device="cpu"
                    )
                return _full_zeros_preserving_strides(x, "cpu")
            return orig_clone(x).cpu()
        return orig_clone(x)

    def _autotuner_run_with_rehydrated_emptied_args(self, *args, **kwargs):
        # CachingAutotuner.run first benchmarks configurations (where cloning and
        # reset_to_zero_args touch the inputs), then launches the winning kernel
        # once more on the original arguments. Keep their storage valid through
        # both phases and the final launch; wrapping benchmark_all_configs alone
        # would release it too early for that last call.
        tensors = (
            value
            for value in (*args, *kwargs.values())
            if isinstance(value, torch.Tensor)
        )
        with _rehydrate_emptied_tensors(tensors):
            return orig_autotuner_run(self, *args, **kwargs)

    def _get_const_synthesize_zeros(self, name):
        # AOTI serializes each constant via get_original_value_of_constant ->
        # _to_bytes. For KV buffers we freed with resize_(0) this would otherwise
        # fall back to the empty-storage constant and write 0 bytes, producing a
        # .ptd with an uninitialized cache. Re-synthesize the zeros so the blob
        # holds a correctly-zeroed KV cache.
        value = orig_get_const(self, name)
        if _is_emptied(value):
            return _full_zeros_preserving_strides(value, "cpu")
        return value

    def _codegen_device_target_aware(self, device):
        # Translate accidental CPU device strings back to the model target
        # device only when a constant we forced to CPU is being serialized.
        # Other code paths (extern op args etc.) are pass-through.
        if (
            _is_cpu_clone_active()
            and self.device != "cpu"
            and isinstance(device, torch.device)
            and device.type == "cpu"
        ):
            device = target_device
        return orig_codegen_device(self, device)

    _cfx.clone_preserve_strides = _cpu_clone_preserve_strides
    _Cpp.codegen_device = _codegen_device_target_aware
    _GL.get_original_value_of_constant = _get_const_synthesize_zeros
    _graph.is_same_tensor = _is_same_skip_emptied
    _codecache.TensorProperties = functools.partial(
        _tensor_properties_for_low_memory, original=orig_tensor_properties
    )
    _codecache.determine_aoti_mmap_flags = _force_external_weights_for_fqn_binding
    _Autotuner.run = _autotuner_run_with_rehydrated_emptied_args
    prev_active = getattr(_CPU_CLONE_GUARD, "active", False)
    _CPU_CLONE_GUARD.active = True
    try:
        yield
    finally:
        _CPU_CLONE_GUARD.active = prev_active
        _cfx.clone_preserve_strides = orig_clone
        _Cpp.codegen_device = orig_codegen_device
        _GL.get_original_value_of_constant = orig_get_const
        _graph.is_same_tensor = orig_is_same
        _codecache.TensorProperties = orig_tensor_properties
        _codecache.determine_aoti_mmap_flags = orig_determine_aoti_mmap_flags
        _Autotuner.run = orig_autotuner_run


class _SetOffGraphKVFakeStorageSize(CustomGraphPass):
    def __call__(self, graph: torch.fx.Graph) -> None:
        for node in graph.find_nodes(op="get_attr"):
            if not isinstance(node.target, str) or not node.target.startswith(
                OFFGRAPH_KV_FQN_PREFIX
            ):
                continue
            value = node.meta.get("val")
            if not (
                isinstance(value, FakeTensor)
                and value.layout == torch.strided
                and value.is_contiguous()
                and value.storage_offset() == 0
            ):
                continue
            storage = value.untyped_storage()
            nbytes = value.numel() * value.element_size()
            if (
                storage.device.type == "meta"
                and storage.nbytes() == 0
                and isinstance(nbytes, int)
                and nbytes > 0
            ):
                # Reinplacing compares the storage spans of the input and its
                # functional result. Declare the logical span on meta storage
                # only, preserving alias identity without allocating KV bytes.
                storage.resize_(nbytes)

    def uuid(self) -> bytes:
        return get_hash_for_files((__file__,))


def _is_offgraph_kv_storage(value, fqn: str) -> bool:
    """A [1, rows, ...] constant ``LowerOffGraphKVPass`` declared without bytes."""
    return (
        value is not None
        and fqn.startswith(OFFGRAPH_KV_FQN_PREFIX)
        and value.untyped_storage().nbytes() == 0
        and value.dim() > 1
        and value.shape[0] == 1
    )


# A compile's index of torch.cond branch inputs (_branch_inputs), per root graph:
# (its operation count when indexed, {id(branch input buffer): (operand, owning
# graph)}). _bounded_offgraph_kv_autotune_storage keeps one for its compile and
# drops it on exit.
_BranchInputs = dict[int, tuple[Any, int, dict[int, tuple[Any, Any]]]]


def _unboxed(node):
    from torch._inductor import ir

    while isinstance(node, (ir.MutableBox, ir.BaseView)):
        node = node.data
    return node


def _branch_inputs(root, index: _BranchInputs) -> dict[int, tuple[Any, Any]]:
    """Every torch.cond branch input buffer under the graph ``root``, by
    identity, with the operand it binds and the graph that operand belongs to:
    each ``ir.Switch`` of a graph binds its branches' inputs, in their order
    (``graph_input_names``), to its operands, and a branch may hold Switches of
    its own. A graph without a Switch has none, and is not walked. ``index``,
    the compile's, keeps them per root graph."""
    from torch._inductor import ir

    cached = index.get(id(root))
    if cached is not None and cached[0] is root and cached[1] == len(root.operations):
        return cached[2]
    inputs: dict[int, tuple[Any, Any]] = {}
    kinds = tuple(
        kind
        for kind in (getattr(ir, "Switch", None), getattr(ir, "Conditional", None))
        if kind is not None
    )
    conds = any(isinstance(op, kinds) for op in (*root.operations, *root.buffers))
    pending, seen = [root] if conds else [], set()
    while pending:
        graph = pending.pop()
        if id(graph) in seen:
            continue
        seen.add(id(graph))
        for op in (*graph.operations, *graph.buffers):
            switch = getattr(ir, "Switch", None)
            conditional = getattr(ir, "Conditional", None)
            if switch is not None and isinstance(op, switch):
                branches = list(op.branches or ())
            elif conditional is not None and isinstance(op, conditional):
                # (torch releases that lower torch.cond to ir.Conditional)
                branches = [op.true_subgraph, op.false_subgraph]
            else:
                continue
            operands = list(op.operands or ())
            for branch in branches:
                sub = getattr(branch, "graph", None)
                if sub is None:
                    continue
                pending.append(sub)
                for i, name in enumerate(sub.graph_input_names):
                    box = sub.graph_inputs.get(name)
                    if box is not None and i < len(operands):
                        inputs[id(_unboxed(box))] = (operands[i], graph)
    index[id(root)] = (root, len(root.operations), inputs)
    return inputs


def _branch_input_storage(node, branch_inputs: _BranchInputs) -> Optional[torch.Tensor]:
    """The off-graph KV storage a torch.cond branch's input ``node`` binds, if
    any. A branch is lowered as a subgraph whose inputs are buffers of its own
    (``<branch>_argN_1``), bound to the operands its ``ir.Switch`` passes, so
    a kernel in the branch reads the storage through such an input, not
    through the constant (the CUDA backend's Helion attention swap passes a
    layer's K and V storage to both branches of its torch.cond on the step
    length). The input is followed by identity to its operand
    (``_branch_inputs``), which must itself view the storage
    (``_offgraph_kv_storage`` in the operand's graph: a branch nested in a
    branch follows its parent's inputs in turn); its dtype and byte size must
    then be the storage's. An input whose operand is anything else, a copy of
    the storage among them, binds no storage. (The compile writes the
    branches' kernel calls with the root graph as the current graph.)"""
    from torch._inductor import ir
    from torch._inductor.graph import SubgraphLowering
    from torch._inductor.virtualized import V

    if not isinstance(node, ir.InputBuffer) or isinstance(node, ir.ConstantBuffer):
        return None
    root = V.graph
    while isinstance(root, SubgraphLowering):
        root = root.parent
    bound = _branch_inputs(root, branch_inputs).get(id(node))
    if bound is None:
        return None
    operand, owner = bound
    with V.set_graph_handler(owner):
        storage = _offgraph_kv_storage(operand, branch_inputs)
    if storage is None:
        return None
    nbytes = (
        root.sizevars.optimization_hint(node.get_numel()) * node.get_dtype().itemsize
    )
    if (
        storage.dtype != node.get_dtype()
        or storage.numel() * storage.element_size() != nbytes
    ):
        raise RuntimeError(
            f"the torch.cond branch input {node.get_name()} binds an off-graph "
            f"KV storage of {storage.dtype} {list(storage.shape)} but is "
            f"{node.get_dtype()} of {nbytes} bytes"
        )
    return storage


def _offgraph_kv_storage(node, branch_inputs: _BranchInputs) -> Optional[torch.Tensor]:
    """The runtime-owned off-graph KV storage a kernel argument views, if any:
    a [1, rows, ...] constant ``LowerOffGraphKVPass`` declared without bytes, or
    a torch.cond branch's input bound to one (``_branch_input_storage``, over
    the compile's ``branch_inputs``)."""
    from torch._inductor import ir
    from torch._inductor.virtualized import V

    while True:
        if isinstance(node, (ir.MutableBox, ir.BaseView)):
            node = node.data
        elif isinstance(node, ir.Buffer) and isinstance(
            node.layout, ir.MutationLayoutSHOULDREMOVE
        ):
            node = node.layout.target
        elif isinstance(node, ir.Buffer) and isinstance(
            node.layout, ir.NonOwningLayout
        ):
            node = node.layout.view
        else:
            break
    if not isinstance(node, ir.ConstantBuffer):
        # (a ConstantBuffer is an InputBuffer too)
        return _branch_input_storage(node, branch_inputs)
    name = node.get_name()
    value = V.graph.constants.get(name)
    if not _is_offgraph_kv_storage(
        value, V.graph.allocated_constant_name.get(name, "")
    ):
        return None
    return value


def _bounded_example_size(size, stride, offset, itemsize, storage) -> list[int]:
    """``size`` with the outermost (largest-stride) dimension cut so the view
    stays within the first AUTOTUNE_MAX_KV_LEN rows of ``storage``. The rows are
    storage rows: in the batched-sequence layout those are slots (positions x
    columns), so each column's view holds fewer positions. Batched-sequence
    attention (``triton::sdpa_varlen``) never reads such a view at a KV length
    from the scenarios below: it times its tiles on tensors of its own
    (``_timing_step`` in sdpa_varlen.py) and otherwise runs on zero-length
    segments."""
    rows = min(storage.shape[1], AUTOTUNE_MAX_KV_LEN)
    elements = rows * storage.stride(1) * storage.element_size() // itemsize
    dims = [d for d, s in enumerate(size) if s > 1 and stride[d] > 0]
    if not dims:
        return list(size)
    outer = max(dims, key=lambda d: stride[d])
    inner_extent = offset + sum(
        (s - 1) * t for d, (s, t) in enumerate(zip(size, stride)) if d != outer
    )
    fit = max(1, (elements - 1 - inner_extent) // stride[outer] + 1)
    return [min(s, fit) if d == outer else s for d, s in enumerate(size)]


def _reject_offgraph_kv_storage_copy(
    node, bounded_storages, branch_inputs: _BranchInputs
) -> None:
    """Raise when the kernel argument ``node`` is a buffer of an off-graph KV
    storage's declared byte size that does not view the storage itself
    (``_offgraph_kv_storage``, a torch.cond branch's input bound to it
    included): a copy of it."""
    from torch._inductor import ir
    from torch._inductor.virtualized import V

    if _offgraph_kv_storage(node, branch_inputs) is not None:
        return

    while isinstance(node, (ir.MutableBox, ir.BaseView)):
        node = node.data
    if not isinstance(node, ir.Buffer) or isinstance(node, ir.ConstantBuffer):
        return
    from torch._inductor.graph import SubgraphLowering

    graph = V.graph
    cached = bounded_storages.get(id(graph))
    if cached is None or cached[0] is not graph:
        # the storages are the root graph's constants; a torch.cond branch's
        # subgraph reads them through its inputs (``_branch_input_storage``)
        graphs = [graph]
        while isinstance(graphs[-1], SubgraphLowering):
            graphs.append(graphs[-1].parent)
        fqns = {}
        for g in graphs:
            for name, value in g.constants.items():
                fqn = g.allocated_constant_name.get(name, "")
                if (
                    fqn.startswith(OFFGRAPH_KV_FQN_PREFIX)
                    and value.untyped_storage().nbytes() == 0
                    and value.dim() > 1
                    and value.shape[1] > AUTOTUNE_MAX_KV_LEN
                ):
                    fqns[value.numel() * value.element_size()] = fqn
        cached = bounded_storages[id(graph)] = (graph, fqns)
    numel = graph.sizevars.optimization_hint(node.get_numel())
    fqn = cached[1].get(numel * node.get_dtype().itemsize)
    if fqn is not None:
        raise RuntimeError(
            f"Inductor copies the off-graph KV storage {fqn} into "
            f"{node.get_name()}. The runtime binds only the rows written so "
            "far, so the program must write the storage in place."
        )


@contextlib.contextmanager
def _bounded_offgraph_kv_autotune_storage():
    """Autotune over the first rows of the off-graph KV storage, not all of it.

    ``LowerOffGraphKVPass`` declares each layer's storage at its maximum
    capacity (up to a million rows) and the runtime backs it with only the rows
    written so far. AOTI's compile-time autotune fabricates a random tensor of
    the declared size for every kernel argument viewing a constant (and copies
    of the ones a kernel writes), so the compile's memory grew with the declared
    capacity. No kernel reads past the KV length it is given, the autotune
    scenarios stop that length at AUTOTUNE_MAX_KV_LEN (sdpa.py), and
    autotuning's integer inputs are zeros, so every write lands in the first
    rows. The example tensors of the storage therefore keep its strides and
    stop at AUTOTUNE_MAX_KV_LEN rows; the generated program is unchanged.

    That holds only while the program writes the storage in place, which the
    runtime requires anyway. A buffer of the storage's declared byte size is a
    copy of it, which would read past the bounded example (an illegal memory
    access), so it is rejected with an error instead.
    """
    from torch._inductor import ir
    from torch._inductor.codegen import wrapper
    from torch._inductor.virtualized import V

    codegen = wrapper.PythonWrapperCodegen
    orig_storage_arg = codegen._get_autotune_storage_arg
    orig_example = codegen.generate_example_arg_value
    bounded_storages = {}
    branch_inputs: _BranchInputs = {}

    def storage_arg(buf, raw_arg):
        # A view of the storage gets its own bounded tensor below rather than
        # an as_strided view of a fabricated full-size one.
        if _offgraph_kv_storage(buf, branch_inputs) is not None:
            return None
        return orig_storage_arg(buf, raw_arg)

    def example_arg_value(self, arg, arg_type, raw_arg=None, **kwargs):
        node = None
        if isinstance(arg_type, torch.dtype) and not isinstance(
            raw_arg, ir.TMADescriptor
        ):
            node = self._get_tensor_arg_ir_node(arg, raw_arg)
        storage = None if node is None else _offgraph_kv_storage(node, branch_inputs)
        if storage is None:
            if node is not None:
                _reject_offgraph_kv_storage_copy(node, bounded_storages, branch_inputs)
            return orig_example(self, arg, arg_type, raw_arg, **kwargs)
        if self.args_to_buffers.get(arg):
            name = arg
        else:
            name = f"tmp_arg_{self.kernel_autotune_tmp_arg_idx}"
            self.kernel_autotune_tmp_arg_idx += 1
        sizevars = V.graph.sizevars
        stride = sizevars.optimization_hints(node.get_stride())
        offset = sizevars.optimization_hint(node.get_layout().offset)
        dtype = node.get_dtype()
        size = _bounded_example_size(
            sizevars.optimization_hints(node.get_size()),
            stride,
            offset,
            dtype.itemsize,
            storage,
        )
        device = wrapper.coor_device_str(node.get_device())
        self.kernel_autotune_calls.writeline(
            f"{name} = generate_example_value({size}, {list(stride)}, "
            f"'{device}', {dtype}, {offset})"
        )
        return name

    codegen._get_autotune_storage_arg = staticmethod(storage_arg)
    codegen.generate_example_arg_value = example_arg_value
    try:
        yield
    finally:
        codegen._get_autotune_storage_arg = staticmethod(orig_storage_arg)
        codegen.generate_example_arg_value = orig_example
        # the indexes hold the compile's graphs, which go with it
        bounded_storages.clear()
        branch_inputs.clear()


def _is_kv_buffer(name, v) -> bool:
    """True only for an actual KV-cache *content* buffer that is safe to free.

    The low-memory path (``_move_to_device_resize_kv``) frees every buffer this
    matches and re-synthesizes it as ZEROS in both the lifted graph and the
    serialized ``.ptd`` (see ``_full_zeros_preserving_strides`` /
    ``_get_const_synthesize_zeros``). That is only valid for genuine KV *content*,
    which is all-zeros at export time (caches start empty).

    It must NOT match the non-zero constants that some KV-cache modules register
    alongside the cache — e.g. TurboQuant registers its codebook/rotation
    (``centroids``/``boundaries``/``rotation``/``rotation_T``) as buffers on the
    ``kv_cache`` module, so their FQNs also contain ``kv_cache``. Freeing+zeroing
    those silently corrupts the serialized model (TQ4 dequant -> 0 -> garbage).
    Gate on the buffer actually being all-zeros so only empty KV content is freed;
    this is robust to any future constant name (a non-zero buffer is never freed).
    """
    if not isinstance(v, torch.Tensor) or isinstance(v, torch.nn.Parameter):
        return False
    if "kv_cache" not in name or v.numel() == 0 or v.is_meta:
        return False
    # Only the genuinely all-zero KV content may be freed + re-zeroed; non-zero
    # constants (TurboQuant centroids/rotation/...) must be preserved as-is.
    return bool(torch.count_nonzero(v) == 0)


def _empty_strided_on_device(v, location):
    """A device tensor with v's shape/stride/dtype but zero (freed) storage."""
    t = torch.empty_strided(v.shape, v.stride(), dtype=v.dtype, device=location)
    t.untyped_storage().resize_(0)  # free bytes, keep device + shape/stride
    return t


def _move_graph_nodes_to_device(graph_module, location):
    """Point node device kwargs / aten.to.device targets / meta vals at location."""
    import torch.utils._pytree as pytree

    def _to_loc(v):
        return v.to(location) if isinstance(v, torch.Tensor) else v

    for m in graph_module.modules():
        if not isinstance(m, torch.fx.GraphModule):
            continue
        for node in m.graph.nodes:
            if "device" in node.kwargs:
                node.kwargs = {**node.kwargs, "device": location}
            if node.op == "call_function" and node.target is torch.ops.aten.to.device:
                args = list(node.args)
                args[1] = location
                node.args = tuple(args)
            node.meta["val"] = pytree.tree_map(_to_loc, node.meta.get("val"))


def _move_to_device_resize_kv(ep, location):
    """``move_to_device_pass`` variant that frees KV-cache storage on-device.

    Mirrors ``torch.export.passes.move_to_device_pass`` exactly, except KV-cache
    buffers (FQN contains ``kv_cache``) are placed on ``location`` but with their
    storage immediately freed via ``resize_(0)``. This keeps ``device ==
    location`` — so the fake-tensor device check on the ``index_copy`` cache
    update passes (``self`` and ``values`` both on cuda) — while no real KV bytes
    occupy the device during the AOTI compile. KV content is all zeros, so the
    emptied tensors are re-synthesized as zeros at the ``_unlift_graph`` clone
    (see ``_compile_time_cpu_clones``), which is reused as both the lifted initial
    value and the serialized ``.ptd`` constant. The empty/free is interleaved per
    tensor so the transient device peak is a single KV buffer, not the whole cache.
    Only ``kv_cache`` tensors are emptied (they are the lone large zero-buffers);
    every other tensor is moved normally so non-zero content is never lost.
    """
    import torch.utils._pytree as pytree

    for k, v in ep.state_dict.items():
        if isinstance(v, torch.nn.Parameter):
            ep._state_dict[k] = torch.nn.Parameter(v.to(location), v.requires_grad)
        elif _is_kv_buffer(k, v):
            ep._state_dict[k] = _empty_strided_on_device(v, location)
        else:
            ep._state_dict[k] = v.to(location)

    for k, v in ep.constants.items():
        if isinstance(v, torch.Tensor):
            ep._constants[k] = (
                _empty_strided_on_device(v, location)
                if _is_kv_buffer(k, v)
                else v.to(location)
            )

    if ep.example_inputs is not None:
        args, kwargs = ep.example_inputs
        ep._example_inputs = (
            pytree.tree_map_only(torch.Tensor, lambda t: t.to(location), args),
            pytree.tree_map_only(torch.Tensor, lambda t: t.to(location), kwargs),
        )

    _move_graph_nodes_to_device(ep.graph_module, location)
    ep.validate()
    return ep


def _target_platform(compile_specs: List[CompileSpec]) -> str:
    platform = "linux"
    for spec in compile_specs:
        if spec.key == "platform":
            platform = spec.value.decode("utf-8")
    return platform


def _on_off_compile_spec_value(spec: CompileSpec) -> bool:
    value = spec.value.decode("utf-8").upper()
    if value not in ["ON", "OFF"]:
        raise ValueError(f"Invalid {spec.key}: {value}. Expected 'ON' or 'OFF'.")
    return value == "ON"


CUDA_GRAPH_AUTOTUNE_TIMING_COMPILE_SPEC = "cuda_graph_autotune_timing"
MEASURED_ROUTING_COMPILE_SPEC = "measured_routing"
MEASURED_ROUTING_MARGIN_COMPILE_SPEC = "measured_routing_margin"
MEASURED_ROUTING_CACHE_DIR_COMPILE_SPEC = "measured_routing_cache_dir"
MEASURED_ROUTING_WORKERS_COMPILE_SPEC = "measured_routing_workers"
SHARE_WEIGHTS_COMPILE_SPEC = "share_weights"
PORTABLE_X86_64_MARCH = "x86-64-v3"


def _min_glibc_version(compile_specs: List[CompileSpec]) -> Optional[GlibcVersion]:
    """The oldest glibc the program must load on, or None to accept any."""
    version = None
    for spec in compile_specs:
        if spec.key == MIN_GLIBC_VERSION_COMPILE_SPEC:
            version = parse_glibc_version(spec.value.decode("utf-8"))
    if version is not None and _target_platform(compile_specs) != "linux":
        raise ValueError(f"{MIN_GLIBC_VERSION_COMPILE_SPEC} applies only to Linux")
    return version


def _measured_routing_config(
    compile_specs: List[CompileSpec],
) -> Optional[MeasuredRoutingConfig]:
    """The measured-routing settings (ON by default), or None when it is OFF:
    calls several implementations can run then take their static choice."""
    enabled, config = True, MeasuredRoutingConfig()
    for spec in compile_specs:
        if spec.key == MEASURED_ROUTING_COMPILE_SPEC:
            enabled = _on_off_compile_spec_value(spec)
        elif spec.key == MEASURED_ROUTING_MARGIN_COMPILE_SPEC:
            value = spec.value.decode("utf-8")
            try:
                margin = float(value)
            except ValueError:
                margin = math.nan
            if not 0 <= margin <= 1:
                raise ValueError(
                    f"Invalid {spec.key}: {value!r}. Expected a number from 0 to 1."
                )
            config = dataclasses.replace(config, margin=margin)
        elif spec.key == MEASURED_ROUTING_CACHE_DIR_COMPILE_SPEC:
            config = dataclasses.replace(config, cache_dir=spec.value.decode("utf-8"))
        elif spec.key == MEASURED_ROUTING_WORKERS_COMPILE_SPEC:
            value = spec.value.decode("utf-8")
            if not value.isdigit():
                raise ValueError(
                    f"Invalid {spec.key}: {value!r}. Expected a non-negative integer."
                )
            config = dataclasses.replace(config, workers=int(value))
    return config if enabled else None


# The CUDA tensors `move_program_to_device` created for the compile on this
# thread, leaving out GPU tensors shared with the caller, which stay the
# caller's. An export that shares its tensors frees only these at the end of
# preprocess. They can also be parked on the CPU when an autotune timing runs
# out of memory. That is safe while the timed kernels read random stand-ins
# instead of them, which holds for Inductor's autotune only with
# autotune_at_compile_time on.
# Held weakly, so they live exactly as long as the program (or a decomposed
# copy sharing them) does.
_MOVED_TENSORS = threading.local()


def _program_cuda_tensors(program) -> List[torch.Tensor]:
    tensors = list(getattr(program, "state_dict", {}).values())
    tensors += list(getattr(program, "constants", {}).values())
    return [t for t in tensors if isinstance(t, torch.Tensor) and t.is_cuda]


def _tensor_storages(program) -> set:
    tensors = (*program.state_dict.values(), *program.constants.values())
    return {
        StorageWeakRef(t.untyped_storage())
        for t in tensors
        if isinstance(t, torch.Tensor)
    }


def _track_moved_tensors(program, shared_storages) -> None:
    _MOVED_TENSORS.refs = [
        weakref.ref(t)
        for t in _program_cuda_tensors(program)
        if StorageWeakRef(t.untyped_storage()) not in shared_storages
    ]


def _moved_program_tensors() -> List[torch.Tensor]:
    live = (ref() for ref in getattr(_MOVED_TENSORS, "refs", ()))
    return [t for t in live if t is not None]


def _conv_transpose_as_conv(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    stride=1,
    padding=0,
    output_padding=0,
    groups: int = 1,
    dilation=1,
) -> torch.Tensor:
    """
    Rewrite a 1-D or 2-D transposed convolution as a stride 1 convolution with
    the flipped kernel, over the input with stride - 1 zeros inserted between
    elements and padded on each side. Inductor has no Triton template for
    transposed convolution on CUDA, so it would call ATen's convolution, which
    this backend does not ship.
    """
    n = weight.dim() - 2
    if input.dim() == n + 1:
        return _conv_transpose_as_conv(
            input.unsqueeze(0),
            weight,
            bias,
            stride,
            padding,
            output_padding,
            groups,
            dilation,
        ).squeeze(0)
    options = []
    for v in (stride, padding, output_padding, dilation):
        v = [v] if isinstance(v, int) else list(v)
        options.append(v * n if len(v) == 1 else v)
    stride, padding, output_padding, dilation = options
    x = input
    pad = []
    crops = []
    for i, dim in enumerate(range(2, 2 + n)):
        if stride[i] > 1:
            length = x.shape[dim]
            zeros = x.new_zeros(*x.shape[: dim + 1], stride[i] - 1, *x.shape[dim + 1 :])
            x = torch.cat([x.unsqueeze(dim + 1), zeros], dim + 1).flatten(dim, dim + 1)
            x = x.narrow(dim, 0, (length - 1) * stride[i] + 1)
        before = dilation[i] * (weight.shape[dim] - 1) - padding[i]
        after = before + output_padding[i]
        # constant_pad_nd takes the last dimension first. Negative padding is
        # applied as a crop after padding, since cropping first can need more
        # elements than the input has.
        pad = [max(before, 0), max(after, 0)] + pad
        if before < 0 or after < 0:
            crops.append((dim, max(-before, 0), x.shape[dim] + before + after))
    if any(pad):
        x = torch.ops.aten.constant_pad_nd.default(x, pad)
    for dim, start, length in crops:
        x = x.narrow(dim, start, length)
    # (in, out / groups, *kernel) -> (out, in / groups, *kernel)
    weight = (
        weight.unflatten(0, (groups, -1))
        .transpose(1, 2)
        .flatten(0, 1)
        .flip(list(range(2, 2 + n)))
    )
    conv = conv1d_to_conv2d if n == 1 else torch.ops.aten.conv2d.default
    return conv(x, weight, bias, [1] * n, [0] * n, dilation, groups)


def _reshape_copy(x: torch.Tensor, size: List[int]) -> torch.Tensor:
    """
    Torch-TensorRT turns a view into _reshape_copy, and a view that TensorRT
    leaves to PyTorch reaches this backend in that form. Inductor has no
    lowering for it and this backend no kernel. ATen computes it as a
    contiguous copy viewed to the new shape.
    """
    return x.clone(memory_format=torch.contiguous_format).view(size)


def _varlen_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seq_q: torch.Tensor,
    cu_seq_k: Optional[torch.Tensor],
    max_q: int,
    max_k: int,
    is_causal: bool = False,
    scale: Optional[float] = None,
    window_size: Optional[List[int]] = None,
    enable_gqa: bool = False,
    seqused_k: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
    backend: Optional[int] = None,
) -> typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    varlen_attn runs Flash or cuDNN attention, and this backend has a kernel
    for neither. Attend over all the packed tokens instead, with a mask that
    keeps each query in its own sequence. This holds a float32 score per head
    for every pair of packed tokens, 1 GiB for 16 heads and 4096 tokens. As in
    Flash attention, a causal mask or a window lines up the ends of each query
    and key sequence, and a query with no key to attend to gets zeros and an
    infinite log-sum-exp. Unlike in Flash attention, a NaN or inf in one
    sequence's values also reaches the other sequences.
    """
    if cu_seq_k is None or seqused_k is not None or block_table is not None:
        raise NotImplementedError(
            "The CUDA backend lowers varlen_attn only with cu_seq_k and without "
            "seqused_k or block_table."
        )
    left, right = window_size if window_size is not None else (-1, -1)
    if is_causal:
        right = 0
    # Flash attention 2, PyTorch's default, drops a window side of max_k or
    # more and gives a left side alone a right side of max_k, while later
    # versions keep the window. That only matters for a query sequence
    # longer than max_k + 1.
    if (right > 0 or (right < 0 and left >= 0)) and not statically_known_true(
        max_q <= max_k + 1
    ):
        raise NotImplementedError(
            "The CUDA backend lowers a varlen_attn window other than (left, 0) "
            "only when max_q <= max_k + 1 is known, since Flash attention "
            "versions differ on it for longer query sequences. Got "
            f"window_size={window_size}, max_q={max_q}, max_k={max_k}."
        )

    def sequence_ends(cu: torch.Tensor, total: int):
        # Each token's index in cu of its sequence's end, and its (negative)
        # distance from that end. Tokens before cu[0] get the index 0, and
        # tokens past cu[-1] get cu.numel() and, through the clamp, their
        # distance from cu[-1]. So each group forms one more sequence.
        token = torch.arange(total, dtype=cu.dtype, device=cu.device)
        end = torch.searchsorted(cu, token, right=True)
        return end, token - cu[end.clamp(max=cu.numel() - 1)]

    end_q, from_end_q = sequence_ends(cu_seq_q, query.size(0))
    end_k, from_end_k = sequence_ends(cu_seq_k, key.size(0))
    allowed = end_q[:, None] == end_k[None, :]
    offset = from_end_k[None, :] - from_end_q[:, None]
    if left >= 0:
        allowed = allowed & (offset >= -left)
    if right >= 0:
        allowed = allowed & (offset <= right)
    # Masked keys get zero weight, but NaN * 0 is NaN. Zero the values outside
    # the key sequences so that a NaN or inf there stays out of them.
    outside = (end_k == 0) | (end_k == cu_seq_k.numel())
    value = value.masked_fill(outside[:, None, None], 0)

    if enable_gqa:
        key, value = (
            t.repeat_interleave(query.size(1) // t.size(1), dim=1) for t in (key, value)
        )
    if scale is None:
        scale = query.size(-1) ** -0.5
    scores = torch.einsum("qhd,khd->hqk", query.float(), key.float()) * scale
    scores = scores.masked_fill(~allowed, float("-inf"))
    lse = scores.logsumexp(-1)
    empty = lse == float("-inf")
    # Not exp(scores - lse): at large scores, float32 rounds lse as coarsely
    # as the scores, and the weights no longer add up to one.
    probs = scores.softmax(-1).masked_fill(empty[..., None], 0)
    lse = lse.masked_fill(empty, float("inf"))
    out = torch.einsum("hqk,khd->qhd", probs, value.float()).to(query.dtype)
    rng_state = torch.zeros(2, dtype=torch.uint64, device=query.device)
    # einsum gives a permuted view. The op lays out its output in the
    # query's dimension order, so a query in the usual (T, H, D) order, even
    # a slice of a packed tensor, gives a contiguous output. Later views of
    # it rely on that.
    return out.contiguous(), lse, rng_state


def _linear_kernel(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(1 - x.abs(), min=0)


def _cubic_kernel(x: torch.Tensor) -> torch.Tensor:
    # Keys' cubic with a = -0.5, the one ATen's antialiased bicubic uses.
    a = -0.5
    x = x.abs()
    near = ((a + 2) * x - (a + 3)) * x * x + 1
    far = (((x - 5) * x + 8) * x - 4) * a
    return torch.where(x < 1, near, torch.where(x < 2, far, torch.zeros_like(x)))


def _antialias_taps(
    in_size: int,
    out_size: int,
    align_corners: bool,
    scale: Optional[float],
    support: int,
    kernel: typing.Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
) -> typing.Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Taps of an antialiased resize along one dim, computed as ATen does:
    output o reads input index[o, k] with weight[o, k], and inside[o, k]
    marks the taps in its window. The window is the kernel's support widened
    by the downscale factor, and the weights in it are normalized.
    """
    if align_corners or scale is None or scale <= 0:
        if align_corners:
            # ATen uses a ratio of 0 for an output size of 1. min and max give
            # that without a conditional: an exported program keeps the branch
            # it was traced with, so a plain if would divide by zero there.
            num = (in_size - 1) * torch.sym_min(out_size - 1, 1)
            den = torch.sym_max(out_size - 1, 1)
        else:
            num, den = in_size, out_size
        ratio = num / den
        # The tap count is a shape that both the host and the kernel work out.
        # In float32 the kernel can round num / den just past a whole number
        # and count more taps than the host allocated, so use integers.
        reach = torch.sym_max((support * num + den - 1) // den, support)
    else:
        ratio = 1.0 / scale
        reach = math.ceil(support * max(ratio, 1.0))
    widen = torch.sym_max(ratio, 1.0)
    dtype = torch.float32
    center = ratio * (torch.arange(out_size, dtype=dtype, device=device) + 0.5)
    first = torch.clamp(torch.trunc(center - support * widen + 0.5), min=0)
    end = torch.clamp(torch.trunc(center + support * widen + 0.5), max=in_size)
    taps = 2 * reach + 1
    tap = torch.arange(taps, dtype=dtype, device=device)
    position = first[:, None] + tap
    inside = position < end[:, None]
    weights = kernel((tap + (first - center)[:, None] + 0.5) * (1.0 / widen))
    weights = torch.where(inside, weights, 0)
    total = weights.sum(1, keepdim=True)
    weights = torch.where(total != 0, weights / total, weights)
    # Clamp after the cast: in float32, in_size - 1 rounds up to in_size for
    # very long axes.
    index = position.to(torch.int64).clamp(max=in_size - 1)
    return index, weights, inside


def _antialiased_resize(
    support: int,
    kernel: typing.Callable[[torch.Tensor], torch.Tensor],
    input: torch.Tensor,
    output_size: List[int],
    align_corners: bool,
    scales_h: Optional[float] = None,
    scales_w: Optional[float] = None,
) -> torch.Tensor:
    """
    Rewrite an antialiased bilinear or bicubic resize as a weighted sum over
    each output's taps, one dim at a time. Inductor has no lowering for these
    resizes, so it would call ATen's kernel, which this backend does not ship.
    """
    # The rewrite computes in float32, so float64 would lose precision, and
    # ATen's CUDA kernel has no integer version.
    if input.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return NotImplemented
    # Half types are computed in float and rounded once, so they can differ
    # slightly from ATen, which keeps its weights in the input type.
    result = input.float()
    for dim, scale in ((3, scales_w), (2, scales_h)):
        index, weights, inside = _antialias_taps(
            input.shape[dim],
            output_size[dim - 2],
            align_corners,
            scale,
            support,
            kernel,
            input.device,
        )
        rows, taps = index.shape
        trailing = [1] * (3 - dim)
        # Plain indexing lets Inductor fold the gather into the sum instead of
        # keeping every tap of every row in memory.
        gathered = result[(slice(None),) * dim + (index,)]
        # Taps outside the window already have zero weight, but NaN * 0 is NaN,
        # so mask them out to keep a NaN or inf local.
        weighted = torch.where(
            inside.view(rows, taps, *trailing),
            gathered * weights.view(rows, taps, *trailing),
            0,
        )
        result = weighted.sum(dim + 1)
    return result.to(input.dtype).contiguous(memory_format=suggest_memory_format(input))


@final
@experimental(
    "This API and all of cuda backend related functionality are experimental."
)
class CudaBackend(AotiBackend, BackendDetails):
    """
    CudaBackend is a backend that compiles a model to run on CUDA devices. It uses the AOTInductor compiler to generate
    optimized CUDA kernels for the model's operators with libtorch-free. The compiled model can be executed on CUDA devices
    using the Executorch runtime.
    """

    @classmethod
    def get_device_name(cls) -> str:
        return "cuda"

    @staticmethod
    def _find_ptxas_for_version(cuda_version: str) -> Optional[str]:  # noqa: C901
        """
        Find ptxas binary that matches the expected CUDA version.
        Returns the path to ptxas if found and version matches, None otherwise.
        """
        expected_version_marker = f"/cuda-{cuda_version}/"

        def _validate_ptxas_version(path: str) -> bool:
            """Check if ptxas at given path matches expected CUDA version."""
            if not os.path.exists(path):
                return False
            resolved = os.path.realpath(path)
            return expected_version_marker in resolved

        # 1. Try PyTorch's CUDA_HOME

        try:
            from torch.utils.cpp_extension import CUDA_HOME

            if CUDA_HOME:
                ptxas_path = os.path.join(CUDA_HOME, "bin", "ptxas")
                if _validate_ptxas_version(ptxas_path):
                    return ptxas_path
        except ImportError:
            pass
        # 2. Try CUDA_HOME / CUDA_PATH environment variables

        for env_var in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"):
            cuda_home = os.environ.get(env_var)
            if cuda_home:
                ptxas_path = os.path.join(cuda_home, "bin", "ptxas")
                if _validate_ptxas_version(ptxas_path):
                    return ptxas_path
        # 3. Try versioned path directly

        versioned_path = f"/usr/local/cuda-{cuda_version}/bin/ptxas"
        if os.path.exists(versioned_path):
            return versioned_path
        # 4. Try system PATH via shutil.which

        ptxas_in_path = shutil.which("ptxas")
        if ptxas_in_path and _validate_ptxas_version(ptxas_in_path):
            return ptxas_in_path
        # 5. Try default symlink path as last resort

        default_path = "/usr/local/cuda/bin/ptxas"
        if _validate_ptxas_version(default_path):
            return default_path
        return None

    @staticmethod
    def _setup_cuda_environment_for_fatbin() -> bool:
        """
        Configure CUDA environment variables based on detected CUDA version and GPU architecture.
        These are needed to compile fatbin kernels for more portable binaries on older CUDA versions.
        Returns True if setup succeeded or if setup was skipped (CUDA >= 12.9), false otherwise.
        """
        try:
            # Detect CUDA version from torch

            cuda_version = torch.version.cuda
            if cuda_version is None:
                return False
            major, minor = map(int, cuda_version.split(".")[:2])

            # Only set up environment variables for CUDA < 12.9

            if major > 12 or (major == 12 and minor >= 9):
                return True
            # Set TRITON_PTXAS_PATH for CUDA 12.6+

            if major == 12 and minor >= 6:
                ptxas_path = CudaBackend._find_ptxas_for_version(cuda_version)
                if ptxas_path is None:
                    return False
                os.environ["TRITON_PTXAS_PATH"] = ptxas_path
            if os.environ.get("TORCH_CUDA_ARCH_LIST") is not None:
                logging.warning(
                    f"TORCH_CUDA_ARCH_LIST is set to {os.environ.get('TORCH_CUDA_ARCH_LIST')}, skipping automatic architecture detection."
                )
                return True
            # Get compute capability of current CUDA device

            device = torch.cuda.current_device()
            capability = torch.cuda.get_device_capability(device)
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{capability[0]}.{capability[1]}"
            return True
        except Exception:
            return False

    @classmethod
    def _should_include_ptx(cls, compile_specs: List[CompileSpec]) -> bool:
        include_ptx = True
        for spec in compile_specs:
            if spec.key == "cuda_include_ptx":
                include_ptx = _on_off_compile_spec_value(spec)
        return include_ptx and cls._setup_cuda_environment_for_fatbin()

    @classmethod
    def save_data_externally(cls) -> bool:
        """
        CUDA backend saves weight storages (and, when configured, SO blobs) in
        external named data such as a .ptd file.
        This file must be provided at runtime via --data_path argument.
        """
        return True

    @classmethod
    def _check_glibc_version(
        cls, result: PreprocessResult, compile_specs: List[CompileSpec]
    ) -> None:
        """Report the glibc the compiled library needs, and refuse one newer than
        the ``min_glibc_version`` compile spec."""
        so_blob_key = result.processed_bytes.decode("utf-8").split("\n", 1)[0]
        store = result.data_store_output
        library = bytes(store.buffers[store.pte_data[so_blob_key].buffer_index])
        needed = required_glibc_version(library)
        allowed = _min_glibc_version(compile_specs)
        try:
            method_name = cls.method_name_from_compile_specs(compile_specs)
            program = f"The compiled program for {method_name}"
        except RuntimeError:
            program = "The compiled program"
        if needed is None:
            if allowed is not None:
                raise RuntimeError(
                    f"{program} names no known glibc version, so "
                    f"{MIN_GLIBC_VERSION_COMPILE_SPEC} cannot be checked"
                )
            return
        logger.info("%s needs glibc %s or newer", program, format_glibc_version(needed))
        if allowed is not None and needed > allowed:
            raise RuntimeError(
                f"{program} needs glibc {format_glibc_version(needed)}, but "
                f"{MIN_GLIBC_VERSION_COMPILE_SPEC} is "
                f"{format_glibc_version(allowed)}. It takes on the glibc its C++ "
                "compiler links against: set CXX to a compiler whose sysroot has "
                f"glibc {format_glibc_version(allowed)} or older, or export on such "
                "a system."
            )

    @classmethod
    def _preprocess_with_weight_collector(
        cls,
        edge_program: Any,
        compile_specs: List[CompileSpec],
        collector: CudaWeightCollector,
    ) -> PreprocessResult:
        # Use the partition's buffer FQNs; AOTI may retrace the graph and lose
        # the placeholder metadata, and user buffers can have the same spelling.
        inputs_to_buffers = edge_program.graph_signature.inputs_to_buffers
        edge_lifted_constants = frozenset(
            inputs_to_buffers[node.name]
            for node in edge_program.graph.nodes
            if node.op == "placeholder"
            and node.meta.get(EDGE_LIFTED_TENSOR_CONSTANT_META)
            and node.name in inputs_to_buffers
        )
        with collector.capture(
            _aoti_device_type_for_weight, edge_lifted_constants=edge_lifted_constants
        ) as capture:
            result = super().preprocess(edge_program, compile_specs)
        if capture.artifact is None:
            raise RuntimeError("CUDA AOTI did not return a structured Weights output")
        cls._check_glibc_version(result, compile_specs)
        target_sm = None
        ptx_compute = 0
        if torch.version.hip is None:
            from torch._inductor.codegen.cuda.compile_utils import (
                _nvcc_arch_as_compile_option,
            )

            compiled_arch = _nvcc_arch_as_compile_option()
            target_arch = compiled_arch.removesuffix("a")
            if not target_arch.isdigit():
                raise RuntimeError(f"Unsupported CUDA architecture: {compiled_arch}")
            target_sm = int(target_arch)
            # Architecture-accelerated PTX targets such as compute_90a and
            # compute_120a are not forward-compatible fallback images. Helion
            # CuTe kernels are compiled for the export GPU only, so a program
            # containing them must not be picked as a PTX fallback either.
            if (
                cls._should_include_ptx(compile_specs)
                and compiled_arch.isdigit()
                and not helion_cute.last_program_had_launches()
            ):
                ptx_compute = int(compiled_arch)
        collector.add_preprocess_result(
            result,
            capture.artifact,
            cls.get_device_name(),
            target_sm=target_sm,
            ptx_compute=ptx_compute,
            external_tag=cls.data_name_from_compile_specs(compile_specs),
        )
        return result

    @classmethod
    def preprocess(
        cls, edge_program: Any, compile_specs: List[CompileSpec]
    ) -> PreprocessResult:
        """Compile one CUDA method with its own weight collector."""
        collector = CudaWeightCollector()
        result = cls._preprocess_with_weight_collector(
            edge_program, compile_specs, collector
        )
        collector.finish()
        return result

    @classmethod
    def preprocess_multimethod(
        cls,
        edge_programs: Dict[str, List[Any]],
        compile_specs: Dict[str, List[List[CompileSpec]]],
    ) -> Dict[str, List[PreprocessResult]]:
        """Compile every method against one global ``(device, FQN)`` store."""
        # The methods share one weights file, so they must agree on its name.
        data_names = {
            cls.data_name_from_compile_specs(specs)
            for method_specs in compile_specs.values()
            for specs in method_specs
        }
        if len(data_names) > 1:
            raise ValueError(
                "Every method of a program must use the same data name, got "
                f"{sorted(data_names)}"
            )
        collector = CudaWeightCollector()
        results: Dict[str, List[PreprocessResult]] = {}
        for method_name, programs in edge_programs.items():
            if method_name not in compile_specs:
                raise ValueError(f"Missing CUDA compile specs for {method_name!r}")
            method_specs = compile_specs[method_name]
            if len(programs) != len(method_specs):
                raise ValueError(
                    f"Method {method_name!r} has {len(programs)} partitions but "
                    f"{len(method_specs)} compile-spec lists"
                )
            start = time.monotonic()
            results[method_name] = [
                cls._preprocess_with_weight_collector(program, specs, collector)
                for program, specs in zip(programs, method_specs)
            ]
            logger.info(
                "CUDA compiled %s in %.1f s", method_name, time.monotonic() - start
            )
        collector.finish()
        return results

    @classmethod
    def load_weights_blob(
        cls, blob_path: str, compile_specs: List[CompileSpec]
    ) -> tuple[Any, str]:
        """Keep low-memory CUDA named data file-backed during serialization.

        New FQN artifacts use this path only for AotiBackend's empty
        compatibility placeholder. Legacy binary-blob handling remains
        unchanged for callers that still provide a real blob.
        """
        if not cls._is_low_memory_mode(compile_specs):
            return super().load_weights_blob(blob_path, compile_specs)
        blob_data = FileBackedData.move_from(blob_path)
        return blob_data, blob_data.sha256().hex()

    @classmethod
    def materialize_weights_blob(
        cls, paths: Any, compile_specs: List[CompileSpec]
    ) -> Any:
        if not isinstance(paths, list):
            return paths

        from torch.export.pt2_archive._package_weights import Weights

        weights = [path for path in paths if isinstance(path, Weights)]
        if not weights:
            return paths
        if len(weights) != 1:
            raise RuntimeError(
                f"Expected one CUDA AOTI weights output, got {len(weights)}"
            )

        so_path = next(
            (
                path
                for path in paths
                if isinstance(path, str) and path.endswith(".wrapper.so")
            ),
            None,
        )
        if so_path is None:
            raise RuntimeError(f"Expected a CUDA AOTI .wrapper.so output, got {paths}")
        blob_path = os.path.splitext(so_path)[0] + "_weights.blob"
        capture = CudaWeightCollector.current_capture()
        capture.artifact = capture.collector.materialize(
            weights[0], os.path.dirname(blob_path), capture
        )

        # Keep AotiBackend's existing path contract intact. The compatibility
        # blob is empty and ignored by the versioned CUDA runtime path; old
        # artifacts continue to carry and load their original dense blob.
        with open(blob_path, "wb"):
            pass

        # Replace the structured Weights output with the compatibility path
        # expected by AotiBackend's existing named-data packaging contract.
        materialized = [path for path in paths if not isinstance(path, Weights)]
        if blob_path not in materialized:
            materialized.append(blob_path)
        return materialized

    @classmethod
    def copy_exported_program_for_preprocess(
        cls, edge_program, compile_specs: List[CompileSpec]
    ):
        """Copy the program, sharing its tensors with the caller when asked.

        By default the copy is deep, so preprocess cannot change the caller's
        tensors. With ``share_weights`` (or ``low_memory_mode``) the copy keeps
        an independent graph and state-dict mapping but shares the tensors,
        which avoids a model-sized copy for every delegated method, on the GPU
        when the weights already live there. Preprocess then must only replace
        state-dict entries, never write the tensors: it never frees or parks a
        shared GPU tensor (see ``_MOVED_TENSORS``), and without compile-time
        autotune a shared GPU tensor that the graph writes gets its own copy in
        ``move_program_to_device``. Only low-memory mode lets Inductor move
        shared GPU weights to disk while it autotunes; they come back with the
        same values at new addresses (see ``get_aoti_compile_options``).
        """
        if not cls._shares_weights(compile_specs):
            return copy.deepcopy(edge_program)

        tensor_memo = {
            id(tensor): tensor
            for values in (edge_program.state_dict, edge_program.constants)
            for tensor in values.values()
            if isinstance(tensor, torch.Tensor)
        }
        return copy.deepcopy(edge_program, tensor_memo)

    @classmethod
    def get_supported_fallback_kernels(cls) -> Dict[str, Any]:
        # ROCm does not build the CUDA-only .cu fallback shims.
        if torch.version.hip is not None:
            return {}
        return {
            "at::_ops::_weight_int4pack_mm::call": None,
            # Also under the shim name Inductor derives for it.
            "aoti_torch_cuda__weight_int4pack_mm": None,
            "at::_ops::sort_stable::call": None,
            "aoti_torch_cuda_sort_stable": None,
            "aoti_torch_cuda_randint_low_out": None,
            "aoti_torch_cuda_index_Tensor": None,
            "aoti_torch_index_put_out": None,
            "aoti_torch_cuda_scatter_reduce_two_out": None,
            "aoti_torch_cuda_scatter_src_out": None,
            "aoti_torch_cuda_masked_select": None,
            "aoti_torch_cuda_nonzero": None,
            # The Helion CuTe launches LowerHelionPass compiled into C shims.
            **helion_cute.exported_fallback_kernels(),
        }

    @classmethod
    def get_decomposition_table(cls) -> Dict[Any, Any]:
        table = {
            torch.ops.aten.conv1d.default: conv1d_to_conv2d,
            torch.ops.aten.conv_transpose1d.default: _conv_transpose_as_conv,
            # torch._check_tensor_all exports to this op; Inductor has no lowering
            # for it and the shim no fallback kernel.
            torch.ops.aten._is_all_true.default: torch.ops.aten.all.default,
            torch.ops.aten._reshape_copy.default: _reshape_copy,
            torch.ops.torch_attn._varlen_attn.default: _varlen_attn,
        }
        for resize, support, kernel in (
            (torch.ops.aten._upsample_bilinear2d_aa, 1, _linear_kernel),
            (torch.ops.aten._upsample_bicubic2d_aa, 2, _cubic_kernel),
        ):
            table[resize.default] = functools.partial(
                _antialiased_resize, support, kernel
            )
            # The vec form works out the output size and calls the default form.
            table[resize.vec] = decomposition_table[resize.vec]
        # Inductor disables its transposed conv2d Triton template only on CUDA
        # (https://github.com/pytorch/pytorch/issues/187081).
        if torch.version.hip is None:
            table[torch.ops.aten.conv_transpose2d.input] = _conv_transpose_as_conv
        return table

    @classmethod
    def get_custom_passes(  # noqa: C901
        cls, compile_specs: List[CompileSpec]
    ) -> List[typing.Any]:
        """
        Return CUDA-specific passes, ending with ReplaceEdgeOpWithTritonOpPass
        and, with measured routing on, the passes that measure the
        implementations of the calls several can run and apply the choice,
        followed by LowerHelionPass.

        The replacement pass uses Triton kernels for the calls they support and
        leaves other calls to the regular lowering. The triton_kernel_mode
        compile spec is deprecated: "OFF" is treated as "ON".

        LowerHelionPass runs last: it emits ATen, Triton and custom op nodes for
        AOTI rather than Edge IR.
        """
        for spec in compile_specs:
            if spec.key == "triton_kernel_mode":
                mode = spec.value.decode("utf-8").upper()
                if mode not in ["ON", "OFF"]:
                    raise ValueError(
                        f"Invalid triton_kernel_mode: {mode}. Expected 'ON' or 'OFF'."
                    )
                if mode == "OFF":
                    warnings.warn(
                        "triton_kernel_mode=OFF is deprecated and is now treated as "
                        "ON: the CUDA backend replaces the calls its Triton kernels "
                        "support and leaves the others to the regular lowering. "
                        "Remove the triton_kernel_mode compile spec; it will be "
                        "removed in a future release.",
                        FutureWarning,
                        stacklevel=2,
                    )
        passes = [
            RemoveAssertAsyncPass(),
            ReplaceComplexWithRealPass(),
            MoveCondPredicateToCpuPass(),
            InlineCondScalarConstantsPass(),
            ReplaceInt64FloorDivWithFloatPass(),
            ReplaceFusedSdpaWithSdpaPass(),
            ReplaceMaskedCopyWithWherePass(),
            LowerNVFP4KVWritePass(),
        ]
        layout = next(
            (
                parse_offgraph_kv_manifest(spec.value)["layout"]
                for spec in compile_specs
                if spec.key == OFFGRAPH_KV_COMPILE_SPEC
            ),
            "sequence",
        )
        for spec in compile_specs:
            if spec.key == OFFGRAPH_KV_STEP_WIDTH_COMPILE_SPEC:
                passes.append(CheckOffGraphKVStepWidthPass(spec.value, layout=layout))
        # helion_attention_mode
        # ON: the off-graph KV lowering emits dynamic prefill steps'
        # attention as native Helion calls of the SM120 BF16-KV attention plan
        # behind a torch.cond on the step length, which LowerHelionPass lowers
        # (helion_attention_swap).
        attention = helion_attention_swap.HelionPrefillAttention.from_compile_specs(
            compile_specs, _target_platform(compile_specs)
        )
        for spec in compile_specs:
            if spec.key == OFFGRAPH_KV_COMPILE_SPEC:
                passes.append(
                    LowerOffGraphKVPass(
                        parse_offgraph_kv_manifest(spec.value),
                        prefill_attention=attention,
                    )
                )
        config = _measured_routing_config(compile_specs)
        passes.append(
            ReplaceEdgeOpWithTritonOpPass(measured_routing=config is not None)
        )
        if config is not None:
            try:
                method_name = cls.method_name_from_compile_specs(compile_specs)
            except RuntimeError:
                method_name = "method"
            passes.append(MeasureChoicesPass(cls, compile_specs, config))
            passes.append(ApplyChoicesPass(method_name, config))
        # helion_q4_zpf16_a8_kernel_mode ON: the q4_zpf16_a8 prefill calls the CuTe kernels serve (a static M, or
        # a bounded dynamic M at group size 256) become native Helion calls of
        # those kernels, which LowerHelionPass lowers next.
        if q4_zpf16_a8_swap.kernel_mode(compile_specs) != "OFF":
            passes.append(q4_zpf16_a8_swap.ReplaceQ4Zpf16A8PrefillWithHelionPass())
        if attention is not None:
            passes.append(
                helion_attention_swap.FinishHelionPrefillAttentionPass(attention)
            )
        passes.append(LowerHelionPass(target_platform=_target_platform(compile_specs)))
        return passes

    @classmethod
    def get_aoti_compile_options(
        cls, compile_specs: List[CompileSpec]
    ) -> Dict[str, typing.Any]:
        """
        Get AOTI compile options for CUDA backend.
        Options may vary based on platform (Linux vs Windows).
        """

        # An invalid value fails here, before the compile.
        _min_glibc_version(compile_specs)

        # Configure CUDA environment variables based on detected version

        emit_multi_arch_kernel = cls._should_include_ptx(compile_specs)
        # Base options for all platforms

        options: Dict[str, typing.Any] = {
            # Disable this to support sdpa decomposition
            # TODO(gasoonjia): remove it after pin bump to latest pytorch
            "loop_ordering_after_fusion": False,
            # Better model precision
            "emulate_precision_casts": True,
            # Embed CUDA kernel binaries directly into the compiled shared object
            "aot_inductor.embed_kernel_binary": True,
            # Do not link against the full PyTorch/libtorch library
            "aot_inductor.link_libtorch": False,
            # Separate weight constants from the .so file
            "aot_inductor.package": True,
            "aot_inductor.package_constants_in_so": False,
            # Ask AOTI for structured constants. CUDABackend collects them by
            # (device, FQN) and emits the tensor metadata needed at runtime.
            "aot_inductor.package_constants_on_disk_format": cls._weights_format(
                compile_specs
            ),
            # Enable maximum automatic tuning for optimal performance
            "max_autotune": True,
            # Use TRITON for GEMM (General Matrix Multiply) operations tuning only to avoid using operators in libtorch
            "max_autotune_gemm_backends": "TRITON",
            # Use TRITON backend for convolution operations tuning only to avoid using operators in libtorch
            "max_autotune_conv_backends": "TRITON",
            "aot_inductor.emit_multi_arch_kernel": emit_multi_arch_kernel,
            # With torch 2.16, slice_scatter_chunking fails when a tensor filled in
            # slices feeds a slice of another one.
            # TODO: remove once every torch the repo installs has
            # https://github.com/pytorch/pytorch/pull/210173.
            "disabled_passes": torch._inductor.config.disabled_passes
            + ",slice_scatter_chunking",
        }

        # Parse compile_specs to check for platform

        platform = _target_platform(compile_specs)
        emulate_precision_casts = True
        max_autotune = True
        shim_library_path = None
        for spec in compile_specs:
            if spec.key == "emulate_precision_casts":
                emulate_precision_casts = _on_off_compile_spec_value(spec)
            elif spec.key == "max_autotune":
                max_autotune = _on_off_compile_spec_value(spec)
            elif spec.key == "shim_library_path":
                shim_library_path = spec.value.decode("utf-8")
        options["emulate_precision_casts"] = emulate_precision_casts
        options["max_autotune"] = max_autotune
        # Set even without a spec, so the compile uses the same value that
        # move_program_to_device used to decide what to copy.
        options["triton.autotune_at_compile_time"] = cls._autotunes_at_compile_time(
            compile_specs
        )
        # The final autotuning pass picks each kernel's launch settings by
        # running it on random tensors shaped like its inputs, weights included,
        # so in low-memory mode the real weights wait in a file meanwhile instead
        # of taking GPU memory next to their random stand-ins. The threshold of
        # 0.0 moves them for every model, because low-memory mode is for models
        # that are short of GPU memory, and moving a small model costs little.
        # Weights the caller already keeps on the GPU are moved too: they come
        # back with the same values but at new addresses.
        # TODO: drop the hasattr once every torch the repo installs has the option.
        if cls._is_low_memory_mode(compile_specs) and hasattr(
            torch._inductor.config.aot_inductor,
            "autotune_offload_constants_min_device_fraction",
        ):
            options["aot_inductor.autotune_offload_constants_min_device_fraction"] = 0.0
        # Add platform-specific options

        if platform == "windows":
            # For Windows, get default shim library path if not provided

            if shim_library_path is None:
                lib_dir = resources.files("executorch").joinpath("data/lib")
                # Only a CUDA build ships the import library, and a package directory
                # that does not exist still reads back as an ordinary path rather than
                # raising, so without this the failure surfaces from the linker instead.
                if not lib_dir.joinpath("aoti_cuda_shims.lib").is_file():
                    raise RuntimeError(
                        "Lowering for Windows links against aoti_cuda_shims.lib, which "
                        "only a CUDA build of executorch ships. Install a CUDA build, "
                        "or pass a shim_library_path compile spec naming a directory "
                        "that holds the import library."
                    )
                shim_library_path = str(lib_dir)
            options.update(
                {
                    "aot_inductor.cross_target_platform": "windows",
                    "aot_inductor.aoti_shim_library": "aoti_cuda_shims",
                    "aot_inductor.aoti_shim_library_path": shim_library_path,
                    "aot_inductor.precompile_headers": False,
                }
            )
        else:
            # Linux platform

            assert (
                shim_library_path is None
            ), "shim_library_path should not be set for Linux"
            # Inductor builds the host code with -march=native by default, which
            # ties the program to the exporting CPU's instruction set (e.g.
            # AVX-512). Target a baseline x86-64 CPU unless TORCHINDUCTOR_CPP_MARCH
            # picks one.
            if (
                os.uname().machine == "x86_64"
                and getattr(torch._inductor.config.cpp, "march", "") is None
            ):
                options["cpp.march"] = PORTABLE_X86_64_MARCH
        return options

    @classmethod
    def get_extra_aoti_compile_context_manager(
        cls, compile_specs: Optional[List[CompileSpec]] = None
    ):
        """
        Combine all extra context managers needed during AOTInductor
        compilation for the CUDA backend. Each manager is documented at
        its own `enter_context` call site below.

        The optional shared-memory target applies to every CUDA compilation,
        and so does the small-GPU override that lets Inductor use Triton
        templates below 68 SMs (skipped on ROCm). The low-memory export
        monkey-patch (CPU clones for mutated buffers)
        is gated on the ``low_memory_mode`` compile spec — only models that
        explicitly opt in (currently Qwen3.5 MoE) get it. Other models go
        through the unmodified AOTI codepath, which avoids regressions in
        their cuda CI exports.
        """
        # Parse compile_specs for low_memory_mode (default OFF). compile_specs
        # may be None when called without specs (parity with base default).
        low_memory_mode = "OFF"
        # On ROCm a failed capture invalidates the stream the rest of the
        # compile runs on (hipErrorStreamCaptureInvalidated).
        cuda_graph_autotune_timing = torch.version.hip is None
        emulate_precision_casts = True
        for spec in compile_specs or []:
            if spec.key == "emulate_precision_casts":
                emulate_precision_casts = _on_off_compile_spec_value(spec)
            elif spec.key == "low_memory_mode":
                mode = spec.value.decode("utf-8").upper()
                if mode not in ["ON", "OFF"]:
                    raise ValueError(
                        f"Invalid low_memory_mode: {mode}. Expected 'ON' or 'OFF'."
                    )
                low_memory_mode = mode
            elif spec.key == CUDA_GRAPH_AUTOTUNE_TIMING_COMPILE_SPEC:
                cuda_graph_autotune_timing = _on_off_compile_spec_value(spec)
        layouts = [
            parse_offgraph_kv_manifest(spec.value)["layout"]
            for spec in compile_specs or []
            if spec.key == OFFGRAPH_KV_COMPILE_SPEC
        ]
        packed_layout = any(layout in PACKED_LAYOUTS for layout in layouts)

        @contextlib.contextmanager
        def _combined():
            # Every compile of this backend (the export's, the measurement
            # worker's and its warm-up processes') runs in this context; pin
            # the libdevice before any of them compiles a kernel.
            _pin_triton_libdevice(emulate_precision_casts)
            with contextlib.ExitStack() as stack:
                # Force any remaining PyTorch SDPA ops to use the MATH
                # backend during compilation so AOTI can lower / decompose
                # them. SDPA ops already replaced by Triton kernels via
                # `ReplaceEdgeOpWithTritonOpPass` are unaffected.
                stack.enter_context(torch.nn.attention.sdpa_kernel([SDPBackend.MATH]))
                stack.enter_context(triton_mutation_cache.enabled())
                stack.enter_context(target_smem_context())
                # Keep an unused libgomp out of the program, so it loads in a
                # process without torch. See `_link_libraries_as_needed`.
                stack.enter_context(_link_libraries_as_needed())
                stack.enter_context(_pass_float_scalars_to_triton_as_floats())
                stack.enter_context(_offer_only_cpp_callable_conv_choices())
                stack.enter_context(_hint_matmul_contiguity_only_for_full_blocks())
                # Let AOTI call and link the Helion CuTe launches LowerHelionPass
                # compiled: the first declares their C shims, the second links
                # their archives for this thread only.
                stack.enter_context(helion_cute.link_exported_launches())
                stack.enter_context(_link_helion_cute_libraries())
                # On ROCm, is_big_gpu gates on architecture, not SM count.
                if torch.version.hip is None:
                    stack.enter_context(_allow_triton_templates_on_small_gpus())
                    stack.enter_context(_allow_grouped_mm_triton_template())
                if low_memory_mode == "ON":
                    # Force AOTI's mutated-buffer clones onto CPU during
                    # compile so we stay under tight GPU memory caps (e.g.
                    # 24 GB on a consumer 4090). See
                    # `_compile_time_cpu_clones` for details. Only enabled
                    # for models that explicitly opt in via the
                    # `low_memory_mode="ON"` compile spec, since the
                    # monkey-patch can interact poorly with other models'
                    # AOTI compile pipelines.
                    stack.enter_context(_keep_triton_reduction_loads_loop_scoped())
                    stack.enter_context(
                        _compile_time_cpu_clones(torch.device(cls.get_device_name()))
                    )
                    trim_host_memory()
                # Autotune the kernels that declare representative values
                # for data-dependent arguments (e.g. a KV length) over those
                # values instead of Inductor's zero-filled integer tensors.
                # See autotune/inputs.py.
                stack.enter_context(autotune_input_scenarios())
                # Pick each @autotune_launch_param value (e.g. a split-K) by
                # timing its candidates on this device. See
                # autotune/launch_params.py.
                stack.enter_context(
                    autotune_launch_params(offload=_moved_program_tensors)
                )
                if cuda_graph_autotune_timing:
                    # Time every autotune candidate (Inductor kernels, matmul
                    # templates, our triton.autotune ops) with CUDA-graph
                    # replays, so a CPU busy compiling does not decide the
                    # pick. See autotune/cuda_graph_timing.py.
                    stack.enter_context(
                        cuda_graph_timing(offload=_moved_program_tensors)
                    )
                if layouts:
                    config = torch._inductor.config
                    pre_passes = get_custom_graph_passes(
                        config.post_grad_custom_pre_pass
                    )
                    stack.enter_context(
                        config.patch(
                            post_grad_custom_pre_pass=(
                                _SetOffGraphKVFakeStorageSize(),
                                *pre_passes,
                            )
                        )
                    )
                    stack.enter_context(_bounded_offgraph_kv_autotune_storage())
                if packed_layout:
                    # A packed layout's step buffers are constants the graph
                    # only reads, while the runtime rewrites them before every
                    # forward. Folding them, or inlining a small one as a
                    # literal, would evaluate them at compile time -- on
                    # storage that does not exist yet -- and bake the result
                    # into the program.
                    stack.enter_context(
                        torch._inductor.config.patch(
                            joint_graph_constant_folding=False,
                            always_keep_tensor_constants=True,
                        )
                    )
                yield

        return _combined()

    @staticmethod
    def _is_low_memory_mode(compile_specs: List[CompileSpec]) -> bool:
        """Return True if any compile spec opts into low-memory export."""
        for spec in compile_specs:
            if spec.key == "low_memory_mode":
                return spec.value.decode("utf-8").upper() == "ON"
        return False

    @classmethod
    def _shares_weights(cls, compile_specs: List[CompileSpec]) -> bool:
        """Return True if preprocess shares the program's tensors with the caller."""
        share_weights = None
        for spec in compile_specs:
            if spec.key == SHARE_WEIGHTS_COMPILE_SPEC:
                share_weights = _on_off_compile_spec_value(spec)
        if cls._is_low_memory_mode(compile_specs):
            if share_weights is False:
                raise ValueError(
                    "low_memory_mode always shares the weights, so it cannot be "
                    "combined with share_weights=OFF."
                )
            return True
        return bool(share_weights)

    @staticmethod
    def _autotunes_at_compile_time(compile_specs: List[CompileSpec]) -> bool:
        autotune = None
        for spec in compile_specs:
            if spec.key == "autotune_at_compile_time":
                autotune = _on_off_compile_spec_value(spec)
        if autotune is not None:
            return autotune
        # Inductor's default (None) turns it on for AOT compiles.
        return torch._inductor.config.triton.autotune_at_compile_time is not False

    @classmethod
    def _weights_format(cls, compile_specs: List[CompileSpec]) -> str:
        # CUDA consumes the structured AOTI output directly and emits a
        # versioned per-FQN metadata payload. This is backend-wide rather than a
        # model/export-script option.
        return "pickle_weights"

    @classmethod
    def move_program_to_device(
        cls,
        edge_program,
        device: str,
        compile_specs: List[CompileSpec],
    ):
        """Move the program to ``device`` for AOTI compile.

        On a low-memory export (``low_memory_mode="ON"``) the KV-cache buffers —
        which can be 10+ GiB at long context — are placed on-device but with their
        storage freed (``resize_(0)``), so they never occupy device memory during
        the autotune / cpp_wrapper compile while still satisfying the device-match
        check on the cache update. They are re-synthesized as zeros for the lifted
        graph and the serialized blob. This activates automatically with low-memory
        mode. Other (non-low-memory) exports use the stock pass. When the
        program shares its tensors with the caller, only the CUDA tensors the
        move creates are tracked for parking and release, and without
        compile-time autotune a shared GPU tensor that the graph writes gets
        its own copy.

        Low-memory methods share their CPU weights, so the CPU source of each
        moved tensor is recorded on the active weight capture. ``materialize``
        then reuses a storage an earlier method already wrote from the same
        source view. The moved storages must keep their source's bytes until
        ``materialize`` runs.
        """
        from torch.export.passes import move_to_device_pass

        shared = (
            _tensor_storages(edge_program)
            if cls._shares_weights(compile_specs)
            else set()
        )
        if not cls._is_low_memory_mode(compile_specs):
            moved = move_to_device_pass(edge_program, device)
        else:
            # Only parameters are recorded: low-memory compilation can hand AOTI
            # CPU clones of buffers (_compile_time_cpu_clones).
            sources = {
                name: edge_program.state_dict[name]
                for name in edge_program.graph_signature.parameters
            }
            moved = _move_to_device_resize_kv(edge_program, device)
            CudaWeightCollector.current_capture().record_moved_sources(
                sources, dict(moved.state_dict)
            )
        if shared and not cls._autotunes_at_compile_time(compile_specs):
            # Then Inductor runs the graph on the real tensors once, so a tensor
            # the graph writes must not be the caller's.
            signature = moved.graph_signature
            written = {
                *signature.buffers_to_mutate.values(),
                *signature.parameters_to_mutate.values(),
            }
            for values in (moved._state_dict, moved._constants):
                for name, tensor in values.items():
                    if (
                        name in written
                        and isinstance(tensor, torch.Tensor)
                        and StorageWeakRef(tensor.untyped_storage()) in shared
                    ):
                        values[name] = (
                            torch.nn.Parameter(tensor.clone(), tensor.requires_grad)
                            if isinstance(tensor, torch.nn.Parameter)
                            else tensor.clone()
                        )
        _track_moved_tensors(moved, shared)
        return moved

    @classmethod
    def release_moved_tensors(
        cls,
        device_edge_program,
        compile_specs: List[CompileSpec],
    ) -> None:
        """
        Free GPU memory held by tensors that ``move_to_device_pass`` placed
        on CUDA (params, buffers, and constants of ``device_edge_program``).
        When the program shares its tensors with the caller, only the tensors
        ``move_program_to_device`` created are freed, so the caller's GPU
        tensors are kept.

        The freed blocks are then returned to the device. While
        ``cuda_graph_timing`` is active the compile runs on its stream, so
        storages reallocated there (e.g. the constants Inductor restores after
        its autotune offload) are cached for that stream, where the next
        method's ``move_program_to_device`` on the caller's stream cannot reuse
        them.
        """
        if not torch.cuda.is_available():
            return

        tensors = (
            _moved_program_tensors()
            if cls._shares_weights(compile_specs)
            else _program_cuda_tensors(device_edge_program)
        )
        for tensor in tensors:
            try:
                tensor.untyped_storage().resize_(0)
            except Exception:
                # Some storages may be shared / non-resizable; skip
                # them rather than failing the export.
                pass
        torch.cuda.empty_cache()
