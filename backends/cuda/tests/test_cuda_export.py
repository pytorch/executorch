# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import os
import subprocess
import tempfile
import threading
import unittest
from typing import Tuple
from unittest import mock
from unittest.mock import patch

import numpy as np
import torch
from executorch.backends.aoti.aoti_backend import AotiBackend
from executorch.backends.cuda.cuda_backend import CudaBackend
from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
from executorch.backends.cuda.passes.remove_assert_async import RemoveAssertAsyncPass
from executorch.backends.cuda.tests.routing_test_utils import (
    static_routing_compile_specs,
)
from executorch.backends.cuda.triton.replacement_pass import (
    ReplaceEdgeOpWithTritonOpPass,
)
from executorch.examples.models.toy_model import SdpaModule
from executorch.exir import EdgeCompileConfig, schema, to_edge_transform_and_lower
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.passes import replace_complex_with_real_pass
from torch._inductor.codegen.cpp_wrapper_cpu import CppWrapperCpu
from torch.export import export
from torch.nn.attention.varlen import varlen_attn

_AUTOTUNE_OFFLOAD = "autotune_offload_constants_min_device_fraction"
_TORCH_CAN_OFFLOAD = hasattr(torch._inductor.config.aot_inductor, _AUTOTUNE_OFFLOAD)
_LOW_MEMORY_ON = CompileSpec(key="low_memory_mode", value=b"ON")
_SHARE_WEIGHTS_ON = CompileSpec(key="share_weights", value=b"ON")


class _ScaleShift(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = torch.nn.ParameterList(
            torch.nn.Parameter(torch.randn(1 << 24)) for _ in range(8)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for weight in self.weights:
            x = x * weight + 1
        return x


def _execute(program, method_name, inputs):
    """Run a method of a lowered program from its files, as an app would."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "model.pte")
        with open(path, "wb") as f:
            program.write_to_file(f)
        program.write_tensor_data_to_file(directory)
        runner = os.environ.get("RUN_CUDA_PROGRAM")
        if runner:
            # Buck runs CUDA's AOTI shims separately from LibTorch's symbols.
            (input_tensor,) = inputs
            np.save(
                os.path.join(directory, "input.npy"),
                input_tensor.detach().cpu().numpy(),
            )
            subprocess.run([runner, directory, method_name], check=True)
            output = np.load(os.path.join(directory, "output.npy"))
            return [torch.from_numpy(output)]

        from executorch.runtime import Runtime

        (data,) = [
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if name.endswith(".ptd")
        ]
        runtime_program = Runtime.get().load_program(path, data_path=data)
        return runtime_program.load_method(method_name).execute(inputs)


class TestCudaBackendCompileOptions(unittest.TestCase):
    def test_collector_scopes_overlap_per_thread(self) -> None:
        original = CppWrapperCpu.generate_c_shim_extern_kernel_call

        def stub_extern(self, kernel, *args, **kwargs):
            return None

        both_entered = threading.Barrier(2)
        a_exited = threading.Event()
        results = {}

        def collect(name: str, exit_first: bool) -> None:
            missing: set[str] = set()
            with CudaBackend.collect_unsupported_fallback_kernels(missing):
                both_entered.wait(timeout=60)
                if exit_first:
                    CppWrapperCpu.generate_c_shim_extern_kernel_call(object(), name)
                else:
                    # Record only after the other scope has exited: with
                    # per-compile wrapping its exit removed the hooks.
                    a_exited.wait(timeout=60)
                    CppWrapperCpu.generate_c_shim_extern_kernel_call(object(), name)
            if exit_first:
                a_exited.set()
            results[name] = missing

        with mock.patch.object(
            CppWrapperCpu, "generate_c_shim_extern_kernel_call", stub_extern
        ):
            threads = [
                threading.Thread(target=collect, args=("kernel_from_a", True)),
                threading.Thread(target=collect, args=("kernel_from_b", False)),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=120)
            self.assertIs(CppWrapperCpu.generate_c_shim_extern_kernel_call, stub_extern)
        self.assertEqual(results["kernel_from_a"], {"kernel_from_a"})
        self.assertEqual(results["kernel_from_b"], {"kernel_from_b"})
        self.assertIs(CppWrapperCpu.generate_c_shim_extern_kernel_call, original)

        # Nested scopes on one thread record into the innermost one.
        outer: set[str] = set()
        inner: set[str] = set()
        with mock.patch.object(
            CppWrapperCpu, "generate_c_shim_extern_kernel_call", stub_extern
        ):
            with CudaBackend.collect_unsupported_fallback_kernels(outer):
                with CudaBackend.collect_unsupported_fallback_kernels(inner):
                    CppWrapperCpu.generate_c_shim_extern_kernel_call(
                        object(), "kernel_inner"
                    )
                CppWrapperCpu.generate_c_shim_extern_kernel_call(
                    object(), "kernel_outer"
                )
        self.assertEqual(inner, {"kernel_inner"})
        self.assertEqual(outer, {"kernel_outer"})
        self.assertIs(CppWrapperCpu.generate_c_shim_extern_kernel_call, original)

    def test_device_move_keeps_dynamic_sizes(self):
        from executorch.backends.cuda.cuda_backend import _aoti_device_type_for_weight
        from executorch.backends.cuda.cuda_weight_collector import CudaWeightCollector
        from torch.export import Dim

        class RowsMinusOne(torch.nn.Module):
            # A contiguous [1, n - 1, 8] output: moving it with .to compares
            # its strides, which guards n > 2 and so pins n in [2, 3] to 3.
            def forward(self, x, rows):
                return x.new_zeros(1, rows.shape[0] - 1, 8)

        for low_memory in (False, True):
            with self.subTest(low_memory=low_memory):
                program = export(
                    RowsMinusOne(),
                    (torch.randn(1, 4, 8), torch.arange(3)),
                    dynamic_shapes=({}, {0: Dim("rows", min=2, max=3)}),
                    strict=True,
                )
                specs = [_LOW_MEMORY_ON] if low_memory else []
                with CudaWeightCollector().capture(_aoti_device_type_for_weight):
                    moved = CudaBackend.move_program_to_device(program, "cuda", specs)
                (output,) = next(n for n in moved.graph.nodes if n.op == "output").args[
                    0
                ]
                rows = next(n for n in moved.graph.nodes if n.name == "rows")
                size = rows.meta["val"].shape[0]
                self.assertIsInstance(size, torch.SymInt)
                self.assertEqual(output.meta["val"].device.type, "cuda")
                self.assertEqual(str(output.meta["val"].shape[1]), f"{size} - 1")

    def test_device_move_makes_a_non_dense_input_dense(self):
        from executorch.backends.cuda.cuda_backend import _aoti_device_type_for_weight
        from executorch.backends.cuda.cuda_weight_collector import CudaWeightCollector

        class ScaleShift(torch.nn.Module):
            def forward(self, x):
                return x * 2 + 1

        # The example is a view with strides (32, 1); the program runs on the
        # dense [4, 16] tensors ExecuTorch passes.
        def sliced_program():
            return export(ScaleShift(), (torch.randn(4, 32)[:, :16],), strict=True)

        for low_memory in (False, True):
            with self.subTest(low_memory=low_memory):
                specs = [_LOW_MEMORY_ON] if low_memory else []
                with CudaWeightCollector().capture(_aoti_device_type_for_weight):
                    moved = CudaBackend.move_program_to_device(
                        sliced_program(), "cuda", specs
                    )
                (x,) = (n for n in moved.graph.nodes if n.op == "placeholder")
                self.assertEqual(x.meta["val"].stride(), (16, 1))

        lowered = to_edge_transform_and_lower(
            sliced_program(),
            partitioner=[
                CudaPartitioner(
                    [CudaBackend.generate_method_name_compile_spec("forward")]
                )
            ],
        ).to_executorch()
        x = torch.randn(4, 16)
        (output,) = _execute(lowered, "forward", (x,))
        torch.testing.assert_close(output.cpu(), x * 2 + 1)

    def test_preprocess_refuses_to_specialize_an_input_size(self):
        import sympy
        from executorch.exir import to_edge
        from torch.export import Dim

        class Scale(torch.nn.Module):
            def forward(self, x, n: int):
                return x * n

        # A pass after the move that compares an input size against its hint:
        # a guard that narrows its range, one that replaces it, one that only
        # specializes it, and one on an int input.
        for name, guard, message in (
            ("x", lambda size: size > 2, "narrowed from VR.2, 8. to VR.3, 8."),
            ("x", lambda size: sympy.Eq(size, 3), "replaced by 3"),
            ("x", lambda size: sympy.Eq(sympy.Mod(size, 2), 1), "guard Eq.Mod"),
            ("n", lambda size: size > 2, "narrowed from VR.0, int_oo."),
        ):
            with self.subTest(name=name, message=message):
                program = to_edge(
                    export(
                        Scale(),
                        (torch.arange(3.0), 3),
                        dynamic_shapes=({0: Dim("rows", min=2, max=8)}, Dim.DYNAMIC),
                        strict=True,
                    )
                ).exported_program()
                value = next(n for n in program.graph.nodes if n.name == name)
                size = value.meta["val"]
                size = size if isinstance(size, torch.SymInt) else size.shape[0]

                def guarding_pass(graph_module):
                    size.node.shape_env.evaluate_expr(guard(size.node.expr))

                with mock.patch.object(
                    CudaBackend,
                    "get_custom_passes",
                    classmethod(lambda cls, specs: [guarding_pass]),
                ), self.assertRaisesRegex(
                    RuntimeError, f"Preparing forward for cuda specialized.*{message}"
                ):
                    CudaBackend.preprocess(
                        program,
                        [CudaBackend.generate_method_name_compile_spec("forward")],
                    )

    def test_low_memory_triton_reduction_loads_stay_loop_scoped(self):
        from executorch.backends.cuda.cuda_backend import (
            _keep_triton_reduction_loads_loop_scoped,
        )
        from torch._inductor.codegen.triton import IndexingOptions

        original_has_rmask = IndexingOptions.has_rmask
        indexing = object.__new__(IndexingOptions)
        with _keep_triton_reduction_loads_loop_scoped():
            self.assertTrue(indexing.has_rmask())
        self.assertIs(IndexingOptions.has_rmask, original_has_rmask)

    def test_low_memory_autotune_rehydrates_aliased_storage_for_full_run(self):
        from executorch.backends.cuda.cuda_backend import _compile_time_cpu_clones
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        base = torch.empty_strided((4, 4), (4, 1))
        view = base[:, 1:]
        base.untyped_storage().resize_(0)
        original_run = CachingAutotuner.run
        test_case = self

        def fake_run(_autotuner, base_arg, view_arg, *, stream):
            test_case.assertGreater(base_arg.untyped_storage().nbytes(), 0)
            test_case.assertEqual(
                base_arg.untyped_storage()._cdata,
                view_arg.untyped_storage()._cdata,
            )
            test_case.assertEqual(view_arg.storage_offset(), 1)
            test_case.assertEqual(torch.count_nonzero(base_arg), 0)
            test_case.assertEqual(stream, 123)
            return "run-result"

        CachingAutotuner.run = fake_run
        try:
            autotuner = object.__new__(CachingAutotuner)
            with _compile_time_cpu_clones(torch.device("cuda")):
                result = autotuner.run(base, view, stream=123)
        finally:
            CachingAutotuner.run = original_run

        self.assertEqual(result, "run-result")
        self.assertEqual(base.untyped_storage().nbytes(), 0)

    def test_emulate_precision_casts_compile_spec(self):
        options = CudaBackend.get_aoti_compile_options(
            [CompileSpec(key="emulate_precision_casts", value=b"OFF")]
        )

        self.assertFalse(options["emulate_precision_casts"])

    def test_invalid_emulate_precision_casts_compile_spec(self):
        with self.assertRaisesRegex(ValueError, "Invalid emulate_precision_casts"):
            CudaBackend.get_aoti_compile_options(
                [CompileSpec(key="emulate_precision_casts", value=b"MAYBE")]
            )

    def test_low_memory_mode_offloads_weights_during_autotune(self):
        key = f"aot_inductor.{_AUTOTUNE_OFFLOAD}"
        default = CudaBackend.get_aoti_compile_options([])
        self.assertNotIn(key, default)
        self.assertEqual(
            CudaBackend.get_aoti_compile_options(
                [CompileSpec(key="low_memory_mode", value=b"OFF")]
            ),
            default,
        )
        low_memory = CudaBackend.get_aoti_compile_options([_LOW_MEMORY_ON])
        # The offload is the only compile option low-memory mode changes.
        expected = dict(default, **{key: 0.0}) if _TORCH_CAN_OFFLOAD else default
        self.assertEqual(low_memory, expected)

    def test_linux_x86_host_code_targets_a_portable_cpu(self):
        march = torch._inductor.config.cpp
        with mock.patch("os.uname") as uname, mock.patch.object(march, "march", None):
            uname.return_value.machine = "x86_64"
            options = CudaBackend.get_aoti_compile_options([])
            self.assertEqual(options["cpp.march"], "x86-64-v3")
            with mock.patch.object(march, "march", "znver4"):
                self.assertNotIn("cpp.march", CudaBackend.get_aoti_compile_options([]))
            uname.return_value.machine = "aarch64"
            self.assertNotIn("cpp.march", CudaBackend.get_aoti_compile_options([]))

    def test_max_autotune_compile_spec(self):
        options = CudaBackend.get_aoti_compile_options(
            [CompileSpec(key="max_autotune", value=b"OFF")]
        )

        self.assertFalse(options["max_autotune"])

    def test_invalid_max_autotune_compile_spec(self):
        with self.assertRaisesRegex(ValueError, "Invalid max_autotune"):
            CudaBackend.get_aoti_compile_options(
                [CompileSpec(key="max_autotune", value=b"MAYBE")]
            )

    def test_autotune_at_compile_time_compile_spec(self):
        options = CudaBackend.get_aoti_compile_options(
            [CompileSpec(key="autotune_at_compile_time", value=b"OFF")]
        )

        self.assertFalse(options["triton.autotune_at_compile_time"])

    def test_move_and_compile_agree_on_autotune_at_compile_time(self):
        on = CompileSpec(key="autotune_at_compile_time", value=b"ON")
        off = CompileSpec(key="autotune_at_compile_time", value=b"OFF")
        for specs in ([], [on], [off], [on, off], [off, on]):
            with self.subTest(specs=specs):
                options = CudaBackend.get_aoti_compile_options(specs)
                self.assertEqual(
                    options["triton.autotune_at_compile_time"],
                    CudaBackend._autotunes_at_compile_time(specs),
                )

    def test_invalid_autotune_at_compile_time_compile_spec(self):
        maybe = CompileSpec(key="autotune_at_compile_time", value=b"MAYBE")
        on = CompileSpec(key="autotune_at_compile_time", value=b"ON")
        for specs in ([maybe], [maybe, on]):
            with self.subTest(specs=specs):
                with self.assertRaisesRegex(
                    ValueError, "Invalid autotune_at_compile_time"
                ):
                    CudaBackend.get_aoti_compile_options(specs)

    def test_low_memory_mode_rejects_share_weights_off_or_invalid(self):
        self.assertTrue(
            CudaBackend._shares_weights([_LOW_MEMORY_ON, _SHARE_WEIGHTS_ON])
        )
        off = CompileSpec(key="share_weights", value=b"OFF")
        with self.assertRaisesRegex(ValueError, "share_weights=OFF"):
            CudaBackend._shares_weights([_LOW_MEMORY_ON, off])
        invalid = CompileSpec(key="share_weights", value=b"YES")
        with self.assertRaisesRegex(ValueError, "Invalid share_weights"):
            CudaBackend._shares_weights([_LOW_MEMORY_ON, invalid])

    def test_target_smem_context_is_applied(self):
        with patch(
            "executorch.backends.cuda.cuda_backend.target_smem_context",
            return_value=contextlib.nullcontext(),
        ) as target_smem_context:
            with CudaBackend.get_extra_aoti_compile_context_manager([]):
                pass

        target_smem_context.assert_called_once_with()

    def test_target_smem_context_only_patches_exact_triton_limit(self):
        from executorch.backends.cuda.target_smem import target_smem_context
        from torch._inductor.template_heuristics.triton import BaseConfigHeuristic
        from triton.compiler import compiler as triton_compiler

        original_checker = BaseConfigHeuristic._get_exceeding_shared_memory_checker
        with mock.patch.dict(os.environ, {"ET_CUDA_TARGET_SMEM_BYTES": "4096"}):
            with mock.patch.object(
                triton_compiler, "max_shared_mem", return_value=8192
            ) as local_max_shared_mem:
                with target_smem_context():
                    self.assertIs(
                        BaseConfigHeuristic._get_exceeding_shared_memory_checker,
                        original_checker,
                    )
                    self.assertEqual(triton_compiler.max_shared_mem(0), 4096)

                self.assertIs(triton_compiler.max_shared_mem, local_max_shared_mem)

    def test_triton_templates_allowed_on_small_gpus_during_compile(self):
        from torch._inductor import utils as inductor_utils
        from torch._inductor.ir import FixedLayout

        layout = FixedLayout(torch.device("cuda", 0), torch.float32, [64, 64])
        with mock.patch.object(
            inductor_utils, "is_big_gpu", return_value=False
        ) as is_big_gpu, mock.patch.object(torch.version, "hip", None):
            self.assertFalse(
                inductor_utils._use_template_for_gpu(layout, [torch.float32])
            )
            with CudaBackend.get_extra_aoti_compile_context_manager([]):
                self.assertTrue(
                    inductor_utils._use_template_for_gpu(layout, [torch.float32])
                )
            self.assertIs(inductor_utils.is_big_gpu, is_big_gpu)

    def test_grouped_mm_triton_template_allowed_from_sm80_during_compile(self):
        from torch._inductor.kernel import mm_grouped

        original = mm_grouped.has_grouped_mm_triton_support
        with mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(8, 0)
        ), mock.patch.object(
            torch.version, "hip", None
        ):
            self.assertFalse(mm_grouped.has_grouped_mm_triton_support())
            with CudaBackend.get_extra_aoti_compile_context_manager([]):
                self.assertTrue(mm_grouped.has_grouped_mm_triton_support())
            self.assertIs(mm_grouped.has_grouped_mm_triton_support, original)

    def test_grouped_mm_triton_template_stays_refused_below_sm80(self):
        from torch._inductor.kernel import mm_grouped

        with mock.patch.object(
            torch.cuda, "is_available", return_value=True
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(7, 5)
        ), mock.patch.object(
            torch.version, "hip", None
        ):
            with CudaBackend.get_extra_aoti_compile_context_manager([]):
                self.assertFalse(mm_grouped.has_grouped_mm_triton_support())

    def test_small_gpu_override_is_skipped_on_rocm(self):
        from torch._inductor import utils as inductor_utils

        with mock.patch.object(
            inductor_utils, "is_big_gpu", return_value=False
        ) as is_big_gpu, mock.patch.object(torch.version, "hip", "6.4.0"):
            with CudaBackend.get_extra_aoti_compile_context_manager([]):
                self.assertIs(inductor_utils.is_big_gpu, is_big_gpu)

    def test_small_gpu_override_is_restored_when_a_compile_fails(self):
        from executorch.backends.cuda.cuda_backend import (
            _allow_triton_templates_on_small_gpus,
        )
        from torch._inductor import utils as inductor_utils

        with mock.patch.object(
            inductor_utils, "is_big_gpu", return_value=False
        ) as is_big_gpu:
            with self.assertRaises(RuntimeError):
                with _allow_triton_templates_on_small_gpus():
                    raise RuntimeError("compile failed")
            self.assertIs(inductor_utils.is_big_gpu, is_big_gpu)
            with _allow_triton_templates_on_small_gpus():
                held = inductor_utils.is_big_gpu
            self.assertFalse(held(0))

    def test_small_gpu_override_survives_a_nested_compile(self):
        from executorch.backends.cuda.cuda_backend import (
            _allow_triton_templates_on_small_gpus,
        )
        from torch._inductor import utils as inductor_utils

        with mock.patch.object(
            inductor_utils, "is_big_gpu", return_value=False
        ) as is_big_gpu:
            with _allow_triton_templates_on_small_gpus():
                with _allow_triton_templates_on_small_gpus():
                    pass
                self.assertTrue(inductor_utils.is_big_gpu(0))
            self.assertIs(inductor_utils.is_big_gpu, is_big_gpu)

    def test_small_gpu_override_answers_only_its_own_thread(self):
        from executorch.backends.cuda.cuda_backend import (
            _allow_triton_templates_on_small_gpus,
        )
        from torch._inductor import utils as inductor_utils

        seen = {}
        with mock.patch.object(inductor_utils, "is_big_gpu", return_value=False):
            with _allow_triton_templates_on_small_gpus():
                other = threading.Thread(
                    target=lambda: seen.update(other=inductor_utils.is_big_gpu(0))
                )
                other.start()
                other.join(timeout=10)
                seen["inside"] = inductor_utils.is_big_gpu(0)
        self.assertEqual({"inside": True, "other": False}, seen)

    def test_triton_libdevice_is_chosen_before_any_kernel_compiles(self):
        """Inductor points Triton at the CUDA toolkit's libdevice on its first
        compile when it emulates precision casts. The backend's compile context
        makes that choice up front, so a kernel compiled before an Inductor
        compile has the same Triton cache key as one compiled after it."""
        import triton
        import triton.language as tl
        from torch._inductor.runtime import compile_tasks
        from triton import knobs

        saved = (knobs.nvidia.libdevice_path, os.environ.get("TRITON_LIBDEVICE_PATH"))

        def reset(path, env):
            knobs.nvidia.libdevice_path = path
            if env is None:
                os.environ.pop("TRITON_LIBDEVICE_PATH", None)
            else:
                os.environ["TRITON_LIBDEVICE_PATH"] = env

        self.addCleanup(reset, *saved)
        reset(None, None)
        compile_tasks._set_triton_libdevice_path_impl()
        toolkit = knobs.nvidia.libdevice_path
        if toolkit is None:
            self.skipTest("no CUDA toolkit libdevice for Inductor to choose")
        reset(None, None)

        def add_one(x_ptr, BLOCK: tl.constexpr):
            offsets = tl.arange(0, BLOCK)
            tl.store(x_ptr + offsets, tl.load(x_ptr + offsets) + 1)

        x = torch.zeros(16, device="cuda")

        def cache_key():
            # A new JIT function each time: one already compiled answers from
            # its in-memory cache, which does not see the libdevice.
            return triton.jit(add_one).warmup(x, BLOCK=16, grid=(1,)).hash

        with CudaBackend.get_extra_aoti_compile_context_manager([]):
            self.assertEqual(knobs.nvidia.libdevice_path, toolkit)
            before = cache_key()
            torch._dynamo.reset()
            with torch._inductor.config.patch(
                emulate_precision_casts=True, force_disable_caches=True
            ):
                torch.compile(lambda t: t.sin() + 1, fullgraph=True)(x)
            after = cache_key()
        self.assertEqual(knobs.nvidia.libdevice_path, toolkit)
        self.assertEqual(before, after)

    def test_small_gpu_override_survives_a_thread_that_leaves_first(self):
        from executorch.backends.cuda.cuda_backend import (
            _allow_triton_templates_on_small_gpus,
        )
        from torch._inductor import utils as inductor_utils

        entered, leave = threading.Event(), threading.Event()

        def overlap():
            with _allow_triton_templates_on_small_gpus():
                entered.set()
                leave.wait(timeout=10)

        with mock.patch.object(
            inductor_utils, "is_big_gpu", return_value=False
        ) as is_big_gpu:
            other = threading.Thread(target=overlap)
            other.start()
            entered.wait(timeout=10)
            with _allow_triton_templates_on_small_gpus():
                leave.set()
                other.join(timeout=10)
                self.assertTrue(inductor_utils.is_big_gpu(0))
            self.assertIs(inductor_utils.is_big_gpu, is_big_gpu)

    def test_conv_choices_the_cpp_wrapper_cannot_call_are_dropped(self):
        from executorch.backends.cuda.cuda_backend import (
            _offer_only_cpp_callable_conv_choices,
        )
        from torch._inductor.kernel import conv
        from torch._inductor.select_algorithm import ExternKernelCaller
        from torch._inductor.virtualized import V

        def extern(cpp_kernel_name, use_fallback_kernel=False):
            caller = mock.create_autospec(ExternKernelCaller, instance=True)
            caller.choice = mock.Mock(
                cpp_kernel_name=cpp_kernel_name,
                use_fallback_kernel=use_fallback_kernel,
            )
            return caller

        python_only = extern(None)
        aten = extern("at::convolution")
        fallback = extern(None, use_fallback_kernel=True)
        template = mock.Mock()
        choices = [python_only, aten, fallback, template]
        for cpp_wrapper, expected in (
            (True, [aten, fallback, template]),
            (False, choices),
        ):
            with self.subTest(cpp_wrapper=cpp_wrapper), mock.patch.object(
                conv, "autotune_select_algorithm"
            ) as select:
                graph = mock.Mock(cpp_wrapper=cpp_wrapper)
                with V.set_graph_handler(
                    graph
                ), _offer_only_cpp_callable_conv_choices():
                    conv.autotune_select_algorithm("convolution", choices, [], None)
                select.assert_called_once_with("convolution", expected, [], None)
                self.assertIs(conv.autotune_select_algorithm, select)

    def test_cuda_include_ptx_compile_spec(self):
        with mock.patch.object(
            CudaBackend, "_setup_cuda_environment_for_fatbin", return_value=True
        ):
            options = CudaBackend.get_aoti_compile_options(
                [CompileSpec(key="cuda_include_ptx", value=b"ON")]
            )

        self.assertTrue(options["aot_inductor.emit_multi_arch_kernel"])

    def test_cuda_include_ptx_off_disables_multi_arch_kernel(self):
        with mock.patch.object(
            CudaBackend, "_setup_cuda_environment_for_fatbin"
        ) as setup_fatbin:
            options = CudaBackend.get_aoti_compile_options(
                [CompileSpec(key="cuda_include_ptx", value=b"OFF")]
            )

        setup_fatbin.assert_not_called()
        self.assertFalse(options["aot_inductor.emit_multi_arch_kernel"])

    def test_invalid_cuda_include_ptx_compile_spec(self):
        with self.assertRaisesRegex(ValueError, "Invalid cuda_include_ptx"):
            CudaBackend.get_aoti_compile_options(
                [CompileSpec(key="cuda_include_ptx", value=b"MAYBE")]
            )

    def test_invalid_data_name_compile_spec(self):
        for name in (
            "",
            "..",
            ".hidden",
            "../outside",
            "a/b",
            "a\\b",
            "a/../../outside",
            "C:model",
            "model?",
            "nul",
            "COM1.txt",
            "a" * 201,
            # Non-ASCII letters that IGNORECASE alone would let through.
            "\u212a" * 200,
            "\u017fizes",
            "\u0130d",
            "\u0131d",
            "-enc",
            # One writer turns "encoder.ptd" into the same file as "encoder".
            # The check ignores case, like the rest of the pattern.
            "encoder.ptd",
            "encoder.PTD",
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "Invalid data name"):
                    CudaBackend.generate_data_name_compile_spec(name)
                with self.assertRaisesRegex(ValueError, "Invalid data name"):
                    CudaBackend.data_name_from_compile_specs(
                        [CompileSpec(key="data_name", value=name.encode())]
                    )
        # A backend that keeps its data in the .pte refuses a name, also one
        # built by hand.
        with patch.object(CudaBackend, "save_data_externally", return_value=False):
            with self.assertRaisesRegex(ValueError, "takes no data name"):
                CudaBackend.generate_data_name_compile_spec("encoder")
            with self.assertRaisesRegex(ValueError, "takes no data name"):
                CudaBackend.data_name_from_compile_specs(
                    [CompileSpec(key="data_name", value=b"encoder")]
                )
        # The shared preprocess, which Metal uses, refuses it before compiling.
        with self.assertRaisesRegex(ValueError, "takes no data name"):
            AotiBackend.preprocess(
                None, [CompileSpec(key="data_name", value=b"encoder")]
            )

    def test_valid_data_name_compile_spec(self):
        self.assertEqual(CudaBackend.data_name_from_compile_specs([]), "aoti_cuda_blob")
        for name in ("encoder", "model_sm80", "v1.2-final", "a" * 200, "x.ptd.bak"):
            with self.subTest(name=name):
                spec = CudaBackend.generate_data_name_compile_spec(name)
                self.assertEqual(CudaBackend.data_name_from_compile_specs([spec]), name)

    def test_methods_of_one_program_must_share_a_data_name(self):
        def specs(name):
            return [[CudaBackend.generate_data_name_compile_spec(name)]]

        with self.assertRaisesRegex(ValueError, "same data name"):
            CudaBackend.preprocess_multimethod(
                {"forward": [None], "second": [None]},
                {"forward": specs("first"), "second": specs("second")},
            )


class TestCudaExport(unittest.TestCase):
    """Test CUDA export functionality for various operations using to_edge_transform_and_lower."""

    def setUp(self):
        """Set up test environment."""
        # Skip tests if CUDA is not available
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

    def test_rehydrated_storage_is_synchronized_before_release(self):
        from executorch.backends.cuda.cuda_backend import _rehydrate_emptied_tensors

        tensor = torch.empty(16, device="cuda")
        tensor.untyped_storage().resize_(0)

        with mock.patch.object(
            torch.cuda, "synchronize", wraps=torch.cuda.synchronize
        ) as synchronize:
            with _rehydrate_emptied_tensors([tensor]):
                tensor.zero_()

        synchronize.assert_called_once_with(tensor.device)
        self.assertEqual(tensor.untyped_storage().nbytes(), 0)

    def _export_to_cuda_with_lower(
        self,
        module: torch.nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        compile_specs: list[CompileSpec] | None = None,
        strict: bool = True,
    ) -> None:
        """Helper method to export a module to CUDA backend using to_edge_transform_and_lower.

        Args:
            module: The torch.nn.Module to export
            inputs: The example inputs for the module
            compile_specs: Optional list of compile specs. If not provided, defaults to
                          the method name compile spec for "forward", with the
                          static routing
            strict: Whether to export in strict mode
        """
        # Export the model
        exported_program = export(module, inputs, strict=strict)

        # Create partitioner with compile specs
        if compile_specs is None:
            compile_specs = static_routing_compile_specs()

        partitioner = CudaPartitioner(compile_specs)

        # Use to_edge_transform_and_lower for complete pipeline
        edge_program_manager = to_edge_transform_and_lower(
            exported_program,
            partitioner=[partitioner],
            compile_config=EdgeCompileConfig(
                _check_ir_validity=False,
            ),
        )

        # Verify that the pipeline succeeded
        self.assertIsNotNone(edge_program_manager)
        self.assertTrue(hasattr(edge_program_manager, "exported_program"))

        # Verify that the final exported program contains delegated calls
        exported_program = edge_program_manager.exported_program()
        has_delegate_call = False
        for node in exported_program.graph.nodes:
            if node.op == "call_function" and "executorch_call_delegate" in str(
                node.target
            ):
                has_delegate_call = True
                break

        self.assertTrue(
            has_delegate_call, "No delegate calls found in final exported program"
        )

        return edge_program_manager

    def test_simple_add(self):
        """Test CUDA export for simple element-wise addition."""

        class AddModule(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return x + y

        module = AddModule()
        module.eval()
        inputs = (torch.randn(3, 4), torch.randn(3, 4))

        # Test export
        edge_program_manager = self._export_to_cuda_with_lower(module, inputs)
        self.assertIsNotNone(edge_program_manager, "Simple add operation export failed")

    def test_grouped_mm_export(self):
        """A grouped GEMM lowers below sm_90, where Inductor offers its
        Triton template only from sm_90 and this backend allows no ATen
        choice (pytorch/executorch#24902)."""

        class GroupedMm(torch.nn.Module):
            def forward(self, x, weight, offs):
                return torch._grouped_mm(x, weight, offs)

        torch.manual_seed(0)
        experts, tokens_per_expert, in_dim, out_dim = 4, 32, 64, 64
        x = torch.randn(
            experts * tokens_per_expert,
            in_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        weight = torch.randn(
            experts, in_dim, out_dim, dtype=torch.bfloat16, device="cuda"
        )
        offs = torch.arange(
            tokens_per_expert,
            (experts + 1) * tokens_per_expert,
            tokens_per_expert,
            dtype=torch.int32,
            device="cuda",
        )
        edge_program_manager = self._export_to_cuda_with_lower(
            GroupedMm(), (x, weight, offs)
        )
        self.assertIsNotNone(edge_program_manager, "Grouped MM operation export failed")

    def test_detach(self):
        """Edge turns detach into detach_copy, which has no CUDA kernel of its own."""

        class DetachModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return (x * 2).detach() + 1

        class DetachedOutputModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                y = x * 2
                return y, y.detach()

        class DetachInCondModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = torch.cond(x.sum() > 0, lambda t: t.sin().detach(), torch.cos, (x,))
                # Without this detach, Edge decomposes the branch's detach.
                return y.detach() + 1

        x = torch.randn(4, 8)
        for module in (DetachModule(), DetachedOutputModule(), DetachInCondModule()):
            with self.subTest(module=type(module).__name__):
                # The default config also verifies the program the backend rewrites.
                edge_program_manager = to_edge_transform_and_lower(
                    export(module, (x,), strict=True),
                    partitioner=[
                        CudaPartitioner(
                            [CudaBackend.generate_method_name_compile_spec("forward")]
                        )
                    ],
                )
                self.assertTrue(
                    any(
                        "executorch_call_delegate" in str(node.target)
                        for node in edge_program_manager.exported_program().graph.nodes
                    )
                )
                edge_program_manager.to_executorch()

    def test_check_tensor_all(self):
        """Test CUDA export of a tensor-wide runtime check."""

        class CheckModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                torch._check_tensor_all(x > -1e9)
                return x * 2

        # A strict export does not keep the check.
        self._export_to_cuda_with_lower(
            CheckModule().eval(), (torch.randn(4, 8),), strict=False
        )

    def test_distribution_argument_check(self):
        """A check that holds for every input must not fail while AOTI autotunes."""

        class GaussianHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mean = torch.nn.Linear(16, 14)
                self.log_std = torch.nn.Linear(16, 14)

            def forward(self, x: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
                std = torch.clamp(torch.exp(self.log_std(x)), 1e-5, 10.0)
                scale_tril = torch.diag_embed(std.sqrt())
                # The check MultivariateNormal makes on scale_tril, as newer
                # PyTorch exports it. With 14 actions, Inductor computes each
                # half in a kernel of its own, so the assert reads bools that
                # autotuning makes up.
                lower = (scale_tril.tril() == scale_tril).flatten(-2).min(-1)[0]
                positive = (scale_tril.diagonal(dim1=-2, dim2=-1) > 0).min(-1)[0]
                torch._assert_async((lower & positive).all(), "invalid scale_tril")
                return self.mean(x) + (scale_tril @ eps[..., None])[..., 0]

        inputs = (torch.randn(1, 16), torch.randn(1, 14))
        self._export_to_cuda_with_lower(GaussianHead().eval(), inputs)

        # The export above fails without the pass only when autotuning trips
        # the assert, so check that the backend runs it.
        self.assertIn(
            RemoveAssertAsyncPass,
            {type(p) for p in CudaBackend.get_custom_passes([])},
        )
        # The pass drops the check and the math that only fed it.
        graph_module = export(GaussianHead().eval(), inputs).graph_module
        RemoveAssertAsyncPass()(graph_module)
        targets = {n.target for n in graph_module.graph.nodes}
        self.assertNotIn(torch.ops.aten._assert_async.msg, targets)
        self.assertNotIn(torch.ops.aten.tril.default, targets)
        self.assertIn(torch.ops.aten.linear.default, targets)

    def test_reshape_copy(self):
        """Torch-TensorRT hands back the views it leaves to PyTorch as _reshape_copy."""

        class ReshapeCopyModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.ops.aten._reshape_copy(x.transpose(0, 1), [-1, 4]) * 2

        self._export_to_cuda_with_lower(ReshapeCopyModule(), (torch.randn(8, 4, 4),))

    def test_varlen_attn(self):
        """varlen_attn calls Flash attention, which the CUDA shims lack."""

        class VarlenAttention(torch.nn.Module):
            def forward(self, q, k, v, cu_seq):
                # Flattening views the output, which needs the op's layout.
                return varlen_attn(q, k, v, cu_seq, cu_seq, 16, 16).flatten(1)

        q, k, v = (
            torch.randn(32, 4, 64, dtype=torch.bfloat16, device="cuda")
            for _ in range(3)
        )
        cu_seq = torch.tensor([0, 16, 32], dtype=torch.int32, device="cuda")
        self._export_to_cuda_with_lower(VarlenAttention(), (q, k, v, cu_seq))

        # Causal masks over query sequences shorter and longer than their key
        # sequences (some queries then see no key, and NaN values outside the
        # key sequences must stay out), grouped-query attention with an empty
        # sequence, and a window in self-attention.
        op = torch.ops.torch_attn._varlen_attn.default
        short = torch.tensor([0, 4, 16], dtype=torch.int32, device="cuda")
        empty = torch.tensor([0, 16, 16, 32], dtype=torch.int32, device="cuda")
        shifted = torch.tensor([2, 6, 16], dtype=torch.int32, device="cuda")
        nan_outside = v.clone()
        nan_outside[:2] = nan_outside[16:] = float("nan")
        big = torch.full_like(q, 1024)
        cases = [
            (q[:16], k, v, short, cu_seq, 12, 16, True, None, [3, -1]),
            (q, k, nan_outside, cu_seq, shifted, 16, 12, True, None, [-1, 0]),
            (q, k[:, :2], v[:, :2], empty, empty, 16, 16, False, 0.5, None, True),
            (q, k, v, cu_seq, cu_seq, 16, 16, False, None, [4, 2]),
            # Equal scores so large that float32 rounds their log-sum-exp.
            (big, big, v, cu_seq, cu_seq, 16, 16),
        ]
        table = CudaBackend.get_decomposition_table()
        for args in cases:
            # On ROCm, varlen_attn runs AOTriton, which lines an explicit window
            # up with the start of each sequence. The decomposition follows
            # Flash attention on CUDA, which lines it up with the end. The two
            # agree when the query and key sequences line up, as in
            # self-attention.
            window = args[9] if len(args) > 9 else None
            if (
                torch.version.hip is not None
                and window is not None
                and not torch.equal(args[3], args[4])
            ):
                continue
            for actual, expected in zip(table[op](*args)[:2], op(*args)[:2]):
                torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
        # Flash attention versions differ on this window, since a query sequence
        # can be longer than max_k + 1.
        with self.assertRaisesRegex(NotImplementedError, "window"):
            table[op](q, k[:16], v[:16], cu_seq, short, 16, 12, False, None, [3, -1])

    def test_conv2d(self):
        """Test CUDA export for 2D convolution."""

        class Conv2dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.conv(x)

        module = Conv2dModule()
        module.eval()
        inputs = (torch.randn(1, 3, 32, 32),)

        # Test export
        edge_program_manager = self._export_to_cuda_with_lower(module, inputs)
        self.assertIsNotNone(edge_program_manager, "Conv2d operation export failed")

    def test_1x1_conv_lowered_as_a_convolution(self):
        """A 1x1 convolution that Inductor lowers as a convolution, as it does
        with layout optimization off in a graph with few convolutions,
        compiles: Inductor's Python-only ``conv1x1_via_mm``, which the C++
        wrapper cannot call, is not among its choices."""
        from torch._inductor.kernel import conv

        offered = []
        original = conv.autotune_select_algorithm

        def record(name, choices, *args, **kwargs):
            offered.extend(c.name for c in choices)
            return original(name, choices, *args, **kwargs)

        module = torch.nn.Conv2d(256, 32, kernel_size=1).eval()
        inputs = (torch.randn(5, 256, 3, 3),)
        with mock.patch.object(
            conv, "autotune_select_algorithm", record
        ), torch._inductor.config.patch(layout_optimization=False):
            self._export_to_cuda_with_lower(module, inputs)
        self.assertTrue(offered)
        self.assertNotIn("conv1x1_via_mm", offered)

    def test_matmul_contiguity_hints_only_for_full_blocks(self):
        """A LayerNorm of channel-first features seen as 147 tokens, fused as
        a prologue into the matmul that follows, runs: the mm template's last
        row block wraps, where its contiguity hint let Triton vectorize the
        prologue's loads across the wrap and fault with a misaligned address.
        Outside the backend's compile the template keeps its hint."""
        from executorch.backends.cuda.cuda_backend import (
            _allow_triton_templates_on_small_gpus,
            _hint_matmul_contiguity_only_for_full_blocks,
        )
        from torch._inductor.utils import run_and_get_code

        def tokens_then_linear(x, w, b, weight):
            t = x.flatten(2).transpose(1, 2)
            t = torch.nn.functional.layer_norm(t, (t.shape[-1],), w, b)
            return t @ weight.t()

        def compiled_code(batch, extent):
            torch._dynamo.reset()
            torch.manual_seed(0)
            args = (
                torch.randn(batch, 256, extent, extent, device="cuda"),
                torch.randn(256, device="cuda"),
                torch.randn(256, device="cuda"),
                torch.randn(768, 256, device="cuda"),
            )
            # Triton-only autotuning, as in the backend's compile, which also
            # keeps the mm templates on GPUs below Inductor's SM floor.
            with torch._inductor.config.patch(
                max_autotune=True,
                max_autotune_gemm_backends="TRITON",
                benchmark_epilogue_fusion=False,
            ), _allow_triton_templates_on_small_gpus():
                out, code = run_and_get_code(
                    torch.compile(tokens_then_linear, fullgraph=True), *args
                )
            torch.cuda.synchronize()
            torch.testing.assert_close(
                out, tokens_then_linear(*args), atol=1e-3, rtol=1e-4
            )
            return "".join(code)

        hint = "(M >= BLOCK_M and K > 1)"
        with _hint_matmul_contiguity_only_for_full_blocks():
            code = compiled_code(3, 7)
        self.assertIn("(M % BLOCK_M == 0 and K > 1)", code)
        self.assertNotIn(hint, code)
        self.assertIn("(N % BLOCK_N == 0 and K > 1)", code)
        self.assertNotIn("(N >= BLOCK_N and K > 1)", code)
        self.assertIn(hint, compiled_code(4, 8))

    def test_linear(self):
        """Test CUDA export for linear layer."""

        class LinearModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(128, 64)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.linear(x)

        module = LinearModule()
        module.eval()
        inputs = (torch.randn(8, 128),)

        # Test export
        edge_program_manager = self._export_to_cuda_with_lower(module, inputs)
        self.assertIsNotNone(edge_program_manager, "Linear operation export failed")

    @unittest.skipUnless(
        _TORCH_CAN_OFFLOAD,
        "This PyTorch cannot move the weights off the GPU during autotuning",
    )
    @unittest.skipIf(
        torch.version.hip is not None,
        "loads through the Python runtime, which the ROCm build does not include",
    )
    def test_low_memory_mode_holds_weights_once(self):
        """Autotuning runs kernels on random stand-ins for the weights. In
        low-memory mode, the real weights leave the GPU meanwhile instead of
        doubling up."""
        module = _ScaleShift().eval()
        x = torch.randn(1 << 24)
        weight_bytes = sum(weight.nbytes for weight in module.weights)
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        program = self._export_to_cuda_with_lower(
            module,
            (x,),
            [
                CudaBackend.generate_method_name_compile_spec("forward"),
                _LOW_MEMORY_ON,
            ],
        ).to_executorch()
        self.assertLess(torch.cuda.max_memory_allocated() - before, 2 * weight_bytes)
        # The weights come back from the file, so the program must still match.
        (output,) = _execute(program, "forward", [x])
        with torch.no_grad():
            expected = module(x)
        torch.testing.assert_close(output.cpu(), expected, atol=1e-4, rtol=1e-4)

    @unittest.skipIf(
        torch.version.hip is not None,
        "loads through the Python runtime, which the ROCm build does not include",
    )
    def test_sharing_leaves_written_gpu_buffers_unchanged(self):
        """With compile-time autotune, the compile shares a GPU buffer the
        graph writes with the caller and does not write it."""

        class Counter(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("count", torch.zeros(4, device="cuda"))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.count.add_(1)
                return self.count * x

        module = Counter()
        x = torch.randn(4, device="cuda")
        program = self._export_to_cuda_with_lower(
            module,
            (x,),
            [
                CudaBackend.generate_method_name_compile_spec("forward"),
                _SHARE_WEIGHTS_ON,
            ],
        ).to_executorch()
        self.assertTrue(torch.equal(module.count.cpu(), torch.zeros(4)))
        (output,) = _execute(program, "forward", [x.cpu()])
        torch.testing.assert_close(output.cpu(), x.cpu())

    @unittest.skipUnless(
        _TORCH_CAN_OFFLOAD,
        "This PyTorch cannot move the weights off the GPU during autotuning",
    )
    @unittest.skipIf(
        torch.version.hip is not None,
        "loads through the Python runtime, which the ROCm build does not include",
    )
    def test_low_memory_gpu_weights_keep_their_values(self):
        """Low-memory mode lets Inductor move the weights to disk while it
        autotunes, so weights on the GPU may come back at new addresses, but
        with the same values."""
        module = _ScaleShift().to("cuda").eval()
        x = torch.randn(1 << 24, device="cuda")
        expected = [weight.detach().cpu() for weight in module.weights]
        weight_bytes = sum(weight.nbytes for weight in module.weights)
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        program = self._export_to_cuda_with_lower(
            module,
            (x,),
            [CudaBackend.generate_method_name_compile_spec("forward"), _LOW_MEMORY_ON],
        ).to_executorch()
        self.assertLess(torch.cuda.max_memory_allocated() - before, 2 * weight_bytes)
        for weight, value in zip(module.weights, expected):
            self.assertTrue(torch.equal(weight.cpu(), value))
        (output,) = _execute(program, "forward", [x.cpu()])
        with torch.no_grad():
            reference = module(x)
        torch.testing.assert_close(output.cpu(), reference.cpu(), atol=1e-4, rtol=1e-4)

    @unittest.skipIf(
        torch.version.hip is not None,
        "loads through the Python runtime, which the ROCm build does not include",
    )
    def test_methods_share_gpu_weights(self):
        """With share_weights, each method is moved and released on its own,
        and no release may free the weights both methods still share with the
        module."""
        module = _ScaleShift().to("cuda").eval()
        x = torch.randn(1 << 24, device="cuda")
        expected = [weight.detach().cpu() for weight in module.weights]
        pointers = [weight.data_ptr() for weight in module.weights]
        weight_bytes = sum(weight.nbytes for weight in module.weights)
        methods = ("forward", "second")
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        program = to_edge_transform_and_lower(
            {name: export(module, (x,), strict=True) for name in methods},
            partitioner={
                name: [
                    CudaPartitioner(
                        [
                            CudaBackend.generate_method_name_compile_spec(name),
                            _SHARE_WEIGHTS_ON,
                        ]
                    )
                ]
                for name in methods
            },
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        ).to_executorch()
        # Every method's copy is made before the first compile, so copying the
        # weights would hold two copies at once.
        self.assertLess(torch.cuda.max_memory_allocated() - before, 2 * weight_bytes)
        self.assertEqual(pointers, [weight.data_ptr() for weight in module.weights])
        for weight, value in zip(module.weights, expected):
            self.assertTrue(torch.equal(weight.cpu(), value))
        with torch.no_grad():
            reference = module(x).cpu()
        for name in methods:
            (output,) = _execute(program, name, [x.cpu()])
            torch.testing.assert_close(output.cpu(), reference, atol=1e-4, rtol=1e-4)

    def test_sharing_frees_weights_moved_from_the_host(self):
        """Release frees the weights the move put on the GPU, also after
        run_decompositions (which conv1d triggers) rebuilds the program."""
        with patch.object(
            CudaBackend,
            "release_moved_tensors",
            wraps=CudaBackend.release_moved_tensors,
        ) as release:
            self._export_to_cuda_with_lower(
                torch.nn.Conv1d(4, 4, 3).eval(),
                (torch.randn(1, 4, 8),),
                [
                    CudaBackend.generate_method_name_compile_spec("forward"),
                    _SHARE_WEIGHTS_ON,
                ],
            )
        ((moved, _),) = [call.args for call in release.call_args_list]
        weights = list(moved.state_dict.values())
        self.assertTrue(weights)
        for weight in weights:
            self.assertTrue(weight.is_cuda)
            self.assertEqual(0, weight.untyped_storage().nbytes())

    def test_resnet_block(self):
        """Test CUDA export for a ResNet-style block."""

        class ResNetBlock(torch.nn.Module):
            def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    bias=False,
                )
                # Use eval mode to avoid batch norm mutations during export
                self.bn1 = torch.nn.BatchNorm2d(out_channels)
                self.relu = torch.nn.ReLU(inplace=True)
                self.conv2 = torch.nn.Conv2d(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False,
                )
                self.bn2 = torch.nn.BatchNorm2d(out_channels)

                # Shortcut connection
                self.shortcut = torch.nn.Sequential()
                if stride != 1 or in_channels != out_channels:
                    self.shortcut = torch.nn.Sequential(
                        torch.nn.Conv2d(
                            in_channels,
                            out_channels,
                            kernel_size=1,
                            stride=stride,
                            bias=False,
                        ),
                        torch.nn.BatchNorm2d(out_channels),
                    )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                identity = self.shortcut(x)

                out = self.conv1(x)
                out = self.bn1(out)
                out = self.relu(out)

                out = self.conv2(out)
                out = self.bn2(out)

                out += identity
                out = self.relu(out)

                return out

        module = ResNetBlock(64, 64)
        # Set module to eval mode to avoid batch norm running statistics mutations
        module.eval()
        inputs = (torch.randn(1, 64, 32, 32),)

        # Test export
        edge_program_manager = self._export_to_cuda_with_lower(module, inputs)
        self.assertIsNotNone(edge_program_manager, "ResNet block export failed")

    def test_multi_operation_module(self):
        """Test CUDA export for a module with multiple operations."""

        class MultiOpModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 32, kernel_size=3, padding=1)
                self.relu = torch.nn.ReLU()
                self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
                self.linear = torch.nn.Linear(32, 10)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.conv(x)
                x = self.relu(x)
                x = self.pool(x)
                x = x.view(x.size(0), -1)
                x = self.linear(x)
                return x

        module = MultiOpModule()
        module.eval()
        inputs = (torch.randn(2, 3, 16, 16),)

        # Test export
        edge_program_manager = self._export_to_cuda_with_lower(module, inputs)
        self.assertIsNotNone(
            edge_program_manager, "Multi-operation module export failed"
        )

    def test_activation_functions(self):
        """Test CUDA export for various activation functions."""

        class ActivationModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Test multiple activation functions
                x1 = torch.relu(x)
                x2 = torch.sigmoid(x)
                x3 = torch.tanh(x)
                return x1 + x2 + x3

        module = ActivationModule()
        module.eval()
        inputs = (torch.randn(4, 8),)

        # Test export
        edge_program_manager = self._export_to_cuda_with_lower(module, inputs)
        self.assertIsNotNone(edge_program_manager, "Activation functions export failed")

    def test_mathematical_operations(self):
        """Test CUDA export for mathematical operations."""

        class MathOpsModule(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                # Test various mathematical operations
                add_result = x + y
                mul_result = x * y
                sub_result = x - y
                div_result = x / (y + 1e-8)  # Add epsilon to avoid division by zero
                return add_result + mul_result + sub_result + div_result

        module = MathOpsModule()
        module.eval()
        inputs = (torch.randn(4, 4), torch.randn(4, 4))

        # Test export
        edge_program_manager = self._export_to_cuda_with_lower(module, inputs)
        self.assertIsNotNone(
            edge_program_manager, "Mathematical operations export failed"
        )

    def test_conv1d(self):
        """Test CUDA export for 1D convolution."""

        class Conv1dModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv1d(3, 16, kernel_size=3, padding=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.conv(x)

        module = Conv1dModule()
        module.eval()
        inputs = (torch.randn(1, 3, 10),)

        # Test export
        edge_program_manager = self._export_to_cuda_with_lower(module, inputs)
        self.assertIsNotNone(edge_program_manager, "Conv1d operation export failed")

    def test_conv_transpose(self):
        """Test CUDA export for transposed convolution."""
        module = torch.nn.ConvTranspose1d(4, 6, kernel_size=4, stride=2, padding=1)
        module.eval()
        inputs = (torch.randn(1, 4, 10),)

        edge_program_manager = self._export_to_cuda_with_lower(module, inputs)
        self.assertIsNotNone(
            edge_program_manager, "ConvTranspose1d operation export failed"
        )

        # Unbatched input, a crop larger than the input, and uneven 2D options.
        cases = [
            (
                torch.ops.aten.conv_transpose1d.default,
                torch.nn.functional.conv_transpose1d,
                (torch.randn(4, 1), torch.randn(4, 3, 1), torch.randn(6)),
                ([10], [4], [9], 2, [1]),
            ),
            (
                torch.ops.aten.conv_transpose2d.input,
                torch.nn.functional.conv_transpose2d,
                (torch.randn(2, 4, 5, 6), torch.randn(4, 3, 3, 2), torch.randn(6)),
                ([3, 2], [2, 0], [1, 1], 2, [2, 1]),
            ),
        ]
        table = CudaBackend.get_decomposition_table()
        for op, reference, tensors, options in cases:
            # ROCm leaves transposed conv2d to Inductor's own template.
            if (
                torch.version.hip is not None
                and op == torch.ops.aten.conv_transpose2d.input
            ):
                continue
            torch.testing.assert_close(
                table[op](*tensors, *options), reference(*tensors, *options)
            )

    def test_sdpa_single_kernel(self):
        """
        Test CUDA export for model containing single SDPA kernel.
        SDPA: Scaled Dot Product Attention
        """

        sdpa = SdpaModule()

        # Test export
        edge_program_manager = self._export_to_cuda_with_lower(
            sdpa.get_eager_model(), sdpa.get_example_inputs()
        )
        self.assertIsNotNone(
            edge_program_manager,
            "SDPA single kernel operation export failed",
        )

    @unittest.skipIf(
        torch.version.hip is not None,
        "loads through the Python runtime, which the ROCm build does not include",
    )
    def test_sdpa_head_sizes(self):
        class Attention(torch.nn.Module):
            def forward(self, *qkv):
                return tuple(
                    torch.nn.functional.scaled_dot_product_attention(*qkv[i : i + 3])
                    for i in range(0, len(qkv), 3)
                )

        # Heads that are not a power of 2 and are above 256 are wider than one
        # tile of the Triton kernel for such heads.
        head_sizes = (96, 192, 256, 512, 288, 320, 384, 640, 768)
        inputs = tuple(
            torch.randn(1, 2, 64, size, dtype=torch.bfloat16)
            for size in head_sizes
            for _ in range(3)
        )
        model = Attention()
        edge = self._export_to_cuda_with_lower(model, inputs)
        from executorch.export.utils import is_fbcode

        if is_fbcode():
            # Running the program is skipped in fbcode.
            return
        from executorch.runtime import Runtime

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pte")
            with open(path, "wb") as f:
                edge.to_executorch().write_to_file(f)
            method = Runtime.get().load_program(path).load_method("forward")
            outputs = method.execute(list(inputs))
        expected = model(*(x.cuda() for x in inputs))
        for size, output, reference in zip(head_sizes, outputs, expected, strict=True):
            with self.subTest(head_size=size):
                torch.testing.assert_close(
                    output.cpu(), reference.cpu(), atol=2e-2, rtol=2e-2
                )

    def test_triton_kernel_mode_off(self):
        """The deprecated OFF mode warns and is treated as ON."""
        on = CudaBackend.get_custom_passes([CompileSpec("triton_kernel_mode", b"ON")])
        with self.assertWarnsRegex(
            FutureWarning, "triton_kernel_mode=OFF is deprecated"
        ):
            off = CudaBackend.get_custom_passes(
                [CompileSpec("triton_kernel_mode", b"OFF")]
            )
        self.assertEqual([type(p) for p in off], [type(p) for p in on])
        self.assertIn(ReplaceEdgeOpWithTritonOpPass, [type(p) for p in off])

    def test_measured_routing_is_on_by_default(self):
        """Without the compile spec, the passes that measure the calls several
        implementations can run follow the replacement pass, before the Helion
        lowering that always runs last; OFF leaves them out."""
        from executorch.backends.cuda.passes.lower_helion import LowerHelionPass
        from executorch.backends.cuda.triton.measured_routing import (
            ApplyChoicesPass,
            MeasureChoicesPass,
        )

        default = [type(p) for p in CudaBackend.get_custom_passes([])]
        off = [
            type(p)
            for p in CudaBackend.get_custom_passes(
                [CompileSpec("measured_routing", b"OFF")]
            )
        ]
        self.assertEqual(
            default[-4:],
            [
                ReplaceEdgeOpWithTritonOpPass,
                MeasureChoicesPass,
                ApplyChoicesPass,
                LowerHelionPass,
            ],
        )
        self.assertEqual(off, default[:-3] + default[-1:])

    def test_missing_scatter_kernel_fails_at_export(self):
        """The scatter fallback writes its kernel call itself, and the check for
        missing kernels still sees it. In deterministic mode Inductor leaves a
        scatter of a scalar to that fallback, and the CUDA shims lack its
        kernel."""

        class ValueScatter(torch.nn.Module):
            def forward(self, counts: torch.Tensor, idx: torch.Tensor):
                return counts.scatter(0, idx, 1.0)

        inputs = (torch.zeros(8), torch.randint(0, 8, (32,)))
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            with self.assertRaises(RuntimeError) as context:
                self._export_to_cuda_with_lower(ValueScatter(), inputs)
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        self.assertIn("aoti_torch_cuda_scatter_value_out", str(context.exception))

    @unittest.skipIf(
        torch.version.hip is not None,
        "ROCm does not build the CUDA-only fallback shims",
    )
    def test_masked_select(self):
        """A direct masked_select call reaches its fallback kernel, unlike a mask
        index, which Inductor reads as index.Tensor."""

        class MaskedSelectModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.masked_select(x, x > 0).sum()

        self._export_to_cuda_with_lower(
            MaskedSelectModule(), (torch.randn(2, 3, device="cuda"),)
        ).to_executorch()

    @unittest.skipIf(
        torch.version.hip is not None,
        "ROCm does not build the CUDA-only fallback shims",
    )
    def test_nonzero(self):
        """A direct nonzero call reaches its fallback kernel, unlike a mask index,
        which Inductor reads as index.Tensor."""

        class NonzeroModule(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nonzero(x > 0).sum()

        self._export_to_cuda_with_lower(
            NonzeroModule(), (torch.randn(2, 3, device="cuda"),)
        ).to_executorch()

    @unittest.skipIf(
        torch.version.hip is not None,
        "loads through the Python runtime, which the ROCm build does not include",
    )
    def test_fused_sdpa(self):
        """Decomposing attention on CUDA, as Torch-TensorRT does, gives fused
        variants that the backend has no kernel for."""

        class Attention(torch.nn.Module):
            def forward(self, q, k, v, mask):
                attention = torch.nn.functional.scaled_dot_product_attention
                # Flash attention with fewer key heads and a custom scale.
                grouped = attention(
                    q,
                    k[:, :2, :16],
                    v[:, :2, :16],
                    is_causal=True,
                    scale=0.2,
                    enable_gqa=True,
                )
                # Efficient attention, with the mask turned into a bias.
                masked = attention(q, k[:, :, :16], v[:, :, :16], attn_mask=mask)
                # Flash attention of one query over many keys, which runs in
                # the Triton decode kernel.
                decode = attention(q[:, :, :1], k, v)
                return grouped, masked, decode

        model = Attention()
        inputs = (
            torch.randn(1, 4, 16, 64, dtype=torch.bfloat16, device="cuda"),
            torch.randn(1, 4, 256, 64, dtype=torch.bfloat16, device="cuda"),
            torch.randn(1, 4, 256, 64, dtype=torch.bfloat16, device="cuda"),
            torch.ones(16, 16, dtype=torch.bool, device="cuda").tril(),
        )
        program = export(model, inputs, strict=True).run_decompositions()
        fused = [
            node
            for node in program.graph.nodes
            if "aten._scaled_dot_product_" in str(node.target)
        ]
        self.assertEqual(len(fused), 3)
        with self.assertLogs(
            "executorch.backends.cuda.triton.replacement_pass", "INFO"
        ) as logs:
            edge = to_edge_transform_and_lower(
                program,
                partitioner=[
                    CudaPartitioner(
                        [CudaBackend.generate_method_name_compile_spec("forward")]
                    )
                ],
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            )
        # The masked call keeps a float bias, which the Triton kernels do not take.
        output = "\n".join(logs.output)
        self.assertIn("Replaced 2 nodes with Triton kernels", output)
        self.assertIn("(split-K decode SDPA (L_kv=", output)
        from executorch.export.utils import is_fbcode

        if is_fbcode():
            # Running the program is skipped in fbcode.
            return
        from executorch.runtime import Runtime

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pte")
            with open(path, "wb") as f:
                edge.to_executorch().write_to_file(f)
            method = Runtime.get().load_program(path).load_method("forward")
            outputs = method.execute([t.cpu() for t in inputs])
        for output, reference in zip(outputs, model(*inputs), strict=True):
            torch.testing.assert_close(output, reference.cpu(), atol=2e-2, rtol=2e-2)

    @unittest.skipIf(
        torch.version.hip is not None,
        "loads through the Python runtime, which the ROCm build does not include",
    )
    def test_same_tensor_returned_twice(self):
        """AOTI gives two outputs one handle when they are the same tensor. With
        CUDA graphs on, three calls run eagerly, the fourth captures a graph and
        the fifth replays it."""

        class Twice(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
                y = x * 2
                return y.detach(), x + 1, y.detach()

        model = Twice()
        edge = self._export_to_cuda_with_lower(model, (torch.randn(4, 8),))
        from executorch.export.utils import is_fbcode

        if is_fbcode():
            # Running the program is skipped in fbcode.
            return
        from executorch.runtime import Runtime

        runtime = Runtime.get()
        option = "enable_cuda_graph_for_method"
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pte")
            with open(path, "wb") as f:
                edge.to_executorch().write_to_file(f)
            runtime.backend_registry.set_option("CudaBackend", {option: "forward"})
            try:
                method = runtime.load_program(path).load_method("forward")
            finally:
                # The option is process wide.
                runtime.backend_registry.set_option("CudaBackend", {option: ""})
            for _ in range(5):
                x = torch.randn(4, 8)
                outputs = method.execute([x])
                for output, expected in zip(outputs, model(x), strict=True):
                    torch.testing.assert_close(output.cpu(), expected)

    @unittest.skipIf(
        torch.version.hip is not None,
        "loads through the Python runtime, which the ROCm build does not include",
    )
    def test_complex_rotary_embedding(self):
        """Inductor generates no code for complex numbers, so the backend
        computes a rotary embedding written with them on real numbers."""
        from executorch.runtime import Runtime

        class ComplexRope(torch.nn.Module):
            def __init__(self, precision):
                super().__init__()
                self.precision = precision
                angles = torch.outer(torch.arange(4.0), torch.rand(12)).to(precision)
                self.register_buffer(
                    "freqs", torch.polar(torch.ones_like(angles), angles)
                )

            def forward(self, x, angles):
                # A grid of positions takes each axis's part of the frequencies.
                rows, cols = self.freqs.split([8, 4], dim=1)
                grid = torch.cat(
                    [
                        rows[:2].view(2, 1, -1).expand(2, 2, -1),
                        cols[:2].view(1, 2, -1).expand(2, 2, -1),
                    ],
                    dim=-1,
                ).view(4, 1, -1)
                spin = torch.polar(angles.abs(), angles)
                pairs = torch.view_as_complex(
                    x.to(self.precision).unflatten(-1, (-1, 2))
                )
                rotated = torch.view_as_real(
                    pairs * grid * spin.unsqueeze(1) * torch.tensor(0.5)
                )
                # A view_as_real can also be an output of the program, and two
                # of one complex tensor become one output in two slots.
                return (
                    rotated.flatten(-2).type_as(x),
                    torch.view_as_real(spin),
                    torch.view_as_real(spin),
                )

        angles = torch.randn(4, 12)
        # Rotary embeddings are often computed in float64, so in complex128.
        for dtype, precision, device in (
            (torch.float32, torch.float32, "cpu"),
            (torch.bfloat16, torch.float32, "cpu"),
            (torch.float32, torch.float64, "cpu"),
            # torch.tensor(0.5) stays on the CPU, so on the GPU the product
            # with it keeps the program complex until the backend moves the
            # program to the GPU and rewrites it.
            (torch.float32, torch.float64, "cuda"),
        ):
            with self.subTest(dtype=dtype, precision=precision, device=device):
                model = ComplexRope(precision).to(device)
                x = torch.randn(4, 3, 24, dtype=dtype)
                inputs = (x.to(device), angles.to(device))
                logs = (
                    self.assertLogs(replace_complex_with_real_pass.logger, "INFO")
                    if device == "cuda"
                    else self.assertNoLogs(
                        replace_complex_with_real_pass.logger, "INFO"
                    )
                )
                with logs:
                    program = self._export_to_cuda_with_lower(
                        model, inputs
                    ).to_executorch()
                with tempfile.TemporaryDirectory() as directory:
                    path = os.path.join(directory, "model.pte")
                    with open(path, "wb") as f:
                        program.write_to_file(f)
                    program.write_tensor_data_to_file(directory)
                    (data,) = [
                        os.path.join(directory, name)
                        for name in os.listdir(directory)
                        if name.endswith(".ptd")
                    ]
                    method = (
                        Runtime.get()
                        .load_program(path, data_path=data)
                        .load_method("forward")
                    )
                    outputs = method.execute([x, angles])
                for output, expected in zip(outputs, model(*inputs), strict=True):
                    torch.testing.assert_close(output.cpu(), expected.cpu())

    @unittest.skipIf(
        torch.version.hip is not None,
        "loads through the Python runtime, which the ROCm build does not include",
    )
    def test_complex_product_with_cpu_tensor_without_dims(self):
        """A program on the GPU can keep tensors with no dims on the CPU, and
        complex products with them still lower."""

        class Scaled(torch.nn.Module):
            def __init__(self, factor):
                super().__init__()
                # Unlike buffers, plain attributes stay on the CPU in .to().
                self.factor = factor

            def forward(self, x):
                pairs = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
                return torch.view_as_real(pairs * self.factor).flatten(-2)

        x = torch.randn(4, 8, device="cuda")
        for factor in (
            torch.tensor(0.5),
            torch.polar(torch.tensor(1.0), torch.tensor(0.3)),
        ):
            with self.subTest(dtype=factor.dtype):
                model = Scaled(factor).to("cuda")
                program = self._export_to_cuda_with_lower(model, (x,)).to_executorch()
                (output,) = _execute(program, "forward", [x.cpu()])
                torch.testing.assert_close(output.cpu(), model(x).cpu())

    def test_device_info_propagated_to_cuda_delegate_outputs(self):
        """
        Verify that, for a CUDA-delegated graph, every memory-planned tensor's
        actual planned memory location matches its device_type tag.

        With device memory planning (the default), the flow is:
        1. CudaPartitioner adds target_device="cuda:0" CompileSpec.
        2. PropagateDevicePass tags delegate IO TensorSpecs as CUDA and inserts
           et_copy._h2d_copy / _d2h_copy ops at the delegate boundary, so the
           method inputs/outputs stay on CPU while the delegate IO is CUDA.
        3. Device-aware memory planning allocates each non-CPU tensor into a CUDA
           buffer, recorded in ExecutionPlan.non_const_buffer_device.
        4. The emitter serializes device info into ExtraTensorInfo.device_type.

        The core check: for each planned tensor, the device of the buffer it is
        allocated into (non_const_buffer_device) must agree with the tensor's
        own device_type. A CUDA-tagged tensor planned into a CPU buffer (or vice
        versa) means planning and device tagging disagree about where the
        tensor's real memory lives.
        """

        class AddModule(torch.nn.Module):
            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return x + y

        module = AddModule()
        module.eval()
        inputs = (torch.randn(2, 3), torch.randn(2, 3))

        # Export to CUDA with full pipeline
        edge_program_manager = self._export_to_cuda_with_lower(module, inputs)
        self.assertIsNotNone(edge_program_manager, "CUDA export failed")

        # Convert to ExecuTorch and access the serialized program. The default
        # config enables device memory planning, so delegate IO is GPU-resident.
        et_prog = edge_program_manager.to_executorch()
        program = et_prog._emitter_output.program

        # Get the execution plan and verify delegate exists
        plan = program.execution_plan[0]
        self.assertGreater(
            len(plan.delegates),
            0,
            "Expected at least one delegate in the execution plan",
        )

        # Build buffer_idx -> device map from the per-buffer device mapping.
        # Buffers without an entry default to CPU.
        buffer_device: dict[int, schema.DeviceType] = {}
        for entry in plan.non_const_buffer_device or []:
            buffer_device[entry.buffer_idx] = entry.device_type

        def tensor_device(t: schema.Tensor) -> schema.DeviceType:
            if t.extra_tensor_info is not None:
                return t.extra_tensor_info.device_type
            return schema.DeviceType.CPU

        # Walk every memory-planned tensor in the graph and assert its declared
        # device_type matches the device of the buffer it lives in.
        cuda_planned = 0
        cpu_planned = 0
        for value in plan.values:
            if not isinstance(value.val, schema.Tensor):
                continue
            tensor = value.val
            # Only memory-planned (non-constant) tensors have allocation_info;
            # their memory_id indexes into the non_const buffers.
            if tensor.allocation_info is None:
                continue

            declared = tensor_device(tensor)
            mem_id = tensor.allocation_info.memory_id
            planned = buffer_device.get(mem_id, schema.DeviceType.CPU)

            self.assertEqual(
                planned,
                declared,
                f"Tensor planned into buffer {mem_id} has device_type="
                f"{declared.name} but the buffer is allocated on "
                f"{planned.name}; planned memory location and device tag "
                f"must agree.",
            )
            if declared == schema.DeviceType.CUDA:
                cuda_planned += 1
            else:
                cpu_planned += 1

        # AddModule has 2 inputs + 1 output. With device memory planning the
        # delegate IO is CUDA-resident (2 h2d copies + 1 delegate output) and
        # the host-side method inputs/outputs stay on CPU (2 inputs + 1 d2h
        # output), giving exactly 3 CUDA- and 3 CPU-resident planned tensors.
        self.assertEqual(
            cuda_planned,
            3,
            f"Expected exactly 3 CUDA-resident planned tensors (2 h2d copies + "
            f"1 delegate output), but found {cuda_planned}.",
        )
        self.assertEqual(
            cpu_planned,
            3,
            f"Expected exactly 3 CPU-resident planned tensors (2 method inputs "
            f"+ 1 d2h output), but found {cpu_planned}.",
        )
