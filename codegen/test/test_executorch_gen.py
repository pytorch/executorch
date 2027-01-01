# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path

import executorch.codegen.tools.gen_oplist as gen_oplist

import yaml
from executorch.codegen.gen import (
    ComputeCodegenUnboxedKernels,
    gen_functions_declarations,
    gen_headers,
    gen_unboxing,
    generate,
    get_manual_registration_function_name,
    parse_yaml_files,
    translate_native_yaml,
)

from executorch.codegen.model import ETKernelIndex, ETKernelKey, ETParsedYaml
from torchgen.gen import get_custom_build_selector, LineLoader
from torchgen.model import (
    BackendIndex,
    BackendMetadata,
    DispatchKey,
    Location,
    NativeFunction,
    OperatorName,
)
from torchgen.selective_build.selector import SelectiveBuilder
from torchgen.utils import FileManager


TEST_YAML = """
- func: add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)
  device_check: NoCheck   # TensorIterator
  structured: True
  structured_inherits: TensorIteratorBase
  ufunc_inner_loop:
    Generic: add (AllAndComplex, BFloat16, Half, ComplexHalf)
    ScalarOnly: add (Bool)
  dispatch:
    SparseCPU: add_out_sparse_cpu
    SparseCUDA: add_out_sparse_cuda
    SparseCsrCPU: add_out_sparse_csr_cpu
    SparseCsrCUDA: add_out_sparse_csr_cuda
    MkldnnCPU: mkldnn_add_out
    MPS: add_out_mps

- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  device_check: NoCheck   # TensorIterator
  structured_delegate: add.out
  variants: function, method
  dispatch:
    SparseCPU, SparseCUDA: add_sparse
    SparseCsrCPU, SparseCsrCUDA: add_sparse_csr
    MkldnnCPU: mkldnn_add
    ZeroTensor: add_zerotensor
    NestedTensorCPU, NestedTensorCUDA: NestedTensor_add_Tensor
  tags: core

- func: mul.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)
  device_check: NoCheck   # TensorIterator
  structured: True
  structured_inherits: TensorIteratorBase
  dispatch:
    CPU, CUDA: mul_out
    MPS: mul_out_mps
    SparseCPU: mul_out_sparse_cpu
    SparseCUDA: mul_out_sparse_cuda
    SparseCsrCPU, SparseCsrCUDA: mul_out_sparse_csr
    MkldnnCPU: mkldnn_mul_out

- func: mul.Tensor(Tensor self, Tensor other) -> Tensor
  device_check: NoCheck   # TensorIterator
  structured_delegate: mul.out
  variants: function, method
  dispatch:
    SparseCPU, SparseCUDA: mul_sparse
    SparseCsrCPU, SparseCsrCUDA: mul_sparse_csr
    MkldnnCPU: mkldnn_mul
    ZeroTensor: mul_zerotensor
    NestedTensorCPU, NestedTensorCUDA: NestedTensor_mul_Tensor
  tags: core

"""


TEST_KERNEL_YAML = """
- func: add.out(Tensor self, Tensor other, *, Scalar alpha=1, Tensor(a!) out) -> Tensor(a!)
  device_check: NoCheck   # TensorIterator
  structured: True
  structured_inherits: TensorIteratorBase
  ufunc_inner_loop:
    Generic: add (AllAndComplex, BFloat16, Half, ComplexHalf)
    ScalarOnly: add (Bool)
  type_alias:
    T0: [Float, Double]
    T1: [Double, Int]
  dim_order_alias:
    D0: [0, 1, 2, 3]
    D1: [0, 3, 2, 1]
  kernels:
    - arg_meta: null
      kernel_name: default_impl
    - arg_meta:
        self: [T0, D0]
        other: [T1, D0]
        out: [T0, D0]
      kernel_name: test_impl
    - arg_meta:
        self: [T1, D0]
        other: [T1, D1]
        out: [T0, D1]
      kernel_name: test_impl_2

- func: add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  device_check: NoCheck   # TensorIterator
  structured_delegate: add.out
  variants: function, method
  tags: core

- func: mul.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)
  device_check: NoCheck   # TensorIterator
  structured: True
  structured_inherits: TensorIteratorBase
  type_alias:
    T0: [Float]
    T1: [Double]
  dim_order_alias:
    D0: [0, 1, 2, 3]
  kernels:
    - arg_meta: null
      kernel_name: default_impl
    - arg_meta:
        self: [T0, D0]
        other: [T1, D0]
        out: [T0, D0]
      kernel_name: test_impl

- func: mul.Tensor(Tensor self, Tensor other) -> Tensor
  device_check: NoCheck   # TensorIterator
  structured_delegate: mul.out
  variants: function, method
  tags: core

"""


class TestParseNativeYaml(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()

        self.aten_yaml_path = os.path.join(self.temp_dir, "test_native_functions.yaml")
        with open(self.aten_yaml_path, "w") as f:
            f.write(TEST_YAML)
        self.ops_yaml_path = os.path.join(self.temp_dir, "test.yaml")
        self.tags_yaml_path = os.path.join(self.temp_dir, "tags.yaml")
        with open(self.tags_yaml_path, "w") as f:
            f.write(
                """
- tag: core
  desc: test
            """
            )
        with open(self.ops_yaml_path, "w") as f:
            f.write(
                """
- op: add.out
  device_check: NoCheck   # TensorIterator
  dispatch:
    CPU: torch::executor::add_out_kernel

- op: mul.out
  device_check: NoCheck   # TensorIterator
  dispatch:
    CPU: torch::executor::mul_out_kernel
                """
            )

    def test_translate_native_yaml_writes_correct_data(self) -> None:
        out_yaml_path = os.path.join(self.temp_dir, "out.yaml")
        with open(out_yaml_path, "w") as out_file:
            translate_native_yaml(
                tags_yaml_path=self.tags_yaml_path,
                aten_yaml_path=self.aten_yaml_path,
                native_yaml_path=self.ops_yaml_path,
                use_aten_lib=False,
                out_file=out_file,
            )
        with open(out_yaml_path) as out_file:
            es = yaml.load(out_file, Loader=LineLoader)
        self.assertTrue(all("func" in e for e in es))
        self.assertTrue(all(e.get("variants") == "function" for e in es))

        # Check that kernel fields aren't introduced in yaml
        for e in es:
            self.assertFalse({"kernels", "type_alias", "dim_order_alias"} < e.keys())

    def test_parse_yaml_files(self) -> None:
        custom_ops_yaml_path = None
        selector = SelectiveBuilder.get_nop_selector()
        use_aten_lib = False

        parsed_yaml, custom_ops_parsed_yaml = parse_yaml_files(
            aten_yaml_path=self.aten_yaml_path,
            tags_yaml_path=self.tags_yaml_path,
            native_yaml_path=self.ops_yaml_path,
            custom_ops_yaml_path=custom_ops_yaml_path,
            selector=selector,
            use_aten_lib=use_aten_lib,
        )

        # Just the default kernel entry
        expected_kernel_entry = {"add.out": 1, "mul.out": 1}
        self.assertTrue(len(parsed_yaml.native_functions) == len(expected_kernel_entry))

        op_entries = parsed_yaml.kernel_index.index
        for op_name, kernel_mapping in op_entries.items():
            self.assertTrue(
                len(kernel_mapping) == expected_kernel_entry.pop(str(op_name))
            )

        self.assertTrue(len(expected_kernel_entry) == 0)

    def _generate_add_registration(
        self, tags_path: str | None = None, aten_yaml_path: str | None = None
    ) -> str:
        os.mkdir(os.path.join(self.temp_dir, "templates"))
        with open(
            os.path.join(
                self.temp_dir, "templates", "RegisterCodegenUnboxedKernels.cpp"
            ),
            "w",
        ) as f:
            f.write("${unboxed_kernels}\n")
        selection_yaml_path = os.path.join(self.temp_dir, "selected_operators.yaml")
        with open(selection_yaml_path, "w") as f:
            f.write(
                """
et_kernel_metadata:
  aten::add.out:
  - default
operators:
  aten::add.out:
    include_all_overloads: false
    is_root_operator: true
    is_used_for_training: true
                """
            )
        install_dir = os.path.join(self.temp_dir, "out")

        generate(
            source_path=self.temp_dir,
            install_dir=install_dir,
            functions_yaml_path=self.ops_yaml_path,
            op_selection_yaml_path=selection_yaml_path,
            outputs=["sources"],
            tags_path=tags_path,
            aten_yaml_path=aten_yaml_path,
        )

        with open(
            os.path.join(install_dir, "RegisterCodegenUnboxedKernelsEverything.cpp")
        ) as f:
            return f.read()

    def test_generate_registers_only_selected_ops(self) -> None:
        registration = self._generate_add_registration(
            tags_path=self.tags_yaml_path, aten_yaml_path=self.aten_yaml_path
        )
        self.assertIn("add_out_kernel", registration)
        self.assertNotIn("mul_out_kernel", registration)

    def test_generate_named_manual_registration(self) -> None:
        install_dir = Path(self.temp_dir) / "out"
        generate(
            source_path=str(Path(__file__).parents[1]),
            install_dir=str(install_dir),
            functions_yaml_path=self.ops_yaml_path,
            tags_path=self.tags_yaml_path,
            aten_yaml_path=self.aten_yaml_path,
            manual_registration=True,
            manual_registration_lib_name="my_ops",
        )

        for filename in ("RegisterKernels.h", "RegisterKernelsEverything.cpp"):
            with self.subTest(filename=filename):
                registration = (install_dir / filename).read_text()
                self.assertIn("Error register_my_ops_kernels()", registration)
                self.assertNotIn("register_all_kernels", registration)

    def test_generate_defaults_to_torchgen_packaged_yaml(self) -> None:
        registration = self._generate_add_registration()
        self.assertIn("add_out_kernel", registration)
        self.assertNotIn("mul_out_kernel", registration)

    def tearDown(self) -> None:
        import shutil

        try:
            shutil.rmtree(self.temp_dir)
        except OSError:
            pass


class TestParseKernelYamlFiles(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()

        self.aten_kernel_yaml_path = os.path.join(
            self.temp_dir, "test_kernel_native_functions.yaml"
        )
        with open(self.aten_kernel_yaml_path, "w") as f:
            f.write(TEST_KERNEL_YAML)
        self.ops_yaml_path = os.path.join(self.temp_dir, "test.yaml")
        self.tags_yaml_path = os.path.join(self.temp_dir, "tags.yaml")
        with open(self.tags_yaml_path, "w") as f:
            f.write(
                """
- tag: core
  desc: test
            """
            )
        with open(self.ops_yaml_path, "w") as f:
            f.write(
                """
- op: add.out
  device_check: NoCheck   # TensorIterator
  dispatch:
    CPU: torch::executor::add_out_kernel

- op: mul.out
  device_check: NoCheck   # TensorIterator
  dispatch:
    CPU: torch::executor::mul_out_kernel
                """
            )

    def test_translate_kernel_native_yaml_writes_correct_data(self) -> None:
        out_yaml_path = os.path.join(self.temp_dir, "out2.yaml")
        with open(out_yaml_path, "w") as out_file:
            translate_native_yaml(
                tags_yaml_path=self.tags_yaml_path,
                aten_yaml_path=self.aten_kernel_yaml_path,
                native_yaml_path=self.ops_yaml_path,
                use_aten_lib=False,
                out_file=out_file,
            )
        with open(out_yaml_path) as out_file:
            es = yaml.load(out_file, Loader=LineLoader)
        self.assertTrue(all("func" in e for e in es))
        self.assertTrue(all(e.get("variants") == "function" for e in es))

        # Check persistence of kernel fields in yaml
        for e in es:
            self.assertTrue({"kernels", "type_alias", "dim_order_alias"} < e.keys())

    def test_parse_yaml_files(self) -> None:
        custom_ops_yaml_path = None
        selector = SelectiveBuilder.get_nop_selector()
        use_aten_lib = False

        parsed_yaml, custom_ops_parsed_yaml = parse_yaml_files(
            aten_yaml_path=self.aten_kernel_yaml_path,
            tags_yaml_path=self.tags_yaml_path,
            native_yaml_path=self.ops_yaml_path,
            custom_ops_yaml_path=custom_ops_yaml_path,
            selector=selector,
            use_aten_lib=use_aten_lib,
        )

        expected_kernel_entry = {"add.out": 9, "mul.out": 2}
        self.assertTrue(len(parsed_yaml.native_functions) == len(expected_kernel_entry))

        op_entries = parsed_yaml.kernel_index.index
        for op_name, kernel_mapping in op_entries.items():
            self.assertTrue(
                len(kernel_mapping) == expected_kernel_entry.pop(str(op_name))
            )

        self.assertTrue(len(expected_kernel_entry) == 0)

    def tearDown(self) -> None:
        import shutil

        try:
            shutil.rmtree(self.temp_dir)
        except OSError:
            pass


class TestManualRegistrationFunctionName(unittest.TestCase):
    def test_invalid_names_fail_at_cli(self) -> None:
        root = Path(__file__).resolve().parents[2]
        for name in ("", "all", "foo-bar", "1foo"):
            for manual_registration in (False, True):
                with self.subTest(name=name, manual_registration=manual_registration):
                    command = [
                        sys.executable,
                        "-m",
                        "executorch.codegen.gen",
                        "--tags-path=unused.yaml",
                        f"--manual-registration-lib-name={name}",
                    ]
                    if manual_registration:
                        command.append("--manual-registration")
                    result = subprocess.run(
                        command,
                        cwd=root.parent,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    expected = (
                        "requires --manual-registration"
                        if not manual_registration
                        else (
                            "is reserved"
                            if name == "all"
                            else "must be a valid C++ identifier"
                        )
                    )
                    self.assertIn(expected, result.stderr)
                    self.assertNotIn("unrecognized arguments", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)

    def test_empty_name_is_not_omission(self) -> None:
        for manual_registration in (False, True):
            with self.subTest(manual_registration=manual_registration):
                with self.assertRaises(ValueError):
                    get_manual_registration_function_name(
                        manual_registration=manual_registration,
                        manual_registration_lib_name="",
                    )

    def test_reserved_name_does_not_collide_with_default(self) -> None:
        with self.assertRaisesRegex(ValueError, "reserved"):
            get_manual_registration_function_name(
                manual_registration=True,
                manual_registration_lib_name="all",
            )

    def test_default_function_name(self) -> None:
        self.assertEqual(
            get_manual_registration_function_name(
                manual_registration=True,
                manual_registration_lib_name=None,
            ),
            "register_all_kernels",
        )

    def test_named_function_name(self) -> None:
        self.assertEqual(
            get_manual_registration_function_name(
                manual_registration=True,
                manual_registration_lib_name="portable_ops_lib",
            ),
            "register_portable_ops_lib_kernels",
        )

    def test_named_function_rejects_invalid_library_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "valid C\\+\\+ identifier"):
            get_manual_registration_function_name(
                manual_registration=True,
                manual_registration_lib_name="portable-ops.lib::debug",
            )

    def test_named_function_requires_manual_registration(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "--manual-registration-lib-name requires"
        ):
            get_manual_registration_function_name(
                manual_registration=False,
                manual_registration_lib_name="portable_ops_lib",
            )

    def test_named_function_rejects_leading_digit(self) -> None:
        with self.assertRaisesRegex(ValueError, "valid C\\+\\+ identifier"):
            get_manual_registration_function_name(
                manual_registration=True,
                manual_registration_lib_name="1_portable_ops_lib",
            )


class TestManualRegistrationTemplates(unittest.TestCase):
    def setUp(self) -> None:
        self.template_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "templates"
        )
        self.function_name = "register_portable_ops_lib_kernels"

    def test_register_kernels_header_uses_named_function(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            gen_headers(
                native_functions=[],
                gen_custom_ops_header=False,
                custom_ops_native_functions=[],
                selector=SelectiveBuilder.get_nop_selector(),
                kernel_index=ETKernelIndex(index={}),  # type: ignore[arg-type]
                cpu_fm=FileManager(tempdir, self.template_dir, False),
                use_aten_lib=False,
                manual_registration_function_name=self.function_name,
            )

            with open(os.path.join(tempdir, "RegisterKernels.h")) as f:
                header = f.read()

        self.assertIn(f"Error {self.function_name}();", header)
        self.assertNotIn("Error register_all_kernels();", header)

    def test_register_kernels_cpp_uses_named_function(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            native_function, backend_index = NativeFunction.from_yaml(
                {
                    "func": "custom_1::op_1() -> bool",
                    "dispatch": {"CPU": "kernel_1"},
                },
                loc=Location(__file__, 1),
                valid_tags=set(),
            )
            backend_indices: dict[DispatchKey, dict[OperatorName, BackendMetadata]] = {
                DispatchKey.CPU: {},
                DispatchKey.QuantizedCPU: {},
            }
            BackendIndex.grow_index(backend_indices, backend_index)

            gen_unboxing(
                native_functions=[native_function],
                cpu_fm=FileManager(tempdir, self.template_dir, False),
                selector=SelectiveBuilder.from_yaml_dict(
                    {"include_all_operators": True}
                ),
                use_aten_lib=False,
                kernel_index=ETKernelIndex.from_backend_indices(backend_indices),
                manual_registration=True,
                manual_registration_function_name=self.function_name,
            )

            with open(os.path.join(tempdir, "RegisterKernelsEverything.cpp")) as f:
                source = f.read()

        self.assertIn(f"Error {self.function_name}() {{", source)
        self.assertNotIn("Error register_all_kernels() {", source)

    def test_empty_manual_registration_uses_zero_length_span(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            gen_unboxing(
                native_functions=[],
                cpu_fm=FileManager(tempdir, self.template_dir, False),
                selector=SelectiveBuilder.get_nop_selector(),
                use_aten_lib=False,
                kernel_index=ETKernelIndex(index={}),  # type: ignore[arg-type]
                manual_registration=True,
            )
            source = (Path(tempdir) / "RegisterKernelsEverything.cpp").read_text()

        self.assertIn(
            "Span<const Kernel> kernel_span(\n      nullptr, static_cast<size_t>(0));",
            source,
        )
        self.assertNotIn("Kernel kernels_to_register[]", source)


class TestGenFunctionsDeclarations(unittest.TestCase):
    def setUp(self) -> None:
        (
            self.custom_1_native_function,
            custom_1_backend_index,
        ) = NativeFunction.from_yaml(
            {"func": "custom_1::op_1() -> bool", "dispatch": {"CPU": "kernel_1"}},
            loc=Location(__file__, 1),
            valid_tags=set(),
        )
        (
            self.custom_2_native_function,
            custom_2_backend_index,
        ) = NativeFunction.from_yaml(
            {
                "func": "custom_2::op_2() -> bool",
                "dispatch": {"CPU": "kernel_2"},
            },
            loc=Location(__file__, 1),
            valid_tags=set(),
        )
        (
            self.custom_3_native_function,
            custom_3_backend_index,
        ) = NativeFunction.from_yaml(
            {
                "func": "custom_3::op_3(Tensor(a!) self, Tensor x) -> Tensor(a!)",
                "dispatch": {"CPU": "kernel_3"},
                "variants": "method",
            },
            loc=Location(__file__, 1),
            valid_tags=set(),
        )

        backend_indices: dict[DispatchKey, dict[OperatorName, BackendMetadata]] = {
            DispatchKey.CPU: {},
            DispatchKey.QuantizedCPU: {},
        }
        BackendIndex.grow_index(backend_indices, custom_1_backend_index)
        BackendIndex.grow_index(backend_indices, custom_2_backend_index)
        self.static_dispatch_idx = [
            BackendIndex(
                dispatch_key=k,
                use_out_as_primary=True,
                external=False,
                device_guard=False,
                index=backend_indices[k],
            )
            for k in backend_indices
        ]
        self.kernel_index = ETKernelIndex.from_backend_indices(backend_indices)

    def test_operators_with_different_namespaces_are_grouped_correctly(self) -> None:
        declarations = gen_functions_declarations(
            native_functions=[
                self.custom_1_native_function,
                self.custom_2_native_function,
            ],
            kernel_index=self.kernel_index,  # type: ignore[arg-type]
            selector=SelectiveBuilder.get_nop_selector(),
            use_aten_lib=False,
        )
        self.assertTrue(
            """
namespace custom_1 {

// custom_1::op_1() -> bool
TORCH_API inline bool op_1(torch::executor::KernelRuntimeContext & context) {
    return ::at::native::kernel_1(context);
}

} // namespace custom_1
"""
            in declarations
        )

        self.assertTrue(
            """
namespace custom_2 {

// custom_2::op_2() -> bool
TORCH_API inline bool op_2(torch::executor::KernelRuntimeContext & context) {
    return ::at::native::kernel_2(context);
}

} // namespace custom_2
        """
            in declarations
        )

    def test_aten_lib_has_context_arg(self) -> None:
        declarations = gen_functions_declarations(
            native_functions=[
                self.custom_1_native_function,
            ],
            kernel_index=self.kernel_index,  # type: ignore[arg-type]
            selector=SelectiveBuilder.get_nop_selector(),
            use_aten_lib=True,
        )
        self.assertTrue(
            """
namespace custom_1 {

// custom_1::op_1() -> bool
TORCH_API inline bool op_1(torch::executor::KernelRuntimeContext & context) {
    return at::op_1();
}

} // namespace custom_1
        """
            in declarations
        )

    def test_aten_lib_method_variant(self) -> None:
        declarations = gen_functions_declarations(
            native_functions=[
                self.custom_3_native_function,
            ],
            kernel_index=self.kernel_index,  # type: ignore[arg-type]
            selector=SelectiveBuilder.get_nop_selector(),
            use_aten_lib=True,
        )
        self.assertTrue(
            """
namespace custom_3 {

// custom_3::op_3(Tensor(a!) self, Tensor x) -> Tensor(a!)
TORCH_API inline at::Tensor & op_3(torch::executor::KernelRuntimeContext & context, at::Tensor & self, const at::Tensor & x) {
    return self.op_3(x);
}

} // namespace custom_3
        """
            in declarations
        )

    def test_aten_lib_nonzero_writes_declared_rows(self) -> None:
        nonzero, _ = NativeFunction.from_yaml(
            {"func": "nonzero.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)"},
            loc=Location(__file__, 1),
            valid_tags=set(),
        )
        declarations = gen_functions_declarations(
            native_functions=[nonzero],
            kernel_index=self.kernel_index,  # type: ignore[arg-type]
            selector=SelectiveBuilder.get_nop_selector(),
            use_aten_lib=True,
        )
        expected = """
TORCH_API inline at::Tensor & nonzero_outf(torch::executor::KernelRuntimeContext & context, const at::Tensor & self, at::Tensor & out) {
    const int64_t stride = std::max<int64_t>(self.dim(), 1);
    const bool rows = out.dim() != 2 || out.strides().equals({stride, 1});
    at::nonzero_outf(self, out);
    if (rows && !out.strides().equals({stride, 1})) {
        const at::Tensor columns = out.clone();
        out.as_strided_(columns.sizes(), {stride, 1}).copy_(columns);
    }
    return out;
}
"""
        self.assertIn(expected, declarations)


class TestGenUnboxing(unittest.TestCase):
    EXPECTED_EMPTY_SELECTION_CPP = [
        """
#include "NativeFunctions.h" // Generated Function import headers
""",
        """
static Kernel kernels_to_register[] = {
 // Generated kernels
};
""",
    ]

    def _write_codegen_inputs(self, temp_dir: str) -> tuple[str, str, str]:
        aten_yaml_path = os.path.join(temp_dir, "native_functions.yaml")
        with open(aten_yaml_path, "w") as f:
            f.write(TEST_YAML)
        included_ops_yaml_path = os.path.join(temp_dir, "included_ops.yaml")
        with open(included_ops_yaml_path, "w") as f:
            f.write(
                """
- op: add.out
  dispatch:
    CPU: torch::executor::add_out_kernel

- op: mul.out
  dispatch:
    CPU: torch::executor::mul_out_kernel
"""
            )
        tags_yaml_path = os.path.join(temp_dir, "tags.yaml")
        with open(tags_yaml_path, "w") as f:
            f.write(
                """
- tag: core
  desc: test
"""
            )
        return aten_yaml_path, included_ops_yaml_path, tags_yaml_path

    def _find_template_dir(self) -> Path:
        for probe in self._candidate_template_dirs():
            if (probe / "RegisterCodegenUnboxedKernels.cpp").exists():
                return probe
        return Path(__file__).parents[1] / "templates"

    def _candidate_template_dirs(self):
        candidates: list[Path] = []
        try:
            from importlib.resources import files as _files  # type: ignore[import]

            candidates.append(Path(str(_files("executorch.codegen") / "templates")))
        except Exception:
            pass
        try:
            import executorch.codegen.gen as _gen_mod  # type: ignore[import]

            candidates.append(
                Path(_gen_mod.__file__).parent / "templates"  # type: ignore[attr-defined]
            )
        except Exception:
            pass
        candidates.append(Path(__file__).parents[1] / "templates")
        yield from candidates

    def _assert_selection_generates_empty_buildable_cpp(
        self,
        temp_dir: str,
        selector: SelectiveBuilder,
        parsed_yaml: ETParsedYaml,
    ) -> None:
        self.assertEqual([], parsed_yaml.native_functions)
        main_module = sys.modules["__main__"]
        old_main_file = getattr(main_module, "__file__", None)
        main_module.__file__ = __file__
        try:
            template_dir = self._find_template_dir()
            cpu_fm = FileManager(
                install_dir=Path(temp_dir),
                template_dir=template_dir,
                dry_run=False,
            )
            gen_unboxing(
                native_functions=parsed_yaml.native_functions,
                cpu_fm=cpu_fm,
                selector=selector,
                use_aten_lib=False,
                kernel_index=parsed_yaml.kernel_index,
                manual_registration=False,
            )

            actual_cpp = (
                Path(temp_dir) / "RegisterCodegenUnboxedKernelsEverything.cpp"
            ).read_text()
        finally:
            if old_main_file is None:
                delattr(main_module, "__file__")
            else:
                main_module.__file__ = old_main_file

        for expected in self.EXPECTED_EMPTY_SELECTION_CPP:
            self.assertIn(expected, actual_cpp)
        self.assertNotIn("${", actual_cpp)

    def test_empty_operator_selection_generates_buildable_cpp(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            (
                aten_yaml_path,
                included_ops_yaml_path,
                tags_yaml_path,
            ) = self._write_codegen_inputs(temp_dir)
            selected_ops_yaml_path = os.path.join(temp_dir, "selected_operators.yaml")
            gen_oplist.main([f"--output_path={selected_ops_yaml_path}"])
            selector = get_custom_build_selector(None, selected_ops_yaml_path)
            parsed_yaml, _ = parse_yaml_files(
                aten_yaml_path=aten_yaml_path,
                tags_yaml_path=tags_yaml_path,
                native_yaml_path=included_ops_yaml_path,
                custom_ops_yaml_path=None,
                selector=selector,
                use_aten_lib=False,
            )

            self._assert_selection_generates_empty_buildable_cpp(
                temp_dir, selector, parsed_yaml
            )

    def test_operator_selection_from_missing_library_generates_buildable_cpp(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            (
                aten_yaml_path,
                included_ops_yaml_path,
                tags_yaml_path,
            ) = self._write_codegen_inputs(temp_dir)
            selector = SelectiveBuilder.from_yaml_dict(
                {
                    "operators": {
                        "not_included::op.out": {
                            "is_root_operator": True,
                            "is_used_for_training": True,
                            "include_all_overloads": False,
                            "debug_info": [],
                        },
                    },
                    "custom_classes": [],
                    "build_features": [],
                    "include_all_non_op_selectives": False,
                    "include_all_operators": False,
                    "kernel_metadata": {},
                    "et_kernel_metadata": {
                        "not_included::op.out": ["default"],
                    },
                }
            )
            parsed_yaml, _ = parse_yaml_files(
                aten_yaml_path=aten_yaml_path,
                tags_yaml_path=tags_yaml_path,
                native_yaml_path=included_ops_yaml_path,
                custom_ops_yaml_path=None,
                selector=selector,
                use_aten_lib=False,
            )

            self._assert_selection_generates_empty_buildable_cpp(
                temp_dir, selector, parsed_yaml
            )


class TestComputeCodegenUnboxedKernels(unittest.TestCase):
    def setUp(self) -> None:
        (
            self.native_function_no_kern,
            _,
        ) = NativeFunction.from_yaml(
            {
                "func": "custom_1::op_1() -> bool",
                "dispatch": {"CPU": "unused_kernel_1"},
            },
            loc=Location(__file__, 1),
            valid_tags=set(),
        )

        self.default_kernel_key = ETKernelKey(default=True)
        self.default_backend_metadata = BackendMetadata(
            "default_kernel", False, "at::native"
        )
        self.default_kernel_entry = (
            [self.default_kernel_key],
            self.default_backend_metadata,
        )

    def test_codegen_unboxed_specialized(self) -> None:
        specialized_kernel_key = ETKernelKey.gen_from_yaml(
            {"self": ("T0", "D0"), "other": ("T0", "D0"), "out": ("T0", "D0")},
            {"T0": ["Double"]},
            {"D0": [0, 1, 2, 3]},
        )
        selector = SelectiveBuilder.from_yaml_dict(
            {
                "include_all_operators": True,
                "et_kernel_metadata": {
                    "custom_1::op_1": ["v1/7;0,1,2,3|7;0,1,2,3|7;0,1,2,3"]
                },
            }
        )
        use_aten_lib = False
        entry = (
            self.native_function_no_kern,
            (specialized_kernel_key, self.default_backend_metadata),
        )

        result = ComputeCodegenUnboxedKernels(
            selector, use_aten_lib, add_exception_boundary=False
        )(entry)
        # Concat used to prevent whitespace stripping
        expected_str = (
            """
Kernel(
    "custom_1::op_1",
    "v1/7;0,1,2,3|7;0,1,2,3|7;0,1,2,3",
    [](torch::executor::KernelRuntimeContext & context, Span<EValue*> stack) {
        ET_KERNEL_CHECK_MSG(context, stack.size() == 1, InvalidProgram, /*void*/, \"Expected %\" ET_PRIsize_t \"args received %\" ET_PRIsize_t, (size_t)1, stack.size());
        """
            + """


        internal::EventTracerProfileOpScope event_tracer_op_scope(context.internal_event_tracer(), "native_call_op_1");
        EXECUTORCH_SCOPE_PROF("native_call_op_1");
        bool result_ = at::native::default_kernel(context, );
        *stack[0] = EValue(result_);
        internal::event_tracer_log_evalue(context.internal_event_tracer(), *stack[0]);


    }
),
"""
        )

        self.assertEqual(expected_str, result)

    def test_codegen_unboxed_specialized_not_matching(self) -> None:
        specialized_kernel_key = ETKernelKey.gen_from_yaml(
            {"self": ("T0", "D0"), "other": ("T0", "D0"), "out": ("T0", "D0")},
            {"T0": ["Double"]},
            {"D0": [0, 1, 2, 3]},
        )
        selector = SelectiveBuilder.from_yaml_dict(
            {
                "include_all_operators": True,
                "et_kernel_metadata": {
                    "custom_1::op_1": ["v1/8;0,1,2,3|7;0,1,2,3|7;0,1,2,3"]
                },
            }
        )
        use_aten_lib = False
        entry = (
            self.native_function_no_kern,
            (specialized_kernel_key, self.default_backend_metadata),
        )

        self.assertRaises(
            Exception,
            ComputeCodegenUnboxedKernels(
                selector, use_aten_lib, add_exception_boundary=False
            ),
            entry,
        )

    def test_codegen_unboxed_specialized_missing_root_op(self) -> None:
        specialized_kernel_key = ETKernelKey.gen_from_yaml(
            {"self": ("T0", "D0"), "other": ("T0", "D0"), "out": ("T0", "D0")},
            {"T0": ["Double"]},
            {"D0": [0, 1, 2, 3]},
        )
        selector = SelectiveBuilder.from_yaml_dict(
            {
                "et_kernel_metadata": {
                    "custom_1::op_1": ["v1/7;0,1,2,3|7;0,1,2,3|7;0,1,2,3"]
                }
            }
        )
        use_aten_lib = False
        entry = (
            self.native_function_no_kern,
            (specialized_kernel_key, self.default_backend_metadata),
        )

        for add_exception_boundary in (True, False):
            result = ComputeCodegenUnboxedKernels(
                selector, use_aten_lib, add_exception_boundary
            )(entry)
            # Concat used to prevent whitespace stripping
            expected_str = """"""

            self.assertEqual(expected_str, result)

    def test_codegen_unboxed_default(self) -> None:
        """
        This test checks that if there is no specialized kernel, the default kernel is used.
        """
        selector = SelectiveBuilder.from_yaml_dict(
            {
                "include_all_operators": True,
                "et_kernel_metadata": {
                    "custom_1::op_1": ["v1/7;0,1,2,3|7;0,1,2,3|7;0,1,2,3"]
                },
            }
        )
        use_aten_lib = False
        entry = (self.native_function_no_kern, self.default_kernel_entry)

        result = ComputeCodegenUnboxedKernels(
            selector, use_aten_lib, add_exception_boundary=False
        )(entry)
        # Concat used to prevent whitespace stripping
        expected_str = (
            """
Kernel(
    "custom_1::op_1",
    [](torch::executor::KernelRuntimeContext & context, Span<EValue*> stack) {
        ET_KERNEL_CHECK_MSG(context, stack.size() == 1, InvalidProgram, /*void*/, \"Expected %\" ET_PRIsize_t \"args received %\" ET_PRIsize_t, (size_t)1, stack.size());
        """
            + """


        internal::EventTracerProfileOpScope event_tracer_op_scope(context.internal_event_tracer(), "native_call_op_1");
        EXECUTORCH_SCOPE_PROF("native_call_op_1");
        bool result_ = at::native::default_kernel(context, );
        *stack[0] = EValue(result_);
        internal::event_tracer_log_evalue(context.internal_event_tracer(), *stack[0]);


    }
),
"""
        )
        self.assertEqual(expected_str, result)

        result = ComputeCodegenUnboxedKernels(
            selector, use_aten_lib, add_exception_boundary=True
        )(entry)
        # Concat used to prevent whitespace stripping
        expected_str = (
            """
Kernel(
    "custom_1::op_1",
    [](torch::executor::KernelRuntimeContext & context, Span<EValue*> stack) {
        ET_KERNEL_CHECK_MSG(context, stack.size() == 1, InvalidProgram, /*void*/, "Expected %" ET_PRIsize_t "args received %" ET_PRIsize_t, (size_t)1, stack.size());
        """
            + """

        try {
        internal::EventTracerProfileOpScope event_tracer_op_scope(context.internal_event_tracer(), "native_call_op_1");
        EXECUTORCH_SCOPE_PROF("native_call_op_1");
        bool result_ = at::native::default_kernel(context, );
        *stack[0] = EValue(result_);
        internal::event_tracer_log_evalue(context.internal_event_tracer(), *stack[0]);

        } catch (const std::exception& ex) {
          ET_LOG(Error, "Kernel threw an exception: %s", ex.what());
          context.fail(torch::executor::Error::Internal);
        }
    }
),
"""
        )
        self.maxDiff = None
        self.assertEqual(expected_str, result)

    def test_codegen_unboxed_default_kernel_key_selected(self) -> None:
        """
        This test checks that if there is no specialized kernel, the default kernel is used, when the selector only has default key.
        """
        selector = SelectiveBuilder.from_yaml_dict(
            {
                "include_all_operators": True,
                "et_kernel_metadata": {"custom_1::op_1": ["default"]},
            }
        )
        use_aten_lib = False
        entry = (self.native_function_no_kern, self.default_kernel_entry)

        result = ComputeCodegenUnboxedKernels(
            selector, use_aten_lib, add_exception_boundary=False
        )(entry)
        # Concat used to prevent whitespace stripping
        expected_str = (
            """
Kernel(
    "custom_1::op_1",
    [](torch::executor::KernelRuntimeContext & context, Span<EValue*> stack) {
        ET_KERNEL_CHECK_MSG(context, stack.size() == 1, InvalidProgram, /*void*/, "Expected %" ET_PRIsize_t "args received %" ET_PRIsize_t, (size_t)1, stack.size());
        """
            + """


        internal::EventTracerProfileOpScope event_tracer_op_scope(context.internal_event_tracer(), "native_call_op_1");
        EXECUTORCH_SCOPE_PROF("native_call_op_1");
        bool result_ = at::native::default_kernel(context, );
        *stack[0] = EValue(result_);
        internal::event_tracer_log_evalue(context.internal_event_tracer(), *stack[0]);


    }
),
"""
        )

        self.assertEqual(expected_str, result)
