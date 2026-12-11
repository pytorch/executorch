#!/usr/bin/env fbpython
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import executorch.codegen.tools.gen_selected_op_variants as gen_selected_op_variants
import expecttest
import yaml
from torchgen.selective_build.selector import (
    combine_selective_builders,
    SelectiveBuilder,
)


class TestGenSelectedOpVariants(expecttest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.selected_ops_yaml = os.path.join(
            self.temp_dir.name, "selected_operators.yaml"
        )
        with open(self.selected_ops_yaml, "w") as f:
            f.write(
                """
include_all_non_op_selectives: False
include_all_operators: False
debug_info:
  - model1@v100
  - model2@v50
operators:
  aten::add:
    is_root_operator: Yes
    is_used_for_training: Yes
    include_all_overloads: No
  aten::add.int:
    is_root_operator: No
    is_used_for_training: No
    include_all_overloads: Yes
kernel_metadata: {}
et_kernel_metadata:
  aten::add.out:
    # A list of different kernel keys (tensors with dtype-enum/dim-order) combinations used in model
      - v1/6;0,1|6;0,1|6;0,1|6;0,1  # Float, 0, 1
      - v1/3;0,1|3;0,1|3;0,1|3;0,1  # Int, 0, 1
  aten::mul.out:
      - v1/6;0,1|6;0,1|6;0,1|6;0,1  # Float, 0, 1
  aten::sub.out:
      - default
build_features: []
custom_classes: []
            """
            )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_generated_policies_keep_translation_unit_ownership(self) -> None:
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest(
                "A C++ compiler is required for the generated-header link test"
            )

        build_dir = Path(self.temp_dir.name)
        (build_dir / "policy.h").write_text(
            """#pragma once
#include <string_view>
namespace executorch::aten {
enum class ScalarType { Half = 5, Float = 6, Double = 7 };
}
using Predicate = bool (*)(const char*, executorch::aten::ScalarType);
Predicate float_policy();
Predicate half_policy();
"""
        )
        for name, dtype in [("float", 6), ("half", 5)]:
            policy_dir = build_dir / name
            policy_dir.mkdir()
            yaml_path = policy_dir / "selected_operators.yaml"
            yaml_path.write_text(
                yaml.safe_dump(
                    {"et_kernel_metadata": {"aten::add.out": [f"v1/{dtype};0"]}}
                )
            )
            gen_selected_op_variants.write_selected_op_variants(
                str(yaml_path), str(policy_dir)
            )
            (build_dir / f"{name}.cpp").write_text(
                '#include "policy.h"\n'
                f'#include "{name}/selected_op_variants.h"\n'
                f"Predicate {name}_policy() {{ return &should_include_kernel_dtype; }}\n"
            )

        (build_dir / "main.cpp").write_text(
            """#include "policy.h"
#include <cstdlib>
int main(int argc, char** argv) {
  if (argc != 5) return 2;
  const auto dtype = static_cast<executorch::aten::ScalarType>(std::atoi(argv[2]));
  return float_policy()(argv[1], dtype) == bool(std::atoi(argv[3])) &&
      half_policy()(argv[1], dtype) == bool(std::atoi(argv[4])) ? 0 : 1;
}
"""
        )
        for name in ["float", "half", "main"]:
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O0",
                    "-Wall",
                    "-Werror",
                    "-c",
                    str(build_dir / f"{name}.cpp"),
                    "-o",
                    str(build_dir / f"{name}.o"),
                ],
                check=True,
            )
        executable = str(build_dir / "policies")
        for order in [("float", "half"), ("half", "float")]:
            subprocess.run(
                [compiler]
                + [str(build_dir / f"{name}.o") for name in (*order, "main")]
                + ["-o", executable],
                check=True,
            )
            for name, dtype, float_expected, half_expected in [
                ("add.out", 5, 0, 1),
                ("add.out", 6, 1, 0),
                ("add.out", 7, 0, 0),
                ("mul.out", 6, 0, 0),
            ]:
                with self.subTest(order=order, operator=name, dtype=dtype):
                    subprocess.run(
                        [
                            executable,
                            name,
                            str(dtype),
                            str(float_expected),
                            str(half_expected),
                        ],
                        check=True,
                    )

    def test_include_all_operators_overrides_kernel_metadata(self) -> None:
        with open(self.selected_ops_yaml) as selected_ops_file:
            selective_builder = SelectiveBuilder.from_yaml_dict(
                yaml.safe_load(selected_ops_file)
            )
        all_ops_builder = SelectiveBuilder.from_yaml_dict(
            {"include_all_operators": True}
        )
        for builders in (
            (selective_builder, all_ops_builder),
            (all_ops_builder, selective_builder),
        ):
            with self.subTest(include_all_first=builders[0].include_all_operators):
                combined = combine_selective_builders(*builders)
                self.assertTrue(combined.et_kernel_metadata)
                with open(self.selected_ops_yaml, "w") as selected_ops_file:
                    yaml.safe_dump(combined.to_dict(), selected_ops_file)
                gen_selected_op_variants.write_selected_op_variants(
                    self.selected_ops_yaml, self.temp_dir.name
                )
                with open(
                    os.path.join(self.temp_dir.name, "selected_op_variants.h")
                ) as result:
                    self.assertExpectedInline(
                        result.read(),
                        """#pragma once
/**
 * Generated by executorch/codegen/tools/gen_selected_op_variants.py
 */

static constexpr bool should_include_kernel_dtype(
  const char *operator_name,
  executorch::aten::ScalarType scalar_type
) {
  return true;
}
""",
                    )

    def test_generates_correct_header(self) -> None:
        gen_selected_op_variants.write_selected_op_variants(
            os.path.join(self.temp_dir.name, "selected_operators.yaml"),
            self.temp_dir.name,
        )
        with open(
            os.path.join(self.temp_dir.name, "selected_op_variants.h"), "r"
        ) as result:
            self.assertExpectedInline(
                result.read(),
                """#pragma once
/**
 * Generated by executorch/codegen/tools/gen_selected_op_variants.py
 */

static constexpr bool should_include_kernel_dtype(
  const char *operator_name,
  executorch::aten::ScalarType scalar_type
) {
  return ((std::string_view(operator_name).compare("add.out") == 0)
        && (scalar_type == executorch::aten::ScalarType::Float || scalar_type == executorch::aten::ScalarType::Int))
 || ((std::string_view(operator_name).compare("mul.out") == 0)
        && (scalar_type == executorch::aten::ScalarType::Float))
 || ((std::string_view(operator_name).compare("sub.out") == 0)
        && (true));
}
""",
            )


class TestGenSelectedOpVariants_UsingDtypeString(expecttest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.selected_ops_yaml = os.path.join(
            self.temp_dir.name, "selected_operators.yaml"
        )
        with open(self.selected_ops_yaml, "w") as f:
            f.write(
                """
include_all_non_op_selectives: False
include_all_operators: False
debug_info:
  - model1@v100
  - model2@v50
operators:
  aten::add:
    is_root_operator: Yes
    is_used_for_training: Yes
    include_all_overloads: No
  aten::add.int:
    is_root_operator: No
    is_used_for_training: No
    include_all_overloads: Yes
kernel_metadata: {}
et_kernel_metadata:
  aten::add.out:
    # A list of different kernel keys (tensors with dtype-enum/dim-order) combinations used in model
      - v1/6; # Float
      - v1/3; # Int
  aten::mul.out:
      - v1/6; # Float
  aten::sub.out:
      - default
build_features: []
custom_classes: []
            """
            )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_generates_correct_header(self) -> None:
        gen_selected_op_variants.write_selected_op_variants(
            os.path.join(self.temp_dir.name, "selected_operators.yaml"),
            self.temp_dir.name,
        )
        with open(
            os.path.join(self.temp_dir.name, "selected_op_variants.h"), "r"
        ) as result:
            self.assertExpectedInline(
                result.read(),
                """#pragma once
/**
 * Generated by executorch/codegen/tools/gen_selected_op_variants.py
 */

static constexpr bool should_include_kernel_dtype(
  const char *operator_name,
  executorch::aten::ScalarType scalar_type
) {
  return ((std::string_view(operator_name).compare("add.out") == 0)
        && (scalar_type == executorch::aten::ScalarType::Float || scalar_type == executorch::aten::ScalarType::Int))
 || ((std::string_view(operator_name).compare("mul.out") == 0)
        && (scalar_type == executorch::aten::ScalarType::Float))
 || ((std::string_view(operator_name).compare("sub.out") == 0)
        && (true));
}
""",
            )


class TestGenSelectedOpVariants_Empty(expecttest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.selected_ops_yaml = os.path.join(
            self.temp_dir.name, "selected_operators.yaml"
        )
        with open(self.selected_ops_yaml, "w") as f:
            f.write(
                """
build_features: []
custom_classes: []
et_kernel_metadata: {}
include_all_non_op_selectives: false
include_all_operators: true
kernel_metadata: {}
operators: {}
                """
            )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_generates_correct_header(self) -> None:
        gen_selected_op_variants.write_selected_op_variants(
            os.path.join(self.temp_dir.name, "selected_operators.yaml"),
            self.temp_dir.name,
        )
        with open(
            os.path.join(self.temp_dir.name, "selected_op_variants.h"), "r"
        ) as result:
            self.assertExpectedInline(
                result.read(),
                """#pragma once
/**
 * Generated by executorch/codegen/tools/gen_selected_op_variants.py
 */

static constexpr bool should_include_kernel_dtype(
  const char *operator_name,
  executorch::aten::ScalarType scalar_type
) {
  return true;
}
""",
            )
