// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <string>

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>

namespace ptn {

// Validate method structure and its data-backed bindings against package bytes.
// Throws std::runtime_error for structural defects or mismatched constants.
void validate_method_constants(const Method& method, const Package& package);

// Validate one data-backed binding's tensor metadata against the package
// constant `key` names, as validate_method_constants does for each. Throws
// std::runtime_error naming the base of an unbound import.
void validate_constant(
    const TensorMeta& meta,
    const Package& package,
    const std::string& key);

// Require every program-wide state FQN to have identical storage and tensor
// metadata across methods. Mutation use may vary.
void validate_program_state(const Program& program);

} // namespace ptn
