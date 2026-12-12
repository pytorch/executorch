// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <memory>
#include <string>

#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>

namespace ptn {

// The package a package's imported constants load from, and the method of its
// program in which the base's `llm` annotations name them.
struct ImportBase {
  std::shared_ptr<const Package> package;
  std::shared_ptr<const Program> program;
  std::string method;
};

// Binds every import `package` lists (Package::imports) to the base constant
// its base name annotates, resolved through the base's aliases to the key
// that owns the bytes, comparing metadata only: each must be a plain or packed
// constant the base stores itself, with the dtype, sizes and quantization of
// every binding of it in `program`, which keep its data and never write it,
// and the stored byte count those bindings load. Binds nothing and throws
// std::runtime_error naming the import and what disagrees, or that no base was
// supplied, unless every import binds. Without imports, does nothing.
void bind_imports(
    Package& package,
    const Program& program,
    const ImportBase& base);

} // namespace ptn
