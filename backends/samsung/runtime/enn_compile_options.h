/*
 *  Copyright (c) 2026 Samsung Electronics Co. LTD
 *  All rights reserved
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 *
 */
#pragma once

#include <executorch/backends/samsung/compile_options_def_generated.h>
#include <executorch/runtime/backend/interface.h>

#include <cstring>

namespace torch {
namespace executor {
namespace enn {

inline Result<int32_t> getChipsetFromCompileSpecs(
    ArrayRef<CompileSpec> compile_specs) {
  int32_t chipset = 0;
  bool found = false;
  for (const auto& spec : compile_specs) {
    ET_CHECK_OR_RETURN_ERROR(
        spec.key != nullptr, InvalidArgument, "Missing ENN compile spec key.");
    if (std::strcmp(spec.key, "enn_compile_options") != 0) {
      continue;
    }
    ET_CHECK_OR_RETURN_ERROR(
        !found, InvalidArgument, "Duplicate ENN compile options.");
    ET_CHECK_OR_RETURN_ERROR(
        spec.value.buffer != nullptr &&
            spec.value.nbytes < FLATBUFFERS_MAX_BUFFER_SIZE,
        InvalidArgument,
        "Invalid ENN compile options buffer.");
    flatbuffers::Verifier verifier(
        static_cast<const uint8_t*>(spec.value.buffer), spec.value.nbytes);
    ET_CHECK_OR_RETURN_ERROR(
        enn_option::VerifyEnnExecuTorchOptionsBuffer(verifier),
        InvalidArgument,
        "Invalid ENN compile options.");
    chipset = enn_option::GetEnnExecuTorchOptions(spec.value.buffer)->chipset();
    found = true;
  }
  return chipset;
}

} // namespace enn
} // namespace executor
} // namespace torch
