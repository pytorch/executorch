/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

#include <executorch/runtime/core/error.h>

#include <optional>

namespace executorch::extension::llm {

// The PairTree DFlash2 draft method, exported next to draft_forward by
// --dflash2-pairtree and advertised by its presence. Same inputs as
// draft_forward; it returns draft_forward's candidate ids and scores plus
// [owners, proposals, K + 1] float32: the candidates' unary logits, then the
// full-vocabulary logsumexp. Serial DFlash2 never loads it.
inline constexpr char kDFlash2PairTreeMethod[] = "draft_forward_pairtree";

enum class DFlashBackendKind { kCuda, kMlx };

// The PairTree DFlash2 node budget per session and round when none is given.
// CUDA: 31 for one decode sequence; with more, 15, so a round of four owners
// verifies the 64 rows Serial DFlash2 with 15 proposals does, since wider
// verifies cost much more per row. MLX: 15.
inline int default_tree_budget(
    DFlashBackendKind backend,
    int max_decode_sequences) {
  return backend == DFlashBackendKind::kCuda && max_decode_sequences <= 1 ? 31
                                                                          : 15;
}

struct DFlashModeRequest {
  std::optional<int> tree_budget; // explicit budget; zero is Serial DFlash2
  bool serial_only = false;
  DFlashBackendKind backend = DFlashBackendKind::kCuda;
  int max_decode_sequences = 4; // as MuseGlimmerBackendConfig's
};

// What the program and the executor offer PairTree DFlash2.
struct DFlashTreeCapability {
  // The program has kDFlash2PairTreeMethod with the documented signature.
  bool pairtree_method = false;
  bool tree_verify = false; // the target can verify trees
  int max_budget = 0; // widest tree verify rows minus the root
};

struct DFlashMode {
  int tree_budget = 0; // zero is Serial DFlash2
  runtime::Error error = runtime::Error::Ok;
  const char* reason = ""; // for the startup log line, or the refusal
};

// The one place a DFlash executor's mode is decided, refusals included.
// Serial-only is Serial DFlash2 and refuses a nonzero budget. An explicit
// budget is used as given, or refused if the capability cannot serve it.
// Otherwise a program with every PairTree requirement runs PairTree DFlash2
// at the backend's default, capped by max_budget, and anything missing runs
// Serial DFlash2 with the reason.
inline DFlashMode resolve_dflash_mode(
    const DFlashModeRequest& request,
    const DFlashTreeCapability& capability) {
  using runtime::Error;
  const auto& budget = request.tree_budget;
  if (budget && *budget < 0) {
    return {0, Error::InvalidArgument, "the tree budget is negative"};
  }
  if (request.serial_only) {
    if (budget.value_or(0)) {
      return {
          0,
          Error::InvalidArgument,
          "dflash_serial_only conflicts with a nonzero tree budget"};
    }
    return {0, Error::Ok, "serial-only requested"};
  }
  if (budget) {
    if (!*budget) {
      return {0, Error::Ok, "tree budget 0 requested"};
    }
    if (!capability.pairtree_method) {
      return {
          0,
          Error::InvalidProgram,
          "PairTree DFlash2 needs a valid draft_forward_pairtree, from a DFlash2 export with --dflash2-pairtree"};
    }
    if (!capability.tree_verify) {
      return {
          0,
          Error::InvalidProgram,
          "PairTree DFlash2 needs a target that verifies trees"};
    }
    if (*budget > capability.max_budget) {
      return {
          0,
          Error::InvalidArgument,
          "the tree budget exceeds the widest tree verify"};
    }
    return {*budget, Error::Ok, "tree budget requested"};
  }
  if (!capability.pairtree_method) {
    return {
        0,
        Error::Ok,
        "the program has no valid draft_forward_pairtree (--dflash2-pairtree)"};
  }
  if (!capability.tree_verify) {
    return {0, Error::Ok, "the target cannot verify trees"};
  }
  if (capability.max_budget < 1) {
    return {0, Error::Ok, "no target forward fits a tree"};
  }
  const int fallback =
      default_tree_budget(request.backend, request.max_decode_sequences);
  if (fallback > capability.max_budget) {
    return {
        capability.max_budget,
        Error::Ok,
        "default budget capped by the widest tree verify"};
  }
  return {fallback, Error::Ok, "default budget"};
}

} // namespace executorch::extension::llm
