// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/examples/hf_llm/runtime/DFlashRunner.h>

#include <cstdio>
#include <exception>
#include <memory>
#include <string>

#include <executorch/backends/native/examples/hf_llm/runtime/DFlashDraft.h>
#include <executorch/backends/native/examples/hf_llm/runtime/LlmRunnerUtils.h>
#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <gflags/gflags.h>

DEFINE_string(draft, "", "Path to a DFlash or DFlash2 draft .ptn. Required.");
DEFINE_string(
    target,
    "",
    "Path to the base .ptn the draft imports its token embeddings and output "
    "head from; required for a draft that imports them.");
DEFINE_string(
    verify_draft_samples,
    "",
    "Replay this sample set of the draft package, each call from an empty "
    "cache, comparing its candidates and scores; exits 1 on mismatch.");
DEFINE_int32(
    draft_kv_capacity,
    4096,
    "Cells of the draft's off-graph cache, shared by its sequences.");
DEFINE_string(
    draft_kv_dtype,
    "auto",
    "Draft cache storage: auto, fp32 or fp16; auto takes the engine's.");

namespace ptn {

// cppcheck-suppress unusedFunction
int run_dflash(
    const std::function<std::unique_ptr<EngineHost>()>& make_host,
    const char* cache_backend_id,
    bool half_kv_cache) {
  if (FLAGS_draft.empty()) {
    std::fprintf(stderr, "error: --draft is required\n");
    return 1;
  }
  try {
    const std::unique_ptr<EngineHost> host = make_host();
    ImportBase base;
    if (!FLAGS_target.empty()) {
      base.package =
          std::make_shared<const Package>(Package::load(FLAGS_target));
      const ByteSpan bytes = base.package->program_bytes();
      base.program = std::make_shared<const Program>(
          Program::load(bytes.data(), bytes.size()));
      base.method = "forward";
    }
    const std::unique_ptr<DFlashDraft> draft = DFlashDraft::load(
        *host,
        FLAGS_draft,
        cache_backend_id,
        FLAGS_draft_kv_capacity,
        kv_cache_in_half(FLAGS_draft_kv_dtype, half_kv_cache),
        base);
    std::printf(
        "engine:    %s on %s\n",
        host->name().c_str(),
        host->device_name().c_str());
    std::printf(
        "draft:     block %lld, top-k %lld, %zu target taps\n",
        static_cast<long long>(draft->block_size()),
        static_cast<long long>(draft->top_k()),
        draft->target_taps().size());
    if (!FLAGS_verify_draft_samples.empty()) {
      const size_t failed =
          draft->verify_samples(FLAGS_verify_draft_samples, stdout);
      return failed == 0 ? 0 : 1;
    }
    std::fprintf(stderr, "error: nothing to do: pass --verify_draft_samples\n");
    return 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 2;
  }
}

} // namespace ptn
