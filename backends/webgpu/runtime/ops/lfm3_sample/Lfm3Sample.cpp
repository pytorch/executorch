/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// On-GPU token sampler for decode, so the host reads back 4 bytes per token:
//   lfm3.sample(logits [1, 1, V] fp32, hist [1, W] fp32, samp [8] fp32) -> int
//   [1, 1]
// hist holds the last W context ids as floats (-1 = empty slot). samp is
// [temperature, top_k, top_p, repetition_penalty, u, ...] with u uniform in
// [0, 1); slots 5.. are not read. Semantics: repetition penalty over the
// distinct ids of hist, then
// argmax when temperature <= 0, else top-k (k <= 64) + top-p with u as the
// draw. The token is written as an i32 to element 0 of the output buffer (-1 if
// no logit is finite).
//
// Three dispatches: per-chunk penalised order keys and chunk maxima; compaction
// of every key >= the 64th largest chunk maximum (a lower bound on the 64th
// largest key); one workgroup that ranks the candidates and draws. With
// temperature <= 0 the compaction is skipped and the last pass takes the argmax
// from the chunk maxima.

#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>
#include <executorch/backends/webgpu/runtime/WebGPUShaderRegistry.h>
#include <executorch/backends/webgpu/runtime/WebGPUUtils.h>
#include <executorch/backends/webgpu/runtime/ops/OperatorRegistry.h>

#include <stdexcept>
#include <vector>

namespace executorch::backends::webgpu {

namespace {

// MUST match CHUNK in lfm3_sample_scan.wgsl and the 256-entry
// chunk-maximum table in lfm3_sample_compact.wgsl.
constexpr uint32_t kSampleChunk = 1024u;
constexpr uint32_t kSampleMaxWindow = 65536u;
constexpr uint32_t kSampleMaxChunks = 256u;
constexpr uint32_t kSampleParamCount = 8u;

struct SampleParams {
  uint32_t vocab;
  uint32_t window;
  uint32_t num_chunks;
  uint32_t _pad;
};

// args: [logits, hist, samp, out]
void lfm3_sample_impl(WebGPUGraph& graph, const std::vector<int>& args) {
  const int logits_id = args.at(0);
  const int hist_id = args.at(1);
  const int samp_id = args.at(2);
  const int out_id = args.at(3);
  for (int id : {logits_id, hist_id, samp_id}) {
    if (!utils::is_fp32_tensor(graph.get_tensor(id))) {
      throw std::runtime_error(
          "lfm3.sample: logits, hist and samp must be fp32");
    }
  }
  const auto& logits = graph.get_tensor(logits_id);
  const auto& hist = graph.get_tensor(hist_id);
  const auto& samp = graph.get_tensor(samp_id);
  const auto& out = graph.get_tensor(out_id);
  if (!out.is_int || out.nbytes < sizeof(int32_t)) {
    throw std::runtime_error("lfm3.sample: out must be an integer tensor");
  }
  if (logits.dims.empty() || hist.dims.empty()) {
    throw std::runtime_error("lfm3.sample: malformed logits/hist dims");
  }
  const uint64_t vocab = static_cast<uint64_t>(logits.dims.back());
  if (vocab == 0 || utils::numel_of(logits.dims) != vocab) {
    throw std::runtime_error("lfm3.sample: logits must hold one row");
  }
  const uint64_t num_chunks = (vocab + kSampleChunk - 1u) / kSampleChunk;
  if (num_chunks > kSampleMaxChunks) {
    throw std::runtime_error("lfm3.sample: vocabulary too large");
  }
  const uint64_t window = utils::numel_of(hist.dims);
  if (window == 0 || window > kSampleMaxWindow) {
    throw std::runtime_error("lfm3.sample: history window out of range");
  }
  if (utils::numel_of(samp.dims) < kSampleParamCount) {
    throw std::runtime_error("lfm3.sample: samp needs 8 values");
  }

  const SampleParams params = {
      static_cast<uint32_t>(vocab),
      static_cast<uint32_t>(window),
      static_cast<uint32_t>(num_chunks),
      0u};
  WGPUBuffer params_buffer = graph.create_params_buffer(params);
  const uint64_t keys_bytes = vocab * sizeof(uint32_t);
  const uint64_t max_bytes = num_chunks * sizeof(uint32_t);
  const uint64_t state_bytes = 4 * sizeof(uint32_t);
  const uint64_t cand_bytes = vocab * 2 * sizeof(uint32_t);
  WGPUBuffer keys = graph.create_scratch_buffer(keys_bytes);
  WGPUBuffer chunk_max = graph.create_scratch_buffer(max_bytes);
  WGPUBuffer state = graph.create_scratch_buffer(state_bytes);
  WGPUBuffer cand = graph.create_scratch_buffer(cand_bytes);
  const uint32_t chunks = static_cast<uint32_t>(num_chunks);

  WebGPUComputeDispatchDescriptor scan;
  scan.shader_name = "lfm3_sample_scan";
  scan.bindings = {
      {keys, 0u, keys_bytes},
      {chunk_max, 0u, max_bytes},
      {state, 0u, state_bytes},
      {logits.buffer, 0u, logits.nbytes},
      {hist.buffer, 0u, hist.nbytes},
      {samp.buffer, 0u, samp.nbytes},
      {params_buffer, 0u, sizeof(SampleParams)}};
  scan.grid = {chunks, 1u};
  graph.add_compute_dispatch(scan);

  WebGPUComputeDispatchDescriptor compact;
  compact.shader_name = "lfm3_sample_compact";
  compact.bindings = {
      {cand, 0u, cand_bytes},
      {state, 0u, state_bytes},
      {keys, 0u, keys_bytes},
      {chunk_max, 0u, max_bytes},
      {samp.buffer, 0u, samp.nbytes},
      {params_buffer, 0u, sizeof(SampleParams)}};
  compact.grid = {chunks, 1u};
  graph.add_compute_dispatch(compact);

  WebGPUComputeDispatchDescriptor select;
  select.shader_name = "lfm3_sample_select";
  select.bindings = {
      {out.buffer, 0u, out.nbytes},
      {cand, 0u, cand_bytes},
      {state, 0u, state_bytes},
      {samp.buffer, 0u, samp.nbytes},
      {keys, 0u, keys_bytes},
      {chunk_max, 0u, max_bytes},
      {params_buffer, 0u, sizeof(SampleParams)}};
  select.grid = {1u, 1u};
  graph.add_compute_dispatch(select);

  graph.set_cur_dims(out_id, out.dims);
}

} // namespace

WEBGPU_REGISTER_OPERATORS {
  WEBGPU_REGISTER_OP(lfm3.sample.default, lfm3_sample_impl);
}

} // namespace executorch::backends::webgpu
