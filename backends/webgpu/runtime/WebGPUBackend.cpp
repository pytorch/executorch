/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/webgpu/runtime/WebGPUBackend.h>

#include <executorch/backends/webgpu/runtime/WebGPUDelegateHeader.h>
#include <executorch/backends/webgpu/runtime/WebGPUExecutionOptions.h>
#include <executorch/backends/webgpu/runtime/WebGPUGraph.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <executorch/backends/vulkan/serialization/schema_generated.h>

#include <executorch/runtime/backend/interface.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/exec_aten/util/tensor_util.h>
#include <executorch/runtime/platform/log.h>

#include <cstring>
#include <vector>

#include <new>

namespace executorch {
namespace backends {
namespace webgpu {

// vkgraph namespace is declared at global scope in the generated FlatBuffer
// header

using executorch::runtime::ArrayRef;
using executorch::runtime::Backend;
using executorch::runtime::BackendExecutionContext;
using executorch::runtime::BackendInitContext;
using executorch::runtime::CompileSpec;
using executorch::runtime::copy_from_default_dim_order;
using executorch::runtime::copy_to_default_dim_order;
using executorch::runtime::DelegateHandle;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::register_backend;
using executorch::runtime::resize_tensor;
using executorch::runtime::Result;
using executorch::runtime::Span;
using executorch::runtime::tensor_data_is_in_default_dim_order;

Result<WebGPUGraphConfig> parse_webgpu_graph_config(
    ArrayRef<CompileSpec> compile_specs) {
  WebGPUGraphConfig config;
  for (const CompileSpec& spec : compile_specs) {
    if (spec.key != nullptr &&
        std::strcmp(spec.key, "webgpu_token_pipeline") == 0) {
      if (spec.value.nbytes != sizeof(uint8_t) ||
          spec.value.buffer == nullptr) {
        ET_LOG(
            Error,
            "WebGPU compile option webgpu_token_pipeline must be one byte");
        return Error::DelegateInvalidCompatibility;
      }
      config.token_pipeline =
          *static_cast<const uint8_t*>(spec.value.buffer) != 0;
      continue;
    }
    if (spec.key == nullptr ||
        std::strcmp(spec.key, "webgpu_record_q4gsw_decode_route") != 0) {
      continue;
    }
    if (spec.value.nbytes != sizeof(uint8_t) || spec.value.buffer == nullptr) {
      ET_LOG(
          Error,
          "WebGPU compile option webgpu_record_q4gsw_decode_route must be "
          "exactly one byte");
      return Error::DelegateInvalidCompatibility;
    }
    config.record_q4gsw_decode_route =
        *static_cast<const uint8_t*>(spec.value.buffer) != 0;
  }
  return config;
}

bool WebGPUBackend::is_available() const {
  return true;
}

Result<DelegateHandle*> WebGPUBackend::init(
    BackendInitContext& context,
    FreeableBuffer* processed,
    ArrayRef<CompileSpec> compile_specs) const {
  Result<WebGPUGraphConfig> parsed_config =
      parse_webgpu_graph_config(compile_specs);
  if (!parsed_config.ok()) {
    return parsed_config.error();
  }
  WebGPUGraphConfig config = parsed_config.get();

  // Allocate graph on the runtime allocator
  WebGPUGraph* graph =
      context.get_runtime_allocator()->allocateInstance<WebGPUGraph>();
  if (graph == nullptr) {
    return Error::MemoryAllocationFailed;
  }
  new (graph) WebGPUGraph();

  // Parse header to locate flatbuffer and constant data
  Result<WebGPUDelegateHeader> header =
      WebGPUDelegateHeader::parse(processed->data(), processed->size());
  if (!header.ok()) {
    ET_LOG(Error, "WebGPUDelegateHeader may be corrupt");
    return header.error();
  }

  const uint8_t* buffer_start =
      reinterpret_cast<const uint8_t*>(processed->data());
  const uint8_t* flatbuffer_data = buffer_start + header->flatbuffer_offset;
  const uint8_t* constant_data = buffer_start + header->bytes_offset;

  size_t constant_data_size = header->bytes_size;
  if (constant_data_size == 0 && processed->size() > header->bytes_offset) {
    constant_data_size = processed->size() - header->bytes_offset;
  }

  flatbuffers::Verifier verifier(flatbuffer_data, header->flatbuffer_size);
  if (!vkgraph::VerifyVkGraphBuffer(verifier)) {
    ET_LOG(Error, "WebGPU delegate FlatBuffer verification failed");
    return Error::DelegateInvalidCompatibility;
  }

  // Verify FlatBuffer identifier
  if (!vkgraph::VkGraphBufferHasIdentifier(flatbuffer_data)) {
    ET_LOG(
        Error,
        "WebGPU delegate FlatBuffer identifier mismatch (expected VK00)");
    return Error::DelegateInvalidCompatibility;
  }

  // Load-time backend option (BackendOption / LoadBackendOptionsMap), keyed by
  // the registered backend name; default false. Mirrors the CoreML/XNNPACK
  // runtime-spec pattern -- no compile flag and no .pte re-export needed.
  {
    Result<bool> spec = context.get_runtime_spec<bool>("enable_f16_kv_cache");
    if (spec.ok()) {
      config.f16_kv_cache = spec.get();
    }
  }
  {
    Result<bool> spec =
        context.get_runtime_spec<bool>("enable_f16_accumulate_gemm");
    if (spec.ok()) {
      config.f16_accumulate_gemm = spec.get();
    }
  }
  {
    Result<int> spec = context.get_runtime_spec<int>("sdpa_query_tile");
    if (spec.ok()) {
      config.sdpa_query_tile = spec.get();
    }
  }

  try {
    graph->build(
        flatbuffer_data,
        constant_data,
        constant_data_size,
        context.get_named_data_map(),
        config);
  } catch (const std::exception& e) {
    ET_LOG(Error, "WebGPU graph build failed: %s", e.what());
    graph->~WebGPUGraph();
    return Error::DelegateInvalidCompatibility;
  }

  processed->Free();

  return graph;
}

Error WebGPUBackend::execute(
    BackendExecutionContext& context,
    DelegateHandle* handle,
    Span<EValue*> args) const {
  WebGPUGraph* graph = static_cast<WebGPUGraph*>(handle);
  const WebGPUExecutionOptions options = current_webgpu_execution_options();
  // WEBGPU_HOST_TIMING: per-call host phase times (inputs+resize,
  // encode+submit, wait+readback) on stderr.
  static const bool host_timing = std::getenv("WEBGPU_HOST_TIMING") != nullptr;
  using host_clock = std::chrono::steady_clock;
  const auto t_start = host_clock::now();
  auto t_resized = t_start;
  auto t_submitted = t_start;

  const size_t num_inputs = graph->input_ids().size();
  const size_t num_outputs = graph->output_ids().size();
  WebGPUGraphExecutionOptions graph_options;

  // Token pipeline protocol (in-band): samp[5] = depth d.
  // d >= 0 submits this step and returns the token of the step d calls back
  // (-1 while fewer than d+1 steps are in flight; d == 0 is synchronous).
  // d == -1 submits nothing and returns the oldest in-flight token (drain).
  // d == -2 is a plain synchronous call that copies every output (e.g. logits
  // or hidden states besides the token): in-flight steps are discarded first,
  // and the feedback id -1 is honoured. d == 0 with real ids behaves the same.
  // A single token id of -1 means: feed the previous step's GPU-sampled token.
  int pipeline_depth = 0;
  bool token_feedback = false;
  if (graph->token_pipeline()) {
    if (num_inputs < 2 || num_outputs < 1 || !args[0]->isTensor() ||
        !args[num_inputs - 1]->isTensor() || !args[num_inputs]->isTensor()) {
      ET_LOG(Error, "WebGPU token pipeline: unexpected method signature");
      return Error::InvalidArgument;
    }
    const auto& samp = args[num_inputs - 1]->toTensor();
    const auto& ids = args[0]->toTensor();
    auto& out = args[num_inputs]->toTensor();
    if (samp.scalar_type() != executorch::aten::ScalarType::Float ||
        samp.numel() < 8 ||
        ids.scalar_type() != executorch::aten::ScalarType::Long ||
        out.scalar_type() != executorch::aten::ScalarType::Long ||
        out.numel() != 1) {
      ET_LOG(
          Error,
          "WebGPU token pipeline: expected int64 ids, fp32 samp[8], int64 token");
      return Error::InvalidArgument;
    }
    pipeline_depth = static_cast<int>(samp.const_data_ptr<float>()[5]);
    token_feedback = ids.numel() == 1 && ids.const_data_ptr<int64_t>()[0] == -1;
    if (pipeline_depth == 0 && !token_feedback) {
      pipeline_depth = -2; // a synchronous call with ids: every output, like -2
    }
    if (pipeline_depth == -2) {
      try {
        while (graph->tokens_in_flight() > 0) {
          graph->pop_token();
        }
      } catch (const std::exception& e) {
        ET_LOG(Error, "WebGPU token pipeline drain failed: %s", e.what());
        return Error::Internal;
      }
    } else if (pipeline_depth < 0) {
      try {
        out.mutable_data_ptr<int64_t>()[0] =
            graph->tokens_in_flight() > 0 ? graph->pop_token() : -1;
      } catch (const std::exception& e) {
        ET_LOG(Error, "WebGPU token pipeline drain failed: %s", e.what());
        return Error::Internal;
      }
      return Error::Ok;
    }
  }

  // Copy inputs from EValue tensors to GPU buffers
  std::vector<InputData> inputs;
  inputs.reserve(num_inputs);
  std::vector<std::vector<uint8_t>> reordered_inputs;
  reordered_inputs.reserve(num_inputs);
  // Fail loud as a runtime Error so a throw never crosses the backend boundary.
  try {
    // Build the input list and, for dynamic shapes, shrink each input to its
    // live sizes before upload (mirrors Vulkan maybe_resize_input). No-op when
    // unchanged, so a static graph is byte-identical.
    for (size_t i = 0; i < num_inputs; i++) {
      // A scalar delegate input (e.g. a sym_size computed on CPU) feeds a
      // SymInt value: update its live value, nothing to upload. Mirrors the
      // Vulkan backend's SymInt inputs.
      if (args[i]->isInt()) {
        const int id = graph->input_ids()[i];
        if (graph->get_value_type(id) != WebGPUGraph::ValueType::SymInt) {
          ET_LOG(Error, "WebGPU: int input %zu is not bound to a SymInt", i);
          return Error::InvalidArgument;
        }
        graph->set_symint(id, static_cast<int32_t>(args[i]->toInt()));
        inputs.push_back({nullptr, 0, false, false});
        continue;
      }
      const auto& tensor = args[i]->toTensor();
      const bool host_is_int64 =
          tensor.scalar_type() == executorch::aten::ScalarType::Long;
      const bool host_is_fp32 =
          tensor.scalar_type() == executorch::aten::ScalarType::Float;
      const void* data = tensor.const_data_ptr();
      // The graph reads every input in the default dim order.
      if (!tensor_data_is_in_default_dim_order(tensor)) {
        reordered_inputs.emplace_back(tensor.nbytes());
        const Error e =
            copy_to_default_dim_order(tensor, reordered_inputs.back().data());
        if (e != Error::Ok) {
          ET_LOG(Error, "WebGPU: input %zu dim order copy failed", i);
          return e;
        }
        data = reordered_inputs.back().data();
      }
      inputs.push_back({data, tensor.nbytes(), host_is_int64, host_is_fp32});
      const auto sizes = tensor.sizes();
      std::vector<int64_t> new_dims(sizes.begin(), sizes.end());
      graph->resize_input(graph->input_ids()[i], new_dims);
    }
    graph->copy_inputs(inputs);
    graph->update_symints_from_inputs(inputs);
    graph->propagate_resize();
    // Resize each output EValue to its live shape so the readback length is
    // correct (mirrors Vulkan maybe_resize_output).
    for (size_t i = 0; i < num_outputs; i++) {
      const auto& cd = graph->cur_dims(graph->output_ids()[i]);
      std::vector<executorch::aten::SizesType> osizes(cd.begin(), cd.end());
      Error e = resize_tensor(
          args[num_inputs + i]->toTensor(),
          ArrayRef<executorch::aten::SizesType>(osizes.data(), osizes.size()));
      if (e != Error::Ok) {
        ET_LOG(Error, "WebGPU: output %zu resize failed", i);
        return Error::Internal;
      }
    }
    std::vector<const void*> delegate_outputs;
    delegate_outputs.reserve(num_outputs);
    for (size_t i = 0; i < num_outputs; i++) {
      delegate_outputs.push_back(
          args[num_inputs + i]->toTensor().mutable_data_ptr());
    }
    graph_options =
        resolve_webgpu_graph_execution_options(delegate_outputs, options);
    t_resized = host_clock::now();
  } catch (const std::exception& e) {
    ET_LOG(Error, "WebGPU input/output resize / copy failed: %s", e.what());
    return Error::Internal;
  }

  // Execute + read back; fail loud as a runtime Error so a throw never crosses
  // the backend boundary.
  try {
    const WebGPUExecutionPlan plan = graph->make_execution_plan(graph_options);
    if (graph->token_pipeline() && pipeline_depth >= 0) {
      graph->execute_token_step(plan, token_feedback);
      t_submitted = host_clock::now();
      int64_t token = -1;
      if (pipeline_depth == 0) {
        while (graph->tokens_in_flight() > 1) {
          graph->pop_token(); // stale steps of an undrained pipeline
        }
        token = graph->pop_token();
      } else if (
          graph->tokens_in_flight() > static_cast<size_t>(pipeline_depth)) {
        token = graph->pop_token();
      }
      args[num_inputs]->toTensor().mutable_data_ptr<int64_t>()[0] = token;
      if (host_timing) {
        fprintf(
            stderr,
            "webgpu_host_us pipeline depth=%d feedback=%d inflight=%zu submit=%.0f total=%.0f queue_writes=%zu staged_copies=%zu passes=%zu\n",
            pipeline_depth,
            token_feedback ? 1 : 0,
            graph->tokens_in_flight(),
            std::chrono::duration<double, std::micro>(t_submitted - t_start)
                .count(),
            std::chrono::duration<double, std::micro>(
                host_clock::now() - t_start)
                .count(),
            graph->last_write_stats().queue_writes,
            graph->last_write_stats().staged_copies,
            graph->last_write_stats().passes);
      }
      return Error::Ok;
    }
    graph->set_token_feedback(graph->token_pipeline() && token_feedback);
    graph->execute(plan);
    graph->set_token_feedback(false);
    t_submitted = host_clock::now();

    // Copy outputs from GPU staging buffers to EValue tensor data pointers
    std::vector<OutputData> outputs;
    outputs.reserve(num_outputs);
    std::vector<std::vector<uint8_t>> reordered_outputs(num_outputs);
    for (size_t i = 0; i < num_outputs; i++) {
      const size_t arg_idx = num_inputs + i;
      auto& tensor = args[arg_idx]->toTensor();
      const bool host_is_fp32 =
          tensor.scalar_type() == executorch::aten::ScalarType::Float;
      void* data = tensor.mutable_data_ptr();
      if (plan.copy_outputs[i] &&
          !tensor_data_is_in_default_dim_order(tensor)) {
        reordered_outputs[i].resize(tensor.nbytes());
        data = reordered_outputs[i].data();
      }
      outputs.push_back({data, tensor.nbytes(), host_is_fp32});
    }
    graph->copy_outputs(outputs, plan);
    for (size_t i = 0; i < num_outputs; i++) {
      if (!reordered_outputs[i].empty()) {
        const Error e = copy_from_default_dim_order(
            reordered_outputs[i].data(), args[num_inputs + i]->toTensor());
        if (e != Error::Ok) {
          ET_LOG(Error, "WebGPU: output %zu dim order copy failed", i);
          return e;
        }
      }
    }
  } catch (const std::exception& e) {
    ET_LOG(Error, "WebGPU execute / output copy failed: %s", e.what());
    return Error::Internal;
  }
  if (host_timing) {
    const auto us = [](auto a, auto b) {
      return std::chrono::duration<double, std::micro>(b - a).count();
    };
    fprintf(
        stderr,
        "webgpu_host_us inputs_resize=%.0f encode_submit=%.0f wait_readback=%.0f total=%.0f "
        "passes=%zu graph_copies=%zu queue_writes=%zu staged_copies=%zu skipped_writes=%zu\n",
        us(t_start, t_resized),
        us(t_resized, t_submitted),
        us(t_submitted, host_clock::now()),
        us(t_start, host_clock::now()),
        graph->last_write_stats().passes,
        graph->last_write_stats().graph_copies,
        graph->last_write_stats().queue_writes,
        graph->last_write_stats().staged_copies,
        graph->last_write_stats().skipped);
  }

  return Error::Ok;
}

void WebGPUBackend::destroy(DelegateHandle* handle) const {
  if (handle != nullptr) {
    WebGPUGraph* graph = static_cast<WebGPUGraph*>(handle);
    graph->~WebGPUGraph();
  }
}

namespace {
auto cls = WebGPUBackend();
Backend backend{"VulkanBackend", &cls};
static auto success_with_compiler = register_backend(backend);
} // namespace

} // namespace webgpu
} // namespace backends
} // namespace executorch
