/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/backends/xnnpack/runtime/XNNPACKBackend.h>
#include <executorch/backends/xnnpack/runtime/XNNWeightsCache.h>

#include <executorch/runtime/executor/pte_data_map.h>

#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/extension/testing_util/temp_file.h>
#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/schema/program_generated.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>
#ifndef _WIN32
#include <sys/resource.h>
#include <cerrno>
#include <csignal>
#endif
#include <xnnpack.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

using executorch::backends::xnnpack::PackedCacheFailure;
using executorch::backends::xnnpack::PackedCacheState;
using executorch::backends::xnnpack::delegate::PackedCacheHeapReason;
using executorch::backends::xnnpack::delegate::XNNWeightsCache;
using executorch::extension::FileDataLoader;
using executorch::extension::testing::TempFile;
using executorch::runtime::Error;
using executorch::runtime::MemoryAllocator;
using executorch::runtime::Result;
using executorch::runtime::internal::PteDataMap;

class XNNWeightsCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Creating a NamedDataMap from scratch is a little bit convoluted, so
    // we copied a lot of setup from test_pte_data_map.cpp

    // Since these tests cause ET_LOG to be called, the PAL must be initialized
    // first.
    executorch::runtime::runtime_init();

    // Create a sample Program with only named_data and segments. Technically
    // not a valid Program; only used to test the PteDataMap.
    // Create named data.
    std::array<const flatbuffers::Offset<executorch_flatbuffer::NamedData>, 2>
        named_data_arr = {
            executorch_flatbuffer::CreateNamedDataDirect(
                builder_, "weight", /*segment_index=*/0),
            executorch_flatbuffer::CreateNamedDataDirect(
                builder_, "bias", /*segment_index=*/1),
        };
    const auto named_data =
        builder_.CreateVector(named_data_arr.data(), named_data_arr.size());

    // Create segments.
    std::array<const flatbuffers::Offset<executorch_flatbuffer::DataSegment>, 2>
        segment_arr = {// @lint-ignore CLANGTIDY facebook-hte-BadArgumentComment
                       executorch_flatbuffer::CreateDataSegment(
                           builder_, /*offset=*/0, /*size=*/kSegmentSizes[0]),
                       // @lint-ignore CLANGTIDY facebook-hte-BadArgumentComment
                       executorch_flatbuffer::CreateDataSegment(
                           builder_,
                           /*offset=*/kSegmentAlignment * 2,
                           /*size=*/kSegmentSizes[1])};
    const auto segments =
        builder_.CreateVector(segment_arr.data(), segment_arr.size());

    // Create Program.
    const auto program = executorch_flatbuffer::CreateProgram(
        builder_, 0, 0, 0, 0, segments, 0, 0, named_data);

    builder_.Finish(program);
    program_ = executorch_flatbuffer::GetProgram(builder_.GetBufferPointer());

    // Create sample segment data.
    for (int i = 0; i < kSegmentSizes[0]; i++) {
      sample_data_[i] = 1;
    }
    for (int i = kSegmentOffsets[1]; i < kSegmentOffsets[1] + kSegmentSizes[1];
         i++) {
      sample_data_[i] = 2;
    }
    TempFile tf(sample_data_.data(), sizeof(sample_data_));

    // Wrap the sample data in a loader.
    Result<FileDataLoader> loader =
        FileDataLoader::from(tf.path().c_str(), kSegmentAlignment);
    ASSERT_EQ(loader.error(), Error::Ok);
    data_map_loader_ =
        std::make_unique<FileDataLoader>(std::move(loader.get()));

    Result<PteDataMap> data_map = PteDataMap::create(
        data_map_loader_.get(),
        0,
        program_->named_data(),
        program_->segments());
    ASSERT_EQ(data_map.error(), Error::Ok);
    data_map_ = std::make_unique<PteDataMap>(std::move(data_map.get()));

    memory_allocator_ = std::make_unique<MemoryAllocator>(
        memory_allocator_data_.size(), memory_allocator_data_.data());

    xnn_status status = xnn_initialize(nullptr);
    ASSERT_EQ(status, xnn_status_success);
  }

  void BuildAndRunGraphWithWeightsCache(
      XNNWeightsCache& weight_cache,
      const std::vector<size_t>& batches,
      size_t input_channels,
      size_t output_channels,
      float* input_data,
      float* output_data) {
    // Defining subgraph
    xnn_subgraph_t subgraph_ptr = nullptr;
    xnn_status status = xnn_create_subgraph(
        /*external_value_ids=*/2,
        /*flags=*/0,
        &subgraph_ptr);
    ASSERT_EQ(status, xnn_status_success);
    std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph(
        subgraph_ptr, &xnn_delete_subgraph);

    // Define tensors
    // Define input
    uint32_t input_id;
    std::vector<size_t> input_dims(batches);
    input_dims.push_back(input_channels);
    status = xnn_define_tensor_value(
        subgraph_ptr,
        xnn_datatype_fp32,
        input_dims.size(),
        input_dims.data(),
        nullptr,
        0,
        XNN_VALUE_FLAG_EXTERNAL_INPUT,
        &input_id);

    // Define weight
    uint32_t weight_id;
    Result<const uint8_t*> weight_pointer =
        weight_cache.load_unpacked_data("weight");
    ASSERT_TRUE(weight_pointer.ok());
    ASSERT_TRUE(weight_pointer.get() != nullptr);
    std::vector<size_t> weight_dims{output_channels, input_channels};
    status = xnn_define_tensor_value(
        subgraph_ptr,
        xnn_datatype_fp32,
        weight_dims.size(),
        weight_dims.data(),
        weight_pointer.get(),
        XNN_INVALID_VALUE_ID,
        0,
        &weight_id);
    ASSERT_EQ(status, xnn_status_success);

    // Define bias
    uint32_t bias_id;
    Result<const uint8_t*> bias_pointer =
        weight_cache.load_unpacked_data("bias");
    ASSERT_TRUE(bias_pointer.ok());
    std::vector<size_t> bias_dims{output_channels};
    status = xnn_define_tensor_value(
        subgraph_ptr,
        xnn_datatype_fp32,
        bias_dims.size(),
        bias_dims.data(),
        bias_pointer.get(),
        XNN_INVALID_VALUE_ID,
        0,
        &bias_id);

    // Define output tensor
    uint32_t output_id;
    std::vector<size_t> output_dims(batches);
    output_dims.push_back(output_channels);
    status = xnn_define_tensor_value(
        subgraph_ptr,
        xnn_datatype_fp32,
        output_dims.size(),
        output_dims.data(),
        nullptr,
        1,
        XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
        &output_id);

    // create xecond fully connected
    status = xnn_define_fully_connected(
        subgraph_ptr,
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        input_id,
        weight_id,
        bias_id,
        output_id,
        0);
    // Create and Pack Weights
    xnn_runtime_t runtime_ptr = nullptr;
    status = xnn_create_runtime_v3(
        subgraph_ptr, weight_cache.get(), nullptr, 0, &runtime_ptr);
    Result<std::vector<std::string>> packed_weights_added =
        weight_cache.finalize_for_runtime();
    ASSERT_TRUE(packed_weights_added.ok());
    ASSERT_EQ(packed_weights_added.get().size(), 1);
    ASSERT_EQ(packed_weights_added.get()[0], "weightbias");

    auto runtime = std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)>(
        runtime_ptr, xnn_delete_runtime);

    const std::array<xnn_external_value, 2> external = {
        xnn_external_value{0, input_data},
        xnn_external_value{1, output_data},
    };

    status = xnn_reshape_runtime(runtime.get());
    status =
        xnn_setup_runtime_v2(runtime.get(), external.size(), external.data());

    ASSERT_EQ(status, xnn_status_success);
    status = xnn_invoke_runtime(runtime.get());
    ASSERT_EQ(status, xnn_status_success);
  }

  // One "app launch": a fresh cache instance bound to cache_path loads the
  // file if it exists, packs-and-runs the graph, and persists the index.
  void RunLaunchWithCacheFile(
      const std::string& cache_path,
      std::vector<float>& output) {
    const std::vector<size_t> batches{1, 2, 3};
    const size_t num_batches = 1 * 2 * 3;
    const size_t padding = 32;
    std::vector<float> input(
        num_batches * kLaunchInputChannels + padding, 1.0f);
    output.assign(num_batches * kLaunchOutputChannels, 0.0f);

    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    ASSERT_EQ(
        cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get()),
        Error::Ok);
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        kLaunchInputChannels,
        kLaunchOutputChannels,
        input.data(),
        output.data());
    ASSERT_EQ(cache.save_packed_index(), Error::Ok);
  }

  // Two fully connected layers read the same input and "weight"; only the
  // first adds "bias", so XNNPACK packs two entries and reserves space for
  // each in turn.
  void BuildAndRunTwoPackedWeightsGraph(
      XNNWeightsCache& weight_cache,
      float* input_data,
      float* biased_output_data,
      float* unbiased_output_data) {
    xnn_subgraph_t subgraph_ptr = nullptr;
    ASSERT_EQ(
        xnn_create_subgraph(
            /*external_value_ids=*/3, /*flags=*/0, &subgraph_ptr),
        xnn_status_success);
    std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph(
        subgraph_ptr, &xnn_delete_subgraph);

    const std::vector<size_t> input_dims{1, 2, 3, kLaunchInputChannels};
    uint32_t input_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(
        xnn_define_tensor_value(
            subgraph_ptr,
            xnn_datatype_fp32,
            input_dims.size(),
            input_dims.data(),
            nullptr,
            0,
            XNN_VALUE_FLAG_EXTERNAL_INPUT,
            &input_id),
        xnn_status_success);

    Result<const uint8_t*> weight = weight_cache.load_unpacked_data("weight");
    ASSERT_TRUE(weight.ok());
    const std::vector<size_t> weight_dims{
        kLaunchOutputChannels, kLaunchInputChannels};
    uint32_t weight_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(
        xnn_define_tensor_value(
            subgraph_ptr,
            xnn_datatype_fp32,
            weight_dims.size(),
            weight_dims.data(),
            weight.get(),
            XNN_INVALID_VALUE_ID,
            0,
            &weight_id),
        xnn_status_success);

    Result<const uint8_t*> bias = weight_cache.load_unpacked_data("bias");
    ASSERT_TRUE(bias.ok());
    const std::vector<size_t> bias_dims{kLaunchOutputChannels};
    uint32_t bias_id = XNN_INVALID_VALUE_ID;
    ASSERT_EQ(
        xnn_define_tensor_value(
            subgraph_ptr,
            xnn_datatype_fp32,
            bias_dims.size(),
            bias_dims.data(),
            bias.get(),
            XNN_INVALID_VALUE_ID,
            0,
            &bias_id),
        xnn_status_success);

    const std::vector<size_t> output_dims{1, 2, 3, kLaunchOutputChannels};
    std::array<uint32_t, 2> output_ids{};
    for (uint32_t i = 0; i < output_ids.size(); ++i) {
      ASSERT_EQ(
          xnn_define_tensor_value(
              subgraph_ptr,
              xnn_datatype_fp32,
              output_dims.size(),
              output_dims.data(),
              nullptr,
              /*external_id=*/i + 1,
              XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
              &output_ids[i]),
          xnn_status_success);
    }

    const float inf = std::numeric_limits<float>::infinity();
    ASSERT_EQ(
        xnn_define_fully_connected(
            subgraph_ptr,
            -inf,
            inf,
            input_id,
            weight_id,
            bias_id,
            output_ids[0],
            0),
        xnn_status_success);
    ASSERT_EQ(
        xnn_define_fully_connected(
            subgraph_ptr,
            -inf,
            inf,
            input_id,
            weight_id,
            XNN_INVALID_VALUE_ID,
            output_ids[1],
            0),
        xnn_status_success);

    xnn_runtime_t runtime_ptr = nullptr;
    ASSERT_EQ(
        xnn_create_runtime_v3(
            subgraph_ptr, weight_cache.get(), nullptr, 0, &runtime_ptr),
        xnn_status_success);
    std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> runtime(
        runtime_ptr, xnn_delete_runtime);
    Result<std::vector<std::string>> packed_weights_added =
        weight_cache.finalize_for_runtime();
    ASSERT_TRUE(packed_weights_added.ok());
    ASSERT_EQ(packed_weights_added.get().size(), 2);

    const std::array<xnn_external_value, 3> external = {
        xnn_external_value{0, input_data},
        xnn_external_value{1, biased_output_data},
        xnn_external_value{2, unbiased_output_data},
    };
    ASSERT_EQ(xnn_reshape_runtime(runtime.get()), xnn_status_success);
    ASSERT_EQ(
        xnn_setup_runtime_v2(runtime.get(), external.size(), external.data()),
        xnn_status_success);
    ASSERT_EQ(xnn_invoke_runtime(runtime.get()), xnn_status_success);
  }

  static constexpr size_t kLaunchInputChannels = 3;
  static constexpr size_t kLaunchOutputChannels = 4;

  static constexpr size_t kQc8InputChannels = 8;
  static constexpr size_t kQc8OutputChannels = 4;
  static constexpr size_t kQc8Batch = 2;
  using Qc8Output = std::array<int8_t, kQc8Batch * kQc8OutputChannels>;

  // Runs qint8 input -> qc8 fully connected -> qint8 output on the "weight"
  // segment, one node per entry of `nodes`, all sharing the kernel value.
  // `cache == nullptr` runs without a weights cache.
  struct Qc8Node {
    const char* qualifier;
    float output_scale;
    Qc8Output* output;
  };
  void RunQc8FullyConnected(
      XNNWeightsCache* cache,
      const std::vector<Qc8Node>& nodes) {
    // "weight" is all 1s and large enough for a [4, 8] int8 kernel.
    static_assert(kQc8OutputChannels * kQc8InputChannels <= kSegmentSizes[0]);
    const std::array<float, kQc8OutputChannels> kernel_scales{
        0.5f, 0.25f, 0.125f, 0.0625f};
    std::array<int8_t, kQc8Batch * kQc8InputChannels> input;
    for (size_t i = 0; i < input.size(); i++) {
      input[i] = static_cast<int8_t>(i * 7 - 40);
    }

    xnn_subgraph_t subgraph_ptr = nullptr;
    ASSERT_EQ(
        xnn_create_subgraph(1 + nodes.size(), 0, &subgraph_ptr),
        xnn_status_success);
    std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph(
        subgraph_ptr, &xnn_delete_subgraph);

    const uint8_t* kernel = nullptr;
    // The buffer has to outlive the runtime.
    Result<executorch::runtime::FreeableBuffer> direct = cache != nullptr
        ? Result<executorch::runtime::FreeableBuffer>(Error::InvalidArgument)
        : data_map_->get_data("weight");
    if (cache != nullptr) {
      Result<const uint8_t*> loaded = cache->load_unpacked_data("weight");
      ASSERT_TRUE(loaded.ok());
      kernel = loaded.get();
    } else {
      ASSERT_TRUE(direct.ok());
      kernel = static_cast<const uint8_t*>(direct.get().data());
    }

    uint32_t input_id = XNN_INVALID_VALUE_ID;
    std::array<size_t, 2> input_dims{kQc8Batch, kQc8InputChannels};
    ASSERT_EQ(
        xnn_define_quantized_tensor_value(
            subgraph_ptr,
            xnn_datatype_qint8,
            /*zero_point=*/0,
            /*scale=*/1.0f / 64.0f,
            input_dims.size(),
            input_dims.data(),
            nullptr,
            0,
            XNN_VALUE_FLAG_EXTERNAL_INPUT,
            &input_id),
        xnn_status_success);

    uint32_t kernel_id = XNN_INVALID_VALUE_ID;
    std::array<size_t, 2> kernel_dims{kQc8OutputChannels, kQc8InputChannels};
    ASSERT_EQ(
        xnn_define_channelwise_quantized_tensor_value_v2(
            subgraph_ptr,
            xnn_datatype_qcint8,
            /*zero_point=*/0,
            kernel_scales.data(),
            kernel_dims.size(),
            /*channel_dim=*/0,
            kernel_dims.data(),
            kernel,
            XNN_INVALID_VALUE_ID,
            0,
            &kernel_id),
        xnn_status_success);

    std::vector<xnn_external_value> external = {
        xnn_external_value{0, input.data()}};
    std::array<size_t, 2> output_dims{kQc8Batch, kQc8OutputChannels};
    for (const Qc8Node& node : nodes) {
      if (cache != nullptr) {
        cache->qualify_unpacked_name(kernel, node.qualifier);
      }
      uint32_t output_id = XNN_INVALID_VALUE_ID;
      ASSERT_EQ(
          xnn_define_quantized_tensor_value(
              subgraph_ptr,
              xnn_datatype_qint8,
              /*zero_point=*/0,
              node.output_scale,
              output_dims.size(),
              output_dims.data(),
              nullptr,
              external.size(),
              XNN_VALUE_FLAG_EXTERNAL_OUTPUT,
              &output_id),
          xnn_status_success);
      ASSERT_EQ(
          xnn_define_fully_connected(
              subgraph_ptr,
              -std::numeric_limits<float>::infinity(),
              std::numeric_limits<float>::infinity(),
              input_id,
              kernel_id,
              XNN_INVALID_VALUE_ID,
              output_id,
              0),
          xnn_status_success);
      external.push_back(xnn_external_value{
          static_cast<uint32_t>(external.size()), node.output->data()});
    }

    xnn_runtime_t runtime_ptr = nullptr;
    ASSERT_EQ(
        xnn_create_runtime_v3(
            subgraph_ptr,
            cache != nullptr ? cache->get() : nullptr,
            nullptr,
            0,
            &runtime_ptr),
        xnn_status_success);
    std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> runtime(
        runtime_ptr, xnn_delete_runtime);
    if (cache != nullptr) {
      ASSERT_TRUE(cache->finalize_for_runtime().ok());
    }

    ASSERT_EQ(xnn_reshape_runtime(runtime.get()), xnn_status_success);
    ASSERT_EQ(
        xnn_setup_runtime_v2(runtime.get(), external.size(), external.data()),
        xnn_status_success);
    ASSERT_EQ(xnn_invoke_runtime(runtime.get()), xnn_status_success);
  }

  // The two output scales must give different results.
  void Qc8References(Qc8Output& coarse, Qc8Output& fine) {
    RunQc8FullyConnected(nullptr, {{"", 0.5f, &coarse}});
    RunQc8FullyConnected(nullptr, {{"", 0.0625f, &fine}});
    ASSERT_NE(coarse, fine);
  }

  // Program builder constants.
  static constexpr int kSegmentAlignment = 16;
  static constexpr std::array<int, 2> kSegmentSizes{384, 128};
  static constexpr std::array<int, 2> kSegmentOffsets{0, kSegmentAlignment * 2};
  std::array<uint8_t, 512> sample_data_;

  // Program builder.
  flatbuffers::FlatBufferBuilder builder_;
  const executorch_flatbuffer::Program* program_;

  // Data loader for the sample data.
  std::unique_ptr<FileDataLoader> data_map_loader_;

  // PteDataMap
  std::unique_ptr<PteDataMap> data_map_;

  // MemoryAllocator
  std::array<uint8_t, 200> memory_allocator_data_;
  std::unique_ptr<MemoryAllocator> memory_allocator_;
};

TEST_F(XNNWeightsCacheTest, ReusePackedWeights) {
  XNNWeightsCache weight_cache;
  size_t padding = 32;

  std::vector<size_t> batches{1, 2, 3};
  size_t num_batches = 1;
  for (size_t batch_dim : batches) {
    num_batches *= batch_dim;
  }
  size_t input_channels = 3;
  size_t output_channels = 4;
  std::vector<float> input_tensor(num_batches * input_channels + padding, 1.0f);
  std::vector<float> output_tensor(num_batches * output_channels, 0.0f);
  float* input_data = input_tensor.data();
  float* output_data = output_tensor.data();
  weight_cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  BuildAndRunGraphWithWeightsCache(
      weight_cache,
      batches,
      input_channels,
      output_channels,
      input_data,
      output_data);

  weight_cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  BuildAndRunGraphWithWeightsCache(
      weight_cache,
      batches,
      input_channels,
      output_channels,
      input_data,
      output_data);
  ASSERT_EQ(weight_cache.get_num_unpacked_data(), 0);
  weight_cache.delete_packed_data(weight_cache.get_packed_data_names());
  std::vector<std::string> packed_data_names =
      weight_cache.get_packed_data_names();
  // Packed Data Still exists because it has a ref count of 2
  ASSERT_EQ(packed_data_names.size(), 1);
  weight_cache.delete_packed_data(weight_cache.get_packed_data_names());
  packed_data_names = weight_cache.get_packed_data_names();
  ASSERT_EQ(packed_data_names.size(), 0);
}

// Same kernel bytes and scales, different output scale: the qualifier keeps
// the two packings apart.
TEST_F(XNNWeightsCacheTest, SameKernelBytesDifferentRequantizationPackApart) {
  Qc8Output ref_coarse, ref_fine, out;
  Qc8References(ref_coarse, ref_fine);

  XNNWeightsCache cache;

  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  RunQc8FullyConnected(&cache, {{"|io:coarse", 0.5f, &out}});
  ASSERT_EQ(out, ref_coarse);

  // Different output scale: packs its own weights.
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  RunQc8FullyConnected(&cache, {{"|io:fine", 0.0625f, &out}});
  ASSERT_EQ(out, ref_fine);
  ASSERT_EQ(cache.get_packed_data_names().size(), 2u);

  // A duplicate of the first node shares its entry.
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  RunQc8FullyConnected(&cache, {{"|io:coarse", 0.5f, &out}});
  ASSERT_EQ(out, ref_coarse);
  ASSERT_EQ(cache.get_packed_data_names().size(), 2u);

  // Without the qualifier the second node runs on the first one's packing.
  XNNWeightsCache unqualified;
  unqualified.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  RunQc8FullyConnected(&unqualified, {{"", 0.5f, &out}});
  ASSERT_EQ(out, ref_coarse);
  unqualified.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  RunQc8FullyConnected(&unqualified, {{"", 0.0625f, &out}});
  ASSERT_NE(out, ref_fine);
  ASSERT_EQ(unqualified.get_packed_data_names().size(), 1u);
}

// Two nodes share one kernel pointer and disagree on the qualifier: the name
// is dropped and each node gets its own unnamed packing.
TEST_F(XNNWeightsCacheTest, SharedKernelConflictingRequantizationPacksUnnamed) {
  Qc8Output ref_coarse, ref_fine, out_coarse, out_fine;
  Qc8References(ref_coarse, ref_fine);

  XNNWeightsCache cache;
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  RunQc8FullyConnected(
      &cache,
      {{"|io:coarse", 0.5f, &out_coarse}, {"|io:fine", 0.0625f, &out_fine}});
  ASSERT_EQ(out_coarse, ref_coarse);
  ASSERT_EQ(out_fine, ref_fine);
  ASSERT_EQ(cache.get_packed_data_names().size(), 2u);
  ASSERT_EQ(cache.delete_packed_data(cache.get_packed_data_names()), Error::Ok);
  ASSERT_TRUE(cache.get_packed_data_names().empty());

  // Consumers that agree share one packing.
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  RunQc8FullyConnected(
      &cache,
      {{"|io:coarse", 0.5f, &out_coarse}, {"|io:coarse", 0.5f, &out_fine}});
  ASSERT_EQ(out_coarse, ref_coarse);
  ASSERT_EQ(out_fine, ref_coarse);
  ASSERT_EQ(cache.get_packed_data_names().size(), 1u);

  // Qualified alike, the second node runs on the first one's packing.
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  RunQc8FullyConnected(
      &cache,
      {{"|io:coarse", 0.5f, &out_coarse}, {"|io:coarse", 0.0625f, &out_fine}});
  ASSERT_EQ(out_coarse, ref_coarse);
  ASSERT_NE(out_fine, ref_fine);
}

// A conflicting qualifier drops the name for the current compile only.
TEST_F(XNNWeightsCacheTest, ConflictingQualifierDropsNameForCurrentCompile) {
  XNNWeightsCache cache;
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  Result<const uint8_t*> kernel = cache.load_unpacked_data("weight");
  ASSERT_TRUE(kernel.ok());
  cache.qualify_unpacked_name(kernel.get(), "|a");
  cache.qualify_unpacked_name(kernel.get(), "|a");
  ASSERT_EQ(
      cache.get_unpacked_data_names(), std::vector<std::string>{"weight|a"});

  cache.qualify_unpacked_name(kernel.get(), "|b");
  ASSERT_TRUE(cache.get_unpacked_data_names().empty());
  ASSERT_TRUE(cache.finalize_for_runtime().ok());

  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  Result<const uint8_t*> fresh = cache.load_unpacked_data("weight");
  ASSERT_TRUE(fresh.ok());
  ASSERT_EQ(
      cache.get_unpacked_data_names(), std::vector<std::string>{"weight"});
  ASSERT_TRUE(cache.finalize_for_runtime().ok());
}

namespace {
xnn_weights_cache_look_up_key keyFor(const uint8_t* kernel) {
  xnn_weights_cache_look_up_key key{};
  key.seed = 7;
  key.kernel = kernel;
  return key;
}

size_t packUnder(
    xnn_weights_cache_provider* provider,
    const uint8_t* kernel,
    uint8_t fill,
    size_t size = 64) {
  xnn_weights_cache_look_up_key key = keyFor(kernel);
  void* space = provider->reserve_space(provider->context, size);
  memset(space, fill, size);
  return provider->look_up_or_insert(provider->context, &key, space, size);
}
} // namespace

// Different bytes under an already packed name are stored apart, and the
// name misses from then on.
TEST_F(XNNWeightsCacheTest, LookUpOrInsertStoresMismatchedPackingApart) {
  XNNWeightsCache cache;
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  xnn_weights_cache_provider* provider = cache.get();
  Result<const uint8_t*> first = cache.load_unpacked_data("weight");
  Result<const uint8_t*> second = cache.load_unpacked_data("weight");
  ASSERT_TRUE(first.ok());
  ASSERT_TRUE(second.ok());

  const size_t first_offset = packUnder(provider, first.get(), 1);
  xnn_weights_cache_look_up_key first_key = keyFor(first.get());
  ASSERT_EQ(provider->look_up(provider->context, &first_key), first_offset);

  const size_t second_offset = packUnder(provider, second.get(), 2);
  ASSERT_NE(first_offset, SIZE_MAX);
  ASSERT_NE(second_offset, SIZE_MAX);
  ASSERT_NE(first_offset, second_offset);
  ASSERT_EQ(
      *static_cast<uint8_t*>(
          provider->offset_to_addr(provider->context, first_offset)),
      1);
  ASSERT_EQ(
      *static_cast<uint8_t*>(
          provider->offset_to_addr(provider->context, second_offset)),
      2);

  ASSERT_EQ(provider->look_up(provider->context, &first_key), SIZE_MAX);
  const size_t third_offset = packUnder(provider, first.get(), 3);
  ASSERT_NE(third_offset, first_offset);
  ASSERT_NE(third_offset, second_offset);
  ASSERT_EQ(provider->look_up(provider->context, &first_key), SIZE_MAX);
  ASSERT_TRUE(cache.finalize_for_runtime().ok());
}

// A runtime that only found the conflict holds no reference on the retired
// entry; one that also uses the entry keeps it.
TEST_F(XNNWeightsCacheTest, ConflictLeavesRetiredEntryToItsUsers) {
  XNNWeightsCache cache;
  xnn_weights_cache_provider* provider = cache.get();
  auto pack_weight = [&](uint8_t fill) {
    Result<const uint8_t*> kernel = cache.load_unpacked_data("weight");
    ASSERT_TRUE(kernel.ok());
    ASSERT_NE(packUnder(provider, kernel.get(), fill), SIZE_MAX);
  };

  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  pack_weight(1);
  Result<std::vector<std::string>> holder = cache.finalize_for_runtime();
  ASSERT_TRUE(holder.ok());
  ASSERT_EQ(holder.get(), std::vector<std::string>{"weight"});

  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  pack_weight(2);
  Result<std::vector<std::string>> finder = cache.finalize_for_runtime();
  ASSERT_TRUE(finder.ok());
  ASSERT_EQ(finder.get().size(), 1u);
  ASSERT_NE(finder.get()[0], "weight");

  ASSERT_EQ(cache.delete_packed_data(holder.get()), Error::Ok);
  ASSERT_EQ(cache.get_packed_data_names(), finder.get());

  // The same runtime packs the name and then conflicts with it.
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  pack_weight(3);
  pack_weight(4);
  Result<std::vector<std::string>> both = cache.finalize_for_runtime();
  ASSERT_TRUE(both.ok());
  ASSERT_EQ(both.get().size(), 2u);
  ASSERT_NE(
      std::find(both.get().begin(), both.get().end(), "weight"),
      both.get().end());
}

// An unnamed packing is freed with the last reference of its runtime.
TEST_F(XNNWeightsCacheTest, UnnamedPackingIsOwnedByItsRuntime) {
  XNNWeightsCache cache;
  xnn_weights_cache_provider* provider = cache.get();

  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  Result<const uint8_t*> first = cache.load_unpacked_data("weight");
  ASSERT_TRUE(first.ok());
  const size_t named_offset = packUnder(provider, first.get(), 1);
  Result<std::vector<std::string>> named_runtime = cache.finalize_for_runtime();
  ASSERT_TRUE(named_runtime.ok());
  ASSERT_EQ(named_runtime.get().size(), 1u);

  // Same name, different bytes: this runtime's packing is stored unnamed.
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  Result<const uint8_t*> second = cache.load_unpacked_data("weight");
  ASSERT_TRUE(second.ok());
  const size_t unnamed_offset = packUnder(provider, second.get(), 2);
  ASSERT_NE(unnamed_offset, named_offset);
  Result<std::vector<std::string>> unnamed_runtime =
      cache.finalize_for_runtime();
  ASSERT_TRUE(unnamed_runtime.ok());
  ASSERT_FALSE(unnamed_runtime.get().empty());

  ASSERT_EQ(cache.delete_packed_data(named_runtime.get()), Error::Ok);
  ASSERT_FALSE(cache.get_packed_data_names().empty());
  ASSERT_EQ(
      *static_cast<uint8_t*>(
          provider->offset_to_addr(provider->context, unnamed_offset)),
      2);

  ASSERT_EQ(cache.delete_packed_data(unnamed_runtime.get()), Error::Ok);
  ASSERT_TRUE(cache.get_packed_data_names().empty());
}

// A bias without a name must not leave the kernel's name alone as the key:
// that is the key of the kernel packed without a bias.
TEST_F(XNNWeightsCacheTest, BiasWithoutNamePacksUnnamed) {
  XNNWeightsCache cache;
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  xnn_weights_cache_provider* provider = cache.get();
  Result<const uint8_t*> kernel = cache.load_unpacked_data("weight");
  Result<const uint8_t*> shared = cache.load_unpacked_data("bias");
  ASSERT_TRUE(kernel.ok());
  ASSERT_TRUE(shared.ok());
  cache.qualify_unpacked_name(shared.get(), "|a");
  cache.qualify_unpacked_name(shared.get(), "|b");

  const size_t without_bias = packUnder(provider, kernel.get(), 1);
  xnn_weights_cache_look_up_key without_bias_key = keyFor(kernel.get());

  const uint8_t unregistered[4] = {};
  for (const uint8_t* bias : {shared.get(), unregistered}) {
    xnn_weights_cache_look_up_key key = keyFor(kernel.get());
    key.bias = bias;
    ASSERT_EQ(provider->look_up(provider->context, &key), SIZE_MAX);
    void* space = provider->reserve_space(provider->context, 64);
    memset(space, 2, 64);
    const size_t with_bias =
        provider->look_up_or_insert(provider->context, &key, space, 64);
    ASSERT_NE(with_bias, SIZE_MAX);
    ASSERT_NE(with_bias, without_bias);
    ASSERT_EQ(provider->look_up(provider->context, &key), SIZE_MAX);
    ASSERT_EQ(
        provider->look_up(provider->context, &without_bias_key), without_bias);
  }
  ASSERT_TRUE(cache.finalize_for_runtime().ok());
}

// A packing of another length under a hit name is a mismatch too.
TEST_F(XNNWeightsCacheTest, LookUpOrInsertTreatsSizeDifferenceAsMismatch) {
  XNNWeightsCache cache;
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  xnn_weights_cache_provider* provider = cache.get();
  Result<const uint8_t*> kernel = cache.load_unpacked_data("weight");
  ASSERT_TRUE(kernel.ok());

  const size_t short_offset = packUnder(provider, kernel.get(), 1, 32);
  xnn_weights_cache_look_up_key key = keyFor(kernel.get());
  ASSERT_EQ(provider->look_up(provider->context, &key), short_offset);

  const size_t long_offset = packUnder(provider, kernel.get(), 1, 64);
  ASSERT_NE(long_offset, SIZE_MAX);
  ASSERT_NE(long_offset, short_offset);
  ASSERT_EQ(provider->look_up(provider->context, &key), SIZE_MAX);
  ASSERT_TRUE(cache.finalize_for_runtime().ok());
}

TEST_F(XNNWeightsCacheTest, ConvertedCopyIsPackedUnderItsOwnName) {
  // XNNPACK converts a weight it has no kernel for (a bf16 weight on a CPU
  // without bf16 instructions, for example), reports the copy through
  // alias_data, and packs the copy instead of the original.
  XNNWeightsCache weight_cache;
  xnn_weights_cache_t provider = weight_cache.get();
  ASSERT_NE(provider->alias_data, nullptr);
  weight_cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  Result<const uint8_t*> weight = weight_cache.load_unpacked_data("weight");
  ASSERT_EQ(weight.error(), Error::Ok);
  std::vector<uint8_t> converted(2 * kSegmentSizes[0]);
  ASSERT_EQ(
      provider->alias_data(
          provider->context,
          converted.data(),
          const_cast<uint8_t*>(weight.get())),
      xnn_status_success);

  xnn_weights_cache_look_up_key key{};
  key.kernel = converted.data();
  void* packed = provider->reserve_space(provider->context, converted.size());
  ASSERT_NE(packed, nullptr);
  ASSERT_NE(
      provider->look_up_or_insert(
          provider->context, &key, packed, converted.size()),
      SIZE_MAX);
  Result<std::vector<std::string>> names = weight_cache.finalize_for_runtime();
  ASSERT_EQ(names.error(), Error::Ok);
  EXPECT_EQ(names.get(), std::vector<std::string>{"weight.fp32"});
}

TEST_F(XNNWeightsCacheTest, PackingsWithDifferentSeedsAreReleasedSeparately) {
  // Two runtimes pack the same weight for different microkernels, so XNNPACK
  // looks it up with different seeds.
  XNNWeightsCache weight_cache;
  xnn_weights_cache_t provider = weight_cache.get();
  constexpr size_t kPackedSize = 64;
  xnn_weights_cache_look_up_key key{};

  std::array<size_t, 2> offsets{};
  std::array<std::vector<std::string>, 2> names;
  for (uint32_t i = 0; i < 2; ++i) {
    weight_cache.initialize_for_runtime(
        memory_allocator_.get(), data_map_.get());
    Result<const uint8_t*> weight = weight_cache.load_unpacked_data("weight");
    ASSERT_EQ(weight.error(), Error::Ok);
    key.kernel = weight.get();
    key.seed = i + 1;
    ASSERT_EQ(provider->look_up(provider->context, &key), SIZE_MAX);
    void* packed = provider->reserve_space(provider->context, kPackedSize);
    ASSERT_NE(packed, nullptr);
    memset(packed, key.seed, kPackedSize);
    offsets[i] = provider->look_up_or_insert(
        provider->context, &key, packed, kPackedSize);
    ASSERT_NE(offsets[i], SIZE_MAX);
    Result<std::vector<std::string>> added =
        weight_cache.finalize_for_runtime();
    ASSERT_EQ(added.error(), Error::Ok);
    ASSERT_EQ(added->size(), 1);
    names[i] = added.get();
  }

  // Releasing the first runtime's packing must keep the second one's.
  ASSERT_EQ(weight_cache.delete_packed_data(names[0]), Error::Ok);
  const auto* packed = static_cast<const uint8_t*>(
      provider->offset_to_addr(provider->context, offsets[1]));
  ASSERT_NE(packed, nullptr);
  EXPECT_EQ(packed[0], 2);

  // It is still found, by its seed only.
  weight_cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  Result<const uint8_t*> weight = weight_cache.load_unpacked_data("weight");
  ASSERT_EQ(weight.error(), Error::Ok);
  key.kernel = weight.get();
  EXPECT_EQ(provider->look_up(provider->context, &key), offsets[1]);
  key.seed = 1;
  EXPECT_EQ(provider->look_up(provider->context, &key), SIZE_MAX);

  ASSERT_EQ(weight_cache.finalize_for_runtime().error(), Error::Ok);
  ASSERT_EQ(weight_cache.delete_packed_data(names[1]), Error::Ok);
  ASSERT_EQ(weight_cache.delete_packed_data(names[1]), Error::Ok);
  EXPECT_TRUE(weight_cache.get_packed_data_names().empty());
}

TEST_F(XNNWeightsCacheTest, PackingsWithDifferentSeedsAreBothSavedToFile) {
  const std::string cache_path = std::string("/tmp/xnn_weights_cache_seeds_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());
  constexpr size_t kPackedSize = 64;

  // The first launch packs the weight for two seeds, the second one finds both.
  for (int launch = 0; launch < 2; ++launch) {
    XNNWeightsCache weight_cache;
    xnn_weights_cache_t provider = weight_cache.get();
    weight_cache.set_packed_cache_path(cache_path);
    for (uint32_t seed = 1; seed <= 2; ++seed) {
      weight_cache.initialize_for_runtime(
          memory_allocator_.get(), data_map_.get());
      Result<const uint8_t*> weight = weight_cache.load_unpacked_data("weight");
      ASSERT_EQ(weight.error(), Error::Ok);
      xnn_weights_cache_look_up_key key{};
      key.kernel = weight.get();
      key.seed = seed;
      size_t offset = provider->look_up(provider->context, &key);
      if (launch == 0) {
        ASSERT_EQ(offset, SIZE_MAX);
        void* packed = provider->reserve_space(provider->context, kPackedSize);
        ASSERT_NE(packed, nullptr);
        memset(packed, seed, kPackedSize);
        offset = provider->look_up_or_insert(
            provider->context, &key, packed, kPackedSize);
      }
      ASSERT_NE(offset, SIZE_MAX);
      const auto* packed = static_cast<const uint8_t*>(
          provider->offset_to_addr(provider->context, offset));
      EXPECT_EQ(packed[0], seed);
      ASSERT_EQ(weight_cache.finalize_for_runtime().error(), Error::Ok);
    }
    ASSERT_EQ(weight_cache.save_packed_index(), Error::Ok);
  }

  ::unlink(cache_path.c_str());
}

TEST_F(XNNWeightsCacheTest, PackingWithAnotherSeedIsSavedAfterLoad) {
  const std::string cache_path = std::string("/tmp/xnn_weights_cache_load_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());
  constexpr size_t kPackedSize = 64;

  // The first launch saves one packing. The second launch loads it, and packs
  // the weight for another seed while it is in use. The third one finds both.
  for (uint32_t launch = 1; launch <= 3; ++launch) {
    XNNWeightsCache weight_cache;
    xnn_weights_cache_t provider = weight_cache.get();
    weight_cache.set_packed_cache_path(cache_path);
    for (uint32_t seed = 1; seed <= std::min(launch, 2u); ++seed) {
      weight_cache.initialize_for_runtime(
          memory_allocator_.get(), data_map_.get());
      Result<const uint8_t*> weight = weight_cache.load_unpacked_data("weight");
      ASSERT_EQ(weight.error(), Error::Ok);
      xnn_weights_cache_look_up_key key{};
      key.kernel = weight.get();
      key.seed = seed;
      size_t offset = provider->look_up(provider->context, &key);
      if (seed == launch) {
        ASSERT_EQ(offset, SIZE_MAX);
        void* packed = provider->reserve_space(provider->context, kPackedSize);
        ASSERT_NE(packed, nullptr);
        memset(packed, seed, kPackedSize);
        offset = provider->look_up_or_insert(
            provider->context, &key, packed, kPackedSize);
      }
      ASSERT_NE(offset, SIZE_MAX);
      const auto* packed = static_cast<const uint8_t*>(
          provider->offset_to_addr(provider->context, offset));
      EXPECT_EQ(packed[0], seed);
      ASSERT_EQ(weight_cache.finalize_for_runtime().error(), Error::Ok);
    }
    ASSERT_EQ(weight_cache.save_packed_index(), Error::Ok);
  }

  ::unlink(cache_path.c_str());
}

TEST_F(XNNWeightsCacheTest, UnnamedEntryOutlivesReleaseOfNamedEntries) {
  XNNWeightsCache weight_cache;
  xnn_weights_cache_t provider = weight_cache.get();
  auto pack = [&](const void* kernel) {
    xnn_weights_cache_look_up_key key{};
    key.kernel = kernel;
    void* packed = provider->reserve_space(provider->context, 64);
    size_t offset =
        provider->look_up_or_insert(provider->context, &key, packed, 64);
    return std::make_pair(packed, offset);
  };
  auto pack_named_weight = [&](size_t* offset) {
    weight_cache.initialize_for_runtime(
        memory_allocator_.get(), data_map_.get());
    Result<const uint8_t*> weight = weight_cache.load_unpacked_data("weight");
    ASSERT_EQ(weight.error(), Error::Ok);
    *offset = pack(weight.get()).second;
  };

  // A runtime that packs a constant the cache has no name for.
  weight_cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  std::vector<uint8_t> unnamed_constant(64);
  auto [unnamed, unnamed_offset] = pack(unnamed_constant.data());
  ASSERT_EQ(weight_cache.finalize_for_runtime().error(), Error::Ok);

  // Another runtime packs a named weight and is destroyed.
  size_t named_offset = 0;
  pack_named_weight(&named_offset);
  Result<std::vector<std::string>> names = weight_cache.finalize_for_runtime();
  ASSERT_EQ(names.error(), Error::Ok);
  ASSERT_EQ(weight_cache.delete_packed_data(names.get()), Error::Ok);

  // A third runtime must not take the slot the first one still reads.
  pack_named_weight(&named_offset);
  ASSERT_EQ(weight_cache.finalize_for_runtime().error(), Error::Ok);
  EXPECT_GT(named_offset, unnamed_offset);
  EXPECT_EQ(
      provider->offset_to_addr(provider->context, unnamed_offset), unnamed);
}

#ifndef _WIN32
// full_unload does nothing on Windows, so slots are never reused there.
TEST_F(XNNWeightsCacheTest, SlotsAreReusedOnceTheCacheIsEmpty) {
  XNNWeightsCache weight_cache;
  xnn_weights_cache_t provider = weight_cache.get();
  std::vector<size_t> offsets;
  for (int runtime = 0; runtime < 2; runtime++) {
    weight_cache.initialize_for_runtime(
        memory_allocator_.get(), data_map_.get());
    Result<const uint8_t*> weight = weight_cache.load_unpacked_data("weight");
    ASSERT_EQ(weight.error(), Error::Ok);
    xnn_weights_cache_look_up_key key{};
    key.kernel = weight.get();
    void* packed = provider->reserve_space(provider->context, 64);
    offsets.push_back(
        provider->look_up_or_insert(provider->context, &key, packed, 64));
    Result<std::vector<std::string>> names =
        weight_cache.finalize_for_runtime();
    ASSERT_EQ(names.error(), Error::Ok);
    ASSERT_EQ(weight_cache.delete_packed_data(names.get()), Error::Ok);
  }
  EXPECT_EQ(offsets[1], offsets[0]);
}
#endif

TEST_F(XNNWeightsCacheTest, TakenUnpackedDataSurvivesFinalize) {
  // XNNPACK does not pack every constant it is given: PReLU slopes, for one,
  // stay as the unpacked buffer the subgraph points at. Those buffers are taken
  // out of the cache while the graph is built, and finalize_for_runtime must
  // leave them alone while still freeing the ones it packed.
  XNNWeightsCache cache;
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());

  Result<const uint8_t*> packed = cache.load_unpacked_data("weight");
  ASSERT_EQ(packed.error(), Error::Ok);
  // The index the caller would take immediately before defining the value it
  // wants to keep, which is what XNNCompiler passes down.
  size_t first_index = cache.get_num_unpacked_data();
  Result<const uint8_t*> retained_load = cache.load_unpacked_data("bias");
  ASSERT_EQ(retained_load.error(), Error::Ok);
  ASSERT_EQ(cache.get_num_unpacked_data(), first_index + 1);

  std::vector<executorch::runtime::FreeableBuffer> retained;
  cache.take_unpacked_data_from(first_index, retained);
  ASSERT_EQ(retained.size(), 1u);
  ASSERT_EQ(retained[0].size(), static_cast<size_t>(kSegmentSizes[1]));

  Result<std::vector<std::string>> names = cache.finalize_for_runtime();
  ASSERT_EQ(names.error(), Error::Ok);

  // Still readable, and still the "bias" segment, which SetUp fills with 2s.
  ASSERT_NE(retained[0].data(), nullptr);
  const uint8_t* data = static_cast<const uint8_t*>(retained[0].data());
  for (size_t i = 0; i < retained[0].size(); i++) {
    ASSERT_EQ(data[i], 2) << "byte " << i << " was freed or overwritten";
  }
}

TEST_F(XNNWeightsCacheTest, InitializeForRuntimeClearsLeftoverUnpackedData) {
  // A compile that bails out after loading a constant never reaches
  // finalize_for_runtime. This instance outlives any one model, so the next
  // initialize has to drop what the failed compile left behind.
  XNNWeightsCache cache;
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  Result<const uint8_t*> loaded = cache.load_unpacked_data("weight");
  ASSERT_EQ(loaded.error(), Error::Ok);
  ASSERT_EQ(cache.get_num_unpacked_data(), 1u);

  // No finalize_for_runtime(): this is the failed-compile path.
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  ASSERT_EQ(cache.get_num_unpacked_data(), 0u);
}

#ifndef _WIN32
// Unnamed packings never reach the cache file.
TEST_F(XNNWeightsCacheTest, UnnamedPackingStaysOutOfCacheFile) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_unnamed_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());
  std::vector<std::string> names;
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    xnn_weights_cache_provider* provider = cache.get();
    Result<const uint8_t*> bias = cache.load_unpacked_data("bias");
    ASSERT_TRUE(bias.ok());
    ASSERT_NE(packUnder(provider, bias.get(), 1), SIZE_MAX);
    std::array<uint8_t, 64> inline_kernel{};
    xnn_weights_cache_look_up_key inline_key = keyFor(inline_kernel.data());
    ASSERT_EQ(provider->look_up(provider->context, &inline_key), SIZE_MAX);
    ASSERT_NE(packUnder(provider, inline_kernel.data(), 2), SIZE_MAX);
    Result<std::vector<std::string>> finalized = cache.finalize_for_runtime();
    ASSERT_TRUE(finalized.ok());
    ASSERT_EQ(finalized.get().size(), 2u);
    names = finalized.get();
  }
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    std::vector<std::string> loaded = cache.get_packed_data_names();
    ASSERT_EQ(loaded.size(), 1u);
    ASSERT_EQ(loaded[0], "bias");
    xnn_weights_cache_provider* provider = cache.get();
    Result<const uint8_t*> bias = cache.load_unpacked_data("bias");
    ASSERT_TRUE(bias.ok());
    xnn_weights_cache_look_up_key key = keyFor(bias.get());
    ASSERT_NE(provider->look_up(provider->context, &key), SIZE_MAX);
    ASSERT_TRUE(cache.finalize_for_runtime().ok());
  }
  ::unlink(cache_path.c_str());
}

// A retired name stays out of the cache file. The second, clean entry keeps
// the index from being empty.
TEST_F(XNNWeightsCacheTest, MismatchedPackingNameStaysOutOfCacheFile) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_conflict_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    xnn_weights_cache_provider* provider = cache.get();
    Result<const uint8_t*> kernel = cache.load_unpacked_data("weight");
    ASSERT_TRUE(kernel.ok());
    Result<const uint8_t*> bias = cache.load_unpacked_data("bias");
    ASSERT_TRUE(bias.ok());
    ASSERT_NE(packUnder(provider, bias.get(), 4), SIZE_MAX);
    ASSERT_NE(packUnder(provider, kernel.get(), 1), SIZE_MAX);
    ASSERT_NE(packUnder(provider, kernel.get(), 2), SIZE_MAX);
    // A miss on the retired name is booked as ConflictedName.
    xnn_weights_cache_look_up_key key = keyFor(kernel.get());
    ASSERT_EQ(provider->look_up(provider->context, &key), SIZE_MAX);
    ASSERT_NE(packUnder(provider, kernel.get(), 3), SIZE_MAX);
    const auto stats = cache.stats();
    EXPECT_EQ(
        stats.heap_bytes_by_reason[static_cast<size_t>(
            PackedCacheHeapReason::ConflictedName)],
        64);
    EXPECT_EQ(
        stats.heap_bytes_by_reason[static_cast<size_t>(
            PackedCacheHeapReason::UnnamedConstant)],
        0);
    // A packing without a look_up of its own is not booked under it.
    std::array<uint8_t, 64> other_kernel{};
    ASSERT_NE(packUnder(provider, other_kernel.data(), 5), SIZE_MAX);
    EXPECT_EQ(
        cache.stats().heap_bytes_by_reason[static_cast<size_t>(
            PackedCacheHeapReason::ConflictedName)],
        64);
    ASSERT_TRUE(cache.finalize_for_runtime().ok());
  }
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    ASSERT_EQ(cache.get_packed_data_names(), std::vector<std::string>{"bias"});
    xnn_weights_cache_provider* provider = cache.get();
    Result<const uint8_t*> kernel = cache.load_unpacked_data("weight");
    ASSERT_TRUE(kernel.ok());
    xnn_weights_cache_look_up_key key = keyFor(kernel.get());
    ASSERT_EQ(provider->look_up(provider->context, &key), SIZE_MAX);
    Result<const uint8_t*> bias = cache.load_unpacked_data("bias");
    ASSERT_TRUE(bias.ok());
    xnn_weights_cache_look_up_key bias_key = keyFor(bias.get());
    const size_t bias_offset = provider->look_up(provider->context, &bias_key);
    ASSERT_NE(bias_offset, SIZE_MAX);
    ASSERT_EQ(
        *static_cast<uint8_t*>(
            provider->offset_to_addr(provider->context, bias_offset)),
        4);
    ASSERT_TRUE(cache.finalize_for_runtime().ok());
  }
  ::unlink(cache_path.c_str());
}

// Verify pack-and-run works when packed weight allocations go to a
// MAP_SHARED file instead of heap. The cache path is unique per test so
// flock won't collide.
TEST_F(XNNWeightsCacheTest, PackedWeightsToMmapFile) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_test_") +
      std::to_string(::getpid()) + ".packed_cache";
  // Ensure cleanup if a previous run left a file behind.
  ::unlink(cache_path.c_str());

  XNNWeightsCache weight_cache;
  weight_cache.set_packed_cache_path(cache_path);

  std::vector<size_t> batches{1, 2, 3};
  size_t num_batches = 1;
  for (size_t batch_dim : batches) {
    num_batches *= batch_dim;
  }
  size_t input_channels = 3;
  size_t output_channels = 4;
  size_t padding = 32;
  std::vector<float> input_tensor(num_batches * input_channels + padding, 1.0f);
  std::vector<float> output_tensor(num_batches * output_channels, 0.0f);

  weight_cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  BuildAndRunGraphWithWeightsCache(
      weight_cache,
      batches,
      input_channels,
      output_channels,
      input_tensor.data(),
      output_tensor.data());

  // The cache file should have been created and contain packed weight bytes.
  struct stat st {};
  ASSERT_EQ(::stat(cache_path.c_str(), &st), 0);
  ASSERT_GT(st.st_size, 0);

  // delete_packed_data on entries that have been persisted to disk
  // (from_load=true after the auto-save in finalize_for_runtime) is a
  // ref_count decrement, not a metadata erase. The entries remain so a
  // subsequent loadModel can look them up without re-packing — matches
  // production semantics where cache survives unload/reload.
  weight_cache.delete_packed_data(weight_cache.get_packed_data_names());
  ASSERT_GT(weight_cache.get_packed_data_names().size(), 0);

  ::unlink(cache_path.c_str());
}

// A second XNNWeightsCache pointing at the same cache file while the first
// one still holds it must not corrupt the first instance's mmaps. The
// second one falls back to heap and runs to completion.
TEST_F(XNNWeightsCacheTest, PackedWeightsMmapPathLockCollision) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_collision_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  XNNWeightsCache cache_a;
  cache_a.set_packed_cache_path(cache_path);
  cache_a.initialize_for_runtime(memory_allocator_.get(), data_map_.get());

  // Second cache holding the same path before cache_a is destroyed.
  XNNWeightsCache cache_b;
  cache_b.set_packed_cache_path(cache_path);
  // Must not throw / abort — should log and fall back to heap.
  Error err =
      cache_b.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  ASSERT_EQ(err, Error::Ok);

  ::unlink(cache_path.c_str());
}

// Verify load_packed_cache produces byte-identical inference results to
// a fresh build of the same graph. Guards against weight pointers being
// mis-mapped after cache load.
TEST_F(XNNWeightsCacheTest, SaveAndLoad_PreservesInferenceOutput) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_output_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  std::vector<size_t> batches{1, 2, 3};
  size_t input_channels = 3;
  size_t output_channels = 4;
  size_t num_batches = 1 * 2 * 3;
  size_t padding = 32;
  std::vector<float> input_tensor(num_batches * input_channels + padding, 1.0f);

  // Run 1: no cache file (pure heap pack).
  std::vector<float> output_baseline(num_batches * output_channels, 0.0f);
  {
    XNNWeightsCache cache;
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input_tensor.data(),
        output_baseline.data());
  }

  // Run 2: file-backed mmap path, save trailer.
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    std::vector<float> output_write(num_batches * output_channels, 0.0f);
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input_tensor.data(),
        output_write.data());
    ASSERT_EQ(cache.save_packed_index(), Error::Ok);
    EXPECT_EQ(output_write, output_baseline);
  }

  // Run 3: fresh instance loads from disk; output must match.
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    ASSERT_GT(cache.get_packed_data_names().size(), 0u);
    std::vector<float> output_load(num_batches * output_channels, 0.0f);
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input_tensor.data(),
        output_load.data());
    EXPECT_EQ(output_load, output_baseline);
  }

  ::unlink(cache_path.c_str());
}

// Corrupted cache file must not crash; load_packed_cache returns false and
// the next init falls through to the fresh-build path that overwrites it.
TEST_F(XNNWeightsCacheTest, LoadPackedCache_RejectsCorruptTrailer) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_corrupt_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  // Write a file with valid size but garbage trailer.
  {
    std::ofstream f(cache_path, std::ios::binary);
    std::vector<char> garbage(1024, '\xCC');
    f.write(garbage.data(), garbage.size());
  }

  XNNWeightsCache cache;
  cache.set_packed_cache_path(cache_path);
  // Must not crash; load returns false → falls through to fresh build.
  Error err =
      cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  ASSERT_EQ(err, Error::Ok);

  // Fresh build still works.
  std::vector<size_t> batches{1, 2, 3};
  size_t input_channels = 3;
  size_t output_channels = 4;
  size_t num_batches = 1 * 2 * 3;
  size_t padding = 32;
  std::vector<float> input(num_batches * input_channels + padding, 1.0f);
  std::vector<float> output(num_batches * output_channels, 0.0f);
  BuildAndRunGraphWithWeightsCache(
      cache,
      batches,
      input_channels,
      output_channels,
      input.data(),
      output.data());

  ::unlink(cache_path.c_str());
}

// Repeated init+run+save cycles on the same file must not grow the cache
// file. Guards against the regression where each PTE init re-packed weights
// and appended a fresh copy (+500 MB per inference observed in production).
TEST_F(XNNWeightsCacheTest, MultiSessionLoad_DoesNotGrowCacheFile) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_nogrow_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  std::vector<size_t> batches{1, 2, 3};
  size_t input_channels = 3;
  size_t output_channels = 4;
  size_t num_batches = 1 * 2 * 3;
  size_t padding = 32;
  std::vector<float> input(num_batches * input_channels + padding, 1.0f);
  std::vector<float> output(num_batches * output_channels, 0.0f);

  // Cycle 1: fresh write of cache.
  off_t size_after_first_save = 0;
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input.data(),
        output.data());
    ASSERT_EQ(cache.save_packed_index(), Error::Ok);
    struct stat st {};
    ASSERT_EQ(::stat(cache_path.c_str(), &st), 0);
    size_after_first_save = st.st_size;
    ASSERT_GT(size_after_first_save, 0);
  }

  // Cycle 2: fresh instance loads from disk, runs, saves. No new weights
  // were packed → file must be byte-for-byte identical in length.
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    ASSERT_GT(cache.get_packed_data_names().size(), 0u);
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input.data(),
        output.data());
    ASSERT_EQ(cache.save_packed_index(), Error::Ok);
  }
  {
    struct stat st {};
    ASSERT_EQ(::stat(cache_path.c_str(), &st), 0);
    EXPECT_EQ(st.st_size, size_after_first_save);
  }

  // Cycle 3: simulate PTE destroy + recreate inside the same instance.
  // delete_packed_data on from_load entries must not erase metadata, so
  // the second init's look_up still hits → no new file append.
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input.data(),
        output.data());
    cache.delete_packed_data(cache.get_packed_data_names());
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input.data(),
        output.data());
    ASSERT_EQ(cache.save_packed_index(), Error::Ok);
  }
  {
    struct stat st {};
    ASSERT_EQ(::stat(cache_path.c_str(), &st), 0);
    EXPECT_EQ(st.st_size, size_after_first_save);
  }

  ::unlink(cache_path.c_str());
}

// After loading from disk, delete_packed_data must skip from_load entries
// so the next init still hits the cache. Bug would re-pack weights from
// scratch each time the backend destroys + recreates a delegate.
TEST_F(
    XNNWeightsCacheTest,
    DeletePackedData_OnFromLoadEntries_PreservesMetadata) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_fromload_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  std::vector<size_t> batches{1, 2, 3};
  size_t input_channels = 3;
  size_t output_channels = 4;
  size_t num_batches = 1 * 2 * 3;
  size_t padding = 32;
  std::vector<float> input(num_batches * input_channels + padding, 1.0f);
  std::vector<float> output(num_batches * output_channels, 0.0f);

  // Seed the cache file.
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input.data(),
        output.data());
    ASSERT_EQ(cache.save_packed_index(), Error::Ok);
  }

  // Fresh instance: all populated entries are from_load=true.
  XNNWeightsCache cache;
  cache.set_packed_cache_path(cache_path);
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  size_t loaded_count = cache.get_packed_data_names().size();
  ASSERT_GT(loaded_count, 0u);

  BuildAndRunGraphWithWeightsCache(
      cache,
      batches,
      input_channels,
      output_channels,
      input.data(),
      output.data());

  // Repeated delete must never erase from_load entries — contrast with
  // ReusePackedWeights where two delete calls drop the count to 0.
  for (int i = 0; i < 5; ++i) {
    cache.delete_packed_data(cache.get_packed_data_names());
    EXPECT_EQ(cache.get_packed_data_names().size(), loaded_count)
        << "from_load entries should survive delete; iteration " << i;
  }

  ::unlink(cache_path.c_str());
}

// A model with multiple PTE/method delegates initializes the cache
// sequentially before any one is destroyed. The second PTE's init must
// see the first PTE's packed entries already in the map → look_up hits,
// no new reserve_space, file does not grow per PTE.
TEST_F(XNNWeightsCacheTest, MultiplePTEsInSameInstance_NoFileGrowth) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_multipte_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  std::vector<size_t> batches{1, 2, 3};
  size_t input_channels = 3;
  size_t output_channels = 4;
  size_t num_batches = 1 * 2 * 3;
  size_t padding = 32;
  std::vector<float> input(num_batches * input_channels + padding, 1.0f);
  std::vector<float> out_pte1(num_batches * output_channels, 0.0f);
  std::vector<float> out_pte2(num_batches * output_channels, 0.0f);

  XNNWeightsCache cache;
  cache.set_packed_cache_path(cache_path);

  // PTE 1: fresh pack + save.
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  BuildAndRunGraphWithWeightsCache(
      cache,
      batches,
      input_channels,
      output_channels,
      input.data(),
      out_pte1.data());
  ASSERT_EQ(cache.save_packed_index(), Error::Ok);

  off_t size_after_pte1 = 0;
  {
    struct stat st {};
    ASSERT_EQ(::stat(cache_path.c_str(), &st), 0);
    size_after_pte1 = st.st_size;
    ASSERT_GT(size_after_pte1, 0);
  }
  size_t names_after_pte1 = cache.get_packed_data_names().size();
  ASSERT_GT(names_after_pte1, 0u);

  // PTE 2: sibling delegate, NO destroy between. look_up must hit the
  // entry from PTE 1 → no new reserve_space → file size unchanged after
  // save.
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  BuildAndRunGraphWithWeightsCache(
      cache,
      batches,
      input_channels,
      output_channels,
      input.data(),
      out_pte2.data());
  ASSERT_EQ(cache.save_packed_index(), Error::Ok);

  {
    struct stat st {};
    ASSERT_EQ(::stat(cache_path.c_str(), &st), 0);
    EXPECT_EQ(st.st_size, size_after_pte1)
        << "PTE 2 with same weights must not append to the cache file";
  }
  EXPECT_EQ(cache.get_packed_data_names().size(), names_after_pte1);

  // Both PTEs produced the same output for the same input (correctness).
  EXPECT_EQ(out_pte1, out_pte2);

  // PTE 3: third sibling. Still no growth.
  std::vector<float> out_pte3(num_batches * output_channels, 0.0f);
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  BuildAndRunGraphWithWeightsCache(
      cache,
      batches,
      input_channels,
      output_channels,
      input.data(),
      out_pte3.data());
  ASSERT_EQ(cache.save_packed_index(), Error::Ok);
  {
    struct stat st {};
    ASSERT_EQ(::stat(cache_path.c_str(), &st), 0);
    EXPECT_EQ(st.st_size, size_after_pte1);
  }
  EXPECT_EQ(out_pte3, out_pte1);

  ::unlink(cache_path.c_str());
}

namespace {

// Little-endian decode helpers matching XNNWeightsCache's on-disk format.
uint32_t read_le_u32(const uint8_t* p) {
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    v |= static_cast<uint32_t>(p[i]) << (8 * i);
  }
  return v;
}
uint64_t read_le_u64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(p[i]) << (8 * i);
  }
  return v;
}
void write_le_u32(std::ostream& f, uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    char b = static_cast<char>((v >> (8 * i)) & 0xff);
    f.write(&b, 1);
  }
}
void write_le_u64(std::ostream& f, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    char b = static_cast<char>((v >> (8 * i)) & 0xff);
    f.write(&b, 1);
  }
}

// Locate the 4-byte seed field of the first index entry by walking the
// footer [index_start:u64][entry_count:u32][magic:u32][version:u32] at the
// end of the file, then the entry record
// [name_len:u32][name][file_offset:u64][data_size:u64][seed:u32].
// Returns 0 when the file is too small or carries no entries.
size_t find_first_entry_seed_offset(std::istream& f) {
  f.seekg(0, std::ios::end);
  const size_t file_size = f.tellg();
  if (file_size < 24) {
    return 0;
  }
  uint8_t footer[20];
  f.seekg(file_size - 20);
  f.read(reinterpret_cast<char*>(footer), 20);
  if (read_le_u32(footer + 8) == 0) {
    return 0;
  }
  const uint64_t index_start = read_le_u64(footer);
  f.seekg(index_start);
  uint8_t name_len_buf[4];
  f.read(reinterpret_cast<char*>(name_len_buf), 4);
  return index_start + 4 + read_le_u32(name_len_buf) + 8 + 8;
}

uint32_t read_first_entry_seed(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  const size_t seed_offset = find_first_entry_seed_offset(f);
  if (seed_offset == 0) {
    return 0;
  }
  uint8_t seed_buf[4];
  f.seekg(seed_offset);
  f.read(reinterpret_cast<char*>(seed_buf), 4);
  return read_le_u32(seed_buf);
}

void write_first_entry_seed(const std::string& path, uint32_t seed) {
  std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
  const size_t seed_offset = find_first_entry_seed_offset(f);
  if (seed_offset == 0) {
    return;
  }
  f.seekp(seed_offset);
  write_le_u32(f, seed);
}

off_t file_size_of(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 ? st.st_size : -1;
}

// Caps the size any file this process writes can grow to, as a full disk
// would. SIGXFSZ is ignored so a write past the cap fails with EFBIG instead
// of ending the process.
class ScopedFileSizeLimit {
 public:
  explicit ScopedFileSizeLimit(rlim_t limit) {
    previous_handler_ = std::signal(SIGXFSZ, SIG_IGN);
    if (::getrlimit(RLIMIT_FSIZE, &previous_) == 0) {
      const rlimit capped{limit, previous_.rlim_max};
      applied_ = ::setrlimit(RLIMIT_FSIZE, &capped) == 0;
    }
  }
  ~ScopedFileSizeLimit() {
    if (applied_) {
      ::setrlimit(RLIMIT_FSIZE, &previous_);
    }
    std::signal(SIGXFSZ, previous_handler_);
  }
  ScopedFileSizeLimit(const ScopedFileSizeLimit&) = delete;
  ScopedFileSizeLimit& operator=(const ScopedFileSizeLimit&) = delete;

  bool applied() const {
    return applied_;
  }

 private:
  rlimit previous_{};
  void (*previous_handler_)(int){};
  bool applied_{false};
};

} // namespace

// A cache file written by older code (kCacheVersion=1) carries no per-entry
// seed field. Loading such a file with the current schema would yield
// entries with seed=0 and mismatch every fresh look_up. The version bump
// must reject it outright so the next init re-packs from scratch.
TEST_F(XNNWeightsCacheTest, LoadPackedCache_RejectsV1Format) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_v1_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  // v1 layout: 64 bytes of dummy data, then 20-byte footer with version=1.
  {
    std::ofstream f(cache_path, std::ios::binary);
    std::vector<char> data(64, 0);
    f.write(data.data(), data.size());
    write_le_u64(f, 64); // index_start
    write_le_u32(f, 0); // entry_count
    write_le_u32(f, 0x58505743); // kCacheMagic "XPWC"
    write_le_u32(f, 1); // OLD kCacheVersion = 1
  }

  XNNWeightsCache cache;
  cache.set_packed_cache_path(cache_path);
  Error err =
      cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  ASSERT_EQ(err, Error::Ok);
  // Version mismatch → load_packed_cache returned false → no entries.
  EXPECT_EQ(cache.get_packed_data_names().size(), 0u);

  ::unlink(cache_path.c_str());
}

// Verify save_packed_index writes the current schema version footer and embeds
// a 4-byte seed field in each entry record. Guards against future refactors
// silently dropping the seed write.
TEST_F(XNNWeightsCacheTest, SavePackedIndex_EntryFormatIncludesSeed) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_format_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  std::vector<size_t> batches{1, 2, 3};
  size_t input_channels = 3;
  size_t output_channels = 4;
  size_t num_batches = 1 * 2 * 3;
  size_t padding = 32;
  std::vector<float> input(num_batches * input_channels + padding, 1.0f);
  std::vector<float> output(num_batches * output_channels, 0.0f);

  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input.data(),
        output.data());
    ASSERT_EQ(cache.save_packed_index(), Error::Ok);
  }

  // Parse footer at file_size - 20.
  std::ifstream f(cache_path, std::ios::binary);
  ASSERT_TRUE(f.is_open());
  f.seekg(0, std::ios::end);
  size_t file_size = f.tellg();
  ASSERT_GE(file_size, 24u);

  uint8_t footer[20];
  f.seekg(file_size - 20);
  f.read(reinterpret_cast<char*>(footer), 20);
  uint32_t magic = read_le_u32(footer + 12);
  uint32_t version = read_le_u32(footer + 16);
  EXPECT_EQ(magic, 0x58505743u);
  EXPECT_EQ(version, 3u);

  // Walk first entry:
  // [name_len:u32][name][file_offset:u64][data_size:u64][seed:u32]
  uint64_t index_start = read_le_u64(footer);
  uint32_t entry_count = read_le_u32(footer + 8);
  ASSERT_GT(entry_count, 0u);

  f.seekg(index_start);
  uint8_t name_len_buf[4];
  f.read(reinterpret_cast<char*>(name_len_buf), 4);
  uint32_t name_len = read_le_u32(name_len_buf);

  // The seed field sits at index_start + 4 + name_len + 8 + 8.
  f.seekg(index_start + 4 + name_len + 8 + 8);
  uint8_t seed_buf[4];
  f.read(reinterpret_cast<char*>(seed_buf), 4);
  // XNNPACK ukernel seeds are non-zero in practice. The signal here is
  // simply that 4 well-formed bytes follow the size field — confirming
  // the new entry layout was written, not the legacy 16-byte tail.
  uint32_t stored_seed = read_le_u32(seed_buf);
  EXPECT_NE(stored_seed, 0u);

  ::unlink(cache_path.c_str());
}

// After loading a cache file whose entry seed has been tampered with
// (simulating an XNNPACK upgrade where the same ukernel now emits a
// different seed), the next inference must produce correct output. Either
// look_up's seed check or look_up_or_insert's memcmp fallback drives the
// re-pack; this test exercises the end-to-end safety net.
TEST_F(
    XNNWeightsCacheTest,
    LoadPackedCache_CorruptedSeed_ProducesCorrectOutput) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_badseed_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  std::vector<size_t> batches{1, 2, 3};
  size_t input_channels = 3;
  size_t output_channels = 4;
  size_t num_batches = 1 * 2 * 3;
  size_t padding = 32;
  std::vector<float> input(num_batches * input_channels + padding, 1.0f);

  // Baseline: fresh pack, heap-only, no cache file.
  std::vector<float> baseline(num_batches * output_channels, 0.0f);
  {
    XNNWeightsCache cache;
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input.data(),
        baseline.data());
  }

  // Write a valid cache file.
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    std::vector<float> out(num_batches * output_channels, 0.0f);
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input.data(),
        out.data());
    ASSERT_EQ(cache.save_packed_index(), Error::Ok);
  }

  // Corrupt the seed field of the first entry to a value no real ukernel
  // would emit (0xDEADBEEF).
  write_first_entry_seed(cache_path, 0xDEADBEEFu);
  ASSERT_EQ(read_first_entry_seed(cache_path), 0xDEADBEEFu);

  // Reload and run. Output must still match baseline.
  std::vector<float> after_corruption(num_batches * output_channels, 0.0f);
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
    ASSERT_GT(cache.get_packed_data_names().size(), 0u);
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        input_channels,
        output_channels,
        input.data(),
        after_corruption.data());
  }

  EXPECT_EQ(after_corruption, baseline);

  ::unlink(cache_path.c_str());
}

// An XNNPACK upgrade changes the per-ukernel seed, so every loaded entry
// misses look_up and is re-packed. That re-pack must land in the cache file,
// not on the heap: only the file-backed path lets save_packed_index write
// back the refreshed seed. On the heap path the file keeps the stale seed
// and the same re-pack repeats into anonymous dirty memory every launch.
TEST_F(XNNWeightsCacheTest, SeedMismatch_RepackIsPersistedToFile) {
  const std::string cache_path = std::string("/tmp/xnn_weights_cache_reseed_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  std::vector<float> output;
  RunLaunchWithCacheFile(cache_path, output);
  const off_t size_after_first_launch = file_size_of(cache_path);
  ASSERT_GT(size_after_first_launch, 0);

  const uint32_t real_seed = read_first_entry_seed(cache_path);
  ASSERT_NE(real_seed, 0u);

  // Simulate the upgrade: the persisted seed no longer matches what the
  // current ukernel reports for the same weights.
  write_first_entry_seed(cache_path, 0xDEADBEEFu);
  ASSERT_EQ(read_first_entry_seed(cache_path), 0xDEADBEEFu);

  std::vector<float> output_after_upgrade;
  RunLaunchWithCacheFile(cache_path, output_after_upgrade);

  EXPECT_EQ(read_first_entry_seed(cache_path), real_seed)
      << "seed-mismatch re-pack must be written back to the cache file";
  EXPECT_GT(file_size_of(cache_path), size_after_first_launch)
      << "the re-packed weights must be appended to the file, not left on heap";
  EXPECT_EQ(output_after_upgrade, output);

  ::unlink(cache_path.c_str());
}

// The point of persisting the re-pack is convergence: exactly one launch
// pays for the rebuild, and every launch after it is a plain cache hit —
// no new packing, no file growth. Before the fix each launch re-packed into
// heap and the file never stopped being stale.
TEST_F(XNNWeightsCacheTest, SeedMismatch_CacheConvergesAfterOneRebuild) {
  const std::string cache_path =
      std::string("/tmp/xnn_weights_cache_converge_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  std::vector<float> baseline;
  RunLaunchWithCacheFile(cache_path, baseline);
  const uint32_t real_seed = read_first_entry_seed(cache_path);
  ASSERT_NE(real_seed, 0u);

  write_first_entry_seed(cache_path, 0xDEADBEEFu);

  // Rebuild launch: absorbs the one-time re-pack.
  std::vector<float> output;
  RunLaunchWithCacheFile(cache_path, output);
  const off_t size_after_rebuild = file_size_of(cache_path);
  ASSERT_GT(size_after_rebuild, 0);

  // Steady state: three more launches must be pure hits.
  for (int launch = 0; launch < 3; ++launch) {
    RunLaunchWithCacheFile(cache_path, output);
    EXPECT_EQ(file_size_of(cache_path), size_after_rebuild)
        << "cache did not converge; launch " << launch << " re-packed";
    EXPECT_EQ(read_first_entry_seed(cache_path), real_seed);
    EXPECT_EQ(output, baseline);
  }

  ::unlink(cache_path.c_str());
}

// save_packed_index must be a true no-op when no new reserve_space happened
// since the last save — same content but writing would still bump mtime,
// making the cache file look modified on every model load.
TEST_F(XNNWeightsCacheTest, SavePackedIndex_NoNewReserves_IsNoOp) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_noop_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  std::vector<size_t> batches{1, 2, 3};
  size_t input_channels = 3;
  size_t output_channels = 4;
  size_t num_batches = 1 * 2 * 3;
  size_t padding = 32;
  std::vector<float> input(num_batches * input_channels + padding, 1.0f);
  std::vector<float> output(num_batches * output_channels, 0.0f);

  // Seed cache + first save.
  XNNWeightsCache cache;
  cache.set_packed_cache_path(cache_path);
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  BuildAndRunGraphWithWeightsCache(
      cache,
      batches,
      input_channels,
      output_channels,
      input.data(),
      output.data());
  ASSERT_EQ(cache.save_packed_index(), Error::Ok);

  // Force an old mtime so any real write is detectable as a forward jump,
  // without relying on wall-clock granularity / sleep (sleeps are flaky and
  // forbidden by lint).
  const struct timespec old_times[2] = {
      {1000000, 0}, // atime
      {1000000, 0}, // mtime
  };
  ASSERT_EQ(::utimensat(AT_FDCWD, cache_path.c_str(), old_times, 0), 0);

  struct stat st_before {};
  ASSERT_EQ(::stat(cache_path.c_str(), &st_before), 0);

  // Second save with no intervening reserve_space → no-op short-circuit.
  ASSERT_EQ(cache.save_packed_index(), Error::Ok);

  struct stat st_after {};
  ASSERT_EQ(::stat(cache_path.c_str(), &st_after), 0);
  EXPECT_EQ(st_before.st_size, st_after.st_size);
  EXPECT_EQ(st_before.st_mtime, st_after.st_mtime);

  ::unlink(cache_path.c_str());
}

// Stress test for gjcomer's V6 review concern: concurrent
// `set_packed_cache_path` + `save_packed_index` against the shared cache
// must not crash or leave the on-disk file inconsistent under the lock
// discipline that XNNPACKBackend uses (single mutex around the cache).
// This does NOT exercise concurrent runtime creation — XNNPACK's runtime
// init itself is not thread-safe and would require XNNPACKBackend
// machinery to test properly.
TEST_F(XNNWeightsCacheTest, ConcurrentOptionsAndSave_NoCrash_FileStable) {
  std::string cache_path = std::string("/tmp/xnn_weights_cache_concurrent_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  // Seed a populated cache + initial save so subsequent save_packed_index
  // calls hit the no-op short-circuit path (the case most prone to race).
  std::vector<size_t> batches{1, 2, 3};
  size_t input_channels = 3;
  size_t output_channels = 4;
  size_t num_batches = 1 * 2 * 3;
  size_t padding = 32;
  std::vector<float> input(num_batches * input_channels + padding, 1.0f);
  std::vector<float> output(num_batches * output_channels, 0.0f);
  XNNWeightsCache cache;
  cache.set_packed_cache_path(cache_path);
  cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get());
  BuildAndRunGraphWithWeightsCache(
      cache,
      batches,
      input_channels,
      output_channels,
      input.data(),
      output.data());
  ASSERT_EQ(cache.save_packed_index(), Error::Ok);

  struct stat st_baseline {};
  ASSERT_EQ(::stat(cache_path.c_str(), &st_baseline), 0);

  // Lock discipline matches XNNPACKBackend's `weights_cache_mutex_`: every
  // cache mutation is serialized. Threads spam set_packed_cache_path and
  // save_packed_index under the shared lock for ~25 iterations each.
  std::mutex cache_mu;
  constexpr int kThreads = 4;
  constexpr int kIters = 25;
  std::atomic<int> failure_count{0};
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&]() {
      for (int i = 0; i < kIters; ++i) {
        try {
          const std::lock_guard<std::mutex> lock(cache_mu);
          // Re-set the same path — should be benign / a stable no-op.
          cache.set_packed_cache_path(cache_path);
          // No new reserves between calls → save short-circuits.
          (void)cache.save_packed_index();
        } catch (const std::exception&) {
          failure_count.fetch_add(1);
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }

  EXPECT_EQ(failure_count.load(), 0);

  // File must not balloon: every iteration's save is a no-op.
  struct stat st_after {};
  ASSERT_EQ(::stat(cache_path.c_str(), &st_after), 0);
  EXPECT_EQ(st_after.st_size, st_baseline.st_size);

  ::unlink(cache_path.c_str());
}

// A cache file that cannot grow, as on a full disk, must leave the packed
// weights on heap: XNNPACK writes them through the mapping, and a page past
// the end of the file raises SIGBUS. The model still loads and computes the
// same output, and no index is written that a later load could trust.
TEST_F(XNNWeightsCacheTest, PackedWeightsFileThatCannotGrow_FallsBackToHeap) {
  const std::string cache_path = std::string("/tmp/xnn_weights_cache_nogrow_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  const std::vector<size_t> batches{1, 2, 3};
  const size_t num_batches = 1 * 2 * 3;
  const size_t padding = 32;
  std::vector<float> input(num_batches * kLaunchInputChannels + padding, 1.0f);
  std::vector<float> expected(num_batches * kLaunchOutputChannels, 0.0f);
  {
    XNNWeightsCache heap_cache;
    ASSERT_EQ(
        heap_cache.initialize_for_runtime(
            memory_allocator_.get(), data_map_.get()),
        Error::Ok);
    BuildAndRunGraphWithWeightsCache(
        heap_cache,
        batches,
        kLaunchInputChannels,
        kLaunchOutputChannels,
        input.data(),
        expected.data());
  }

  XNNWeightsCache cache;
  cache.set_packed_cache_path(cache_path);
  ASSERT_EQ(
      cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get()),
      Error::Ok);
  std::vector<float> output(expected.size(), 0.0f);
  {
    ScopedFileSizeLimit limit(1);
    ASSERT_TRUE(limit.applied());
    BuildAndRunGraphWithWeightsCache(
        cache,
        batches,
        kLaunchInputChannels,
        kLaunchOutputChannels,
        input.data(),
        output.data());
  }

  EXPECT_EQ(output, expected);
  const auto stats = cache.stats();
  EXPECT_EQ(stats.state, PackedCacheState::HeapFallback);
  EXPECT_EQ(stats.failure, PackedCacheFailure::GrowFailed);
  EXPECT_EQ(stats.last_errno, EFBIG);
  EXPECT_EQ(stats.mapped_bytes, 0);
  EXPECT_GT(stats.heap_bytes, 0);
  EXPECT_EQ(file_size_of(cache_path), 0);

  ::unlink(cache_path.c_str());
}

// A cache file that runs out of room after the first weight reached it holds
// that weight but no index. The model still loads, and the next launch with
// room must not trust the partial file: it packs every entry into it again
// and saves an index that a later launch loads.
TEST_F(XNNWeightsCacheTest, PartiallyWrittenPackedWeightsFile_IsRebuilt) {
  const std::string cache_path =
      std::string("/tmp/xnn_weights_cache_partial_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  const size_t num_batches = 1 * 2 * 3;
  const size_t padding = 32;
  std::vector<float> input(num_batches * kLaunchInputChannels + padding, 1.0f);
  const size_t output_size = num_batches * kLaunchOutputChannels;
  std::vector<float> expected_biased(output_size, 0.0f);
  std::vector<float> expected_unbiased(output_size, 0.0f);
  {
    XNNWeightsCache heap_cache;
    ASSERT_EQ(
        heap_cache.initialize_for_runtime(
            memory_allocator_.get(), data_map_.get()),
        Error::Ok);
    BuildAndRunTwoPackedWeightsGraph(
        heap_cache,
        input.data(),
        expected_biased.data(),
        expected_unbiased.data());
  }

  // Room for the first reservation's page only.
  const size_t page_size = sysconf(_SC_PAGESIZE);
  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    ASSERT_EQ(
        cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get()),
        Error::Ok);
    std::vector<float> biased(output_size, 0.0f);
    std::vector<float> unbiased(output_size, 0.0f);
    {
      ScopedFileSizeLimit limit(page_size);
      ASSERT_TRUE(limit.applied());
      BuildAndRunTwoPackedWeightsGraph(
          cache, input.data(), biased.data(), unbiased.data());
    }
    EXPECT_EQ(biased, expected_biased);
    EXPECT_EQ(unbiased, expected_unbiased);
    const auto stats = cache.stats();
    EXPECT_EQ(stats.state, PackedCacheState::HeapFallback);
    EXPECT_EQ(stats.failure, PackedCacheFailure::GrowFailed);
    EXPECT_EQ(stats.last_errno, EFBIG);
    ASSERT_GT(stats.mapped_bytes, 0) << "the first weight must reach the file";
    EXPECT_GT(stats.heap_bytes, 0);
    EXPECT_EQ(file_size_of(cache_path), static_cast<off_t>(page_size));
  }

  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    ASSERT_EQ(
        cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get()),
        Error::Ok);
    EXPECT_TRUE(cache.get_packed_data_names().empty());
    std::vector<float> biased(output_size, 0.0f);
    std::vector<float> unbiased(output_size, 0.0f);
    BuildAndRunTwoPackedWeightsGraph(
        cache, input.data(), biased.data(), unbiased.data());
    EXPECT_EQ(biased, expected_biased);
    EXPECT_EQ(unbiased, expected_unbiased);
    const auto stats = cache.stats();
    EXPECT_EQ(stats.state, PackedCacheState::FileBacked);
    EXPECT_EQ(stats.heap_bytes, 0);
  }

  {
    XNNWeightsCache cache;
    cache.set_packed_cache_path(cache_path);
    ASSERT_EQ(
        cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get()),
        Error::Ok);
    EXPECT_EQ(cache.get_packed_data_names().size(), 2u);
    std::vector<float> biased(output_size, 0.0f);
    std::vector<float> unbiased(output_size, 0.0f);
    BuildAndRunTwoPackedWeightsGraph(
        cache, input.data(), biased.data(), unbiased.data());
    EXPECT_EQ(biased, expected_biased);
    EXPECT_EQ(unbiased, expected_unbiased);
    EXPECT_EQ(cache.stats().heap_bytes, 0);
  }

  ::unlink(cache_path.c_str());
}

#if defined(__linux__)
// Each reserved range has disk blocks behind it before XNNPACK writes to it,
// so running out of space fails the reservation instead of the write.
TEST_F(XNNWeightsCacheTest, ReserveSpace_AllocatesFileBlocksBeforeWrites) {
  const std::string cache_path = std::string("/tmp/xnn_weights_cache_blocks_") +
      std::to_string(::getpid()) + ".packed_cache";
  ::unlink(cache_path.c_str());

  XNNWeightsCache cache;
  cache.set_packed_cache_path(cache_path);
  ASSERT_EQ(
      cache.initialize_for_runtime(memory_allocator_.get(), data_map_.get()),
      Error::Ok);

  constexpr size_t kReserveBytes = 64 * 1024;
  const xnn_weights_cache_t provider = cache.get();
  ASSERT_NE(provider->reserve_space(provider->context, kReserveBytes), nullptr);
  ASSERT_NE(provider->reserve_space(provider->context, kReserveBytes), nullptr);

  struct stat st {};
  ASSERT_EQ(::stat(cache_path.c_str(), &st), 0);
  EXPECT_EQ(static_cast<size_t>(st.st_size), 2 * kReserveBytes);
  EXPECT_GE(static_cast<size_t>(st.st_blocks) * 512, 2 * kReserveBytes);
  EXPECT_EQ(
      cache.stats().mapped_bytes, static_cast<int64_t>(2 * kReserveBytes));

  ::unlink(cache_path.c_str());
}
#endif

#endif
