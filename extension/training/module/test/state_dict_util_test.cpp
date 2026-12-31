/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/extension/flat_tensor/flat_tensor_data_map.h>
#include <executorch/extension/flat_tensor/serialize/serialize.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/extension/training/module/state_dict_util.h>

#include <executorch/runtime/core/error.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/platform/runtime.h>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace ::testing;
using executorch::extension::BufferDataLoader;
using executorch::extension::FlatTensorDataMap;
using executorch::extension::FlatTensorHeader;
using executorch::extension::make_tensor_ptr;
using executorch::extension::TensorPtr;
using executorch::runtime::DataLoader;
using executorch::runtime::Error;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::Result;
using torch::executor::util::FileDataLoader;

class LoadStateDictTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Since these tests cause ET_LOG to be called, the PAL must be initialized
    // first.
    executorch::runtime::runtime_init();

    // Load data map.
    // The eager linear model is defined at:
    // //executorch/test/models/linear_model.py
    const char* path = std::getenv("ET_MODULE_ADD_MUL_DATA_PATH");
    Result<FileDataLoader> loader = FileDataLoader::from(path);
    ASSERT_EQ(loader.error(), Error::Ok);

    Result<FreeableBuffer> header = loader->load(
        /*offset=*/0,
        FlatTensorHeader::kNumHeadBytes,
        /*segment_info=*/
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));

    ASSERT_EQ(header.error(), Error::Ok);

    data_map_loader_ =
        std::make_unique<FileDataLoader>(std::move(loader.get()));
  }
  std::unique_ptr<FileDataLoader> data_map_loader_;
};

TEST_F(LoadStateDictTest, LoadDataMap) {
  Result<FlatTensorDataMap> data_map =
      FlatTensorDataMap::load(data_map_loader_.get());
  EXPECT_EQ(data_map.error(), Error::Ok);

  auto state_dict =
      executorch::extension::training::load_state_dict(data_map.get());
  ASSERT_TRUE(state_dict.ok());

  EXPECT_EQ(state_dict->size(), 2);
  EXPECT_EQ(state_dict->at("a")->sizes().size(), 2);
  EXPECT_EQ(state_dict->at("a")->sizes()[0], 2);
  EXPECT_EQ(state_dict->at("a")->sizes()[1], 2);
  EXPECT_EQ(
      state_dict->at("a")->scalar_type(), torch::executor::ScalarType::Float);
  EXPECT_EQ(state_dict->at("a")->dim(), 2);
  EXPECT_EQ(state_dict->at("a")->const_data_ptr<float>()[0], 3.f);
  EXPECT_EQ(state_dict->at("a")->const_data_ptr<float>()[1], 3.f);
  EXPECT_EQ(state_dict->at("a")->const_data_ptr<float>()[2], 3.f);
  EXPECT_EQ(state_dict->at("a")->const_data_ptr<float>()[3], 3.f);

  EXPECT_EQ(state_dict->size(), 2);
  EXPECT_EQ(state_dict->at("b")->sizes().size(), 2);
  EXPECT_EQ(state_dict->at("b")->sizes()[0], 2);
  EXPECT_EQ(state_dict->at("b")->sizes()[1], 2);
  EXPECT_EQ(
      state_dict->at("b")->scalar_type(), torch::executor::ScalarType::Float);
  EXPECT_EQ(state_dict->at("b")->dim(), 2);
  EXPECT_EQ(state_dict->at("b")->const_data_ptr<float>()[0], 2.f);
  EXPECT_EQ(state_dict->at("b")->const_data_ptr<float>()[1], 2.f);
  EXPECT_EQ(state_dict->at("b")->const_data_ptr<float>()[2], 2.f);
  EXPECT_EQ(state_dict->at("b")->const_data_ptr<float>()[3], 2.f);
}

TEST(LoadStateDictRoundTripTest, LoadsTensorsOfAnyRankAndDimOrder) {
  executorch::runtime::runtime_init();

  std::vector<float> data(120);
  std::iota(data.begin(), data.end(), 0.f);
  const std::map<std::string, TensorPtr> expected = {
      {"rank0", make_tensor_ptr({}, data.data())},
      {"rank1", make_tensor_ptr({5}, data.data())},
      {"rank3", make_tensor_ptr({2, 3, 4}, data.data())},
      {"rank4", make_tensor_ptr({2, 3, 4, 5}, data.data())},
      {"channels_last",
       make_tensor_ptr({2, 3, 4, 5}, data.data(), {0, 2, 3, 1}, {})},
  };
  std::map<std::string, executorch::aten::Tensor> tensor_map;
  for (const auto& [name, tensor] : expected) {
    tensor_map.insert({name, *tensor});
  }

  std::ostringstream out;
  ASSERT_EQ(
      executorch::extension::flat_tensor::save_ptd(
          out, tensor_map, /*tensor_alignment=*/16),
      Error::Ok);
  const std::string ptd = out.str();
  // The loader needs an aligned buffer.
  std::vector<std::max_align_t> buffer(
      ptd.size() / sizeof(std::max_align_t) + 1);
  std::memcpy(buffer.data(), ptd.data(), ptd.size());
  BufferDataLoader loader(buffer.data(), ptd.size());
  Result<FlatTensorDataMap> data_map = FlatTensorDataMap::load(&loader);
  ASSERT_EQ(data_map.error(), Error::Ok);

  auto state_dict =
      executorch::extension::training::load_state_dict(data_map.get());
  ASSERT_EQ(state_dict.error(), Error::Ok);
  ASSERT_EQ(state_dict->size(), expected.size());
  for (const auto& [name, tensor] : expected) {
    SCOPED_TRACE(name);
    // Also compares the strides.
    EXPECT_TENSOR_EQ(*state_dict->at(name), *tensor);
  }
}
