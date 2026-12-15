/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include <esp_nn.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace {

class ScratchShapeUnsupported : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

struct ScratchQuery {};

template <typename... Args>
auto checked_query(int32_t (*query)(Args...)) {
  return [query](Args... args) -> std::optional<int32_t> {
    int32_t size;
    try {
      size = query(args...);
    } catch (const ScratchShapeUnsupported&) {
      return std::nullopt;
    }
    if (size < 0) {
      throw std::runtime_error("ESP-NN returned a negative scratch size");
    }
    return size;
  };
}

template <std::size_t N>
void check_bounds(
    const std::array<int32_t, N>& values,
    const char* name,
    int32_t minimum = 1,
    int32_t maximum = std::numeric_limits<uint16_t>::max()) {
  if (std::any_of(values.begin(), values.end(), [=](int32_t value) {
        return value < minimum || value > maximum;
      })) {
    throw ScratchShapeUnsupported(
        std::string(name) + " must be in [" + std::to_string(minimum) + ", " +
        std::to_string(maximum) + "]");
  }
}

int conv2d_scratch_size(
    std::array<int32_t, 3> input_dims,
    std::array<int32_t, 3> filter_dims,
    std::array<int32_t, 3> output_dims,
    std::array<int32_t, 2> stride,
    std::array<int32_t, 2> padding) {
  check_bounds(input_dims, "input_dims");
  check_bounds(filter_dims, "filter_dims");
  check_bounds(output_dims, "output_dims");
  check_bounds(stride, "stride");
  check_bounds(padding, "padding", 0);
  const data_dims_t input{input_dims[0], input_dims[1], input_dims[2], 0};
  const data_dims_t filter{filter_dims[0], filter_dims[1], filter_dims[2], 0};
  const data_dims_t output{output_dims[0], output_dims[1], output_dims[2], 0};
  conv_params_t params{};
  params.stride = {stride[0], stride[1]};
  params.padding = {padding[0], padding[1]};
  params.dilation = {1, 1};
  return esp_nn_get_conv_scratch_size(&input, &filter, &output, &params);
}

int depthwise_conv2d_scratch_size(
    std::array<int32_t, 3> input_dims,
    std::array<int32_t, 3> filter_dims,
    std::array<int32_t, 3> output_dims,
    std::array<int32_t, 2> stride,
    std::array<int32_t, 2> padding,
    int32_t channel_multiplier) {
  check_bounds(input_dims, "input_dims");
  check_bounds(filter_dims, "filter_dims");
  check_bounds(output_dims, "output_dims");
  check_bounds(stride, "stride");
  check_bounds(padding, "padding", 0);
  check_bounds(std::array{channel_multiplier}, "channel_multiplier");
  const data_dims_t input{input_dims[0], input_dims[1], input_dims[2], 0};
  const data_dims_t filter{filter_dims[0], filter_dims[1], filter_dims[2], 0};
  const data_dims_t output{output_dims[0], output_dims[1], output_dims[2], 0};
  dw_conv_params_t params{};
  params.ch_mult = channel_multiplier;
  params.stride = {stride[0], stride[1]};
  params.padding = {padding[0], padding[1]};
  params.dilation = {1, 1};
  return esp_nn_get_depthwise_conv_scratch_size(
      &input, &filter, &output, &params);
}

int32_t softmax_scratch_size(int32_t width, int32_t height) {
  check_bounds(
      std::array{width, height},
      "softmax dimensions",
      1,
      std::numeric_limits<int32_t>::max());
  return esp_nn_get_softmax_scratch_size(width, height);
}

int32_t mean_scratch_size(int32_t height, int32_t width, int32_t channels) {
  check_bounds(
      std::array{height, width, channels},
      "mean dimensions",
      1,
      std::numeric_limits<int32_t>::max());
  return esp_nn_get_mean_scratch_size(height, width, channels);
}

int fc_batch_scratch_size(int32_t batches, int32_t row_len, int32_t out_ch) {
  check_bounds(
      std::array{batches}, "batches", 1, std::numeric_limits<int32_t>::max());
  check_bounds(std::array{row_len}, "row_len");
  check_bounds(std::array{out_ch}, "out_ch");
  return esp_nn_get_fc_batch_scratch_size(
      batches, static_cast<uint16_t>(row_len), static_cast<uint16_t>(out_ch));
}

int32_t hard_swish_scratch_size() {
  return esp_nn_get_hard_swish_scratch_size();
}

} // namespace

namespace py = pybind11;

PYBIND11_MODULE(ESP_NN_SCRATCH_MODULE, m) {
  m.doc() =
      "ESP-NN scratch sizes in bytes. Dimensions use (width, height, "
      "channels); stride and padding use (width, height).";
  auto scratch_query =
      py::class_<ScratchQuery>(m, "ScratchQuery", py::module_local());
  scratch_query.def(py::init<>());
  scratch_query.def_static(
      "conv2d_scratch_size",
      checked_query(&conv2d_scratch_size),
      py::arg("input_dims"),
      py::arg("filter_dims"),
      py::arg("output_dims"),
      py::arg("stride"),
      py::arg("padding"));
  scratch_query.def_static(
      "depthwise_conv2d_scratch_size",
      checked_query(&depthwise_conv2d_scratch_size),
      py::arg("input_dims"),
      py::arg("filter_dims"),
      py::arg("output_dims"),
      py::arg("stride"),
      py::arg("padding"),
      py::arg("channel_multiplier"));
  scratch_query.def_static(
      "softmax_scratch_size",
      checked_query(&softmax_scratch_size),
      py::arg("width"),
      py::arg("height"));
  scratch_query.def_static(
      "mean_scratch_size",
      checked_query(&mean_scratch_size),
      py::arg("height"),
      py::arg("width"),
      py::arg("channels"));
  scratch_query.def_static(
      "hard_swish_scratch_size", checked_query(&hard_swish_scratch_size));
  scratch_query.def_static(
      "fc_batch_scratch_size",
      checked_query(&fc_batch_scratch_size),
      py::arg("batches"),
      py::arg("row_len"),
      py::arg("out_ch"));
  scratch_query.def_static(
      "logistic_scratch_size",
      checked_query(&esp_nn_get_logistic_s8_scratch_size));
}
