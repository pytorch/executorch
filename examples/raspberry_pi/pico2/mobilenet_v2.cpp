/* Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "mobilenet_v2_data.h"

#include <algorithm>
#include <numeric>

#include "pico/stdlib.h"

#include <executorch/runtime/executor/method.h>

using executorch::aten::Tensor;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::Method;

namespace {

constexpr int kNumClasses = sizeof(kLabels) / sizeof(kLabels[0]);

int8_t quantize(int channel, int value) {
  return kInputTable[channel][std::clamp(value, 0, 255)];
}

// Photos are stored with half-resolution color to fit in flash.
void write_input(const Photo& photo, int8_t* out) {
  for (int row = 0; row < kSize; ++row) {
    for (int col = 0; col < kSize; ++col) {
      const int color = row / 2 * (kSize / 2) + col / 2;
      const int y = photo.y[row * kSize + col];
      const int cb = photo.cb[color] - 128;
      const int cr = photo.cr[color] - 128;
      *out++ = quantize(0, y + ((359 * cr) >> 8));
      *out++ = quantize(1, y - ((88 * cb + 183 * cr) >> 8));
      *out++ = quantize(2, y + ((454 * cb) >> 8));
    }
  }
}

} // namespace

bool run_inference(Method& method) {
  printf("ExecuTorch MobileNetV2 (%dx%d, INT8) on Pico2\n", kSize, kSize);

  for (const Photo& photo : kPhotos) {
    // Written before every run: the input shares planned memory with
    // activations.
    EValue input_value;
    Error error = method.get_inputs(&input_value, 1);
    if (error != Error::Ok) {
      printf("❌ Failed to get input: error %d\n", (int)error);
      return false;
    }
    Tensor input = input_value.toTensor();
    if (input.nbytes() != kSize * kSize * 3) {
      printf("❌ Unexpected input size: %zu bytes\n", input.nbytes());
      return false;
    }
    write_input(photo, input.mutable_data_ptr<int8_t>());

    const uint32_t start_us = time_us_32();
    error = method.execute();
    const uint32_t elapsed_us = time_us_32() - start_us;
    if (error != Error::Ok) {
      printf("❌ Failed to execute: error %d\n", (int)error);
      return false;
    }

    const int8_t* scores =
        method.get_output(0).toTensor().const_data_ptr<int8_t>();
    static uint16_t order[kNumClasses];
    std::iota(order, order + kNumClasses, 0);
    std::partial_sort(
        order,
        order + 3,
        order + kNumClasses,
        [scores](uint16_t a, uint16_t b) { return scores[a] > scores[b]; });
    printf(
        "%s: %s, %s, %s (%lu ms)\n",
        photo.name,
        kLabels[order[0]],
        kLabels[order[1]],
        kLabels[order[2]],
        (unsigned long)(elapsed_us / 1000));
  }
  return true;
}
