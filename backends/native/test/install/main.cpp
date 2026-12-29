// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <cstdio>

#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>

// Creating a host links ggml's backend registry, which pulls in every backend
// a static ggml was built with.
int main() {
  std::printf("%s\n", ptn::GgmlEngineHost::create()->device_name().c_str());
}
