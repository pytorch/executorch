// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// Stand-ins for broken ggml backend modules.

#ifdef PTN_TEST_MODULE_NO_DEVICE
#include <ggml-backend-impl.h>
#endif

#ifdef PTN_TEST_MODULE_UNRESOLVED
// Needs a function nothing defines, so a module opened with RTLD_NOW fails.
extern "C" void ptn_test_module_undefined();

extern "C" int ggml_backend_score() {
  ptn_test_module_undefined();
  return 1;
}
#elif defined(PTN_TEST_MODULE_NO_DEVICE)
// Logs why it found no device and registers a backend without any, as a GPU
// backend does on a machine without its driver.
namespace {

const char* name(ggml_backend_reg_t) {
  return "NODEVICE";
}

size_t device_count(ggml_backend_reg_t) {
  return 0;
}

ggml_backend_dev_t device(ggml_backend_reg_t, size_t) {
  return nullptr;
}

ggml_backend_reg reg = {
    GGML_BACKEND_API_VERSION,
    {name, device_count, device, nullptr},
    nullptr};

} // namespace

extern "C" ggml_backend_reg_t ggml_backend_init() {
  ggml_log_callback callback = nullptr;
  void* user_data = nullptr;
  ggml_log_get(&callback, &user_data);
  if (callback != nullptr) {
    callback(GGML_LOG_LEVEL_WARN, "nodevice: no device found\n", user_data);
  }
  return &reg;
}
#elif defined(PTN_TEST_MODULE_SCORED_ONLY)
// Outscores every CPU variant but exports no ggml_backend_init.
extern "C" int ggml_backend_score() {
  return 1 << 30;
}
#else
#error "Define one PTN_TEST_MODULE_* macro"
#endif
