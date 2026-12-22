// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <functional>
#include <memory>

#include <executorch/backends/native/runtime/engine/Engine.h>

namespace ptn {

// Speculative decoding with a DFlash or DFlash2 draft package
// (export_dflash.py) beside its target's. Reads the runner's command line
// flags, which the caller has parsed, and creates the host of the one engine
// the binary links; `cache_backend_id` is the CacheFactory backend id of that
// engine's off-graph caches, F16 by default when `half_kv_cache`. Returns the
// process exit status.
int run_dflash(
    const std::function<std::unique_ptr<EngineHost>()>& make_host,
    const char* cache_backend_id,
    bool half_kv_cache);

} // namespace ptn
