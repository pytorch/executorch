# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# The highest version stamped into Program.version of an exported PTE file.
# Keep in sync with Program::kMaxSupportedSchemaVersion in
# //executorch/runtime/executor/program.h, which is the highest version the C++
# runtime agrees to load.
#
# Bump this only for a change that an older runtime would misread if it went
# unnoticed: a semantic change to an existing field, or a new field the runtime
# must understand to execute correctly. Purely additive optional fields stay
# backward/forward compatible (see schema/README.md) and need no bump.
EXECUTORCH_SCHEMA_VERSION = 1

# Each file gets the lowest version that runs it correctly, so older runtimes
# keep loading the files that need nothing newer. A file that needs none of
# the versions below gets 0.
#
# Methods share mutable buffers in device memory. Older runtimes do not share
# device memory between methods: the C++ Module refuses it with
# share_memory_arenas and gives each method its own copy without it, and the
# Python runtime gives each method its own copy. Runtimes 1.5 to 1.7 refuse
# version 1 files; earlier runtimes do not check the version.
SHARED_DEVICE_BUFFERS_VERSION = 1
