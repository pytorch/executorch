# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Device limits that Triton launches are checked against, emulated in tests."""

import contextlib
from typing import Iterator
from unittest import mock

from triton.runtime.driver import driver

# Triton caches the device's shared-memory limit per device. Builds with a
# _max_shared_mem cache check launches through it, not max_shared_mem.
try:
    from triton.compiler.compiler import _max_shared_mem as _cached_max_shared_mem
except ImportError:
    from triton.compiler.compiler import max_shared_mem as _cached_max_shared_mem


@contextlib.contextmanager
def shared_memory_capped_at_99_kb() -> Iterator[None]:
    """Caps the shared memory per block that Triton checks each launch against
    at 99 KB, all some GPUs have, by capping the driver's device properties it
    reads the limit from; the cached limit is dropped on entry and exit."""
    utils = driver.active.utils
    properties = utils.get_device_properties

    def capped(device):
        found = properties(device)
        return {**found, "max_shared_mem": min(found["max_shared_mem"], 101376)}

    _cached_max_shared_mem.cache_clear()
    try:
        with mock.patch.object(utils, "get_device_properties", capped):
            yield
    finally:
        _cached_max_shared_mem.cache_clear()
