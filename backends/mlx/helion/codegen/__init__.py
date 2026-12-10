# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Helion kernel bodies for the MLX backend, captured as Metal launch specs
for ``mx.fast.metal_kernel`` by ``capture.py``. These modules import Helion,
so only the generator that builds pinned launches into the runtime imports
them (``tools/generate_cache_kernels.py``)."""
