# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from importlib import import_module


def __getattr__(name):
    # Only packed checkpoints need TorchAO.
    if name == "Int4WeightInt8ActTensor":
        reference = import_module(".8daw4_torchao_reference", __name__)
        return reference.Int4WeightInt8ActTensor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
