# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

# Import this module for its side effect: it registers the
# torch.ops.quantized_decomposed.* ops.
try:
    import torch._quantized_decomposed  # noqa: F401
except ImportError:
    # Older torch defines the ops under torch.ao.quantization.
    import torch.ao.quantization.fx._decomposed  # noqa: F401  # pyre-ignore[21]
