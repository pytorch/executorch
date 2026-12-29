# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch


class EncoderInference:
    """Runs a vision/audio encoder; returns the projected hidden states."""

    @torch.no_grad()
    def predict_step(
        self,
        module: torch.nn.Module,
        inputs: torch.Tensor,
    ) -> torch.Tensor:
        result = module(*(inputs,))
        return result
