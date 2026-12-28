# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Image encoders of Transformers multimodal models, for export.

An image encoder maps one image's patches to the ``[1, N, H]`` rows its text
decoder takes, as the model's ``get_image_features`` does for that image, from
the model's own vision modules. Transformers derives an image's geometry
(attention windows, positions, position-table taps, merge order) with Python
loops per image, which export cannot trace; an encoder takes it as inputs
instead. One exported program then serves every merge-aligned grid of two or
more merge groups up to its patch bound (a static program when the bound is two
groups), and the host computes the geometry that ``geometry()`` derives with
Transformers' helpers.

The Muse Glimmer encoder needs Transformers 5.16 or later;
``backends/native/requirements.txt`` pins the version the Native exporter is
tested with.

An encoder is built from the Hugging Face model and leaves it usable for text.
It provides:

- ``config``: the model's Hugging Face config;
- parameters named as in the model's multimodal base (``vision_tower.*`` and
  the projector's), its vision modules' only, so weight loaders map onto it;
- ``geometry(h, w)``: the inputs besides the patches for an ``h`` x ``w`` grid
  of patches;
- ``check_bound(max_patches)``, ``example(max_patches)`` and
  ``dynamic_shapes(max_patches)``: the check of a patch bound, inputs to
  export with and export's dynamic shapes, for images of up to
  ``max_patches`` patches;
- ``patch_dim`` and ``merge``: the width of a patch row and the side of the
  patch blocks that become one output row;
- ``position_order``: ``"hw"`` or ``"wh"``, the axis order in which its
  geometry reads the position table; the rotary positions do not depend on it.

Each is tested to match ``get_image_features`` on images of several shapes.
"""

import torch
import torch.nn as nn
from executorch.extension.llm.export.image_encoder.muse_glimmer import (
    MuseGlimmerImageEncoder,
    POSITION_ORDERS,
)
from torch.export import export, ExportedProgram
from transformers import AutoModelForImageTextToText

# By model type: the class that builds the model, and its image encoder.
IMAGE_ENCODERS = {
    "muse_glimmer": (AutoModelForImageTextToText, MuseGlimmerImageEncoder),
}


def export_image_encoder(encoder: nn.Module, max_patches: int) -> ExportedProgram:
    """``encoder`` exported for images of up to ``max_patches`` patches."""
    with torch.no_grad():
        return export(
            encoder,
            (),
            encoder.example(max_patches),
            dynamic_shapes=encoder.dynamic_shapes(max_patches),
            strict=False,
        )


__all__ = [
    "IMAGE_ENCODERS",
    "MuseGlimmerImageEncoder",
    "POSITION_ORDERS",
    "export_image_encoder",
]
