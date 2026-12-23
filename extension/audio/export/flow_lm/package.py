# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace

from ..adapter import AudioExportBundle
from .mimi_step import mimi_state_spec


def configure_package(
    bundle: AudioExportBundle, model, bos, manifest_fields
) -> AudioExportBundle:
    if bundle.target.runtime == "ptn":
        return replace(
            bundle,
            metadata={
                **bundle.metadata,
                "audio_bos_id": model.text_embedding.num_embeddings,
                "dtype": "fp32",
            },
        )

    return replace(
        bundle,
        constant_tensors={"bos_embeds": bos},
        manifest_extra={
            "dtype": "fp32",
            "quantize": None,
            "qlinear": None,
            "constant_tensors": {"bos_embeds": [1, 1, model.cfg.dim]},
            "mimi_state": [
                [name, list(shape)] for name, shape in mimi_state_spec(model.cfg)
            ],
            **manifest_fields,
        },
    )
