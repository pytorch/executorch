# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a tiny random Muse Glimmer vision PTN with the serving host's
geometry, for eight-patch images, whose rows are as wide as the DFlash test
target's, for the Native worker's image tests:

    python backends/native/test/export_muse_glimmer_vision_fixture.py vision.ptn

Its metadata names a made-up Hub source; a test records the same source in its
copy of the base.
"""

import hashlib
import sys
import tempfile
from pathlib import Path

import torch
import transformers
from executorch.backends.native.examples.hf_llm.export_image_encoder import (
    build_image_encoder,
    export_ptn,
)
from executorch.backends.native.test.image_encoder_fixtures import write_mmproj

REPO_URL = "https://huggingface.co/executorch-test/muse-glimmer-vision"  # @lint-ignore
REVISION = "0123456789abcdef0123456789abcdef01234567"


def main() -> None:
    output = Path(sys.argv[1])
    torch.manual_seed(5)
    config = transformers.MuseGlimmerConfig(
        text_config={
            "vocab_size": 128,
            # The DFlash test target's width.
            "hidden_size": 256,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
        },
        # The host's geometry: 14-pixel patches, one 96-wide head and a
        # 32 x 32 position table.
        vision_config={
            "hidden_size": 96,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "pos_emb_height": 32,
            "pos_emb_width": 32,
            "patch_size": 14,
        },
        projector_hidden_size=32,
        # The merged rows' width: four 96-wide patches.
        out_hidden_size=384,
    )
    model = transformers.MuseGlimmerForConditionalGeneration(config).eval()
    with tempfile.TemporaryDirectory() as scratch:
        mmproj = Path(scratch, "mmproj.gguf")
        write_mmproj(mmproj, model)
        export_ptn(
            build_image_encoder(config),
            str(mmproj),
            str(output),
            8,
            {
                "general.source.gguf.sha256": hashlib.sha256(
                    mmproj.read_bytes()
                ).hexdigest(),
                "general.source.repo_url": REPO_URL,
                "general.source.revision": REVISION,
            },
        )


if __name__ == "__main__":
    main()
