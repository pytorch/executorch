# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export a Transformers multimodal model's image encoder as a PTN.

The encoder (see ``executorch.extension.llm.export.image_encoder``) is the
model's own vision modules, built from its Hugging Face config, with weights
from an mmproj GGUF. The PTN has one method, ``vision_encoder``, whose inputs
are an image's patches and its geometry, for merge-aligned images of at least
two merge groups and up to ``--max_patches`` patches, and whose output is the
image's ``[1, N, H]`` rows. It declares the ``vision`` annotations namespace,
and its metadata records the config and GGUF sources and what a host needs to
compute the geometry and splice the rows:

- ``vision.spatial_merge_size``: the side of the patch blocks that become one
  row, the mmproj's ``clip.vision.spatial_merge_size``;
- ``vision.includes_projection``: True, the rows are in the decoder's
  embedding space;
- ``vision.position_order``: ``"hw"`` or ``"wh"``, the axis order in which
  the geometry reads the position table.

The Native host computes the geometry with fixed values (patch size, merge,
position grid, rotary width), so the export refuses a config with others
unless ``--allow_geometry_mismatch`` asks for a PTN only tests run.
"""

import argparse
from collections.abc import Collection, Mapping
from pathlib import Path

import torch
import torch.nn as nn
from executorch.backends.native.examples.hf_llm.export_hf_llm import _parameters_on_meta
from executorch.backends.native.examples.hf_llm.gguf_mmproj import load_mmproj
from executorch.backends.native.examples.hf_llm.source_metadata import (
    config_json_digest,
    gguf_source_metadata,
    resolve_hf_source,
)
from executorch.exir.native import to_native
from executorch.extension.llm.export.image_encoder import (
    export_image_encoder as export_program,
    IMAGE_ENCODERS,
    POSITION_ORDERS,
)
from huggingface_hub import ModelInfo
from transformers import AutoConfig, PretrainedConfig


# The most patches the Native serving host accepts as a vision PTN's bound.
_NATIVE_MAX_PATCHES = 16384
# The most patches the Native host encodes an image: the default bound, since a
# larger one only makes the host reserve memory for images it never encodes.
HOST_MAX_PATCHES = 4096
# The geometry the Native host computes for an image, by vision config field
# (examples/models/muse-glimmer/vision/preprocess.h); head_dim is the rotary
# width, hidden_size // num_attention_heads.
_HOST_GEOMETRY = {
    "patch_size": 14,
    "patch_temporal": 2,
    "merge_size": 2,
    "pos_emb_height": 32,
    "pos_emb_width": 32,
    "head_dim": 96,
}

VISION_ANNOTATIONS = {"vision": {"version": "0.1", "methods": {"vision_encoder": {}}}}


def host_geometry_mismatches(config: PretrainedConfig) -> list[str]:
    """The vision config values of ``config`` that differ from the geometry the
    Native host computes, each with the host's value."""
    vision = config.vision_config
    found = {name: getattr(vision, name, None) for name in _HOST_GEOMETRY}
    found["head_dim"] = vision.hidden_size // vision.num_attention_heads
    return [
        f"{name} {found[name]} (host: {value})"
        for name, value in _HOST_GEOMETRY.items()
        if found[name] != value
    ]


def build_image_encoder(
    config: PretrainedConfig, position_order: str = "wh"
) -> nn.Module:
    """The image encoder for ``config``, reading its position table in
    ``position_order``, its parameters on the meta device."""
    if config.model_type not in IMAGE_ENCODERS:
        raise NotImplementedError(
            f"no image encoder for model type {config.model_type!r}"
        )
    auto_class, encoder = IMAGE_ENCODERS[config.model_type]
    with _parameters_on_meta():
        model = auto_class.from_config(config, dtype=torch.float32)
    return encoder(model, position_order=position_order).eval()


def vision_metadata(encoder: nn.Module) -> dict[str, int | bool | str]:
    """The ``vision.*`` metadata of ``encoder``'s PTN; raises ValueError for a
    merge size below 1 or an unknown position order."""
    merge, order = encoder.merge, encoder.position_order
    if not isinstance(merge, int) or isinstance(merge, bool) or merge < 1:
        raise ValueError(f"spatial merge size {merge!r} must be an int >= 1")
    if order not in POSITION_ORDERS:
        raise ValueError(
            f"position order {order!r} must be one of {list(POSITION_ORDERS)}"
        )
    return {
        "vision.spatial_merge_size": merge,
        "vision.includes_projection": True,
        "vision.position_order": order,
    }


def export_ptn(
    encoder: nn.Module,
    mmproj: str,
    output: str,
    max_patches: int,
    metadata: Mapping[str, str],
    accept_projector_types: Collection[str] = (),
) -> None:
    """Loads the mmproj at ``mmproj`` into ``encoder``, accepting the projector
    types ``accept_projector_types`` names as ``load_mmproj`` does, exports it
    for images of up to ``max_patches`` patches and writes the PTN to
    ``output``."""
    # The load checks the mmproj's merge size against the encoder's.
    load_mmproj(encoder, mmproj, accept_projector_types)
    vision = vision_metadata(encoder)
    program = export_program(encoder, max_patches)
    to_native({"vision_encoder": program}, metadata={**metadata, **vision}).save(
        output, annotations=VISION_ANNOTATIONS
    )


def main(
    *, gguf_published: ModelInfo | None = None, gguf_endpoint: str | None = None
) -> None:
    """Export; callers may supply previously fetched Hub file metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    # TODO: Also export from a safetensors Hugging Face repo, loading the
    # vision weights with from_pretrained instead of an mmproj GGUF.
    parser.add_argument("--mmproj", required=True, help="mmproj GGUF")
    parser.add_argument(
        "--model", required=True, help="Hugging Face model directory or hub ID."
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--max_patches",
        type=int,
        default=HOST_MAX_PATCHES,
        help="Largest image, in patches: whole merge groups, at least two, at "
        f"most {_NATIVE_MAX_PATCHES}, the largest bound the Native host accepts. "
        f"The default, {HOST_MAX_PATCHES}, is the most the host encodes an "
        "image; a larger bound encodes nothing more, but the host reserves the "
        "window_mask input, max_patches**2 float32 values (1 GiB at 16384), and "
        "the largest attention graph for it.",
    )
    parser.add_argument(
        "--allow_geometry_mismatch",
        action="store_true",
        help="Export a config whose image geometry differs from the one the "
        "Native host computes: a PTN the host cannot serve, for tests that "
        "compute the geometry themselves.",
    )
    parser.add_argument(
        "--vision_position_order",
        choices=POSITION_ORDERS,
        default="wh",
        help="The order in which the encoder reads its position table: hw at "
        "(height, width), wh at (width, height). The PTN records it as "
        "vision.position_order.",
    )
    parser.add_argument(
        "--mmproj_projector_type",
        action="append",
        default=[],
        metavar="NAME",
        help="Also load an mmproj whose projector type is NAME, not the "
        "model's own, if its tensors are the model's names and shapes; only "
        "for a file known to keep the model's converter layout, which the "
        "shape checks cannot verify. Repeatable.",
    )
    args = parser.parse_args()
    output, mmproj = Path(args.output), Path(args.mmproj)
    if output.resolve() == mmproj.resolve() or (
        output.exists() and mmproj.exists() and output.samefile(mmproj)
    ):
        parser.error("--output must not overwrite --mmproj")
    if args.max_patches > _NATIVE_MAX_PATCHES:
        parser.error(
            f"--max_patches {args.max_patches} exceeds {_NATIVE_MAX_PATCHES}, the "
            "largest bound the Native host accepts"
        )
    revision, provenance = resolve_hf_source(args.model)
    config = AutoConfig.from_pretrained(args.model, revision=revision)
    provenance |= config_json_digest(
        args.model, provenance.get("general.source.revision")
    )
    try:
        encoder = build_image_encoder(config, args.vision_position_order)
        encoder.check_bound(args.max_patches)
    except (NotImplementedError, ValueError) as error:
        parser.error(str(error))
    mismatches = host_geometry_mismatches(config)
    if mismatches and not args.allow_geometry_mismatch:
        parser.error(
            "the Native host computes an image's geometry with fixed values, "
            f"and this config differs: {', '.join(mismatches)}"
        )
    # Hashed before loading, so the PTN names the bytes it was built from.
    provenance.update(
        gguf_source_metadata(
            args.mmproj, published=gguf_published, endpoint=gguf_endpoint
        )
    )
    export_ptn(
        encoder,
        args.mmproj,
        args.output,
        args.max_patches,
        provenance,
        args.mmproj_projector_type,
    )


if __name__ == "__main__":
    main()
