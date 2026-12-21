# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer's image encoder."""

import copy

import torch
import torch.nn as nn
from executorch.extension.llm.export.image_encoder.attention import (
    use_segment_attention,
)
from executorch.extension.llm.export.image_encoder.geometry import segment_mask
from torch.export import Dim
from transformers import PreTrainedModel

try:
    from transformers import vision_utils
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        get_vision_pixel_shuffle_index,
    )
except ImportError:  # Transformers before 5.16
    get_vision_pixel_shuffle_index = None

_LAYER_KINDS = frozenset({"full_attention", "window_attention"})

# The orders in which an encoder reads the position table: "hw" at (height,
# width), "wh" at (width, height).
POSITION_ORDERS = ("hw", "wh")


class MuseGlimmerImageEncoder(nn.Module):
    """Muse Glimmer's vision tower, adapter, projection and norm, under their
    Hugging Face parameter names, for one image whose geometry comes as
    inputs. Repeats only the vision tower's steps between its modules.

    Holds the model's vision modules and leaves its text decoder in place.
    Sets segment attention on its own copy of the vision config, so the config
    object and other models built from it keep their attention; the wrapped
    model's own ``get_image_features``, which shares these modules, raises
    afterwards instead of attending across windows.

    ``position_order`` is the order in which patch (h, w) reads the position
    table: "hw" at (h, w), "wh" at (w, h). Rotary positions always take the
    width index first, as the reference model's grid_sample does."""

    def __init__(self, model: PreTrainedModel, position_order: str = "wh") -> None:
        super().__init__()
        if position_order not in POSITION_ORDERS:
            raise ValueError(
                f"position_order must be 'hw' or 'wh', not {position_order!r}"
            )
        self.position_order = position_order
        if get_vision_pixel_shuffle_index is None:
            raise NotImplementedError(
                "Muse Glimmer's vision helpers need Transformers 5.16 or later; "
                "pip install -r backends/native/requirements.txt"
            )
        base = model.model
        self.config = model.config
        self.vision_tower = base.vision_tower
        self.vision_adapter = base.vision_adapter
        self.vision_projection = base.vision_projection
        self.perception_emb_norm = base.perception_emb_norm
        vision = self.config.vision_config
        kinds = list(self.vision_tower.config.layer_types)
        if len(kinds) != len(self.vision_tower.layers) or set(kinds) - _LAYER_KINDS:
            raise ValueError(
                f"vision layer kinds {sorted(set(kinds))} for "
                f"{len(self.vision_tower.layers)} layers are unsupported"
            )
        self.merge = vision.merge_size
        self.patch_dim = vision.patch_temporal * 3 * vision.patch_size**2
        shared = self.vision_tower.config
        isolated = copy.deepcopy(shared)
        for module in self.vision_tower.modules():
            if getattr(module, "config", None) is shared:
                module.config = isolated
        use_segment_attention(isolated)

    def geometry(self, h: int, w: int) -> dict[str, torch.Tensor]:
        """The inputs besides the patches for an ``h`` x ``w`` grid of patches,
        merge-aligned and of at least two merge groups: Transformers' processor
        gives images of about 40 pixels a side or less a single merge group,
        which a host must refuse. Windows are the attention segments of the
        window layers; ``window_mask`` keeps attention within them."""
        if h <= 0 or w <= 0 or h % self.merge or w % self.merge:
            raise ValueError("image grid must be positive and merge-aligned")
        if h * w < 2 * self.merge**2:
            raise ValueError("image needs at least two merge groups")
        tower = self.vision_tower
        embedder = tower.patch_embedder
        # One frame; the tower windows, positions and taps in patch units and
        # merges only in its pixel shuffle, so its spatial_merge_size is 1.
        grid = torch.tensor([[1, h, w]])
        window, cu_windows = vision_utils.get_vision_window_index(
            grid, tower.spatial_merge_size, tower.window_size, tower.patch_size
        )
        positions = vision_utils.get_vision_position_ids(grid, tower.spatial_merge_size)
        # "wh" reads the position table at (w, h), as the reference model's
        # grid_sample does (width first) and Transformers 5.24 and later do;
        # "hw" reads it at (h, w), as Transformers before 5.24 do.
        table_grid = torch.tensor([[1, w, h]]) if self.position_order == "wh" else grid
        indices, weights = vision_utils.get_vision_interpolation_indices_and_weights(
            table_grid,
            num_grid_per_side=embedder.num_grid_per_side,
            mode=embedder.interpolation_mode,
            align_corners=embedder.interpolation_align_corners,
            spatial_merge_size=1,
            padding=embedder.interpolation_padding,
        )
        # As the tower's forward: (w, h) positions from 1, in window order. The
        # rotary module reads only its first argument's dtype and device.
        rope_cos, rope_sin = tower.rotary_emb(
            torch.zeros(()), (positions.flip(-1) + 1)[window]
        )
        return {
            "window_index": window,
            "reverse_index": torch.argsort(window),
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
            "interp_indices": indices,
            "interp_weights": weights,
            "pixel_index": get_vision_pixel_shuffle_index(grid, self.merge),
            # TODO: run the windowed layers as a batch of windows instead,
            # whose mask and attention cost grow with the window, not P**2.
            "window_mask": segment_mask(cu_windows, h * w),
        }

    def check_bound(self, max_patches: int) -> None:
        """Raises ValueError unless ``max_patches`` holds whole merge groups,
        at least two."""
        group = self.merge**2
        if max_patches < 2 * group or max_patches % group:
            raise ValueError("max_patches must hold whole merge groups, at least two")

    def example(self, max_patches: int) -> dict[str, torch.Tensor]:
        """Inputs for an image within ``max_patches`` to export with. A still
        image repeats each patch over both temporal slots, as Transformers'
        processor does."""
        self.check_bound(max_patches)
        groups = min(16, max_patches // self.merge**2)
        group_rows = min(4, groups)
        h, w = self.merge * group_rows, self.merge * (groups // group_rows)
        return {"patches": torch.zeros(h * w, self.patch_dim)} | self.geometry(h, w)

    def dynamic_shapes(self, max_patches: int) -> dict[str, dict[int, Dim]] | None:
        """Export's dynamic shapes for two or more merge groups, up to
        ``max_patches`` patches; None, a static program, when two groups is the
        bound."""
        self.check_bound(max_patches)
        group = self.merge**2
        if max_patches == 2 * group:
            return None
        p = group * Dim("image_groups", min=2, max=max_patches // group)
        per_patch = (
            "patches",
            "window_index",
            "reverse_index",
            "rope_cos",
            "rope_sin",
            "interp_indices",
            "interp_weights",
            "pixel_index",
        )
        return {name: {0: p} for name in per_patch} | {"window_mask": {2: p, 3: p}}

    def forward(
        self,
        patches: torch.Tensor,
        window_index: torch.Tensor,
        reverse_index: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        interp_indices: torch.Tensor,
        interp_weights: torch.Tensor,
        pixel_index: torch.Tensor,
        window_mask: torch.Tensor,
    ) -> torch.Tensor:
        tower = self.vision_tower
        # The precomputed inputs stand for the grid and segment offsets
        # Transformers would derive per image. The patch embedder's own
        # forward reads the grid before the taps from Transformers 5.24 on.
        embedder = tower.patch_embedder
        linear = embedder.patch_embedding
        hidden = linear(patches.to(dtype=linear.weight.dtype))
        positions = embedder.position_embedding_table(interp_indices)
        positions = (positions * interp_weights[:, :, None]).sum(1)
        hidden = hidden + positions.to(hidden.dtype)
        hidden = tower.ln_pre(hidden)[window_index]
        for kind, block in zip(tower.config.layer_types, tower.layers, strict=True):
            # Without max_seqlen, Transformers derives it from cu_seqlens, which
            # is None here; segment attention does not read it.
            hidden = block(
                hidden,
                cu_seqlens=None,
                position_embeddings=(rope_cos, rope_sin),
                max_seqlen=0,
                segment_mask=None if kind == "full_attention" else window_mask,
            )
        hidden = tower.ln_post(hidden[reverse_index])
        hidden = tower.pixel_shuffle(
            hidden, grid_thw=None, pixel_shuffle_index=pixel_index
        )
        rows = self.perception_emb_norm(
            self.vision_projection(self.vision_adapter(hidden))
        )
        return rows[None]
