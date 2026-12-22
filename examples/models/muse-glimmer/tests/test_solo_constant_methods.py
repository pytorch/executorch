# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from executorch.examples.models.muse_glimmer.export.export_solo import (
    _solo_constant_methods,
)
from executorch.examples.models.muse_glimmer.model.model import MuseGlimmerConfig


class SoloConstantMethodsTest(unittest.TestCase):
    def _methods(self, **kwargs) -> dict[str, object]:
        return _solo_constant_methods(
            config=MuseGlimmerConfig(),
            max_prefill=512,
            activation_dtype=torch.bfloat16,
            mutable_buffer_metadata="",
            max_vision_patches=16384,
            **kwargs,
        )

    def test_ij_vision_encoder_sets_the_grid_constant(self):
        methods = self._methods(has_vision=True, vision_pos_emb_ij=True)
        self.assertIs(methods["get_vision_pos_emb_ij"], True)

    def test_other_exports_omit_the_grid_constant(self):
        # Runners read a missing constant as the legacy xy grid, so Muse
        # Glimmer 1.0 exports keep their behavior.
        self.assertNotIn("get_vision_pos_emb_ij", self._methods(has_vision=True))
        self.assertNotIn(
            "get_vision_pos_emb_ij",
            self._methods(has_vision=False, vision_pos_emb_ij=True),
        )


class DFlashConstantMethodsTest(unittest.TestCase):
    def _methods(self, **kwargs) -> dict[str, object]:
        from executorch.examples.models.muse_glimmer.export.export_dflash import (
            _dflash_constant_methods,
        )
        from executorch.examples.models.muse_glimmer.model.dflash_model import (
            DFlashConfig,
        )

        return _dflash_constant_methods(
            target_config=MuseGlimmerConfig(),
            draft_config=DFlashConfig(),
            max_prefill=512,
            activation_dtype=torch.bfloat16,
            mutable_buffer_metadata="",
            exported_block_size=16,
            max_vision_patches=16384,
            **kwargs,
        )

    def test_ij_vision_encoder_sets_the_grid_constant(self):
        methods = self._methods(has_vision=True, vision_pos_emb_ij=True)
        self.assertIs(methods["get_vision_pos_emb_ij"], True)

    def test_other_exports_omit_the_grid_constant(self):
        self.assertNotIn("get_vision_pos_emb_ij", self._methods(has_vision=True))
        self.assertNotIn(
            "get_vision_pos_emb_ij",
            self._methods(has_vision=False, vision_pos_emb_ij=True),
        )


class _Loaded(Exception):
    pass


class VisionGridFlagTest(unittest.TestCase):
    """The exporters hand --vision-pos-emb-ij to the mmproj vision config."""

    def test_solo_cli(self):
        from executorch.examples.models.muse_glimmer.export import export_solo
        from executorch.examples.models.muse_glimmer.loaders import checkpoint_loader

        for ij in (False, True):
            args = SimpleNamespace(mmproj="m.gguf", vision_pos_emb_ij=ij, backend="mlx")
            with patch.object(
                checkpoint_loader,
                "load_mmproj_vision_model",
                return_value=("vision", "table", None),
            ) as load:
                loaded = export_solo._load_vision_encoder(args, torch.bfloat16)
            self.assertEqual(loaded, ("vision", "table"))
            self.assertIs(load.call_args.kwargs["config"].pos_emb_ij, ij)

    def test_dflash_export(self):
        from executorch.examples.models.muse_glimmer.export import export_dflash
        from executorch.examples.models.muse_glimmer.loaders import (
            checkpoint_loader,
            dflash_loader,
        )

        for ij in (False, True):
            with (
                patch.object(export_dflash, "validate_dflash_export_options"),
                patch.object(
                    export_dflash,
                    "_load_target",
                    return_value=(MagicMock(), MuseGlimmerConfig()),
                ),
                patch.object(dflash_loader, "read_dflash_gguf_config"),
                patch.object(
                    dflash_loader,
                    "load_dflash_gguf",
                    return_value=(MagicMock(), MagicMock()),
                ),
                patch.object(
                    checkpoint_loader, "load_mmproj_vision_model", side_effect=_Loaded
                ) as load,
                self.assertRaises(_Loaded),
            ):
                export_dflash.export_dflash(
                    "unused",
                    target_gguf="target.gguf",
                    draft_gguf="draft.gguf",
                    mmproj="m.gguf",
                    vision_pos_emb_ij=ij,
                )
            self.assertIs(load.call_args.kwargs["config"].pos_emb_ij, ij)


if __name__ == "__main__":
    unittest.main()
