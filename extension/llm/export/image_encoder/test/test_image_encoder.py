# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
import transformers
from executorch.extension.llm.export.image_encoder import (
    export_image_encoder,
    IMAGE_ENCODERS,
    MuseGlimmerImageEncoder,
)
from executorch.extension.llm.export.image_encoder.attention import (
    segment_attention_forward,
)
from executorch.extension.llm.export.image_encoder.geometry import segment_mask

try:
    import transformers.models.muse_glimmer.modeling_muse_glimmer as modeling
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    _HAS_MUSE_GLIMMER = hasattr(modeling, "get_vision_pixel_shuffle_index")
except ImportError:
    _HAS_MUSE_GLIMMER = False

# Patch grids, several of them spanning several attention windows.
_GRIDS = ((6, 8), (4, 4), (2, 4), (8, 6), (10, 12))
# Transformers 5.24 reads the position table at (w, h), as the reference model
# does; earlier releases read it at (h, w).
_HF_READS_TABLE_AT_WH = tuple(
    int(part) for part in transformers.__version__.split(".")[:2]
) >= (5, 24)


def _config(pos_side=4):
    return MuseGlimmerConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "pos_emb_height": pos_side,
            "pos_emb_width": pos_side,
            "patch_size": 2,
        },
        projector_hidden_size=32,
        out_hidden_size=128,
    )


def _model(config=None):
    torch.manual_seed(0)
    model = MuseGlimmerForConditionalGeneration(config or _config()).eval()
    with torch.no_grad():
        for value in model.model.parameters():
            value.normal_(0, 0.1)
    return model


@contextlib.contextmanager
def _reference_positions(order="wh"):
    """Makes Transformers read the position table at (w, h) for "wh", as the
    reference model does, or at (h, w) for "hw"."""
    if _HF_READS_TABLE_AT_WH == (order == "wh"):
        yield
        return
    original = modeling.get_vision_interpolation_indices_and_weights

    def swapped(grid_thw, *args, **kwargs):
        return original(grid_thw[:, [0, 2, 1]], *args, **kwargs)

    with mock.patch.object(
        modeling, "get_vision_interpolation_indices_and_weights", side_effect=swapped
    ):
        yield


def _features(reference, patches, grid):
    with torch.no_grad():
        return reference.model.get_image_features(
            patches, torch.tensor([[1, *grid]])
        ).pooler_output[0]


def _expected(reference, patches, grid, order="wh"):
    """Transformers' rows for one image, as an encoder returns them."""
    with _reference_positions(order):
        return _features(reference, patches, grid)[None]


def _sampled_positions(table, side, h, w):
    """The reference model's position embeddings for an h x w patch grid: the
    table resampled with grid_sample at meshgrid(h, w, indexing="xy"), which
    takes its first coordinate as the width."""
    grid = table.view(side, side, -1).permute(2, 0, 1)[None]
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w)
    coords = torch.stack(torch.meshgrid(ys, xs, indexing="xy"), dim=-1)
    sampled = F.grid_sample(
        grid, coords.reshape(1, 1, -1, 2), mode="bilinear", align_corners=False
    )
    return sampled[0, :, 0].T


def _sampled_positions_hw(table, side, h, w):
    """Position embeddings that read the table at (h, w) for an h x w patch
    grid: the table resampled with grid_sample, zero padded, patch (r, c) at
    x = c and y = r."""
    grid = table.view(side, side, -1).permute(2, 0, 1)[None]
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w)
    yx = torch.cartesian_prod(ys, xs)
    sampled = F.grid_sample(
        grid,
        yx[:, [1, 0]].reshape(1, 1, -1, 2),
        mode="bilinear",
        align_corners=False,
        padding_mode="zeros",
    )
    return sampled[0, :, 0].T


def _tapped_positions(encoder, grid):
    embedder = encoder.vision_tower.patch_embedder
    table = embedder.position_embedding_table.weight.detach()
    geometry = encoder.geometry(*grid)
    positions = (
        table[geometry["interp_indices"]] * geometry["interp_weights"][:, :, None]
    ).sum(1)
    return positions, _sampled_positions_hw(table, embedder.num_grid_per_side, *grid)


class SegmentAttentionTest(unittest.TestCase):
    def test_window_mask_keeps_rows_within_their_window(self) -> None:
        mask = segment_mask(torch.tensor([0, 2, 2, 5]), 5)
        allowed = torch.tensor(
            [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0]] + [[0, 0, 1, 1, 1]] * 3
        ).bool()
        self.assertEqual(tuple(mask.shape), (1, 1, 5, 5))
        self.assertTrue(torch.equal(mask[0, 0] == 0, allowed))
        self.assertTrue(torch.isneginf(mask[0, 0][~allowed]).all())

    def test_refuses_what_it_does_not_implement(self) -> None:
        q = torch.zeros(1, 2, 3, 4)
        cases = (
            ({"dropout": 0.1}, "dropout"),
            ({"attention_mask": torch.zeros(1, 1, 3, 3)}, "takes segment_mask"),
            ({"cu_seq_lens_q": torch.tensor([0, 3])}, "cu_seq_lens_q"),
        )
        for kwargs, message in cases:
            with self.subTest(kwargs=list(kwargs)):
                with self.assertRaisesRegex(ValueError, message):
                    segment_attention_forward(
                        None, q, q, q, kwargs.pop("attention_mask", None), **kwargs
                    )

    def test_mask_takes_the_query_dtype(self) -> None:
        mask = segment_mask(torch.tensor([0, 2, 3]), 3)
        sdpa = F.scaled_dot_product_attention
        for dtype in (torch.bfloat16, torch.float16):
            q = torch.zeros(1, 2, 3, 4, dtype=dtype)
            with self.subTest(dtype=dtype), mock.patch.object(
                F, "scaled_dot_product_attention", wraps=sdpa
            ) as call:
                output, _ = segment_attention_forward(
                    None, q, q, q, None, segment_mask=mask
                )
                self.assertEqual(call.call_args.kwargs["attn_mask"].dtype, dtype)
                self.assertEqual(output.dtype, dtype)


@unittest.skipUnless(
    _HAS_MUSE_GLIMMER,
    "needs Transformers 5.16 or later: "
    "pip install -r backends/native/requirements.txt",
)
class MuseGlimmerImageEncoderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reference = _model()
        self.wrapped = _model()
        self.encoder = IMAGE_ENCODERS["muse_glimmer"][1](self.wrapped).eval()

    def _patches(self, grid, seed):
        generator = torch.Generator().manual_seed(seed)
        rows = grid[0] * grid[1]
        return torch.randn(rows, self.encoder.patch_dim, generator=generator)

    def test_matches_get_image_features(self) -> None:
        for i, grid in enumerate(_GRIDS):
            with self.subTest(grid=grid), torch.no_grad():
                patches = self._patches(grid, i)
                torch.testing.assert_close(
                    self.encoder(patches, **self.encoder.geometry(*grid)),
                    _expected(self.reference, patches, grid),
                    rtol=1e-5,
                    atol=1e-6,
                )

    def test_runs_in_bfloat16(self) -> None:
        encoder = self.encoder.to(torch.bfloat16)
        grid = _GRIDS[-1]
        patches = self._patches(grid, 0)
        with torch.no_grad():
            output = encoder(patches, **encoder.geometry(*grid))
        self.assertEqual(output.dtype, torch.bfloat16)
        torch.testing.assert_close(
            output.float(),
            _expected(self.reference, patches, grid),
            rtol=0.05,
            atol=0.05,
        )

    def test_returns_one_batch_of_rows(self) -> None:
        program = export_image_encoder(self.encoder, 256)
        (output,) = (n for n in program.graph.nodes if n.op == "output")
        exported = output.args[0][0].meta["val"].shape
        self.assertEqual(len(exported), 3)
        self.assertEqual(exported[0], 1)
        self.assertEqual(exported[2], self.reference.config.text_config.hidden_size)
        for i, grid in enumerate(_GRIDS):
            with self.subTest(grid=grid), torch.no_grad():
                patches = self._patches(grid, i)
                inputs = self.encoder.geometry(*grid)
                rows = grid[0] * grid[1] // self.encoder.merge**2
                shape = (1, rows, self.reference.config.text_config.hidden_size)
                self.assertEqual(tuple(self.encoder(patches, **inputs).shape), shape)
                self.assertEqual(
                    tuple(program.module()(patches=patches, **inputs).shape), shape
                )

    def test_position_order_names_the_axes_its_geometry_reads(self) -> None:
        tower = self.encoder.vision_tower
        embedder = tower.patch_embedder
        self.assertIn(self.encoder.position_order, ("hw", "wh"))
        h, w = 4, 8
        geometry = self.encoder.geometry(h, w)
        hw = modeling.get_vision_position_ids(torch.tensor([[1, h, w]]), 1)
        orders = {"hw": hw, "wh": hw.flip(-1)}
        sizes = {"hw": (h, w), "wh": (w, h)}
        for order, positions in orders.items():
            cos, _ = tower.rotary_emb(
                torch.zeros(()), (positions + 1)[geometry["window_index"]]
            )
            indices, _ = modeling.get_vision_interpolation_indices_and_weights(
                torch.tensor([[1, *sizes[order]]]),
                num_grid_per_side=embedder.num_grid_per_side,
                mode=embedder.interpolation_mode,
                align_corners=embedder.interpolation_align_corners,
                spatial_merge_size=1,
                padding=embedder.interpolation_padding,
            )
            declared = order == self.encoder.position_order
            with self.subTest(order=order):
                self.assertEqual(torch.equal(cos, geometry["rope_cos"]), declared)
                self.assertEqual(
                    torch.equal(indices, geometry["interp_indices"]), declared
                )

    def test_position_taps_read_the_table_as_the_reference_model(self) -> None:
        embedder = self.encoder.vision_tower.patch_embedder
        table = embedder.position_embedding_table.weight.detach()
        side = embedder.num_grid_per_side
        for grid in ((4, 6), (6, 4), (2, 8), (4, 4)):
            with self.subTest(grid=grid):
                geometry = self.encoder.geometry(*grid)
                positions = (
                    table[geometry["interp_indices"]]
                    * geometry["interp_weights"][:, :, None]
                ).sum(1)
                torch.testing.assert_close(
                    positions, _sampled_positions(table, side, *grid)
                )

    def test_geometry_is_what_transformers_derives(self) -> None:
        recorded = {}

        def recording(name):
            original = getattr(modeling, name)

            def record(*args, **kwargs):
                recorded[name] = original(*args, **kwargs)
                return recorded[name]

            return mock.patch.object(modeling, name, side_effect=record)

        tower = self.reference.model.vision_tower
        rope = tower.rotary_emb.register_forward_hook(
            lambda module, args, output: recorded.__setitem__("rope", output)
        )
        names = (
            "get_vision_window_index",
            "get_vision_interpolation_indices_and_weights",
            "get_vision_pixel_shuffle_index",
        )
        try:
            for i, grid in enumerate(((6, 8), (8, 6), (10, 12))):
                with self.subTest(grid=grid):
                    geometry = self.encoder.geometry(*grid)
                    # Recording wraps the (w, h) reading, so it is entered first.
                    with _reference_positions(), recording(names[0]), recording(
                        names[1]
                    ), recording(names[2]):
                        _features(self.reference, self._patches(grid, i), grid)
                    window, cu_windows = recorded[names[0]]
                    indices, weights = recorded[names[1]]
                    exact = {
                        "window_index": window,
                        "reverse_index": torch.argsort(window),
                        "interp_indices": indices,
                        "interp_weights": weights,
                        "pixel_index": recorded[names[2]],
                        "rope_cos": recorded["rope"][0],
                        "rope_sin": recorded["rope"][1],
                    }
                    for name, want in exact.items():
                        torch.testing.assert_close(
                            geometry[name], want, rtol=0, atol=0, msg=name
                        )
                    # A row attends a column exactly when Transformers puts
                    # them in one window.
                    rows = grid[0] * grid[1]
                    window_of = torch.zeros(rows, dtype=torch.long)
                    for k in range(len(cu_windows) - 1):
                        window_of[cu_windows[k] : cu_windows[k + 1]] = k
                    same = window_of[:, None] == window_of[None, :]
                    self.assertTrue(
                        torch.equal(geometry["window_mask"][0, 0] == 0, same)
                    )
        finally:
            rope.remove()

    def test_one_export_serves_every_image_within_its_bound(self) -> None:
        program = export_image_encoder(self.encoder, 256)
        targets = {
            str(n.target) for n in program.graph.nodes if n.op == "call_function"
        }
        geometry_ops = (
            "aten.argsort.default",
            "aten.sort.default",
            "aten.flip.default",
            "aten.item.default",
            "aten.cos.default",
            "aten.sin.default",
            "aten.eq.Tensor",
            "aten.ge.Tensor",
        )
        for op in geometry_ops:
            self.assertNotIn(op, targets)
        for i, grid in enumerate(_GRIDS):
            with self.subTest(grid=grid), torch.no_grad():
                patches = self._patches(grid, i)
                torch.testing.assert_close(
                    program.module()(patches=patches, **self.encoder.geometry(*grid)),
                    _expected(self.reference, patches, grid),
                    rtol=1e-5,
                    atol=1e-6,
                )

    def test_rejects_grids_and_bounds_it_cannot_serve(self) -> None:
        for grid in ((3, 4), (0, 4), (2, 2)):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                self.encoder.geometry(*grid)
        for maximum in (0, 4, 6, 10):
            with self.subTest(maximum=maximum):
                with self.assertRaises(ValueError):
                    self.encoder.dynamic_shapes(maximum)
                with self.assertRaises(ValueError):
                    self.encoder.example(maximum)
        self.assertIsNone(self.encoder.dynamic_shapes(8))

    def test_export_refuses_images_beyond_its_bound(self) -> None:
        program = export_image_encoder(self.encoder, 16)
        inside, beyond = (2, 8), (4, 6)
        with torch.no_grad():
            program.module()(
                patches=self._patches(inside, 0), **self.encoder.geometry(*inside)
            )
            with self.assertRaisesRegex(RuntimeError, "<= 16"):
                program.module()(
                    patches=self._patches(beyond, 0), **self.encoder.geometry(*beyond)
                )

    def test_refuses_vision_layers_of_unknown_kinds(self) -> None:
        model = _model()
        model.config.vision_config.layer_types[0] = "sliding_attention"
        with self.assertRaisesRegex(ValueError, "sliding_attention"):
            IMAGE_ENCODERS["muse_glimmer"][1](model)

    def test_examples_stay_within_the_bound(self) -> None:
        for maximum in (8, 12, 64, 16384):
            with self.subTest(maximum=maximum):
                rows = self.encoder.example(maximum)["patches"].shape[0]
                self.assertGreaterEqual(rows, 8)
                self.assertLessEqual(rows, maximum)

    def test_registry_builds_the_model_the_encoder_wraps(self) -> None:
        auto_class, _ = IMAGE_ENCODERS["muse_glimmer"]
        self.assertIsInstance(
            auto_class.from_config(self.reference.config),
            MuseGlimmerForConditionalGeneration,
        )

    def test_holds_only_vision_parameters_under_their_hf_names(self) -> None:
        names = {name for name, _ in self.encoder.named_parameters()}
        base = {name for name, _ in self.wrapped.model.named_parameters()}
        self.assertTrue(names)
        self.assertLessEqual(names, base)
        self.assertFalse({n for n in names if n.startswith("language_model.")})

    def test_leaves_the_text_decoder_usable(self) -> None:
        with torch.no_grad():
            logits = self.wrapped(input_ids=torch.tensor([[1, 2, 3]])).logits
        self.assertEqual(tuple(logits.shape), (1, 3, 128))

    def test_transformers_own_vision_forward_refuses_segment_attention(
        self,
    ) -> None:
        # The wrapped model shares the encoder's vision modules; its own path
        # must fail rather than attend across windows.
        grid = (6, 8)
        with self.assertRaisesRegex(ValueError, "cu_seq_lens_q"):
            _expected(self.wrapped, self._patches(grid, 0), grid)

    def test_leaves_the_config_and_models_sharing_it_alone(self) -> None:
        config = _config()
        sibling = _model(config)
        IMAGE_ENCODERS["muse_glimmer"][1](_model(config))
        self.assertNotEqual(
            config.vision_config._attn_implementation, "flash_segment_mask"
        )
        grid = (6, 8)
        torch.testing.assert_close(
            _expected(sibling, self._patches(grid, 0), grid),
            _expected(self.reference, self._patches(grid, 0), grid),
            rtol=0,
            atol=0,
        )
        IMAGE_ENCODERS["muse_glimmer"][1](_model(config))
        self.assertNotEqual(
            config.vision_config._attn_implementation, "flash_segment_mask"
        )


@unittest.skipUnless(_HAS_MUSE_GLIMMER, "needs Transformers 5.16 or later")
class MuseGlimmerPositionOrderTest(unittest.TestCase):
    # Non-square grids, two of them wider than the 32-wide table, whose edge
    # taps fall outside it and read zero.
    _GRIDS = ((4, 6), (6, 4), (2, 8), (2, 34), (36, 4))

    def setUp(self) -> None:
        config = _config(pos_side=32)
        self.reference = _model(config)
        self.encoder = MuseGlimmerImageEncoder(_model(config), "hw").eval()
        self.encoder_wh = MuseGlimmerImageEncoder(_model(config), "wh").eval()

    def test_height_width_taps_read_the_table_at_height_then_width(self) -> None:
        for grid in self._GRIDS + ((4, 4),):
            with self.subTest(grid=grid):
                torch.testing.assert_close(*_tapped_positions(self.encoder, grid))

    def test_width_height_taps_do_not(self) -> None:
        for grid in self._GRIDS:
            with self.subTest(grid=grid), self.assertRaises(AssertionError):
                torch.testing.assert_close(*_tapped_positions(self.encoder_wh, grid))

    def test_matches_get_image_features_reading_height_then_width(self) -> None:
        for i, grid in enumerate(((6, 8), (8, 6), (2, 34))):
            with self.subTest(grid=grid), torch.no_grad():
                generator = torch.Generator().manual_seed(i)
                patches = torch.randn(
                    grid[0] * grid[1], self.encoder.patch_dim, generator=generator
                )
                torch.testing.assert_close(
                    self.encoder(patches, **self.encoder.geometry(*grid)),
                    _expected(self.reference, patches, grid, "hw"),
                    rtol=1e-5,
                    atol=1e-6,
                )

    def test_takes_its_position_order(self) -> None:
        self.assertEqual(self.encoder.position_order, "hw")
        self.assertEqual(self.encoder_wh.position_order, "wh")
        default = MuseGlimmerImageEncoder(_model(_config(pos_side=32)))
        self.assertEqual(default.position_order, "wh")

    def test_refuses_an_unknown_position_order_by_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "'yx'"):
            MuseGlimmerImageEncoder(_model(_config(pos_side=32)), "yx")
