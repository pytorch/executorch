# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np
import torch

# The image encoder needs Transformers 5.16 or later. Without it every test
# here skips, import errors in the code under test included.
try:
    import transformers.models.muse_glimmer.modeling_muse_glimmer as _modeling

    _HAS_MUSE_GLIMMER = hasattr(_modeling, "get_vision_pixel_shuffle_index")
except ImportError:
    _HAS_MUSE_GLIMMER = False

if _HAS_MUSE_GLIMMER:
    from executorch.backends.native.examples.hf_llm.export_image_encoder import (
        build_image_encoder,
    )
    from executorch.backends.native.examples.hf_llm.gguf_mmproj import load_mmproj
    from executorch.backends.native.test.image_encoder_fixtures import (
        eager_rows,
        encoder_inputs,
        image,
        load_encoder,
        mmproj_metadata,
        mmproj_tensors,
        reference_model,
        write_mmproj,
    )
    from executorch.extension.llm.export.gguf import ExportableGGUFTensor


@unittest.skipUnless(_HAS_MUSE_GLIMMER, "needs Transformers 5.16 or later")
class GgufMmprojTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # One thread keeps the float comparisons reproducible.
        cls._threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls._threads)

    def test_official_folded_layout_matches_hf_on_rectangular_images(self):
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "mmproj.gguf")
            write_mmproj(path, reference)
            encoder = load_encoder(path, reference)
            for i, hw in enumerate(((6, 8), (4, 4), (2, 4), (8, 6))):
                with self.subTest(grid=hw), torch.no_grad():
                    patches, grid = image(reference, hw, i)
                    torch.testing.assert_close(
                        encoder(**encoder_inputs(encoder, patches, grid)),
                        eager_rows(reference, patches, grid),
                        rtol=1e-4,
                        atol=2e-6,
                    )

    def test_projector_aliases_load_the_same_parameters(self):
        reference = reference_model()
        tensors = mmproj_tensors(reference)
        for i, name in enumerate(
            ("mm.adapter_fc.weight", "mm.adapter_proj.weight", "mm.vision_proj.weight")
        ):
            tensors[name] = tensors.pop(f"mm.{i}.weight")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "mmproj.gguf")
            write_mmproj(path, reference, tensors=tensors)
            encoder = load_encoder(path, reference)
            for fqn in (
                "vision_adapter.fc1.weight",
                "vision_adapter.fc2.weight",
                "vision_projection.weight",
            ):
                torch.testing.assert_close(
                    encoder.get_parameter(fqn),
                    reference.model.get_parameter(fqn),
                    rtol=0,
                    atol=0,
                    msg=fqn,
                )

    def test_float16_tensors_load_as_float32(self):
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "mmproj.gguf")
            write_mmproj(path, reference, dtypes={"v.pre_ln.weight": np.float16})
            weight = load_encoder(path, reference).vision_tower.ln_pre.weight
            self.assertEqual(weight.dtype, torch.float32)
            torch.testing.assert_close(
                weight,
                reference.model.vision_tower.ln_pre.weight.half().float(),
                rtol=0,
                atol=0,
            )

    def test_packed_qk_rows_and_bias_permutations_are_preserved(self):
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "mmproj.gguf")
            raw = write_mmproj(path, reference, packed=True)
            encoder = load_encoder(path, reference)
            for i in range(4):
                for role in ("q", "k"):
                    layer = encoder.vision_tower.layers[i].attn
                    weight = layer.q_proj.weight if role == "q" else layer.k_proj.weight
                    self.assertIsInstance(weight, ExportableGGUFTensor)
                    self.assertEqual(weight.orig_dtype, torch.float32)
                    source = torch.from_numpy(raw[f"v.blk.{i}.attn_{role}.weight"])
                    expected = (
                        source.reshape(4, 4, 2, source.shape[-1])
                        .transpose(1, 2)
                        .reshape(source.shape)
                    )
                    torch.testing.assert_close(weight.raw, expected, rtol=0, atol=0)
                    original = reference.model.vision_tower.layers[i].attn
                    bias = original.q_proj.bias if role == "q" else original.k_proj.bias
                    actual = layer.q_proj.bias if role == "q" else layer.k_proj.bias
                    torch.testing.assert_close(actual, bias, rtol=0, atol=0)
            # The other linears take the plain path and stay packed too.
            for name, weight in (
                (
                    "v.blk.0.attn_v.weight",
                    encoder.vision_tower.layers[0].attn.v_proj.weight,
                ),
                (
                    "v.blk.0.ffn_up.weight",
                    encoder.vision_tower.layers[0].mlp.fc1.weight,
                ),
                ("mm.2.weight", encoder.vision_projection.weight),
            ):
                with self.subTest(name=name):
                    self.assertIsInstance(weight, ExportableGGUFTensor)
                    torch.testing.assert_close(
                        weight.raw, torch.from_numpy(raw[name]), rtol=0, atol=0
                    )

    def _assert_same_parameters(self, actual, expected):
        expected = dict(expected.named_parameters())
        for fqn, value in actual.named_parameters():
            torch.testing.assert_close(value, expected[fqn], rtol=0, atol=0, msg=fqn)

    def test_another_projector_type_is_refused_unless_accepted(self):
        reference = reference_model()
        metadata = mmproj_metadata(reference) | {
            "clip.projector_type": "other_projector"
        }
        with tempfile.TemporaryDirectory() as tmp:
            named, other = Path(tmp, "named.gguf"), Path(tmp, "other.gguf")
            write_mmproj(named, reference)
            write_mmproj(other, reference, metadata=metadata)
            with self.assertRaisesRegex(
                ValueError, "projector 'other_projector' .*accept_projector_types"
            ):
                load_encoder(other, reference)
            with self.assertRaisesRegex(ValueError, "'other_projector'"):
                load_encoder(other, reference, ("another_projector",))
            with self.assertRaisesRegex(TypeError, "collection of names"):
                load_encoder(other, reference, "other_projector")
            self._assert_same_parameters(
                load_encoder(other, reference, ("other_projector",)),
                load_encoder(named, reference),
            )

    def test_an_accepted_projector_type_with_other_tensors_is_refused(self):
        reference = reference_model()
        metadata = mmproj_metadata(reference) | {
            "clip.projector_type": "other_projector"
        }
        base = mmproj_tensors(reference)
        missing = dict(base)
        del missing["mm.2.weight"]
        cases = [
            (missing, "missing HF parameters"),
            (
                base | {"v.unrecognized.weight": torch.zeros(8)},
                "unsupported mmproj tensor",
            ),
            (base | {"v.post_ln.bias": torch.zeros(16)}, "shape disagrees"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for i, (tensors, message) in enumerate(cases):
                with self.subTest(case=i):
                    path = Path(tmp, f"bad{i}.gguf")
                    write_mmproj(path, reference, tensors=tensors, metadata=metadata)
                    with self.assertRaisesRegex(
                        ValueError, f"{message}.*projector 'other_projector', accepted"
                    ):
                        load_encoder(path, reference, ("other_projector",))

    def test_loads_matching_optional_attention_metadata(self):
        reference = reference_model()
        vc = reference.config.vision_config
        metadata = mmproj_metadata(reference) | {
            "clip.vision.attention.head_dim": vc.hidden_size // vc.num_attention_heads,
            "clip.vision.attention.head_count_kv": vc.num_attention_heads,
        }
        with tempfile.TemporaryDirectory() as tmp:
            plain, keyed = Path(tmp, "plain.gguf"), Path(tmp, "keyed.gguf")
            write_mmproj(plain, reference)
            write_mmproj(keyed, reference, metadata=metadata)
            self._assert_same_parameters(
                load_encoder(keyed, reference), load_encoder(plain, reference)
            )

    def test_flat_patch_kernel_loads_unchanged(self):
        reference = reference_model()
        kernel = reference.model.vision_tower.patch_embedder.patch_embedding.weight
        tensors = mmproj_tensors(reference)
        tensors["v.patch_embd.weight"] = kernel.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "mmproj.gguf")
            write_mmproj(path, reference, tensors=tensors)
            loaded = load_encoder(path, reference).vision_tower.patch_embedder
            torch.testing.assert_close(
                loaded.patch_embedding.weight, kernel, rtol=0, atol=0
            )

    @staticmethod
    def _two_plane_tensors(reference, slots=(0, 1)):
        vc = reference.config.vision_config
        kernel = reference.model.vision_tower.patch_embedder.patch_embedding.weight
        planes = kernel.detach().reshape(
            vc.hidden_size, vc.patch_temporal, 3, vc.patch_size, vc.patch_size
        )
        tensors = mmproj_tensors(reference)
        tensors["v.patch_embd.weight"] = planes[:, slots[0]].clone()
        tensors["v.patch_embd.weight.1"] = planes[:, slots[1]].clone()
        return tensors

    @staticmethod
    def _release_metadata(reference):
        metadata = mmproj_metadata(reference)
        del metadata["clip.projector_type"]
        return metadata | {"clip.vision.projector_type": "muse-glimmer-1.5"}

    def test_two_plane_patch_kernel_loads_as_the_flat_kernel(self):
        reference = reference_model()
        kernel = reference.model.vision_tower.patch_embedder.patch_embedding.weight
        metadata = self._release_metadata(reference)
        with tempfile.TemporaryDirectory() as tmp:
            path, swapped = Path(tmp, "planes.gguf"), Path(tmp, "swapped.gguf")
            write_mmproj(
                path,
                reference,
                tensors=self._two_plane_tensors(reference),
                metadata=metadata,
            )
            write_mmproj(
                swapped,
                reference,
                tensors=self._two_plane_tensors(reference, slots=(1, 0)),
                metadata=metadata,
            )
            encoder = load_encoder(path, reference)
            torch.testing.assert_close(
                encoder.vision_tower.patch_embedder.patch_embedding.weight,
                kernel,
                rtol=0,
                atol=0,
            )
            # Image patches repeat both slots, so only the kernel shows the
            # slot order.
            self.assertFalse(
                torch.equal(
                    load_encoder(swapped, reference).get_parameter(
                        "vision_tower.patch_embedder.patch_embedding.weight"
                    ),
                    kernel,
                )
            )
            with torch.no_grad():
                patches, grid = image(reference, (6, 8), 0)
                torch.testing.assert_close(
                    encoder(**encoder_inputs(encoder, patches, grid)),
                    eager_rows(reference, patches, grid),
                    rtol=1e-4,
                    atol=2e-6,
                )

    def test_rejects_mismatched_patch_planes(self):
        reference = reference_model()
        vc = reference.config.vision_config
        planes = self._two_plane_tensors(reference)
        lone = dict(planes)
        del lone["v.patch_embd.weight"]
        flat = reference.model.vision_tower.patch_embedder.patch_embedding.weight
        cases = [
            (lone, {}, "lack 'v.patch_embd.weight'"),
            (
                planes
                | {"v.patch_embd.weight.1": torch.zeros(vc.hidden_size, 3, 2, 3)},
                {},
                "plane 'v.patch_embd.weight.1' shape",
            ),
            (
                planes | {"v.patch_embd.weight": flat.detach().clone()},
                {},
                "plane 'v.patch_embd.weight' shape",
            ),
            (planes, {"v.patch_embd.weight.1": np.float16}, "differ in dtype"),
            (
                planes | {"v.patch_embd.weight.2": planes["v.patch_embd.weight"]},
                {},
                "unsupported mmproj tensor 'v.patch_embd.weight.2'",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for i, (tensors, dtypes, message) in enumerate(cases):
                with self.subTest(case=i):
                    path = Path(tmp, f"bad{i}.gguf")
                    write_mmproj(path, reference, tensors=tensors, dtypes=dtypes)
                    with self.assertRaisesRegex(ValueError, message):
                        load_encoder(path, reference)
            config = copy.deepcopy(reference.config)
            config.vision_config.patch_temporal = 1
            path = Path(tmp, "one_slot.gguf")
            write_mmproj(path, reference, tensors=planes)
            with self.assertRaisesRegex(ValueError, "patch_temporal 2"):
                load_mmproj(build_image_encoder(config), str(path))

    def test_q4_1_and_q8_0_rows_stay_packed(self):
        reference = reference_model()
        q4_1 = gguf.GGMLQuantizationType.Q4_1
        roles = {"attn_out": "attn.proj", "ffn_up": "mlp.fc1"}
        roles |= {"attn_v": "attn.v_proj", "ffn_down": "mlp.fc2"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "mmproj.gguf")
            quant_types = {
                f"v.blk.{i}.{role}.weight": q4_1
                for i in range(4)
                for role in ("attn_q", "attn_k", "attn_out", "ffn_up")
            }
            raw = write_mmproj(path, reference, packed=True, quant_types=quant_types)
            encoder = load_encoder(path, reference)
            for i in range(4):
                for role, part in roles.items():
                    name = f"v.blk.{i}.{role}.weight"
                    weight = encoder.get_parameter(
                        f"vision_tower.layers.{i}.{part}.weight"
                    )
                    self.assertIsInstance(weight, ExportableGGUFTensor)
                    self.assertEqual(
                        weight.ggml_type, "q4_1" if name in quant_types else "q8_0"
                    )
                    torch.testing.assert_close(
                        weight.raw, torch.from_numpy(raw[name]), rtol=0, atol=0
                    )

    def test_rejects_missing_ambiguous_and_unknown_tensors(self):
        reference = reference_model()
        base = mmproj_tensors(reference)
        missing = dict(base)
        del missing["mm.2.weight"]
        cases = [
            (missing, "missing HF parameters"),
            (
                base | {"mm.vision_proj.weight": base["mm.2.weight"]},
                "multiple mmproj tensors",
            ),
            (
                base | {"v.unrecognized.weight": torch.zeros(8)},
                "unsupported mmproj tensor",
            ),
            (
                base | {"v.patch_embd.weight": torch.zeros(32, 3, 3, 3)},
                "patch kernel shape",
            ),
            (base | {"v.post_ln.bias": torch.zeros(16)}, "shape disagrees"),
            (
                base | {"v.blk.0.attn_q.weight": base["v.blk.0.attn_q.weight"][:-1]},
                "shape disagrees",
            ),
            (
                base | {"v.blk.9.attn_q.weight": base["v.blk.0.attn_q.weight"]},
                "names no HF parameter",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for i, (tensors, message) in enumerate(cases):
                with self.subTest(case=i):
                    path = Path(tmp, f"bad{i}.gguf")
                    write_mmproj(path, reference, tensors=tensors)
                    with self.assertRaisesRegex(ValueError, message):
                        load_encoder(path, reference)
            path = Path(tmp, "packed_table.gguf")
            write_mmproj(path, reference, packed={"v.position_embd.weight"})
            with self.assertRaisesRegex(ValueError, "packed mmproj layout"):
                load_encoder(path, reference)

    def test_rejects_a_folded_kernel_for_one_temporal_slot(self):
        reference = reference_model()
        config = copy.deepcopy(reference.config)
        config.vision_config.patch_temporal = 1
        encoder = build_image_encoder(config)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "mmproj.gguf")
            write_mmproj(path, reference)
            with self.assertRaisesRegex(ValueError, "patch_temporal 2"):
                load_mmproj(encoder, str(path))

    def test_rejects_metadata_mismatches(self):
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "bad.gguf")
            cases = [
                ({"clip.vision.attention.head_count": 8}, "head_count"),
                ({"clip.vision.attention.head_dim": 16}, "head_dim"),
                ({"clip.vision.attention.head_count_kv": 2}, "head_count_kv"),
                ({"clip.vision.embedding_length": 64}, "embedding_length"),
                ({"clip.vision.feed_forward_length": 32}, "feed_forward_length"),
                ({"clip.vision.block_count": 3}, "block_count"),
                ({"clip.vision.patch_size": 4}, "patch_size"),
                ({"clip.vision.attention.layer_norm_epsilon": 0.5}, "epsilon"),
                ({"clip.vision.spatial_merge_size": 4}, "merge size"),
                ({"clip.has_vision_encoder": False}, "has_vision_encoder"),
            ]
            for change, message in cases:
                with self.subTest(change=change):
                    write_mmproj(
                        path, reference, metadata=mmproj_metadata(reference) | change
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        load_encoder(path, reference)
            with self.subTest(arch="llama"):
                write_mmproj(path, reference, arch="llama")
                with self.assertRaisesRegex(ValueError, "architecture"):
                    load_encoder(path, reference)

    def test_rejects_a_missing_key_and_a_packed_non_matrix(self):
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "bad.gguf")
            metadata = mmproj_metadata(reference)
            del metadata["clip.vision.block_count"]
            write_mmproj(path, reference, metadata=metadata)
            with self.assertRaisesRegex(
                ValueError, "missing metadata 'clip.vision.block_count'"
            ):
                load_encoder(path, reference)
            write_mmproj(path, reference, packed=["v.position_embd.weight"])
            with self.assertRaisesRegex(ValueError, "layout for 'v.position_embd"):
                load_encoder(path, reference)
            tensors = mmproj_tensors(reference)
            name = "v.blk.0.ffn_up.weight"
            tensors[name] = tensors[name].reshape(2, -1, 32)
            write_mmproj(path, reference, tensors=tensors, packed=[name])
            with self.assertRaisesRegex(ValueError, f"layout for '{name}'"):
                load_encoder(path, reference)

    def test_reads_the_projector_type_from_either_key(self):
        reference = reference_model()
        metadata = mmproj_metadata(reference)
        metadata["clip.vision.projector_type"] = metadata.pop("clip.projector_type")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "mmproj.gguf")
            write_mmproj(path, reference, metadata=metadata)
            load_encoder(path, reference)
            del metadata["clip.vision.projector_type"]
            write_mmproj(path, reference, metadata=metadata)
            with self.assertRaisesRegex(ValueError, "projector None"):
                load_encoder(path, reference)

    def test_prefers_the_vision_projector_type_and_accepts_the_release_name(self):
        reference = reference_model()
        base = mmproj_metadata(reference)
        loads = [
            self._release_metadata(reference),
            base | {"clip.projector_type": "muse-glimmer-1.5"},
            base
            | {
                "clip.projector_type": "other_projector",
                "clip.vision.projector_type": "muse-glimmer",
            },
        ]
        refused = [
            (
                base | {"clip.vision.projector_type": "other_projector"},
                "other_projector",
            ),
            (
                base | {"clip.vision.projector_type": "example-unknown-type"},
                "example-unknown-type",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            named = Path(tmp, "named.gguf")
            write_mmproj(named, reference)
            for i, metadata in enumerate(loads):
                with self.subTest(loads=i):
                    path = Path(tmp, f"loads{i}.gguf")
                    write_mmproj(path, reference, metadata=metadata)
                    self._assert_same_parameters(
                        load_encoder(path, reference), load_encoder(named, reference)
                    )
            for i, (metadata, kind) in enumerate(refused):
                with self.subTest(refused=i):
                    path = Path(tmp, f"refused{i}.gguf")
                    write_mmproj(path, reference, metadata=metadata)
                    with self.assertRaisesRegex(
                        ValueError, f"projector '{kind}' .*accept_projector_types"
                    ):
                        load_encoder(path, reference)

    def test_refuses_model_types_without_an_mmproj_table(self):
        reference = reference_model()
        encoder = build_image_encoder(reference.config)
        encoder.config = copy.deepcopy(encoder.config)
        encoder.config.model_type = "other"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "mmproj.gguf")
            write_mmproj(path, reference)
            with self.assertRaisesRegex(NotImplementedError, "'other'"):
                load_mmproj(encoder, str(path))
