# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gguf
import numpy as np
import torch

# The image encoder needs Transformers 5.16 or later. Only that is probed:
# a broken import of the code under test fails the tests.
try:
    import transformers.models.muse_glimmer.modeling_muse_glimmer as _modeling

    _HAS_MUSE_GLIMMER = hasattr(_modeling, "get_vision_pixel_shuffle_index")
except ImportError:
    _HAS_MUSE_GLIMMER = False

if _HAS_MUSE_GLIMMER:
    from executorch.backends.native.examples.hf_llm import export_image_encoder
    from executorch.backends.native.examples.hf_llm.export_image_encoder import (
        build_image_encoder,
        host_geometry_mismatches,
        main,
        vision_metadata,
    )
    from executorch.backends.native.examples.hf_llm.source_metadata import (
        config_identity,
    )
    from executorch.backends.native.serialization import (
        deserialize_program,
        validate_program,
    )
    from executorch.backends.native.serialization.schema import Dim
    from executorch.backends.native.test.image_encoder_fixtures import (
        dequantized_reference,
        eager_rows,
        encoder_inputs,
        image,
        load_encoder,
        mmproj_metadata,
        mmproj_tensors,
        reference_model,
        run_vision,
        write_inputs,
        write_mmproj,
    )
    from executorch.exir._serialize._ptn import read_ptn
    from executorch.exir.native import read_annotations, read_metadata, to_native
    from executorch.extension.llm.export.image_encoder import (
        export_image_encoder as export_encoder,
    )
    from huggingface_hub import ModelInfo, ResolvedRevision
    from transformers import AutoConfig

_RUNNER = os.environ.get("GGML_VISION_PTN_RUNNER")
# Relative L2 error bound of the runner's default precision against the F32
# dequantized control; attention that leaves its windows exceeds it.
_DEFAULT_ERROR = 3e-2
_VISION_ANNOTATIONS = {"vision": {"version": "0.1", "methods": {"vision_encoder": {}}}}


def _relative_error(actual, expected):
    return ((actual - expected).norm() / expected.norm()).item()


def _vision_metadata(reference):
    return {
        "vision.spatial_merge_size": reference.config.vision_config.merge_size,
        "vision.includes_projection": True,
        "vision.position_order": "wh",
    }


@unittest.skipUnless(_HAS_MUSE_GLIMMER, "needs Transformers 5.16 or later")
class ExportImageEncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # One thread keeps the float comparisons reproducible.
        cls._threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls._threads)

    def _assert_vision_contract(self, output, reference):
        """The PTN declares the vision namespace, and its one method returns
        ``[1, N, H]`` rows."""
        self.assertEqual(read_annotations(str(output)), _VISION_ANNOTATIONS)
        ptg, _ = read_ptn(str(output))
        (method,) = deserialize_program(ptg).methods
        self.assertEqual(method.name, "vision_encoder")
        (name,) = method.graph.outputs
        (value,) = (v for v in method.graph.tensor_values if v.name == name)
        hidden = reference.config.text_config.hidden_size
        self.assertEqual(len(value.meta.sizes), 3)
        self.assertEqual(value.meta.sizes[0], Dim(1, 1))
        self.assertEqual(value.meta.sizes[2], Dim(hidden, hidden))

    def _export_with_cli(self, root, reference, maximum, extra=(), metadata=None):
        """Runs the CLI on a local model directory; returns the PTN, its
        mmproj and the encoder it exported."""
        source, model = root / "mmproj.gguf", root / "model"
        write_mmproj(source, reference, metadata=metadata)
        reference.config.save_pretrained(str(model))
        output = root / f"vision{maximum}.ptn"
        argv = [
            "export_image_encoder",
            "--allow_geometry_mismatch",
            "--mmproj",
            str(source),
            "--model",
            str(model),
            "--output",
            str(output),
            "--max_patches",
            str(maximum),
            *extra,
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(
                export_image_encoder,
                "export_program",
                wraps=export_image_encoder.export_program,
            ) as exported,
        ):
            main()
        self.assertEqual(exported.call_args.args[1], maximum)
        return output, source, exported.call_args.args[0]

    def test_refuses_model_types_without_an_image_encoder(self):
        config = copy.deepcopy(reference_model().config)
        config.model_type = "other"
        with self.assertRaisesRegex(NotImplementedError, "'other'"):
            build_image_encoder(config)

    def test_cli_refuses_a_model_type_without_an_image_encoder(self):
        config = copy.deepcopy(reference_model().config)
        config.model_type = "other"
        for extra in ((), ("--vision_position_order", "hw")):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                argv = [
                    "export_image_encoder",
                    "--mmproj",
                    str(Path(tmp, "vision.gguf")),
                    "--model",
                    tmp,
                    "--output",
                    str(Path(tmp, "vision.ptn")),
                    *extra,
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(
                        export_image_encoder,
                        "resolve_hf_source",
                        return_value=(None, {}),
                    ),
                    patch.object(AutoConfig, "from_pretrained", return_value=config),
                    patch.object(export_image_encoder, "load_mmproj") as load,
                    self.assertRaises(SystemExit) as raised,
                ):
                    main()
                self.assertEqual(raised.exception.code, 2)
                load.assert_not_called()

    def test_cli_records_the_position_order(self):
        cases = (
            ((), "wh"),
            (("--vision_position_order", "wh"), "wh"),
            (("--vision_position_order", "hw"), "hw"),
        )
        for extra, order in cases:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                reference = reference_model()
                output, source, encoder = self._export_with_cli(
                    Path(tmp), reference, 8, extra
                )
                self.assertEqual(encoder.position_order, order)
                model = Path(tmp) / "model"
                self.assertEqual(
                    read_metadata(str(output)),
                    {
                        "general.source.gguf.sha256": hashlib.sha256(
                            source.read_bytes()
                        ).hexdigest(),
                        "general.source.config_json.sha256": hashlib.sha256(
                            (model / "config.json").read_bytes()
                        ).hexdigest(),
                        **config_identity(model),
                        **_vision_metadata(reference),
                        "vision.position_order": order,
                    },
                )

    def test_cli_refuses_an_unknown_position_order_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "export_image_encoder",
                "--mmproj",
                str(Path(tmp, "vision.gguf")),
                "--model",
                tmp,
                "--output",
                str(Path(tmp, "vision.ptn")),
                "--vision_position_order",
                "yx",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(export_image_encoder, "resolve_hf_source") as resolve,
                patch.object(export_image_encoder, "load_mmproj") as load,
                self.assertRaises(SystemExit) as raised,
            ):
                main()
        self.assertEqual(raised.exception.code, 2)
        resolve.assert_not_called()
        load.assert_not_called()

    def test_cli_refuses_a_geometry_the_native_host_does_not_compute(self):
        reference = reference_model()
        self.assertIn(
            "patch_size 2 (host: 14)", host_geometry_mismatches(reference.config)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference.config.save_pretrained(str(root / "model"))
            argv = [
                "export_image_encoder",
                "--mmproj",
                str(root / "missing.gguf"),
                "--model",
                str(root / "model"),
                "--output",
                str(root / "vision.ptn"),
                "--max_patches",
                "8",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(
                    export_image_encoder, "resolve_hf_source", return_value=(None, {})
                ),
                patch.object(export_image_encoder, "load_mmproj") as load,
                self.assertRaises(SystemExit) as raised,
            ):
                main()
            self.assertEqual(raised.exception.code, 2)
            load.assert_not_called()

    def test_host_geometry_matches_muse_glimmer_without_mismatches(self):
        config = copy.deepcopy(reference_model().config)
        vision = config.vision_config
        vision.patch_size, vision.patch_temporal, vision.merge_size = 14, 2, 2
        vision.pos_emb_height = vision.pos_emb_width = 32
        vision.hidden_size, vision.num_attention_heads = 1536, 16
        self.assertEqual(host_geometry_mismatches(config), [])

    def test_cli_refuses_to_overwrite_its_mmproj(self):
        with tempfile.TemporaryDirectory() as tmp:
            mmproj = Path(tmp, "vision.gguf")
            mmproj.write_bytes(b"weights")
            symlink, hardlink = Path(tmp, "symlink.ptn"), Path(tmp, "hardlink.ptn")
            symlink.symlink_to(mmproj)
            os.link(mmproj, hardlink)
            for output in (symlink, hardlink):
                argv = [
                    "export_image_encoder",
                    "--mmproj",
                    str(mmproj),
                    "--model",
                    tmp,
                    "--output",
                    str(output),
                ]
                with (
                    self.subTest(output=output.name),
                    patch.object(sys, "argv", argv),
                    patch.object(export_image_encoder, "resolve_hf_source") as resolve,
                    self.assertRaises(SystemExit) as raised,
                ):
                    main()
                self.assertEqual(raised.exception.code, 2)
                resolve.assert_not_called()
                self.assertEqual(mmproj.read_bytes(), b"weights")

    def test_cli_refuses_a_patch_bound_native_does_not_serve(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "export_image_encoder",
                "--mmproj",
                str(Path(tmp, "vision.gguf")),
                "--model",
                tmp,
                "--output",
                str(Path(tmp, "vision.ptn")),
                "--max_patches",
                "16388",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(export_image_encoder, "resolve_hf_source") as resolve,
                self.assertRaises(SystemExit) as raised,
            ):
                main()
            self.assertEqual(raised.exception.code, 2)
            resolve.assert_not_called()

    def test_builds_the_encoder_without_allocating_its_weights(self):
        encoder = build_image_encoder(reference_model().config)
        for name, value in encoder.named_parameters():
            self.assertTrue(value.is_meta, name)

    @unittest.skipUnless(
        os.environ.get("GGML_VISION_EXPORTER"), "needs the export binary"
    )
    def test_packaged_cli_help_starts(self):
        result = subprocess.run(
            [os.environ["GGML_VISION_EXPORTER"], "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ("--mmproj", "--model", "--output", "--max_patches"):
            self.assertIn(flag, result.stdout)

    def test_cli_export_respects_small_valid_patch_limits(self):
        reference = reference_model()
        for maximum in (8, 16):
            with self.subTest(maximum=maximum), tempfile.TemporaryDirectory() as tmp:
                output, source, encoder = self._export_with_cli(
                    Path(tmp), reference, maximum
                )
                model = Path(tmp) / "model"
                self.assertEqual(
                    read_metadata(str(output)),
                    {
                        "general.source.gguf.sha256": hashlib.sha256(
                            source.read_bytes()
                        ).hexdigest(),
                        "general.source.config_json.sha256": hashlib.sha256(
                            (model / "config.json").read_bytes()
                        ).hexdigest(),
                        **config_identity(model),
                        **_vision_metadata(reference),
                    },
                )
                self._assert_vision_contract(output, reference)
                ptg, constants = read_ptn(str(output))
                program = deserialize_program(ptg)
                self.assertEqual([m.name for m in program.methods], ["vision_encoder"])
                validate_program(program, set(constants))
                patches, grid = image(reference, (2, 4), 13)
                torch.testing.assert_close(
                    export_encoder(encoder, maximum).module()(
                        **encoder_inputs(encoder, patches, grid)
                    ),
                    eager_rows(reference, patches, grid),
                    rtol=1e-4,
                    atol=2e-6,
                )

    @unittest.skipUnless(_RUNNER, "needs the native ggml runner")
    def test_cli_ptn_runs_like_hf(self):
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, _, encoder = self._export_with_cli(root, reference, 16)
            patches, grid = image(reference, (2, 4), 13)
            expected = eager_rows(reference, patches, grid)
            actual = run_vision(
                output,
                encoder_inputs(encoder, patches, grid),
                root / "result.bin",
                expected.shape,
                ("--f32_attention_kv_for_testing",),
            )
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)

    def test_cli_loads_another_projector_type_only_when_named(self):
        reference = reference_model()
        metadata = mmproj_metadata(reference) | {
            "clip.projector_type": "other_projector"
        }
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(
                ValueError, "projector 'other_projector' .*--mmproj_projector_type"
            ):
                self._export_with_cli(Path(tmp), reference, 8, metadata=metadata)
            output, _, _ = self._export_with_cli(
                Path(tmp),
                reference,
                8,
                ("--mmproj_projector_type", "other_projector"),
                metadata,
            )
            self.assertTrue(output.exists())

    def test_cli_records_the_mmproj_it_loaded(self):
        reference = reference_model()
        real_load = export_image_encoder.load_mmproj

        def load_then_replace(encoder, path, accept_projector_types):
            real_load(encoder, path, accept_projector_types)
            Path(path).write_bytes(b"replaced while exporting")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                export_image_encoder, "load_mmproj", side_effect=load_then_replace
            ),
        ):
            root = Path(tmp)
            source = root / "mmproj.gguf"
            write_mmproj(source, reference)
            loaded = hashlib.sha256(source.read_bytes()).hexdigest()
            output, _, _ = self._export_with_cli(root, reference, 8)
            self.assertEqual(
                read_metadata(str(output))["general.source.gguf.sha256"], loaded
            )

    def test_cli_records_pinned_config_and_verified_mmproj_sources(self):
        reference = reference_model()
        repo = "org/config"
        commit = "a" * 40
        revision = ResolvedRevision(commit, initial="main", repo_id=repo)
        source_info = {
            "general.source.repo_url": "https://huggingface.co/org/config",  # @lint-ignore
            "general.source.revision": commit,
        }
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp, "mmproj.gguf"), Path(tmp, "vision.ptn")
            write_mmproj(source, reference)
            data = source.read_bytes()
            sha256 = hashlib.sha256(data).hexdigest()
            gguf_commit = "b" * 40
            gguf_info = ModelInfo(
                id="org/weights",
                sha=gguf_commit,
                siblings=[
                    {
                        "rfilename": "weights/vision.gguf",
                        "size": len(data),
                        "lfs": {
                            "sha256": sha256,
                            "size": len(data),
                            "pointerSize": 128,
                        },
                    }
                ],
            )
            argv = [
                "export_image_encoder",
                "--allow_geometry_mismatch",
                "--mmproj",
                str(source),
                "--model",
                repo,
                "--output",
                str(output),
                "--max_patches",
                "8",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(
                    export_image_encoder,
                    "resolve_hf_source",
                    return_value=(revision, source_info),
                ) as resolve,
                patch.object(
                    AutoConfig, "from_pretrained", return_value=reference.config
                ) as load,
            ):
                main(
                    gguf_published=gguf_info,
                    gguf_endpoint="https://huggingface.co",  # @lint-ignore
                )
            resolve.assert_called_once_with(repo)
            load.assert_called_once_with(repo, revision=revision)
            self.assertEqual(
                read_metadata(str(output)),
                {
                    **source_info,
                    "general.source.gguf.sha256": sha256,
                    "general.source.gguf.repo_url": "https://huggingface.co/org/weights",  # @lint-ignore
                    "general.source.gguf.revision": gguf_commit,
                    "general.source.gguf.file": "weights/vision.gguf",
                    **_vision_metadata(reference),
                },
            )
            self._assert_vision_contract(output, reference)

    def test_vision_metadata_refuses_values_a_host_cannot_use(self):
        cases = (
            ("merge", 0, "merge size"),
            ("merge", True, "merge size"),
            ("position_order", "ij", "position order"),
        )
        for name, value, message in cases:
            encoder = build_image_encoder(reference_model().config)
            setattr(encoder, name, value)
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, message):
                    vision_metadata(encoder)

    def test_cli_refuses_an_unknown_position_order_before_writing(self):
        reference = reference_model()

        def build(*args, **kwargs):
            encoder = build_image_encoder(*args, **kwargs)
            encoder.position_order = "yx"
            return encoder

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                export_image_encoder, "build_image_encoder", side_effect=build
            ),
            patch.object(export_image_encoder, "export_program") as exported,
        ):
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "position order"):
                self._export_with_cli(root, reference, 8)
            exported.assert_not_called()
            self.assertFalse((root / "vision8.ptn").exists())

    def test_cli_rejects_invalid_patch_limits_before_loading_weights(self):
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference.config.save_pretrained(str(root / "model"))
            for maximum in (0, 3, 4, 6):
                argv = [
                    "export_image_encoder",
                    "--allow_geometry_mismatch",
                    "--mmproj",
                    str(root / "missing.gguf"),
                    "--model",
                    str(root / "model"),
                    "--output",
                    str(root / "vision.ptn"),
                    "--max_patches",
                    str(maximum),
                ]
                with self.subTest(maximum=maximum):
                    with (
                        patch.object(sys, "argv", argv),
                        patch.object(export_image_encoder, "load_mmproj") as load,
                        self.assertRaises(SystemExit) as raised,
                    ):
                        main()
                    self.assertEqual(raised.exception.code, 2)
                    load.assert_not_called()
                    self.assertFalse((root / "vision.ptn").exists())

    def test_device_graph_takes_its_geometry(self):
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "mmproj.gguf")
            write_mmproj(path, reference)
            encoder = load_encoder(path, reference)
            program = export_encoder(encoder, 128)
            targets = {
                str(n.target) for n in program.graph.nodes if n.op == "call_function"
            }
            for op in (
                "aten.argsort.default",
                "aten.sort.default",
                "aten.flip.default",
                "aten.item.default",
                "aten.cos.default",
                "aten.sin.default",
                "aten.eq.Tensor",
                "aten.ge.Tensor",
            ):
                self.assertNotIn(op, targets)
            package = Path(tmp, "vision.ptn")
            to_native({"vision_encoder": program}).save(str(package))
            ptg, _ = read_ptn(str(package))
            (method,) = deserialize_program(ptg).methods
            self.assertEqual(
                list(method.graph.inputs),
                [
                    "patches",
                    "window_index",
                    "reverse_index",
                    "rope_cos",
                    "rope_sin",
                    "interp_indices",
                    "interp_weights",
                    "pixel_index",
                    "window_mask",
                ],
            )

    @unittest.skipUnless(_RUNNER, "needs the native ggml runner")
    def test_packed_mmproj_ptn_matches_dequantized_hf_control(self):
        self._check_packed_ptn_matches_dequantized_control({})

    @unittest.skipUnless(_RUNNER, "needs the native ggml runner")
    def test_q4_1_mmproj_ptn_matches_dequantized_hf_control(self):
        q4_1 = gguf.GGMLQuantizationType.Q4_1
        self._check_packed_ptn_matches_dequantized_control(
            {
                f"v.blk.{i}.{role}.weight": q4_1
                for i in range(4)
                for role in ("attn_q", "attn_k", "attn_out", "ffn_up")
            }
        )

    def _check_packed_ptn_matches_dequantized_control(self, quant_types):
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "mmproj.gguf"
            raw = write_mmproj(source, reference, packed=True, quant_types=quant_types)
            eager = dequantized_reference(reference, raw, quant_types)
            encoder = load_encoder(source, reference)
            patches, grid = image(reference, (6, 8), 3)
            inputs = encoder_inputs(encoder, patches, grid)
            program = export_encoder(encoder, 128)
            package = root / "vision.ptn"
            to_native({"vision_encoder": program}).save(str(package))
            expected = eager_rows(eager, patches, grid)
            torch.testing.assert_close(
                program.module()(**inputs), expected, rtol=1e-4, atol=2e-6
            )
            actual = run_vision(
                package,
                inputs,
                root / "output.bin",
                expected.shape,
                (
                    "--dequantize_weight_only_for_testing",
                    "--f32_attention_kv_for_testing",
                ),
            )
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)

    @unittest.skipUnless(_RUNNER, "needs the native ggml runner")
    def test_packed_mmproj_default_matches_analytic_projected_rows(self):
        reference = reference_model()
        with torch.no_grad():
            reference.model.vision_tower.ln_post.weight.zero_()
            reference.model.vision_tower.ln_post.bias.fill_(1)
        tensors = mmproj_tensors(reference)
        tensors["mm.0.weight"].fill_(1)
        tensors["mm.1.weight"].fill_(1)
        # Positive adapter inputs and equal signed projection rows have analytic outputs.
        signs = torch.where(torch.arange(64) % 2 == 0, 1.0, -1.0)
        tensors["mm.2.weight"] = signs[:, None].expand(64, 32).clone()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "mmproj.gguf"
            raw = write_mmproj(source, reference, tensors=tensors, packed=True)
            eager = dequantized_reference(reference, raw)
            encoder = load_encoder(source, reference)
            patches, grid = image(reference, (6, 8), 3)
            package = root / "vision.ptn"
            to_native({"vision_encoder": export_encoder(encoder, 128)}).save(
                str(package)
            )
            expected = eager_rows(eager, patches, grid)
            torch.testing.assert_close(
                expected, signs[None].expand_as(expected), rtol=1e-4, atol=2e-6
            )
            actual = run_vision(
                package,
                encoder_inputs(encoder, patches, grid),
                root / "default.bin",
                expected.shape,
            )
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)

    @unittest.skipUnless(_RUNNER, "needs the native ggml runner")
    def test_packed_mmproj_default_tracks_the_dequantized_hf_control(self):
        # The runner's default precision, with the whole tower live.
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "mmproj.gguf"
            raw = write_mmproj(source, reference, packed=True)
            eager = dequantized_reference(reference, raw)
            encoder = load_encoder(source, reference)
            package = root / "vision.ptn"
            to_native({"vision_encoder": export_encoder(encoder, 128)}).save(
                str(package)
            )
            for i, hw in enumerate(((6, 8), (10, 12))):
                with self.subTest(grid=hw):
                    patches, grid = image(reference, hw, i)
                    expected = eager_rows(eager, patches, grid)
                    inputs = encoder_inputs(encoder, patches, grid)
                    actual = run_vision(
                        package, inputs, root / f"live{i}.bin", expected.shape
                    )
                    self.assertLess(_relative_error(actual, expected), _DEFAULT_ERROR)
                    # The tolerance still sees attention leave its windows.
                    unmasked = inputs | {
                        "window_mask": torch.zeros_like(inputs["window_mask"])
                    }
                    actual = run_vision(
                        package, unmasked, root / f"unmasked{i}.bin", expected.shape
                    )
                    self.assertGreater(
                        _relative_error(actual, expected), _DEFAULT_ERROR
                    )

    @unittest.skipUnless(_RUNNER, "needs the native ggml runner")
    def test_float_mmproj_ptn_runs_on_cpu_with_shape_changes(self):
        reference = reference_model()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "mmproj.gguf"
            write_mmproj(source, reference)
            encoder = load_encoder(source, reference)
            steps = [
                image(reference, hw, i)
                for i, hw in enumerate(((6, 8), (4, 4), (2, 4), (8, 6), (6, 8)))
            ]
            package = root / "vision.ptn"
            to_native({"vision_encoder": export_encoder(encoder, 128)}).save(
                str(package)
            )
            files, shapes = [], []
            for i, step in enumerate(steps):
                paths, sizes = write_inputs(
                    root, f"input{i}", encoder_inputs(encoder, *step)
                )
                files.append(paths)
                shapes.append(sizes)
            for cache in (0, 2):
                outputs = [root / f"output{cache}_{i}.bin" for i in range(len(steps))]
                result = subprocess.run(
                    [
                        os.environ["GGML_VISION_PTN_RUNNER"],
                        "--package",
                        str(package),
                        "--method",
                        "vision_encoder",
                        "--inputs",
                        ";".join(files),
                        "--input_sizes",
                        ";".join(shapes),
                        "--outputs",
                        ";".join(map(str, outputs)),
                        "--device",
                        "cpu",
                        "--max_cached_graphs",
                        str(cache),
                        "--f32_attention_kv_for_testing",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                for output, step in zip(outputs, steps):
                    expected = eager_rows(reference, *step)
                    actual = torch.from_numpy(
                        np.fromfile(output, dtype=np.float32)
                    ).reshape(expected.shape)
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)
