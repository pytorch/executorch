# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import stat
import tempfile
import unittest
from contextlib import chdir
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from executorch.backends.xnnpack.recipes import XNNPackRecipeType
from executorch.exir._serialize._ptn import read_ptn
from executorch.exir.native import read_annotations, read_metadata, read_samples
from executorch.export import ExportRecipe, LoweringRecipe
from executorch.extension.audio.export.adapter import (
    AudioExportBundle,
    PreparedMethod,
    TargetProfile,
)
from executorch.extension.audio.export.backend_lint import BACKENDS
from executorch.extension.audio.export.checkpoint import resolve_checkpoint
from executorch.extension.audio.export.export import export_audio, main
from executorch.extension.audio.export.lowering import (
    build_audio_recipe,
    capture,
    lower,
)
from executorch.extension.audio.export.package import publish, publish_directory
from executorch.extension.audio.export.quantization import (
    ActivationMode,
    ActivationQuant,
    ModuleKind,
    quantize,
    QuantPlan,
    QuantScheme,
    QuantScheme4w,
    QuantScheme8a4w,
    QuantScheme8da4w,
    QuantScheme8w,
    QuantScope,
    RecipeScope,
    Scheme,
    weight_info,
)
from executorch.extension.audio.export.registry import model_family, specs
from executorch.extension.audio.export.spec import Asset, HubFile
from executorch.extension.audio.export.verification import record_test_vectors
from executorch.extension.export_util.weight_producers import supported_schemes
from huggingface_hub.hf_api import BlobLfsInfo, RepoSibling
from torchao.quantization.granularity import (
    PerAxis,
    PerGroup,
    PerRow,
    PerTensor,
    PerToken,
)
from transformers import GenerationConfig, WhisperConfig


def _tiny_whisper_config() -> WhisperConfig:
    return WhisperConfig(
        vocab_size=64,
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_source_positions=16,
        max_target_positions=12,
        decoder_start_token_id=2,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=1,
    )


def _require_mlx() -> None:
    try:
        import_module("executorch.backends.mlx")
    except ImportError as error:
        if "MLX delegate generated files not found" not in str(error):
            raise
        raise unittest.SkipTest(str(error)) from error


class AudioExportTest(unittest.TestCase):
    def test_backend_lint_covers_registered_backends(self):
        registered = {backend for spec in specs() for backend in spec.backends}
        self.assertLessEqual(
            registered, BACKENDS, "Update backend_lint.py for new backends"
        )

    def test_every_spec_pins_repo_and_revision(self):
        for spec in specs():
            with self.subTest(family=spec.name):
                self.assertTrue(spec.repo_id)
                self.assertRegex(spec.revision or "", r"^[0-9a-f]{40}$")

    def test_cli_reports_import_error_without_traceback(self):
        from contextlib import redirect_stderr
        from io import StringIO

        stderr = StringIO()
        with (
            patch(
                "executorch.extension.audio.export.export.export_audio",
                side_effect=ImportError("requires transformers >= 5.15.0"),
            ),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as result,
        ):
            main(["--model", "local", "--family", "whisper", "--out-dir", "out"])
        self.assertEqual(result.exception.code, 2)
        self.assertIn("requires transformers >= 5.15.0", stderr.getvalue())

    def test_local_family_and_conflicting_layouts(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            (checkpoint / "config.json").write_text('{"flow_lm": {}, "mimi": {}}')
            self.assertEqual(model_family(temp, None), "phonon")
            with self.assertRaisesRegex(ValueError, "conflicts"):
                model_family(temp, "whisper")
            weights = checkpoint / "languages/english/model.safetensors"
            weights.parent.mkdir(parents=True)
            weights.touch()
            with self.assertRaisesRegex(ValueError, "--family"):
                model_family(temp, None)
            self.assertEqual(model_family(temp, "pocket_tts"), "pocket_tts")

    def test_tts_requires_sidecars(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            (checkpoint / "config.json").write_text('{"flow_lm": {}, "mimi": {}}')
            dest = checkpoint / "out"
            with self.assertRaisesRegex(ValueError, "--random-weights"):
                export_audio(temp, out_dir=dest, random_weights=True)
            with self.assertRaisesRegex(FileNotFoundError, "tokenizer.model"):
                export_audio(temp, out_dir=dest)
            self.assertFalse(dest.exists())

    def test_resolves_pinned_or_mirrored_checkpoint_once(self):
        for source, official in (
            ("kyutai/pocket-tts-without-voice-cloning", True),
            ("example/pocket", False),
        ):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as temp:
                weights = "languages/english/model.safetensors"
                info = SimpleNamespace(
                    sha="f" * 40, siblings=[RepoSibling(rfilename=weights)]
                )
                with (
                    patch(
                        "executorch.extension.audio.export.source.HfApi.model_info",
                        return_value=info,
                    ) as repo,
                    patch(
                        "executorch.extension.audio.export.source.snapshot_download",
                        return_value=temp,
                    ) as download,
                ):
                    checkpoint = resolve_checkpoint(source)
                self.assertEqual(checkpoint.spec.name, "pocket_tts")
                self.assertEqual(bool(repo.call_args.kwargs["revision"]), official)
                download.assert_called_once()
                self.assertEqual(download.call_args.kwargs["revision"], info.sha)
                self.assertIn(weights, download.call_args.kwargs["allow_patterns"])

    def test_pocket_catalog_downloads_only_selected_language(self):
        from executorch.extension.audio.export.pocket_tts.spec import (
            CATALOG_REVISION,
            SPEC,
        )

        weights = "languages/french/model.safetensors"
        voices = [
            f"languages/french/embeddings/{name}.safetensors"
            for name in ("anna", "estelle")
        ]
        lfs = BlobLfsInfo(size=9, sha256="e" * 64, pointer_size=1)
        catalog = SimpleNamespace(
            sha=CATALOG_REVISION,
            siblings=[
                RepoSibling(rfilename=weights),
                *(RepoSibling(rfilename=voice, lfs=lfs) for voice in voices),
            ],
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch(
                "executorch.extension.audio.export.source.HfApi.model_info",
                return_value=catalog,
            ) as info,
            patch(
                "executorch.extension.audio.export.source.snapshot_download",
                return_value=temp,
            ) as download,
        ):
            resolved = resolve_checkpoint(SPEC.repo_id, options={"language": "fr"})
        info.assert_called_once_with(
            SPEC.repo_id, revision=CATALOG_REVISION, files_metadata=True
        )
        self.assertEqual(resolved.revision, CATALOG_REVISION)
        download.assert_called_once()
        self.assertEqual(
            download.call_args.kwargs["allow_patterns"],
            [
                "config.json",
                voices[1],
                weights,
                "languages/french/tokenizer.model",
            ],
        )
        self.assertEqual(
            resolved.hub_files,
            {
                voice: HubFile(SPEC.repo_id, CATALOG_REVISION, voice, 9, "e" * 64)
                for voice in voices
            },
        )

    def test_pocket_catalog_resolves_the_pinned_offline_snapshot(self):
        from executorch.extension.audio.export.pocket_tts.spec import (
            CATALOG_REVISION,
            SPEC,
        )

        directory = Path("snapshots") / CATALOG_REVISION
        with (
            patch("executorch.extension.audio.export.source.HF_HUB_OFFLINE", True),
            patch("executorch.extension.audio.export.source.HfApi.model_info") as info,
            patch(
                "executorch.extension.audio.export.source.snapshot_download",
                return_value=str(directory),
            ) as snapshot,
        ):
            resolved = resolve_checkpoint(SPEC.repo_id, options={"language": "fr"})
        snapshot.assert_called_once_with(
            SPEC.repo_id, revision=CATALOG_REVISION, local_files_only=True
        )
        info.assert_not_called()
        self.assertEqual(resolved.directory, directory)

    def test_random_weights_fetches_tokenizer_without_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            _tiny_whisper_config().save_pretrained(path)
            (path / "tokenizer.json").write_text("{}")
            info = SimpleNamespace(
                sha="f" * 40, siblings=[RepoSibling(rfilename="model.safetensors")]
            )
            with (
                patch(
                    "executorch.extension.audio.export.source.HfApi.model_info",
                    return_value=info,
                ),
                patch(
                    "executorch.extension.audio.export.source.snapshot_download",
                    return_value=temp,
                ) as download,
                patch(
                    "transformers.WhisperForConditionalGeneration.from_pretrained",
                    side_effect=AssertionError("requested weights"),
                ),
            ):
                out = export_audio(
                    "example/whisper",
                    family="whisper",
                    out_dir=path / "export",
                    random_weights=True,
                )
            self.assertTrue(out.is_file())
            self.assertEqual(
                download.call_args.kwargs["allow_patterns"],
                [
                    "config.json",
                    "generation_config.json",
                    "preprocessor_config.json",
                    "processor_config.json",
                    "tokenizer.json",
                ],
            )

    def test_dynamic_method_keeps_shape_contract_and_cache_after_rename(self):
        from executorch.extension.pybindings.portable_lib import (
            _load_bundled_program_from_buffer,
        )

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("previous", torch.zeros(1, 2), persistent=False)

            def forward(self, tokens):
                self.previous.add_(tokens[:1])
                return tokens + self.previous

        method = PreparedMethod(
            Decoder(),
            (torch.ones(3, 2),),
            ({0: torch.export.Dim("tokens", min=1, max=8)},),
            {"inputs": ["tokens"], "outputs": ["logits"]},
            follow_up_calls=((torch.ones(1, 2),),),
        )
        for backend in ("portable", "native"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp:
                bundle = AudioExportBundle(
                    "tiny",
                    TargetProfile.for_backend(backend),
                    {"renamed": method},
                    {},
                )
                result = lower(bundle, with_test_vectors=True)
                self.assertEqual(
                    result.description["methods"], {"renamed": method.io_contract}
                )
                path = publish(result, out_dir=Path(tmp))
                if backend == "portable":
                    manifest = json.loads(path.with_suffix(".json").read_text())
                    runtime = _load_bundled_program_from_buffer(
                        path.with_suffix(".bpte").read_bytes()
                    )
                    [sequence] = manifest["test_vectors"]["examples"]["sequences"]
                    self.assertEqual(
                        sequence,
                        [
                            {"method": "renamed", "case": 0},
                            {"method": "renamed", "case": 1},
                        ],
                    )
                    for case in sequence:
                        runtime.verify_result_with_bundled_expected_output(
                            case["method"], case["case"]
                        )
                else:
                    [graph] = result.program.program.methods
                    self.assertEqual(graph.name, "renamed")
                    self.assertEqual(len(graph.mutable_buffers), 1)
                    tensor = next(
                        v.meta
                        for v in graph.graph.tensor_values
                        if v.name == graph.graph.inputs[0]
                    )
                    self.assertEqual((tensor.sizes[0].min, tensor.sizes[0].max), (1, 8))
                    [sequence] = read_samples(str(path))["examples"].samples
                    first, second = sequence.calls
                    self.assertEqual(
                        [first.method, second.method], ["renamed", "renamed"]
                    )
                    torch.testing.assert_close(
                        first.outputs[0], torch.full((3, 2), 2.0)
                    )
                    torch.testing.assert_close(
                        second.outputs[0], torch.full((1, 2), 3.0)
                    )
                torch.testing.assert_close(method.module.previous, torch.zeros(1, 2))

    def test_shared_buffer_examples_preserve_call_order_and_isolate_state(self):
        from executorch.extension.pybindings.portable_lib import (
            _load_program_from_buffer,
        )

        class Accumulator(torch.nn.Module):
            def __init__(self, total):
                super().__init__()
                self.register_buffer("total", total, persistent=False)

            def forward(self, value):
                return self.total.add_(value).clone()

        total = torch.zeros(1)
        bundle = AudioExportBundle(
            "small",
            TargetProfile.for_backend("portable"),
            {
                name: PreparedMethod(Accumulator(total), (torch.ones(1),), None, {})
                for name in ("start", "finish")
            },
            {},
        )
        [sequence] = record_test_vectors(bundle).samples
        self.assertEqual([c.method for c in sequence.calls], ["start", "finish"])
        self.assertEqual([c.outputs[0].item() for c in sequence.calls], [1, 2])
        for module in bundle.modules.values():
            self.assertEqual(module.total.item(), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = publish(lower(bundle), out_dir=Path(tmp))
            program = _load_program_from_buffer(path.read_bytes())
            for call in sequence.calls:
                [output] = program.load_method(call.method)(call.inputs)
                torch.testing.assert_close(torch.from_dlpack(output), call.outputs[0])
            self.assertEqual(program.load_method("methods_share_state")([]), [1])

        independent = replace(
            bundle,
            methods={
                name: replace(method, module=Accumulator(total.clone()))
                for name, method in bundle.methods.items()
            },
        )
        first, second = record_test_vectors(independent).samples
        self.assertEqual(first.calls[0].outputs[0].item(), 1)
        self.assertEqual(second.calls[0].outputs[0].item(), 1)
        self.assertNotIn(
            "methods_share_state", lower(independent).description["constants"]
        )

    def test_rejects_different_mutable_buffers_with_one_name(self):
        from executorch.extension.pybindings.portable_lib import (
            _load_program_from_buffer,
        )

        class Accumulator(torch.nn.Module):
            def __init__(self, total, scale=1.0, write=True):
                super().__init__()
                self.write = write
                self.register_buffer("total", total, persistent=False)
                self.register_buffer("scale", torch.tensor([scale]), persistent=False)

            def forward(self, value):
                if self.write:
                    self.total.add_(value)
                return self.total * self.scale * value

        def lower_methods(backend, **modules):
            methods = {
                name: PreparedMethod(module, (torch.ones(1),), None, {})
                for name, module in modules.items()
            }
            target = TargetProfile.for_backend(backend)
            return lower(AudioExportBundle("small", target, methods, {}))

        total = torch.zeros(1)
        shared = {"start": Accumulator(total), "finish": Accumulator(total, scale=2.0)}
        program = _load_program_from_buffer(
            lower_methods("portable", **shared).program.get_pte_buffer()
        )
        for name, expected in (("start", 1.0), ("finish", 4.0)):
            [output] = program.load_method(name)((torch.ones(1),))
            self.assertEqual(torch.from_dlpack(output).item(), expected)

        lower_methods("native", **shared)

        for backend in ("portable", "native"):
            for write in (True, False):
                other = Accumulator(torch.zeros(1), write=write)
                with (
                    self.subTest(backend=backend, write=write),
                    self.assertRaisesRegex(
                        ValueError, "start, finish, other .*'total'"
                    ),
                ):
                    lower_methods(backend, **shared, other=other)

        independent = {
            name: Accumulator(torch.zeros(1)) for name in ("start", "finish")
        }
        lower_methods("portable", **independent)
        with self.assertRaisesRegex(ValueError, "start, finish .*'total'"):
            lower_methods("native", **independent)

    def test_rejects_shared_state_inside_a_delegate(self):
        class Shared(torch.nn.Module):
            def __init__(self, cache, write):
                super().__init__()
                self.write = write
                self.register_buffer("cache", cache, persistent=False)

            def forward(self, x):
                if self.write:
                    self.cache.copy_(x + x)
                return x + self.cache

        cache = torch.zeros(1, 4)
        methods = {
            name: PreparedMethod(Shared(cache, write), (torch.ones(1, 4),), None, {})
            for name, write in (("write", True), ("read", False))
        }
        target = TargetProfile.for_backend("xnnpack")
        with self.assertRaisesRegex(ValueError, "write, read share buffer .cache."):
            lower(AudioExportBundle("small", target, methods, {}))
        methods["read"] = replace(
            methods["read"], module=Shared(torch.zeros(1, 4), write=False)
        )
        lower(AudioExportBundle("small", target, methods, {}))

    def test_rejects_state_that_does_not_start_at_zero(self):
        class Accumulator(torch.nn.Module):
            def __init__(self, persistent):
                super().__init__()
                self.register_buffer("total", torch.ones(1), persistent=persistent)

            def forward(self, value):
                return self.total.add_(value).clone()

        for backend, persistent in (
            ("portable", False),
            ("portable", True),
            ("native", False),
        ):
            method = PreparedMethod(Accumulator(persistent), (torch.ones(1),), None, {})
            target = TargetProfile.for_backend(backend)
            with (
                self.subTest(backend=backend, persistent=persistent),
                self.assertRaisesRegex(ValueError, "'total' in method step"),
            ):
                lower(AudioExportBundle("small", target, {"step": method}, {}))

        method = PreparedMethod(Accumulator(True), (torch.ones(1),), None, {})
        target = TargetProfile.for_backend("native")
        lower(AudioExportBundle("small", target, {"step": method}, {}))

    def test_scoped_quantization_preserves_shared_state(self):
        class Accumulator(torch.nn.Module):
            def __init__(self, cache):
                super().__init__()
                self.proj = torch.nn.Linear(32, 32, bias=False)
                self.register_buffer("cache", cache, persistent=False)

            def forward(self, x):
                return self.cache.add_(self.proj(x)).clone()

        cache = torch.zeros(1, 32)
        bundle = AudioExportBundle(
            "small",
            TargetProfile.for_backend("native"),
            {
                name: PreparedMethod(Accumulator(cache), (x,), None, {})
                for name, x in (
                    ("first", torch.ones_like(cache)),
                    ("second", cache.clone()),
                )
            },
            {},
        )
        result = quantize(bundle, QuantPlan(linear="8w", methods={"first"}))
        self.assertEqual(set(result.method_quant), {"first"})
        first, second = result.bundle.modules.values()
        self.assertIs(first.cache, second.cache)
        self.assertIsNot(first.cache, cache)
        [sequence] = record_test_vectors(result.bundle).samples
        start, finish = sequence.calls
        torch.testing.assert_close(start.outputs, finish.outputs)
        self.assertEqual(first.cache.count_nonzero().item(), 0)

    def test_publish_float_and_quantized_results_in_reverse_order(self):
        from executorch.extension.pybindings.portable_lib import (
            _load_for_executorch_from_buffer,
        )

        eager = torch.nn.Linear(32, 8).eval()
        original = eager.weight.detach().clone()
        args = (torch.ones(1, 32),)
        method = PreparedMethod(eager, args, None, {"inputs": ["x"], "outputs": ["y"]})
        bundle = AudioExportBundle(
            "tiny",
            TargetProfile.for_backend("portable"),
            {"forward": method},
            {"labels": ["original"]},
        )
        plain = lower(bundle)
        quantized = quantize(bundle, QuantPlan(linear="8w"))
        packed = lower(quantized)
        bundle.metadata["labels"].append("later")
        method.io_contract["inputs"].append("later")
        with tempfile.TemporaryDirectory() as tmp:
            for result, tag, expected in (
                (packed, "packed", quantized.bundle.methods["forward"].module),
                (plain, "plain", eager),
            ):
                path = publish(result, out_dir=Path(tmp) / tag)
                manifest = json.loads(path.with_suffix(".json").read_text())
                self.assertEqual(manifest["constants"]["model"], "tiny")
                self.assertEqual(manifest["constants"]["labels"], ["original"])
                self.assertEqual(manifest["methods"]["forward"]["inputs"], ["x"])
                self.assertEqual("method_quant" in manifest, tag == "packed")
                if tag == "packed":
                    self.assertEqual(
                        manifest["method_quant"]["forward"][""]["scheme"], "8w"
                    )
                runtime = _load_for_executorch_from_buffer(path.read_bytes())
                self.assertEqual(runtime.run_method("model", ()), ["tiny"])
                [output] = runtime.forward(args)
                torch.testing.assert_close(torch.from_dlpack(output), expected(*args))
        torch.testing.assert_close(eager.weight, original, atol=0, rtol=0)

    def test_custom_recipe_for_unregistered_method(self):
        bundle = AudioExportBundle(
            "small",
            TargetProfile.for_backend("custom"),
            {
                "audio": PreparedMethod(
                    torch.nn.ReLU(), (torch.tensor([-1.0, 2.0]),), None, {}
                )
            },
            {"sample_rate": 16000},
        )
        session = lower(
            bundle,
            ExportRecipe(
                strict=False, lowering_recipe=LoweringRecipe(partitioners={"audio": []})
            ),
        )
        self.assertEqual(
            set(session.program.get_edge_program_manager().methods), {"audio"}
        )
        torch.testing.assert_close(
            session.program.get_exported_program("audio").module()(
                *bundle.methods["audio"].example_inputs
            ),
            torch.tensor([0.0, 2.0]),
        )

    def test_recipes_only_partition_declared_methods(self):
        for backend in ("portable", "xnnpack", "vulkan", "webgpu"):
            with self.subTest(backend=backend):
                bundle = AudioExportBundle(
                    "small",
                    TargetProfile.for_backend(backend),
                    {
                        "audio": PreparedMethod(
                            torch.nn.ReLU(), (torch.ones(2),), None, {}
                        )
                    },
                    {},
                )
                recipe = build_audio_recipe(bundle)
                self.assertEqual(set(recipe.lowering_recipe.partitioners), {"audio"})

    @unittest.skipUnless(find_spec("triton"), "CUDA partitioning requires Triton")
    def test_cuda_compile_specs_use_each_method_name(self):
        method = PreparedMethod(torch.nn.ReLU(), (torch.ones(2),), None, {})
        bundle = AudioExportBundle(
            "small",
            TargetProfile.for_backend("cuda"),
            {"encoder": method, "decoder": method},
            {},
        )
        parts = build_audio_recipe(bundle).lowering_recipe.partitioners
        self.assertEqual(set(parts), set(bundle.methods))
        for name in bundle.methods:
            specs = parts[name][0].delegation_spec.compile_specs
            self.assertEqual(
                {"method_name": name.encode(), "target_device": b"cuda:0"},
                {spec.key: spec.value for spec in specs},
            )

    def test_mlx_methods_have_independent_partitioners_and_passes(self):
        _require_mlx()
        method = PreparedMethod(torch.nn.ReLU(), (torch.ones(2),), None, {})
        bundle = AudioExportBundle(
            "small",
            TargetProfile.for_backend("mlx"),
            {"encoder": method, "decoder": method},
            {},
        )
        lowering = build_audio_recipe(bundle).lowering_recipe
        parts = lowering.partitioners
        self.assertEqual(set(parts), set(bundle.methods))
        self.assertIsNot(parts["encoder"][0], parts["decoder"][0])
        make_passes = lowering.edge_transform_passes[0]
        first = make_passes("encoder", None)
        second = make_passes("decoder", None)
        self.assertTrue(first)
        for left, right in zip(first, second, strict=True):
            self.assertIs(type(left), type(right))
            self.assertIsNot(left, right)

    def test_default_xnnpack_recipe_preserves_provider_settings(self):
        from executorch.backends.xnnpack.recipes import XNNPackRecipeType

        method = PreparedMethod(torch.nn.ReLU(), (torch.ones(2),), None, {})
        bundle = AudioExportBundle(
            "small",
            TargetProfile.for_backend("xnnpack"),
            {"encoder": method, "lookup": replace(method, portable=True)},
            {},
        )
        original = ExportRecipe.get_recipe(XNNPackRecipeType.FP32)
        original.executorch_backend_config.segment_alignment = 256
        with patch.object(ExportRecipe, "get_recipe", return_value=original) as get:
            recipe = build_audio_recipe(bundle)
        get.assert_called_once_with(XNNPackRecipeType.FP32)
        self.assertEqual(recipe.executorch_backend_config.segment_alignment, 256)
        self.assertTrue(recipe.lowering_recipe.edge_compile_config._skip_dim_order)
        self.assertFalse(
            recipe.executorch_backend_config.memory_planning_pass.alloc_graph_input
        )
        self.assertEqual(recipe.lowering_recipe.partitioners["lookup"], [])
        self.assertEqual(
            recipe.lowering_recipe.partitioners["encoder"],
            original.lowering_recipe.partitioners,
        )
        self.assertFalse(original.lowering_recipe.edge_compile_config._skip_dim_order)
        self.assertTrue(
            original.executorch_backend_config.memory_planning_pass.alloc_graph_input
        )

    def test_native_samples_and_annotations_round_trip(self):
        bundle = AudioExportBundle(
            "small",
            TargetProfile.for_backend("native"),
            {
                "audio": PreparedMethod(
                    torch.nn.ReLU(), (torch.tensor([-1.0, 2.0]),), None, {}
                )
            },
            {"sample_rate": 8000},
        )
        with tempfile.TemporaryDirectory() as temp:
            path = publish(
                lower(
                    capture(bundle),
                    test_vectors={"examples": record_test_vectors(bundle)},
                    annotations={
                        "audio": {
                            "version": "1.0",
                            "methods": {"audio": {"source": "eager"}},
                        }
                    },
                ),
                out_dir=Path(temp) / "export",
            )
            self.assertEqual(
                read_annotations(str(path)),
                {
                    "audio": {
                        "version": "1.0",
                        "methods": {"audio": {"source": "eager"}},
                    }
                },
            )
            self.assertEqual(read_metadata(str(path))["model"], "small")
            call = read_samples(str(path))["examples"].samples[0].calls[0]
            self.assertEqual(call.method, "audio")
            torch.testing.assert_close(call.outputs[0], torch.tensor([0.0, 2.0]))

    def test_reexport_preserves_existing_model_on_asset_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp) / "stage"
            destination = Path(temp) / "export"
            for directory in (stage, destination):
                directory.mkdir()
                (directory / "tokenizer.model").write_bytes(b"same tokenizer")
            package = stage / "pocket_tts.ptn"
            published = destination / package.name
            package.write_bytes(b"updated")
            published.write_bytes(b"original")
            self.assertEqual(publish_directory(package, destination), published)
            self.assertEqual(published.read_bytes(), b"updated")
            package.write_bytes(b"different model")
            (stage / "tokenizer.model").write_bytes(b"new tokenizer")
            with self.assertRaisesRegex(ValueError, "tokenizer.model"):
                publish_directory(package, destination)
            self.assertEqual(published.read_bytes(), b"updated")
            self.assertEqual(
                (destination / "tokenizer.model").read_bytes(), b"same tokenizer"
            )

    def test_reexport_preserves_existing_model_on_omitted_asset(self):
        for model, asset in (
            ("example", "notes.txt"),
            ("example", "vectors/features.bin"),
            ("example", "tokenizer.json"),
        ):
            with self.subTest(asset=asset), tempfile.TemporaryDirectory() as temp:
                destination = Path(temp)
                stage = destination / "stage"
                stage.mkdir()
                old_asset = destination / asset
                old_asset.parent.mkdir(exist_ok=True)
                old_asset.write_bytes(b"old asset")
                published = destination / f"{model}.ptn"
                published.write_bytes(b"old model")
                package = stage / published.name
                package.write_bytes(b"new model")
                with self.assertRaisesRegex(ValueError, asset.split("/")[0]):
                    publish_directory(package, destination)
                self.assertEqual(published.read_bytes(), b"old model")
                self.assertEqual(old_asset.read_bytes(), b"old asset")

    def test_whisper_position_embedding_matches_transformers(self):
        from executorch.extension.audio.export.whisper.model import (
            WhisperPositionEmbedding,
        )
        from transformers import WhisperForConditionalGeneration

        original = (
            WhisperForConditionalGeneration(_tiny_whisper_config())
            .get_decoder()
            .embed_positions
        )
        prepared = WhisperPositionEmbedding.from_pretrained(original.weight)
        ids = torch.tensor([[2, 3]])
        for positions in (None, torch.tensor([[4, 1]])):
            torch.testing.assert_close(
                prepared(ids, 3, position_ids=positions),
                original(ids, 3, position_ids=positions),
                rtol=0,
                atol=0,
            )

    def test_whisper_cli_quantization_scope(self):
        from executorch.backends.native.serialization import deserialize_program

        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            _tiny_whisper_config().save_pretrained(checkpoint)
            (checkpoint / "tokenizer.json").write_text("{}")
            path = checkpoint / "export" / "whisper.ptn"
            main(
                [
                    "--model",
                    temp,
                    "--out-dir",
                    str(path.parent),
                    "--random-weights",
                    "--quantize",
                    "8w",
                    "--qembedding",
                    "4w",
                    "--quant-scope",
                    "encoder",
                    "--quant-scope",
                    "decoder=embedding",
                ]
            )
            graph = deserialize_program(read_ptn(str(path))[0])
        quantized = {
            m.name: {
                c.data_key: c.meta.quant.scheme.quant_min
                for c in m.constants
                if c.meta.quant is not None
            }
            for m in graph.methods
        }
        encoder = quantized["encoder"]
        self.assertEqual(set(encoder.values()), {-128, -8})
        for name, quant_min in encoder.items():
            self.assertEqual(quant_min, -8 if "embed_positions" in name else -128, name)
        self.assertEqual(quantized["cross_kv"], {})
        self.assertEqual(set(quantized["decoder"].values()), {-8})
        self.assertTrue(any("embed_tokens" in key for key in quantized["decoder"]))
        self.assertTrue(any("embed_positions" in key for key in quantized["decoder"]))
        self.assertTrue(all("embed" in key for key in quantized["decoder"]))

    def test_whisper_bundled_decoder_prefill_and_decode(self):
        from executorch.devtools.bundled_program.serialize import (
            deserialize_from_flatbuffer_to_bundled_program,
        )
        from executorch.exir.tensor import get_scalar_type
        from executorch.extension.pybindings.portable_lib import (
            _load_program_from_buffer,
        )

        def tensor(value):
            spec = value.val
            return torch.frombuffer(
                bytearray(spec.data), dtype=get_scalar_type(spec.scalar_type)
            ).reshape(spec.sizes)

        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            _tiny_whisper_config().save_pretrained(checkpoint)
            (checkpoint / "tokenizer.json").write_text("{}")
            dest = checkpoint / "export"
            main(
                [
                    "--model",
                    temp,
                    "--backend",
                    "xnnpack",
                    "--out-dir",
                    str(dest),
                    "--random-weights",
                    "--with-test-vectors",
                ]
            )
            manifest = json.loads((dest / "whisper.json").read_text())
            data = (dest / manifest["files"]["test_vectors"]).read_bytes()
            [sequence] = manifest["test_vectors"]["examples"]["sequences"]
            self.assertEqual(
                [c["method"] for c in sequence],
                ["encoder", "cross_kv", "decoder", "decoder"],
            )
            self.assertEqual([c["case"] for c in sequence], [0, 0, 0, 1])
            bundle = deserialize_from_flatbuffer_to_bundled_program(data)
            program = _load_program_from_buffer(bundle.program)
            cases = {s.method_name: s.test_cases for s in bundle.method_test_suites}
            methods = {name: program.load_method(name) for name in cases}
            for call in sequence:
                name = call["method"]
                case = cases[name][call["case"]]
                actual = methods[name]([tensor(v) for v in case.inputs])
                expected = [tensor(v) for v in case.expected_outputs]
                torch.testing.assert_close(
                    [torch.from_dlpack(t) for t in actual],
                    expected,
                    rtol=1e-4,
                    atol=1e-5,
                )

    def test_whisper_directory_from_local_config(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            config = _tiny_whisper_config()
            config.save_pretrained(checkpoint)
            GenerationConfig(forced_decoder_ids=[[1, 10]]).save_pretrained(checkpoint)
            (checkpoint / "tokenizer.json").write_text('{"added_tokens": []}')
            dest = checkpoint / "export"
            with self.assertRaisesRegex(ValueError, "--quantize"):
                export_audio(temp, out_dir=dest, quantize="invalid")
            main(
                [
                    "--model",
                    temp,
                    "--out-dir",
                    str(dest),
                    "--random-weights",
                    "--with-test-vectors",
                ]
            )
            examples = read_samples(str(dest / "whisper.ptn"))["examples"]
            [sequence] = examples.samples
            self.assertEqual(
                [call.method for call in sequence.calls],
                ["encoder", "cross_kv", "decoder", "decoder"],
            )
            _, cross, *cached = sequence.calls
            self.assertEqual(len(cross.outputs), 0)
            self.assertEqual([len(c.inputs) for c in cached], [2, 2])
            self.assertEqual(cached[1].inputs[1].item(), cached[0].inputs[0].shape[1])
            current = checkpoint / "current"
            current.mkdir()
            self.assertEqual(
                stat.S_IMODE(dest.stat().st_mode), stat.S_IMODE(current.stat().st_mode)
            )
            with chdir(current):
                main(["--model", temp, "--out-dir", ".", "--random-weights"])
                self.assertTrue(Path("whisper.ptn").is_file())
            self.assertEqual(
                read_metadata(str(dest / "whisper.ptn")),
                {"model": "whisper", "sample_rate": 16000},
            )
            self.assertEqual(
                (dest / "tokenizer.json").read_bytes(),
                (checkpoint / "tokenizer.json").read_bytes(),
            )
            generation = json.loads((dest / "generation_config.json").read_text())
            self.assertEqual(generation["prefix"], [2, 10])
            self.assertEqual(generation["languages"], {})
            self.assertEqual(generation["eos_token_id"], config.eos_token_id)
            mel = json.loads((dest / "mel_config.json").read_text())
            self.assertEqual(mel["n_mels"], config.num_mel_bins)
            self.assertEqual(mel["n_fft"], 400)
            self.assertEqual(mel["hop_length"], 160)

    def test_whisper_exports_mel_config_from_checkpoint(self):
        from transformers import (
            WhisperFeatureExtractor,
            WhisperForConditionalGeneration,
        )

        with tempfile.TemporaryDirectory() as temp:
            ckpt = Path(temp) / "ckpt"
            ckpt.mkdir()
            config = _tiny_whisper_config()
            config.num_mel_bins = 128
            model = WhisperForConditionalGeneration(config).eval()
            model.save_pretrained(ckpt)
            (ckpt / "tokenizer.json").write_text("{}")
            fe = WhisperFeatureExtractor(feature_size=128, n_fft=512, hop_length=160)
            (ckpt / "processor_config.json").write_text(
                json.dumps({"feature_extractor": fe.to_dict()})
            )
            dest = Path(temp) / "out"
            export_audio(ckpt, out_dir=dest)
            mel = json.loads((dest / "mel_config.json").read_text())
            self.assertEqual(mel["n_mels"], 128)
            self.assertEqual(mel["n_fft"], 512)
            self.assertEqual(mel["win_length"], 512)
            self.assertEqual(mel["hop_length"], 160)
            from executorch.extension.audio.export.mel_config import MelConfig

            self.assertEqual(
                MelConfig(**mel).to_json(),
                (dest / "mel_config.json").read_text(),
            )

            in_mem = Path(temp) / "in_mem"
            export_audio(model, family="whisper", assets_dir=ckpt, out_dir=in_mem)
            self.assertEqual(json.loads((in_mem / "mel_config.json").read_text()), mel)

            (ckpt / "processor_config.json").unlink()
            (ckpt / "preprocessor_config.json").write_text(json.dumps(fe.to_dict()))
            preproc = Path(temp) / "preproc"
            export_audio(ckpt, out_dir=preproc, random_weights=True)
            self.assertEqual(json.loads((preproc / "mel_config.json").read_text()), mel)

            (ckpt / "preprocessor_config.json").write_text(
                json.dumps({"sampling_rate": 24000})
            )
            with self.assertRaisesRegex(ValueError, "Unsupported Whisper"):
                export_audio(ckpt, out_dir=Path(temp) / "bad", random_weights=True)


class PhononCheckpointTest(unittest.TestCase):
    def test_original_and_transformers_configs(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "config.json"
            for fields in (
                {"flow_lm": {}, "mimi": {}},
                {"model_type": "gradium_phonon_tts"},
            ):
                with self.subTest(config=fields):
                    config.write_text(json.dumps(fields))
                    self.assertEqual(model_family(temp), "phonon")

    def test_unsupported_target_and_missing_sidecars(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text('{"model_type":"gradium_phonon_tts"}')
            with self.assertRaisesRegex(ValueError, "supports these backends"):
                export_audio(temp, out_dir=root / "output", backend="unknown")
            for backend in ("native", "xnnpack"):
                with (
                    self.subTest(backend=backend),
                    self.assertRaisesRegex(FileNotFoundError, "tokenizer.model"),
                ):
                    export_audio(temp, out_dir=root / "output", backend=backend)
            self.assertFalse((root / "output").exists())


class ManifestTest(unittest.TestCase):
    def test_reexport_accepts_reordered_manifest_and_rejects_changed_values(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            stage = dest / ".." / dest.name / "stage"
            stage.mkdir()
            path = stage / "phonon.pte"
            path.write_bytes(b"new program")
            published = dest / path.name
            published.write_bytes(b"old program")
            original = '{"backend":"xnnpack","dtype":"fp32"}'
            published.with_suffix(".json").write_text(original)
            manifest = path.with_suffix(".json")
            manifest.write_text('{"dtype":"fp32","backend":"xnnpack"}')
            self.assertEqual(publish_directory(path, dest), published)
            self.assertEqual(published.with_suffix(".json").read_text(), original)
            path.write_bytes(b"incompatible program")
            manifest.write_text('{"dtype":"bf16","backend":"xnnpack"}')
            with self.assertRaisesRegex(ValueError, "phonon.json"):
                publish_directory(path, dest)
            self.assertEqual(published.read_bytes(), b"new program")
            publish_directory(path, dest, overwrite=True)
            self.assertEqual(published.read_bytes(), b"incompatible program")
            self.assertEqual(
                json.loads(published.with_suffix(".json").read_text())["dtype"],
                "bf16",
            )


class AudioContractTest(unittest.TestCase):
    def test_recipe_errors_before_checkpoint_access(self):
        from argparse import ArgumentTypeError

        from executorch.extension.audio.export.export import _recipe

        with self.assertRaisesRegex(ArgumentTypeError, "Cannot load recipe"):
            _recipe("executorch.export:DoesNotExist")
        with self.assertRaisesRegex(ValueError, "PTE target"):
            export_audio(
                Path("absent"),
                out_dir=Path("unused"),
                backend="native",
                export_recipe=ExportRecipe(),
            )

    def test_recipes_preserve_method_contracts_and_validate_quantization(self):
        from executorch.backends.xnnpack.recipes import XNNPackRecipeType

        bundle = AudioExportBundle(
            "small",
            TargetProfile.for_backend("xnnpack"),
            {
                "audio": PreparedMethod(
                    torch.nn.ReLU(), (torch.ones(2),), None, {}, portable=True
                )
            },
            {},
            skip_dim_order=True,
        )
        original = ExportRecipe.get_recipe(XNNPackRecipeType.FP32)
        adapted = build_audio_recipe(bundle, recipe=original)
        self.assertFalse(adapted.strict)
        self.assertTrue(adapted.lowering_recipe.edge_compile_config._skip_dim_order)
        self.assertEqual(adapted.lowering_recipe.partitioners, {"audio": []})
        self.assertTrue(original.strict)
        self.assertFalse(original.lowering_recipe.edge_compile_config._skip_dim_order)
        bundle = replace(
            bundle,
            methods={
                "audio": PreparedMethod(
                    torch.nn.Linear(32, 32), (torch.ones(1, 32),), None, {}
                )
            },
        )
        quantized = ExportRecipe.get_recipe(
            XNNPackRecipeType.TORCHAO_INT8_DYNAMIC_ACT_INT4_WEIGHT_PER_CHANNEL
        )
        scoped = build_audio_recipe(
            bundle, recipe=quantized, scope={"audio": {"linear"}}
        )
        [config] = scoped.quantization_recipe.ao_quantization_configs
        self.assertEqual(config.method_names, {"audio"})
        self.assertTrue(config.filter_fn(bundle.modules["audio"], ""))
        self.assertFalse(config.filter_fn(torch.nn.Embedding(4, 32), ""))
        bundle = quantize(bundle, QuantPlan(linear="8da4w"))
        with self.assertRaisesRegex(ValueError, "either"):
            lower(bundle, quantized)

    def test_asset_sources_and_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.txt"
            source.write_bytes(b"vocabulary")
            relative = Asset("vocab.txt", source="source.txt")
            with self.assertRaisesRegex(ValueError, "assets_dir"):
                relative.resolve(None)
            with self.assertRaisesRegex(ValueError, "assets_dir"):
                Asset("optional.txt", optional=True).resolve(None)
            with self.assertRaises(FileNotFoundError):
                Asset("missing").resolve(root)
            self.assertEqual(source, Asset("absolute", source=source).resolve(None))
            method = PreparedMethod(torch.nn.ReLU(), (torch.ones(2),), None, {})
            bundle = AudioExportBundle(
                "tiny",
                TargetProfile.for_backend("portable"),
                {"audio": method},
                {},
                assets=(
                    relative,
                    Asset("config.json", content=b"{}"),
                    Asset("notes.txt", optional=True),
                ),
            )
            dest = root / "out"
            publish(lower(bundle, assets_dir=root), out_dir=dest)
            self.assertEqual(b"vocabulary", (dest / "vocab.txt").read_bytes())
            self.assertEqual(b"{}", (dest / "config.json").read_bytes())
            self.assertFalse((dest / "notes.txt").exists())

    def test_external_tensor_data_and_symmetric_overwrite(self):
        from executorch.exir import ExecutorchBackendConfig

        module = torch.nn.Sequential(
            torch.nn.Linear(8, 4), torch.nn.Linear(4, 2)
        ).eval()
        bundle = AudioExportBundle(
            "test",
            TargetProfile.for_backend("portable"),
            {"audio": PreparedMethod(module, (torch.ones(1, 8),), None, {})},
            {},
        )
        recipe = build_audio_recipe(bundle)
        recipe.executorch_backend_config = ExecutorchBackendConfig(
            external_constants=lambda node: node.name
        )
        session = lower(bundle, recipe)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = publish(session, out_dir=root / "with_data")
            data = json.loads(path.with_suffix(".json").read_text())["files"]["data"]
            self.assertGreater(len(data), 1)
            self.assertEqual(
                sorted(data),
                sorted(f.name for f in path.parent.iterdir() if f.suffix == ".ptd"),
            )
            self.assertFalse(path.with_suffix(".bpte").exists())
            collision = replace(session, assets=(Asset(data[0], content=b"asset"),))
            with self.assertRaisesRegex(ValueError, "duplicate tensor data filename"):
                publish(collision, out_dir=root / "collision")
            self.assertFalse((root / "collision").exists())
            plain = lower(bundle)
            publish(plain, out_dir=root / "plain")
            for artifact, dest in ((plain, path.parent), (session, root / "plain")):
                with self.assertRaisesRegex(ValueError, "different file set"):
                    publish(artifact, out_dir=dest, overwrite=True)

    def test_bundled_test_vectors_replay_stateful_sequences(self):
        from executorch.exir.native import Sample, SampleSet
        from executorch.extension.pybindings.portable_lib import (
            _load_bundled_program_from_buffer,
        )

        class Accumulator(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("total", torch.zeros(1))

            def forward(self, value):
                return self.total.add_(value).clone()

        module = Accumulator()
        bundle = AudioExportBundle(
            "small",
            TargetProfile.for_backend("portable"),
            {
                "step": PreparedMethod(
                    module,
                    (torch.ones(1),),
                    None,
                    {},
                    follow_up_calls=(
                        lambda inputs, outputs: (inputs[0] + outputs[0],),
                    ),
                ),
                "relu": PreparedMethod(torch.nn.ReLU(), (torch.ones(1),), None, {}),
            },
            {},
        )
        steps, activation = record_test_vectors(bundle).samples
        self.assertEqual([call.outputs[0].item() for call in steps.calls], [1, 3])
        self.assertEqual(module.total.item(), 0)
        first, second = steps.calls
        cases = SampleSet(
            [Sample([first, *activation.calls, second]), Sample([first])],
            tol=(1e-6, 1e-5),
        )
        with tempfile.TemporaryDirectory() as temp:
            path = publish(
                lower(bundle, test_vectors={"stream": cases}),
                out_dir=Path(temp),
            )
            manifest = json.loads(path.with_suffix(".json").read_text())
            data = (path.parent / manifest["files"]["test_vectors"]).read_bytes()
            self.assertIn(path.read_bytes(), data)
            sequences = manifest["test_vectors"]["stream"]["sequences"]
            self.assertEqual(
                [[(c["method"], c["case"]) for c in seq] for seq in sequences],
                [[("step", 0), ("relu", 0), ("step", 1)], [("step", 2)]],
            )
            for sequence in sequences:
                runtime = _load_bundled_program_from_buffer(data)
                for call in sequence:
                    runtime.verify_result_with_bundled_expected_output(
                        call["method"],
                        call["case"],
                        rtol=call["rtol"],
                        atol=call["atol"],
                    )

    def test_generated_assets_do_not_require_checkpoint_files(self):
        from dataclasses import replace

        from executorch.extension.audio.export.export import _check_assets
        from executorch.extension.audio.export.phonon.spec import SPEC
        from executorch.extension.audio.export.spec import Asset

        generated = Asset("generated.json", content=b"{}")
        spec = replace(SPEC, assets=lambda runtime: (generated,))
        _check_assets(spec.assets("pte"), None)
        self.assertNotIn(
            generated.filename,
            spec.download_patterns(set(), "pte", weights=False),
        )

    def test_local_and_offline_nested_checkpoint_markers(self):
        from dataclasses import replace
        from unittest.mock import patch

        from executorch.extension.audio.export.phonon.spec import SPEC
        from executorch.extension.audio.export.source import inspect_checkpoint

        spec = replace(SPEC, detect=lambda config, files: "onnx/tts.json" in files)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "onnx").mkdir()
            (directory / "onnx/tts.json").touch()
            self.assertIs(inspect_checkpoint(directory, (spec,)).spec, spec)
            with (
                patch("executorch.extension.audio.export.source.HF_HUB_OFFLINE", True),
                patch(
                    "executorch.extension.audio.export.source.snapshot_download",
                    return_value=tmp,
                ),
            ):
                self.assertIs(inspect_checkpoint("org/model", (spec,)).spec, spec)


class WhisperOptionsTest(unittest.TestCase):
    def test_unknown_family_options_fetch_only_pinned_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            config.write_text('{"model_type":"whisper"}')
            info = SimpleNamespace(
                sha="a" * 40,
                siblings=[
                    RepoSibling(rfilename=n)
                    for n in ("config.json", "model.safetensors")
                ],
            )
            with (
                patch(
                    "executorch.extension.audio.export.source.HfApi.model_info",
                    return_value=info,
                ),
                patch(
                    "executorch.extension.audio.export.source.hf_hub_download",
                    return_value=str(config),
                ) as fetch,
                patch(
                    "executorch.extension.audio.export.source.snapshot_download"
                ) as snapshot,
                self.assertRaisesRegex(ValueError, "does not accept"),
            ):
                export_audio(
                    "org/whisper", out_dir=Path(tmp) / "out", webgpu_compat_ops=True
                )
            fetch.assert_called_once_with(
                "org/whisper", "config.json", revision=info.sha
            )
            snapshot.assert_not_called()

    def test_model_cli_flags_are_scoped(self):
        from contextlib import redirect_stdout
        from dataclasses import replace
        from io import StringIO

        from executorch.extension.audio.export.flow_lm.options import FlowLMOptions
        from executorch.extension.audio.export.phonon.spec import SPEC
        from executorch.extension.audio.export.whisper.spec import WhisperOptions

        class OtherOptions(FlowLMOptions):
            pass

        other = replace(SPEC, name="other", options_type=OtherOptions)
        help_text = StringIO()
        with (
            patch(
                "executorch.extension.audio.export.export.specs",
                return_value=(SPEC, other),
            ),
            redirect_stdout(help_text),
            self.assertRaises(SystemExit) as result,
        ):
            main(["--family", "other", "--help"])
        self.assertEqual(result.exception.code, 0)
        self.assertIn("--quantize", help_text.getvalue())
        for kwargs in ({"encoder_layers": -1}, {"decoder_layers": -1}):
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                WhisperOptions(**kwargs)

    def test_rejects_layer_counts_above_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp)
            _tiny_whisper_config().save_pretrained(checkpoint)
            (checkpoint / "tokenizer.json").write_text("{}")
            for kwargs, flag in (
                ({"encoder_layers": 2}, "--encoder-layers"),
                ({"decoder_layers": 2}, "--decoder-layers"),
            ):
                with (
                    self.subTest(flag=flag),
                    self.assertRaisesRegex(ValueError, f"{flag} \\(2\\) exceeds 1"),
                ):
                    export_audio(
                        checkpoint,
                        out_dir=checkpoint / "out",
                        random_weights=True,
                        **kwargs,
                    )


class QuantizationTest(unittest.TestCase):
    def test_static_recipe_quantizes_linear_at_relu_scope_boundary(self):
        inputs = (torch.linspace(-1, 1, 64).reshape(2, 32),)
        eager = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.ReLU()).eval()
        methods = dict.fromkeys(
            ("scoped", "whole"), PreparedMethod(eager, inputs, None, {})
        )
        bundle = AudioExportBundle(
            "linear_relu", TargetProfile.for_backend("xnnpack"), methods, {}
        )
        recipe = ExportRecipe.get_recipe(XNNPackRecipeType.PT2E_INT8_STATIC_PER_CHANNEL)
        session = lower(
            bundle,
            recipe,
            calibration_inputs=dict.fromkeys(methods, lambda: [inputs]),
            scope={"scoped": {"linear"}, "whole": RecipeScope.whole_method},
        )

        quant = torch.ops.quantized_decomposed.quantize_per_tensor.default
        for name in methods:
            with self.subTest(method=name):
                nodes = session.program.get_exported_program(name).graph.nodes
                linear = next(
                    n for n in nodes if n.target == torch.ops.aten.linear.default
                )
                relu = next(n for n in nodes if n.target == torch.ops.aten.relu.default)
                self.assertEqual(
                    any(n.target == quant for n in linear.users), name == "scoped"
                )
                self.assertEqual(
                    any(n.target == quant for n in relu.users), name == "whole"
                )
                self.assertGreater(
                    session.description["delegation"][name]["delegates"], 0
                )

    def test_whole_method_includes_functional_residual(self):
        from executorch.backends.xnnpack.recipes import XNNPackRecipeType

        class Residual(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(32, 32)

            def forward(self, x):
                return self.proj(x) + x

        eager = Residual().eval()
        original_weight = eager.proj.weight.detach().clone()
        modules = dict.fromkeys(("whole", "linear", "skipped"), eager)
        inputs = (torch.ones(1, 32),)
        bundle = AudioExportBundle(
            "residual",
            TargetProfile.for_backend("xnnpack"),
            {
                name: PreparedMethod(module, inputs, None, {})
                for name, module in modules.items()
            },
            {},
        )
        recipe = ExportRecipe.get_recipe(XNNPackRecipeType.PT2E_INT8_STATIC_PER_CHANNEL)

        def adjust_weights(graph):
            with torch.no_grad():
                for parameter in graph.parameters():
                    parameter.mul_(0.5)
            return graph

        recipe.quantization_recipe.pre_prepare_passes = [adjust_weights]
        calibration = dict.fromkeys(("whole", "linear"), lambda: [inputs])
        session = lower(
            bundle,
            recipe,
            calibration_inputs=calibration,
            scope={"whole": RecipeScope.whole_method, "linear": set(ModuleKind)},
        )
        torch.testing.assert_close(eager.proj.weight, original_weight, atol=0, rtol=0)
        quant = torch.ops.quantized_decomposed.quantize_per_tensor.default
        for method in modules:
            with self.subTest(method=method):
                nodes = session.program.get_exported_program(method).graph.nodes
                add = next(n for n in nodes if n.target == torch.ops.aten.add.Tensor)
                self.assertEqual(
                    any(n.target == quant for n in add.users), method == "whole"
                )
                self.assertEqual(
                    any(n.target == quant for n in nodes), method != "skipped"
                )

    def test_float_replacement_is_not_reported_as_quantized(self):
        from executorch.extension.export_util.weight_producers import WeightProducer

        eager = torch.nn.Linear(32, 8)
        method = PreparedMethod(eager, (torch.ones(1, 32),), None, {})
        bundle = AudioExportBundle(
            "unchanged", TargetProfile.for_backend("portable"), {"stream": method}, {}
        )
        with (
            patch.object(
                WeightProducer, "convert", return_value=torch.nn.Linear(32, 8)
            ),
            self.assertRaisesRegex(RuntimeError, "did not produce 8w"),
        ):
            quantize(bundle, QuantPlan(linear="8w"))
        self.assertIsNone(weight_info(eager.weight))

    def test_recipe_does_not_report_a_skipped_weight(self):
        from executorch.backends.xnnpack.recipes import XNNPackRecipeType

        method = PreparedMethod(
            torch.nn.Sequential(torch.nn.Linear(32, 4)), (torch.ones(1, 32),), None, {}
        )
        bundle = AudioExportBundle(
            "skipped", TargetProfile.for_backend("xnnpack"), {"stream": method}, {}
        )
        recipe = ExportRecipe.get_recipe(
            XNNPackRecipeType.TORCHAO_INT8_DYNAMIC_ACT_INT4_WEIGHT_PER_CHANNEL
        )
        with patch("executorch.export.stages.quantize_", return_value=None):
            result = lower(bundle, recipe)
        self.assertNotIn("method_quant", result.description)

    def test_in_place_ao_recipe_preserves_eager_weight(self):
        from executorch.backends.xnnpack.recipes import XNNPackRecipeType

        eager = torch.nn.Linear(32, 32)
        weight = eager.weight
        original = weight.detach().clone()
        bundle = AudioExportBundle(
            "recipe",
            TargetProfile.for_backend("xnnpack"),
            {
                "stream": PreparedMethod(
                    torch.nn.Sequential(eager), (torch.ones(1, 32),), None, {}
                )
            },
            {},
        )
        recipe = ExportRecipe.get_recipe(
            XNNPackRecipeType.TORCHAO_INT8_DYNAMIC_ACT_INT4_WEIGHT_PER_CHANNEL
        )
        recipe.source_transform_in_place = True
        session = lower(bundle, recipe, scope={"stream": RecipeScope.whole_method})
        self.assertGreater(session.description["delegation"]["stream"]["delegates"], 0)

        report = session.description["method_quant"]
        self.assertEqual(report["stream"]["0"]["granularity"], "per_channel")
        self.assertEqual(report["stream"]["0"]["block_size"], (1, 32))
        self.assertIs(eager.weight, weight)
        torch.testing.assert_close(weight, original, atol=0, rtol=0)
        self.assertTrue(recipe.source_transform_in_place)

    def test_default_eager_scope_and_invalid_selections(self):
        modules = {method: torch.nn.Linear(32, 32) for method in ("enc", "dec")}
        bundle = AudioExportBundle(
            "audio",
            TargetProfile.for_backend("native"),
            {
                name: PreparedMethod(module, (), None, {})
                for name, module in modules.items()
            },
            {},
        )
        for scope in ({"enc": None}, {"missing": QuantScope.all}, {"enc": {"typo"}}):
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                quantize(bundle, QuantPlan(linear="4w", scope=scope))
        transformed = quantize(bundle, QuantPlan(linear="4w"))
        self.assertEqual(set(transformed.method_quant), {"enc", "dec"})

    def test_cuda_4w_uses_bf16_for_unquantized_methods(self):
        inputs = (torch.ones(1, 16),)
        bundle = AudioExportBundle(
            "audio",
            TargetProfile.for_backend("cuda"),
            {
                name: PreparedMethod(torch.nn.Linear(16, 16), inputs, None, {})
                for name in ("flow_lm", "mimi_decode")
            },
            {},
        )
        plan = QuantPlan(linear="4w", group_size=32, methods={"flow_lm"})

        result = quantize(bundle, plan)

        self.assertEqual(result.bundle.manifest_extra["dtype"], "bf16")
        self.assertEqual(result.method_quant, {})
        for name, method in result.bundle.methods.items():
            with self.subTest(method=name):
                self.assertEqual(method.module.weight.dtype, torch.bfloat16)
                output = method.module(*method.example_inputs)
                self.assertEqual(output.dtype, torch.float32)
                self.assertEqual(method.module.weight.device.type, "cpu")

    def test_bf16_embedding_forwards_auxiliary_arguments(self):
        class PositionEmbedding(torch.nn.Embedding):
            def forward(self, tokens, offset, *, position_ids):
                return super().forward(position_ids.expand_as(tokens) + offset)

        embedding = PositionEmbedding(16, 4)
        tokens = torch.zeros(1, 2, dtype=torch.long)
        positions = torch.tensor([[1, 3]])
        bundle = AudioExportBundle(
            "audio",
            TargetProfile.for_backend("portable"),
            {"decode": PreparedMethod(embedding, (tokens,), None, {})},
            {},
        )

        method = quantize(bundle, QuantPlan(), dtype="bf16").bundle.methods["decode"]
        output = method.module(tokens, 2, position_ids=positions)

        self.assertEqual(method.module.weight.dtype, torch.bfloat16)
        self.assertEqual(output.dtype, torch.float32)
        torch.testing.assert_close(
            output, embedding.weight[positions + 2].bfloat16().float()
        )

    def test_linear_filter_respects_explicit_selections(self):
        bundle = AudioExportBundle(
            "audio",
            TargetProfile.for_backend("native"),
            {
                "enc": PreparedMethod(torch.nn.Linear(64, 32), (), None, {}),
                "dec": PreparedMethod(torch.nn.Linear(64, 32), (), None, {}),
                "embed": PreparedMethod(torch.nn.Embedding(8, 64), (), None, {}),
            },
            {},
            default_linear_filter=lambda method, path: method == "enc",
        )
        default = QuantPlan(linear="4w", embedding="8w")
        self.assertEqual(set(quantize(bundle, default).method_quant), {"enc", "embed"})
        for plan in (
            replace(default, methods={"dec"}),
            replace(default, scope={"dec": {"linear"}}),
            QuantPlan(overrides={"dec": "4w"}),
        ):
            with self.subTest(plan=plan):
                self.assertEqual(set(quantize(bundle, plan).method_quant), {"dec"})
        all_methods = replace(default, scope=QuantScope.all)
        self.assertEqual(
            set(quantize(bundle, all_methods).method_quant), {"enc", "dec", "embed"}
        )

    @patch("executorch.extension.audio.export.export.inspect_checkpoint")
    @patch("executorch.extension.audio.export.export.export_audio")
    def test_cli_quant_scope_all(self, export, _inspect):
        args = [
            "--model",
            "audio",
            "--backend",
            "native",
            "--out-dir",
            "out",
            "--quantize",
            "4w",
            "--quant-scope",
            "all",
        ]
        main(args)
        self.assertIs(export.call_args.kwargs["scope"], QuantScope.all)
        with self.assertRaises(SystemExit):
            main([*args, "--quant-scope", "enc"])
        export.assert_called_once()

    def test_method_overrides_and_loaded_weights(self):
        from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
            XnnpackDynamicallyQuantizedPartitioner,
        )
        from executorch.extension.audio.export.lowering import _method_partitioners

        def block():
            return torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.Linear(64, 64))

        modules = {
            "enc": block(),
            "dec": block(),
            "embed": torch.nn.Embedding(12, 64),
            "codec": block(),
        }
        bundle = AudioExportBundle(
            "audio",
            TargetProfile.for_backend("native"),
            {
                name: PreparedMethod(module, (), None, {})
                for name, module in modules.items()
            },
            {},
        )
        codec_weight = bundle.modules["codec"][0].weight
        transformed = quantize(
            bundle,
            QuantPlan(
                linear="8w",
                embedding="4w",
                overrides={"dec": "8da4w"},
                scope={
                    "enc": QuantScope.all,
                    "dec": {"linear"},
                    "embed": {"embedding"},
                },
            ),
        )
        self.assertEqual(set(transformed.method_quant), {"enc", "dec", "embed"})
        self.assertEqual(set(transformed.method_quant["enc"]), {"0", "1"})
        self.assertEqual(set(transformed.method_quant["dec"]), {"0", "1"})
        self.assertEqual(transformed.method_quant["enc"]["0"].scheme, "8w")
        self.assertEqual(
            transformed.method_quant["dec"]["1"].activation, "dynamic_int8"
        )
        self.assertEqual(transformed.method_quant["embed"][""].scheme, "4w")
        self.assertIs(transformed.bundle.modules["codec"][0].weight, codec_weight)
        fresh = transformed.method_quant.copy()
        transformed = quantize(transformed.bundle, QuantPlan())
        self.assertEqual(transformed.method_quant, fresh)
        self.assertEqual(transformed.method_quant["dec"]["1"].scheme, "8da4w")
        xnnpack = replace(
            transformed.bundle, target=TargetProfile.for_backend("xnnpack")
        )
        parts = _method_partitioners(xnnpack, [], transformed.method_quant)
        self.assertIsInstance(parts["dec"][0], XnnpackDynamicallyQuantizedPartitioner)
        self.assertEqual(parts["enc"], [])
        fallback = build_audio_recipe(xnnpack).lowering_recipe.partitioners
        ordered = _method_partitioners(xnnpack, fallback, transformed.method_quant)
        self.assertIsInstance(ordered["dec"][0], XnnpackDynamicallyQuantizedPartitioner)
        self.assertEqual(ordered["dec"][1:], fallback["dec"])
        self.assertEqual(ordered["enc"], fallback["enc"])
        self.assertEqual(
            _method_partitioners(xnnpack, ordered, transformed.method_quant), ordered
        )

    def test_resolved_defaults_and_disabled_overrides(self):
        method = PreparedMethod(torch.nn.Linear(64, 32), (), None, {})
        bundle = AudioExportBundle(
            "audio",
            TargetProfile.for_backend("native"),
            {"encoder": method, "decoder": method, "other": method},
            {},
        )
        plan = QuantPlan(
            linear="4w",
            overrides={"decoder": "8w", "other": {"linear": None}},
        )
        resolved = plan.resolve("native")
        result = resolved.apply(bundle)
        self.assertEqual("4w", result.method_quant["encoder"][""].scheme)
        self.assertEqual("8w", result.method_quant["decoder"][""].scheme)
        self.assertNotIn("other", result.method_quant)
        self.assertIs(method, result.bundle.methods["other"])
        self.assertEqual("4w", result.bundle.metadata["qlinear"])
        self.assertEqual(32, result.bundle.metadata["quantize_group_size"])
        with self.assertRaisesRegex(ValueError, "resolved for native"):
            resolved.apply(replace(bundle, target=TargetProfile.for_backend("cuda")))

    def test_dynamic_int8_int4_preset_and_explicit_scheme(self):
        eager = torch.nn.Linear(64, 32)
        explicit = QuantScheme(
            torch.int4,
            PerGroup(32),
            ActivationQuant(torch.int8, ActivationMode.DYNAMIC, PerToken()),
        )
        self.assertEqual(QuantScheme8da4w(), explicit)
        modules = dict.fromkeys(("preset", "explicit", "cli", "channel"), eager)
        bundle = AudioExportBundle(
            "audio",
            TargetProfile.for_backend("xnnpack"),
            {
                name: PreparedMethod(module, (), None, {})
                for name, module in modules.items()
            },
            {},
        )
        transformed = quantize(
            bundle,
            QuantPlan(
                linear="8da4w",
                overrides={
                    "preset": QuantScheme8da4w(),
                    "explicit": explicit,
                    "channel": {
                        "linear": QuantScheme8da4w(weight_granularity=PerAxis(0))
                    },
                },
            ),
        )
        inputs = torch.randn(3, 64)
        for name in ("preset", "explicit", "cli", "channel"):
            with self.subTest(method=name):
                info = transformed.method_quant[name][""]
                self.assertEqual(
                    (info.scheme, info.activation), ("8da4w", "dynamic_int8")
                )
                self.assertEqual(info.block_size, (1, 64 if name == "channel" else 32))
                if name != "channel":
                    torch.testing.assert_close(
                        transformed.bundle.modules[name](inputs),
                        transformed.bundle.modules["cli"](inputs),
                        atol=0,
                        rtol=0,
                    )

    def test_weight_only_granularity_controls_exported_layout(self):
        _require_mlx()
        modules = {name: torch.nn.Linear(64, 8) for name in ("tensor", "row", "group")}
        bundle = AudioExportBundle(
            "audio",
            TargetProfile.for_backend("mlx"),
            {
                name: PreparedMethod(module, (torch.ones(1, 64),), None, {})
                for name, module in modules.items()
            },
            {},
        )
        transformed = quantize(
            bundle,
            QuantPlan(
                linear=QuantScheme(torch.int8, PerTensor()),
                overrides={
                    "row": QuantScheme8w(weight_granularity=PerRow()),
                    "group": QuantScheme8w(weight_granularity=PerGroup(16)),
                },
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            program = publish(lower(transformed), out_dir=Path(directory) / "package")
            manifest = json.loads(program.with_suffix(".json").read_text())
        self.assertEqual(manifest["qlinear"], "8w")
        for method, label, block in (
            ("tensor", "per_tensor", [8, 64]),
            ("row", "per_channel", [1, 64]),
            ("group", "per_group", [1, 16]),
        ):
            with self.subTest(method=method):
                info = manifest["method_quant"][method][""]
                self.assertEqual(
                    (
                        info["scheme"],
                        info["activation"],
                        info["granularity"],
                        info["block_size"],
                    ),
                    ("8w", "float", label, block),
                )

    def test_unsupported_schemes_fail_before_checkpoint_access(self):
        static = QuantScheme8a4w()
        self.assertEqual(
            static,
            QuantScheme(
                torch.int4,
                PerGroup(32),
                ActivationQuant(torch.int8, ActivationMode.STATIC, PerTensor()),
            ),
        )
        self.assertNotIn("8a4w", supported_schemes("xnnpack", ModuleKind.linear))
        for plan, backend, message in (
            (QuantPlan(linear=static), "xnnpack", "Unsupported.*8a4w"),
            (QuantPlan(linear="8a4w"), "xnnpack", "Unsupported.*8a4w"),
            (
                QuantPlan(linear=QuantScheme8da4w(activation_granularity=PerTensor())),
                "xnnpack",
                "Unsupported.*PerTensor.*xnnpack",
            ),
            (
                QuantPlan(linear=QuantScheme8w(weight_granularity=PerTensor())),
                "native",
                "weight granularity",
            ),
            (
                QuantPlan(linear=QuantScheme8w(), group_size=32),
                "native",
                "weight_granularity",
            ),
        ):
            with (
                self.subTest(plan=plan),
                patch(
                    "executorch.extension.audio.export.export.inspect_checkpoint"
                ) as inspect,
                self.assertRaisesRegex(ValueError, message),
            ):
                export_audio(
                    "unused", out_dir=Path("unused"), backend=backend, quant_plan=plan
                )
            inspect.assert_not_called()

    def test_portable_executes_tensorwise_and_channelwise_int8(self):
        from executorch.extension.pybindings.portable_lib import (
            _load_for_executorch_from_buffer,
        )

        inputs = (torch.randn(2, 64),)
        for scheme, block in (
            ("8w", (1, 64)),
            (QuantScheme8w(weight_granularity=PerTensor()), (8, 64)),
        ):
            with self.subTest(scheme=scheme):
                eager = torch.nn.Linear(64, 8)
                bundle = AudioExportBundle(
                    "audio",
                    TargetProfile.for_backend("portable"),
                    {"forward": PreparedMethod(eager, inputs, None, {})},
                    {},
                )
                transformed = quantize(bundle, QuantPlan(linear=scheme))
                self.assertEqual(
                    transformed.method_quant["forward"][""].block_size, block
                )
                program = _load_for_executorch_from_buffer(
                    lower(transformed).program.get_executorch_program_manager().buffer
                )
                [output] = program.forward(inputs)
                torch.testing.assert_close(
                    torch.from_dlpack(output),
                    transformed.bundle.modules["forward"](*inputs),
                )

    def test_checkpoint_weight_granularity_round_trips_to_manifest(self):
        _require_mlx()
        from torchao.quantization import (
            Int8WeightOnlyConfig,
            IntxWeightOnlyConfig,
            PerGroup,
            PerRow,
            PerTensor,
            quantize_,
        )

        layouts = {
            "tensorwise": (
                Int8WeightOnlyConfig(granularity=PerTensor()),
                "per_tensor",
                (8, 64),
                None,
            ),
            "rowwise": (
                Int8WeightOnlyConfig(granularity=PerRow()),
                "per_channel",
                (1, 64),
                0,
            ),
            "groupwise": (
                IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerGroup(16)),
                "per_group",
                (1, 16),
                16,
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            layers = torch.nn.ModuleDict(
                {name: torch.nn.Linear(64, 8) for name in layouts}
            )
            for name, (config, *_) in layouts.items():
                quantize_(layers[name], config)
            torch.save(layers.state_dict(), root / "weights.pt")
            loaded = torch.nn.ModuleDict(
                {name: torch.nn.Linear(64, 8) for name in layouts}
            ).requires_grad_(False)
            loaded.load_state_dict(
                torch.load(root / "weights.pt", weights_only=True), assign=True
            )
            bundle = AudioExportBundle(
                "audio",
                TargetProfile.for_backend("mlx"),
                {
                    name: PreparedMethod(module, (torch.ones(1, 64),), None, {})
                    for name, module in loaded.items()
                },
                {},
            )
            program = publish(lower(bundle), out_dir=root / "package")
            manifest = json.loads(program.with_suffix(".json").read_text())[
                "method_quant"
            ]
        for name, (_, granularity, block, group) in layouts.items():
            with self.subTest(name=name):
                self.assertEqual(manifest[name][""]["scheme"], "8w")
                self.assertEqual(manifest[name][""]["group_size"], group)
                self.assertEqual(manifest[name][""]["granularity"], granularity)
                self.assertEqual(manifest[name][""]["block_size"], list(block))

    def test_intx_reports_all_block_dimensions(self):
        from torchao.quantization import IntxUnpackedToInt8Tensor

        weight = torch.randn(8, 64, 3, 3)
        for block, granularity, group_size in (
            ((1, 16, 1, 1), "per_group", 16),
            ((4, 32, 1, 1), "per_block", None),
            ((1, 64, 3, 3), "per_channel", 0),
            ((8, 64, 3, 3), "per_tensor", None),
        ):
            with self.subTest(block=block):
                packed = IntxUnpackedToInt8Tensor.from_hp(weight, block, torch.int8)
                info = weight_info(packed)
                self.assertEqual(
                    (info.block_size, info.granularity, info.group_size),
                    (block, granularity, group_size),
                )

    def test_plan_isolates_shared_child_modules(self):
        shared = torch.nn.Linear(64, 32)
        bundle = AudioExportBundle(
            "audio",
            TargetProfile.for_backend("native"),
            {
                "first": PreparedMethod(torch.nn.Sequential(shared), (), None, {}),
                "other": PreparedMethod(torch.nn.Sequential(shared), (), None, {}),
            },
            {},
        )
        transformed = quantize(
            bundle, QuantPlan(linear="4w", scope={"first": QuantScope.all})
        )
        self.assertIs(transformed.bundle.modules["other"][0], shared)
        self.assertIsNot(transformed.bundle.modules["first"][0], shared)
        self.assertEqual(type(shared.weight), torch.nn.Parameter)
        self.assertEqual(set(transformed.method_quant), {"first"})

    def test_mixed_stream_preserves_eager_and_reference(self):
        eager = torch.nn.Sequential(
            torch.nn.Embedding(32, 64), torch.nn.Linear(64, 64)
        ).eval()
        inputs = (torch.tensor([0, 5]),)
        reference = eager(*inputs).detach()
        weights = [layer.weight for layer in eager]
        snapshots = [
            (w.untyped_storage().data_ptr(), w.detach().clone()) for w in weights
        ]
        bundle = AudioExportBundle(
            "mixed",
            TargetProfile.for_backend("native"),
            {
                "stream": PreparedMethod(eager, inputs, None, {}),
                "reference": PreparedMethod(eager, inputs, None, {}),
            },
            {},
        )
        transformed = quantize(
            bundle,
            QuantPlan(
                methods={"stream"}, linear=QuantScheme8w(), embedding=QuantScheme4w()
            ),
        )
        self.assertIs(transformed.bundle.modules["reference"], eager)
        for layer, original, (ptr, value) in zip(eager, weights, snapshots):
            self.assertIs(layer.weight, original)
            self.assertEqual(layer.weight.untyped_storage().data_ptr(), ptr)
            torch.testing.assert_close(layer.weight, value, atol=0, rtol=0)
        torch.testing.assert_close(eager(*inputs), reference, atol=0, rtol=0)
        stream = transformed.bundle.modules["stream"]
        self.assertEqual(
            [weight_info(layer.weight).scheme for layer in stream], ["4w", "8w"]
        )
        self.assertEqual(set(transformed.method_quant), {"stream"})
        program = lower(transformed).program.program
        methods = {m.name: m for m in program.methods}
        self.assertEqual(
            {
                c.meta.quant.scheme.quant_min
                for c in methods["stream"].constants
                if c.meta.quant
            },
            {-8, -128},
        )
        self.assertFalse(any(c.meta.quant for c in methods["reference"].constants))

    def test_storage_is_private_even_for_a_single_method_and_failed_conversion(self):
        from executorch.extension.export_util.weight_producers import WeightProducer

        eager = torch.nn.Linear(32, 32)
        stream = torch.nn.Linear(32, 32)
        stream.weight = torch.nn.Parameter(eager.weight.detach())
        original = eager.weight.detach().clone()
        bundle = AudioExportBundle(
            "audio",
            TargetProfile.for_backend("native"),
            {"stream": PreparedMethod(stream, (), None, {})},
            {},
        )

        def write_then_fail(producer, module, group):
            with torch.no_grad():
                module.weight.zero_()
            raise RuntimeError("conversion failed")

        with (
            patch.object(WeightProducer, "convert", write_then_fail),
            self.assertRaisesRegex(RuntimeError, "conversion failed"),
        ):
            quantize(bundle, QuantPlan(linear=Scheme.W8, methods={"stream"}))
        self.assertIs(bundle.modules["stream"], stream)
        self.assertEqual(stream.weight.data_ptr(), eager.weight.data_ptr())
        torch.testing.assert_close(eager.weight, original, atol=0, rtol=0)
        self.assertIsNone(weight_info(stream.weight))
        transformed = quantize(bundle, QuantPlan(linear=Scheme.W8, methods={"stream"}))
        self.assertEqual(
            weight_info(transformed.bundle.modules["stream"].weight).scheme, "8w"
        )
        self.assertIsNone(weight_info(stream.weight))

    def test_prepacked_q5_k_is_inspected_without_a_producer(self):
        from executorch.extension.llm.export.gguf import (
            ExportableGGUFTensor,
            validated_quant_types,
        )

        raw = torch.arange(176, dtype=torch.uint8).repeat(4, 1)
        weight = ExportableGGUFTensor.from_raw(raw, "q5_k", torch.float32)
        module = torch.nn.Linear(256, 4, bias=False)
        module.weight = torch.nn.Parameter(weight, requires_grad=False)
        bundle = AudioExportBundle(
            "packed",
            TargetProfile.for_backend("native"),
            {"stream": PreparedMethod(module, (torch.ones(1, 256),), None, {})},
            {},
        )
        self.assertIn("q5_k", validated_quant_types())
        with self.assertRaisesRegex(ValueError, "Unsupported.*gguf:q5_k"):
            quantize(bundle, QuantPlan(linear="gguf:q5_k"))
        artifact = lower(bundle)
        program = artifact.program.program
        self.assertEqual(
            artifact.description["method_quant"]["stream"][""]["scheme"], "gguf:q5_k"
        )
        [constant] = [c for c in program.methods[0].constants if c.meta.quant]
        self.assertEqual(constant.meta.quant.scheme.codec, "gguf:q5_k")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.ptn"
            artifact.program.save(str(path))
            _, tensors = read_ptn(str(path))
        torch.testing.assert_close(tensors[constant.data_key].reshape_as(raw), raw)

    def _check_producers(self, backend):
        from executorch.extension.pybindings.portable_lib import (
            _load_for_executorch_from_buffer,
        )

        for kind in ModuleKind:
            for scheme in supported_schemes(backend, kind):
                with self.subTest(backend=backend, kind=kind, scheme=scheme):
                    if kind == ModuleKind.embedding:
                        eager = torch.nn.Embedding(128, 128)
                        inputs = (torch.tensor([1, 2]),)
                    else:
                        eager = torch.nn.Linear(128, 128, bias=False)
                        inputs = (torch.ones(2, 128),)
                    bundle = AudioExportBundle(
                        "operator",
                        TargetProfile.for_backend(backend),
                        {"forward": PreparedMethod(eager, inputs, None, {})},
                        {},
                    )
                    transformed = quantize(
                        bundle, QuantPlan(overrides={"forward": {kind: scheme}})
                    )
                    self.assertEqual(
                        transformed.method_quant["forward"][""].scheme, scheme.value
                    )
                    quantized = transformed.bundle.modules["forward"]
                    example = transformed.bundle.methods["forward"].example_inputs
                    if backend == "mps":
                        # TorchAO packs MPS weights on CPU.
                        quantized.to("mps")
                        example = tuple(x.to("mps") for x in example)
                    actual = quantized(*example).cpu()
                    expected = eager(*inputs)
                    self.assertLess(
                        (actual - expected).abs().mean().item(),
                        expected.abs().mean().item() * 0.3,
                    )
                    if backend == "mps":
                        # MPS uses a caller-supplied lowering recipe.
                        continue
                    artifact = lower(transformed)
                    if backend == "native":
                        self.assertTrue(
                            any(
                                c.meta.quant
                                for c in artifact.program.program.methods[0].constants
                            )
                        )
                    else:
                        self.assertGreater(
                            artifact.description["delegation"]["forward"]["delegates"],
                            0,
                        )
                    if backend == "xnnpack":
                        program = _load_for_executorch_from_buffer(
                            artifact.program.get_executorch_program_manager().buffer
                        )
                        [result] = program.forward(inputs)
                        torch.testing.assert_close(
                            torch.from_dlpack(result), actual, rtol=0.05, atol=0.04
                        )

    def test_cpu_exportable_producers(self):
        for backend in ("native", "xnnpack", "vulkan", "webgpu"):
            self._check_producers(backend)

    def test_mlx_producers(self):
        _require_mlx()
        self._check_producers("mlx")

    @unittest.skipUnless(
        torch.cuda.is_available(), "requires CUDA packing and lowering"
    )
    def test_cuda_producers(self):
        self._check_producers("cuda")

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires Metal")
    def test_mps_producers(self):
        try:
            import_module("torchao.experimental.ops.mps")
        except RuntimeError as error:
            if "Could not find libtorchao_ops_mps_aten.dylib" not in str(error):
                raise
            self.skipTest(str(error))
        self._check_producers("mps")

    def test_cli_help_and_unsupported_producers(self):
        import io
        from contextlib import redirect_stdout

        for backend in ("native", "xnnpack", "portable"):
            with self.subTest(backend=backend), redirect_stdout(io.StringIO()) as out:
                with self.assertRaises(SystemExit) as result:
                    main(["--backend", backend, "--help"])
                self.assertEqual(result.exception.code, 0)
                help_text = " ".join(out.getvalue().split())
                for kind in (ModuleKind.linear, ModuleKind.embedding):
                    schemes = (
                        ", ".join(s.value for s in supported_schemes(backend, kind))
                        or "none"
                    )
                    self.assertIn(
                        f"{kind.value.capitalize()} weight schemes for {backend}: {schemes}",
                        help_text,
                    )
        for plan, backend in (
            (QuantPlan(embedding=Scheme.W4), "xnnpack"),
            (QuantPlan(linear=Scheme.W4, group_size=15), "native"),
        ):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                plan.validate(backend)

    def test_static_recipe_requires_and_uses_calibration(self):
        from executorch.backends.xnnpack.recipes import XNNPackRecipeType

        example = (torch.ones(2, 32),)
        bundle = AudioExportBundle(
            "calibration",
            TargetProfile.for_backend("xnnpack"),
            {
                "audio": PreparedMethod(
                    torch.nn.Sequential(
                        torch.nn.Linear(32, 32), torch.nn.Linear(32, 32)
                    ),
                    example,
                    None,
                    {},
                ),
                "codec": PreparedMethod(torch.nn.ReLU(), example, None, {}),
            },
            {},
        )
        scope = {"audio": {"linear"}}
        recipe = ExportRecipe.get_recipe(XNNPackRecipeType.PT2E_INT8_STATIC_PER_CHANNEL)
        with self.assertRaisesRegex(ValueError, "calibration inputs"):
            lower(bundle, recipe)
        self.assertEqual(
            build_audio_recipe(
                bundle, recipe=recipe, synthetic=True
            ).quantization_recipe.method_names,
            {"audio", "codec"},
        )
        default = Mock()
        recipe.quantization_recipe.calibration_inputs_fn = default
        scoped = build_audio_recipe(
            bundle, recipe=recipe, scope=scope
        ).quantization_recipe
        self.assertIs(scoped.calibration_factory_for("audio"), default)
        calls = []

        def calibration():
            for n in (2, 3):
                calls.append(n)
                yield (example[0] * n,)

        session = lower(
            bundle, recipe, scope=scope, calibration_inputs={"audio": calibration}
        )
        self.assertEqual(calls, [2, 3])
        default.assert_not_called()

        reported = session.description["pt2e_annotations"]
        self.assertEqual(set(reported), {"audio"})
        self.assertEqual(set(reported["audio"]), {"0", "1"})
        self.assertEqual(reported["audio"]["0"]["activation"], "static_int8")
        self.assertEqual(
            set(session.program.get_edge_program_manager().methods), {"audio", "codec"}
        )
