# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Phonon streaming export, checkpoint, and backend parity tests."""

import copy
import json
import tempfile
import unittest
from dataclasses import replace

import torch

from executorch.extension.audio.export.tests.flow_lm_fixtures import (
    random_model,
    tiny_config,
)
from executorch.extension.audio.export.tests.flow_lm_reference import (
    FlowLMReference,
    MimiReference,
)
from executorch.extension.audio.export.adapter import TargetProfile
from executorch.extension.audio.export.flow_lm.options import FlowLMOptions
from executorch.extension.audio.export.flow_lm.step import FlowLMStep
from executorch.extension.audio.export.lowering import lower
from executorch.extension.audio.export.mimi import mimi_zero_state, StatefulMimiDecode
from executorch.extension.audio.export.phonon.adapter import Adapter
from executorch.extension.audio.export.phonon.model import Phonon, PhononConfig
from executorch.extension.audio.export.quantization import QuantPlan, quantize
from executorch.extension.audio.export.transforms import (
    ConvTranspose1dAsConv1d,
    DepthwiseConvTranspose1dAsMul,
    ELUFromExp,
    LayerNormFromRMSNorm,
    SiLUFromSigmoid,
    ConvTranspose1dAs2d,
)
from executorch.exir import to_edge_transform_and_lower
from torch.export import export

TINY = tiny_config("phonon")


def prepare(model, backend="portable", *, compat=False):
    return Adapter().prepare(
        model,
        TargetProfile.for_backend(backend),
        FlowLMOptions(webgpu_compat_ops=compat),
    )


def official_config() -> dict:
    """The fields of gradium/phonon-31m-en's config.json that are parsed."""
    transformer = {
        "transformer_num_heads": 8,
        "transformer_num_layers": 2,
        "transformer_context": 250,
        "transformer_max_period": 10000.0,
        "transformer_dim_feedforward": 2048,
    }
    return {
        "languages": ["en"],
        "flow_lm": {
            "d_model": 512,
            "num_heads": 8,
            "num_layers": 6,
            "dim_feedforward": 2048,
            "max_period": 10000.0,
            "n_bins": 4000,
            "lut_dim": 512,
            "flow_dim": 512,
            "flow_depth": 6,
            "ldim": 32,
            "time_rms_norm": "rms",
            "gelu": "erf",
        },
        "mimi": {
            "channels": 1,
            "sample_rate": 24000,
            "frame_rate": 12.5,
            "dimension": 512,
            "n_filters": 64,
            "n_residual_layers": 1,
            "ratios": [6, 5, 4],
            "kernel_size": 7,
            "last_kernel_size": 3,
            "residual_kernel_size": 3,
            "compress": 2,
            "gelu": "erf",
            **transformer,
        },
        "lsd_decode_steps": 1,
        "eos_threshold": 4.0,
        "conditioners": [
            {
                "type": "lut",
                "lut": {"n_bins": 31, "dim": 16, "possible_values": ["0", "1", "2"]},
                "name": "num_speakers",
            },
            {
                "type": "continuous",
                "continuous": {
                    "scale_factor": 1000.0,
                    "dim": 128,
                    "max_period": 10000.0,
                },
                "name": "duration_delta",
            },
        ],
        "fuser": {"sum": ["num_speakers", "duration_delta"]},
    }


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).abs().max().item()


class TestConfig(unittest.TestCase):
    def test_official_config_matches_defaults(self):
        cfg = PhononConfig.from_dict(official_config())
        self.assertEqual(cfg, PhononConfig())
        self.assertEqual(cfg.frame_samples, 1920)
        self.assertEqual(cfg.upsample_stride, 16)

    def test_rejects_unsupported_variant(self):
        data = official_config()
        data["lsd_decode_steps"] = 4
        with self.assertRaises(ValueError):
            PhononConfig.from_dict(data)


class TestPrograms(unittest.TestCase):
    def setUp(self):
        self.ref_model = random_model(TINY, seed=0)
        self.model = copy.deepcopy(self.ref_model).to_half_split_rope()

    def _check_flow_lm(self, attention: str):
        cfg = TINY
        flow = FlowLMStep(self.model, attention).eval()
        ref = FlowLMReference(self.ref_model)
        g = torch.Generator().manual_seed(1)
        voice = torch.randn(1, 6, cfg.dim, generator=g)
        text = torch.randn(1, 4, cfg.dim, generator=g)
        zeros = torch.zeros(1, cfg.latent_dim)
        with torch.no_grad():
            flow(voice, torch.tensor([0]), zeros)
            flow(text, torch.tensor([6]), zeros)
            ref.prompt(voice)
            ref.prompt(text)
            embeds, prev, pos = self.model.flow_lm.bos_embeds(), None, 10
            for _ in range(6):
                noise = torch.randn(1, cfg.latent_dim, generator=g)
                latent, eos, embeds = flow(embeds, torch.tensor([pos]), noise)
                ref_latent, ref_eos = ref.step(prev, noise)
                self.assertLess(max_diff(latent, ref_latent.view(1, -1)), 1e-4)
                self.assertLess(max_diff(eos, ref_eos), 1e-4)
                prev, pos = ref_latent, pos + 1

    def test_flow_lm_custom_sdpa_matches_reference(self):
        self._check_flow_lm("custom_sdpa")

    def test_flow_lm_sdpa_matches_reference(self):
        self._check_flow_lm("sdpa")

    def test_mimi_matches_reference(self):
        cfg = TINY
        mimi = prepare(self.model).modules["mimi_decode"]
        ref = MimiReference(self.ref_model)
        g = torch.Generator().manual_seed(2)
        state = mimi_zero_state(cfg)
        # Enough frames to slide the transformer window several times.
        for _ in range(6):
            latent = torch.randn(1, 1, cfg.latent_dim, generator=g)
            with torch.no_grad():
                pcm, *state = mimi(latent, *state)
            self.assertEqual(tuple(pcm.shape), (1, 1, cfg.frame_samples))
            self.assertLess(max_diff(pcm, ref.decode(latent)), 1e-4)

    def test_stateful_mimi_matches_state_io(self):
        mimi = prepare(self.model).modules["mimi_decode"]
        stateful = StatefulMimiDecode(copy.deepcopy(mimi)).eval()
        g = torch.Generator().manual_seed(3)
        # Two utterances: the second reset must clear the first one's state.
        for _ in range(2):
            state = mimi_zero_state(TINY)
            for k in range(4):
                latent = torch.randn(1, 1, TINY.latent_dim, generator=g)
                with torch.no_grad():
                    want, *state = mimi(latent, *state)
                    got = stateful(latent, torch.tensor([1.0 if k == 0 else 0.0]))
                self.assertLess(max_diff(got, want), 1e-6)

    def test_weight_names_are_unique_across_programs(self):
        # The CUDA backend shares a weight between methods when the names match.
        programs = quantize(
            prepare(self.model, "cuda"), QuantPlan(), dtype="bf16"
        ).bundle.modules
        owner = {}
        for name, program in programs.items():
            for fqn, tensor in [*program.named_parameters(), *program.named_buffers()]:
                if fqn in owner and owner[fqn][1] is not tensor:
                    self.fail(f"{fqn} is in {owner[fqn][0]} and {name}")
                owner[fqn] = (name, tensor)

    def test_webgpu_compat_ops_preserve_outputs(self):
        plain = prepare(self.model)
        compat = prepare(self.model, "webgpu", compat=True)
        swaps = (LayerNormFromRMSNorm, ELUFromExp, SiLUFromSigmoid, ConvTranspose1dAs2d)
        self.assertEqual(
            sum(
                isinstance(m, swaps)
                for p in compat.modules.values()
                for m in p.modules()
            ),
            4 + 7 + 7 + 3,
        )
        with torch.no_grad():
            for name in ("flow_lm", "mimi_decode"):
                inputs = plain.methods[name].example_inputs
                for a, b in zip(
                    plain.modules[name](*inputs), compat.modules[name](*inputs)
                ):
                    self.assertLess(max_diff(a, b), 1e-4)

    def _check_swaps(self, backend: str, counts: list[int]):
        baseline = prepare(self.model).methods["mimi_decode"]
        module = copy.deepcopy(baseline.module)
        Adapter().rewrite_modules(
            (module,), TargetProfile.for_backend(backend), FlowLMOptions()
        )
        kinds = (ELUFromExp, DepthwiseConvTranspose1dAsMul, ConvTranspose1dAsConv1d)
        self.assertEqual(
            [sum(isinstance(m, kind) for m in module.modules()) for kind in kinds],
            counts,
        )
        with torch.no_grad():
            for a, b in zip(
                baseline.module(*baseline.example_inputs),
                module(*baseline.example_inputs),
            ):
                self.assertLess(max_diff(a, b), 1e-4)

    def test_vulkan_swaps_preserve_outputs(self):
        # 7 ELUs, the depthwise upsampler, 2 decoder transposed convs.
        self._check_swaps("vulkan", [7, 1, 2])

    def test_xnnpack_swaps_preserve_outputs(self):
        # The depthwise upsampler; XNNPACK lowers the decoder's transposed
        # convs as convs itself.
        self._check_swaps("xnnpack", [0, 1, 0])

    def test_cuda_swaps_preserve_outputs(self):
        self._check_swaps("cuda", [0, 1, 2])

    def test_mlx_swaps_preserve_outputs(self):
        # 7 ELUs, the depthwise upsampler, 2 decoder transposed convs.
        self._check_swaps("mlx", [7, 1, 2])

    def test_conv_transpose_as_conv_matches(self):
        torch.manual_seed(0)
        for stride, steps, bias in (
            (1, 1, True),
            (4, 16, False),
            (5, 1, True),
            (6, 16, True),
        ):
            convtr = torch.nn.ConvTranspose1d(
                6, 3, 2 * stride, stride=stride, bias=bias
            )
            x = torch.randn(1, 6, steps)
            with torch.no_grad():
                got = ConvTranspose1dAsConv1d(convtr)(x)
                self.assertLess(max_diff(got, convtr(x)), 1e-5, stride)

    def test_compute_weights_in_keeps_float32_io(self):
        bundle = prepare(self.model, "cuda")
        reference = bundle.methods["mimi_decode"]
        converted = quantize(bundle, QuantPlan(), dtype="bf16").bundle.methods[
            "mimi_decode"
        ]
        self.assertTrue(
            any(p.dtype == torch.bfloat16 for p in converted.module.parameters())
        )
        with torch.no_grad():
            expected = reference.module(*reference.example_inputs)
            actual = converted.module(*converted.example_inputs)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(
            actual, expected, atol=0.05 * expected.abs().max().item(), rtol=0
        )


class TestCheckpoint(unittest.TestCase):
    def test_strict_load_drops_only_training_tensors(self):
        from safetensors.torch import save_file

        model = random_model(TINY, seed=0)
        state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
        state["flow_lm.flow.w_s_t.0.weight"] = torch.zeros(32, 2)
        with tempfile.TemporaryDirectory() as d:
            save_file(state, f"{d}/model.safetensors")
            loaded = Phonon.from_checkpoint(f"{d}/model.safetensors", TINY)
            self.assertEqual(loaded.rope_layout, "half_split")
            del state["flow_lm.out_eos.bias"]
            save_file(state, f"{d}/model.safetensors")
            with self.assertRaises(RuntimeError):
                Phonon.from_checkpoint(f"{d}/model.safetensors", TINY)


class TestExport(unittest.TestCase):
    def _lower(self, backend: str):
        bundle = prepare(random_model(TINY, seed=0), backend)
        result = lower(bundle)
        return (
            bundle,
            result.program.get_executorch_program_manager(),
            result.description["delegation"],
        )

    def test_portable_program_matches_contract_and_eager(self):
        bundle, program, _ = self._lower("portable")
        try:
            import executorch.extension.llm.custom_ops.custom_ops  # noqa: F401
            from executorch.extension.pybindings.portable_lib import (
                _load_for_executorch_from_buffer,
            )
        except ImportError:
            self.skipTest("ExecuTorch pybindings are not available")
        module = _load_for_executorch_from_buffer(program.buffer)
        contract = {name: m.io_contract for name, m in bundle.methods.items()}
        for method, spec in contract.items():
            meta = module.method_meta(method)
            self.assertEqual(meta.num_inputs(), len(spec["inputs"]))
            self.assertEqual(meta.num_outputs(), len(spec["outputs"]))
            for i, tensor in enumerate(spec["inputs"]):
                sizes = list(meta.input_tensor_meta(i).sizes())
                want = [TINY.max_prefill if d == "S" else d for d in tensor["shape"]]
                self.assertEqual(sizes, want, f"{method} input {i}")
        self.assertEqual(module.run_method("sample_rate", [])[0], TINY.sample_rate)
        with torch.no_grad():
            for method in contract:
                inputs = bundle.methods[method].example_inputs
                want = bundle.modules[method](*inputs)
                want = want if isinstance(want, tuple) else (want,)
                got = module.run_method(method, list(inputs))
                for a, b in zip(got, want):
                    self.assertLess(max_diff(a, b), 1e-4, method)

    def test_xnnpack_program_runs_from_file(self):
        # The runners load the program from a file, which frees delegate data
        # after init; a load from a buffer never frees it.
        bundle, program, _ = self._lower("xnnpack")
        try:
            import executorch.extension.llm.custom_ops.custom_ops  # noqa: F401
            from executorch.extension.pybindings.portable_lib import (
                _load_for_executorch,
            )
        except ImportError:
            self.skipTest("ExecuTorch pybindings are not available")
        inputs = bundle.methods["mimi_decode"].example_inputs
        with torch.no_grad():
            want = bundle.modules["mimi_decode"](*inputs)
        with tempfile.TemporaryDirectory() as d:
            with open(f"{d}/phonon.pte", "wb") as f:
                program.write_to_file(f)
            got = _load_for_executorch(f"{d}/phonon.pte").run_method(
                "mimi_decode", list(inputs)
            )
        for a, b in zip(got, want):
            self.assertLess(max_diff(a, b), 1e-4)

    def test_stateful_mimi_program_keeps_state_between_calls(self):
        try:
            from executorch.extension.pybindings.portable_lib import (
                _load_for_executorch,
            )
        except ImportError:
            self.skipTest("ExecuTorch pybindings are not available")
        method = prepare(random_model(TINY, seed=0), "cuda").methods["mimi_decode"]
        stateful, inputs = method.module, method.example_inputs
        program = to_edge_transform_and_lower(
            {"mimi_decode": export(stateful, inputs, strict=False)}
        ).to_executorch()
        g = torch.Generator().manual_seed(4)
        with tempfile.TemporaryDirectory() as d:
            with open(f"{d}/mimi.pte", "wb") as f:
                program.write_to_file(f)
            module = _load_for_executorch(f"{d}/mimi.pte")
            for reset in (1.0, 0.0, 0.0, 1.0, 0.0):
                args = (torch.randn(1, 1, TINY.latent_dim, generator=g),)
                args += (torch.tensor([reset]),)
                with torch.no_grad():
                    want = stateful(*args)
                got = module.run_method("mimi_decode", list(args))[0]
                self.assertLess(max_diff(got, want), 1e-4)

    def test_contract_is_json_serializable(self):
        cfg = PhononConfig()
        model = random_model(
            replace(
                TINY,
                ratios=cfg.ratios,
                sample_rate=cfg.sample_rate,
                frame_rate=cfg.frame_rate,
            )
        )
        explicit = prepare(model).methods["mimi_decode"].io_contract
        json.dumps(explicit)
        self.assertEqual(len(explicit["inputs"]), 16)
        stateful = prepare(model, "cuda").methods["mimi_decode"].io_contract
        self.assertEqual([x["name"] for x in stateful["inputs"]], ["latent", "reset"])
        self.assertEqual(len(stateful["outputs"]), 1)

    def test_bf16_only_on_supported_backends(self):
        with self.assertRaises(ValueError):
            QuantPlan().validate("vulkan", dtype="bf16")

    def test_quantize_only_with_a_kernel(self):
        for backend, scheme, dtype in (
            ("vulkan", "8w", None),
            ("portable", "8da4w", None),
            ("cuda", "4w", "fp32"),
            ("xnnpack", None, "bf16"),
        ):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                QuantPlan(linear=scheme).validate(backend, dtype)

    def test_asymmetric_int4_skips_incompatible_linears(self):
        bundle = prepare(random_model(TINY, seed=0), "mlx")
        actual = quantize(
            bundle, QuantPlan(linear="4w", methods={"flow_lm"}, group_size=32)
        )
        flow = actual.bundle.modules["flow_lm"]
        self.assertIsNot(type(flow.layers[0].linear1.weight), torch.nn.Parameter)
        self.assertIs(type(flow.input_linear.weight), torch.nn.Parameter)

    def test_xnnpack_lowering_delegates(self):
        _, program, delegation = self._lower("xnnpack")
        for method in ("voice_embed", "flow_lm", "mimi_decode"):
            self.assertGreater(delegation[method]["delegates"], 0, method)
        # DecomposeConvTransposePass runs the decoder's transposed convs as
        # convs. Without it, XNNPACK would still delegate them, as its slower
        # deconvolution.
        try:
            from executorch.backends.xnnpack.test.tester.tester import (
                xnnpack_node_types,
            )
        except ImportError:
            self.skipTest("ExecuTorch pybindings are not available")

        node_types = xnnpack_node_types(
            program.exported_program("mimi_decode").graph_module
        )
        self.assertEqual(node_types["XNNConvTranspose2d"], 0, node_types)


if __name__ == "__main__":
    unittest.main()
