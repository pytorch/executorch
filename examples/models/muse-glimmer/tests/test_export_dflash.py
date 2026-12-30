# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import inspect
import io
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch

from executorch.examples.models.muse_glimmer.export import export_dflash, export_solo


class DFlashExportOptionsTest(TestCase):
    def test_cuda_uses_delegate_mutable_buffer_sharing(self) -> None:
        self.assertFalse(export_dflash._share_graph_mutable_buffers("cuda"))

    def test_mlx_uses_graph_mutable_buffer_sharing(self) -> None:
        self.assertTrue(export_dflash._share_graph_mutable_buffers("mlx"))

    def test_cuda_embed_text_covers_target_prefill(self) -> None:
        self.assertEqual(export_dflash._embed_text_max_len("cuda", 4, 4096), 4096)

    def test_mlx_embed_text_uses_target_bound(self) -> None:
        self.assertEqual(export_dflash._embed_text_max_len("mlx", 2048, 0), 2048)

    def test_draft_prefill_uses_sliding_window_bound(self) -> None:
        config = type(
            "Config",
            (),
            {"sliding_window": 2048, "sliding_window_pattern": [True] * 3},
        )()
        self.assertEqual(export_dflash._max_draft_prefill_len(config, 4096), 2048)

    def test_global_draft_prefill_uses_target_bound(self) -> None:
        config = type(
            "Config",
            (),
            {"sliding_window": 2048, "sliding_window_pattern": [True, False]},
        )()
        self.assertEqual(export_dflash._max_draft_prefill_len(config, 4096), 4096)

    def test_cuda_vision_options_are_valid(self) -> None:
        self.assertIsNone(export_dflash.validate_dflash_export_options("cuda"))

    def test_mlx_vision_options_are_valid(self) -> None:
        self.assertIsNone(export_dflash.validate_dflash_export_options("mlx"))

    def test_callable_rejects_unknown_backend(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported DFlash backend: cpu"):
            export_dflash.validate_dflash_export_options("cpu")

    def test_offgraph_context_follows_export_solo(self) -> None:
        # --max-seq-len for every CUDA target, native context for MLX.
        loaders = "executorch.examples.models.muse_glimmer.loaders.checkpoint_loader."
        for backend, max_seq_len in (("cuda", 4096), ("mlx", None)):
            for source, loader in (
                ("gguf", "load_gguf_model"),
                ("torchao", "load_torchao_model"),
            ):
                with self.subTest(backend=backend, source=source), patch(
                    loaders + loader
                ) as load:
                    export_dflash._load_target(
                        "ckpt" if source == "gguf" else None,
                        None,
                        "ckpt" if source == "torchao" else None,
                        backend,
                        torch.bfloat16,
                        4096,
                        True,
                    )
                    self.assertEqual(load.call_args.kwargs["max_seq_len"], max_seq_len)
                    self.assertTrue(load.call_args.kwargs["defer_runtime_buffers"])

    def test_kv_cache_dtype_requires_the_cuda_offgraph_sequence_layout(self) -> None:
        # Both quantized target caches, before any checkpoint loads.
        for kv_cache_dtype in ("q4_gs32_zpf16", "nvfp4"):
            for backend, offgraph, kv_layout in (
                ("mlx", True, "sequence"),
                ("cuda", False, "sequence"),
                ("cuda", True, "cell"),
            ):
                with self.subTest(
                    kv_cache_dtype=kv_cache_dtype,
                    backend=backend,
                    offgraph=offgraph,
                    kv_layout=kv_layout,
                ):
                    with self.assertRaisesRegex(ValueError, "CUDA off-graph KV cache"):
                        export_dflash.export_dflash(
                            "unused",
                            target_gguf="target.gguf",
                            draft_gguf="draft.gguf",
                            backend=backend,
                            use_offgraph_kv_cache=offgraph,
                            kv_layout=kv_layout,
                            kv_cache_dtype=kv_cache_dtype,
                        )
        with self.assertRaisesRegex(ValueError, "kv_cache_dtype must be one of"):
            export_dflash.export_dflash(
                "unused",
                target_gguf="target.gguf",
                draft_gguf="draft.gguf",
                use_offgraph_kv_cache=True,
                kv_layout="sequence",
                kv_cache_dtype="fp8",
            )

    def test_helion_attention_reaches_the_cuda_batching_export(self) -> None:
        loaders = "executorch.examples.models.muse_glimmer.loaders.dflash_loader."
        for helion_capability in (None, (12, 0)):
            with (
                self.subTest(helion_capability=helion_capability),
                patch.object(export_dflash, "validate_dflash_export_options"),
                patch.object(
                    export_dflash,
                    "_load_target",
                    return_value=(MagicMock(), MagicMock(max_seq_len=4096)),
                ),
                patch(loaders + "read_dflash_gguf_config"),
                patch(loaders + "load_dflash_gguf", return_value=(MagicMock(), None)),
                patch(
                    "executorch.examples.models.muse_glimmer.export.export_solo."
                    "export_cuda_batching"
                ) as export,
            ):
                export_dflash.export_dflash(
                    "unused",
                    target_gguf="target.gguf",
                    draft_gguf="draft.gguf",
                    backend="cuda",
                    use_offgraph_kv_cache=True,
                    kv_layout="sequence",
                    max_kv_seqs=1,
                    helion_attention=True,
                    helion_capability=helion_capability,
                )
                self.assertIs(export.call_args.kwargs["helion_attention"], True)
                self.assertEqual(
                    export.call_args.kwargs["helion_capability"], helion_capability
                )
        # without the off-graph KV cache there is nothing to swap
        with self.assertRaisesRegex(ValueError, "CUDA off-graph KV cache"):
            export_dflash.export_dflash(
                "unused",
                target_gguf="target.gguf",
                draft_gguf="draft.gguf",
                backend="cuda",
                helion_attention=True,
            )

    def test_cli_passes_helion_attention(self) -> None:
        argv = [
            "export_dflash",
            "--target-gguf",
            "target.gguf",
            "--draft-gguf",
            "draft.gguf",
            "--backend",
            "cuda",
            "--use-offgraph-kv-cache",
            "--kv-layout",
            "sequence",
            "--max-kv-seqs",
            "1",
            "--helion-attention",
        ]
        with (
            patch("sys.argv", argv),
            patch("torch.cuda.is_available", return_value=True),
            patch.object(export_dflash, "export_dflash") as export,
        ):
            export_dflash.main()
        self.assertIs(export.call_args.kwargs["helion_attention"], True)

    def test_helion_capability_requires_helion_attention(self) -> None:
        with self.assertRaisesRegex(ValueError, "it needs helion_attention"):
            export_dflash.export_dflash(
                "unused",
                target_gguf="target.gguf",
                draft_gguf="draft.gguf",
                backend="cuda",
                use_offgraph_kv_cache=True,
                kv_layout="sequence",
                helion_capability=(12, 0),
            )

    def test_cli_passes_helion_capability(self) -> None:
        sequence = ["--backend", "cuda", "--use-offgraph-kv-cache"]
        sequence += ["--kv-layout", "sequence"]
        for helion in ("--helion-attention", "--helion-q4-gemm"):
            with self.subTest(helion=helion):
                kwargs, stderr = self._cli(
                    *sequence, helion, "--helion-capability", "12.0"
                )
                self.assertIsNotNone(kwargs, stderr)
                self.assertIs(kwargs["helion_attention"], True)
                self.assertEqual(kwargs["helion_capability"], (12, 0))
        kwargs, _ = self._cli(*sequence, "--helion-attention")
        self.assertIsNone(kwargs["helion_capability"])

    @staticmethod
    def _cli(*args: str):
        """``export_dflash.main`` with a GGUF target up to ``export_dflash()``:
        its keyword arguments, or the parser's error text."""
        argv = ["export_dflash", "--target-gguf", "target.gguf"]
        argv += ["--draft-gguf", "draft.gguf", *args]
        stderr = io.StringIO()
        with (
            patch("sys.argv", argv),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(export_dflash, "export_dflash") as export,
            contextlib.redirect_stderr(stderr),
        ):
            try:
                export_dflash.main()
            except SystemExit:
                return None, stderr.getvalue()
        return export.call_args.kwargs, stderr.getvalue()

    def test_cli_rejects_quantized_kv_cache_outside_the_offgraph_sequence_layout(
        self,
    ) -> None:
        offgraph = "requires --backend cuda and --use-offgraph-kv-cache"
        for kv_cache_dtype in ("q4_gs32_zpf16", "nvfp4"):
            for args, message in (
                (["--backend", "cuda"], offgraph),
                (
                    ["--backend", "mlx", "--use-offgraph-kv-cache"]
                    + ["--kv-layout", "sequence"],
                    offgraph,
                ),
                (
                    ["--backend", "cuda", "--use-offgraph-kv-cache"],
                    "requires --kv-layout sequence",
                ),
            ):
                with self.subTest(kv_cache_dtype=kv_cache_dtype, args=args):
                    kwargs, stderr = self._cli(
                        *args, "--kv-cache-dtype", kv_cache_dtype
                    )
                    self.assertIsNone(kwargs)
                    self.assertIn(
                        f"--kv-cache-dtype {kv_cache_dtype} {message}", stderr
                    )

    def test_cli_passes_the_target_kv_cache_dtype(self) -> None:
        sequence = ["--backend", "cuda", "--use-offgraph-kv-cache"]
        sequence += ["--kv-layout", "sequence"]
        for kv_cache_dtype in ("bf16", "q4_gs32_zpf16", "nvfp4"):
            with self.subTest(kv_cache_dtype=kv_cache_dtype):
                kwargs, stderr = self._cli(
                    *sequence, "--kv-cache-dtype", kv_cache_dtype
                )
                self.assertIsNotNone(kwargs, stderr)
                self.assertEqual(kwargs["kv_cache_dtype"], kv_cache_dtype)
                self.assertEqual(kwargs["kv_layout"], "sequence")
        kwargs, _ = self._cli(*sequence)
        self.assertEqual(kwargs["kv_cache_dtype"], "bf16")

    def test_cuda_speculative_chain_is_device_resident(self) -> None:
        configs = export_dflash._cuda_propagate_device_config()
        for method in (
            "embed_text",
            "target_forward_from_embeddings",
            "target_prefill_from_embeddings",
            "dflash_sample_tokens",
            "dflash_verify_speculative",
        ):
            with self.subTest(method=method):
                self.assertTrue(configs[method].skip_h2d_for_method_inputs)
                self.assertTrue(configs[method].skip_d2h_for_method_outputs)
        for method in ("draft_forward", "draft_prefill"):
            with self.subTest(method=method):
                self.assertFalse(configs[method].skip_h2d_for_method_inputs)
                self.assertTrue(configs[method].skip_d2h_for_method_outputs)

    def test_cuda_packed_drafts_read_device_inputs(self) -> None:
        from executorch.examples.models.muse_glimmer.export.export_solo import (
            device_residency,
        )

        drafts = ("draft_forward", "draft_forward_1")
        configs = device_residency(
            ("forward_1", *drafts), True, ("dflash_verify",), device_inputs=drafts
        )
        for method in drafts:
            with self.subTest(method=method):
                self.assertTrue(configs[method].skip_h2d_for_method_inputs)
                self.assertTrue(configs[method].skip_d2h_for_method_outputs)
        self.assertFalse(configs["forward_1"].skip_h2d_for_method_inputs)
        self.assertTrue(configs["dflash_verify"].skip_h2d_for_method_inputs)
        host = device_residency(drafts, False, device_inputs=drafts)
        self.assertFalse(host["draft_forward"].skip_h2d_for_method_inputs)

    def test_cuda_sampler_methods_accept_any_proposal_count(self) -> None:
        scalars = (torch.tensor([0.0]), torch.tensor([0]), torch.tensor([1.0]))
        for max_proposals in (3, 15):
            methods = export_dflash._export_cuda_sampler_methods(
                max_draft_tokens=max_proposals, vocab_size=5
            )
            for proposals in (1, 3, max_proposals):
                with self.subTest(max_proposals=max_proposals, proposals=proposals):
                    tokens, probabilities = methods["dflash_sample_tokens"].module()(
                        torch.randn(proposals, 5), *scalars
                    )
                    result = methods["dflash_verify_speculative"].module()(
                        torch.randn(proposals + 1, 5),
                        probabilities,
                        torch.cat([torch.tensor([4]), tokens]),
                        *scalars,
                        torch.tensor([False]),
                    )
                    self.assertEqual(tokens.shape, torch.Size([proposals]))
                    self.assertEqual(result.shape, torch.Size([proposals + 3]))
                    self.assertEqual(result.dtype, torch.int64)

    def test_cuda_exported_verifier_commits_greedy_prefix_at_m16(self) -> None:
        methods = export_dflash._export_cuda_sampler_methods(
            max_draft_tokens=15, vocab_size=5
        )
        verifier = methods["dflash_verify_speculative"].module()
        scalars = (torch.tensor([0.0]), torch.tensor([1]), torch.tensor([1.0]))
        candidates = torch.tensor([4] + [1] * 15)
        probabilities = torch.nn.functional.one_hot(
            candidates[1:], num_classes=5
        ).float()
        for rejected_row in range(16):
            with self.subTest(rejected_row=rejected_row):
                logits = torch.zeros(16, 5)
                logits[:, 1] = 10.0
                logits[rejected_row, 2] = 20.0
                result = verifier(
                    logits, probabilities, candidates, *scalars, torch.tensor([True])
                )
                self.assertEqual(result[0].item(), rejected_row + 1)
                self.assertEqual(result[1].item(), 2)
                self.assertTrue(torch.equal(result[2:], candidates))


class DFlashModelOptDraftOptionsTest(TestCase):
    """``--draft-modelopt``: the API and CLI options it takes and refuses."""

    def test_positional_api_keeps_its_order(self) -> None:
        names = list(inspect.signature(export_dflash.export_dflash).parameters)
        self.assertEqual(
            names[:6],
            [
                "output_dir",
                "target_gguf",
                "target_mlx",
                "draft_gguf",
                "draft_mlx",
                "max_seq_len",
            ],
        )
        parameter = inspect.signature(export_dflash.export_dflash).parameters[
            "draft_modelopt"
        ]
        self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)
        with patch.object(
            export_dflash, "_draft_loader", side_effect=RuntimeError("stop")
        ) as loader:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                export_dflash.export_dflash(
                    "out", "target.gguf", None, "draft.gguf", None, 8192
                )
        self.assertEqual(loader.call_args.args[:3], ("draft.gguf", None, None))

    def test_draft_loader_refusals(self) -> None:
        for drafts, backend, offgraph, message in (
            ((None, None, None), "cuda", True, "exactly one"),
            (("d.gguf", None, "dir"), "cuda", True, "exactly one"),
            ((None, None, "dir"), "mlx", True, "CUDA backend"),
            ((None, None, "dir"), "cuda", False, "off-graph"),
        ):
            with self.subTest(drafts=drafts, backend=backend, offgraph=offgraph):
                with self.assertRaisesRegex(ValueError, message):
                    export_dflash._draft_loader(*drafts, backend, offgraph)

    def test_draft_loader_refuses_fp32_prefill_output(self) -> None:
        with patch.dict("os.environ", {"ET_CUDA_NVFP4_PREFILL_OUTPUT": "fp32"}):
            with self.assertRaisesRegex(ValueError, "ET_CUDA_NVFP4_PREFILL_OUTPUT"):
                export_dflash._draft_loader(None, None, "dir", "cuda", True)
        with patch.dict("os.environ", {"ET_CUDA_NVFP4_PREFILL_OUTPUT": "input"}):
            export_dflash._draft_loader(None, None, "dir", "cuda", True)

    def test_cli(self) -> None:
        base = ["export_dflash", "--target-gguf", "target.gguf"]
        base += ["--draft-modelopt", "dir"]
        for args, ok in (
            (["--backend", "cuda", "--use-offgraph-kv-cache"], True),
            (["--backend", "cuda"], False),
            (["--backend", "mlx", "--use-offgraph-kv-cache"], False),
        ):
            stderr = io.StringIO()
            with (
                self.subTest(args=args),
                patch("sys.argv", base + args),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(export_dflash, "export_dflash") as export,
                contextlib.redirect_stderr(stderr),
            ):
                if ok:
                    export_dflash.main()
                    self.assertEqual(export.call_args.kwargs["draft_modelopt"], "dir")
                else:
                    with self.assertRaises(SystemExit):
                        export_dflash.main()
                    self.assertIn("--draft-modelopt requires", stderr.getvalue())


class DFlashNVFP4AttnActTest(TestCase):
    """``--nvfp4-attn-act`` is export_solo's: its values and its default."""

    @staticmethod
    def _cli(*args: str):
        argv = ["export_dflash", "--target-gguf", "target.gguf"]
        argv += ["--draft-gguf", "draft.gguf", "--backend", "cuda"]
        argv += ["--use-offgraph-kv-cache", *args]
        with (
            patch("sys.argv", argv),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(export_solo, "_nvfp4_attn_act_gpu_error", return_value=None),
            patch.object(export_dflash, "export_dflash") as export,
        ):
            export_dflash.main()
        return export.call_args.kwargs["nvfp4_attn_act"]

    def test_cli_takes_every_solo_value(self) -> None:
        from executorch.examples.models.muse_glimmer.source_transformations.nvfp4_attn_act import (
            ATTN_ACT_DTYPES,
        )

        self.assertIsNone(self._cli())
        for act in ATTN_ACT_DTYPES:
            with self.subTest(act=act):
                self.assertEqual(self._cli("--nvfp4-attn-act", act), act)

    def test_api_default_is_solo_default(self) -> None:
        # None: apply_nvfp4_attn_act takes DEFAULT_ATTN_ACT_DTYPE for both.
        for export in (export_dflash.export_dflash, export_solo.export_and_lower):
            parameter = inspect.signature(export).parameters["nvfp4_attn_act"]
            self.assertIsNone(parameter.default, export.__name__)
