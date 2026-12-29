# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""--min-glibc-version reaches the CUDA backend as a compile spec of every method."""

import contextlib
import importlib.util
import io
import logging
import tempfile
import unittest
from unittest.mock import MagicMock, patch

if importlib.util.find_spec("triton") is None:
    # the CUDA backend imports Triton (no macOS wheels)
    raise unittest.SkipTest("the CUDA export needs Triton")

import torch  # noqa: E402
from executorch.examples.models.muse_glimmer.export import (  # noqa: E402
    export_dflash,
    export_solo,
)
from executorch.examples.models.muse_glimmer.loaders import (  # noqa: E402
    checkpoint_loader,
)
from executorch.examples.models.muse_glimmer.model.model import (  # noqa: E402
    MuseGlimmerConfig,
    MuseGlimmerModel,
)

CONFIG = MuseGlimmerConfig(
    dim=64,
    n_layers=2,
    n_heads=2,
    n_kv_heads=1,
    head_dim=32,
    ffn_dim_multiplier=2.0,
    vocab_size=64,
    global_attn_cfg="[32,0]",
    every_n_layers_nope=2,
    max_seq_len=128,
)
BACKEND_LOGGER = "executorch.backends.cuda.cuda_backend"


class _Captured(Exception):
    pass


class MinGlibcVersionTest(unittest.TestCase):
    def _assert_every_method_has_the_spec(self, export, methods) -> None:
        """``export(version)`` up to its lowering, with and without a version."""
        for version, expected in ((None, []), ("2.34", [b"2.34"])):
            with (
                self.subTest(version=version),
                patch(
                    "executorch.exir.to_edge_transform_and_lower", side_effect=_Captured
                ) as lower,
            ):
                with self.assertRaises(_Captured):
                    export(version)
                partitioners = lower.call_args.kwargs["partitioner"]
                self.assertLessEqual(methods, set(partitioners))
                for name, (partitioner,) in partitioners.items():
                    specs = partitioner.delegation_spec.compile_specs
                    self.assertEqual(
                        [s.value for s in specs if s.key == "min_glibc_version"],
                        expected,
                        name,
                    )

    def _export_solo(self, version, **kwargs) -> None:
        torch.manual_seed(0)
        model = MuseGlimmerModel(CONFIG).to(torch.bfloat16).eval()
        model.activation_dtype = torch.bfloat16
        with tempfile.TemporaryDirectory() as out:
            export_solo.export_and_lower(
                model, CONFIG, out, min_glibc_version=version, **kwargs
            )

    def test_solo_in_graph_export(self) -> None:
        self._assert_every_method_has_the_spec(
            self._export_solo,
            {"embed_text", "forward_from_embeddings", "decode_from_embedding"},
        )

    def test_solo_offgraph_export(self) -> None:
        self._assert_every_method_has_the_spec(
            lambda version: self._export_solo(
                version,
                use_offgraph_kv_cache=True,
                forward_sizes=(1, 4),
                max_step_tokens=32,
                max_cells=64,
            ),
            {"forward_1", "forward_others", "sample", "sample_argmax"},
        )

    def test_dflash_in_graph_export(self) -> None:
        # Only the lowering is real: the spec doesn't depend on the programs.
        def export(version):
            target = MagicMock(_sliding_window=1024, activation_dtype=torch.bfloat16)
            draft_config = MagicMock(block_size=8, n_target_layers=1, dim=8)
            draft_config.sliding_window = 1024
            draft_config.sliding_window_pattern = [True]
            export_dflash._export_dflash_cuda(
                target,
                MagicMock(max_seq_len=4096, dim=8),
                MagicMock(),
                draft_config,
                None,
                None,
                "unused",
                4096,
                torch.bfloat16,
                16384,
                min_glibc_version=version,
            )

        module = "executorch.examples.models.muse_glimmer."
        cuda = module + "source_transformations.cuda."
        with (
            patch(cuda + "cuda_source_transformations"),
            patch(cuda + "add_dflash_hidden_tapping"),
            patch(cuda + "dflash_cuda_source_transformations"),
            patch(cuda + "materialize_dflash_runtime_buffers"),
            patch(
                "executorch.examples.models.gemma4_31b.cuda_packers."
                "convert_quantized_tensors_for_cuda"
            ),
            patch(module + "model.dflash_model.MuseGlimmerWithDFlash"),
            patch("torch.export.export"),
            patch.object(
                export_dflash,
                "_export_cuda_sampler_methods",
                return_value={"dflash_verify_speculative": MagicMock()},
            ),
            patch.object(export_dflash, "_dflash_constant_methods", return_value={}),
            patch.object(export_dflash.common, "mutable_buffer_metadata"),
        ):
            self._assert_every_method_has_the_spec(
                export,
                {
                    "target_forward_from_embeddings",
                    "target_prefill_from_embeddings",
                    "embed_text",
                    "draft_forward",
                    "draft_prefill",
                    "dflash_verify_speculative",
                },
            )

    def test_dflash_forwards_the_version(self) -> None:
        loaders = "executorch.examples.models.muse_glimmer.loaders.dflash_loader."
        for offgraph, module, function in (
            (True, export_solo, "export_cuda_batching"),
            (False, export_dflash, "_export_dflash_cuda"),
        ):
            with (
                self.subTest(offgraph=offgraph),
                patch.object(export_dflash, "validate_dflash_export_options"),
                patch.object(
                    export_dflash,
                    "_load_target",
                    return_value=(MagicMock(), MagicMock(max_seq_len=4096)),
                ),
                patch(loaders + "read_dflash_gguf_config"),
                patch(loaders + "load_dflash_gguf", return_value=(MagicMock(), None)),
                patch.object(module, function) as export,
            ):
                export_dflash.export_dflash(
                    "unused",
                    target_gguf="target.gguf",
                    draft_gguf="draft.gguf",
                    backend="cuda",
                    use_offgraph_kv_cache=offgraph,
                    min_glibc_version="2.34",
                )
                self.assertEqual(export.call_args.kwargs["min_glibc_version"], "2.34")

    def _solo_cli(self, *args: str):
        argv = ["export_solo", "--gguf", "target.gguf", *args]
        stderr = io.StringIO()
        with (
            patch("sys.argv", argv),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                checkpoint_loader, "load_gguf_model", return_value=(None, CONFIG)
            ) as load,
            patch.object(export_solo, "export_and_lower") as export,
            contextlib.redirect_stderr(stderr),
        ):
            try:
                export_solo.main()
            except SystemExit:
                load.assert_not_called()
                return None, stderr.getvalue()
        return export.call_args.kwargs, stderr.getvalue()

    def _dflash_cli(self, *args: str):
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

    def test_cli(self) -> None:
        backend_logger = logging.getLogger(BACKEND_LOGGER)
        self.addCleanup(backend_logger.setLevel, backend_logger.level)
        for cli in (self._solo_cli, self._dflash_cli):
            with self.subTest(cli=cli.__name__):
                kwargs, stderr = cli("--backend", "cuda", "--min-glibc-version", "2.34")
                self.assertIsNotNone(kwargs, stderr)
                self.assertEqual(kwargs["min_glibc_version"], "2.34")

                # Unset, the export only logs the version, so the log must show.
                backend_logger.setLevel(logging.WARNING)
                kwargs, stderr = cli("--backend", "cuda")
                self.assertIsNotNone(kwargs, stderr)
                self.assertIsNone(kwargs["min_glibc_version"])
                self.assertTrue(backend_logger.isEnabledFor(logging.INFO))

                for backend, version, message in (
                    ("cuda", "glibc2.34", "Invalid glibc version"),
                    ("mlx", "2.34", "requires the CUDA backend"),
                ):
                    kwargs, stderr = cli(
                        "--backend", backend, "--min-glibc-version", version
                    )
                    self.assertIsNone(kwargs)
                    self.assertIn(message, stderr)


if __name__ == "__main__":
    unittest.main()
