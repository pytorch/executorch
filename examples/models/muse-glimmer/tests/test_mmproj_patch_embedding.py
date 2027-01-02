# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import tempfile
import unittest
from dataclasses import replace

import torch
import torch.nn.functional as F
from executorch.examples.models.muse_glimmer.loaders.checkpoint_loader import (
    _patch_embedding,
    load_mmproj_vision_model,
)
from executorch.examples.models.muse_glimmer.tests.test_pipeline import (
    _MMPROJ_LATENT,
    _mmproj_vision_config,
    build_mmproj_gguf,
    HAS_QUANT_DEPS,
)
from executorch.examples.models.muse_glimmer.vision.precompute import (
    precompute_vision_inputs,
)


def _with_patch_embedding(src, dst, patch_tensors):
    """Copy the mmproj GGUF ``src`` to ``dst`` with ``patch_tensors`` (name ->
    F32 tensor) in place of its patch embedding."""
    import gguf

    reader = gguf.GGUFReader(src)
    writer = gguf.GGUFWriter(dst, "clip")
    for tensor in reader.tensors:
        if tensor.name == "v.patch_embd.weight":
            for name, value in patch_tensors.items():
                writer.add_tensor(name, value.float().numpy())
        elif tensor.tensor_type in (
            gguf.GGMLQuantizationType.F32,
            gguf.GGMLQuantizationType.F16,
        ):
            writer.add_tensor(tensor.name, tensor.data.copy())
        else:
            writer.add_tensor(
                tensor.name, tensor.data.copy(), raw_dtype=tensor.tensor_type
            )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@unittest.skipUnless(HAS_QUANT_DEPS, "torchao quantization dependencies not available")
class MmprojPatchEmbeddingTest(unittest.TestCase):
    def setUp(self):
        try:
            import gguf  # noqa: F401
        except ImportError:
            self.skipTest("gguf package required")

    def test_two_planes_encode_as_llama_cpp_dual_conv(self):
        """An mmproj that keeps the patch kernel's temporal planes as
        ``v.patch_embd.weight`` and ``v.patch_embd.weight.1`` (llama.cpp's
        dual-conv layout, as the official Muse Glimmer 1.5 INT4 mmproj does)
        loads the flat ``(t, c, h, w)`` kernel ``[W0, W1]`` on CUDA and MLX. Its
        patch embedding of an image is llama.cpp's ``conv(W0, x) + conv(W1, x)``,
        and the encoder output equals that of the folded ``W0 + W1`` kernel,
        which loads as ``[W0 + W1, 0]``."""
        g = torch.Generator().manual_seed(0)
        # Eighths and quarters keep every product and partial sum exact, so the
        # comparisons below are bitwise whatever the summation order.
        planes = torch.randint(-8, 9, (_MMPROJ_LATENT, 2, 3, 14, 14), generator=g) / 8
        image = torch.randint(-4, 5, (3, 4 * 14, 4 * 14), generator=g) / 4
        dual_conv = F.conv2d(image[None], planes[:, 0], stride=14) + F.conv2d(
            image[None], planes[:, 1], stride=14
        )
        for backend in ("cuda", "mlx"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp:
                base = os.path.join(tmp, "base.gguf")
                folded = os.path.join(tmp, "folded.gguf")
                dual = os.path.join(tmp, "dual.gguf")
                build_mmproj_gguf(base, numeric_projector_names=True)
                _with_patch_embedding(
                    base, folded, {"v.patch_embd.weight": planes.sum(1)}
                )
                _with_patch_embedding(
                    base,
                    dual,
                    {
                        "v.patch_embd.weight": planes[:, 0],
                        "v.patch_embd.weight.1": planes[:, 1],
                    },
                )
                (a, table, cfg), (b, table_b, _) = (
                    load_mmproj_vision_model(
                        path, config=_mmproj_vision_config(), backend=backend
                    )
                    for path in (dual, folded)
                )
                self.assertTrue(torch.equal(table, table_b))
                self.assertTrue(
                    torch.equal(
                        a.conv1_linear.weight,
                        planes.flatten(1).to(a.conv1_linear.weight.dtype),
                    )
                )
                inputs = precompute_vision_inputs(image, table, cfg)
                patch_embedding = F.linear(
                    inputs.patches, a.conv1_linear.weight.float()
                )
                self.assertTrue(
                    torch.equal(patch_embedding, dual_conv.flatten(2).transpose(1, 2))
                )
                if backend == "mlx":
                    # The packed CUDA layouts run on a GPU only.
                    with torch.no_grad():
                        self.assertTrue(
                            torch.equal(a(*inputs.as_args()), b(*inputs.as_args()))
                        )

    def test_patch_embedding_planes(self):
        """Two planes and a flat kernel load for video too; a folded kernel
        loads as ``[W0 + W1, 0]`` and is refused for video; a lone or
        mismatched second plane is refused."""
        config = _mmproj_vision_config()
        video = replace(config, enable_video=True)
        plane = torch.randn(_MMPROJ_LATENT, 3, 14, 14)
        self.assertTrue(
            torch.equal(
                _patch_embedding({0: plane, 1: 2 * plane}, video),
                torch.cat([plane.flatten(1), 2 * plane.flatten(1)], 1),
            )
        )
        flat = torch.cat([plane.flatten(1), 2 * plane.flatten(1)], 1)
        self.assertTrue(torch.equal(_patch_embedding({0: flat}, video), flat))
        folded = _patch_embedding({0: plane}, config)
        self.assertTrue(torch.equal(folded[:, : plane[0].numel()], plane.flatten(1)))
        self.assertFalse(folded[:, plane[0].numel() :].any())
        with self.assertRaisesRegex(ValueError, "Video"):
            _patch_embedding({0: plane}, video)
        for planes in (
            {1: plane},
            {0: plane, 1: plane[:, :, :7]},
            {0: plane.flatten(1), 1: plane},
        ):
            with self.subTest(shapes={k: tuple(v.shape) for k, v in planes.items()}):
                with self.assertRaisesRegex(RuntimeError, "plane"):
                    _patch_embedding(planes, config)


if __name__ == "__main__":
    unittest.main()
