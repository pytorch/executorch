# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check CUDA proposal IDs and tie behavior against the upstream DFlash2 selector."""

import unittest
from types import SimpleNamespace

import torch


class CudaDFlash2SelectionTest(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @unittest.skipIf(
        torch.version.hip is not None, "Checks the pinned NVIDIA CUDA order"
    )
    @torch.no_grad()
    def test_dflash2_proposal_selection_against_upstream(self):
        """Check a unique winner and a conditional tie with distinct unary logits."""
        from executorch.backends.cuda.triton.replacement_pass import (
            ReplaceEdgeOpWithTritonOpPass,
        )
        from executorch.examples.models.muse_glimmer.model.dflash2 import (
            CandidateSelector,
        )
        from executorch.examples.models.muse_glimmer.source_transformations.cuda import (
            dflash2_sample_argmax,
            dflash2_top_candidates,
        )
        from executorch.examples.models.muse_glimmer.tests import dflash_reference
        from executorch.exir import EdgeCompileConfig, to_edge

        class CudaSelector(CandidateSelector):
            def forward(self, hidden, logits, anchors):
                unary, ids = dflash2_top_candidates(logits, self.top_k)
                scores = super().forward(ids, unary, hidden, anchors)
                return ids, scores, dflash2_sample_argmax(ids, scores)

        for vocab, k in ((4, 3), (4099, 16), (202048, 16), (202048, 128)):
            with self.subTest(vocab=vocab, k=k):
                config = SimpleNamespace(
                    vocab_size=vocab, hidden_size=1, selector_rank=1, selector_top_k=k
                )
                reference = dflash_reference.CandidateSelector(config).cuda()
                middle, last = vocab // 2, vocab - 1
                reference.hidden_projection.weight.fill_(1)
                reference.predecessor_codebook.weight.fill_(1)
                reference.predecessor_codebook.weight[middle, 0] = 0
                reference.successor_codebook.weight.fill_(-4)
                reference.successor_codebook.weight[[1, middle, last], 0] = (
                    torch.tensor([-2.0, -2.0, -3.0], device="cuda")
                )
                selector = CudaSelector(1, vocab, 1, k).cuda()
                selector.load_state_dict(reference.state_dict())

                logits = torch.full((2, 2, vocab), -8.0, device="cuda")
                if vocab > 4:
                    # The second row cuts through signed zeros. The last three
                    # tokens are strict winners even in a tail shorter than k.
                    logits[:, 1, ::2] = -0.0
                    logits[:, 1, 1::2] = 0.0
                    logits[..., -3:-1] = torch.tensor([0.25, 0.5], device="cuda")
                logits[..., [0, 1, middle, last]] = torch.arange(
                    4, dtype=torch.float32, device="cuda"
                )
                hidden = (
                    torch.tensor([1.0, 1.5], device="cuda")
                    .reshape(2, 1, 1)
                    .expand(2, 2, 1)
                )
                anchors = torch.zeros(2, dtype=torch.long, device="cuda")
                args = (hidden, logits, anchors)
                reference_path, reference_ids, _ = reference.select(
                    *args, temperature=0
                )
                edge = to_edge(
                    torch.export.export(selector, args),
                    compile_config=EdgeCompileConfig(_check_ir_validity=False),
                ).exported_program()
                ReplaceEdgeOpWithTritonOpPass()(edge.graph_module)
                ids, scores, path = edge.module()(*args)
                torch.testing.assert_close(ids, reference_ids)
                # Owner zero has a genuine conditional tie on the first step.
                tied_row = scores[0, 0, 0]
                self.assertEqual(
                    set(ids[0, 0][tied_row == tied_row.max()].tolist()), {middle, last}
                )
                self.assertEqual(reference_path[1, 0].item(), middle)  # unique winner
                torch.testing.assert_close(path, reference_path)
