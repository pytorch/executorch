# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Exports a toy transducer that counts instead of listening.

Each input frame holds the number of symbols emitted by the end of that frame.
The joint network returns the next symbol until that number is reached, then
blank (0). The tokenizer is not used to decode: the runner only needs one that
loads.
"""

import argparse
import struct
from pathlib import Path

import torch
from executorch.exir import to_edge
from torch.export import export


class Encoder(torch.nn.Module):
    def forward(self, mel, mel_len):
        return mel * 1.0, mel_len + 0


class DecoderStep(torch.nn.Module):
    def forward(self, token, h, c):
        count = h + (token > 0).to(h.dtype).reshape(1, 1, 1)
        return count * 1.0, count, c * 1.0


class Joint(torch.nn.Module):
    def forward(self, f_t, g_proj):
        token = torch.where(g_proj < f_t, g_proj + 1, torch.zeros_like(g_proj))
        duration_idx = torch.zeros_like(g_proj)
        return token.reshape(1).long(), duration_idx.reshape(1).long()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    def state():
        return torch.zeros(1, 1, 1)

    program = to_edge(
        {
            "encoder": export(Encoder(), (torch.zeros(1, 3, 1), torch.tensor([3]))),
            "decoder_step": export(
                DecoderStep(), (torch.tensor([[0]]), state(), state())
            ),
            "joint": export(Joint(), (state(), state())),
        },
        constant_methods={"blank_id": 0, "num_rnn_layers": 1, "pred_hidden": 1},
    ).to_executorch()
    (args.outdir / "transducer.pte").write_bytes(program.buffer)
    # llama2c format: vocab size, BOS, EOS, max token length. Missing entries of
    # the vocabulary are padded.
    (args.outdir / "tokenizer.bin").write_bytes(struct.pack("<4i", 4, 1, 2, 5))


if __name__ == "__main__":
    main()
