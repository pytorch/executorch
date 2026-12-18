# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Write portable vision-only programs whose ``vision_encoder`` has the inputs
of the dense-mask encoder, of the key-range encoder, or of neither, for runtime
tests that need the encoder's signature but no backend."""

import argparse
import os

import torch
from executorch.exir import to_edge


class _Encoder(torch.nn.Module):
    def forward(self, patches, *inputs):
        return patches.sum(dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    p = 4
    head = (
        torch.zeros(1, p, 1176),
        torch.zeros(1, p, 1536, dtype=torch.bfloat16),
        torch.zeros(p, 48),
        torch.zeros(p, 48),
        torch.arange(p),
        torch.arange(p),
    )
    pixel_perm = torch.arange(p)
    masks = (torch.ones(1, 1, p, p, dtype=torch.bool),) * 2
    key_ranges = (torch.zeros(p, 2, dtype=torch.int32),)
    for name, mask_inputs in (
        ("vision_masks", masks),
        ("vision_key_ranges", key_ranges),
        # Signatures with neither layout, which the runtime must refuse.
        ("vision_masks_8_inputs", masks[:1]),
        ("vision_key_ranges_9_inputs", key_ranges + masks[:1]),
        ("vision_7_inputs", ()),
    ):
        program = to_edge(
            {
                "vision_encoder": torch.export.export(
                    _Encoder(), (*head, *mask_inputs, pixel_perm)
                )
            }
        ).to_executorch()
        with open(os.path.join(args.output_dir, f"{name}.pte"), "wb") as f:
            program.write_to_file(f)


if __name__ == "__main__":
    main()
