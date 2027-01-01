# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace

from ..adapter import AudioExportBundle


def configure_lowering(bundle: AudioExportBundle) -> AudioExportBundle:
    if bundle.target.runtime == "ptn":
        return bundle
    methods = bundle.methods.copy()
    if bundle.target.backend == "webgpu":
        methods["text_embed"] = replace(methods["text_embed"], portable=True)
    return replace(bundle, methods=methods, skip_dim_order=True)
