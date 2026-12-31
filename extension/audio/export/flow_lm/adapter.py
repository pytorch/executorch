# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from abc import abstractmethod

import torch

from .. import transforms
from ..adapter import AudioAdapter, AudioExportBundle, TargetProfile
from ..spec import Asset, ModelSpec
from . import rewrites
from .lowering import configure_lowering
from .methods import prepare_methods, program_metadata
from .mimi_step import MimiDecodeStep
from .model import FlowLMModel
from .options import FlowLMOptions
from .package import configure_package
from .step import FlowLMStep


def _default_linear_filter(method: str, path: str) -> bool:
    return method == "flow_lm" and path.startswith(("layers.", "flow_net."))


class FlowLMAdapter(AudioAdapter[FlowLMModel, FlowLMOptions]):
    spec: ModelSpec
    step_type: type[FlowLMStep] = FlowLMStep

    def package_assets(self, model, options, runtime: str) -> tuple[Asset, ...]:
        return self.spec.assets(runtime)

    @abstractmethod
    def manifest_fields(self, cfg, options): ...

    def prepare(
        self, model, target: TargetProfile, options: FlowLMOptions | None = None
    ):
        options = options or self.spec.options({})
        model = copy.deepcopy(model, {id(p): p for p in model.parameters()})
        model.to_half_split_rope()
        with torch.no_grad():
            bos = model.flow_lm.bos_embeds().contiguous()
        modules = {
            "text_embed": model.text_embedding,
            "flow_lm": self.step_type(model),
            "mimi_decode": MimiDecodeStep(
                model.mimi,
                emb_mean=model.flow_lm.emb_mean,
                emb_std=model.flow_lm.emb_std,
            ),
        }
        if (voice := model.voice_embedding()) is not None:
            modules["voice_embed"] = voice
        rewrites.rewrite_modules(modules, target, options, bos)
        for module in modules.values():
            module.eval()
        bundle = AudioExportBundle(
            model.family,
            target,
            prepare_methods(model, **modules),
            program_metadata(model, modules["flow_lm"], modules["mimi_decode"]),
            assets=self.package_assets(model, options, target.runtime),
            precision_types=(
                transforms.ConvTranspose1dAs2d,
                transforms.ConvTranspose1dAsConv1d,
                transforms.DepthwiseConvTranspose1dAsMul,
            ),
            default_linear_filter=_default_linear_filter,
        )
        bundle = configure_package(
            bundle, model, bos, self.manifest_fields(model.cfg, options)
        )
        return configure_lowering(bundle)
