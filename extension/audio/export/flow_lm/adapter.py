# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
from abc import abstractmethod

from .. import transforms
from ..adapter import AudioAdapter, AudioExportBundle, TargetProfile
from ..mimi import MimiDecodeStep, mimi_state_spec, StatefulMimiDecode
from ..spec import Asset, ModelSpec
from . import native, rewrites
from .methods import prepare_methods, program_metadata
from .model import FlowLMModel
from .options import FlowLMOptions
from .step import FlowLMStep


class FlowLMAdapter(AudioAdapter[FlowLMModel, FlowLMOptions]):
    dense_xnnpack_convs = False

    spec: ModelSpec

    def package_assets(self, model, runtime: str) -> tuple[Asset, ...]:
        return self.spec.assets(runtime)

    def pte_text_embedding(self, model):
        return model.text_embedding

    @abstractmethod
    def manifest_fields(self, cfg, options, target): ...

    def prepare(
        self, model, target: TargetProfile, options: FlowLMOptions = FlowLMOptions()
    ):
        model = copy.deepcopy(model, {id(p): p for p in model.parameters()})
        model.to_half_split_rope()
        is_native = target.runtime == "ptn"
        stateful = is_native or target.backend == "cuda"
        metadata = program_metadata(model, stateful)
        bos = metadata.pop("bos_embeds")
        step_cls = native.NativeMimiDecodeStep if is_native else MimiDecodeStep
        step = step_cls(
            model.mimi, emb_mean=model.flow_lm.emb_mean, emb_std=model.flow_lm.emb_std
        )
        if is_native:
            text = native.text_embedding(model, bos)
            flow = native.NativeFlowLMStep(model, attention="sdpa").eval()
            mimi = native.mimi_decoder(step)
            metadata.update(
                num_mimi_state=metadata["num_mimi_state"] - 1,
                audio_bos_id=model.text_embedding.num_embeddings,
                model=model.family,
                dtype="fp32",
            )
            manifest = {}
        else:
            text = self.pte_text_embedding(model).eval()
            attention = (
                "custom_sdpa"
                if target.backend in ("portable", "xnnpack", "vulkan", "webgpu")
                else "sdpa"
            )
            flow = FlowLMStep(model, attention).eval()
            mimi = (StatefulMimiDecode(step) if stateful else step).eval()
            cfg = model.cfg
            manifest = {
                "dtype": "fp32",
                "quantize": None,
                "qlinear": None,
                "constant_tensors": {"bos_embeds": [1, 1, cfg.dim]},
                "mimi_state": [
                    [name, list(shape)] for name, shape in mimi_state_spec(cfg)
                ],
                **self.manifest_fields(cfg, options, target),
            }
        methods = prepare_methods(
            model,
            target,
            text_embed=text,
            flow_lm=flow,
            mimi_decode=mimi,
            stateful=stateful,
        )
        if not is_native:
            self.rewrite_modules(
                tuple(m.module for m in methods.values()), target, options
            )
        return AudioExportBundle(
            model.family,
            target,
            methods,
            metadata,
            constant_tensors={} if is_native else {"bos_embeds": bos},
            assets=self.package_assets(model, target.runtime),
            precision_types=(
                transforms.ConvTranspose1dAs2d,
                transforms.ConvTranspose1dAsConv1d,
                transforms.DepthwiseConvTranspose1dAsMul,
            ),
            manifest_extra=manifest,
            skip_dim_order=not is_native,
        )

    def rewrite_modules(self, modules, target, options):
        if options.webgpu_compat_ops:
            rewrites.use_webgpu_compat_ops(modules)
            return
        if target.backend in ("mlx", "vulkan"):
            transforms.decompose_elu(modules)
        dense = target.backend in ("mlx", "vulkan", "cuda")
        if dense or target.backend == "xnnpack":
            rewrites.depthwise_conv_transpose_as_mul(modules)
        if dense or (target.backend == "xnnpack" and self.dense_xnnpack_convs):
            rewrites.conv_transpose1d_as_conv1d(modules)
