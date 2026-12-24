# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import csv
import io
import itertools
import json
import logging
import operator
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import Listener
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch
from zipfile import ZipFile

import torch
from executorch.backends.qualcomm._passes.qnn_pass_manager import (
    get_qnn_pass_manager_cls,
)
from executorch.backends.qualcomm.debugger.utils import (
    _HEXTIMATE_SUPPORTED_SOCS,
    _MIN_SDK_FOR_HEXTIMATE,
    estimate_htp_profile_result,
    generate_htp_profile_result,
)

from executorch.backends.qualcomm.export_utils import (
    get_backend_type,
    make_quantizer,
    setup_common_args_and_variables,
)
from executorch.backends.qualcomm.qnn_preprocess import DEFAULT_GRAPH_NAME, QnnBackend
from executorch.backends.qualcomm.quantizer.rules import Q_ANNOTATION_KEY
from executorch.backends.qualcomm.serialization.qc_schema import (
    HtpArch,
    QcomChipset,
    QnnExecuTorchBackendType,
    QnnExecuTorchHtpPerformanceMode,
)
from executorch.backends.qualcomm.serialization.qc_schema_serialize import (
    flatbuffer_to_option,
)

from executorch.backends.qualcomm.tests.utils import (
    capture_native_output,
    convert_pt2e,
    generate_context_binary,
    ModuleQConfig,
    prepare_pt2e,
    QuantDtype,
    TestQNN,
    validate_context_binary,
    validate_dlc,
)
from executorch.backends.qualcomm.utils import qnn_manager_lifecycle
from executorch.backends.qualcomm.utils.check_qnn_version import (
    is_qnn_sdk_version_greater_than,
    is_qnn_sdk_version_less_than,
)
from executorch.backends.qualcomm.utils.constants import (
    QCOM_ANNOTATION,
    QCOM_MODULE,
    QCOM_PASS_ACTIVATE_KEY,
    QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY,
    QCOM_QUANT_ATTRS_MAP,
    QCOM_QUANT_DTYPE,
    QCOM_SAMPLE_INPUTS,
    QCOM_TENSOR_NAME,
)
from executorch.backends.qualcomm.utils.utils import (
    capture_program,
    dump_context_from_pte,
    from_context_binary,
    generate_gpu_compiler_spec,
    generate_htp_compiler_spec,
    generate_lpai_compiler_spec,
    generate_qnn_executorch_compiler_spec,
    PyQnnManagerAdaptor,
    rewrite_prepared_observer,
    skip_annotation,
    to_edge_transform_and_lower_to_qnn,
    update_spill_fill_size,
)

from executorch.backends.qualcomm.tests.models import *  # noqa: F403
import os
import random

from collections import defaultdict, namedtuple
from typing import List

from executorch.backends.qualcomm._passes import FoldQDQ, TagQuantIO
from executorch.backends.qualcomm.builders.node_visitor_manager import get_node_visitors
from executorch.backends.qualcomm.debugger.utils import DrawGraph
from executorch.backends.qualcomm.tests.rework.src.fcb_utils import (
    fcb_target_socs,
    lower_fcb_weight_sharing_model,
    make_fcb_weight_sharing_model,
    make_fcb_weight_sharing_specs,
)
from executorch.examples.models.deeplab_v3 import DeepLabV3ResNet101Model
from executorch.examples.models.edsr import EdsrModel
from executorch.examples.models.inception_v3 import InceptionV3Model
from executorch.examples.models.inception_v4 import InceptionV4Model

# from executorch.examples.models.mobilebert import MobileBertModelExample
from executorch.examples.models.mobilenet_v2 import MV2Model
from executorch.examples.models.mobilenet_v3 import MV3Model
from executorch.examples.models.torchvision_vit.model import TorchVisionViTModel

from executorch.examples.models.wav2letter import Wav2LetterModel
from executorch.exir import to_edge
from executorch.exir.backend.backend_api import disable_validation, to_backend
from executorch.exir.backend.backend_details import PreprocessResult
from executorch.exir.debug_handle_utils import DEBUG_HANDLE_KEY
from torchao.quantization.pt2e.quantizer import SharedQuantizationSpec


class TestQNNDebuggerProfilePublicApis(unittest.TestCase):
    def test_estimate_htp_profile_result_rejects_unsupported_soc_before_pte(self):
        with self.assertRaisesRegex(
            AssertionError,
            "hextimate currently supports only.*SA8540.*SA8255.*QCS9100.*SA8797",
        ):
            estimate_htp_profile_result(
                artifact_dir="/path/that/must/not/be/read",
                soc_id=QcomChipset.SM8650,
                pte_path="/path/that/must/not/be/read/model.pte",
            )


class TestQNNFloatingPointOperator(TestQNN):
    def setUp(self):
        match get_backend_type(self.backend):
            case QnnExecuTorchBackendType.kHtpBackend:
                backend_options = generate_htp_compiler_spec(use_fp16=True)
            case QnnExecuTorchBackendType.kGpuBackend:
                backend_options = generate_gpu_compiler_spec()
            case _:
                raise ValueError("Backend is not implemented yet")

        TestQNN.atol = 1e-1
        TestQNN.rtol = 1e-1
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            debug=False,
            saver=False,
            online_prepare=TestQNN.online_prepare,
            dump_intermediate_outputs=False,
            profile_level=TestQNN.profile_level,
            shared_buffer=TestQNN.shared_buffer,
        )

    def test_qnn_backend_abs(self):
        module = Abs()  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_acos(self):
        test_comb = [
            {
                QCOM_MODULE: [Acos()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.rand(3, 4) * 2 - 1,)],
            },
            {
                QCOM_MODULE: [AcosMultiNode()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([0.0, 0.5, -0.5, 1.0, -1.0]),
                        torch.tensor([0.1, -0.1, 0.9, -0.9, 0.0]),
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_acosh(self):
        module = Acosh()  # noqa: F405
        sample_input = (torch.tensor([1.0, 1.5, 2.0, 3.0, 5.0, 10.0]).reshape(2, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_adaptive_avg_pool1d(self):
        module = AdaptiveAvgPool1D()  # noqa: F405
        sample_input = (torch.randn(1, 512, 7),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_adaptive_avg_pool2d(self):
        module = AdaptiveAvgPool2D()  # noqa: F405
        sample_input = (torch.randn(1, 512, 7, 7),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_adaptive_avg_pool3d(self):
        # NOTE: Support the cases mod(input_dhw, output_dhw) = 0
        modules = [
            AdaptiveAvgPool3D((2, 2, 2)),  # noqa: F405
            AdaptiveAvgPool3D((8)),  # noqa: F405
            AdaptiveAvgPool3D((2, None, None)),  # noqa: F405
        ]
        sample_inputs = [
            (torch.randn(1, 512, 16, 8, 16),),
        ]
        for j in range(len(sample_inputs)):
            for i, module in enumerate(modules):
                with self.subTest(i=i):
                    self.lower_module_and_test_output(module, sample_inputs[j])

    def test_qnn_backend_adaptive_max_pool2d(self):
        sample_input = (torch.randn(1, 512, 24, 24),)
        # NOTE: Currently, we only support the return_indices is False and default is False.
        # NOTE: Currently, we only support the case mod(in_w, out_w)=0 and mod(in_h, out_h)=0.
        modules = [
            AdaptiveMaxPool2D((1, 1), False),  # noqa: F405
            AdaptiveMaxPool2D((4, 4)),  # noqa: F405
            AdaptiveMaxPool2D((24, 24)),  # noqa: F405
            AdaptiveMaxPool2D((None, 4)),  # noqa: F405
            AdaptiveMaxPool2D((12, None)),  # noqa: F405
        ]
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_addmm(self):
        test_comb = [
            {
                QCOM_MODULE: [AddMM()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(8), torch.randn(4, 3), torch.randn(3, 8)),
                ],
            },
            {
                QCOM_MODULE: [AddMM(alpha=2, beta=3)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(8), torch.randn(4, 3), torch.randn(3, 8)),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_alias(self):
        module = Alias()  # noqa: F405
        sample_input = (torch.randn(1, 10),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_amax(self):
        modules = [
            AMax(dim=1, keepdim=False),  # noqa: F405
            AMax(dim=1, keepdim=True),  # noqa: F405
            AMax(),  # noqa: F405
        ]
        sample_input = (torch.randn(4, 4),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_amax_conv(self):
        sample_input = (torch.randn(2, 3, 64, 64),)  # [batch, channels, height, width]
        module = AMaxFollowingConv2D(  # noqa: F405
            in_channels=3, out_channels=16, kernel_size=3, dim=-1, keepdim=False
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_amin(self):
        modules = [
            AMin(dim=1, keepdim=False),  # noqa: F405
            AMin(dim=1, keepdim=True),  # noqa: F405
            AMin(),  # noqa: F405
        ]
        sample_input = (torch.randn(4, 4),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_any(self):
        modules = [Any(), Any(dim=[0, 1]), Any(dim=1, keepdim=True)]  # noqa: F405
        sample_input = (torch.randn(3, 3, 3) > 0,)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_arange(self):
        modules = [
            Arange(start=1, end=11, step=1, dtype=torch.int32),  # noqa: F405
        ]
        sample_input = (torch.randn(10),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_argmax(self):
        test_cases = [
            {
                QCOM_MODULE: Argmax(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(16, 3, 4, 4),),
            },
            {
                QCOM_MODULE: Argmax(dim=0, keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(16, 3, 4, 4),),
            },
            {
                QCOM_MODULE: Argmax(dim=1, keepdim=False),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(8, 5),),
            },
            {
                QCOM_MODULE: Argmax(dim=None, keepdim=False),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.tensor([5.0]),),
            },
            {
                QCOM_MODULE: Argmax(dim=2, keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(2, 3, 4),),
            },
        ]

        for i, case in enumerate(test_cases):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    case[QCOM_MODULE], case[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_argmin(self):
        test_cases = [
            {
                QCOM_MODULE: Argmin(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(16, 3, 4, 4),),
            },
            {
                QCOM_MODULE: Argmin(dim=0, keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(16, 3, 4, 4),),
            },
            {
                QCOM_MODULE: Argmin(dim=1, keepdim=False),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(8, 5),),
            },
            {
                QCOM_MODULE: Argmin(dim=None, keepdim=False),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.tensor([5.0]),),
            },
            {
                QCOM_MODULE: Argmin(dim=2, keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(2, 3, 4),),
            },
        ]

        for i, case in enumerate(test_cases):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    case[QCOM_MODULE], case[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_as_strided(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    AsStrided(  # noqa: F405
                        size=[2, 2], stride=[4, 1], storage_offset=0
                    ),
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(4, 4),)],
            },
            {
                QCOM_MODULE: [
                    AsStrided(  # noqa: F405
                        size=[2, 3], stride=[6, 2], storage_offset=1
                    ),
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(4, 4),)],
            },
            {
                QCOM_MODULE: [
                    AsStrided(  # noqa: F405
                        size=[3, 4], stride=[1, 3], storage_offset=0
                    ),
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(3, 4),)],
            },
            {
                QCOM_MODULE: [
                    AsStrided(size=[4], stride=[2], storage_offset=0),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(8),)],
            },
            {
                QCOM_MODULE: [
                    AsStrided(  # noqa: F405
                        size=[2, 2, 2], stride=[8, 4, 1], storage_offset=0
                    ),
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(16),)],
            },
        ]
        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_asinh(self):
        module = Asinh()  # noqa: F405
        sample_input = (torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]).reshape(2, 3),)
        self.lower_module_and_test_output(module, sample_input)

    @unittest.expectedFailure
    def test_qnn_backend_asin(self):
        sample_input = (torch.rand(3, 4) * 2 - 1,)
        module = Asin()  # noqa: F405
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_atan(self):
        sample_input = (torch.randn(3, 4),)
        module = Atan()  # noqa: F405
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_atan2(self):
        test_comb = [
            {
                QCOM_MODULE: [Atan2()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor(
                            [1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 0.0], dtype=torch.float32
                        ),
                        torch.tensor(
                            [1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32
                        ),
                    ),
                    (
                        torch.tensor([1, 1, -1, -1, 1, -1, 0], dtype=torch.int32),
                        torch.tensor([1, -1, -1, 1, 0, 0, 0], dtype=torch.int32),
                    ),
                ],
            },
            {
                QCOM_MODULE: [Atan2MultiNode()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([1.0, -1.0, 1.0, -1.0]),
                        torch.tensor([1.0, -1.0, -1.0, 1.0]),
                        torch.tensor([1.0, -1.0, 1.0, -1.0]),
                        torch.tensor([-1.0, 1.0, 0.0, 0.0]),
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_atanh(self):
        module = Atanh()  # noqa: F405
        sample_input = (torch.tensor([-0.9, -0.5, -0.1, 0.1, 0.5, 0.9]).reshape(2, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_avg_pool1d(self):
        module = AvgPool1D()  # noqa: F405
        sample_input = (torch.randn(1, 512, 7),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_avg_pool2d(self):
        modules = [
            AvgPoolModule((2, 2), (1, 1), (1, 1), False),  # noqa: F405
            # AvgPoolModule((1280, 1280), (1280, 1280), (0, 0), True),  # noqa: F405
            # AvgPoolModule((1280, 1280), (1280, 1280), (320, 320), True),  # noqa: F405
        ]  # noqa: F405
        sample_inputs = [
            (torch.randn(1, 3, 2, 2),),
            # (torch.randn(1, 1280, 7, 7),),
            # (torch.randn(1, 1280, 7, 7),),
        ]
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_inputs[i])

    def test_qnn_backend_avg_pool3d(self):
        # NOTE: Support the cases mod(input_dhw, filter_dhw) = 0
        # NOTE: The pad should be at most half of effective kernel size.
        modules = [
            AvgPool3d((8), (2), (1), True, True),  # noqa: F405
            AvgPool3d((8), (2), (1), True, False),  # noqa: F405
            AvgPool3d((8), (2), (1), False, False),  # noqa: F405
            AvgPool3d((16, 16, 16), (4, 4, 4), (1, 1, 1), False, True),  # noqa: F405
            AvgPool3d((8, 8, 8), (2, 2, 2), (1, 1, 1), True, True),  # noqa: F405
            AvgPool3d((12, 12, 12), (4, 6, 2), (0, 0, 0), True, True),  # noqa: F405
        ]
        sample_inputs = [
            (torch.randn(1, 3, 64, 48, 32),),
        ]
        for j in range(len(sample_inputs)):
            for i, module in enumerate(modules):
                with self.subTest(i=i):
                    self.lower_module_and_test_output(module, sample_inputs[j])

    def test_qnn_backend_batch_norm(self):
        modules = [BatchNorm(32), BatchNorm(32, False)]  # noqa: F405
        sample_input = (torch.randn([4, 32, 16, 16]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_bmm(self):
        module = Bmm()  # noqa: F405
        torch.manual_seed(8)
        sample_input = (torch.randn([4, 8, 32]), torch.randn([4, 32, 8]))
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cast(self):
        modules = [
            Cast(),  # noqa: F405
            CastMultiUsers(),  # noqa: F405
            CastToFloat(),  # noqa: F405
            CastToFloat(torch.float16),  # noqa: F405
        ]
        sample_inputs = [
            (10 * torch.rand((9, 4, 5, 3)),),
            (torch.randint(0, 3, size=(3, 3)), torch.randn(3, 3)),
            (torch.arange(256, dtype=torch.uint8).reshape(16, 16),),
            (torch.arange(256, dtype=torch.uint8).reshape(16, 16),),
        ]
        for i, (module, sample_input) in enumerate(zip(modules, sample_inputs)):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

        # HTP cannot compile an int64 Cast above rank 4, so it stays on CPU.
        with self.subTest(msg="rank5_int64"):
            self.lower_module_and_test_output(
                CastToLong(),  # noqa: F405
                (torch.randint(-30000, 30000, (2, 2, 3, 4, 5), dtype=torch.int32),),
                expected_partitions=0,
            )

    def test_qnn_backend_cat(self):
        modules = [Cat2(), Cat3(), Cat4(), Cat5(), CatBoolConstant()]  # noqa: F405
        sample_input = (torch.randn(1, 1, 2, 2), torch.randn(1, 1, 4, 2))
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cdist(self):
        module = CDist()  # noqa: F405
        sample_input = (
            torch.randn(1, 125, 256),
            torch.randn(1, 2048, 256),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cdist_forward(self):
        module = CDistForward()  # noqa: F405
        sample_input = (
            torch.randn(1, 125, 256),
            torch.randn(1, 2048, 256),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pdist(self):
        module = PDist()  # noqa: F405
        sample_input = (torch.randn(8, 64),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pdist_forward(self):
        module = PDistForward()  # noqa: F405
        sample_input = (torch.randn(8, 64),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_channel_shuffle(self):
        module = ChannelShuffle(2)  # noqa: F405
        sample_input = (torch.randn(1, 4, 3, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_chunk_single(self):
        module = Chunk()  # noqa: F405
        sample_input = (torch.randn(1, 1, 4, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_clamp(self):
        modules = [Clamp(), ClampMin(1e-10), ClampMax(1e10)]  # noqa: F405
        sample_input = (torch.randn((9, 4, 5, 3)),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_constant_graph_outputs(self):
        module = ConstantGraphOutputs()  # noqa: F405
        sample_input = (torch.randn(2, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv1d(self):
        modules = [Conv1dSequential(), Conv1dSequential(bias=False)]  # noqa: F405
        sample_input = (torch.randn([1, 1, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_conv1d_batch_norm(self):
        modules = [Conv1dBn(), Conv1dBn(bias=False)]  # noqa: F405
        sample_input = (torch.randn([1, 2048, 858]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)
                self.assert_batch_norm_folded(module, sample_input)

    def test_qnn_backend_conv2d(self):
        modules = [Conv2dSequential(), Conv2dSequential(bias=False)]  # noqa: F405
        sample_input = (torch.randn([1, 1, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv_backward(self):
        if get_backend_type(self.backend) != QnnExecuTorchBackendType.kHtpBackend:
            self.skipTest("convolution_backward is only supported on HTP")
        option = flatbuffer_to_option(self.compiler_specs[0].value)
        if option.soc_info.htp_info.htp_arch < HtpArch.V69:
            self.skipTest("convolution_backward requires HTP V69 or later")
        module = ConvBackward()  # noqa: F405
        sample_input = (torch.randn(1, 4, 4, 4), torch.randn(1, 3, 8, 8))
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_channel_last(self):
        modules = [
            Conv2dSequential(channel_last=True),  # noqa: F405
            Conv2dSequential(bias=False, channel_last=True),  # noqa: F405
        ]
        sample_input = (torch.randn([1, 1, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv3d_sequential(self):
        modules = [Conv3dSequential(), Conv3dSequential(bias=False)]  # noqa: F405
        sample_input = (torch.randn([2, 1, 10, 32, 32]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv_transpose1d(self):
        modules = [
            ConvTranspose1dSingle(),  # noqa: F405
            ConvTranspose1dSingle(bias=False),  # noqa: F405
            ConvTranspose1dSingle(dilation=2),  # noqa: F405
            ConvTranspose1dSingle(  # noqa: F405
                bias=False,
                kernel_size=2,
                stride=1,
                padding=2,
                dilation=2,
            ),
            ConvTranspose1dSingle(  # noqa: F405
                kernel_size=2,
                stride=1,
                padding=2,
            ),
        ]
        sample_input = (torch.randn([1, 1, 16]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv_transpose2d(self):
        test_comb = [
            {
                QCOM_MODULE: [ConvTranspose2dSingle()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 1, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [ConvTranspose2dSingle(bias=False)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 1, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [
                    ConvTranspose2dSingle(  # noqa: F405
                        in_channels=2,
                        out_channels=3,
                        dilation=2,
                        kernel_size=3,
                        stride=2,
                    )
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 2, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [
                    ConvTranspose2dSingle(  # noqa: F405
                        in_channels=2,
                        out_channels=3,
                        dilation=(2, 3),
                        kernel_size=3,
                        stride=2,
                    )
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 2, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [
                    ConvTranspose2dSingle(  # noqa: F405
                        in_channels=2,
                        out_channels=3,
                        dilation=(2, 1),
                        kernel_size=3,
                        stride=2,
                    )
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 2, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [
                    ConvTranspose2dSingle(  # noqa: F405
                        in_channels=2,
                        out_channels=3,
                        dilation=(2, 1),
                        kernel_size=3,
                        stride=2,
                    )
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 2, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [
                    ConvTranspose2dSingle(  # noqa: F405
                        in_channels=6,
                        out_channels=6,
                        kernel_size=3,
                        padding=0,
                        groups=2,
                    )
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(4, 6, 16, 16),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv_transpose2d_batch_norm(self):
        torch.manual_seed(0)
        cases = (
            (8, 8, 1, True, 1),
            (4, 8, 1, True, 1),
            (8, 4, 1, False, 1),
            (8, 12, 2, True, 1),
            (8, 8, 8, True, 1),
            (4, 8, 1, True, 2),
        )
        for in_channels, out_channels, groups, bias, dilation in cases:
            with self.subTest(
                in_channels=in_channels,
                out_channels=out_channels,
                groups=groups,
                bias=bias,
                dilation=dilation,
            ):
                module = ConvTranspose2dBatchNorm(  # noqa: F405
                    in_channels=in_channels,
                    out_channels=out_channels,
                    groups=groups,
                    bias=bias,
                    dilation=dilation,
                )
                sample_input = (torch.randn(1, in_channels, 8, 8),)
                self.lower_module_and_test_output(module, sample_input)
                self.assert_batch_norm_folded(module, sample_input)

    def test_qnn_backend_conv_transpose1d_batch_norm(self):
        torch.manual_seed(0)
        module = ConvTranspose1dBatchNorm()  # noqa: F405
        sample_input = (torch.randn(1, 4, 8),)
        self.lower_module_and_test_output(module, sample_input)
        self.assert_batch_norm_folded(module, sample_input)

    def test_qnn_backend_conv_transpose3d_batch_norm(self):
        torch.manual_seed(0)
        module = ConvTranspose3dBatchNorm()  # noqa: F405
        sample_input = (torch.randn(1, 4, 6, 6, 6),)
        self.lower_module_and_test_output(module, sample_input)
        self.assert_batch_norm_folded(module, sample_input)

    def test_qnn_backend_conv_transpose3d(self):
        modules = [
            ConvTranspose3dSingle(),  # noqa: F405
            ConvTranspose3dSingle(bias=False),  # noqa: F405
            ConvTranspose3dSingle(dilation=2),  # noqa: F405
            ConvTranspose3dSingle(dilation=(3, 2, 3)),  # noqa: F405
        ]
        sample_input = (torch.randn([1, 1, 3, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cos(self):
        module = Cos()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cosh(self):
        module = Cosh()  # noqa: F405
        sample_input = (torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]).reshape(2, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cumsum(self):
        sample_input = ()
        test_comb = [
            {
                QCOM_MODULE: [CumSum()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(4),),
                    (torch.randint(0, 10, size=(4,)),),
                ],
            }
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_diagonal(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    Diagonal(),  # noqa: F405
                    Diagonal(offset=1),  # noqa: F405
                    Diagonal(offset=-1),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(4, 4),)],
            },
            {
                QCOM_MODULE: [
                    Diagonal(),  # noqa: F405
                    Diagonal(offset=1),  # noqa: F405
                    Diagonal(offset=-1),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(3, 5),)],
            },
            {
                QCOM_MODULE: [
                    Diagonal(offset=0, dim1=1, dim2=2),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 4, 4),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_div_mode(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    DivMode(rounding_mode=None),  # noqa: F405
                    DivMode(rounding_mode="trunc"),  # noqa: F405
                    DivMode(rounding_mode="floor"),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([7.0, 5.0, -3.0, 8.0, 1.0, 9.0]).reshape(2, 3),
                        torch.tensor([2.0, 3.0, 2.0, 5.0, 4.0, 2.0]).reshape(2, 3),
                    ),
                ],
            },
            {
                QCOM_MODULE: [DivMode(rounding_mode="floor")],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.randint(-30000, 30000, (2, 3)),
                        torch.tensor([80, -7, 3, 100, 9, -80]).reshape(2, 3),
                    ),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

        # HTP's Mod and int64 Cast stop at rank 4, so all of it stays on CPU.
        rank5 = (2, 2, 3, 4, 5)
        with self.subTest(msg="rank5"):
            self.lower_module_and_test_output(
                DivMode(rounding_mode="floor"),  # noqa: F405
                (
                    torch.randint(-30000, 30000, rank5),
                    torch.full(rank5, -7),
                ),
                expected_partitions=0,
            )

    def test_qnn_backend_div_scalar_mode(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    DivScalarMode(scalar=2.0, rounding_mode="trunc"),  # noqa: F405
                    DivScalarMode(scalar=3.0, rounding_mode="floor"),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.tensor([7.0, 5.0, -3.0, 8.0, 1.0, 9.0]).reshape(2, 3),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_einsum_outer_product(self):
        module = EinsumOuterProduct()  # noqa: F405
        x = torch.randn(5)
        y = torch.randn(4)
        sample_input = (
            x,
            y,
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_einsum_bilinear(self):
        module = EinsumBilinear()  # noqa: F405
        bn = torch.randn(2, 5)
        anm = torch.randn(3, 5, 4)
        bm = torch.randn(2, 4)
        sample_input = (
            bn,
            anm,
            bm,
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_add(self):
        test_comb = [
            {
                QCOM_MODULE: [Add()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(2, 5, 1, 3), torch.randn(2, 5, 1, 3)),
                    (torch.randn([2, 5, 1, 3]), torch.randn([4, 1])),
                ],
            },
            {
                QCOM_MODULE: [AddConstantFloat()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [
                    AddConstantLong(),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randint(0, 10, size=(2, 3)),)],
            },
            {
                QCOM_MODULE: [
                    AddAlpha(alpha=2),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([[1.2, 1.3, 1.4]]),
                        torch.tensor([[0.8, 1.6, 0.2]]),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    AddAlphaConstant(alpha=2, constant_first=True),  # noqa: F405
                    AddAlphaConstant(alpha=2, constant_first=False),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.tensor([[1.2, 1.3, 1.4]]),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_and(self):
        module = And(torch.tensor(1.7), torch.tensor(0.2))  # noqa: F405
        sample_input = (
            torch.tensor([1, 0, 1, 0], dtype=torch.bool),
            torch.tensor([1, 1, 0, 0], dtype=torch.bool),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_ceil(self):
        torch.manual_seed(8)
        module = Ceil()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_div(self):
        eps = 1e-03
        torch.manual_seed(8)
        test_comb = [
            {
                QCOM_MODULE: [Div()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(2, 5, 1, 3), eps + torch.randn(2, 5, 1, 3)),
                    (torch.randn([2, 5, 1, 3]), eps + torch.randn([4, 1])),
                ],
            },
            {
                QCOM_MODULE: [DivConstantFloat()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_mul(self):
        test_comb = [
            {
                QCOM_MODULE: [Mul()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(2, 5, 1, 3), torch.randn(2, 5, 1, 3)),
                    (torch.randn([2, 5, 1, 3]), torch.randn([4, 1])),
                ],
            },
            {
                QCOM_MODULE: [MulConstantFloat()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [MulScalar()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_or(self):
        test_comb = [
            {
                QCOM_MODULE: OrBitWise(  # noqa: F405
                    torch.tensor(1.7), torch.tensor(0.2)
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([1, 0, 1, 0], dtype=torch.bool),
                    torch.tensor([1, 1, 0, 0], dtype=torch.bool),
                ),
            },
            {
                QCOM_MODULE: OrOperator(  # noqa: F405
                    torch.tensor(1.5), torch.tensor(-1.2)
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.full((3, 3), 1).triu(),
                    torch.full((3, 3), 1).tril(diagonal=0),
                ),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_element_wise_sqrt(self):
        modules = [Sqrt(), SqrtConstant()]  # noqa: F405
        for i, module in enumerate(modules):
            sample_input = (torch.rand([3, 1]),)
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_sub(self):
        test_comb = [
            {
                QCOM_MODULE: [Sub()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(2, 5, 1, 3), torch.randn(2, 5, 1, 3)),
                    (torch.randn([2, 5, 1, 3]), torch.randn([4, 1])),
                ],
            },
            {
                QCOM_MODULE: [SubConstantFloat()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [
                    SubAlpha(alpha=2),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([[1.2, 1.3, 1.4]]),
                        torch.tensor([[0.8, 1.6, 0.2]]),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    SubAlphaConstant(alpha=2, constant_first=True),  # noqa: F405
                    SubAlphaConstant(alpha=2, constant_first=False),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.tensor([[1.2, 1.3, 1.4]]),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_elu(self):
        module = Elu()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_embedding(self):
        module = Embedding()  # noqa: F405
        sample_input = (torch.Tensor([[1, 2, 4, 5], [4, 3, 2, 9]]).to(torch.int32),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_empty(self):
        module = EmptyMemoryFormat()  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_empty_strided(self):
        module = EmptyStrided((2, 3), (1, 2))  # noqa: F405
        sample_input = (torch.randn(2, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_equal(self):
        test_comb = [
            {
                QCOM_MODULE: Equal(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: EqualConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_expand(self):
        modules = [ExpandAs(), ExpandCopy()]  # noqa: F405
        sample_inputs = [
            (torch.randn([3, 1]),),
            (torch.randn([4]),),
        ]
        index = 0
        for module in modules:
            for sample_input in sample_inputs:
                with self.subTest(i=index):
                    index += 1
                    self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_expm1(self):
        sample_input = (torch.randn(3, 4, 5),)
        module = ExpM1()  # noqa: F405
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_fp16a8w_conv2d(self):
        # fp16a8w: FP16 activation + INT8 weight; weight kernel must be [1,1],
        # in channel must be multiple of 32/bw = 4
        modules = [
            Conv2dSingle(  # noqa: F405
                in_channel=4, out_channel=4, kernel_size=1, padding=0
            ),
            Conv2dSingle(  # noqa: F405
                in_channel=4, out_channel=4, kernel_size=1, padding=0, bias=False
            ),
        ]
        sample_input = (torch.randn([1, 4, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    module, sample_input, quant_dtype=QuantDtype.use_fp16a8w
                )
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_fp16a8w_conv2d_cpu_fallback(self):
        # the HTP rejects the fp16a8w 3x3 conv, which then runs in fp16 on CPU
        module = torch.nn.Sequential(
            torch.nn.Conv2d(8, 16, 1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(16, 16, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(16, 8, 1),
        ).eval()
        sample_input = (torch.randn([1, 8, 16, 16]),)
        module = self.get_qdq_module(
            module, sample_input, quant_dtype=QuantDtype.use_fp16a8w
        )
        self.lower_module_and_test_output(module, sample_input, expected_partitions=2)

    def test_qnn_backend_fp16a8w_conv2d_qat(self):
        # fp16a8w QAT: FP16 activation + INT8 weight; weight kernel must be [1,1]
        # QAT fake quantize (FusedMovingAvgObsFakeQuantize) requires float32 tensors,
        # in channel must be multiple of 32/bw = 4
        modules = [
            Conv2dSingle(  # noqa: F405
                in_channel=4, out_channel=4, kernel_size=1, padding=0
            ),
            Conv2dSingle(  # noqa: F405
                in_channel=4, out_channel=4, kernel_size=1, padding=0, bias=False
            ),
        ]
        sample_input = (torch.randn([1, 4, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                # QAT in float32
                prepared = self.get_prepared_qat_module(
                    module, sample_input, quant_dtype=QuantDtype.use_fp16a8w
                )
                module = self.get_converted_sgd_trained_module(
                    module, prepared, sample_input
                )
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_fp16a8w_linear(self):
        # fp16a8w: FP16 activation + INT8 weight for linear (per-channel weight quantization)
        modules = [Linear(), Linear(use_bias=False)]  # noqa: F405
        sample_input = (torch.randn([1, 512]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    module,
                    sample_input,
                    quant_dtype=QuantDtype.use_fp16a8w,
                    is_linear_per_channel=True,
                )
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_fp16a8w_simple_model(self):
        module = SimpleModel(kernel_size=1)  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(
            module,
            sample_input,
            quant_dtype=QuantDtype.use_fp16a8w,
            is_linear_per_channel=True,
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_fp16a8w_fp16_simple_model(self):
        module = SimpleModel(kernel_size=1).to(torch.float16)  # noqa: F405
        sample_input = (
            torch.ones(1, 32, 28, 28, dtype=torch.float16),
            torch.ones(1, 32, 28, 28, dtype=torch.float16),
        )
        module = self.get_qdq_module(
            module,
            sample_input,
            quant_dtype=QuantDtype.use_fp16a8w,
            is_linear_per_channel=True,
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_fill(self):
        module = Fill(3.14)  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_flip(self):
        sample_input = (torch.randn(3, 4, 5, 6),)
        module = Flip()  # noqa: F405
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_float64(self):
        module = Float64Math()  # noqa: F405
        sample_input = (torch.linspace(0, 1, 8),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_floor(self):
        sample_input = (torch.randn(3, 4),)
        module = Floor()  # noqa: F405
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_floor_divide(self):
        eps = 1e-03
        test_comb = [
            {
                QCOM_MODULE: [FloorDiv()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randint(-100, 100, (10, 10)), torch.full((10, 10), 3)),
                    (
                        torch.randint(-100, 100, (10, 10)).float(),
                        torch.full((10, 10), 2.5),
                    ),
                    (torch.randint(-1000, 1000, (10, 10)), torch.full((10, 10), 100)),
                    (torch.randint(0, 24000, (300,)), torch.full((300,), 80)),
                    (torch.randint(-30000, 30000, (10, 10)), torch.full((10, 10), -7)),
                    (torch.tensor([10]), torch.arange(1, 5)),  # Failed
                    (torch.arange(-10, 10), torch.tensor([2])),
                    (torch.randint(-100, 100, (20,)), torch.full((20,), 2)),
                    (torch.randint(-100, 100, (5, 10)), torch.full((5, 10), 2)),
                    (torch.randint(-100, 100, (3, 4, 5)), torch.full((3, 4, 5), 2)),
                    (
                        torch.randint(-100, 100, (2, 3, 4, 5)),
                        torch.full((2, 3, 4, 5), 2),
                    ),
                    (torch.randn(2, 5, 1, 3), eps + torch.randn(2, 5, 1, 3)),
                    (torch.randn([2, 5, 1, 3]), eps + torch.randn([4, 1])),
                ],
            },
            {
                QCOM_MODULE: [FloorDivConstantFloat()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [
                    FloorDivConstantInt(),  # noqa: F405
                    FloorDivConstantInt(constant=-4),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randint(-24000, 24000, (300,)),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

        # HTP's Mod and int64 Cast stop at rank 4, so all of it stays on CPU.
        rank5 = (2, 2, 3, 4, 5)
        with self.subTest(msg="rank5"):
            self.lower_module_and_test_output(
                FloorDiv(),  # noqa: F405
                (
                    torch.randint(-30000, 30000, rank5),
                    torch.full(rank5, -7),
                ),
                expected_partitions=0,
            )

    def test_qnn_backend_fold(self):
        sample_input = (torch.randn(3, 512, 256),)
        module = Fold()  # noqa: F405
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_full(self):
        shape = (1, 2, 3, 4)
        module = Full(0.5, shape)  # noqa: F405
        sample_input = (torch.randn(shape),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_full_like(self):
        module = FullLike(0.5)  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_full_like_shape_only(self):
        sample_input = (torch.randn(2, 3), torch.randn(2, 3))
        module = FullLikeShapeOnly()  # noqa: F405
        self.lower_module_and_test_output(module, sample_input)
        # I64toI32 would cast an int64 full to int32 and wrap this fill.
        module = FullLikeShapeOnly(fill=2**40, dtype=torch.int64)  # noqa: F405
        self.lower_module_and_test_output(module, sample_input)
        # A full alone reads nothing at runtime, so HTP leaves it on CPU.
        is_htp = get_backend_type(self.backend) == QnnExecuTorchBackendType.kHtpBackend
        module = FullLikeShapeOnly(scale_y=False)  # noqa: F405
        self.lower_module_and_test_output(
            module, sample_input, expected_partitions=0 if is_htp else 1
        )

    def test_qnn_backend_gather(self):
        modules = [
            Gather(),  # noqa: F405
            # TODO: resolve accuracy problem
            # GatherArgmin(),  # noqa: F405
            # TODO: There is a accuracy regression after 2.37
            # GatherWhere(),  # noqa: F405
        ]
        # shape = (2, 2, 3, 4)
        sample_inputs = [
            (
                torch.arange(128, dtype=torch.float32).view(64, 2),
                torch.ones(64, 2, dtype=torch.int64),
            ),
            # (torch.arange(128, dtype=torch.float32).view(64, 2),),
            # (torch.randn(shape), torch.randn(shape)),
        ]
        for i, (module, sample_input) in enumerate(zip(modules, sample_inputs)):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_gelu(self):
        module = Gelu()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_grid_sampler(self):
        # NOTE: The grid_sampler 3d version is not supported in fp16.
        modes = ["bilinear", "nearest"]
        padding_modes = ["zeros", "border", "reflection"]
        align_corners = [False, True]
        grid_samples = [
            GridSample(mode, pad, align)  # noqa: F405
            for mode, pad, align in itertools.product(
                modes, padding_modes, align_corners
            )
        ]
        sample_inputs = [
            (
                torch.randn(1, 12, 14, 14),
                torch.randn(1, 3, 3, 2),
            ),  # for grid_sampler 2d
        ]

        for j in range(len(sample_inputs)):
            for i, module in enumerate(grid_samples):
                with self.subTest(i=i, j=j, module=module):
                    self.lower_module_and_test_output(module, sample_inputs[j])

    def test_qnn_backend_glu(self):
        modules = [torch.nn.GLU(), torch.nn.GLU(dim=0)]
        sample_input = (torch.randn(2, 5, 1, 4),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_greater_equal(self):
        test_comb = [
            {
                QCOM_MODULE: GreaterEqual(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: GreaterEqualConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_greater_than(self):
        test_comb = [
            {
                QCOM_MODULE: GreaterThan(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: GreaterThanConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_group_norm(self):
        modules = [GroupNorm(), GroupNorm(bias=False)]  # noqa: F405
        sample_input = (torch.randn(3, 32, 56, 56),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_hardsigmoid(self):
        module = HardSigmoid()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_hardswish(self):
        module = HardSwish()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_hardtanh(self):
        module = HardTanh()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_index(self):
        modules = [Index(0), Index(1), Index(2)]  # noqa: F405
        sample_input = (torch.randn([8, 172, 64]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_index_copy(self):
        test_comb = [
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=1, skip_mutable_buffer=False
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2], dtype=torch.int64),
                    torch.randn([1, 1, 12, 64]),
                ),
            },
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=2, skip_mutable_buffer=False
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2], dtype=torch.int64),
                    torch.randn([1, 1024, 1, 64]),
                ),
            },
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=2, skip_mutable_buffer=False
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2, 5], dtype=torch.int64),
                    torch.randn([1, 1024, 2, 64]),
                ),
            },
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=1, skip_mutable_buffer=True
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2], dtype=torch.int64),
                    torch.randn([1, 1, 12, 64]),
                ),
            },
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=2, skip_mutable_buffer=True
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2], dtype=torch.int64),
                    torch.randn([1, 1024, 1, 64]),
                ),
            },
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=2, skip_mutable_buffer=True
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2, 5], dtype=torch.int64),
                    torch.randn([1, 1024, 2, 64]),
                ),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE],
                    test[QCOM_SAMPLE_INPUTS],
                    skip_mutable_buffer=test[QCOM_MODULE].skip_mutable_buffer,
                )

    def test_qnn_backend_index_put(self):
        skip_mutable_buffer = [False, True]
        total_test_combo = []
        # mode 0
        sample_inputs = [
            (torch.tensor([0], dtype=torch.int32), torch.randn([1, 1, 12, 64])),
            (torch.tensor([0], dtype=torch.int32), torch.randn([1, 64])),
            (torch.tensor([0, 1], dtype=torch.int32), torch.randn([2, 1, 12, 64])),
            (torch.tensor([0, 1], dtype=torch.int32), torch.randn([1, 64])),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )
        # mode 1
        sample_inputs = [
            (torch.tensor([2], dtype=torch.int32), torch.randn([1, 1, 12, 64])),
            (torch.tensor([2], dtype=torch.int32), torch.randn([1, 64])),
            (torch.tensor([2, 3], dtype=torch.int32), torch.randn([1, 2, 12, 64])),
            (torch.tensor([2, 3], dtype=torch.int32), torch.randn([1, 64])),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )
        # mode 2
        sample_inputs = [
            (torch.tensor([2], dtype=torch.int32), torch.randn([1, 1, 1, 64])),
            (torch.tensor([2], dtype=torch.int32), torch.randn([1, 64])),
            (torch.tensor([0, 1], dtype=torch.int32), torch.randn([1, 1, 2, 64])),
            (torch.tensor([2, 3], dtype=torch.int32), torch.randn([1, 64])),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )
        # mode 3
        sample_inputs = [
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([2, 12, 64]),
            ),
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([1, 64]),
            ),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )
        # mode 4
        sample_inputs = [
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([2, 64]),
            ),
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([1, 64]),
            ),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )
        # mode 5
        sample_inputs = [
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([64]),
            ),
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([1]),
            ),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )

        for i, test_combo in enumerate(total_test_combo):
            for j, combo in enumerate(test_combo):
                with self.subTest(f"mode_{i}-{j}"):
                    self.lower_module_and_test_output(
                        IndexPut(skip_mutable_buffer=combo[0], mode=i),  # noqa: F405
                        combo[1],
                        skip_mutable_buffer=combo[0],
                    )

    def test_qnn_backend_index_put_suite(self):
        accumulate = [False, True]
        in_place = [False, True]
        sample_inputs = [
            # basic
            (
                torch.rand(5, 2) * 100,
                (torch.tensor([0, 2]),),
                torch.tensor([10.0, 20.0]),
            ),
            (torch.rand(5, 2), (torch.tensor([0, 2]),), torch.tensor([10.0, 20.0])),
            # shape
            (torch.rand(5), (torch.tensor([0, 2]),), torch.tensor([10.0, 20.0])),
            (
                torch.rand(5, 2),
                (torch.tensor([0, 2]), torch.tensor([1, 1])),
                torch.tensor([10.0, 20.0]),
            ),
            (
                torch.rand(5, 3, 2),
                (torch.tensor([0, 2]), torch.tensor([1, 1]), torch.tensor([0, 1])),
                torch.tensor([10.0, 20.0]),
            ),
            # TODO: not supported by HTP
            # (
            #     torch.rand(5, 3, 2, 4),
            #     (torch.tensor([0, 2]), torch.tensor([1, 1]), torch.tensor([0, 1]), torch.tensor([2, 3])),
            #     torch.tensor([10.0]),
            # ),
            # indices
            (torch.rand(5, 2), (torch.tensor([2]),), torch.tensor([10.0])),
            (
                torch.rand(5, 3),
                (torch.tensor([0, 2, 4]),),
                torch.tensor([10.0, 20.0, 30.0]),
            ),
            (
                torch.rand(5),
                (torch.tensor([1, 1, 3, 3]),),
                torch.tensor([10.0, 20.0, 30.0, 40.0]),
            ),
            # broadcasting
            (torch.rand(5, 3), (torch.tensor([0, 2, 4]),), torch.tensor([42.0])),
            (
                torch.rand(3, 4),
                (torch.tensor([0, 1]), torch.tensor([1, 2])),
                torch.tensor([10.0, 20.0]),
            ),
            (torch.rand(4, 2), (torch.tensor([0, 2]),), torch.tensor([5.0, 15.0])),
            (
                torch.rand(3, 2, 2),
                (torch.tensor([0, 1]),),
                torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            ),
            (torch.rand(4, 2), (torch.tensor([1, 1, 1]),), torch.tensor([5.0])),
            # two-index
            (
                torch.rand(4, 3),
                (torch.tensor([0, 1, 2]), torch.tensor([1, 0, 2])),
                torch.tensor([10.0, 20.0, 30.0]),
            ),
            (
                torch.rand(3, 3),
                (torch.tensor([0, 2]), torch.tensor([1, 1])),
                torch.tensor([15.0, 25.0]),
            ),
            (
                torch.rand(3, 2),
                (torch.tensor([1, 1, 2]), torch.tensor([0, 0, 1])),
                torch.tensor([5.0, 10.0, 15.0]),
            ),
            (
                torch.rand(3, 2),
                (torch.tensor([1]), torch.tensor([0, 0, 1])),
                torch.tensor([5.0, 10.0, 15.0]),
            ),
        ]
        test_combo = list(itertools.product(accumulate, in_place, sample_inputs))
        for i, combo in enumerate(test_combo):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    IndexPutSuite(accumulate=combo[0], in_place=combo[1]),  # noqa: F405
                    combo[2],
                )

    def test_qnn_backend_index_select(self):
        module = IndexSelect(dim=1)  # noqa: F405
        sample_input = (
            torch.randn(2, 3, 4, 5),
            torch.tensor([0, 2]),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_instance_norm_2d(self):
        modules = [InstanceNorm2d(32), InstanceNorm2d(32, affine=False)]  # noqa: F405
        sample_input = (torch.randn([4, 32, 16, 16]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_is_inf(self):
        module = IsInf()  # noqa: F405
        sample_input = (
            torch.tensor(
                [
                    1.1,
                    float("inf"),
                    -float("inf"),
                    0.0,
                    float("nan"),
                    0.6,
                    float("nan"),
                    -5.0,
                ],
                dtype=torch.float16,
            ),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_is_nan(self):
        if self.enable_x86_64:
            self.skipTest("isnan produces incorrect results on x86 simulator")
        module = IsNan()  # noqa: F405
        sample_inputs = [
            (
                torch.tensor(
                    [
                        -2.0,
                        float("nan"),
                        -float("nan"),
                        0.2,
                        float("inf"),
                        3.2,
                        float("nan"),
                        -float("inf"),
                    ],
                    dtype=torch.float32,
                ),
            ),
            (
                torch.tensor(
                    [
                        -0.234,
                        -float("nan"),
                        float("nan"),
                        -float("inf"),
                        3.2,
                        float("nan"),
                        1.26,
                        float("inf"),
                    ],
                    dtype=torch.float16,
                ),
            ),
        ]

        for sample_input in sample_inputs:
            self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_int64_mutable_buffer(self):
        module = Int64Counter()  # noqa: F405
        sample_input = (torch.tensor([[0.1, 0.9, 0.2], [0.7, 0.1, 0.3]]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_interpolate_bicubic(self):
        modules = [
            ResizeBicubic([2, 2], None, False),  # noqa: F405
            ResizeBicubic(None, [2, 2], False),  # noqa: F405
            ResizeBicubic([2, 2], None, True),  # noqa: F405
            ResizeBicubic(None, [2, 2], True),  # noqa: F405
        ]
        sample_input = (torch.randn(1, 4, 2, 2),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_interpolate_bilinear_2d(self):
        module = ResizeBilinear2D()  # noqa: F405
        sample_input = (torch.randn(2, 3, 4, 5),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_interpolate_nearest_2d(self):
        module = ResizeNearest2D()  # noqa: F405
        sample_input = (torch.randn(2, 3, 4, 5),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_up_sampling_nearest_2d_with_scale_factor(self):
        module = UpsampleNearest2D(scale_factor=2)  # noqa: F405
        sample_input = (torch.randn(1, 16, 72, 104),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_up_sampling_nearest_2d_with_size(self):
        module = UpsampleNearest2D(sizes=(144, 208))  # noqa: F405
        sample_input = (torch.randn(1, 16, 72, 104),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_layer_norm(self):
        modules = [
            LayerNorm(),  # noqa: F405
            LayerNorm(bias=False),  # noqa: F405
            LayerNorm(elementwise_affine=False),  # noqa: F405
        ]
        sample_input = (torch.randn(196, 768),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_leaky_relu(self):
        torch.manual_seed(8)
        test_comb = [
            {
                QCOM_MODULE: [LeakyReLUDefault()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [LeakyReLUCustom(0.05, inplace=False)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [LeakyReLUCustom(0.05, inplace=True)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_less_equal(self):
        test_comb = [
            {
                QCOM_MODULE: LessEqual(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: LessEqualConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_sign(self):
        module = Sign()  # noqa: F405
        sample_input = (torch.randn(3, 4),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_less_than(self):
        test_comb = [
            {
                QCOM_MODULE: LessThan(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: LessThanConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_linalg_vector_norm(self):
        modules = [
            LinalgVectorNorm(),  # noqa: F405
            LinalgVectorNorm(ord=3.5),  # noqa: F405
            LinalgVectorNorm(dim=1),  # noqa: F405
            LinalgVectorNorm(dim=1, keepdim=True),  # noqa: F405
        ]
        sample_input = (torch.randn([3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_linear(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    Linear(),  # noqa: F405
                    Linear(use_bias=False),  # noqa: F405
                    LinearNonConstantWeight(),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn([3, 512]),),
                    (torch.randn([3, 3, 512]),),
                    (torch.randn([3, 3, 3, 512]),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_linear_to_conv2d(self):
        from executorch.backends.qualcomm._passes import ConvertLinearToConv2d

        test_comb = [
            {
                QCOM_MODULE: [
                    Linear(),  # noqa: F405
                    Linear(use_bias=False),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn([3, 512]),),
                    (torch.randn([3, 3, 512]),),
                    (torch.randn([3, 3, 3, 512]),),
                ],
            },
        ]

        passes_job = get_qnn_pass_manager_cls().get_capture_program_passes()
        passes_job[ConvertLinearToConv2d][QCOM_PASS_ACTIVATE_KEY] = True
        passes_job[ConvertLinearToConv2d][QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY][
            "edge_program"
        ] = None

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(
                            module, sample_input, passes_job=passes_job
                        )

    def test_qnn_backend_linear_shared_weights(self):
        modules = [
            LinearSharedWeight(512, 32),  # noqa: F405
        ]

        sample_input = (
            torch.randn([3, 512]),
            torch.randn([3, 512]),
        )
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_linear_to_conv2d_shared_weights(self):
        from executorch.backends.qualcomm._passes import ConvertLinearToConv2d

        modules = [
            LinearSharedWeight(512, 32),  # noqa: F405
        ]

        passes_job = get_qnn_pass_manager_cls().get_capture_program_passes()
        passes_job[ConvertLinearToConv2d][QCOM_PASS_ACTIVATE_KEY] = True
        passes_job[ConvertLinearToConv2d][QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY][
            "edge_program"
        ] = None

        sample_input = (
            torch.randn([3, 512]),
            torch.randn([3, 512]),
        )
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    module, sample_input, passes_job=passes_job
                )

    def test_qnn_backend_log(self):
        module = Log()  # noqa: F405
        sample_input = (torch.rand([1, 2, 3, 4]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_logical_and(self):
        module = LogicalAnd()  # noqa: F405
        input1 = torch.tensor([True, False, True, False])
        input2 = torch.tensor([True, True, False, False])
        sample_input = (input1, input2)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_logical_not(self):
        module = LogicalNot()  # noqa: F405
        sample_input = (torch.rand([1, 2, 3, 4]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_log_softmax(self):
        module = LogSoftmax()  # noqa: F405
        sample_input = (torch.randn([1, 4, 8, 8]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_log_variants(self):
        test_comb = [
            {
                QCOM_MODULE: [Log10()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.abs(torch.rand(2, 5, 1, 3) + 0.1),)],
            },
            {
                QCOM_MODULE: [Log1p()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.abs(torch.rand(2, 5, 1, 3) + 0.1),)],
            },
            {
                QCOM_MODULE: [Log2()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.abs(torch.rand(2, 5, 1, 3) + 0.1),)],
            },
            {
                QCOM_MODULE: [LogVariantsMultiNode()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.abs(torch.rand(2, 3, 4)) + 0.1,
                        torch.abs(torch.rand(2, 3, 4)) + 0.1,
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_maximum(self):
        module = Maximum()  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4))
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_max_dim(self):
        module = MaxDim()  # noqa: F405
        sample_input = (torch.randn(4, 10),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_max_pool2d(self):
        modules = [
            MaxPool2d(3, 1, 0, True),  # noqa: F405
            MaxPool2d(3, 1, 0, False),  # noqa: F405
            MaxPool2d(3, 1, 1, True),  # noqa: F405
            MaxPool2d(3, 1, 1, False),  # noqa: F405
        ]
        sample_input = (torch.randn(4, 3, 24, 24),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_max_pool3d(self):
        # NOTE: The pad should be at most half of effective kernel size.
        modules = [
            MaxPool3d((3), (1), (1), (1), False, False),  # noqa: F405
            MaxPool3d((7), (1), (3), (1), False, False),  # noqa: F405
            MaxPool3d((7), (1), (3), (1), True, False),  # noqa: F405
            MaxPool3d(  # noqa: F405
                (7, 7, 7), (1, 1, 1), (3, 3, 3), (1, 1, 1), True, False
            ),  # noqa: F405
            MaxPool3d(  # noqa: F405
                (7, 9, 13), (1, 1, 1), (3, 4, 6), (1, 1, 1), False, False
            ),  # noqa: F405
        ]
        sample_input = (torch.randn(1, 7, 21, 35, 28),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_mean(self):
        test_comb = [
            # Reduce over last two dims, keepdim=True
            {
                QCOM_MODULE: Mean(dim=(-1, -2), keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn([2, 5, 1, 3]),),
            },
            # Reduce over last two dims, keepdim=False
            {
                QCOM_MODULE: Mean(dim=(-1, -2), keepdim=False),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn([2, 5, 1, 3]),),
            },
            # Default: reduce all dims
            {
                QCOM_MODULE: Mean(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(10, 10),),
            },
            # TODO: To be enabled via reshape input to 1d tensor
            # # Scalar case
            # {
            #     QCOM_MODULE: Mean(),
            #     QCOM_SAMPLE_INPUTS: (torch.tensor(5.0),),
            # },
            # Edge case: dim is a empty list
            {
                QCOM_MODULE: Mean(dim=[]),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(4, 6, 8),),
            },
            # Edge case: reduce along dim=0 (batch dimension)
            {
                QCOM_MODULE: Mean(dim=0),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(4, 6, 8),),
            },
            # Edge case: reduce along dim=0 with keepdim=True
            {
                QCOM_MODULE: Mean(dim=0, keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(4, 6, 8),),
            },
            # Edge case: reduce along multiple dims
            {
                QCOM_MODULE: Mean(dim=(0, 2)),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(3, 4, 5),),
            },
            # Edge case: high-dimensional tensor
            {
                QCOM_MODULE: Mean(dim=(1, 3), keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(2, 3, 4, 5, 6),),
            },
        ]

        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    @unittest.skip("failed to lower in QNN 2.26")
    def test_qnn_backend_mha(self):
        module = MultiheadAttention()  # noqa: F405
        sample_input = (torch.randn(1, 197, 96),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_minimum(self):
        module = Minimum()  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4))
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_min_dim(self):
        module = MinDim()  # noqa: F405
        sample_input = (torch.randn(4, 10),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_narrow(self):
        module = Narrow()  # noqa: F405
        sample_input = (torch.randn(1, 128, 64),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_neg(self):
        module = Neg()  # noqa: F405
        sample_input = (torch.randn(1, 4, 16, 16),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_not_equal(self):
        test_comb = [
            {
                QCOM_MODULE: NotEqual(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: NotEqualConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_pad(self):
        module = Pad()  # noqa: F405
        sample_input = (torch.randn([1, 8, 128]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_permute(self):
        modules = [
            Permute([0, 2, 3, 1]),  # noqa: F405
            Permute([-1, -3, -2, -4]),  # noqa: F405
        ]
        sample_input = (torch.randn([2, 3, 4, 5]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pixel_shuffle(self):
        module = PixelShuffle(2)  # noqa: F405
        sample_input = (
            torch.arange(2 * 4 * 3 * 3, dtype=torch.float32).reshape(2, 4, 3, 3),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pixel_unshuffle(self):
        module = PixelUnshuffle(2)  # noqa: F405
        sample_input = (
            torch.arange(2 * 2 * 6 * 6, dtype=torch.float32).reshape(2, 2, 6, 6),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pow_tensor_scalar(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    PowTensorScalar(),  # noqa: F405
                    PowTensorScalar(1),  # noqa: F405
                    PowTensorScalar(-1),  # noqa: F405
                    PowTensorScalar(0.5),  # noqa: F405
                ],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.rand(10, 10) + 0.1,)],
            },
            {
                QCOM_MODULE: [PowTensorScalar(10)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.rand(10, 10) * 0.5 + 0.5,)],
            },
        ]
        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pow_scalar(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    PowScalar(),  # base=2.0, default  # noqa: F405
                    PowScalar(3.0),  # base=3.0, common case  # noqa: F405
                    PowScalar(9),  # base=9, integer exp case  # noqa: F405
                    PowScalar(0.5),  # base=0.5, fractional case  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.rand(10, 10) + 0.1,)],
            },
        ]
        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_prelu(self):
        test_comb = [
            {
                QCOM_MODULE: [PReLUDefault()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [PReLUPerChannel(5)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_reciprocal(self):
        module = Reciprocal()  # noqa: F405
        sample_input = (torch.randn([2, 2, 2, 2]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_reflection_pad1d(self):
        module = ReflectionPad1d()  # noqa: F405
        sample_inputs = [
            (torch.randn(1, 3, 8),),
            (torch.randn(1, 3, 8, dtype=torch.float16),),
        ]
        for i, sample_input in enumerate(sample_inputs):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_reflection_pad2d(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    ReflectionPad2d(),  # noqa: F405
                    ReflectionPad2dAsymmetric(),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 3, 8, 8),),
                    (torch.randn(1, 3, 8, 8, dtype=torch.float16),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_reflection_pad3d(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    ReflectionPad3d(),  # noqa: F405
                    ReflectionPad3dAsymmetric(),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 3, 6, 8, 8),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_relu(self):
        module = Relu()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_relu6(self):
        module = Relu6()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_repeat(self):
        module = Repeat()  # noqa: F405
        sample_input = (torch.randn([2, 2, 2, 2]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_remainder(self):
        test_comb = [
            {
                QCOM_MODULE: [RemainderScalar()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.tensor([1.0, 2.5, 4.0, -1.0, -2.5, 7.5]).reshape(2, 3),)
                ],
            },
            {
                QCOM_MODULE: [RemainderTensor()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([7.0, 5.0, 4.0, -3.0, 8.0, 1.0]).reshape(2, 3),
                        torch.tensor([2.0, 3.0, 1.5, 2.0, 3.0, 4.0]).reshape(2, 3),
                    ),
                    (
                        torch.randint(-30000, 30000, (2, 3)),
                        torch.tensor([80, -7, 3, 100, 9, -80]).reshape(2, 3),
                    ),
                ],
            },
            {
                QCOM_MODULE: [RemainderScalarTensor()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.tensor([80, -7, 3, 100, 9, -80]).reshape(2, 3),)
                ],
            },
            {
                QCOM_MODULE: [RemainderMultiNode()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([1.0, 2.0, 4.0, 5.0, 7.0, 8.0]).reshape(1, 2, 3),
                        torch.tensor([2.0, 3.0, 4.0, 2.0, 3.0, 4.0]).reshape(1, 2, 3),
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

        # HTP's Mod and int64 Cast stop at rank 4, so all of it stays on CPU.
        rank5 = (2, 2, 3, 4, 5)
        with self.subTest(msg="rank5"):
            self.lower_module_and_test_output(
                RemainderTensor(),  # noqa: F405
                (
                    torch.randint(-30000, 30000, rank5),
                    torch.full(rank5, -7),
                ),
                expected_partitions=0,
            )

    def test_qnn_backend_reshape(self):
        module = Reshape()  # noqa: F405
        sample_input = (torch.randn([3, 4]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_rms_norm(self):
        modules = [
            RmsNorm(),  # noqa: F405
            RmsNorm(eps=1e-5),  # noqa: F405
            RmsNorm(elementwise_affine=False),  # noqa: F405
        ]
        sample_input = (torch.randn([1, 1, 1, 4]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_fp32_rms_norm(self):
        if get_backend_type(self.backend) != QnnExecuTorchBackendType.kHtpBackend:
            self.skipTest("validates HTP FP32 RMSNorm accumulation")
        module = UpcastRmsNorm(torch.float16, dim=16)  # noqa: F405
        module.weight = torch.nn.Parameter(torch.ones(16, dtype=torch.float16))
        sample_input = (
            torch.linspace(-4096, 4096, 16, dtype=torch.float16).reshape(1, 1, 1, 16),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_rms_norm_upcast(self):
        # Qwen-style norms, which normalize in float32: a float16 one, and a
        # float32 one with a bfloat16 weight and values whose squares pass the
        # largest float16 value.
        for dtype, x in (
            (torch.float16, torch.randn(4, 32, dtype=torch.float16)),
            (torch.bfloat16, torch.linspace(-1000, 1000, 128).reshape(4, 32)),
        ):
            with self.subTest(dtype=dtype):
                module = UpcastRmsNorm(dtype)  # noqa: F405
                self.lower_module_and_test_output(module, (x,))

    def test_qnn_backend_rms_norm_large_values(self):
        # A norm whose squares pass the largest float16 value.
        module = ScaledRmsNorm()  # noqa: F405
        sample_input = (torch.linspace(-1000, 1000, 128).reshape(4, 32),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_roll(self):
        modules = [
            Roll(shifts=(3, 3), dims=(1, 2)),  # noqa: F405
            Roll(shifts=(70, 59), dims=(1, 2)),  # noqa: F405
            Roll(shifts=3),  # noqa: F405
            Roll(shifts=56 * 56 * 96 + 3),  # noqa: F405
        ]
        sample_input = (torch.randn([1, 56, 56, 96]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_round(self):
        module = Round()  # noqa: F405
        sample_input = (torch.randn([3, 4]),)
        self.lower_module_and_test_output(module, sample_input)

    # NOTE: only scatter.src (reduction=NONE) is delegatable in fp16. QNN HTP
    # ScatterElements rejects reduction != NONE in the fp backend validator, so
    # scatter_add / scatter_reduce have no fp tests here. See
    # backends/qualcomm/tests/rework/htp/op/v68/test.py, which asserts the
    # expected fp failure explicitly.
    def test_qnn_backend_scatter_src(self):
        test_comb = [
            {
                QCOM_MODULE: [ScatterSrc(dim=1)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.zeros(3, 5),
                        torch.tensor(
                            [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [1, 0, 3, 4, 2]],
                            dtype=torch.int64,
                        ),
                        torch.rand(3, 5),
                    ),
                    (
                        torch.zeros(3, 5, dtype=torch.float16),
                        torch.tensor(
                            [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [1, 0, 3, 4, 2]],
                            dtype=torch.int64,
                        ),
                        torch.rand(3, 5, dtype=torch.float16),
                    ),
                ],
            },
            {
                QCOM_MODULE: [ScatterSrc(dim=0)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.zeros(3, 5),
                        torch.tensor(
                            [[2, 1, 0, 1, 2], [0, 2, 1, 2, 0], [1, 0, 2, 0, 1]],
                            dtype=torch.int64,
                        ),
                        torch.rand(3, 5),
                    ),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_scatter_value(self):
        test_comb = [
            {
                QCOM_MODULE: [ScatterValue(dim=1, value=0.5)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.rand(3, 5),
                        torch.tensor(
                            [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [1, 0, 3, 4, 2]],
                            dtype=torch.int64,
                        ),
                    ),
                ],
            },
            {
                QCOM_MODULE: [ScatterValue(dim=0, value=1.0)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.rand(3, 5),
                        torch.tensor(
                            [[2, 1, 0, 1, 2], [0, 2, 1, 2, 0], [1, 0, 2, 0, 1]],
                            dtype=torch.int64,
                        ),
                    ),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_rsqrt(self):
        module = Rsqrt()  # noqa: F405
        sample_input = (torch.abs(torch.randn([3, 4])),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sdpa(self):
        modules = [
            ScaledDotProductAttention(),  # noqa: F405
            ScaledDotProductAttention(scale=0.5),  # noqa: F405
            ScaledDotProductAttention(scale=1.0),  # noqa: F405
        ]
        mask = torch.tril(torch.randn(1, 1, 100, 100))
        mask[mask == 0] = float("-inf")
        sample_input = (
            torch.randn(1, 4, 100, 64),
            torch.randn(1, 4, 100, 64),
            torch.randn(1, 4, 100, 64),
            mask,
        )
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sigmoid(self):
        module = Sigmoid()  # noqa: F405
        sample_input = (torch.randn([1, 3, 3, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sin(self):
        module = Sin()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sin_cos_large_angle(self):
        if get_backend_type(self.backend) != QnnExecuTorchBackendType.kHtpBackend:
            self.skipTest("Only HTP keeps sin and cos in float32")
        module = SinusoidalEmbedding()  # noqa: F405
        # A batch of timesteps, and a single one as at inference.
        for t in (torch.tensor([[1.0], [0.9], [0.5], [0.1]]), torch.tensor([[1.0]])):
            with self.subTest(batch=t.shape[0]):
                self.lower_module_and_test_output(module, (t,))

    def test_qnn_backend_sin_cos_integer_positions(self):
        if get_backend_type(self.backend) != QnnExecuTorchBackendType.kHtpBackend:
            self.skipTest("Only HTP keeps sin and cos in float32")
        modules = [
            RotaryPositions(),  # noqa: F405
            RotaryPositions(return_positions=True),  # noqa: F405
        ]
        sample_input = (torch.ones(1, 300, dtype=torch.int64),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sinh(self):
        module = Sinh()  # noqa: F405
        sample_input = (torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]).reshape(2, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_select_copy(self):
        module = SelectCopy()  # noqa: F405
        sample_input = (torch.randn([1, 3, 3, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_select_scatter(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    SelectScatter(dim=0, index=2),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.randn(4, 8),
                        torch.randn(8),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    SelectScatter(dim=-1, index=2),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.randn(3, 4, 5),
                        torch.randn(3, 4),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    SelectScatter(dim=3, index=1),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.randn(2, 3, 4, 5),
                        torch.randn(2, 3, 4),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    SelectScatter(dim=1, index=0),  # noqa: F405
                    SelectScatter(dim=1, index=-1),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.randn(3, 4, 5),
                        torch.randn(3, 5),
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_slice_copy(self):
        modules = [
            SliceCopyDefaultParameter(),  # noqa: F405
            SliceCopy(),  # noqa: F405
            SliceCopyWithStep(),  # noqa: F405
        ]
        sample_inputs = [
            (torch.randn([2, 1, 320, 512]),),
            (torch.randn([1, 512]), torch.randn([1, 8])),
            (torch.randn([1, 512]), torch.randn([1, 8])),
        ]
        for module, sample_input in zip(modules, sample_inputs):
            self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_slice_scatter(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    SliceScatter(dim=0, start=3, end=5, step=1)  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.zeros(8, 8),
                        torch.ones(2, 8),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    SliceScatter(dim=1, start=2, end=6, step=2)  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.zeros(8, 8),
                        torch.ones(8, 2),
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_stack(self):
        module = Stack()  # noqa: F405
        sample_input = (
            torch.randn([1, 2, 3, 4]),
            torch.randn([1, 2, 3, 4]),
            torch.randn([1, 2, 3, 4]),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_softmax(self):
        modules = [Softmax(dim=1), Softmax(dim=-1)]  # noqa: F405
        sample_input = (torch.randn([1, 4, 8, 8]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_stft(self):
        test_comb = [
            {
                # Pre-framed speech front end: one 512-point frame per row,
                # with a 400-sample window zero-padded to n_fft.
                QCOM_MODULE: Stft(  # noqa: F405
                    n_fft=512, hop_length=160, win_length=400
                ),
                QCOM_SAMPLE_INPUTS: (torch.randn(4, 512) * 0.1,),
            },
            {
                QCOM_MODULE: Stft(  # noqa: F405
                    n_fft=256, hop_length=128, output="magnitude"
                ),
                QCOM_SAMPLE_INPUTS: (torch.randn(1664) * 0.1,),
            },
            {
                QCOM_MODULE: Stft(  # noqa: F405
                    n_fft=64,
                    hop_length=16,
                    use_window=False,
                    onesided=False,
                    output="real",
                ),
                QCOM_SAMPLE_INPUTS: (torch.randn(2, 256) * 0.1,),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_sort(self):
        modules = [
            Conv2dSort(descending=True),  # noqa: F405
            Conv2dSort(descending=False),  # noqa: F405
        ]
        sample_input = (torch.randn(1, 3, 32, 32),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sort_and_index(self):
        test_comb = [
            {
                QCOM_MODULE: SortAndIndex(  # noqa: F405
                    shape=(3, 10), dim=-1, descending=True
                ),
                QCOM_SAMPLE_INPUTS: (torch.randn(3, 10),),
            },
            {
                QCOM_MODULE: SortAndIndex(  # noqa: F405
                    shape=(2, 4, 8), dim=-1, descending=True
                ),
                QCOM_SAMPLE_INPUTS: (torch.randn(2, 4, 8),),
            },
            {
                QCOM_MODULE: SortAndIndex(  # noqa: F405
                    shape=(1, 4, 8, 10), dim=-1, descending=True
                ),
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 4, 8, 10),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_squared_relu(self):
        module = SquaredReLU()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_squeeze(self):
        module = Squeeze()  # noqa: F405
        sample_input = (torch.randn([1, 3, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sum_int_list(self):
        module = SumIntList()  # noqa: F405
        sample_input = (torch.randn([1, 4, 8, 8]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_swapaxes(self):
        module = SwapAxes(0, 1)  # noqa: F405
        sample_input = (torch.randn([1, 2, 3, 4]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_tan(self):
        module = Tan()  # noqa: F405
        sample_input = (torch.rand(2, 5, 1, 3) * 2 - 1,)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_tanh(self):
        module = Tanh()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_threshold(self):
        modules = [
            Threshold(),  # noqa: F405
            Threshold(threshold=0.5, value=3.0, inplace=True),  # noqa: F405
            Threshold(threshold=0.5, value=3.0, inplace=False),  # noqa: F405
        ]
        sample_input = (torch.randn(2, 5, 1, 3),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_triu(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    Triu(),  # noqa: F405
                    Triu(diagonal=1),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(3, 3),),
                    (torch.randn(1, 2, 3, 3),),
                ],
            },
            {
                QCOM_MODULE: [
                    TriuConstant(1),  # noqa: F405
                    TriuConstant(1, constant_dtype=torch.bool),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.zeros(5, 5),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_trunc(self):
        module = Trunc()  # noqa: F405
        sample_input = (torch.randn(3, 4),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_unflatten(self):
        module = Unflatten(dim=1, sizes=(2, 3, 4))  # noqa: F405
        sample_input = (torch.randn([1, 24]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_unbind(self):
        module = Unbind()  # noqa: F405
        sample_input = (torch.randn([3, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_unfold(self):
        sample_input = (torch.randn(2, 128, 64, 64),)
        modules = [
            Unfold(kernel_size=(2, 2), stride=(2, 2)),  # noqa: F405
            Unfold(kernel_size=(2, 2), stride=(1, 1)),  # noqa: F405
            Unfold(kernel_size=(2, 1), stride=(2, 1)),  # noqa: F405
            Unfold(kernel_size=(2, 2), stride=(2, 1)),  # noqa: F405
            Unfold(kernel_size=(2, 2), stride=(2, 2), padding=(1, 1)),  # noqa: F405
        ]
        for index, module in enumerate(modules):
            with self.subTest(i=index):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_unsqueeze(self):
        module = Unsqueeze()  # noqa: F405
        sample_input = (torch.randn([1, 3, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_var(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    VarCorrection(dim=[1], correction=1, keepdim=False),  # noqa: F405
                    VarCorrection(dim=[1], correction=0, keepdim=True),  # noqa: F405
                    VarCorrection(  # noqa: F405
                        dim=[0, 2], correction=1, keepdim=False
                    ),
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(3, 4, 5),),
                ],
            },
            {
                QCOM_MODULE: [
                    VarDim(dim=[1], unbiased=True, keepdim=False),  # noqa: F405
                    VarDim(dim=[1], unbiased=False, keepdim=True),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(3, 4, 5),),
                ],
            },
            {
                # Edge case: N == correction (single-element dim with correction=1)
                # Should produce nan, matching native PyTorch behavior.
                # Use assert_output_equal=False since nan != nan in IEEE 754.
                QCOM_MODULE: [
                    VarCorrection(dim=[1], correction=1, keepdim=False),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(3, 1, 5),),
                ],
                "assert_output_equal": False,
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        self.lower_module_and_test_output(
                            module,
                            sample_input,
                            assert_output_equal=comb.get("assert_output_equal", True),
                        )

    def test_qnn_backend_view(self):
        module = View()  # noqa: F405
        sample_input = (torch.randn([1, 8, 512]), torch.randn([1, 2, 8, 256]))
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_where(self):
        modules = [
            Where(),  # noqa: F405
            WhereConstant(torch.randn(3, 2), torch.randn(3, 2)),  # noqa: F405
            WhereConstantOther(),  # noqa: F405
            # TODO: There is a accuracy regression after 2.37
            # WhereConstantAll(),  # noqa: F405
            WhereConstantInf(),  # noqa: F405
        ]
        sample_inputs = [
            (torch.randn(3, 2), torch.randn(3, 2), torch.randn(3, 2)),
            (torch.randn(3, 2),),
            (torch.randn(3, 2),),
            # (torch.randn(3, 2),),
            (torch.randn(30, 20),),
        ]
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_inputs[i])

    def test_qnn_backend_element_wise_xor(self):
        test_comb = [
            {
                QCOM_MODULE: XorBitWise(  # noqa: F405
                    torch.tensor(1.7), torch.tensor(0.2)
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([1, 0, 1, 0], dtype=torch.bool),
                    torch.tensor([1, 1, 0, 0], dtype=torch.bool),
                ),
            },
            {
                QCOM_MODULE: XorOperator(  # noqa: F405
                    torch.tensor(1.5), torch.tensor(-1.2)
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.full((3, 3), 1).triu(),
                    torch.full((3, 3), 1).tril(diagonal=0),
                ),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )

    def test_qnn_backend_masked_fill(self):
        module = MaskedFill()  # noqa: F405
        attn_mask = torch.ones((64, 49, 49), dtype=torch.float32)

        # Add some zero blocks to simulate the masking behavior
        for i in range(64):
            if i % 2 == 0:
                attn_mask[i, 35:, 35:] = 0

        sample_input = (attn_mask,)  # noqa: F405
        self.lower_module_and_test_output(module, sample_input)


class TestQNNFloatingPointModel(TestQNN):
    # TODO: refactor to support different backends
    def setUp(self):
        TestQNN.atol = 1e-1
        TestQNN.rtol = 1e-1
        backend_options = generate_htp_compiler_spec(use_fp16=True)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            debug=False,
            saver=False,
            online_prepare=TestQNN.online_prepare,
            dump_intermediate_outputs=False,
            profile_level=TestQNN.profile_level,
            shared_buffer=TestQNN.shared_buffer,
        )

    # TODO: Needs to be fixed in HTP
    @unittest.skipIf(
        is_qnn_sdk_version_greater_than("2.37"),
        "Failed to prepare the graph because of an index operation with argmin output.",
    )
    def test_qnn_backend_argmin_view_squeeze_conv2d(self):
        module = ArgminViewSqueezeConv2D()  # noqa: F405
        sample_input = (torch.randn(32), torch.randn(32, 3, 32, 32))
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_causal_mask(self):
        module = CausalMask()  # noqa: F405
        torch.manual_seed(8)
        sample_input = (torch.rand((1, 1, 1, 128)) < 0.5,)
        self.lower_module_and_test_output(
            module, sample_input, skip_mutable_buffer=self.enable_x86_64
        )

    def test_qnn_backend_chunk_add(self):
        module = ChunkAdd()  # noqa: F405
        torch.manual_seed(8)
        sample_input = (torch.randn(1, 2, 4, 2),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv1d_relu_log_softmax(self):
        modules = [
            Conv1dReluLogSoftmax(dim=1),  # noqa: F405
            Conv1dReluLogSoftmax(dim=-1),  # noqa: F405
        ]
        sample_input = (torch.rand(1, 2, 28),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_argmin(self):
        module = Conv2dArgmin()  # noqa: F405
        sample_input = (torch.randn(16, 3, 4, 4),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_avg_pool2d(self):
        module = Conv2dAvgPool2d()  # noqa: F405
        sample_input = (torch.randn(16, 3, 16, 16),)
        self.lower_module_and_test_output(module, sample_input)

    # TODO: Needs to be fixed in HTP
    @unittest.skipIf(
        is_qnn_sdk_version_greater_than("2.40"),
        "UT did not pass because of aten.mean.dim when using keep_dim for some devices after QNN 2.41.",
    )
    def test_qnn_backend_conv2d_bn_hardtanh_mean(self):
        module = Conv2dBnHardtanhMean()  # noqa: F405
        sample_input = (torch.randn(1, 1, 6, 6),)
        self.lower_module_and_test_output(module, sample_input)
        self.assert_batch_norm_folded(module, sample_input)

    def test_qnn_backend_conv2d_cat(self):
        module = Conv2dCat()  # noqa: F405
        sample_input = (torch.randn(1, 3, 5, 5), torch.randn(1, 3, 5, 5))
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_down_up_sample(self):
        module = Conv2dDownUpSample()  # noqa: F405
        sample_input = (torch.randn(1, 16, 224, 224),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_flip(self):
        module = Conv2dFlip()  # noqa: F405
        sample_input = (torch.randn(1, 16, 224, 224),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_max_pool2d(self):
        module = Conv2dMaxPool2d()  # noqa: F405
        sample_input = (torch.rand(1, 2, 14, 14),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_slice_copy(self):
        module = Conv2dSliceCopy()  # noqa: F405
        sample_input = (torch.randn([2, 1, 3, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_stack(self):
        module = Conv2dStack()  # noqa: F405
        sample_input = (
            torch.randn(1, 3, 5, 5),
            torch.randn(1, 3, 3, 3),
            torch.randn(1, 3, 3, 3),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_sum_reduce_dim(self):
        module = Conv2dSumReduceDim()  # noqa: F405
        sample_input = (torch.randn([1, 1, 3, 3]),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_topk(self):
        module = Conv2dTopK()  # noqa: F405
        sample_input = (torch.randn(1, 3, 32, 32),)
        self.lower_module_and_test_output(module, sample_input)

    # This test is to ensure unbind should be pytorch layout.
    # However, unbind will be forced decomposed by executorch framework.
    # Keep it here in case unbind doesn't get forced decomposed in future.
    def test_qnn_backend_conv2d_unbind(self):
        module = Conv2dUnbind()  # noqa: F405
        sample_input = (torch.randn(1, 3, 5, 5),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_copy(self):
        sample_inputs = [
            (torch.randn(3, 4, 5),),
            (torch.randn(4, 1),),
        ]
        for i, sample_input in enumerate(sample_inputs):
            with self.subTest(i=i):
                self.lower_module_and_test_output(
                    Copy(torch.randn(3, 4, 5)), sample_input  # noqa: F405,
                )

    def test_qnn_backend_einsum_outer_product_relu(self):
        module = EinsumOuterProductRelu()  # noqa: F405
        x = torch.randn(5)
        y = torch.randn(4)
        sample_input = (
            x,
            y,
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_full_layout_transformed(self):
        full_shape = (1, 16, 4, 6)
        module = ConvFull(0.5, full_shape)  # noqa: F405
        sample_input = (torch.randn(1, 8, 4, 6),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_full_like_layout_transformed(self):
        module = ConvFullLike(0.5)  # noqa: F405
        sample_input = (torch.randn(1, 8, 4, 6),)
        self.lower_module_and_test_output(module, sample_input)

    # TODO: Create a new UT class for passes specific checks
    def test_qnn_backend_lift_add_tensor(self):
        module = LiftAddTensor()  # noqa: F405
        sample_input = (torch.Tensor([1, 2, 3, 4]).to(torch.int32),)
        self.lower_module_and_test_output(module, sample_input)

    @unittest.skip("Fail because of bad accuracy")
    def test_qnn_backend_moe_feed_forward(self):
        from executorch.examples.models.llama.llama_transformer import MOEFeedForward
        from executorch.examples.models.llama.model_args import ModelArgs

        args = ModelArgs()
        args.dim = 32
        args.n_heads = 8
        args.n_layers = 2
        self.head_dim = args.dim // args.n_heads
        module = MOEFeedForward(args)  # noqa: F405
        sample_input = (
            torch.randint(low=0, high=100, size=(1, 32), dtype=torch.float32),
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pixel_unshuffle_math_equivalent(self):
        module = PixelUnshuffleMathEquivalent(2)  # noqa: F405
        sample_input = (torch.rand(2, 2, 6, 6),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_residual_block(self):
        module = ResidualBlockModule()  # noqa: F405
        sample_input = (torch.randn(1, 32, 28, 28),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_simple_model(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sort_indices(self):
        module = SortIndices()  # noqa: F405
        sample_input = (torch.randn(3, 10),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_topk_and_index(self):
        module = TopKandIndex()  # noqa: F405
        sample_input = (torch.randn(3, 10),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_topk_indices(self):
        module = TopKIndices()  # noqa: F405
        sample_input = (torch.randn(3, 10),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_topk_on_cpu_and_index(self):
        # int64 indices from a TopK left on CPU feed the delegated index
        module = TopKandIndex()  # noqa: F405
        sample_input = (torch.randn(3, 10),)
        self.lower_module_and_test_output(
            module, sample_input, skip_node_op_set={"aten.topk.default"}
        )

    def test_qnn_backend_view_permute_matmul(self):
        module = ViewPermuteMatMul()  # noqa: F405
        torch.manual_seed(8)
        sample_input = (torch.randn([1, 8, 512]), torch.randn([1, 2, 8, 256]))
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_zero_dim_tensor(self):
        module = ZeroDimTensor()  # noqa: F405
        sample_input = (torch.randn(1, 256, 125),)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_example_models(self):
        # TODO Fix MobileBertModelExample and TorchVisionViTModel
        instances = [
            DeepLabV3ResNet101Model(),
            EdsrModel(),
            InceptionV3Model(),
            InceptionV4Model(),
            # The module of llama is changing frequently. Reopen it when it's stable
            MV2Model(),
            MV3Model(),
            # Fail during lowering Reopen once resolved
            # MobileBertModelExample(),
            # TorchVisionViTModel(),
            Wav2LetterModel(),
        ]
        expected_partitions = [
            1,
            1,
            1,
            1,
            1,
            1,
            # 1,
            # 1,
            1,
        ]
        # TODO: Due to trigger maximum recursion depth exceeded, need to check it.
        disable_validation()
        for i, instance in enumerate(instances):
            with self.subTest(i=i):
                module = instance.get_eager_model().eval()
                sample_input = instance.get_example_inputs()
                self.lower_module_and_test_output(
                    module,
                    sample_input,
                    expected_partitions=expected_partitions[i],
                    assert_output_equal=False,
                )


class TestQNNQuantizedOperator(TestQNN):
    def setUp(self):
        match get_backend_type(self.backend):
            case QnnExecuTorchBackendType.kHtpBackend:
                backend_options = generate_htp_compiler_spec(use_fp16=False)
            case QnnExecuTorchBackendType.kLpaiBackend:
                backend_options = generate_lpai_compiler_spec(
                    target_env=self.get_lpai_target_env()
                )
            case _:
                raise ValueError("Backend is not implemented yet")
        TestQNN.atol = 1e-1
        TestQNN.rtol = 1
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            debug=False,
            saver=False,
            online_prepare=TestQNN.online_prepare,
            dump_intermediate_outputs=False,
            profile_level=TestQNN.profile_level,
            shared_buffer=TestQNN.shared_buffer,
        )

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.41"),
        "UT pass after QNN 2.41.",
    )
    def test_qnn_backend_16a2w_conv2d(self):
        modules = [Conv2dSingle(), Conv2dSingle(bias=False)]  # noqa: F405
        torch.manual_seed(8)
        sample_input = (torch.randn([1, 1, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(
                    module,
                    sample_input,
                    is_linear_per_channel=True,
                    quant_dtype=QuantDtype.use_16a2w,
                )
                self.lower_module_and_test_output(qdq_module, sample_input)

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.41"),
        "UT pass after QNN 2.41.",
    )
    def test_qnn_backend_16a2w_linear(self):
        torch.manual_seed(8)
        sample_input = (torch.randn([3, 512]),)
        for i, (per_channel, use_bias) in enumerate(
            [
                (True, False),
                (True, True),
            ]
        ):
            with self.subTest(i=i):
                module = Linear(use_bias=use_bias)  # noqa: F405
                qdq_module = self.get_qdq_module(
                    module,
                    sample_input,
                    is_linear_per_channel=per_channel,
                    quant_dtype=QuantDtype.use_16a2w,
                )
                self.lower_module_and_test_output(qdq_module, sample_input)

    @staticmethod
    def _int8_weight_ranges(graph_module):
        # (quant_min, quant_max) of every int8 per-channel weight dequantize.
        return {
            (n.args[4], n.args[5])
            for n in graph_module.graph.nodes
            if n.target == torch.ops.quantized_decomposed.dequantize_per_channel.default
            and n.args[6] == torch.int8
        }

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.41"),
        "UT pass after QNN 2.41.",
    )
    def test_qnn_backend_16a2w_conv2d_qat(self):
        modules = [Conv2dSingle(), Conv2dSingle(bias=False)]  # noqa: F405
        torch.manual_seed(8)
        sample_input = (torch.randn([1, 1, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                prepared = self.get_prepared_qat_module(
                    module,
                    sample_input,
                    is_conv_per_channel=True,
                    quant_dtype=QuantDtype.use_16a2w,
                )
                converted = self.get_converted_sgd_trained_module(
                    module, prepared, sample_input
                )
                self.assertEqual(self._int8_weight_ranges(converted), {(-2, 1)})
                self.lower_module_and_test_output(converted, sample_input)

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.41"),
        "UT pass after QNN 2.41.",
    )
    def test_qnn_backend_16a2w_linear_qat(self):
        torch.manual_seed(8)
        sample_input = (torch.randn([3, 512]),)
        for i, use_bias in enumerate([False, True]):
            with self.subTest(i=i):
                module = Linear(use_bias=use_bias)  # noqa: F405
                prepared = self.get_prepared_qat_module(
                    module,
                    sample_input,
                    is_linear_per_channel=True,
                    quant_dtype=QuantDtype.use_16a2w,
                )
                converted = self.get_converted_sgd_trained_module(
                    module, prepared, sample_input
                )
                self.assertEqual(self._int8_weight_ranges(converted), {(-2, 1)})
                self.lower_module_and_test_output(converted, sample_input)

    def test_qnn_backend_16a4w_conv2d(self):
        modules = [Conv2dSingle(), Conv2dSingle(bias=False)]  # noqa: F405
        sample_input = (torch.randn([1, 1, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    module, sample_input, quant_dtype=QuantDtype.use_16a4w
                )
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_16a4w_conv2d_qat(self):
        modules = [Conv2dSingle(), Conv2dSingle(bias=False)]  # noqa: F405
        sample_input = (torch.randn([1, 1, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                prepared = self.get_prepared_qat_module(module, sample_input)
                converted = self.get_converted_sgd_trained_module(
                    module, prepared, sample_input
                )
                self.lower_module_and_test_output(converted, sample_input)

    def test_qnn_backend_16a4w_block_conv2d_qat(self):
        in_c = 512
        out_c = 32
        kernel = 1
        padding = 0
        modules = [
            Conv2dSingle(  # noqa: F405
                in_channel=in_c,
                out_channel=out_c,
                kernel_size=kernel,
                padding=padding,
            ),
            Conv2dSingle(  # noqa: F405
                in_channel=in_c,
                out_channel=out_c,
                kernel_size=kernel,
                padding=padding,
            ),
        ]  # noqa: F405
        sample_input = (torch.randn([1, 512, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                prepared = self.get_prepared_qat_module(
                    module,
                    sample_input,
                    quant_dtype=QuantDtype.use_16a4w_block,
                    block_size_map={"conv2d": (1, 32, 1, 1)},
                )
                converted = self.get_converted_sgd_trained_module(
                    module, prepared, sample_input
                )
                self.lower_module_and_test_output(converted, sample_input)

    def test_qnn_backend_16a4w_layer_norm(self):
        module = LayerNorm()  # noqa: F405
        sample_input = (torch.randn(196, 768),)
        module = self.get_qdq_module(
            module,
            sample_input,
            quant_dtype=QuantDtype.use_16a4w,
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_16a4w_linear(self):
        module = Linear()  # noqa: F405
        sample_input = (torch.randn([3, 512]),)
        module = self.get_qdq_module(
            module,
            sample_input,
            quant_dtype=QuantDtype.use_16a4w,
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_16a4w_per_channel_linear(self):
        module = Linear(use_bias=False)  # noqa: F405
        sample_input = (torch.randn([3, 512]),)
        module = self.get_qdq_module(
            module,
            sample_input,
            is_linear_per_channel=True,
            quant_dtype=QuantDtype.use_16a4w,
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_16a4w_per_channel_linear_with_bias(self):
        module = Linear()  # noqa: F405
        sample_input = (torch.randn([3, 512]),)
        module = self.get_qdq_module(
            module,
            sample_input,
            is_linear_per_channel=True,
            quant_dtype=QuantDtype.use_16a4w,
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_abs(self):
        module = Abs()  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_acos(self):
        test_comb = [
            {
                QCOM_MODULE: [Acos()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.rand(3, 4) * 2 - 1,)],
            },
            {
                QCOM_MODULE: [AcosMultiNode()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([0.0, 0.5, -0.5, 1.0, -1.0]),
                        torch.tensor([0.1, -0.1, 0.9, -0.9, 0.0]),
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_acosh(self):
        module = Acosh()  # noqa: F405
        sample_input = (torch.tensor([1.0, 1.5, 2.0, 3.0, 5.0, 10.0]).reshape(2, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_adaptive_avg_pool1d(self):
        module = AdaptiveAvgPool1D()  # noqa: F405
        sample_input = (torch.randn(1, 512, 7),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_adaptive_avg_pool2d(self):
        module = AdaptiveAvgPool2D()  # noqa: F405
        sample_input = (torch.randn(1, 512, 7, 7),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_adaptive_avg_pool3d(self):
        # NOTE: Support the cases mod(input_dhw, output_dhw) = 0
        modules = [
            AdaptiveAvgPool3D((2, 2, 2)),  # noqa: F405
            AdaptiveAvgPool3D((8)),  # noqa: F405
            AdaptiveAvgPool3D((2, None, None)),  # noqa: F405
        ]
        sample_inputs = [
            (torch.randn(1, 512, 16, 8, 16),),
        ]
        for j in range(len(sample_inputs)):
            for i, module in enumerate(modules):
                with self.subTest(i=i):
                    module = self.get_qdq_module(module, sample_inputs[j])
                    self.lower_module_and_test_output(module, sample_inputs[j])

    def test_qnn_backend_adaptive_max_pool2d(self):
        sample_input = (torch.randn(1, 512, 24, 24),)
        # NOTE: Currently, we only support the return_indices is False and default is False.
        # NOTE: Currently, we only support the case mod(in_w, out_w)=0 and mod(in_h, out_h)=0.
        modules = [
            AdaptiveMaxPool2D((1, 1), False),  # noqa: F405
            AdaptiveMaxPool2D((4, 4)),  # noqa: F405
            AdaptiveMaxPool2D((24, 24)),  # noqa: F405
            AdaptiveMaxPool2D((None, 4)),  # noqa: F405
            AdaptiveMaxPool2D((12, None)),  # noqa: F405
        ]
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module_one = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module_one, sample_input)

    def test_qnn_backend_addmm(self):
        test_comb = [
            {
                QCOM_MODULE: [AddMM()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(8), torch.randn(4, 3), torch.randn(3, 8)),
                ],
            },
            {
                QCOM_MODULE: [AddMM(alpha=2, beta=3)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(8), torch.randn(4, 3), torch.randn(3, 8)),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_alias(self):
        module = Alias()  # noqa: F405
        sample_input = (torch.randn(1, 10),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_amax(self):
        modules = [
            AMax(dim=1, keepdim=False),  # noqa: F405
            AMax(dim=1, keepdim=True),  # noqa: F405
            AMax(),  # noqa: F405
        ]
        sample_input = (torch.randn(4, 4),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_amax_conv(self):
        sample_input = (torch.randn(2, 3, 64, 64),)  # [batch, channels, height, width]
        module = AMaxFollowingConv2D(  # noqa: F405
            in_channels=3, out_channels=16, kernel_size=3, dim=-1, keepdim=False
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_amin(self):
        modules = [
            AMin(dim=1, keepdim=False),  # noqa: F405
            AMin(dim=1, keepdim=True),  # noqa: F405
            AMin(),  # noqa: F405
        ]
        sample_input = (torch.randn(4, 4),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_any(self):
        modules = [Any(), Any(dim=[0, 1]), Any(dim=1, keepdim=True)]  # noqa: F405
        sample_input = (torch.randn(3, 3, 3) > 0,)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input, bypass_check=True)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_arange(self):
        modules = [
            Arange(start=1, end=6, step=0.5, dtype=torch.float32),  # noqa: F405
        ]
        sample_input = (torch.randn(10),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_argmax(self):
        test_cases = [
            {
                QCOM_MODULE: Argmax(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(16, 3, 4, 4),),
            },
            {
                QCOM_MODULE: Argmax(dim=0, keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(16, 3, 4, 4),),
            },
            {
                QCOM_MODULE: Argmax(dim=1, keepdim=False),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(8, 5),),
            },
            {
                QCOM_MODULE: Argmax(dim=None, keepdim=False),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.tensor([5.0]),),
            },
            {
                QCOM_MODULE: Argmax(dim=2, keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(2, 3, 4),),
            },
        ]

        for i, case in enumerate(test_cases):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    case[QCOM_MODULE], case[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, case[QCOM_SAMPLE_INPUTS])

    def test_qnn_backend_argmin(self):
        test_cases = [
            {
                QCOM_MODULE: Argmin(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(16, 3, 4, 4),),
            },
            {
                QCOM_MODULE: Argmin(dim=0, keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(16, 3, 4, 4),),
            },
            {
                QCOM_MODULE: Argmin(dim=1, keepdim=False),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(8, 5),),
            },
            {
                QCOM_MODULE: Argmin(dim=None, keepdim=False),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.tensor([5.0]),),
            },
            {
                QCOM_MODULE: Argmin(dim=2, keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(2, 3, 4),),
            },
        ]

        for i, case in enumerate(test_cases):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    case[QCOM_MODULE], case[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, case[QCOM_SAMPLE_INPUTS])

    def test_qnn_backend_as_strided(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    AsStrided(  # noqa: F405
                        size=[2, 2], stride=[4, 1], storage_offset=0
                    ),
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(4, 4),)],
            },
            {
                QCOM_MODULE: [
                    AsStrided(  # noqa: F405
                        size=[2, 3], stride=[6, 2], storage_offset=1
                    ),
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(4, 4),)],
            },
            {
                QCOM_MODULE: [
                    AsStrided(  # noqa: F405
                        size=[3, 4], stride=[1, 3], storage_offset=0
                    ),
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(3, 4),)],
            },
            {
                QCOM_MODULE: [
                    AsStrided(size=[4], stride=[2], storage_offset=0),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(8),)],
            },
            {
                QCOM_MODULE: [
                    AsStrided(  # noqa: F405
                        size=[2, 2, 2], stride=[8, 4, 1], storage_offset=0
                    ),
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(16),)],
            },
        ]
        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_asin(self):
        module = Asin()  # noqa: F405
        sample_input = (torch.rand([3, 4]) * 2 - 1,)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_asinh(self):
        module = Asinh()  # noqa: F405
        sample_input = (torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]).reshape(2, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_atan(self):
        sample_input = (torch.randn(3, 4),)
        module = Atan()  # noqa: F405
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_atan2(self):
        test_comb = [
            {
                QCOM_MODULE: [Atan2()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 0.0]),
                        torch.tensor([1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0]),
                    )
                ],
            },
            {
                QCOM_MODULE: [Atan2MultiNode()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([1.0, -1.0, 1.0, -1.0]),
                        torch.tensor([1.0, -1.0, -1.0, 1.0]),
                        torch.tensor([1.0, -1.0, 1.0, -1.0]),
                        torch.tensor([-1.0, 1.0, 0.0, 0.0]),
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_atanh(self):
        module = Atanh()  # noqa: F405
        sample_input = (torch.tensor([-0.9, -0.5, -0.1, 0.1, 0.5, 0.9]).reshape(2, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_avg_pool1d(self):
        module = AvgPool1D()  # noqa: F405
        sample_input = (torch.randn(1, 512, 7),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_avg_pool2d(self):
        modules = [
            AvgPoolModule((2, 2), (1, 1), (1, 1), False),  # noqa: F405
            # AvgPoolModule((1280, 1280), (1280, 1280), (0, 0), True),  # noqa: F405
            # AvgPoolModule((1280, 1280), (1280, 1280), (320, 320), True),  # noqa: F405
        ]  # noqa: F405
        sample_inputs = [
            (torch.randn(1, 3, 2, 2),),
            # (torch.randn(1, 1280, 7, 7),),
            # (torch.randn(1, 1280, 7, 7),),
        ]
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_inputs[i])
                self.lower_module_and_test_output(module, sample_inputs[i])

    def test_qnn_backend_avg_pool3d(self):
        # NOTE: Support the cases mod(input_dhw, filter_dhw) = 0
        # NOTE: The pad should be at most half of effective kernel size.
        modules = [
            AvgPool3d((8), (2), (1), True, True),  # noqa: F405
            AvgPool3d((8), (2), (1), True, False),  # noqa: F405
            AvgPool3d((8), (2), (1), False, False),  # noqa: F405
            AvgPool3d((16, 16, 16), (4, 4, 4), (1, 1, 1), False, True),  # noqa: F405
            AvgPool3d((8, 8, 8), (2, 2, 2), (1, 1, 1), True, True),  # noqa: F405
            AvgPool3d((12, 12, 12), (4, 6, 2), (0, 0, 0), True, True),  # noqa: F405
        ]
        sample_inputs = [
            (torch.randn(1, 3, 64, 48, 32),),
        ]
        for j in range(len(sample_inputs)):
            for i, module in enumerate(modules):
                with self.subTest(i=i):
                    module = self.get_qdq_module(module, sample_inputs[j])
                    self.lower_module_and_test_output(module, sample_inputs[j])

    def test_qnn_backend_batch_norm(self):
        modules = [BatchNorm(32), BatchNorm(32, False)]  # noqa: F405
        sample_input = (torch.randn([4, 32, 16, 16]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_bmm(self):
        module = Bmm()  # noqa: F405
        torch.manual_seed(8)
        sample_input = (torch.randn([4, 8, 32]), torch.randn([4, 32, 8]))
        quant_dtype = [QuantDtype.use_8a8w, QuantDtype.use_16a8w]
        for i, qdtype in enumerate(quant_dtype):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(
                    module, sample_input, quant_dtype=qdtype
                )
                self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_cast(self):
        # With rtol 1, any output between 0 and twice the reference passes, so
        # a uint8 cast that gives only 0 or 1 would pass too.
        self.rtol = 1e-1
        modules = [CastMultiUsers(), CastToFloat()]  # noqa: F405
        sample_inputs = [
            (torch.randint(0, 3, size=(3, 3)), torch.randn(3, 3)),
            (torch.arange(256, dtype=torch.uint8).reshape(16, 16),),
        ]
        for i, (module, sample_input) in enumerate(zip(modules, sample_inputs)):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cast_int_to_float(self):
        # absolute: the class rtol of 1 accepts the raw integer copied into the
        # fixed-point tensor
        self.atol, self.rtol = 1, 0
        y = torch.randn(3, 3)
        cases = {
            # x + 1 runs after I64toI32, so the cast reads int32
            "int32": (True, torch.randint(0, 80, size=(3, 3))),
            # the int32 cast I64toI32 adds is fused into this one
            "int64": (False, torch.randint(0, 80, size=(3, 3))),
            "uint8": (False, torch.randint(0, 80, size=(3, 3), dtype=torch.uint8)),
        }
        for quant_dtype in (QuantDtype.use_8a8w, QuantDtype.use_16a8w):
            for name, (add_one, x) in cases.items():
                with self.subTest(quant_dtype=quant_dtype, input=name):
                    sample_input = (x, y)
                    module = self.get_qdq_module(
                        CastIntToFloat(add_one),  # noqa: F405
                        sample_input,
                        quant_dtype=quant_dtype,
                    )
                    self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cat(self):
        modules = [Cat2(), Cat3(), Cat4(), Cat5(), CatBoolConstant()]  # noqa: F405
        sample_input = (torch.randn(1, 1, 2, 2), torch.randn(1, 1, 4, 2))
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cdist(self):
        module = CDist()  # noqa: F405
        sample_input = (
            torch.randn(1, 125, 256),
            torch.randn(1, 2048, 256),
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cdist_forward(self):
        module = CDistForward()  # noqa: F405
        sample_input = (
            torch.randn(1, 125, 256),
            torch.randn(1, 2048, 256),
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pdist(self):
        module = PDist()  # noqa: F405
        sample_input = (torch.randn(8, 64),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pdist_forward(self):
        module = PDistForward()  # noqa: F405
        sample_input = (torch.randn(8, 64),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_channel_shuffle(self):
        module = ChannelShuffle(2)  # noqa: F405
        sample_input = (torch.randn(1, 4, 3, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_chunk_single(self):
        module = Chunk()  # noqa: F405
        sample_input = (torch.randn(1, 1, 4, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_clamp(self):
        modules = [Clamp(), ClampMin(1e-10), ClampMax(1e10)]  # noqa: F405
        sample_input = (torch.randn((9, 4, 5, 3)),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv1d(self):
        modules = [Conv1dSequential(), Conv1dSequential(bias=False)]  # noqa: F405
        sample_input = (torch.randn([1, 1, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_conv1d_batch_norm(self):
        modules = [Conv1dBn(), Conv1dBn(bias=False)]  # noqa: F405
        sample_input = (torch.randn([1, 2048, 858]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d(self):
        modules = [Conv2dSequential(), Conv2dSequential(bias=False)]  # noqa: F405
        sample_input = (torch.randn([1, 1, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_block(self):
        o_ch, i_ch, kernel, padding = 32, 512, (1, 1), 0

        modules = [
            Conv2dSingle(  # noqa: F405
                bias=False,
                in_channel=i_ch,
                out_channel=o_ch,
                kernel_size=kernel,
                padding=padding,
            ),
            Conv2dSingle(  # noqa: F405
                in_channel=i_ch,
                out_channel=o_ch,
                kernel_size=kernel,
                padding=padding,
            ),
        ]

        sample_input = (torch.randn(1, i_ch, 1, o_ch),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                # update block size for convolution weight (OIHW)
                # channel dimension(O) is defaultly sliced in QNN
                # divide dimension(I) into 16 groups
                module = self.get_qdq_module(
                    module,
                    sample_input,
                    quant_dtype=QuantDtype.use_16a4w_block,
                    block_size_map={"conv2d": (1, 32, 1, 1)},
                )
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_channel_last(self):
        modules = [
            Conv2dSequential(channel_last=True),  # noqa: F405
            Conv2dSequential(bias=False, channel_last=True),  # noqa: F405
        ]
        sample_input = (torch.randn([1, 1, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv3d_sequential(self):
        modules = [Conv3dSequential(), Conv3dSequential(bias=False)]  # noqa: F405
        sample_input = (torch.randn([2, 1, 10, 32, 32]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_conv_transpose1d(self):
        modules = [
            ConvTranspose1dSingle(),  # noqa: F405
            ConvTranspose1dSingle(bias=False),  # noqa: F405
            ConvTranspose1dSingle(dilation=2),  # noqa: F405
            ConvTranspose1dSingle(  # noqa: F405
                bias=False,
                kernel_size=2,
                stride=1,
                padding=2,
                dilation=2,
            ),
            ConvTranspose1dSingle(  # noqa: F405
                kernel_size=2,
                stride=1,
                padding=2,
            ),
        ]
        sample_input = (torch.randn([1, 1, 16]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv_transpose2d(self):
        test_comb = [
            {
                QCOM_MODULE: [ConvTranspose2dSingle()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 1, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [ConvTranspose2dSingle(bias=False)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 1, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [
                    ConvTranspose2dSingle(  # noqa: F405
                        in_channels=2,
                        out_channels=3,
                        dilation=2,
                        kernel_size=3,
                        stride=2,
                    )
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 2, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [
                    ConvTranspose2dSingle(  # noqa: F405
                        in_channels=2,
                        out_channels=3,
                        dilation=(2, 3),
                        kernel_size=3,
                        stride=2,
                    )
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 2, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [
                    ConvTranspose2dSingle(  # noqa: F405
                        in_channels=2,
                        out_channels=3,
                        dilation=(2, 1),
                        kernel_size=3,
                        stride=2,
                    )
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 2, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [
                    ConvTranspose2dSingle(  # noqa: F405
                        in_channels=2,
                        out_channels=3,
                        dilation=(2, 1),
                        kernel_size=3,
                        stride=2,
                    )
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(1, 2, 16, 16),),
                ],
            },
            {
                QCOM_MODULE: [
                    ConvTranspose2dSingle(  # noqa: F405
                        in_channels=6,
                        out_channels=6,
                        kernel_size=3,
                        padding=0,
                        groups=2,
                    )
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(4, 6, 16, 16),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        gm = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(gm, sample_input)

    @unittest.skip("As of QNN 2.37, transpose conv block quant is not supported")
    def test_qnn_backend_conv_transpose2d_block(self):
        i_ch, o_ch, kernel, padding = 128, 32, (1, 1), 0
        modules = [
            ConvTranspose2dSingle(  # noqa: F405
                bias=False,
                in_channels=i_ch,
                out_channels=o_ch,
                kernel_size=kernel,
                padding=padding,
            ),
            ConvTranspose2dSingle(  # noqa: F405
                in_channels=i_ch,
                out_channels=o_ch,
                kernel_size=kernel,
                padding=padding,
            ),
        ]

        sample_input = (torch.randn(1, 128, 16, 16),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    module,
                    sample_input,
                    quant_dtype=QuantDtype.use_16a4w_block,
                    block_size_map={"conv_transpose2d": (16, 1, 1, 1)},
                )
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv_transpose3d(self):
        modules = [
            ConvTranspose3dSingle(),  # noqa: F405
            ConvTranspose3dSingle(bias=False),  # noqa: F405
            ConvTranspose3dSingle(dilation=2),  # noqa: F405
            ConvTranspose3dSingle(dilation=(3, 2, 3)),  # noqa: F405
        ]
        sample_input = (torch.randn([1, 1, 3, 3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cos(self):
        module = Cos()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cosh(self):
        module = Cosh()  # noqa: F405
        sample_input = (torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]).reshape(2, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_cumsum(self):
        module = CumSum()  # noqa: F405
        sample_input = (torch.randn(4),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_diagonal(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    Diagonal(),  # noqa: F405
                    Diagonal(offset=1),  # noqa: F405
                    Diagonal(offset=-1),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(4, 4),)],
            },
            {
                QCOM_MODULE: [
                    Diagonal(),  # noqa: F405
                    Diagonal(offset=1),  # noqa: F405
                    Diagonal(offset=-1),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(3, 5),)],
            },
            {
                QCOM_MODULE: [
                    Diagonal(offset=0, dim1=1, dim2=2),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 4, 4),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_div_mode(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    DivMode(rounding_mode=None),  # noqa: F405
                    DivMode(rounding_mode="trunc"),  # noqa: F405
                    DivMode(rounding_mode="floor"),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([7.0, 5.0, -3.0, 8.0, 1.0, 9.0]).reshape(2, 3),
                        torch.tensor([2.0, 3.0, 2.0, 5.0, 4.0, 2.0]).reshape(2, 3),
                    ),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_div_scalar_mode(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    DivScalarMode(scalar=2.0, rounding_mode="trunc"),  # noqa: F405
                    DivScalarMode(scalar=3.0, rounding_mode="floor"),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.tensor([7.0, 5.0, -3.0, 8.0, 1.0, 9.0]).reshape(2, 3),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_einsum_outer_product(self):
        module = EinsumOuterProduct()  # noqa: F405
        x = torch.randn(5)
        y = torch.randn(4)
        sample_input = (
            x,
            y,
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_einsum_bilinear(self):
        module = EinsumBilinear()  # noqa: F405
        bn = torch.randn(2, 5)
        anm = torch.randn(3, 5, 4)
        bm = torch.randn(2, 4)
        sample_input = (
            bn,
            anm,
            bm,
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_add(self):
        test_comb = [
            {
                QCOM_MODULE: [Add()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(2, 5, 1, 3), torch.randn(2, 5, 1, 3)),
                    (torch.randn([2, 5, 1, 3]), torch.randn([4, 1])),
                ],
            },
            {
                QCOM_MODULE: [AddConstantFloat(), AddConstantLong()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [
                    AddAlpha(alpha=2),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([[1.2, 1.3, 1.4]]),
                        torch.tensor([[0.8, 1.6, 0.2]]),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    AddAlphaConstant(alpha=2, constant_first=True),  # noqa: F405
                    AddAlphaConstant(alpha=2, constant_first=False),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.tensor([[1.2, 1.3, 1.4]]),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        gm = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(gm, sample_input)

    def test_qnn_backend_element_wise_and(self):
        module = And(torch.tensor(1.7), torch.tensor(0.2))  # noqa: F405
        sample_input = (
            torch.tensor([1, 0, 1, 0], dtype=torch.bool),
            torch.tensor([1, 1, 0, 0], dtype=torch.bool),
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_ceil(self):
        module = Ceil()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_div(self):
        eps = 1e-03
        torch.manual_seed(8)
        test_comb = [
            {
                QCOM_MODULE: [Div()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(2, 5, 1, 3), eps + torch.randn(2, 5, 1, 3)),
                    (torch.randn([2, 5, 1, 3]), eps + torch.randn([4, 1])),
                ],
            },
            {
                QCOM_MODULE: [DivConstantFloat(), DivConstantLong()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        gm = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(gm, sample_input)

    def test_qnn_backend_element_wise_mul(self):
        test_comb = [
            {
                QCOM_MODULE: [Mul()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(2, 5, 1, 3), torch.randn(2, 5, 1, 3)),
                    (torch.randn([2, 5, 1, 3]), torch.randn([4, 1])),
                ],
            },
            {
                QCOM_MODULE: [MulConstantFloat(), MulConstantLong()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [MulScalar()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        gm = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(gm, sample_input)

    def test_qnn_backend_element_wise_or(self):
        test_comb = [
            {
                QCOM_MODULE: OrBitWise(  # noqa: F405
                    torch.tensor(1.7), torch.tensor(0.2)
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([1, 0, 1, 0], dtype=torch.bool),
                    torch.tensor([1, 1, 0, 0], dtype=torch.bool),
                ),
            },
            {
                QCOM_MODULE: OrOperator(  # noqa: F405
                    torch.tensor(1.5), torch.tensor(-1.2)
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.full((3, 3), 1).triu(),
                    torch.full((3, 3), 1).tril(diagonal=0),
                ),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, test[QCOM_SAMPLE_INPUTS])

    def test_qnn_backend_element_wise_sqrt(self):
        modules = [Sqrt(), SqrtConstant()]  # noqa: F405
        for i, module in enumerate(modules):
            sample_input = (torch.rand([3, 1]),)
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_sub(self):
        test_comb = [
            {
                QCOM_MODULE: [Sub()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(2, 5, 1, 3), torch.randn(2, 5, 1, 3)),
                    (torch.randn([2, 5, 1, 3]), torch.randn([4, 1])),
                ],
            },
            {
                QCOM_MODULE: [SubConstantFloat(), SubConstantLong()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [
                    SubAlpha(alpha=2),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([[1.2, 1.3, 1.4]]),
                        torch.tensor([[0.8, 1.6, 0.2]]),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    SubAlphaConstant(alpha=2, constant_first=True),  # noqa: F405
                    SubAlphaConstant(alpha=2, constant_first=False),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.tensor([[1.2, 1.3, 1.4]]),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        gm = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(gm, sample_input)

    def test_qnn_backend_elu(self):
        module = Elu()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_embedding(self):
        modules = [Embedding(), Embedding()]  # noqa: F405
        sample_input = (torch.Tensor([[1, 2, 4, 5], [4, 3, 2, 9]]).to(torch.int32),)
        quant_dtype = [QuantDtype.use_8a8w, QuantDtype.use_16a4w]
        for i, qdtype in enumerate(quant_dtype):
            with self.subTest(i=i):
                modules[i] = self.get_qdq_module(
                    modules[i], sample_input, quant_dtype=qdtype
                )
                self.lower_module_and_test_output(modules[i], sample_input)

    @unittest.skipIf(is_qnn_sdk_version_less_than("2.48"), "UT pass after QNN 2.48")
    def test_qnn_backend_embedding_per_channel(self):
        module = Embedding()  # noqa: F405
        sample_input = (torch.Tensor([1, 2, 4, 5]).to(torch.int32),)
        quant_dtype = [QuantDtype.use_16a8w, QuantDtype.use_16a4w]
        for i, qdtype in enumerate(quant_dtype):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(
                    module,
                    sample_input,
                    quant_dtype=qdtype,
                    is_embedding_per_channel=True,
                )
                self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_empty(self):
        module = EmptyMemoryFormat()  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4),)
        qdq_module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_empty_strided(self):
        module = EmptyStrided((2, 3), (1, 2))  # noqa: F405
        sample_input = (torch.randn(2, 3),)
        qdq_module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_equal(self):
        test_comb = [
            {
                QCOM_MODULE: Equal(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: EqualConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, test[QCOM_SAMPLE_INPUTS])

    def test_qnn_backend_expand(self):
        modules = [ExpandAs(), ExpandCopy()]  # noqa: F405
        sample_inputs = [
            (torch.randn([3, 1]),),
            (torch.randn([4]),),
        ]
        index = 0
        for module in modules:
            for sample_input in sample_inputs:
                with self.subTest(i=index):
                    index += 1
                    module = self.get_qdq_module(module, sample_input)
                    self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_expm1(self):
        sample_input = (torch.randn(3, 4, 5),)
        module = ExpM1()  # noqa: F405
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_fill(self):
        module = Fill(3.14)  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_flip(self):
        sample_input = (torch.randn(3, 4, 5, 6),)
        module = Flip()  # noqa: F405
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_float64(self):
        # The default rtol of 1 would pass a float64 result of zeros.
        self.rtol = 1e-1
        module = Float64Math()  # noqa: F405
        sample_input = (torch.linspace(0, 1, 8),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_floor(self):
        sample_input = (torch.randn(3, 4),)
        module = Floor()  # noqa: F405
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_floor_divide(self):
        eps = 1e-03
        test_comb = [
            {
                QCOM_MODULE: [FloorDiv()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.randint(-100, 100, (10, 10)), torch.full((10, 10), 3)),
                    (
                        torch.randint(-100, 100, (10, 10)).float(),
                        torch.full((10, 10), 2.5),
                    ),
                    (torch.randint(-1000, 1000, (10, 10)), torch.full((10, 10), 100)),
                    (torch.randint(0, 24000, (300,)), torch.full((300,), 80)),
                    (torch.randint(-30000, 30000, (10, 10)), torch.full((10, 10), -7)),
                    (torch.tensor([10]), torch.arange(1, 5)),
                    (torch.arange(-10, 10), torch.tensor([2])),
                    (torch.randint(-100, 100, (20,)), torch.full((20,), 2)),
                    (torch.randint(-100, 100, (5, 10)), torch.full((5, 10), 2)),
                    (torch.randint(-100, 100, (3, 4, 5)), torch.full((3, 4, 5), 2)),
                    (
                        torch.randint(-100, 100, (2, 3, 4, 5)),
                        torch.full((2, 3, 4, 5), 2),
                    ),
                    (torch.randn(2, 5, 1, 3), eps + torch.randn(2, 5, 1, 3)),
                    (torch.randn([2, 5, 1, 3]), eps + torch.randn([4, 1])),
                ],
            },
            {
                QCOM_MODULE: [FloorDivConstantFloat()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [
                    FloorDivConstantInt(),  # noqa: F405
                    FloorDivConstantInt(constant=-4),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randint(-24000, 24000, (300,)),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        # Support int input cases with bypass_check=True
                        gm = self.get_qdq_module(
                            module, sample_input, bypass_check=True
                        )
                        self.lower_module_and_test_output(gm, sample_input)

    def test_qnn_backend_fold(self):
        sample_input = (torch.randn(3, 512, 256),)
        module = Fold()  # noqa: F405
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_full(self):
        shape = (1, 2, 3, 4)
        module = Full(0.5, shape)  # noqa: F405
        sample_input = (torch.randn(shape),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_full_like(self):
        module = FullLike(0.5)  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_full_like_shape_only(self):
        # The default rtol of 1 would pass a full of zeros.
        self.rtol = 1e-1
        sample_input = (torch.randn(2, 3), torch.randn(2, 3))
        module = FullLikeShapeOnly(scale_y=False)  # noqa: F405
        module = self.get_qdq_module(module, sample_input)
        # A full alone reads nothing at runtime, so HTP leaves it on CPU.
        is_htp = get_backend_type(self.backend) == QnnExecuTorchBackendType.kHtpBackend
        self.lower_module_and_test_output(
            module, sample_input, expected_partitions=0 if is_htp else 1
        )

    def test_qnn_backend_gather(self):
        modules = [
            Gather(),  # noqa: F405
            # TODO: resolve accuracy problem
            # GatherArgmin(),  # noqa: F405
            # TODO: There is a accuracy regression after 2.37
            # GatherWhere(),  # noqa: F405
        ]
        # shape = (2, 2, 3, 4)
        sample_inputs = [
            (
                torch.arange(128, dtype=torch.float32).view(64, 2),
                torch.ones(64, 2, dtype=torch.int64),
            ),
            # (torch.arange(128, dtype=torch.float32).view(64, 2),),
            # (torch.randn(shape), torch.randn(shape)),
        ]
        for i, (module, sample_input) in enumerate(zip(modules, sample_inputs)):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_gelu(self):
        module = Gelu()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_grid_sampler(self):
        modes = ["bilinear", "nearest"]
        padding_modes = ["zeros", "border", "reflection"]
        align_corners = [False, True]
        grid_samples = [
            GridSample(mode, pad, align)  # noqa: F405
            for mode, pad, align in itertools.product(
                modes, padding_modes, align_corners
            )
        ]
        sample_inputs = [
            (
                torch.randn(1, 12, 14, 14),
                torch.randn(1, 3, 3, 2),
            ),  # for grid_sampler 2d
            (
                torch.randn(1, 15, 9, 17, 33),
                torch.randn(1, 7, 8, 9, 3),
            ),  # for grid_sampler 3d
        ]
        for j in range(len(sample_inputs)):
            for i, module in enumerate(grid_samples):
                with self.subTest(i=i, j=j, module=module):
                    module = self.get_qdq_module(
                        module, sample_inputs[j], quant_dtype=QuantDtype.use_16a16w
                    )
                    self.lower_module_and_test_output(module, sample_inputs[j])

    def test_qnn_backend_glu(self):
        modules = [torch.nn.GLU(), torch.nn.GLU(dim=0)]
        sample_input = (torch.randn(2, 5, 1, 4),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_greater_equal(self):
        test_comb = [
            {
                QCOM_MODULE: GreaterEqual(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: GreaterEqualConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, test[QCOM_SAMPLE_INPUTS])

    def test_qnn_backend_greater_than(self):
        test_comb = [
            {
                QCOM_MODULE: GreaterThan(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: GreaterThanConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, test[QCOM_SAMPLE_INPUTS])

    def test_qnn_backend_group_norm(self):
        modules = [GroupNorm(), GroupNorm(bias=False)]  # noqa: F405
        sample_input = (torch.randn(3, 32, 56, 56),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.47"),
        "UT pass after QNN 2.47.",
    )
    def test_qnn_backend_hadamard_transform_linear(self):
        if get_backend_type(self.backend) != QnnExecuTorchBackendType.kHtpBackend:
            self.skipTest("The op is only supported on HTP")
        if self.enable_x86_64:
            self.skipTest(
                "At the moment, testing is only being conducted on the device."
            )
        # A failed Hadamard match silently falls back to FullyConnected and still
        # produces correct outputs, so output parity alone can't confirm the
        # fast-path was taken. Inspect the QHAS op types from optrace and assert
        # HadamardTransform appears.
        sample_inputs = [
            (torch.randn([1, 128]),),
            (torch.randn([1, 4, 128]),),
            (torch.randn([1, 2, 4, 128]),),
        ]
        for sample_input, per_channel in itertools.product(
            sample_inputs, (False, True)
        ):
            with self.subTest(
                ndim=sample_input[0].dim(),
                per_channel=per_channel,
            ):
                module = HadamardLinear(dim=128)  # noqa: F405
                module = self.get_qdq_module(
                    module,
                    sample_input,
                    is_linear_per_channel=per_channel,
                    quant_dtype=QuantDtype.use_16a8w,
                )
                backend_options = generate_htp_compiler_spec(use_fp16=False)
                compiler_spec = generate_qnn_executorch_compiler_spec(
                    soc_model=self.chipset_table[TestQNN.soc_model],
                    backend_options=backend_options,
                    profile_level=3,
                )
                with tempfile.TemporaryDirectory() as tmp_dir:
                    edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                        module, sample_input, compiler_spec
                    ).to_executorch()
                    pte_path = f"{tmp_dir}/model.pte"
                    with open(pte_path, "wb") as f:
                        edge_prog_mgr.write_to_file(f)
                    device = self.get_device_tool(pte_path)
                    artifacts = generate_htp_profile_result(
                        artifact_dir=tmp_dir,
                        soc_id=self.chipset_table[TestQNN.soc_model],
                        pte_path=pte_path,
                        inputs=[sample_input],
                        device=device,
                    )
                    htp_ops = []
                    for artifact in artifacts:
                        self.assertIsNotNone(artifact.qhas_json)
                        with open(artifact.qhas_json, "r") as qhas_file:
                            qhas_data = json.load(qhas_file)
                        for row in qhas_data["data"]["qnn_op_types"]["data"]:
                            htp_ops.append(row["op"])
                    self.assertTrue(
                        any("HadamardTransform" in op for op in htp_ops),
                        "Expected linear to be lowered to HadamardTransform "
                        f"(likely fell back to FullyConnected), got: {htp_ops}",
                    )
                    self.verify_output(module, sample_input, edge_prog_mgr)

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.47"),
        "UT pass after QNN 2.47.",
    )
    def test_qnn_backend_hadamard_transform_matmul(self):
        if get_backend_type(self.backend) != QnnExecuTorchBackendType.kHtpBackend:
            self.skipTest("The op is only supported on HTP")
        if self.enable_x86_64:
            self.skipTest(
                "At the moment, testing is only being conducted on the device."
            )
        # A failed Hadamard match silently falls back to MatMul and still produces
        # correct outputs, so inspect the QHAS op types and assert HadamardTransform.
        sample_inputs = [
            (torch.randn([1, 128]),),
            (torch.randn([1, 4, 128]),),
            (torch.randn([1, 2, 4, 128]),),
        ]
        for sample_input in sample_inputs:
            with self.subTest(ndim=sample_input[0].dim()):
                module = HadamardMatMul(dim=128)  # noqa: F405
                module = self.get_qdq_module(
                    module,
                    sample_input,
                    quant_dtype=QuantDtype.use_16a8w,
                )
                backend_options = generate_htp_compiler_spec(use_fp16=False)
                compiler_spec = generate_qnn_executorch_compiler_spec(
                    soc_model=self.chipset_table[TestQNN.soc_model],
                    backend_options=backend_options,
                    profile_level=3,
                )
                with tempfile.TemporaryDirectory() as tmp_dir:
                    edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                        module, sample_input, compiler_spec
                    ).to_executorch()
                    pte_path = f"{tmp_dir}/model.pte"
                    with open(pte_path, "wb") as f:
                        edge_prog_mgr.write_to_file(f)
                    device = self.get_device_tool(pte_path)
                    artifacts = generate_htp_profile_result(
                        artifact_dir=tmp_dir,
                        soc_id=self.chipset_table[TestQNN.soc_model],
                        pte_path=pte_path,
                        inputs=[sample_input],
                        device=device,
                    )
                    htp_ops = []
                    for artifact in artifacts:
                        self.assertIsNotNone(artifact.qhas_json)
                        with open(artifact.qhas_json, "r") as qhas_file:
                            qhas_data = json.load(qhas_file)
                        for row in qhas_data["data"]["qnn_op_types"]["data"]:
                            htp_ops.append(row["op"])
                    self.assertTrue(
                        any("HadamardTransform" in op for op in htp_ops),
                        "Expected matmul to be lowered to HadamardTransform "
                        f"(likely fell back to MatMul), got: {htp_ops}",
                    )
                    self.verify_output(module, sample_input, edge_prog_mgr)

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.47"),
        "UT pass after QNN 2.47.",
    )
    def test_qnn_backend_hadamard_transform_conv(self):
        if get_backend_type(self.backend) != QnnExecuTorchBackendType.kHtpBackend:
            self.skipTest("The op is only supported on HTP")
        if self.enable_x86_64:
            self.skipTest(
                "At the moment, testing is only being conducted on the device."
            )
        # A failed Hadamard match silently falls back to Conv and still produces
        # correct outputs, so inspect the QHAS op types and assert HadamardTransform.
        sample_input = (torch.randn([1, 128, 4, 4]),)
        module = HadamardConv(dim=128)  # noqa: F405
        module = self.get_qdq_module(
            module,
            sample_input,
            quant_dtype=QuantDtype.use_16a8w,
        )
        backend_options = generate_htp_compiler_spec(use_fp16=False)
        compiler_spec = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            profile_level=3,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                module, sample_input, compiler_spec
            ).to_executorch()
            pte_path = f"{tmp_dir}/model.pte"
            with open(pte_path, "wb") as f:
                edge_prog_mgr.write_to_file(f)
            device = self.get_device_tool(pte_path)
            artifacts = generate_htp_profile_result(
                artifact_dir=tmp_dir,
                soc_id=self.chipset_table[TestQNN.soc_model],
                pte_path=pte_path,
                inputs=[sample_input],
                device=device,
            )
            htp_ops = []
            for artifact in artifacts:
                self.assertIsNotNone(artifact.qhas_json)
                with open(artifact.qhas_json, "r") as qhas_file:
                    qhas_data = json.load(qhas_file)
                for row in qhas_data["data"]["qnn_op_types"]["data"]:
                    htp_ops.append(row["op"])
            self.assertTrue(
                any("HadamardTransform" in op for op in htp_ops),
                "Expected conv to be lowered to HadamardTransform "
                f"(likely fell back to Conv), got: {htp_ops}",
            )
            self.verify_output(module, sample_input, edge_prog_mgr)

    def test_qnn_backend_hardsigmoid(self):
        module = HardSigmoid()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_hardswish(self):
        module = HardSwish()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_hardtanh(self):
        module = HardTanh()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_index(self):
        modules = [Index(0), Index(1), Index(2)]  # noqa: F405
        sample_input = (torch.randn([8, 172, 64]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_index_copy(self):
        test_comb = [
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=1, skip_mutable_buffer=False
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2], dtype=torch.int64),
                    torch.randn([1, 1, 12, 64]),
                ),
            },
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=2, skip_mutable_buffer=False
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2], dtype=torch.int64),
                    torch.randn([1, 1024, 1, 64]),
                ),
            },
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=2, skip_mutable_buffer=False
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2, 5], dtype=torch.int64),
                    torch.randn([1, 1024, 2, 64]),
                ),
            },
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=1, skip_mutable_buffer=True
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2], dtype=torch.int64),
                    torch.randn([1, 1, 12, 64]),
                ),
            },
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=2, skip_mutable_buffer=True
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2], dtype=torch.int64),
                    torch.randn([1, 1024, 1, 64]),
                ),
            },
            {
                QCOM_MODULE: IndexCopy(  # noqa: F405
                    copy_dim=2, skip_mutable_buffer=True
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([2, 5], dtype=torch.int64),
                    torch.randn([1, 1024, 2, 64]),
                ),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(
                    module,
                    test[QCOM_SAMPLE_INPUTS],
                    skip_mutable_buffer=test[QCOM_MODULE].skip_mutable_buffer,
                )

    def test_qnn_backend_index_put(self):
        skip_mutable_buffer = [False, True]
        total_test_combo = []
        # mode 0
        sample_inputs = [
            (torch.tensor([0], dtype=torch.int32), torch.randn([1, 1, 12, 64])),
            (torch.tensor([0], dtype=torch.int32), torch.randn([1, 64])),
            (torch.tensor([0, 1], dtype=torch.int32), torch.randn([2, 1, 12, 64])),
            (torch.tensor([0, 1], dtype=torch.int32), torch.randn([1, 64])),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )
        # mode 1
        sample_inputs = [
            (torch.tensor([2], dtype=torch.int32), torch.randn([1, 1, 12, 64])),
            (torch.tensor([2], dtype=torch.int32), torch.randn([1, 64])),
            (torch.tensor([2, 3], dtype=torch.int32), torch.randn([1, 2, 12, 64])),
            (torch.tensor([2, 3], dtype=torch.int32), torch.randn([1, 64])),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )
        # mode 2
        sample_inputs = [
            (torch.tensor([2], dtype=torch.int32), torch.randn([1, 1, 1, 64])),
            (torch.tensor([2], dtype=torch.int32), torch.randn([1, 64])),
            (torch.tensor([0, 1], dtype=torch.int32), torch.randn([1, 1, 2, 64])),
            (torch.tensor([2, 3], dtype=torch.int32), torch.randn([1, 64])),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )
        # mode 3
        sample_inputs = [
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([2, 12, 64]),
            ),
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([1, 64]),
            ),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )
        # mode 4
        sample_inputs = [
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([2, 64]),
            ),
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([1, 64]),
            ),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )
        # mode 5
        sample_inputs = [
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([64]),
            ),
            (
                (
                    torch.tensor([0, 1], dtype=torch.int32),
                    torch.tensor([2, 3], dtype=torch.int32),
                ),
                torch.randn([1]),
            ),
        ]
        total_test_combo.append(
            list(itertools.product(skip_mutable_buffer, sample_inputs))
        )

        for i, test_combo in enumerate(total_test_combo):
            for j, combo in enumerate(test_combo):
                with self.subTest(f"mode_{i}-{j}"):
                    module = self.get_qdq_module(
                        IndexPut(skip_mutable_buffer=combo[0], mode=i),  # noqa: F405
                        combo[1],
                    )
                    self.lower_module_and_test_output(
                        module,
                        combo[1],
                        skip_mutable_buffer=combo[0],
                    )

    def test_qnn_backend_index_put_suite(self):
        accumulate = [False, True]
        in_place = [False, True]
        sample_inputs = [
            # basic
            (
                torch.rand(5, 2) * 100,
                (torch.tensor([0, 2]),),
                torch.tensor([10.0, 20.0]),
            ),
            (torch.rand(5, 2), (torch.tensor([0, 2]),), torch.tensor([10.0, 20.0])),
            # shape
            (torch.rand(5), (torch.tensor([0, 2]),), torch.tensor([10.0, 20.0])),
            (
                torch.rand(5, 2),
                (torch.tensor([0, 2]), torch.tensor([1, 1])),
                torch.tensor([10.0, 20.0]),
            ),
            (
                torch.rand(5, 3, 2),
                (torch.tensor([0, 2]), torch.tensor([1, 1]), torch.tensor([0, 1])),
                torch.tensor([10.0, 20.0]),
            ),
            # TODO: not supported by HTP
            # (
            #     torch.rand(5, 3, 2, 4),
            #     (torch.tensor([0, 2]), torch.tensor([1, 1]), torch.tensor([0, 1]), torch.tensor([2, 3])),
            #     torch.tensor([10.0]),
            # ),
            # indices
            (torch.rand(5, 2), (torch.tensor([2]),), torch.tensor([10.0])),
            (
                torch.rand(5, 3),
                (torch.tensor([0, 2, 4]),),
                torch.tensor([10.0, 20.0, 30.0]),
            ),
            (
                torch.rand(5),
                (torch.tensor([1, 1, 3, 3]),),
                torch.tensor([10.0, 20.0, 30.0, 40.0]),
            ),
            # broadcasting
            (torch.rand(5, 3), (torch.tensor([0, 2, 4]),), torch.tensor([42.0])),
            (
                torch.rand(3, 4),
                (torch.tensor([0, 1]), torch.tensor([1, 2])),
                torch.tensor([10.0, 20.0]),
            ),
            (torch.rand(4, 2), (torch.tensor([0, 2]),), torch.tensor([5.0, 15.0])),
            (
                torch.rand(3, 2, 2),
                (torch.tensor([0, 1]),),
                torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            ),
            (torch.rand(4, 2), (torch.tensor([1, 1, 1]),), torch.tensor([5.0])),
            # two-index
            (
                torch.rand(4, 3),
                (torch.tensor([0, 1, 2]), torch.tensor([1, 0, 2])),
                torch.tensor([10.0, 20.0, 30.0]),
            ),
            (
                torch.rand(3, 3),
                (torch.tensor([0, 2]), torch.tensor([1, 1])),
                torch.tensor([15.0, 25.0]),
            ),
            (
                torch.rand(3, 2),
                (torch.tensor([1, 1, 2]), torch.tensor([0, 0, 1])),
                torch.tensor([5.0, 10.0, 15.0]),
            ),
            (
                torch.rand(3, 2),
                (torch.tensor([1]), torch.tensor([0, 0, 1])),
                torch.tensor([5.0, 10.0, 15.0]),
            ),
        ]
        test_combo = list(itertools.product(accumulate, in_place, sample_inputs))
        for i, combo in enumerate(test_combo):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    IndexPutSuite(accumulate=combo[0], in_place=combo[1]),  # noqa: F405
                    combo[2],
                )
                self.lower_module_and_test_output(module, combo[2])

    def test_qnn_backend_index_select(self):
        module = IndexSelect(dim=1)  # noqa: F405
        sample_input = (
            torch.randn(2, 3, 4, 5),
            torch.tensor([0, 2]),
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_instance_norm_2d(self):
        modules = [InstanceNorm2d(32), InstanceNorm2d(32, affine=False)]  # noqa: F405
        sample_input = (torch.randn([4, 32, 16, 16]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_int64_mutable_buffer(self):
        # The default rtol of 1 would pass a counter that never updates.
        self.rtol = 1e-1
        module = Int64Counter()  # noqa: F405
        sample_input = (torch.tensor([[0.1, 0.9, 0.2], [0.7, 0.1, 0.3]]),)
        module = self.get_qdq_module(module, sample_input)
        # Calibration ran the counter once. The lowered program starts its
        # buffer from zero, so the reference has to as well.
        module.count.zero_()
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_interpolate_bicubic(self):
        modules = [
            ResizeBicubic([2, 2], None, False),  # noqa: F405
            ResizeBicubic(None, [2, 2], False),  # noqa: F405
            ResizeBicubic([2, 2], None, True),  # noqa: F405
            ResizeBicubic(None, [2, 2], True),  # noqa: F405
        ]
        sample_input = (torch.randn(1, 4, 2, 2),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_interpolate_bilinear_2d(self):
        module = ResizeBilinear2D()  # noqa: F405
        sample_input = (torch.randn(2, 3, 4, 5),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_interpolate_nearest_2d(self):
        module = ResizeNearest2D()  # noqa: F405
        sample_input = (torch.randn(2, 3, 4, 5),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_up_sampling_nearest_2d_with_scale_factor(self):
        module = UpsampleNearest2D(scale_factor=2)  # noqa: F405
        sample_input = (torch.randn(1, 16, 72, 104),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_up_sampling_nearest_2d_with_size(self):
        module = UpsampleNearest2D(sizes=(144, 208))  # noqa: F405
        sample_input = (torch.randn(1, 16, 72, 104),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_layer_norm(self):
        modules = [
            LayerNorm(),  # noqa: F405
            LayerNorm(bias=False),  # noqa: F405
            LayerNorm(elementwise_affine=False),  # noqa: F405
        ]
        sample_input = (torch.randn(196, 768),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_leaky_relu(self):
        test_comb = [
            {
                QCOM_MODULE: [LeakyReLUDefault()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [LeakyReLUCustom(0.05)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [LeakyReLUCustom(0.05, inplace=True)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_less_equal(self):
        test_comb = [
            {
                QCOM_MODULE: LessEqual(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: LessEqualConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, test[QCOM_SAMPLE_INPUTS])

    def test_qnn_backend_less_than(self):
        test_comb = [
            {
                QCOM_MODULE: LessThan(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: LessThanConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, test[QCOM_SAMPLE_INPUTS])

    def test_qnn_backend_linalg_vector_norm(self):
        modules = [
            LinalgVectorNorm(),  # noqa: F405
            LinalgVectorNorm(ord=3.5),  # noqa: F405
            LinalgVectorNorm(dim=1),  # noqa: F405
            LinalgVectorNorm(dim=1, keepdim=True),  # noqa: F405
        ]
        sample_input = (torch.randn([3, 3]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_linear(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    Linear(),  # noqa: F405
                    Linear(use_bias=False),  # noqa: F405
                    LinearNonConstantWeight(),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn([3, 512]),),
                    (torch.randn([3, 3, 512]),),
                    (torch.randn([3, 3, 3, 512]),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_linear_to_conv2d(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    Linear(),  # noqa: F405
                    Linear(use_bias=False),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn([3, 512]),),
                    (torch.randn([3, 3, 512]),),
                    (torch.randn([3, 3, 3, 512]),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(
                            module, sample_input, convert_linear_to_conv2d=True
                        )
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_linear_shared_weights(self):
        modules = [
            LinearSharedWeight(512, 32),  # noqa: F405
        ]

        sample_input = (
            torch.randn([3, 512]),
            torch.randn([3, 512]),
        )
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_linear_to_conv2d_shared_weights(self):
        modules = [
            LinearSharedWeight(512, 32),  # noqa: F405
        ]

        sample_input = (
            torch.randn([3, 512]),
            torch.randn([3, 512]),
        )
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(
                    module, sample_input, convert_linear_to_conv2d=True
                )
                self.lower_module_and_test_output(qdq_module, sample_input)

    @unittest.skipIf(is_qnn_sdk_version_less_than("2.30"), "UT pass after QNN 2.30")
    def test_qnn_backend_linear_block(self):
        modules = [
            Linear(use_bias=False),  # noqa: F405
            Linear(use_bias=True),  # noqa: F405
        ]

        sample_input = (torch.randn([3, 512]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                # update block size for linear weight (OI)
                # channel dimension(O) is defaultly sliced in QNN
                # divide dimension(I) into 16 groups
                module = self.get_qdq_module(
                    module,
                    sample_input,
                    quant_dtype=QuantDtype.use_16a4w_block,
                    block_size_map={"linear": (1, 32)},
                )
                self.lower_module_and_test_output(module, sample_input)

    @unittest.skipIf(is_qnn_sdk_version_less_than("2.30"), "UT pass after QNN 2.30")
    def test_qnn_backend_linear_to_conv2d_block(self):

        modules = [
            Linear(use_bias=False),  # noqa: F405
            Linear(use_bias=True),  # noqa: F405
        ]

        sample_input = (torch.randn([3, 512]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                # update block size for linear weight (OI)
                # channel dimension(O) is defaultly sliced in QNN
                # divide dimension(I) into 16 groups
                module = self.get_qdq_module(
                    module,
                    sample_input,
                    quant_dtype=QuantDtype.use_16a4w_block,
                    block_size_map={"linear": (1, 32)},
                    convert_linear_to_conv2d=True,
                )
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_linear_qat(self):
        """
        Prototype to test qat model
        """
        module = Linear()  # noqa: F405
        sample_input = (torch.randn([3, 512]),)
        prepared = self.get_prepared_qat_module(module, sample_input)
        module = self.get_converted_sgd_trained_module(module, prepared, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_log(self):
        module = Log()  # noqa: F405
        sample_input = (torch.rand([1, 2, 3, 4]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_logical_and(self):
        module = LogicalAnd()  # noqa: F405
        input1 = torch.tensor([0.0])
        input2 = torch.tensor([1.0])
        sample_input = (input1, input2)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_logical_not(self):
        module = LogicalNot()  # noqa: F405
        sample_input = (torch.rand([1, 2, 3, 4]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_log_softmax(self):
        module = LogSoftmax()  # noqa: F405
        sample_input = (torch.randn([1, 4, 8, 8]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_log_variants(self):
        test_comb = [
            {
                QCOM_MODULE: [Log10()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.abs(torch.rand(2, 5, 1, 3) + 0.1),)],
            },
            {
                QCOM_MODULE: [Log1p()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.abs(torch.rand(2, 5, 1, 3) + 0.1),)],
            },
            {
                QCOM_MODULE: [Log2()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.abs(torch.rand(2, 5, 1, 3) + 0.1),)],
            },
            {
                QCOM_MODULE: [LogVariantsMultiNode()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.abs(torch.rand(2, 3, 4)) + 0.1,
                        torch.abs(torch.rand(2, 3, 4)) + 0.1,
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_maximum(self):
        module = Maximum()  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_max_dim(self):
        module = MaxDim()  # noqa: F405
        sample_input = (torch.randn(4, 10),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_max_pool2d(self):
        modules = [
            MaxPool2d(3, 1, 0, True),  # noqa: F405
            MaxPool2d(3, 1, 0, False),  # noqa: F405
            MaxPool2d(3, 1, 1, True),  # noqa: F405
            MaxPool2d(3, 1, 1, False),  # noqa: F405
        ]
        test_quants = [QuantDtype.use_8a8w, QuantDtype.use_16a4w, QuantDtype.use_16a8w]
        sample_input = (torch.randn(4, 3, 24, 24),)
        test_pairs = [
            (module, quant_type)  # noqa: F405
            for module, quant_type in itertools.product(modules, test_quants)
        ]
        for i, (test_module, qtype) in enumerate(test_pairs):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(
                    test_module, sample_input, quant_dtype=qtype
                )
                self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_max_pool3d(self):
        # NOTE: The pad should be at most half of effective kernel size.
        modules = [
            MaxPool3d((3), (1), (1), (1), False, False),  # noqa: F405
            MaxPool3d((7), (1), (3), (1), False, False),  # noqa: F405
            MaxPool3d((7), (1), (3), (1), True, False),  # noqa: F405
            MaxPool3d(  # noqa: F405
                (7, 7, 7), (1, 1, 1), (3, 3, 3), (1, 1, 1), True, False
            ),  # noqa: F405
            MaxPool3d(  # noqa: F405
                (7, 9, 13), (1, 1, 1), (3, 4, 6), (1, 1, 1), False, False
            ),  # noqa: F405
        ]
        sample_input = (torch.randn(1, 7, 21, 35, 28),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_mean(self):
        test_comb = [
            # Reduce over last two dims, keepdim=True
            {
                QCOM_MODULE: Mean(dim=(-1, -2), keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn([2, 5, 1, 3]),),
            },
            # Reduce over last two dims, keepdim=False
            {
                QCOM_MODULE: Mean(dim=(-1, -2), keepdim=False),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn([2, 5, 1, 3]),),
            },
            # Default: reduce all dims
            {
                QCOM_MODULE: Mean(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(10, 10),),
            },
            # TODO: To be enabled via reshape input to 1d tensor
            # Scalar case
            # {
            #     QCOM_MODULE: Mean(),
            #     QCOM_SAMPLE_INPUTS: (torch.tensor(5.0),),
            # },
            # Edge case: dim is a empty list
            {
                QCOM_MODULE: Mean(dim=[]),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(4, 6, 8),),
            },
            # Edge case: reduce along dim=0 (batch dimension)
            {
                QCOM_MODULE: Mean(dim=0),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(4, 6, 8),),
            },
            # Edge case: reduce along dim=0 with keepdim=True
            {
                QCOM_MODULE: Mean(dim=0, keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(4, 6, 8),),
            },
            # Edge case: reduce along multiple dims
            {
                QCOM_MODULE: Mean(dim=(0, 2)),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(3, 4, 5),),
            },
            # Edge case: high-dimensional tensor
            {
                QCOM_MODULE: Mean(dim=(1, 3), keepdim=True),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(2, 3, 4, 5, 6),),
            },
        ]

        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, test[QCOM_SAMPLE_INPUTS])

    def test_qnn_backend_mha(self):
        module = MultiheadAttention()  # noqa: F405
        sample_input = (torch.randn(1, 197, 96),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_minimum(self):
        module = Minimum()  # noqa: F405
        sample_input = (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_min_dim(self):
        module = MinDim()  # noqa: F405
        sample_input = (torch.randn(4, 10),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_narrow(self):
        module = Narrow()  # noqa: F405
        sample_input = (torch.randn(1, 128, 64),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_neg(self):
        module = Neg()  # noqa: F405
        sample_input = (torch.randn(1, 4, 16, 16),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_not_equal(self):
        test_comb = [
            {
                QCOM_MODULE: NotEqual(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4), torch.randn(2, 3, 4)),
            },
            {
                QCOM_MODULE: NotEqualConstant(0.5),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 2, 3, 4),),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, test[QCOM_SAMPLE_INPUTS])

    def test_qnn_backend_pad(self):
        module = Pad()  # noqa: F405
        sample_input = (torch.randn([1, 8, 128]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_permute(self):
        modules = [
            Permute([0, 2, 3, 1]),  # noqa: F405
            Permute([-1, -3, -2, -4]),  # noqa: F405
        ]
        sample_input = (torch.randn([2, 3, 4, 5]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pixel_shuffle(self):
        module = PixelShuffle(2)  # noqa: F405
        sample_input = (
            torch.arange(2 * 4 * 3 * 3, dtype=torch.float32).reshape(2, 4, 3, 3),
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pixel_unshuffle(self):
        module = PixelUnshuffle(2)  # noqa: F405
        sample_input = (
            torch.arange(2 * 2 * 6 * 6, dtype=torch.float32).reshape(2, 2, 6, 6),
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def _prepare_module_for_qparam_assertions(self, module, sample_input):
        backend = get_backend_type(self.backend)
        quantizer = make_quantizer(
            quant_dtype=QuantDtype.use_8a8w,
            custom_annotations=(),
            per_channel_conv=True,
            per_channel_linear=False,
            per_channel_embedding=False,
            backend=backend,
            soc_model=self.soc_model,
        )
        return prepare_pt2e(
            torch.export.export(module, sample_input, strict=True).module(),
            quantizer,
        )

    def _assert_prepared_nodes_share_qparams(
        self, module, sample_input, target_tokens
    ) -> list[torch.fx.Node]:
        prepared = self._prepare_module_for_qparam_assertions(module, sample_input)
        matching_nodes = [
            node
            for node in prepared.graph.nodes
            if node.op == "call_function"
            and any(target_token in str(node.target) for target_token in target_tokens)
        ]

        self.assertGreater(
            len(matching_nodes),
            0,
            f"Failed to find node matching any of {target_tokens}",
        )
        for node in matching_nodes:
            self.assertIsInstance(
                node.meta[Q_ANNOTATION_KEY].output_qspec,
                SharedQuantizationSpec,
            )

        return matching_nodes

    def test_qnn_backend_pixel_shuffle_unshuffle_share_qparams(self):
        test_cases = [
            (
                "pixel_shuffle",
                PixelShuffle(2),  # noqa: F405
                (torch.arange(2 * 4 * 3 * 3, dtype=torch.float32).reshape(2, 4, 3, 3),),
                torch.ops.aten.pixel_shuffle.default,
            ),
            (
                "pixel_unshuffle",
                PixelUnshuffle(2),  # noqa: F405
                (torch.arange(2 * 2 * 6 * 6, dtype=torch.float32).reshape(2, 2, 6, 6),),
                torch.ops.aten.pixel_unshuffle.default,
            ),
        ]

        for name, module, sample_input, target in test_cases:
            with self.subTest(name=name):
                prepared = self._prepare_module_for_qparam_assertions(
                    module, sample_input
                )
                for node in prepared.graph.nodes:
                    if node.op == "call_function" and node.target == target:
                        self.assertIsInstance(
                            node.meta[Q_ANNOTATION_KEY].output_qspec,
                            SharedQuantizationSpec,
                        )
                        break
                else:
                    self.fail(f"Failed to find {target} in prepared graph")

    def test_qnn_backend_value_preserving_ops_share_qparams(self):
        test_cases = [
            (
                "channel_shuffle",
                ChannelShuffle(2),  # noqa: F405
                (torch.randn(1, 4, 3, 3),),
                ("aten.channel_shuffle",),
            ),
            (
                "permute",
                Permute([0, 2, 3, 1]),  # noqa: F405
                (torch.randn(2, 3, 4, 5),),
                ("aten.permute",),
            ),
            (
                "pixel_shuffle",
                PixelShuffle(2),  # noqa: F405
                (torch.arange(2 * 4 * 3 * 3, dtype=torch.float32).reshape(2, 4, 3, 3),),
                ("aten.pixel_shuffle",),
            ),
            (
                "pixel_unshuffle",
                PixelUnshuffle(2),  # noqa: F405
                (torch.arange(2 * 2 * 6 * 6, dtype=torch.float32).reshape(2, 2, 6, 6),),
                ("aten.pixel_unshuffle",),
            ),
            (
                "repeat",
                Repeat(),  # noqa: F405
                (torch.randn(2, 2, 2, 2),),
                ("aten.repeat",),
            ),
            (
                "expand_as",
                ExpandAs(),  # noqa: F405
                (torch.randn(3, 4),),
                ("aten.expand",),
            ),
            (
                "reshape",
                Reshape(),  # noqa: F405
                (torch.randn(3, 4),),
                ("aten.reshape", "aten.view"),
            ),
        ]

        for name, module, sample_input, target_tokens in test_cases:
            with self.subTest(name=name):
                self._assert_prepared_nodes_share_qparams(
                    module, sample_input, target_tokens
                )

    def test_qnn_backend_split_with_sizes_copy_share_qparams(self):
        class SplitWithSizesCopy(torch.nn.Module):
            def forward(self, x):
                out = torch.ops.aten.split_with_sizes_copy.default(x, [2, 2], 1)
                return out[0] + out[1]

        backend = get_backend_type(self.backend)
        sample_input = (
            torch.arange(2 * 4 * 3 * 3, dtype=torch.float32).reshape(2, 4, 3, 3),
        )
        quantizer = make_quantizer(
            quant_dtype=QuantDtype.use_8a8w,
            custom_annotations=(),
            per_channel_conv=True,
            per_channel_linear=False,
            per_channel_embedding=False,
            backend=backend,
            soc_model=self.soc_model,
        )
        prepared = prepare_pt2e(
            torch.export.export(
                SplitWithSizesCopy(), sample_input, strict=True
            ).module(),
            quantizer,
        )

        getitem_count = 0
        for node in prepared.graph.nodes:
            if (
                node.op == "call_function"
                and node.target == operator.getitem
                and node.args[0].target == torch.ops.aten.split_with_sizes_copy.default
            ):
                self.assertIsInstance(
                    node.meta[Q_ANNOTATION_KEY].output_qspec,
                    SharedQuantizationSpec,
                )
                getitem_count += 1

        self.assertGreater(getitem_count, 0)

    def test_qnn_backend_pow_tensor_scalar(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    PowTensorScalar(),  # noqa: F405
                    PowTensorScalar(1),  # noqa: F405
                    PowTensorScalar(-1),  # noqa: F405
                    PowTensorScalar(0.5),  # noqa: F405
                ],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.rand(10, 10) + 0.1,)],
            },
            {
                QCOM_MODULE: [PowTensorScalar(10)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.rand(10, 10) * 0.5 + 0.5,)],
            },
        ]
        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_pow_scalar(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    PowScalar(),  # base=2.0, default  # noqa: F405
                    PowScalar(3.0),  # base=3.0, common case  # noqa: F405
                    PowScalar(9),  # base=9, integer exp case  # noqa: F405
                    PowScalar(0.5),  # base=0.5, fractional case  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.rand(10, 10) + 0.1,)],
            },
        ]
        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_prelu(self):
        test_comb = [
            {
                QCOM_MODULE: [PReLUDefault()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
            {
                QCOM_MODULE: [PReLUPerChannel(5)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [(torch.randn(2, 5, 1, 3),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_rand(self):
        module = Rand()  # noqa: F405
        sample_inputs = [
            (torch.randn(3, 4, 5),),
            (torch.randn(2, 8),),
            (
                torch.randn(
                    10,
                ),
            ),
            (torch.randn(1, 3, 32, 32),),
        ]
        for i, sample_input in enumerate(sample_inputs):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(
                    qdq_module, sample_input, assert_output_equal=False
                )

    def test_qnn_backend_randn(self):
        module = Randn()  # noqa: F405
        sample_inputs = [
            (torch.randn(3, 4, 5),),
            (torch.randn(2, 8),),
            (
                torch.randn(
                    10,
                ),
            ),
            (torch.randn(1, 3, 32, 32),),
        ]
        for i, sample_input in enumerate(sample_inputs):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(
                    qdq_module, sample_input, assert_output_equal=False
                )

    def test_qnn_backend_reciprocal(self):
        module = Reciprocal()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_reflection_pad1d(self):
        module = ReflectionPad1d()  # noqa: F405
        sample_input = (torch.randn(1, 3, 8),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_reflection_pad2d(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    ReflectionPad2d(),  # noqa: F405
                    ReflectionPad2dAsymmetric(),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(1, 3, 8, 8),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_reflection_pad3d(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    ReflectionPad3d(),  # noqa: F405
                    ReflectionPad3dAsymmetric(),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [(torch.randn(1, 3, 6, 8, 8),)],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_relu(self):
        module = Relu()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_relu6(self):
        module = Relu6()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_repeat(self):
        module = Repeat()  # noqa: F405
        sample_input = (torch.randn([2, 2, 2, 2]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_remainder(self):
        test_comb = [
            {
                QCOM_MODULE: [RemainderScalar()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (torch.tensor([1.0, 2.5, 4.0, -1.0, -2.5, 7.5]).reshape(2, 3),)
                ],
            },
            {
                QCOM_MODULE: [RemainderTensor()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([7.0, 5.0, 4.0, -3.0, 8.0, 1.0]).reshape(2, 3),
                        torch.tensor([2.0, 3.0, 1.5, 2.0, 3.0, 4.0]).reshape(2, 3),
                    )
                ],
            },
            {
                QCOM_MODULE: [RemainderMultiNode()],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.tensor([1.0, 2.0, 4.0, 5.0, 7.0, 8.0]).reshape(1, 2, 3),
                        torch.tensor([2.0, 3.0, 4.0, 2.0, 3.0, 4.0]).reshape(1, 2, 3),
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_reshape(self):
        module = Reshape()  # noqa: F405
        sample_input = (torch.randn([3, 4]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_rms_norm(self):
        modules = [
            RmsNorm(),  # noqa: F405
            RmsNorm(eps=1e-5),  # noqa: F405
            RmsNorm(elementwise_affine=False),  # noqa: F405
        ]
        sample_input = (torch.randn([1, 1, 1, 4]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    module, sample_input, quant_dtype=QuantDtype.use_16a4w
                )
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_rms_norm_upcast(self):
        # Quantization capture rebuilds a float32 norm with a bfloat16 weight.
        # The default rtol of 1 would pass a norm output of zeros.
        self.rtol = 1e-1
        module = UpcastRmsNorm(torch.bfloat16)  # noqa: F405
        sample_input = (torch.randn(4, 32),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_roll(self):
        modules = [
            Roll(shifts=(3, 3), dims=(1, 2)),  # noqa: F405
            Roll(shifts=(70, 59), dims=(1, 2)),  # noqa: F405
            Roll(shifts=3),  # noqa: F405
            Roll(shifts=56 * 56 * 96 + 3),  # noqa: F405
        ]
        sample_input = (torch.randn([1, 56, 56, 96]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_round(self):
        module = Round()  # noqa: F405
        sample_input = (torch.randn([3, 4]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_rsqrt(self):
        module = Rsqrt()  # noqa: F405
        sample_input = (torch.abs(torch.randn([3, 4])),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_scatter_src(self):
        test_comb = [
            {
                QCOM_MODULE: [ScatterSrc(dim=1)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.zeros(3, 5),
                        torch.tensor(
                            [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [1, 0, 3, 4, 2]],
                            dtype=torch.int64,
                        ),
                        torch.rand(3, 5),
                    ),
                ],
            },
            {
                QCOM_MODULE: [ScatterSrc(dim=0)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.zeros(3, 5),
                        torch.tensor(
                            [[2, 1, 0, 1, 2], [0, 2, 1, 2, 0], [1, 0, 2, 0, 1]],
                            dtype=torch.int64,
                        ),
                        torch.rand(3, 5),
                    ),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_scatter_add(self):
        index_dim1 = torch.tensor(
            [[0, 1, 2, 0, 1], [2, 0, 1, 2, 0], [1, 2, 0, 1, 2]], dtype=torch.int64
        )
        module = ScatterAdd(dim=1)  # noqa: F405
        sample_input = (torch.ones(3, 5), index_dim1, torch.rand(3, 5))
        qdq_module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_scatter_reduce_sum(self):
        index_dim1 = torch.tensor(
            [[0, 1, 2, 0, 1], [2, 0, 1, 2, 0], [1, 2, 0, 1, 2]], dtype=torch.int64
        )
        module = ScatterReduce(dim=1, reduce="sum")  # noqa: F405
        sample_input = (torch.ones(3, 5), index_dim1, torch.rand(3, 5))
        qdq_module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_scatter_reduce_prod(self):
        index_dim1 = torch.tensor(
            [[0, 1, 2, 0, 1], [2, 0, 1, 2, 0], [1, 2, 0, 1, 2]], dtype=torch.int64
        )
        # "prod" multiplies up to 3 values per output element, so in 8a8w the
        # relative error compounds multiplicatively; loosen the bound.
        self.atol, self.rtol = 3e-1, 1
        module = ScatterReduce(dim=1, reduce="prod")  # noqa: F405
        sample_input = (torch.ones(3, 5), index_dim1, torch.rand(3, 5) + 0.5)
        qdq_module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_scatter_value(self):
        test_comb = [
            {
                QCOM_MODULE: [ScatterValue(dim=1, value=0.5)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.rand(3, 5),
                        torch.tensor(
                            [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0], [1, 0, 3, 4, 2]],
                            dtype=torch.int64,
                        ),
                    ),
                ],
            },
            {
                QCOM_MODULE: [ScatterValue(dim=0, value=1.0)],  # noqa: F405
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.rand(3, 5),
                        torch.tensor(
                            [[2, 1, 0, 1, 2], [0, 2, 1, 2, 0], [1, 0, 2, 0, 1]],
                            dtype=torch.int64,
                        ),
                    ),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_sdpa(self):
        modules = [
            ScaledDotProductAttention(),  # noqa: F405
            ScaledDotProductAttention(scale=0.5),  # noqa: F405
            ScaledDotProductAttention(scale=1.0),  # noqa: F405
        ]
        mask = torch.tril(torch.randn(1, 1, 100, 100))
        mask[mask == 0] = torch.finfo(torch.float32).min
        sample_input = (
            torch.randn(1, 4, 100, 64),
            torch.randn(1, 4, 100, 64),
            torch.randn(1, 4, 100, 64),
            mask,
        )
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    module, sample_input, quant_dtype=QuantDtype.use_16a8w
                )
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_select_copy(self):
        module = SelectCopy()  # noqa: F405
        sample_input = (torch.randn([1, 3, 3, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_select_scatter(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    SelectScatter(dim=0, index=2),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.randn(4, 8),
                        torch.randn(8),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    SelectScatter(dim=1, index=0),  # noqa: F405
                    SelectScatter(dim=1, index=-1),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.randn(3, 4, 5),
                        torch.randn(3, 5),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    SelectScatter(dim=-1, index=2),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.randn(3, 4, 5),
                        torch.randn(3, 4),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    SelectScatter(dim=3, index=1),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.randn(2, 3, 4, 5),
                        torch.randn(2, 3, 4),
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_sigmoid(self):
        module = Sigmoid()  # noqa: F405
        sample_input = (torch.randn([1, 3, 3, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sign(self):
        module = Sign()  # noqa: F405
        sample_input = (torch.randn(3, 4),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sin(self):
        module = Sin()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sinh(self):
        module = Sinh()  # noqa: F405
        sample_input = (torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]).reshape(2, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_slice_copy(self):
        modules = [
            SliceCopyDefaultParameter(),  # noqa: F405
            SliceCopy(),  # noqa: F405
            SliceCopyWithStep(),  # noqa: F405
        ]
        sample_inputs = [
            (torch.randn([2, 1, 320, 512]),),
            (torch.randn([1, 512]), torch.randn([1, 8])),
            (torch.randn([1, 512]), torch.randn([1, 8])),
        ]
        for module, sample_input in zip(modules, sample_inputs):
            module = self.get_qdq_module(module, sample_input)
            self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_slice_scatter(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    SliceScatter(dim=0, start=3, end=5, step=1)  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.zeros(8, 8),
                        torch.ones(2, 8),
                    )
                ],
            },
            {
                QCOM_MODULE: [
                    SliceScatter(dim=1, start=2, end=6, step=2)  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (
                        torch.zeros(8, 8),
                        torch.ones(8, 2),
                    )
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_softmax(self):
        modules = [Softmax(dim=1), Softmax(dim=-1)]  # noqa: F405
        sample_input = (torch.randn([1, 4, 8, 8]),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sort(self):
        modules = [
            Conv2dSort(descending=True),  # noqa: F405
            Conv2dSort(descending=False),  # noqa: F405
        ]
        sample_input = (torch.randn(1, 3, 32, 32),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_squared_relu(self):
        module = SquaredReLU()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_squeeze(self):
        module = Squeeze()  # noqa: F405
        sample_input = (torch.randn([1, 3, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_stack(self):
        module = Stack()  # noqa: F405
        sample_input = (
            torch.randn([1, 2, 3, 4]),
            torch.randn([1, 2, 3, 4]),
            torch.randn([1, 2, 3, 4]),
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sum_int_list(self):
        module = SumIntList()  # noqa: F405
        sample_input = (torch.randn([1, 4, 8, 8]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_swapaxes(self):
        module = SwapAxes(0, 1)  # noqa: F405
        sample_input = (torch.randn([1, 2, 3, 4]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_tan(self):
        module = Tan()  # noqa: F405
        sample_input = (torch.rand(2, 5, 1, 3) * 2 - 1,)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_tanh(self):
        module = Tanh()  # noqa: F405
        sample_input = (torch.randn(2, 5, 1, 3),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_threshold(self):
        modules = [
            Threshold(),  # noqa: F405
            Threshold(threshold=0.5, value=3.0, inplace=True),  # noqa: F405
            Threshold(threshold=0.5, value=3.0, inplace=False),  # noqa: F405
        ]
        sample_input = (torch.randn(2, 5, 1, 3),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                qdq_module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_triu(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    Triu(),  # noqa: F405
                    Triu(diagonal=1),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(3, 3),),
                    (torch.randn(1, 2, 3, 3),),
                ],
            },
            {
                QCOM_MODULE: [
                    TriuConstant(1),  # noqa: F405
                    TriuConstant(1, constant_dtype=torch.bool),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.zeros((5, 5)),),
                ],
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_trunc(self):
        module = Trunc()  # noqa: F405
        sample_input = (torch.randn(3, 4),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_unflatten(self):
        module = Unflatten(dim=1, sizes=(2, 3, 4))  # noqa: F405
        sample_input = (torch.randn([1, 24]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_unbind(self):
        module = Unbind()  # noqa: F405
        sample_input = (torch.randn([3, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_unfold(self):
        sample_input = (torch.randn(2, 128, 64, 64),)
        modules = [
            Unfold(kernel_size=(2, 2), stride=(2, 2)),  # noqa: F405
            Unfold(kernel_size=(2, 2), stride=(1, 1)),  # noqa: F405
            Unfold(kernel_size=(2, 1), stride=(2, 1)),  # noqa: F405
            Unfold(kernel_size=(2, 2), stride=(2, 1)),  # noqa: F405
            Unfold(kernel_size=(2, 2), stride=(2, 2), padding=(1, 1)),  # noqa: F405
        ]
        for index, module in enumerate(modules):
            with self.subTest(i=index):
                qdq_module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(qdq_module, sample_input)

    def test_qnn_backend_unsqueeze(self):
        module = Unsqueeze()  # noqa: F405
        sample_input = (torch.randn([1, 3, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_var(self):
        test_comb = [
            {
                QCOM_MODULE: [
                    VarCorrection(dim=[1], correction=1, keepdim=False),  # noqa: F405
                    VarCorrection(dim=[1], correction=0, keepdim=True),  # noqa: F405
                    VarCorrection(  # noqa: F405
                        dim=[0, 2], correction=1, keepdim=False
                    ),
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(3, 4, 5),),
                ],
            },
            {
                QCOM_MODULE: [
                    VarDim(dim=[1], unbiased=True, keepdim=False),  # noqa: F405
                    VarDim(dim=[1], unbiased=False, keepdim=True),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(3, 4, 5),),
                ],
            },
            {
                # Edge case: N == correction (single-element dim with correction=1)
                # Should produce nan, matching native PyTorch behavior.
                # Use assert_output_equal=False since nan != nan in IEEE 754.
                QCOM_MODULE: [
                    VarCorrection(dim=[1], correction=1, keepdim=False),  # noqa: F405
                ],
                QCOM_SAMPLE_INPUTS: [
                    (torch.randn(3, 1, 5),),
                ],
                "assert_output_equal": False,
            },
        ]

        index = 0
        for comb in test_comb:
            for module in comb[QCOM_MODULE]:
                for sample_input in comb[QCOM_SAMPLE_INPUTS]:
                    with self.subTest(i=index):
                        index += 1
                        qdq_module = self.get_qdq_module(module, sample_input)
                        self.lower_module_and_test_output(
                            qdq_module,
                            sample_input,
                            assert_output_equal=comb.get("assert_output_equal", True),
                        )

    def test_qnn_backend_view(self):
        module = View()  # noqa: F405
        sample_input = (torch.randn([1, 8, 512]), torch.randn([1, 2, 8, 256]))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_where(self):
        modules = [
            Where(),  # noqa: F405
            WhereConstant(torch.randn(3, 2), torch.randn(3, 2)),  # noqa: F405
            WhereConstantOther(),  # noqa: F405
            # TODO: There is a accuracy regression after 2.37
            # WhereConstantAll(),  # noqa: F405
            WhereConstantInf(),  # noqa: F405
        ]
        sample_inputs = [
            (torch.randn(3, 2), torch.randn(3, 2), torch.randn(3, 2)),
            (torch.randn(3, 2),),
            (torch.randn(3, 2),),
            # (torch.randn(3, 2),),
            (torch.randn(30, 20),),
        ]
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_inputs[i])
                self.lower_module_and_test_output(module, sample_inputs[i])

    def test_qnn_backend_masked_fill(self):
        module = MaskedFill()  # noqa: F405
        attn_mask = torch.ones((64, 49, 49), dtype=torch.float32)

        # Add some zero blocks to simulate the masking behavior
        for i in range(64):
            if i % 2 == 0:
                attn_mask[i, 35:, 35:] = 0

        sample_input = (attn_mask,)  # noqa: F405
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_element_wise_xor(self):
        test_comb = [
            {
                QCOM_MODULE: XorBitWise(  # noqa: F405
                    torch.tensor(1.7), torch.tensor(0.2)
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.tensor([1, 0, 1, 0], dtype=torch.bool),
                    torch.tensor([1, 1, 0, 0], dtype=torch.bool),
                ),
            },
            {
                QCOM_MODULE: XorOperator(  # noqa: F405
                    torch.tensor(1.5), torch.tensor(-1.2)
                ),
                QCOM_SAMPLE_INPUTS: (
                    torch.full((3, 3), 1).triu(),
                    torch.full((3, 3), 1).tril(diagonal=0),
                ),
            },
        ]
        for i, test in enumerate(test_comb):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    test[QCOM_MODULE], test[QCOM_SAMPLE_INPUTS]
                )
                self.lower_module_and_test_output(module, test[QCOM_SAMPLE_INPUTS])


class TestQNNQuantizedModel(TestQNN):
    def setUp(self):
        match get_backend_type(self.backend):
            case QnnExecuTorchBackendType.kHtpBackend:
                backend_options = generate_htp_compiler_spec(use_fp16=False)
            case QnnExecuTorchBackendType.kLpaiBackend:
                backend_options = generate_lpai_compiler_spec(
                    target_env=self.get_lpai_target_env()
                )
            case _:
                raise ValueError("Backend is not implemented yet")
        TestQNN.atol = 1e-1
        TestQNN.rtol = 1
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            debug=False,
            saver=False,
            online_prepare=TestQNN.online_prepare,
            dump_intermediate_outputs=False,
            profile_level=TestQNN.profile_level,
            shared_buffer=TestQNN.shared_buffer,
        )

    def test_qnn_backend_argmin_view_squeeze_conv2d(self):
        module = ArgminViewSqueezeConv2D()  # noqa: F405
        sample_input = (torch.randn(32), torch.randn(32, 3, 32, 32))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_causal_mask(self):
        module = CausalMask()  # noqa: F405
        sample_input = (torch.rand((1, 1, 1, 128)) < 0.5,)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module, sample_input, skip_mutable_buffer=self.enable_x86_64
        )

    def test_qnn_backend_chunk_add(self):
        module = ChunkAdd()  # noqa: F405
        torch.manual_seed(8)
        sample_input = (torch.randn(1, 1, 4, 2),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conformer(self):
        from typing import Tuple

        import torchaudio

        class PatchedConformer(torch.nn.Module):
            """
            A lightly modified version of the top-level Conformer module, such that it can be exported.
            Instead of taking lengths and computing the padding mask, it takes the padding mask directly.
            See https://github.com/pytorch/audio/blob/main/src/torchaudio/models/conformer.py#L215
            """

            def __init__(self, conformer):
                super().__init__()
                self.conformer = conformer

            def forward(
                self, input: torch.Tensor, encoder_padding_mask: torch.Tensor
            ) -> Tuple[torch.Tensor, torch.Tensor]:
                x = input.transpose(0, 1)
                for layer in self.conformer.conformer_layers:
                    x = layer(x, encoder_padding_mask)
                return x.transpose(0, 1)

        inner_model = torchaudio.models.Conformer(
            input_dim=80,
            num_heads=4,
            ffn_dim=128,
            num_layers=4,
            depthwise_conv_kernel_size=31,
        )
        lengths = torch.randint(1, 400, (10,))
        encoder_padding_mask = torchaudio.models.conformer._lengths_to_padding_mask(
            lengths
        )
        sample_input = (
            torch.rand(10, int(lengths.max()), 80),
            encoder_padding_mask.to(torch.float32),
        )
        module = PatchedConformer(inner_model).eval()
        module = self.get_qdq_module(
            module, sample_input, quant_dtype=QuantDtype.use_16a8w
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv1d_relu_log_softmax(self):
        modules = [
            Conv1dReluLogSoftmax(dim=1),  # noqa: F405
            Conv1dReluLogSoftmax(dim=-1),  # noqa: F405
        ]
        sample_input = (torch.rand(1, 2, 28),)
        for i, module in enumerate(modules):
            with self.subTest(i=i):
                module = self.get_qdq_module(module, sample_input)
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_argmin(self):
        module = Conv2dArgmin()  # noqa: F405
        sample_input = (torch.randn(16, 3, 4, 4),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_avg_pool2d(self):
        module = Conv2dAvgPool2d()  # noqa: F405
        sample_input = (torch.randn(16, 3, 16, 16),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_bn_hardtanh_mean(self):
        module = Conv2dBnHardtanhMean()  # noqa: F405
        sample_input = (torch.randn(1, 1, 6, 6),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_cat(self):
        module = Conv2dCat()  # noqa: F405
        sample_input = (torch.randn(1, 3, 5, 5), torch.randn(1, 3, 5, 5))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_down_up_sample(self):
        module = Conv2dDownUpSample()  # noqa: F405
        sample_input = (torch.randn(1, 16, 224, 224),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_flip(self):
        module = Conv2dFlip()  # noqa: F405
        sample_input = (torch.randn(1, 16, 224, 224),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_max_pool2d(self):
        module = Conv2dMaxPool2d()  # noqa: F405
        sample_input = (torch.rand(1, 2, 14, 14),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_activation_fusion(self):
        if self.enable_x86_64:
            self.skipTest(
                "At the moment, testing is only being conducted on the device."
            )
        test_cases = [
            {
                "name": "conv2d_leaky_relu",
                QCOM_MODULE: Conv2dLeakyReLU(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 32, 6, 2),),
                "unfused_check": lambda ops: any(
                    "prelu.opt" in op.lower() for op in ops
                ),
                "unfused_msg": "Unexpected PReLU op in HTP ops (LeakyReLU lowered to PReLU)",
            },
            {
                "name": "conv2d_relu",
                QCOM_MODULE: Conv2dReLU(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 3, 28, 28),),
                "unfused_check": lambda ops: any(
                    op.lower() in ("q::relu", "q::relu.opt")
                    or (("relu" in op.lower()) and ("conv" not in op.lower()))
                    for op in ops
                ),
                "unfused_msg": "Unexpected standalone ReLU op in HTP ops",
            },
            {
                "name": "linear_leaky_relu",
                QCOM_MODULE: LinearLeakyReLU(),  # noqa: F405
                QCOM_SAMPLE_INPUTS: (torch.randn(1, 6, 2, 32),),
                "unfused_check": lambda ops: any(
                    "prelu.opt" in op.lower() for op in ops
                ),
                "unfused_msg": "Unexpected PReLU op in HTP ops (LeakyReLU lowered to PReLU)",
            },
        ]
        for tc in test_cases:
            with self.subTest(tc["name"]):
                torch.manual_seed(8)
                module = self.get_qdq_module(tc[QCOM_MODULE], tc[QCOM_SAMPLE_INPUTS])
                backend_options = generate_htp_compiler_spec(use_fp16=False)
                compiler_spec = generate_qnn_executorch_compiler_spec(
                    soc_model=self.chipset_table[TestQNN.soc_model],
                    backend_options=backend_options,
                    profile_level=3,
                )
                with tempfile.TemporaryDirectory() as tmp_dir:
                    edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                        module, tc[QCOM_SAMPLE_INPUTS], compiler_spec
                    ).to_executorch()
                    pte_path = f"{tmp_dir}/model.pte"
                    with open(pte_path, "wb") as f:
                        edge_prog_mgr.write_to_file(f)
                    device = self.get_device_tool(pte_path)
                    artifacts = generate_htp_profile_result(
                        artifact_dir=tmp_dir,
                        soc_id=self.chipset_table[TestQNN.soc_model],
                        pte_path=pte_path,
                        inputs=[tc[QCOM_SAMPLE_INPUTS]],
                        device=device,
                    )
                    htp_ops = []
                    for a in artifacts:
                        self.assertIsNotNone(a.qhas_json)
                        with open(a.qhas_json, "r") as f:
                            qhas_data = json.load(f)
                        for row in qhas_data["data"]["htp_op_types"]["data"]:
                            htp_ops.append(row["op"])
                    has_conv = any("ConvLayer" in op for op in htp_ops)
                    self.assertTrue(
                        has_conv, f"Expected Conv op in HTP ops, got: {htp_ops}"
                    )
                    self.assertFalse(
                        tc["unfused_check"](htp_ops),
                        f"{tc['unfused_msg']}, got: {htp_ops}",
                    )

    def test_qnn_backend_conv2d_slice_copy(self):
        module = Conv2dSliceCopy()  # noqa: F405
        sample_input = (torch.randn([2, 1, 3, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_stack(self):
        module = Conv2dStack()  # noqa: F405
        sample_input = (
            torch.randn(1, 3, 5, 5),
            torch.randn(1, 3, 3, 3),
            torch.randn(1, 3, 3, 3),
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_sum_reduce_dim(self):
        module = Conv2dSumReduceDim()  # noqa: F405
        sample_input = (torch.randn([1, 1, 3, 3]),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_conv2d_topk(self):
        module = Conv2dTopK()  # noqa: F405
        sample_input = (torch.randn(1, 3, 32, 32),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    # This test is to ensure unbind should be pytorch layout.
    # However, unbind will be forced decomposed by executorch framework.
    # Keep it here in case unbind doesn't get forced decomposed in future.
    def test_qnn_backend_conv2d_unbind(self):
        module = Conv2dUnbind()  # noqa: F405
        sample_input = (torch.randn(1, 3, 5, 5),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_copy(self):
        sample_inputs = [
            (torch.randn(3, 4, 5),),
            (torch.randn(4, 1),),
        ]
        for i, sample_input in enumerate(sample_inputs):
            with self.subTest(i=i):
                module = self.get_qdq_module(
                    Copy(torch.randn(3, 4, 5)), sample_input  # noqa: F405
                )
                self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_einsum_outer_product_relu(self):
        module = EinsumOuterProductRelu()  # noqa: F405
        x = torch.randn(5)
        y = torch.randn(4)
        sample_input = (
            x,
            y,
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_full_layout_transformed(self):
        full_shape = (1, 16, 4, 6)
        module = ConvFull(0.5, full_shape)  # noqa: F405
        sample_input = (torch.randn(1, 8, 4, 6),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_full_like_layout_transformed(self):
        module = ConvFullLike(0.5)  # noqa: F405
        sample_input = (torch.randn(1, 8, 4, 6),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    @unittest.skipIf(is_qnn_sdk_version_less_than("2.35"), "UT pass after QNN 2.35")
    def test_qnn_backend_masked_softmax(self):
        if self.enable_x86_64:
            self.skipTest(
                "At the moment, testing is only being conducted on the device."
            )
        module = MaskedSoftmax()  # noqa: F405
        kv_arange = torch.arange(128)
        reshaped_cache_position = torch.tensor([[0]])

        # Simplest and most efficient way to obtain a causal mask
        causal_mask = kv_arange <= reshaped_cache_position
        atten_mask = torch.full((1, 128), torch.tensor(-65535.0))
        atten_mask = atten_mask.masked_fill(causal_mask, 0)
        atten_mask = atten_mask[None, None, :, :].expand(1, -1, -1, -1)
        sample_input = (atten_mask, torch.randn([1, 1, 1, 128]))
        # Masked softmax is only support in quantized model
        module = self.get_qdq_module(
            module, sample_input, quant_dtype=QuantDtype.use_16a8w
        )
        backend_options = generate_htp_compiler_spec(use_fp16=False)
        compiler_spec = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            profile_level=3,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                module, sample_input, compiler_spec
            ).to_executorch()
            pte_path = f"{tmp_dir}/model.pte"
            with open(pte_path, "wb") as f:
                edge_prog_mgr.write_to_file(f)
            device = self.get_device_tool(pte_path)
            artifacts = generate_htp_profile_result(
                artifact_dir=tmp_dir,
                soc_id=self.chipset_table[self.soc_model],
                pte_path=pte_path,
                inputs=[sample_input],
                device=device,
            )
            has_masked_softmax = False
            for a in artifacts:
                self.assertIsNotNone(a.qhas_json)
                with open(a.qhas_json, "r") as f:
                    qhas_data = json.load(f)
                for row in qhas_data["data"]["htp_op_types"]["data"]:
                    if "MaskedSoftmax" in row["op"]:
                        has_masked_softmax = True
            self.assertTrue(has_masked_softmax)

    @unittest.skip("UT pass before QNN 2.26, segfault during partitioner")
    def test_qnn_backend_moe_feed_forward(self):
        from executorch.examples.models.llama.llama_transformer import MOEFeedForward
        from executorch.examples.models.llama.model_args import ModelArgs

        args = ModelArgs()
        args.dim = 32
        args.n_heads = 8
        args.n_layers = 2
        self.head_dim = args.dim // args.n_heads
        module = MOEFeedForward(args)  # noqa: F405
        sample_input = (
            torch.randint(low=0, high=100, size=(1, 32), dtype=torch.float32),
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_pixel_unshuffle_math_equivalent(self):
        module = PixelUnshuffleMathEquivalent(2)  # noqa: F405
        sample_input = (torch.rand(2, 2, 6, 6),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_residual_block(self):
        module = ResidualBlockModule()  # noqa: F405
        sample_input = (torch.randn(1, 32, 28, 28),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_simple_model(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_submodules(self):
        module = SimpleSubModules()  # noqa: F405
        sample_input = (
            torch.rand(1, 3, 8, 8),
            torch.rand(1, 3, 8, 8),
            torch.rand(1, 3, 8, 8),
            torch.rand(1, 3, 8, 8),
        )

        from executorch.backends.qualcomm.quantizer.quantizer import (
            get_submodule_type_predicate,
        )

        submodule_qconfig_list = [
            (
                get_submodule_type_predicate("Add"),
                ModuleQConfig(QuantDtype.use_16a16w),
            )  # noqa: F405
        ]
        module = self.get_qdq_module(
            module,
            sample_input,
            submodule_qconfig_list=submodule_qconfig_list,
        )
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_sort_indices(self):
        module = SortIndices()  # noqa: F405
        # values stay distinct after quantization, so the order is well defined
        sample_input = (torch.randperm(30, dtype=torch.float).reshape(3, 10),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_topk_and_index(self):
        module = TopKandIndex()  # noqa: F405
        sample_input = (torch.randn(3, 10),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_topk_indices(self):
        module = TopKIndices()  # noqa: F405
        # values stay distinct after quantization, so the order is well defined
        sample_input = (torch.randperm(30, dtype=torch.float).reshape(3, 10),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_topk_on_cpu_and_index(self):
        # int64 indices from a TopK left on CPU feed the delegated index
        module = TopKandIndex()  # noqa: F405
        sample_input = (torch.randn(3, 10),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module, sample_input, skip_node_op_set={"aten.topk.default"}
        )

    def test_qnn_backend_view_permute_matmul(self):
        module = ViewPermuteMatMul()  # noqa: F405
        torch.manual_seed(8)
        sample_input = (torch.randn([1, 8, 512]), torch.randn([1, 2, 8, 256]))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_zero_dim_tensor(self):
        module = ZeroDimTensor()  # noqa: F405
        sample_input = (torch.randn(1, 256, 125),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_example_models(self):
        instances = [
            {
                QCOM_MODULE: DeepLabV3ResNet101Model(),
                QCOM_ANNOTATION: (),
                QCOM_QUANT_DTYPE: QuantDtype.use_8a8w,
            },
            {
                QCOM_MODULE: EdsrModel(),
                QCOM_ANNOTATION: (),
                QCOM_QUANT_DTYPE: QuantDtype.use_8a8w,
            },
            {
                QCOM_MODULE: InceptionV3Model(),
                QCOM_ANNOTATION: (),
                QCOM_QUANT_DTYPE: QuantDtype.use_8a8w,
            },
            {
                QCOM_MODULE: InceptionV4Model(),
                QCOM_ANNOTATION: (),
                QCOM_QUANT_DTYPE: QuantDtype.use_8a8w,
            },
            # The module of llama is changing frequently. Reopen it when it's stable
            {
                QCOM_MODULE: MV2Model(),
                QCOM_ANNOTATION: (),
                QCOM_QUANT_DTYPE: QuantDtype.use_8a8w,
            },
            {
                QCOM_MODULE: MV3Model(),
                QCOM_ANNOTATION: (),
                QCOM_QUANT_DTYPE: QuantDtype.use_8a8w,
            },
            # only works on QNN 2.12 so far
            # { 'module': MobileBertModelExample(), 'annotation': (), QCOM_QUANT_DTYPE: QuantDtype.use_8a8w },
            {
                QCOM_MODULE: TorchVisionViTModel(),
                QCOM_ANNOTATION: (),
                QCOM_QUANT_DTYPE: QuantDtype.use_8a8w,
            },
            {
                QCOM_MODULE: Wav2LetterModel(),
                QCOM_ANNOTATION: (),
                QCOM_QUANT_DTYPE: QuantDtype.use_8a8w,
            },
        ]
        expected_partitions = [
            1,
            1,
            1,
            1,
            1,
            1,
            # For MobileBertModelExample
            # 1,
            1,
            1,
        ]
        # TODO: Due to trigger maximum recursion depth exceeded, need to check it.
        disable_validation()
        for i, instance in enumerate(instances):
            with self.subTest(i=i):
                module = instance[QCOM_MODULE].get_eager_model().eval()
                sample_input = instance[QCOM_MODULE].get_example_inputs()
                module = self.get_qdq_module(
                    module,
                    sample_input,
                    custom_quant_annotations=instance[QCOM_ANNOTATION],
                    quant_dtype=instance[QCOM_QUANT_DTYPE],
                )
                self.lower_module_and_test_output(
                    module,
                    sample_input,
                    expected_partitions=expected_partitions[i],
                    assert_output_equal=False,
                )


class TestQNNFloatingPointUtils(TestQNN):
    # TODO: refactor to support different backends
    def setUp(self):
        TestQNN.atol = 1e-1
        TestQNN.rtol = 1e-1
        TestQNN.enable_profile = False
        TestQNN.shared_buffer = False
        backend_options = generate_htp_compiler_spec(use_fp16=True)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            debug=False,
            saver=False,
        )

    def test_qnn_backend_compile_time_option_htp_performance(self):
        backend_options = generate_htp_compiler_spec(
            use_fp16=True,
            htp_performance_mode=QnnExecuTorchHtpPerformanceMode.kHtpHighPowerSaver,
        )
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))

        def output_callback(log_msg):
            msg = log_msg
            # Refer to HtpDevice.cpp for the following values
            min_voltage = "coreVoltageCornerMin 80"
            self.assertTrue(min_voltage in msg, f"Expecting '{min_voltage} ' in log")

        runtime_extra_commands = " --log_level 4"
        self.lower_module_and_test_output(
            module,
            sample_input,
            extra_cmds=runtime_extra_commands,
            output_callback=partial(output_callback),
            save_inference_speed=True,
        )

    def test_qnn_backend_dump_intermediate_outputs_topk(self):
        backend_options = generate_htp_compiler_spec(use_fp16=True)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            dump_intermediate_outputs=True,
        )
        module = TopKandIndex()  # noqa: F405
        sample_input = (torch.randn(3, 10),)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            expected_compared_events=4,
        )

    def test_qnn_backend_dump_intermediate_outputs_simple_model(self):
        if self.direct_build_folder:
            self.skipTest(
                "Direct mode does not support per-tensor dumping (HTP/LPAI backends)."
            )
        backend_options = generate_htp_compiler_spec(use_fp16=True)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            dump_intermediate_outputs=True,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            expected_compared_events=14,
        )

    def test_qnn_backend_skip_node_id_partitioner_conv(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_id_set={"aten_convolution_default_1"},
        )

    def test_qnn_backend_skip_node_id_partitioner_simple(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=3,
            skip_node_id_set={"aten_add_tensor", "aten_mean_dim"},
        )

    def test_qnn_backend_skip_node_id_partitioner_first_node(self):
        module = SkipNodeFirstOrLast()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28),)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            skip_node_id_set={"aten_relu_default"},
        )

    def test_qnn_backend_skip_node_id_partitioner_last_node(self):
        module = SkipNodeFirstOrLast()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28),)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            skip_node_id_set={"aten_add_tensor"},
        )

    def test_qnn_backend_skip_node_op_partitioner_back_to_back_complex(self):
        module = SkipSplitToConcat()  # noqa: F405
        sample_input = (
            torch.randn(1, 4, 4, 6),
            torch.randn(1, 4, 4, 2),
            torch.randn(1, 4, 4, 2),
            torch.randn(1, 4, 4, 2),
        )
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=3,
            skip_node_op_set={
                "aten.split_with_sizes_copy.default",
                "aten.cat.default",
            },
        )

    def test_qnn_backend_skip_node_op_partitioner_back_to_back_simple(self):
        module = SkipBackToBack()  # noqa: F405
        sample_input = (torch.randn(1, 4, 4, 4),)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_op_set={"aten.add.Tensor", "aten.mul.Tensor"},
        )

    def test_qnn_backend_skip_node_op_partitioner_multi_input(self):
        module = SkipMultiInput()  # noqa: F405
        sample_input = (torch.randn(1, 4, 4, 2), torch.randn(1, 4, 4, 2))
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_op_set={"aten.cat.default"},
        )

    def test_qnn_backend_skip_node_op_partitioner_multi_output(self):
        module = SkipMultiOutput()  # noqa: F405
        sample_input = (torch.randn(1, 4, 4, 4),)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_op_set={"aten.split_with_sizes_copy.default"},
        )

    def test_qnn_backend_skip_node_op_partitioner_simple_model(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_op_set={"aten.add.Tensor"},
        )

    def test_qnn_backend_spill_fill_buffer_size(self):
        module = LargeTensorLinear()  # noqa: F405
        sample_input = (torch.randn(1, 256, 512),)
        backend_options = generate_htp_compiler_spec(
            use_fp16=True,
            use_multi_contexts=True,
        )
        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        edge_prog = to_edge_transform_and_lower_to_qnn(
            module, sample_input, compiler_specs
        )

        max_sf_size = update_spill_fill_size(edge_prog.exported_program())
        self.assertNotEqual(0, max_sf_size)

    def test_qnn_backend_multi_contexts(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        backend_options = generate_htp_compiler_spec(
            use_fp16=True,
            use_dlbc=True,
            use_multi_contexts=True,
        )
        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        htp_pass_manager_cls = get_qnn_pass_manager_cls(
            QnnExecuTorchBackendType.kHtpBackend
        )
        pass_jobs = htp_pass_manager_cls.get_capture_program_passes()
        split_graph_pass, setting = self.split_graph(4)
        pass_jobs[split_graph_pass] = setting
        dep_table = htp_pass_manager_cls.get_passes_dependency_for_capture_program()
        dep_table[split_graph_pass] = [FoldQDQ]
        edge_prog = to_edge_transform_and_lower_to_qnn(
            module,
            sample_input,
            compiler_specs,
            dep_table=dep_table,
            passes_job=pass_jobs,
        )

        update_spill_fill_size(edge_prog.exported_program())
        exec_prog = edge_prog.to_executorch()
        self.verify_output(module, sample_input, exec_prog)

    def test_qnn_backend_multi_contexts_composite(self):
        backend_options = generate_htp_compiler_spec(
            use_fp16=True,
            use_dlbc=True,
            use_multi_contexts=True,
        )
        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        module = CompositeDelegateModule(  # noqa: F405
            compiler_specs=compiler_specs,
            to_edge_transform_and_lower_method=to_edge_transform_and_lower_to_qnn,
        )
        sample_input = module.get_random_input()
        edge_prog = to_edge(
            torch.export.export(module, sample_input, strict=True),
        )
        update_spill_fill_size(edge_prog.exported_program())
        exec_prog = edge_prog.to_executorch()
        self.verify_output(module.get_reference_module(), sample_input, exec_prog)

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.49"),
        "feature is enable after 2.49.",
    )
    def test_qnn_backend_graph_splitting(self):
        backend_options = generate_htp_compiler_spec(
            use_fp16=True,
            use_graph_splitting=True,
        )
        compiler_spec = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            profile_level=3,
        )
        sample_input = (torch.randn([2, 5, 1, 3]),)
        module = Relu()  # noqa: F405
        edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
            module, sample_input, compiler_spec
        ).to_executorch()
        # file for subgraph 0
        # delete artifact before assertion to avoid leak
        file_name = "forward_schematic.bin_sg_0.py"
        file_exist = os.path.isfile(file_name)
        if file_exist:
            os.remove(file_name)
        self.assertTrue(file_exist)
        self.verify_output(
            module=module, sample_inputs=sample_input, executorch_prog=edge_prog_mgr
        )

    def test_qnn_backend_multi_graphs(self):
        if self.enable_x86_64:
            self.skipTest("weight sharing is not supported on host machine")

        seq_conv = Conv2dSequential()  # noqa: F405
        # weight sharing
        modules = [seq_conv, seq_conv.second]
        sample_inputs = [(torch.randn([1, 1, 3, 3]),), (torch.randn([1, 3, 3, 3]),)]
        graph_names = ["seq_conv", "single_conv"]
        backend_options = generate_htp_compiler_spec(
            use_fp16=True,
            use_weight_sharing=True,
        )
        compiler_specs = [
            generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
            )
        ] * len(graph_names)

        modules_dict = {}
        sample_inputs_dict = {}
        compiler_specs_dict = {}
        for i, graph_name in enumerate(graph_names):
            modules_dict[graph_name] = modules[i]
            sample_inputs_dict[graph_name] = sample_inputs[i]
            compiler_specs_dict[graph_name] = compiler_specs[i]
        delegated_program = to_edge_transform_and_lower_to_qnn(
            modules_dict, sample_inputs_dict, compiler_specs_dict
        )
        executorch_prog = delegated_program.to_executorch()
        for index, module in enumerate(modules):
            self.verify_output(
                module=module,
                sample_inputs=sample_inputs[index],
                executorch_prog=executorch_prog,
                method_index=index,
            )

    def test_qnn_backend_dump_qnn_graph_multi_method(self):
        if self.enable_x86_64:
            self.skipTest("weight sharing is not supported on host machine")

        seq_conv = Conv2dSequential()  # noqa: F405
        # weight sharing
        modules = [seq_conv, seq_conv.second]
        sample_inputs = [(torch.randn([1, 1, 3, 3]),), (torch.randn([1, 3, 3, 3]),)]
        graph_names = ["seq_conv", "single_conv"]
        backend_options = generate_htp_compiler_spec(
            use_fp16=True,
            use_weight_sharing=True,
        )
        with tempfile.TemporaryDirectory() as dump_dir:
            compiler_specs = [
                generate_qnn_executorch_compiler_spec(
                    soc_model=self.chipset_table[TestQNN.soc_model],
                    backend_options=backend_options,
                    dump_qnn_graph_path=dump_dir,
                )
            ] * len(graph_names)

            modules_dict = {}
            sample_inputs_dict = {}
            compiler_specs_dict = {}
            for i, graph_name in enumerate(graph_names):
                modules_dict[graph_name] = modules[i]
                sample_inputs_dict[graph_name] = sample_inputs[i]
                compiler_specs_dict[graph_name] = compiler_specs[i]
            delegated_program = to_edge_transform_and_lower_to_qnn(
                modules_dict, sample_inputs_dict, compiler_specs_dict
            )
            delegated_program.to_executorch()
            for graph_name in graph_names:
                validate_dlc(f"{dump_dir}/{graph_name}_0.dlc")

    def test_qnn_backend_profile_op(self):
        TestQNN.profile_level = 2
        backend_options = generate_htp_compiler_spec(use_fp16=True)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            profile_level=2,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            expected_profile_events=29 if self.enable_x86_64 else 32,
        )
        TestQNN.profile_level = 0

    def test_qnn_backend_runtime_option_heap_profile(self):
        if self.enable_x86_64:
            self.skipTest("heap profiling is not supported on host machine")
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))

        backend_options = generate_htp_compiler_spec(
            use_fp16=True,
            use_multi_contexts=True,
        )

        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            profile_level=2,  # if 0 for closing heap profiling
        )

        htp_pass_manager_cls = get_qnn_pass_manager_cls(
            QnnExecuTorchBackendType.kHtpBackend
        )
        pass_jobs = htp_pass_manager_cls.get_capture_program_passes()
        split_graph_pass, setting = self.split_graph(4)
        pass_jobs[split_graph_pass] = setting
        dep_table = htp_pass_manager_cls.get_passes_dependency_for_capture_program()
        dep_table[split_graph_pass] = [FoldQDQ]

        edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
            module=module,
            inputs=sample_input,
            compiler_specs=compiler_specs,
            dep_table=dep_table,
            passes_job=pass_jobs,
        )
        exec_prog = edge_prog_mgr.to_executorch()
        self.verify_output(
            module,
            sample_input,
            exec_prog,
            save_heap_result=True,
        )

    def test_qnn_backend_runtime_option_htp_performance(self):
        backend_options = generate_htp_compiler_spec(use_fp16=True)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))

        def output_callback(log_msg, is_burst):
            msg = log_msg
            # Refer to HtpDevice.cpp for the following values
            min_voltage = (
                "coreVoltageCornerMin 160" if is_burst else "coreVoltageCornerMin 80"
            )
            self.assertTrue(min_voltage in msg, f"Expecting '{min_voltage} ' in log")

        burst_runtime_commands = (
            " --htp_performance_mode 2 --log_level 4"  # kHtpBurst, kLogLevelVerbose
        )
        self.lower_module_and_test_output(
            module,
            sample_input,
            extra_cmds=burst_runtime_commands,
            output_callback=partial(output_callback, is_burst=True),
            save_inference_speed=True,
        )
        burst_speed = 1000 / self.inference_speed  # inferences per second

        power_saver_runtime_commands = " --htp_performance_mode 6 --log_level 4"  # kHtpHighPowerSaver, kLogLevelVerbose
        self.lower_module_and_test_output(
            module,
            sample_input,
            extra_cmds=power_saver_runtime_commands,
            output_callback=partial(output_callback, is_burst=False),
            save_inference_speed=True,
        )
        power_saver_speed = 1000 / self.inference_speed  # inferences per second

        # Only need to ensure device burst is faster than high power saver
        if not self.enable_x86_64:
            self.assertGreater(
                burst_speed,
                power_saver_speed,
                f"Burst mode should be faster than high power saver mode, Burst: {burst_speed} inference / second, High Power Saver: {power_saver_speed} inference /second.",
            )

    def test_qnn_backend_runtime_option_log(self):
        backend_options = generate_htp_compiler_spec(use_fp16=True)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        runtime_commands = " --log_level 4"  # kLogLevelVerbose

        def output_callback(log_msg):
            msg = log_msg
            # Check log prefix, different QNN version will have slightly different message format.
            self.assertTrue(
                any(
                    sub in msg
                    for sub in [
                        "[Qnn ExecuTorch]: QnnDsp <V>",
                        "[Qnn ExecuTorch]:  <V>",
                    ]
                ),
                "Expecting Verbose message in log",
            )

        self.lower_module_and_test_output(
            module,
            sample_input,
            extra_cmds=runtime_commands,
            output_callback=output_callback,
        )

    def test_qnn_backend_runtime_option_profile(self):
        TestQNN.profile_level = 2
        backend_options = generate_htp_compiler_spec(use_fp16=True)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            profile_level=0,  # Turn on using runtime command
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        runtime_commands = " --profile_level 2"  # kProfileDetailed
        # With same model, expected_profile events for this UT should match test_qnn_backend_profile_op
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            expected_profile_events=29 if self.enable_x86_64 else 32,
            extra_cmds=runtime_commands,
        )
        TestQNN.profile_level = 0

    def test_qnn_backend_shared_buffer(self):
        if self.enable_x86_64:
            self.skipTest("shared buffer is not supported on host machine")
        TestQNN.shared_buffer = True
        backend_options = generate_htp_compiler_spec(
            use_fp16=True,
        )
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            shared_buffer=True,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))

        def output_callback(log_msg):
            self.assertIn("Shared buffer initialized via libcdsprpc", log_msg)

        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            output_callback=output_callback,
        )

    def test_qnn_backend_online_prepare(self):
        if self.enable_x86_64:
            self.skipTest("TODO: add online_prepare support on host platform")

        backend_options = generate_htp_compiler_spec(use_fp16=True)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            online_prepare=True,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_dump_qnn_graph(self):
        backend_options = generate_htp_compiler_spec(use_fp16=True)
        with tempfile.TemporaryDirectory() as dump_dir:
            TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
                dump_qnn_graph_path=dump_dir,
            )
            module = SimpleModel()  # noqa: F405
            sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
            self.lower_module_and_test_output(module, sample_input)
            validate_dlc(f"{dump_dir}/forward_0.dlc")

    def test_qnn_backend_dump_qnn_graph_multi_partition(self):
        backend_options = generate_htp_compiler_spec(use_fp16=True)
        with tempfile.TemporaryDirectory() as dump_dir:
            TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
                dump_qnn_graph_path=dump_dir,
            )
            module = SimpleModel()  # noqa: F405
            sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
            self.lower_module_and_test_output(
                module,
                sample_input,
                expected_partitions=2,
                skip_node_id_set={"aten_convolution_default_1"},
            )
            validate_dlc(f"{dump_dir}/forward_0.dlc")
            validate_dlc(f"{dump_dir}/forward_1.dlc")

    @unittest.expectedFailure
    def test_qnn_backend_context_direct(self):
        # TODO: Fix QNN tools pairs with np 2.x
        with tempfile.TemporaryDirectory() as tmp_dir:
            module = ContextBinaryExample()  # noqa: F405
            generate_context_binary(
                module=module,
                inputs=module.example_inputs(),
                quantized=False,
                artifact_dir=tmp_dir,
            )
            ctx_path = f"{tmp_dir}/model_ctx.bin"
            bundle_program = from_context_binary(ctx_path, "ctx_loader")
            self.verify_output(
                module,
                tuple(
                    torch.randn(size=v.shape, dtype=v.dtype)
                    for v in bundle_program["inputs"].values()
                ),
                bundle_program["edge_program_manager"].to_executorch(),
            )

    def test_qnn_backend_context_extraction(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        compiler_specs = [
            self.compiler_specs,
        ]
        validators = [validate_context_binary]

        for compiler_spec, validate in zip(compiler_specs, validators):
            edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                module, sample_input, compiler_spec
            )
            lowered_module = edge_prog_mgr.exported_program().graph_module._modules[
                "lowered_module_0"
            ]
            binary = PyQnnManagerAdaptor.StripProtocol(lowered_module.processed_bytes)
            validate(binary)

    def test_qnn_backend_dump_context_from_pte(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        compiler_specs = [
            self.compiler_specs,
        ]
        validators = [validate_context_binary]

        for compiler_spec, validate in zip(compiler_specs, validators):
            edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                module, sample_input, compiler_spec
            ).to_executorch()

            with (
                tempfile.TemporaryDirectory() as tmp_dir,
                tempfile.TemporaryDirectory() as dump_dir,
            ):
                pte_path = f"{tmp_dir}/model.pte"
                with open(pte_path, "wb") as f:
                    edge_prog_mgr.write_to_file(f)

                dump_context_from_pte(pte_path, output_dir=dump_dir)
                binary_name = f"{dump_dir}/forward_0.bin"
                self.assertTrue(os.path.isfile(binary_name))
                with open(binary_name, "rb") as f:
                    stripped_binary = f.read()
                    validate(stripped_binary)

    def test_qnn_backend_draw_graph(self):
        golden_data = """digraph test {
            rankdir=TB
            "aten_convolution_default@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_convolution_default@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_relu_default@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_relu_default@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_relu_default_1@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_relu_default_1@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "output_aten_add_tensor@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightgreen">name: output_aten_add_tensor@0</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_READ</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_convolution_default_1@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_convolution_default_1@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_permute_copy_default@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_permute_copy_default@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "input_0_x@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightgreen">name: input_0_x@0</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_WRITE</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">dims: [1, 32, 28, 28]</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "p_conv2_weight@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightpink">name: p_conv2_weight@0</TD></TR>
                        <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                        <TR><TD BGCOLOR="lightpink">dims: [3, 3, 32, 32]</TD></TR>
                        <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "p_conv2_bias@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightpink">name: p_conv2_bias@0</TD></TR>
                        <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                        <TR><TD BGCOLOR="lightpink">dims: [32]</TD></TR>
                        <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "p_conv1_weight@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightpink">name: p_conv1_weight@0</TD></TR>
                        <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                        <TR><TD BGCOLOR="lightpink">dims: [3, 3, 32, 32]</TD></TR>
                        <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "p_conv1_bias@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightpink">name: p_conv1_bias@0</TD></TR>
                        <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                        <TR><TD BGCOLOR="lightpink">dims: [32]</TD></TR>
                        <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "input_0_x@0" -> "aten_permute_copy_default@0"
            "aten_permute_copy_default@0" -> "aten_convolution_default@0"
            "p_conv1_weight@0" -> "aten_convolution_default@0"
            "p_conv1_bias@0" -> "aten_convolution_default@0"
            "aten_convolution_default@0" -> "aten_relu_default@0"
            "aten_convolution_default_1@0" -> "aten_relu_default_1@0"
            "aten_permute_copy_default@0" -> "aten_convolution_default_1@0"
            "p_conv2_weight@0" -> "aten_convolution_default_1@0"
            "p_conv2_bias@0" -> "aten_convolution_default_1@0"
            "aten_relu_default@0" -> "output_aten_add_tensor@0"
            "aten_relu_default_1@0" -> "output_aten_add_tensor@0"
        }
        """
        module = DrawGraphModel()  # noqa: F405
        sample_input = (torch.randn(1, 32, 28, 28),)
        # TODO: Figure out how to get the original graph module with the to_edge_transform_and_lowering_to_qnn API
        delegated_program = capture_program(module, sample_input)

        """
        This piece of code simulates the behavior of the final preprocessing step to obtain the op wrapper list.
        In practice, users need to set a breakpoint in the preprocessing step and use the DrawGraph tool to visualize the graph.
        """
        edge_program = get_qnn_pass_manager_cls()().transform_for_preprocess_pipeline(
            delegated_program.exported_program
        )
        graph_module = edge_program.graph_module
        nodes_to_wrappers = defaultdict(dict)
        node_visitors = get_node_visitors(
            edge_program,
            enable_tensor_dump=False,
            backend_type=QnnExecuTorchBackendType.kHtpBackend,
        )

        py_op_wrapper_list = []
        for node in graph_module.graph.nodes:
            if node.op == "call_function":
                if node.target.__name__ in node_visitors:
                    py_op_wrapper = node_visitors[node.target.__name__].define_node(
                        node, nodes_to_wrappers
                    )
                    if py_op_wrapper is not None:
                        if isinstance(py_op_wrapper, List):
                            py_op_wrapper_list.extend(py_op_wrapper)
                        else:
                            py_op_wrapper_list.append(py_op_wrapper)
                elif node.op in [
                    "get_attr",
                    "placeholder",
                    "output",
                ]:
                    continue
        # random py_op_wrapper_list to check it's correctness
        random.shuffle(py_op_wrapper_list)
        with tempfile.TemporaryDirectory() as tmp_dir:
            DrawGraph("test", tmp_dir, py_op_wrapper_list, dot_string=True)
            test_file = os.path.join(tmp_dir, "test.dot")
            with open(test_file, "r") as test:
                test_data = test.read()
            assert sorted(golden_data.split()) == sorted(
                test_data.split()
            ), "Generated .dot file does not match the golden file."

    def test_qnn_backend_generate_optrace(self):
        if self.enable_x86_64:
            self.skipTest(
                "Optrace requires on-device execution; not supported on x86_64 host."
            )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        backend_options = generate_htp_compiler_spec(use_fp16=True)

        # Two compiler specs exercise both prepare modes:
        #   - online-prepare: profile_level is set by the QNN CLI at host-side
        #     context-binary-generation time, so no profile_level here.
        #   - offline-prepare: profile_level=3 is REQUIRED at AoT so the .pte's
        #     embedded context binary carries optrace instrumentation and schematic.bin.
        compiler_specs = [
            generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
                online_prepare=True,
            ),
            generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
                profile_level=3,
            ),
        ]

        for compiler_spec in compiler_specs:
            edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                module, sample_input, compiler_spec
            ).to_executorch()
            with tempfile.TemporaryDirectory() as tmp_dir:
                pte_path = f"{tmp_dir}/model.pte"
                with open(pte_path, "wb") as f:
                    edge_prog_mgr.write_to_file(f)

                device = self.get_device_tool(pte_path)
                artifacts = generate_htp_profile_result(
                    artifact_dir=tmp_dir,
                    soc_id=self.chipset_table[self.soc_model],
                    pte_path=pte_path,
                    inputs=[sample_input],
                    device=device,
                )
                for a in artifacts:
                    with open(a.chrometrace_json, "r") as f:
                        chrometrace = json.load(f)
                    for row in chrometrace["traceEvents"]:
                        self.assertIn("pid", row)
                    self.assertIsNotNone(
                        a.qhas_json,
                        "optrace mode should produce a valid QHAS JSON.",
                    )
                    with open(a.qhas_json, "r") as f:
                        self.assertIn("data", json.load(f))


class TestQNNQuantizedUtils(TestQNN):
    def setUp(self):
        match get_backend_type(self.backend):
            case QnnExecuTorchBackendType.kHtpBackend:
                backend_options = generate_htp_compiler_spec(use_fp16=False)
            case QnnExecuTorchBackendType.kLpaiBackend:
                backend_options = generate_lpai_compiler_spec(
                    target_env=self.get_lpai_target_env()
                )
            case _:
                raise ValueError("Backend is not implemented yet")
        TestQNN.atol = 1e-1
        TestQNN.rtol = 1
        TestQNN.enable_profile = False
        TestQNN.shared_buffer = False
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            debug=False,
            saver=False,
        )

    def test_qnn_backend_compile_time_option_htp_performance(self):
        backend_options = generate_htp_compiler_spec(
            use_fp16=False,
            htp_performance_mode=QnnExecuTorchHtpPerformanceMode.kHtpHighPowerSaver,
        )
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)

        def output_callback(log_msg):
            msg = log_msg
            # Refer to HtpDevice.cpp for the following values
            min_voltage = "coreVoltageCornerMin 80"
            self.assertTrue(min_voltage in msg, f"Expecting '{min_voltage} ' in log")

        runtime_extra_commands = " --log_level 4"
        self.lower_module_and_test_output(
            module,
            sample_input,
            extra_cmds=runtime_extra_commands,
            output_callback=partial(output_callback),
            save_inference_speed=True,
        )

    def test_qnn_backend_dump_intermediate_outputs_simple_model(self):
        # TODO: LPAI direct mode support per-tensor dumping.
        if self.direct_build_folder:
            self.skipTest(
                "Direct mode does not support per-tensor dumping (HTP/LPAI backends)."
            )
        match get_backend_type(self.backend):
            case QnnExecuTorchBackendType.kHtpBackend:
                backend_options = generate_htp_compiler_spec(use_fp16=False)
                expected_compared_events = 14
            case QnnExecuTorchBackendType.kLpaiBackend:
                backend_options = generate_lpai_compiler_spec(
                    target_env=self.get_lpai_target_env()
                )
                # I/O q/dq nodes fall back to CPU via FoldQDQ LPAI workaround
                # and are excluded from QNN etdump; update after first LPAI run
                expected_compared_events = 17
            case _:
                raise ValueError("Backend is not implemented yet")
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            dump_intermediate_outputs=True,
        )
        module = SimpleModel()  # noqa: F405
        torch.manual_seed(8)
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        qdq_module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            qdq_module,
            sample_input,
            expected_partitions=1,
            expected_compared_events=expected_compared_events,
        )

    def test_qnn_backend_dump_intermediate_outputs_conv_relu(self):
        match get_backend_type(self.backend):
            case QnnExecuTorchBackendType.kHtpBackend:
                backend_options = generate_htp_compiler_spec(use_fp16=False)
            case QnnExecuTorchBackendType.kLpaiBackend:
                backend_options = generate_lpai_compiler_spec(
                    target_env=self.get_lpai_target_env()
                )
            case _:
                raise ValueError("Backend is not implemented yet")
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            dump_intermediate_outputs=True,
        )
        sample_input = (torch.randn(1, 3, 8, 8),)
        module = ConvRelu()  # noqa: F405
        module = self.get_qdq_module(module, sample_input)

        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            expected_compared_events=2,
        )

    def test_qnn_backend_dump_intermediate_outputs_topk(self):
        torch.manual_seed(8)
        backend_options = generate_htp_compiler_spec(use_fp16=False)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            dump_intermediate_outputs=True,
        )
        module = TopKandIndex()  # noqa: F405
        sample_input = (torch.randn(3, 10),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            expected_compared_events=4,
        )

    @unittest.skip("Test failing after QNN 2.45")
    def test_qnn_backend_dynamic_shape(self):
        from executorch.backends.qualcomm._passes.build_quant_io import BuildQuantIo
        from executorch.backends.qualcomm.utils.constants import (
            QCOM_DTYPE,
            QCOM_QUANT_ATTRS,
        )
        from executorch.exir.capture._config import ExecutorchBackendConfig

        module = Add()  # noqa: F405
        last_dim = torch.export.Dim("last_dim", min=1, max=8)
        dynamic_shapes = {"x": {3: last_dim}, "y": {3: last_dim}}
        # the tracing input in dynamic dimension should have maximun expected
        # value for QNN to be setup correctly
        input_shape = (1, 2, 3, last_dim.max)
        sample_input = (
            torch.randint(0, 2, input_shape, dtype=torch.float),
            torch.randint(0, 2, input_shape, dtype=torch.float),
        )
        module = self.get_qdq_module(
            module,
            sample_input,
            quant_dtype=QuantDtype.use_16a16w,
            dynamic_shapes=dynamic_shapes,
        )
        # only few ops with 16bit are supported with dynamic shape now
        # strip unsupported quantize / dequantize ops generated in preprocess
        pass_jobs = get_qnn_pass_manager_cls().get_capture_program_passes()
        pass_jobs[TagQuantIO][QCOM_PASS_ACTIVATE_KEY] = True
        pass_jobs[TagQuantIO][QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY][
            "get_quant_io_dtype_fn"
        ] = lambda n: (
            torch.uint16 if any(name in n.name for name in ["x", "y", "add"]) else None
        )
        edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
            module,
            sample_input,
            self.compiler_specs,
            dynamic_shapes=dynamic_shapes,
            passes_job=pass_jobs,
        )

        # collect encodings for ios
        input_encodings, output_encodings = [], []
        for n in edge_prog_mgr.exported_program().graph.nodes:
            if n.op == "placeholder":
                input_encodings.append(n.meta[QCOM_QUANT_ATTRS])
                input_encodings[-1][QCOM_DTYPE] = torch.uint16
            elif n.op == "output":
                output_encodings = n.meta[QCOM_QUANT_ATTRS_MAP].values()
                for output_encoding in output_encodings:
                    output_encoding[QCOM_DTYPE] = torch.uint16

        exec_prog = edge_prog_mgr.to_executorch(
            ExecutorchBackendConfig(passes=[BuildQuantIo()])
        )

        for dim in range(last_dim.min, last_dim.max + 1):
            with self.subTest(i=dim):
                input_shape = (1, 2, 3, dim)
                sample_input = (torch.rand(input_shape), torch.rand(input_shape))
                self.verify_output(
                    module,
                    sample_input,
                    exec_prog,
                    input_encodings=tuple(input_encodings),
                    output_encodings=tuple(output_encodings),
                    check_io_shape=True,
                )

    def test_qnn_backend_rewrite_prepared_observer(self):
        from torchao.quantization.pt2e import FixedQParamsObserver

        module = ReWriteObs()  # noqa: F405
        sample_input = (torch.randn([3, 1]),)
        module = torch.export.export(module, sample_input, strict=True).module()

        quantizer = make_quantizer(
            backend=get_backend_type(self.backend), soc_model=self.soc_model
        )

        prepared = prepare_pt2e(module, quantizer)
        prepared(*sample_input)

        new_obs = FixedQParamsObserver(
            scale=0.004,
            zero_point=0,
            dtype=torch.uint8,
            quant_min=0,
            quant_max=255,
            qscheme=torch.per_tensor_affine,
        )

        rewrite_prepared_observer(prepared, {"activation_post_process_2": new_obs})
        self.assertTrue(
            prepared.activation_post_process_1
            == prepared.activation_post_process_2
            == new_obs
        )
        quantized_module = convert_pt2e(prepared)
        self.lower_module_and_test_output(quantized_module, sample_input)

    def test_qnn_backend_saver_backend(self):
        backend_options = generate_htp_compiler_spec(use_fp16=False)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            saver=True,
        )
        module = Relu()  # noqa: F405
        sample_input = (torch.randn([2, 5, 1, 3]),)
        module = self.get_qdq_module(module, sample_input)

        from executorch.backends.qualcomm.serialization.qc_schema_serialize import (
            flatbuffer_to_option,
            option_to_flatbuffer,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            option = flatbuffer_to_option(TestQNN.compiler_specs[0].value)
            option.saver_output_dir = f"{tmp_dir}/saver_output"
            TestQNN.compiler_specs[0].value = option_to_flatbuffer(option)

            with self.assertRaises(SystemExit):
                self.lower_module_and_test_output(module, sample_input)
            self.assertTrue(
                os.path.isfile(f"{tmp_dir}/saver_output/params.bin"),
                "failed to find params.bin",
            )
            self.assertTrue(
                os.path.isfile(f"{tmp_dir}/saver_output/saver_output.c"),
                "failed to find saver_output.c",
            )

    def test_qnn_backend_skip_node_id_partitioner_simple(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=3,
            skip_node_id_set={"aten_add_tensor", "aten_mean_dim"},
        )

    @unittest.skip("Both lpai/htp fails when node with weights got fallback.")
    def test_qnn_backend_skip_node_id_partitioner_conv(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_id_set={"aten_convolution_default_1"},
        )

    def test_qnn_backend_skip_node_id_partitioner_first_node(self):
        module = SkipNodeFirstOrLast()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            skip_node_id_set={"aten_relu_default"},
        )

    def test_qnn_backend_skip_node_id_partitioner_last_node(self):
        module = SkipNodeFirstOrLast()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            skip_node_id_set={"aten_add_tensor"},
        )

    def test_qnn_backend_skip_node_id_partitioner_int_node(self):
        module = SkipIntNode()  # noqa: F405
        sample_input = (
            torch.randint(0, 5, (2, 3, 4), dtype=torch.int32),
            torch.randint(0, 5, (2, 3, 4), dtype=torch.int32),
        )
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_id_set={"aten_mul_tensor"},
        )

    def test_qnn_backend_skip_node_id_quantizer(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))

        # define compile specs
        match get_backend_type(self.backend):
            case QnnExecuTorchBackendType.kHtpBackend:
                backend_options = generate_htp_compiler_spec(use_fp16=False)
            case QnnExecuTorchBackendType.kLpaiBackend:
                backend_options = generate_lpai_compiler_spec(
                    target_env=self.get_lpai_target_env()
                )
            case _:
                raise ValueError("Backend is not implemented yet")
        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        # define quantizer
        quantizer = make_quantizer(
            backend=get_backend_type(self.backend), soc_model=self.soc_model
        )

        # define calibration method
        def calibrator(gm):
            gm(*sample_input)

        # get partially lowererd graph module
        graph_module, edge_prog_mgrs = skip_annotation(
            nn_module=module,
            quantizer=quantizer,
            compiler_specs=compiler_specs,
            sample_input=sample_input,
            calibration_cb=calibrator,
            fp_node_id_set={"conv2d"},
        )
        self.assertEqual(len(edge_prog_mgrs), 1)
        # lower all graph again, the skipped operators will be left in CPU
        exec_prog = to_edge(
            torch.export.export(graph_module, sample_input, strict=True),
        ).to_executorch()
        self.verify_output(module, sample_input, exec_prog)

    def test_qnn_backend_skip_node_op_partitioner_back_to_back_complex(self):
        module = SkipSplitToConcat()  # noqa: F405
        sample_input = (
            torch.randn(1, 4, 4, 6),
            torch.randn(1, 4, 4, 2),
            torch.randn(1, 4, 4, 2),
            torch.randn(1, 4, 4, 2),
        )
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=3,
            skip_node_op_set={
                "aten.split_with_sizes_copy.default",
                "aten.cat.default",
            },
        )

    def test_qnn_backend_skip_node_op_partitioner_back_to_back_simple(self):
        module = SkipBackToBack()  # noqa: F405
        sample_input = (torch.randn(1, 4, 4, 4),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_op_set={"aten.add.Tensor", "aten.mul.Tensor"},
        )

    def test_qnn_backend_skip_node_op_partitioner_multi_input(self):
        module = SkipMultiInput()  # noqa: F405
        sample_input = (torch.randn(1, 4, 4, 2), torch.randn(1, 4, 4, 2))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_op_set={"aten.cat.default"},
        )

    def test_qnn_backend_skip_node_op_partitioner_multi_output(self):
        module = SkipMultiOutput()  # noqa: F405
        sample_input = (torch.randn(1, 4, 4, 4),)
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_op_set={"aten.split_with_sizes_copy.default"},
        )

    def test_qnn_backend_skip_node_op_partitioner_simple_model(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=2,
            skip_node_op_set={"aten.add.Tensor"},
        )

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.51"),
        "depth-first cut requires QNN SDK 2.51 or newer",
    )
    def test_qnn_backend_dfcut(self):
        if get_backend_type(self.backend) != QnnExecuTorchBackendType.kLpaiBackend:
            self.skipTest("depth-first cut is only supported on LPAI")
        torch.manual_seed(8)
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))

        with tempfile.TemporaryDirectory() as tmp_dir:
            cut_plan_path = f"{tmp_dir}/cut_plan_nodes.json"
            with open(cut_plan_path, "w") as f:
                json.dump(
                    [
                        {
                            "nodes": ["aten_convolution_default"],
                            "h_branches": 2,
                            "w_branches": 1,
                        }
                    ],
                    f,
                )
            lpai_custom_prepare_config_file = f"{tmp_dir}/custom_prepare_config.json"
            with open(lpai_custom_prepare_config_file, "w") as f:
                json.dump({"cut_plan": cut_plan_path}, f)

            # backend is guaranteed to be kLpaiBackend by the skipTest() above.
            backend_options = generate_lpai_compiler_spec(
                target_env=self.get_lpai_target_env(),
                lpai_custom_prepare_config_file=lpai_custom_prepare_config_file,
            )
            TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
            )
            module = self.get_qdq_module(module, sample_input)
            with capture_native_output() as captured:
                self.lower_module_and_test_output(
                    module,
                    sample_input,
                )
                captured.seek(0)
                native_output = captured.read().decode(errors="replace")
                tail = "\n".join(native_output.splitlines()[-20:])
                self.assertIn(
                    "Cutting plan provided",
                    native_output,
                    "expected the LPAI host compiler to log that the cut plan "
                    f"was read, not silently ignored; last lines of captured "
                    f"native output:\n{tail}",
                )

    def test_qnn_backend_skip_node_op_quantizer(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))

        # define compile specs
        match get_backend_type(self.backend):
            case QnnExecuTorchBackendType.kHtpBackend:
                backend_options = generate_htp_compiler_spec(use_fp16=False)
            case QnnExecuTorchBackendType.kLpaiBackend:
                backend_options = generate_lpai_compiler_spec(
                    target_env=self.get_lpai_target_env()
                )
            case _:
                raise ValueError("Backend is not implemented yet")
        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        # define quantizer
        quantizer = make_quantizer(
            backend=get_backend_type(self.backend), soc_model=self.soc_model
        )

        # define calibration method
        def calibrator(gm):
            gm(*sample_input)

        # get partially lowererd graph module
        graph_module, edge_prog_mgrs = skip_annotation(
            nn_module=module,
            quantizer=quantizer,
            compiler_specs=compiler_specs,
            sample_input=sample_input,
            calibration_cb=calibrator,
            fp_node_op_set={torch.ops.aten.add.Tensor},
        )
        self.assertEqual(len(edge_prog_mgrs), 2)
        # lower all graph again, the skipped operators will be left in CPU
        exec_prog = exec_prog = to_edge(
            torch.export.export(graph_module, sample_input, strict=True),
        ).to_executorch()
        self.verify_output(module, sample_input, exec_prog)

    def test_qnn_backend_spill_fill_buffer_size(self):
        module = LargeTensorLinear()  # noqa: F405
        sample_input = (torch.randn(1, 256, 512),)
        module = self.get_qdq_module(module, sample_input)
        backend_options = generate_htp_compiler_spec(
            use_fp16=False,
            use_multi_contexts=True,
        )
        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        edge_prog = to_edge_transform_and_lower_to_qnn(
            module, sample_input, compiler_specs
        )

        max_sf_size = update_spill_fill_size(edge_prog.exported_program())
        self.assertNotEqual(0, max_sf_size)

    def test_qnn_backend_graph_level_mixed_precision(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))

        # define compile spec
        backend_options = generate_htp_compiler_spec(
            use_fp16=False,
        )
        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        # define quantizer
        quantizer = make_quantizer(
            backend=get_backend_type(self.backend), soc_model=self.soc_model
        )

        # define calibration method
        def calibrator(gm):
            gm(*sample_input)

        # get partially lowererd graph module
        graph_module, edge_prog_mgrs = skip_annotation(
            nn_module=module,
            quantizer=quantizer,
            compiler_specs=compiler_specs,
            sample_input=sample_input,
            calibration_cb=calibrator,
            fp_node_id_set={"add", "mean"},
            fallback_to_cpu=False,
        )
        self.assertEqual(len(edge_prog_mgrs), 5)
        # lower all graph again, the skipped operators will be delegated with fp16
        exec_prog = to_edge(
            torch.export.export(graph_module, sample_input, strict=True),
        ).to_executorch()
        self.verify_output(module, sample_input, exec_prog)

    def test_qnn_backend_multi_contexts(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        backend_options = generate_htp_compiler_spec(
            use_fp16=False,
            use_dlbc=True,
            use_multi_contexts=True,
        )
        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        htp_pass_manager_cls = get_qnn_pass_manager_cls(
            QnnExecuTorchBackendType.kHtpBackend
        )
        pass_jobs = htp_pass_manager_cls.get_capture_program_passes()
        split_graph_pass, setting = self.split_graph(4)
        pass_jobs[split_graph_pass] = setting
        dep_table = htp_pass_manager_cls.get_passes_dependency_for_capture_program()
        dep_table[split_graph_pass] = [FoldQDQ]
        edge_prog = to_edge_transform_and_lower_to_qnn(
            module,
            sample_input,
            compiler_specs,
            dep_table=dep_table,
            passes_job=pass_jobs,
        )

        update_spill_fill_size(edge_prog.exported_program())
        exec_prog = edge_prog.to_executorch()
        self.verify_output(module, sample_input, exec_prog)

    def test_qnn_backend_multi_contexts_composite(self):
        backend_options = generate_htp_compiler_spec(
            use_fp16=False,
            use_dlbc=True,
            use_multi_contexts=True,
        )
        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        module = CompositeDelegateModule(  # noqa: F405
            compiler_specs=compiler_specs,
            to_edge_transform_and_lower_method=to_edge_transform_and_lower_to_qnn,
            quantize_method=self.get_qdq_module,
        )
        sample_input = module.get_random_input()
        edge_prog = to_edge(
            torch.export.export(module, sample_input, strict=True),
        )
        update_spill_fill_size(edge_prog.exported_program())
        exec_prog = edge_prog.to_executorch()
        self.verify_output(module.get_reference_module(), sample_input, exec_prog)

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.49"),
        "feature is enable after 2.49.",
    )
    def test_qnn_backend_graph_splitting(self):
        backend_options = generate_htp_compiler_spec(
            use_fp16=False,
            use_graph_splitting=True,
        )
        compiler_spec = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            profile_level=3,
        )
        sample_input = (torch.randn([2, 5, 1, 3]),)
        module = Relu()  # noqa: F405
        module = self.get_qdq_module(
            module, sample_input, quant_dtype=QuantDtype.use_8a8w
        )
        edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
            module, sample_input, compiler_spec
        ).to_executorch()
        # file for subgraph 0
        self.assertTrue(os.path.isfile("forward_schematic.bin_sg_0.py"))
        os.remove("forward_schematic.bin_sg_0.py")
        self.verify_output(
            module=module, sample_inputs=sample_input, executorch_prog=edge_prog_mgr
        )

    def test_qnn_backend_multi_graphs(self):
        if self.enable_x86_64:
            self.skipTest("weight sharing is not supported on host machine")

        seq_conv = Conv2dSequential()  # noqa: F405
        # weight sharing
        modules = [seq_conv, seq_conv.second]
        sample_inputs = [(torch.randn([1, 1, 3, 3]),), (torch.randn([1, 3, 3, 3]),)]
        graph_names = ["seq_conv", "single_conv"]
        backend_options = generate_htp_compiler_spec(
            use_fp16=False,
            use_weight_sharing=True,
        )
        compiler_specs = [
            generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
            )
        ] * len(graph_names)
        modules_dict = {}
        sample_inputs_dict = {}
        compiler_specs_dict = {}
        for i, graph_name in enumerate(graph_names):
            module_exported = torch.export.export(modules[i], sample_inputs[i]).module()
            module_prepared = prepare_pt2e(
                module_exported,
                make_quantizer(
                    backend=get_backend_type(self.backend), soc_model=self.soc_model
                ),
            )
            module_prepared(*sample_inputs[i])
            modules_dict[graph_name] = convert_pt2e(module_prepared)
            sample_inputs_dict[graph_name] = sample_inputs[i]
            compiler_specs_dict[graph_name] = compiler_specs[i]
        delegated_program = to_edge_transform_and_lower_to_qnn(
            modules_dict, sample_inputs_dict, compiler_specs_dict
        )

        executorch_prog = delegated_program.to_executorch()
        for index, module in enumerate(modules):
            self.verify_output(
                module=module,
                sample_inputs=sample_inputs[index],
                executorch_prog=executorch_prog,
                method_index=index,
            )

    def test_qnn_backend_dump_qnn_graph_multi_method(self):
        if self.enable_x86_64:
            self.skipTest("weight sharing is not supported on host machine")

        seq_conv = Conv2dSequential()  # noqa: F405
        # weight sharing
        modules = [seq_conv, seq_conv.second]
        sample_inputs = [(torch.randn([1, 1, 3, 3]),), (torch.randn([1, 3, 3, 3]),)]
        graph_names = ["seq_conv", "single_conv"]
        backend_options = generate_htp_compiler_spec(
            use_fp16=False,
            use_weight_sharing=True,
        )
        with tempfile.TemporaryDirectory() as dump_dir:
            compiler_specs = [
                generate_qnn_executorch_compiler_spec(
                    soc_model=self.chipset_table[TestQNN.soc_model],
                    backend_options=backend_options,
                    dump_qnn_graph_path=dump_dir,
                )
            ] * len(graph_names)
            modules_dict = {}
            sample_inputs_dict = {}
            compiler_specs_dict = {}
            for i, graph_name in enumerate(graph_names):
                module_exported = torch.export.export(
                    modules[i], sample_inputs[i]
                ).module()
                module_prepared = prepare_pt2e(
                    module_exported,
                    make_quantizer(
                        backend=get_backend_type(self.backend), soc_model=self.soc_model
                    ),
                )
                module_prepared(*sample_inputs[i])
                modules_dict[graph_name] = convert_pt2e(module_prepared)
                sample_inputs_dict[graph_name] = sample_inputs[i]
                compiler_specs_dict[graph_name] = compiler_specs[i]
            delegated_program = to_edge_transform_and_lower_to_qnn(
                modules_dict, sample_inputs_dict, compiler_specs_dict
            )
            delegated_program.to_executorch()
            for graph_name in graph_names:
                validate_dlc(f"{dump_dir}/{graph_name}_0.dlc")

    def test_qnn_backend_profile_op(self):
        TestQNN.profile_level = 2
        backend_options = generate_htp_compiler_spec(use_fp16=False)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            profile_level=2,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            expected_profile_events=32 if self.enable_x86_64 else 35,
        )
        TestQNN.profile_level = 0

    def test_qnn_backend_runtime_option_heap_profile(self):
        if self.enable_x86_64:
            self.skipTest("heap profiling is not supported on host machine")
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module1 = self.get_qdq_module(module, sample_input)

        backend_options = generate_htp_compiler_spec(
            use_fp16=False,
            use_multi_contexts=True,
        )

        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            profile_level=2,  # if 0 for closing heap profiling
        )

        htp_pass_manager_cls = get_qnn_pass_manager_cls(
            QnnExecuTorchBackendType.kHtpBackend
        )
        pass_jobs = htp_pass_manager_cls.get_capture_program_passes()
        split_graph_pass, setting = self.split_graph(4)
        pass_jobs[split_graph_pass] = setting
        dep_table = htp_pass_manager_cls.get_passes_dependency_for_capture_program()
        dep_table[split_graph_pass] = [FoldQDQ]

        edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
            module=module1,
            inputs=sample_input,
            compiler_specs=compiler_specs,
            dep_table=dep_table,
            passes_job=pass_jobs,
        )
        exec_prog = edge_prog_mgr.to_executorch()
        self.verify_output(
            module1,
            sample_input,
            exec_prog,
            save_heap_result=True,
        )

    def test_qnn_backend_runtime_option_htp_performance(self):
        backend_options = generate_htp_compiler_spec(use_fp16=False)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)

        def output_callback(log_msg, is_burst):
            msg = log_msg
            # Refer to HtpDevice.cpp for the following values
            min_voltage = (
                "coreVoltageCornerMin 160" if is_burst else "coreVoltageCornerMin 80"
            )
            self.assertTrue(min_voltage in msg, f"Expecting '{min_voltage} ' in log")

        burst_runtime_commands = (
            " --htp_performance_mode 2 --log_level 4"  # kHtpBurst, kLogLevelVerbose
        )
        self.lower_module_and_test_output(
            module,
            sample_input,
            extra_cmds=burst_runtime_commands,
            output_callback=partial(output_callback, is_burst=True),
            save_inference_speed=True,
        )
        burst_speed = 1000 / self.inference_speed  # num inference per second

        power_saver_runtime_commands = " --htp_performance_mode 6 --log_level 4"  # kHtpHighPowerSaver, kLogLevelVerbose
        self.lower_module_and_test_output(
            module,
            sample_input,
            extra_cmds=power_saver_runtime_commands,
            output_callback=partial(output_callback, is_burst=False),
            save_inference_speed=True,
        )
        power_saver_speed = 1000 / self.inference_speed  # num inference per second

        # Only need to ensure device burst is faster than high power saver
        if not self.enable_x86_64:
            self.assertGreater(
                burst_speed,
                power_saver_speed,
                f"Burst mode should be faster than high power saver mode, Burst: {burst_speed} inference / second, High Power Saver: {power_saver_speed} inference /second.",
            )

    def test_qnn_backend_runtime_option_log(self):
        backend_options = generate_htp_compiler_spec(use_fp16=False)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        runtime_commands = " --log_level 4"  # kLogLevelVerbose

        def output_callback(log_msg):
            msg = log_msg
            # Check log prefix, different QNN version will have slightly different message format.
            self.assertTrue(
                any(
                    sub in msg
                    for sub in [
                        "[Qnn ExecuTorch]: QnnDsp <V>",
                        "[Qnn ExecuTorch]:  <V>",
                    ]
                ),
                "Expecting Verbose message in log",
            )

        self.lower_module_and_test_output(
            module,
            sample_input,
            extra_cmds=runtime_commands,
            output_callback=output_callback,
        )

    def test_qnn_backend_runtime_option_profile(self):
        TestQNN.profile_level = 2
        backend_options = generate_htp_compiler_spec(use_fp16=False)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            profile_level=0,  # Turn on using runtime command
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        runtime_commands = " --profile_level 2"  # kProfileDetailed
        # With same model, expected_profile events for this UT should match test_qnn_backend_profile_op
        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            expected_profile_events=32 if self.enable_x86_64 else 35,
            extra_cmds=runtime_commands,
        )
        TestQNN.profile_level = 0

    def test_qnn_backend_shared_buffer(self):
        if self.enable_x86_64:
            self.skipTest("shared buffer is not supported on host machine")
        TestQNN.shared_buffer = True
        backend_options = generate_htp_compiler_spec(
            use_fp16=False,
        )
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            shared_buffer=True,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)

        def output_callback(log_msg):
            self.assertIn("Shared buffer initialized via libcdsprpc", log_msg)

        self.lower_module_and_test_output(
            module,
            sample_input,
            expected_partitions=1,
            output_callback=output_callback,
        )

    def test_qnn_backend_online_prepare(self):
        if self.enable_x86_64:
            self.skipTest("TODO: add online_prepare support on host platform")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kLpaiBackend:
            self.skipTest("LPAI does not support online_prepare.")

        backend_options = generate_htp_compiler_spec(use_fp16=False)
        TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=self.chipset_table[TestQNN.soc_model],
            backend_options=backend_options,
            online_prepare=True,
        )
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        self.lower_module_and_test_output(module, sample_input)

    def test_qnn_backend_dump_qnn_graph(self):
        match get_backend_type(self.backend):
            case QnnExecuTorchBackendType.kHtpBackend:
                backend_options = generate_htp_compiler_spec(use_fp16=False)
            case QnnExecuTorchBackendType.kLpaiBackend:
                backend_options = generate_lpai_compiler_spec(
                    target_env=self.get_lpai_target_env()
                )
            case _:
                raise ValueError("Backend is not implemented yet")
        with tempfile.TemporaryDirectory() as dump_dir:
            TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
                dump_qnn_graph_path=dump_dir,
            )
            module = SimpleModel()  # noqa: F405
            sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
            module = self.get_qdq_module(module, sample_input)
            self.lower_module_and_test_output(module, sample_input)
            validate_dlc(f"{dump_dir}/forward_0.dlc")

    def test_qnn_backend_dump_qnn_graph_multi_partition(self):
        backend_options = generate_htp_compiler_spec(use_fp16=False)
        with tempfile.TemporaryDirectory() as dump_dir:
            TestQNN.compiler_specs = generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
                dump_qnn_graph_path=dump_dir,
            )
            module = SimpleModel()  # noqa: F405
            sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
            module = self.get_qdq_module(module, sample_input)
            self.lower_module_and_test_output(
                module,
                sample_input,
                expected_partitions=2,
                skip_node_id_set={"aten_convolution_default_1"},
            )
            validate_dlc(f"{dump_dir}/forward_0.dlc")
            validate_dlc(f"{dump_dir}/forward_1.dlc")

    @unittest.expectedFailure
    def test_qnn_backend_context_direct(self):
        # TODO: Fix QNN tools pairs with np 2.x
        with tempfile.TemporaryDirectory() as tmp_dir:
            module = ContextBinaryExample()  # noqa: F405
            generate_context_binary(
                module=module,
                inputs=module.example_inputs(),
                quantized=True,
                artifact_dir=tmp_dir,
            )
            ctx_path = f"{tmp_dir}/model_ctx.bin"
            bundle_program = from_context_binary(ctx_path, "ctx_loader")
            self.verify_output(
                module,
                tuple(
                    torch.randn(size=v.shape, dtype=v.dtype)
                    for v in bundle_program["inputs"].values()
                ),
                bundle_program["edge_program_manager"].to_executorch(),
            )

    def test_qnn_backend_context_extraction(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        compiler_specs = [
            self.compiler_specs,
        ]
        validators = [validate_context_binary]

        for compiler_spec, validate in zip(compiler_specs, validators):
            edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                module, sample_input, compiler_spec
            )
            lowered_module = edge_prog_mgr.exported_program().graph_module._modules[
                "lowered_module_0"
            ]
            binary = PyQnnManagerAdaptor.StripProtocol(lowered_module.processed_bytes)
            validate(binary)

    def test_qnn_backend_dump_context_from_pte(self):
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        compiler_specs = [
            self.compiler_specs,
        ]
        validators = [validate_context_binary]

        for compiler_spec, validate in zip(compiler_specs, validators):
            edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                module, sample_input, compiler_spec
            ).to_executorch()

            with tempfile.TemporaryDirectory() as tmp_dir:
                pte_path = f"{tmp_dir}/model.pte"
                with open(pte_path, "wb") as f:
                    edge_prog_mgr.write_to_file(f)

                dump_context_from_pte(pte_path)
                binary_name = f"{tmp_dir}/forward_0.bin"
                self.assertTrue(os.path.isfile(binary_name))
                with open(binary_name, "rb") as f:
                    stripped_binary = f.read()
                    validate(stripped_binary)

    def test_qnn_backend_draw_graph(self):
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kLpaiBackend:
            self.skipTest("Golden is specific to HTP, skip this test for LPAI.")
        golden_data = """digraph test {
            rankdir=TB
            "aten_add_tensor@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_add_tensor@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "output_quantized_decomposed_dequantize_per_tensor_default@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightgreen">name: output_quantized_decomposed_dequantize_per_tensor_default@0</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_READ</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">dims: [1, 32, 28, 28]</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_convolution_default@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_convolution_default@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_relu_default@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_relu_default@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "input_0_x@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightgreen">name: input_0_x@0</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">data_type: Qnn_DataType_t.QNN_DATATYPE_FLOAT_32</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_WRITE</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">dims: [1, 32, 28, 28]</TD></TR>
                        <TR><TD BGCOLOR="lightgreen">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "quantized_decomposed_quantize_per_tensor_default@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: quantized_decomposed_quantize_per_tensor_default@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 32, 28, 28]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_permute_copy_default@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_permute_copy_default@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_permute_copy_default_1@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_permute_copy_default_1@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 32, 28, 28]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "b__frozen_param0@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightpink">name: b__frozen_param0@0</TD></TR>
                        <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_8</TD></TR>
                        <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                        <TR><TD BGCOLOR="lightpink">dims: [3, 3, 32, 32]</TD></TR>
                        <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "b__frozen_param1@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightpink">name: b__frozen_param1@0</TD></TR>
                        <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_32</TD></TR>
                        <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                        <TR><TD BGCOLOR="lightpink">dims: [32]</TD></TR>
                        <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_convolution_default_1@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_convolution_default_1@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_relu_default_1@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="white">name: aten_relu_default_1@0</TD></TR>
                        <TR><TD BGCOLOR="white">data_type: Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8</TD></TR>
                        <TR><TD BGCOLOR="white">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE</TD></TR>
                        <TR><TD BGCOLOR="white">dims: [1, 28, 28, 32]</TD></TR>
                        <TR><TD BGCOLOR="white">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "b__frozen_param2@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightpink">name: b__frozen_param2@0</TD></TR>
                        <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_8</TD></TR>
                        <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                        <TR><TD BGCOLOR="lightpink">dims: [3, 3, 32, 32]</TD></TR>
                        <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "b__frozen_param3@0" [label=<
                        <TABLE BORDER="0" CELLBORDER="1" CELLSPACING="0" CELLPADDING="4">
                        <TR><TD BGCOLOR="lightpink">name: b__frozen_param3@0</TD></TR>
                        <TR><TD BGCOLOR="lightpink">data_type: Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_32</TD></TR>
                        <TR><TD BGCOLOR="lightpink">tensor_type: Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC</TD></TR>
                        <TR><TD BGCOLOR="lightpink">dims: [32]</TD></TR>
                        <TR><TD BGCOLOR="lightpink">quantization_encoding: Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET</TD></TR>
                    </TABLE>> color=black fillcolor=transparent shape=box style=rounded]
            "aten_relu_default@0" -> "aten_add_tensor@0"
            "aten_convolution_default@0" -> "aten_relu_default@0"
            "aten_permute_copy_default@0" -> "aten_convolution_default@0"
            "quantized_decomposed_quantize_per_tensor_default@0" -> "aten_permute_copy_default@0"
            "input_0_x@0" -> "quantized_decomposed_quantize_per_tensor_default@0"
            "b__frozen_param0@0" -> "aten_convolution_default@0"
            "b__frozen_param1@0" -> "aten_convolution_default@0"
            "aten_relu_default_1@0" -> "aten_add_tensor@0"
            "aten_convolution_default_1@0" -> "aten_relu_default_1@0"
            "aten_permute_copy_default@0" -> "aten_convolution_default_1@0"
            "b__frozen_param2@0" -> "aten_convolution_default_1@0"
            "b__frozen_param3@0" -> "aten_convolution_default_1@0"
            "aten_add_tensor@0" -> "aten_permute_copy_default_1@0"
            "aten_permute_copy_default_1@0" -> "output_quantized_decomposed_dequantize_per_tensor_default@0"
        }
        """
        module = DrawGraphModel()  # noqa: F405
        sample_input = (torch.randn(1, 32, 28, 28),)
        module = self.get_qdq_module(module, sample_input)
        # TODO: Figure out how to get the original graph module with to_edge_transform_and_lowering_to_qnn
        delegated_program = capture_program(module, sample_input)

        """
        This piece of code simulates the behavior of the final preprocessing step to obtain the op wrapper list.
        In practice, users need to set a breakpoint in the preprocessing step and use the DrawGraph tool to visualize the graph.
        """
        edge_program = get_qnn_pass_manager_cls()().transform_for_preprocess_pipeline(
            delegated_program.exported_program
        )
        graph_module = edge_program.graph_module
        nodes_to_wrappers = defaultdict(dict)
        node_visitors = get_node_visitors(
            edge_program,
            enable_tensor_dump=False,
            backend_type=QnnExecuTorchBackendType.kHtpBackend,
        )

        py_op_wrapper_list = []
        for node in graph_module.graph.nodes:
            if node.op == "call_function":
                if node.target.__name__ in node_visitors:
                    py_op_wrapper = node_visitors[node.target.__name__].define_node(
                        node, nodes_to_wrappers
                    )
                    if py_op_wrapper is not None:
                        if isinstance(py_op_wrapper, List):
                            py_op_wrapper_list.extend(py_op_wrapper)
                        else:
                            py_op_wrapper_list.append(py_op_wrapper)
                elif node.op in [
                    "get_attr",
                    "placeholder",
                    "output",
                ]:
                    continue
        # random py_op_wrapper_list to check it's correctness
        random.shuffle(py_op_wrapper_list)
        with tempfile.TemporaryDirectory() as tmp_dir:
            DrawGraph("test", tmp_dir, py_op_wrapper_list, dot_string=True)
            test_file = os.path.join(tmp_dir, "test.dot")
            with open(test_file, "r") as test:
                test_data = test.read()
            assert sorted(golden_data.split()) == sorted(
                test_data.split()
            ), "Generated .dot file does not match the golden file."

    def test_qnn_backend_generate_optrace(self):
        if self.enable_x86_64:
            self.skipTest(
                "Optrace requires on-device execution; not supported on x86_64 host."
            )
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kLpaiBackend:
            self.skipTest("LPAI does not support optrace generation.")
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        backend_options = generate_htp_compiler_spec(use_fp16=True)

        # Two compiler specs exercise both prepare modes:
        #   - online-prepare: profile_level is set by the QNN CLI at host-side
        #     context-binary-generation time, so no profile_level here.
        #   - offline-prepare: profile_level=3 is REQUIRED at AoT so the .pte's
        #     embedded context binary carries optrace instrumentation and schematic.bin.
        compiler_specs = [
            generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
                online_prepare=True,
            ),
            generate_qnn_executorch_compiler_spec(
                soc_model=self.chipset_table[TestQNN.soc_model],
                backend_options=backend_options,
                profile_level=3,
            ),
        ]

        for compiler_spec in compiler_specs:
            edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                module, sample_input, compiler_spec
            ).to_executorch()
            with tempfile.TemporaryDirectory() as tmp_dir:
                pte_path = f"{tmp_dir}/model.pte"
                with open(pte_path, "wb") as f:
                    edge_prog_mgr.write_to_file(f)

                device = self.get_device_tool(pte_path)
                artifacts = generate_htp_profile_result(
                    artifact_dir=tmp_dir,
                    soc_id=self.chipset_table[self.soc_model],
                    pte_path=pte_path,
                    inputs=[sample_input],
                    device=device,
                )
                for a in artifacts:
                    with open(a.chrometrace_json, "r") as f:
                        chrometrace = json.load(f)
                    for row in chrometrace["traceEvents"]:
                        self.assertIn("pid", row)
                    self.assertIsNotNone(
                        a.qhas_json,
                        "optrace mode should produce a valid QHAS JSON ",
                    )
                    with open(a.qhas_json, "r") as f:
                        self.assertIn("data", json.load(f))

    @unittest.skipIf(
        is_qnn_sdk_version_less_than(_MIN_SDK_FOR_HEXTIMATE),
        f"Hextimate requires QNN SDK >= {_MIN_SDK_FOR_HEXTIMATE}.",
    )
    def test_qnn_backend_generate_hextimate(self):
        if not self.enable_x86_64:
            self.skipTest(
                "Hextimate is host-side (compile-time); requires --enable_x86_64."
            )
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kLpaiBackend:
            self.skipTest("LPAI does not support hextimate generation.")
        hextimate_soc = _HEXTIMATE_SUPPORTED_SOCS[0]
        module = SimpleModel()  # noqa: F405
        sample_input = (torch.ones(1, 32, 28, 28), torch.ones(1, 32, 28, 28))
        module = self.get_qdq_module(module, sample_input)
        backend_options = generate_htp_compiler_spec(use_fp16=True)

        # Hextimate hard-requires online prepare (.dlc). No profile_level
        # required — hextimate profiling is attached by the QNN CLI at
        # context-binary-generation time.
        compiler_spec = generate_qnn_executorch_compiler_spec(
            soc_model=hextimate_soc,
            backend_options=backend_options,
            online_prepare=True,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                module, sample_input, compiler_spec
            ).to_executorch()
            pte_path = f"{tmp_dir}/model.pte"
            with open(pte_path, "wb") as f:
                edge_prog_mgr.write_to_file(f)

            artifacts = estimate_htp_profile_result(
                artifact_dir=tmp_dir,
                soc_id=hextimate_soc,
                pte_path=pte_path,
            )
            for a in artifacts:
                with open(a.chrometrace_json, "r") as f:
                    chrometrace = json.load(f)
                for row in chrometrace["traceEvents"]:
                    self.assertIn("pid", row)
                # QHAS JSON is truncated by an upstream SDK bug (division by
                # zero on time_us=0). We surface this by setting qhas_json to
                # None; the HTML report and chrometrace remain usable.
                self.assertIsNone(
                    a.qhas_json,
                    "hextimate QHAS JSON is expected to be truncated by the "
                    "SDK bug; QnnTool should have detected it and returned "
                    "qhas_json=None.",
                )
                self.assertTrue(os.path.isfile(a.qhas_html))

    def test_qnn_backend_seq_mse(self):
        from executorch.backends.qualcomm._passes.seq_mse import SeqMSE

        o_ch, i_ch, kernel, padding = 32, 512, (1, 1), 0
        module = Conv2dSingle(  # noqa: F405
            in_channel=i_ch,
            out_channel=o_ch,
            kernel_size=kernel,
            padding=padding,
        )
        sample_input = (torch.randn(1, i_ch, 1, o_ch),)
        # per-channel / per-block
        quantizers = [
            make_quantizer(
                backend=get_backend_type(self.backend), soc_model=self.soc_model
            ),
            make_quantizer(
                backend=get_backend_type(self.backend),
                soc_model=self.soc_model,
                quant_dtype=QuantDtype.use_16a4w_block,
            ),
        ]
        quantizers[-1].set_block_size_map({"conv2d": (1, 32, 1, 1)})

        for i, quantizer in enumerate(quantizers):
            with self.subTest(i=i):
                ep = torch.export.export(module, sample_input).module()
                prepared = prepare_pt2e(ep, quantizer)
                with SeqMSE(prepared, 100):
                    prepared(*sample_input)
                converted = convert_pt2e(prepared)
                self.lower_module_and_test_output(converted, sample_input)


class StaticLLMTest(unittest.TestCase):
    def test_lfm3_rejects_unsupported_modes_before_export(self):
        from executorch.examples.qualcomm.oss_scripts.llama.decoder_constants import (
            LFM3_DECODER_MODELS,
            validate_lfm3_mode,
        )

        for model in LFM3_DECODER_MODELS:
            with self.subTest(model=model):
                for mode in ("kv", "hybrid"):
                    self.assertIsNone(validate_lfm3_mode(model, mode, None))
                with self.assertRaisesRegex(ValueError, "lookahead"):
                    validate_lfm3_mode(model, "lookahead", None)
                with self.assertRaisesRegex(ValueError, "attention sink"):
                    validate_lfm3_mode(model, "kv", "4,32")
        self.assertIsNone(
            validate_lfm3_mode("llama3_2-1b_instruct", "lookahead", "4,32")
        )

    def test_conv_state_tagging_uses_io_position(self):
        from executorch.examples.qualcomm.oss_scripts.llama.wrappers.llm_wrappers import (
            TextDecoder,
        )

        graph = torch.fx.Graph()
        graph.placeholder("p_lifted_weight")
        inputs = [
            graph.placeholder(name)
            for name in (
                "tokens",
                "mask",
                "window_mask",
                "input_pos",
                "args_0",
                "args_1",
                "args_2",
                "args_3",
                "args_4",
            )
        ]
        outputs = [
            graph.call_function(torch.ops.aten.neg.default, (inputs[0],))
            for _ in range(8)
        ]
        # Same-shaped hidden/extra outputs and a same-shaped non-state input
        # must not acquire the recurrent-state encoding.
        for node in inputs + outputs:
            node.meta["val"] = torch.zeros(1, 4, 32)
        graph.output(tuple(outputs))
        decoder = TextDecoder.__new__(TextDecoder)
        decoder.meta = {
            "get_n_self_layers": 2,
            "get_n_conv_layers": 1,
            "get_max_batch_size": 1,
            "get_ar_len": 4,
            "get_max_context_len": 20,
            "get_head_dim": 8,
        }
        decoder.control_args = Namespace(decoder_model="lfm3-1_7b")
        decoder.io_shape = {(1, 4, 50)}
        decoder.kv_cache_shape = {(8, 20), (20, 8), (8, 4), (4, 8)}
        types = {"io_type": torch.uint16, "kv_type": torch.uint8}
        self.assertEqual(decoder._tag_conv_state_ios(inputs[8], types), torch.uint16)
        self.assertIsNone(decoder._tag_conv_state_ios(inputs[4], types))
        self.assertEqual(decoder._tag_conv_state_ios(outputs[5], types), torch.uint16)
        self.assertIsNone(decoder._tag_conv_state_ios(outputs[6], types))
        self.assertEqual(decoder._tag_ios(outputs[5], types), torch.uint16)
        self.assertIsNone(decoder._tag_ios(outputs[6], types))
        self.assertIsNone(decoder._tag_ios(inputs[4], types))
        decoder.meta["get_output_hidden"] = 1
        self.assertIsNone(decoder._tag_conv_state_ios(outputs[1], types))
        self.assertEqual(decoder._tag_conv_state_ios(outputs[6], types), torch.uint16)
        self.assertIsNone(decoder._tag_conv_state_ios(outputs[7], types))
        output = next(n for n in graph.nodes if n.op == "output")
        with graph.inserting_before(output):
            selected = graph.call_function(operator.getitem, (outputs[6], 0))
        output.args = (tuple(outputs[:6]) + (selected, outputs[7]),)
        self.assertEqual(decoder._tag_conv_state_ios(outputs[6], types), torch.uint16)

    def test_static_llm_conv_state(self):
        TestExampleLLMScript.test_static_llm_conv_state(self)

    def test_static_llm_lfm3_checkpoint(self):
        TestExampleLLMScript.test_static_llm_lfm3_checkpoint(self)

    def test_static_llm_hf_lfm3_parity(self):
        TestExampleLLMScript.test_static_llm_hf_lfm3_parity(self)


class TestExampleLLMScript(TestQNN):

    @dataclass(frozen=True)
    class LlmSpecs:
        SM8650: float
        SM8750: float
        pte_size: float
        wikitext_ppl: float
        hellaswag_acc_norm: float
        sqnr: float

    # TODO: refactor to support different backends
    def setUp(self):
        # TODO: add SQNR for all models
        self.llm_specs = {
            "gemma-2b": TestExampleLLMScript.LlmSpecs(
                SM8650=32,
                SM8750=36,
                pte_size=2_700_000_000,  # 2.7 GB
                wikitext_ppl=17,
                hellaswag_acc_norm=None,
                sqnr=27,
            ),
            "gemma2-2b": TestExampleLLMScript.LlmSpecs(
                SM8650=32,
                SM8750=36,
                pte_size=2_860_000_000,  # 2.86 GB
                wikitext_ppl=14,
                hellaswag_acc_norm=None,
                sqnr=27,
            ),
            "gemma3-1b": TestExampleLLMScript.LlmSpecs(
                SM8650=70,
                SM8750=100,
                pte_size=1_200_000_000,  # 1.2 GB
                wikitext_ppl=23,
                hellaswag_acc_norm=None,
                sqnr=10,
            ),
            "gemma4-e2b": TestExampleLLMScript.LlmSpecs(
                SM8650=20,
                SM8750=30,
                pte_size=4_500_000_000,  # 4.5 GB
                wikitext_ppl=120,
                hellaswag_acc_norm=None,
                sqnr=10,
            ),
            "glm-1_5b": TestExampleLLMScript.LlmSpecs(
                SM8650=42,
                SM8750=52,
                pte_size=1_100_000_000,  # 1.1 GB
                wikitext_ppl=21,
                hellaswag_acc_norm=None,
                sqnr=14,
            ),
            "granite_3_3-2b_instruct": TestExampleLLMScript.LlmSpecs(
                SM8650=20,
                SM8750=22,
                pte_size=1_600_000_000,  # 1.6 GB
                wikitext_ppl=None,
                hellaswag_acc_norm=0.2,
                sqnr=None,
            ),
            "phi_4_mini": TestExampleLLMScript.LlmSpecs(
                SM8650=14,
                SM8750=19,
                pte_size=4_000_000_000,  # 4GB
                wikitext_ppl=14,
                hellaswag_acc_norm=None,
                sqnr=20,
            ),
            "lfm3-1_7b": TestExampleLLMScript.LlmSpecs(
                SM8650=33,
                SM8750=38,
                pte_size=1_700_000_000,  # 1.7 GB
                wikitext_ppl=15,
                hellaswag_acc_norm=None,
                sqnr=10,
            ),
            "llama3_2-1b_instruct": TestExampleLLMScript.LlmSpecs(
                SM8650=37,
                SM8750=45,
                pte_size=1_500_000_000,  # 1.5 GB
                wikitext_ppl=18,
                hellaswag_acc_norm=None,
                sqnr=15,
            ),
            "llama3_2-3b_instruct": TestExampleLLMScript.LlmSpecs(
                SM8650=21,
                SM8750=26,
                pte_size=2_800_000_000,  # 2.8 GB
                wikitext_ppl=11,
                hellaswag_acc_norm=None,
                sqnr=14,
            ),
            "qwen2_5-0_5b": TestExampleLLMScript.LlmSpecs(
                SM8650=115,
                SM8750=155,
                pte_size=600_000_000,  # 600 MB
                wikitext_ppl=15,
                hellaswag_acc_norm=None,
                sqnr=8,
            ),
            "qwen2_5-1_5b": TestExampleLLMScript.LlmSpecs(
                SM8650=38,
                SM8750=47,
                pte_size=1_500_000_000,  # 1.5 GB
                wikitext_ppl=10,
                hellaswag_acc_norm=None,
                sqnr=10,
            ),
            "qwen3-0_6b": TestExampleLLMScript.LlmSpecs(
                SM8650=47,
                SM8750=68,
                pte_size=700_000_000,  # 700 MB
                wikitext_ppl=21,
                hellaswag_acc_norm=None,
                sqnr=7,
            ),
            "qwen3-1_7b": TestExampleLLMScript.LlmSpecs(
                SM8650=28,
                SM8750=34,
                pte_size=1_800_000_000,  # 1.8 GB
                wikitext_ppl=15,
                hellaswag_acc_norm=None,
                sqnr=12,
            ),
            "smollm2_135m": TestExampleLLMScript.LlmSpecs(
                SM8650=214,
                SM8750=260,
                pte_size=210_000_000,  # 210 MB
                wikitext_ppl=23,
                hellaswag_acc_norm=None,
                sqnr=19,
            ),
            "smollm3-3b": TestExampleLLMScript.LlmSpecs(
                SM8650=23,
                SM8750=28,
                pte_size=2_600_000_000,  # 2.6 GB
                wikitext_ppl=10,
                hellaswag_acc_norm=None,
                sqnr=6,
            ),
        }

    def test_static_llm_model(self):  # noqa: C901
        if not self.required_envs([self.model_name]):
            self.skipTest("missing required envs")
        assert (
            self.model_name in self.llm_specs
        ), f"Unable to find {self.model_name} under model_specs."

        is_llama_model = self.model_name in {
            "llama3_2-1b_instruct",
            "llama3_2-3b_instruct",
        }
        if is_llama_model:
            assert (
                self.llama_artifacts is not None
            ), "Please provide path to llama artifacts"

        prompt = (
            "I would like to learn python, could you teach me with a simple example?"
        )
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/llama/llama.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--prompt",
            f"{prompt}",
            "--temperature",
            "0",
            "--decoder_model",
            self.model_name,
            "--model_mode",
            "kv",
            "--max_seq_len",
            "1024",
            "--max_context_len",
            "1024",
        ]

        match self.static_llm_eval_method:
            case "wikitext_ppl":
                cmds.extend(
                    [
                        "--eval_methods",
                        "tasks_eval",
                        "--eval_tasks",
                        "wikitext",
                        "--eval_limit",
                        "1",
                        "--calib_tasks",
                        "wikitext",
                        "--calib_limit",
                        "1",
                    ]
                )
            case "hellaswag_acc_norm":
                cmds.extend(
                    [
                        "--eval_methods",
                        "tasks_eval",
                        "--eval_tasks",
                        "hellaswag",
                        "--eval_limit",
                        "10",
                        "--calib_tasks",
                        "hellaswag",
                        "--calib_limit",
                        "10",
                    ]
                )
            case "sqnr":
                cmds.extend(
                    [
                        "--eval_tasks",
                        "wikitext",
                        "--eval_limit",
                        "1",
                        "--eval_methods",
                        "sqnr_eval",
                        "--calib_tasks",
                        "wikitext",
                        "--calib_limit",
                        "1",
                    ]
                )
            case _:
                logging.warning(
                    "No llm eval method chosen. Only generate model output."
                )
                cmds.extend(
                    [
                        "--calib_tasks",
                        "wikitext",
                        "--calib_limit",
                        "1",
                    ]
                )

        if is_llama_model:
            cmds.extend(
                [
                    "--checkpoint",
                    f"{self.llama_artifacts}/consolidated.00.pth",
                    "--params",
                    f"{self.llama_artifacts}/params.json",
                    "--tokenizer_model",
                    f"{self.llama_artifacts}/tokenizer.model",
                ]
            )

        if self.model_name == "gemma4-e2b":
            cmds.extend(
                [
                    "--embedding-quantize",
                    "4,32",
                ]
            )

        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            logging.info(
                f"Model Name: {self.model_name}\nTarget Device: {self.soc_model}"
            )
            logging.info(f"Eval Result: {msg}")
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                llm_spec = self.llm_specs[self.model_name]
                pte_size = msg["pte_size"]
                self.assertLessEqual(pte_size, llm_spec.pte_size)
                if not self.compile_only:
                    if self.static_llm_eval_method:
                        # Use "is not None" in case any eval_score is 0.
                        assert (
                            getattr(llm_spec, self.static_llm_eval_method) is not None
                        ), f"{self.model_name} currently does not support {self.static_llm_eval_method}. Please choose other methods."
                        match self.static_llm_eval_method:
                            case "wikitext_ppl":
                                ppl = msg["wiki_ppl"]
                                self.assertLessEqual(ppl, llm_spec.wikitext_ppl)
                            case "hellaswag_acc_norm":
                                acc_norm = msg["acc_norm"]
                                self.assertGreaterEqual(
                                    acc_norm, llm_spec.hellaswag_acc_norm
                                )
                            case "sqnr":
                                sqnr = msg["sqnr"]
                                self.assertGreaterEqual(sqnr, llm_spec.sqnr)

                    if not self.enable_x86_64 and hasattr(llm_spec, self.soc_model):
                        device_inference_speed = msg["inference_speed"]
                        expected_inference_speed = getattr(llm_spec, self.soc_model)
                        self.assertGreaterEqual(
                            device_inference_speed, expected_inference_speed
                        )

    def test_static_llm_conv_state(self):  # noqa: C901
        # Chunked prefill + decode, with the conv state shifted the way the runner's
        # ConvStateManager does it, must match one forward over the whole sequence.
        # The initial state is garbage: rows before position 0 are masked in-graph.
        from executorch.backends.qualcomm.quantizer.custom_annotation import (
            annotate_conv_state,
        )
        from executorch.backends.qualcomm.utils.utils import convert_linear_to_conv2d
        from executorch.examples.models.llama.model_args import ModelArgs
        from executorch.examples.qualcomm.oss_scripts.llama.model.static_llama import (
            ShortConvHybridLlamaModel,
        )
        from executorch.examples.qualcomm.oss_scripts.llama.static_llm_quant_recipe import (
            Lfm3QuantRecipe,
        )

        ctx, window, kv_heads, head_dim, dim = 32, 8, 2, 16, 64
        layer_types = ["conv", "full_attention", "conv", "sliding_attention"]

        def model(ar_len, use_kv_cache=True):
            args = ModelArgs(
                dim=dim,
                hidden_dim=128,
                n_heads=4,
                n_kv_heads=kv_heads,
                head_dim=head_dim,
                n_layers=len(layer_types),
                vocab_size=97,
                use_hf_rope=True,
                use_qk_norm=True,
                qk_norm_before_rope=True,
                headwise_attn_output_gate=True,
                post_attention_norm=True,
                post_ffn_norm=True,
                conv_L_cache=7,
                sliding_window=window,
                layer_types=layer_types,
                rope_parameters={
                    "full_attention": {
                        "rope_theta": 1000.0,
                        "partial_rotary_factor": 0.5,
                    },
                    "sliding_attention": {"rope_theta": 10000.0},
                },
                max_seq_len=ctx,
                max_context_len=ctx,
                use_kv_cache=use_kv_cache,
            )
            args.ar_len = ar_len
            torch.manual_seed(0)
            return ShortConvHybridLlamaModel(args, ar_len=ar_len).eval()

        def run(model, tokens, n_past, k, v, conv):
            ar, n_valid = model.ar_len, len(tokens)
            cache_len = ctx - ar
            q_pos = n_past + torch.arange(ar)
            k_pos = torch.cat([torch.arange(cache_len), q_pos])
            valid = torch.cat(
                [torch.arange(cache_len) < n_past, torch.ones(ar, dtype=torch.bool)]
            )
            causal = valid[None] & (k_pos[None] <= q_pos[:, None])
            sliding = causal & (q_pos[:, None] - k_pos[None] < window)
            toks = torch.zeros(1, ar, dtype=torch.int32)
            toks[0, :n_valid] = torch.tensor(tokens)
            with torch.no_grad():
                logits, k_out, v_conv = model(
                    toks,
                    torch.where(causal, 0.0, -255.0)[None, None],
                    torch.where(sliding, 0.0, -255.0)[None, None],
                    q_pos[None].int(),
                    *[c[..., :cache_len] for c in k],
                    *[c[:, :, :cache_len] for c in v],
                    *conv,
                )
            for i in range(len(k_out) if cache_len else 0):
                k[i][..., n_past : n_past + n_valid] = k_out[i][..., :n_valid]
                v[i][:, :, n_past : n_past + n_valid] = v_conv[i][:, :, :n_valid]
            for i, rows in enumerate(v_conv[len(k_out) :]):
                conv[i] = torch.cat([conv[i], rows[:, :n_valid]], dim=1)[
                    :, -model.conv_state_len :
                ]
            return logits[0, :n_valid]

        def state(model):
            k = [torch.zeros(1, kv_heads, head_dim, ctx - 1) for _ in range(2)]
            v = [torch.zeros(1, kv_heads, ctx - 1, head_dim) for _ in range(2)]
            conv = [torch.randn(1, model.conv_state_len, dim) * 100 for _ in range(2)]
            return k, v, conv

        with self.assertRaisesRegex(ValueError, "LFM3 requires KV caching"):
            model(8, use_kv_cache=False)

        tokens = torch.randint(3, 97, (20,)).tolist()
        one_shot = model(ctx)
        k, v, conv = state(one_shot)
        ref = run(one_shot, tokens, 0, k, v, conv)

        prefill, decode = model(8), model(1)
        k, v, conv = state(decode)
        out, n_past = [], 0
        for chunk in (tokens[:8], tokens[8:13]):
            out.append(run(prefill, chunk, n_past, k, v, conv))
            n_past += len(chunk)
        for t in tokens[13:]:
            out.append(run(decode, [t], n_past, k, v, conv))
            n_past += 1
        self.assertLess((torch.cat(out) - ref).abs().max().item(), 1e-3)

        # Only the conv-state concats share an encoding; KV concats keep theirs.
        k, v, conv = state(prefill)
        mask = torch.zeros(1, 1, 8, ctx)
        inputs = (
            torch.zeros(1, 8, dtype=torch.int32),
            mask,
            mask,
            torch.arange(8, dtype=torch.int32)[None],
            *[c[..., : ctx - 8] for c in k],
            *[c[:, :, : ctx - 8] for c in v],
            *conv,
        )
        gm = torch.export.export(prefill, inputs, strict=False).module()
        annotate_conv_state(gm)
        annotated = [
            n
            for n in gm.graph.nodes
            if n.target == torch.ops.aten.cat.default and Q_ANNOTATION_KEY in n.meta
        ]
        self.assertEqual(len(annotated), len(prefill.conv_layers))

        for node in annotated:
            node.args = (node.args[0],)
            node.kwargs = {"dim": -2}
        annotate_conv_state(gm)

        output = next(n for n in gm.graph.nodes if n.op == "output")
        for i, node in enumerate(annotated):
            rows = node.args[0][1]
            with gm.graph.inserting_before(output):
                cloned = gm.graph.call_function(torch.ops.aten.clone.default, (rows,))
            output.args = torch.fx.map_arg(
                output.args,
                lambda n, rows=rows, cloned=cloned: cloned if n is rows else n,
            )
            with self.assertRaisesRegex(
                RuntimeError,
                f"matched {len(annotated) - i - 1} of {len(annotated)}",
            ):
                annotate_conv_state(gm)

        for index in prefill.attention_layers:
            prefill.layers[index].attention.prepare_attention_conv()
        for layer in prefill.layers:
            layer.feed_forward.prepare_feedforward_conv()
        prefill = convert_linear_to_conv2d(prefill)
        gm = torch.export.export(prefill, inputs, strict=False).module()
        quantizer = make_quantizer()
        quantizer.set_recipe(Lfm3QuantRecipe().recipe)
        prepared = prepare_pt2e(gm, quantizer)
        prepared(*inputs)
        quantized = convert_pt2e(prepared)
        output = next(n for n in quantized.graph.nodes if n.op == "output")
        rows = torch.utils._pytree.tree_leaves(output.args[0])[
            -len(prefill.conv_layers) :
        ]
        states = [
            n
            for n in quantized.graph.nodes
            if n.op == "placeholder" and n.meta["val"].ndim == 3
        ]
        self.assertEqual(len(states), len(prefill.conv_layers))
        for state, row in zip(states, rows):
            state_quant = next(
                n
                for n in state.users
                if n.target
                == torch.ops.quantized_decomposed.quantize_per_tensor.default
            )
            self.assertEqual(
                row.target, torch.ops.quantized_decomposed.dequantize_per_tensor.default
            )
            self.assertEqual(state_quant.args[1:], row.args[1:])

    def test_static_llm_lfm3_checkpoint(self):
        from executorch.examples.models.lfm3.convert_weights import load_checkpoint
        from safetensors.torch import save_file

        tensors = {
            "model.embed_tokens.weight": torch.arange(12).float().reshape(3, 4),
            "model.layers.0.conv.in_proj.weight": torch.randn(12, 4),
            "model.embedding_norm.weight": torch.arange(4).float(),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file(tensors, str(root / "model.safetensors"))
            loaded = load_checkpoint(directory)
            self.assertEqual(loaded.keys(), tensors.keys())
            for key, value in tensors.items():
                torch.testing.assert_close(loaded[key], value, rtol=0, atol=0)

            filenames = [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ]
            first, *rest = tensors
            save_file({first: tensors[first]}, str(root / filenames[0]))
            save_file({key: tensors[key] for key in rest}, str(root / filenames[1]))
            weight_map = {first: filenames[0], **{key: filenames[1] for key in rest}}
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
            # A valid index takes precedence even when a single-file checkpoint exists.
            save_file({"wrong": torch.ones(1)}, str(root / "model.safetensors"))
            loaded = load_checkpoint(directory)
            self.assertEqual(loaded.keys(), tensors.keys())
            for key, value in tensors.items():
                torch.testing.assert_close(loaded[key], value, rtol=0, atol=0)

            invalid_indices = [
                "{",
                "[]",
                "{}",
                '{"weight_map": {}}',
                '{"weight_map": []}',
                '{"weight_map": {"": "a.safetensors"}}',
                '{"weight_map": {"x": null}}',
                '{"weight_map": {"x": 1}}',
                '{"weight_map": {"x": "a.safetensors", "x": "b.safetensors"}}',
            ]
            for contents in invalid_indices:
                with self.subTest(index=contents):
                    index.write_text(contents)
                    with self.assertRaises(ValueError):
                        load_checkpoint(directory)
            for filename in (
                "../a.safetensors",
                "/tmp/a.safetensors",
                "a/b.safetensors",
                "a\\b.safetensors",
                "C:\\a.safetensors",
                "a.bin",
                "",
            ):
                with self.subTest(filename=filename):
                    index.write_text(json.dumps({"weight_map": {first: filename}}))
                    with self.assertRaisesRegex(ValueError, "Invalid checkpoint shard"):
                        load_checkpoint(directory)

            index.write_text(json.dumps({"weight_map": {first: "missing.safetensors"}}))
            with self.assertRaises(FileNotFoundError):
                load_checkpoint(directory)
            for incorrect_map in (
                {**weight_map, "missing_tensor": filenames[0]},
                {first: filenames[1], **{key: filenames[0] for key in rest}},
                {first: filenames[0], rest[0]: filenames[1]},
            ):
                with self.subTest(weight_map=incorrect_map):
                    index.write_text(json.dumps({"weight_map": incorrect_map}))
                    with self.assertRaisesRegex(
                        ValueError, "disagrees with weight_map"
                    ):
                        load_checkpoint(directory)

            # A duplicate tensor in another real shard must not be silently overwritten.
            index.write_text(json.dumps({"weight_map": weight_map}))
            save_file(tensors, str(root / filenames[1]))
            with self.assertRaisesRegex(ValueError, "disagrees with weight_map"):
                load_checkpoint(directory)
            with tempfile.TemporaryDirectory() as outside:
                save_file({first: tensors[first]}, str(Path(outside) / "a.safetensors"))
                (root / "link.safetensors").symlink_to(Path(outside) / "a.safetensors")
                index.write_text(
                    json.dumps({"weight_map": {first: "link.safetensors"}})
                )
                with self.assertRaisesRegex(ValueError, "escapes input directory"):
                    load_checkpoint(directory)

            cache_repo = root / "models--test--tiny"
            snapshot = cache_repo / "snapshots" / ("a" * 40)
            blobs = cache_repo / "blobs"
            snapshot.mkdir(parents=True)
            blobs.mkdir()
            for number, filename in enumerate(filenames):
                blob = blobs / (str(number) * 64)
                shard = {
                    key: tensors[key] for key in tensors if weight_map[key] == filename
                }
                save_file(shard, str(blob))
                (snapshot / filename).symlink_to(Path("../../blobs") / blob.name)
            (snapshot / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )
            loaded = load_checkpoint(str(snapshot))
            self.assertEqual(loaded.keys(), tensors.keys())
            for key, value in tensors.items():
                torch.testing.assert_close(loaded[key], value, rtol=0, atol=0)

    def test_static_llm_hf_lfm3_parity(self):  # noqa: C901
        from executorch.examples.models.lfm3.convert_weights import (
            lfm_3_to_meta,
            load_checkpoint,
        )
        from executorch.examples.models.llama.model_args import ModelArgs
        from executorch.examples.qualcomm.oss_scripts.llama.model.static_llama import (
            ShortConvHybridLlamaModel,
        )

        try:
            from transformers import Lfm3Config, Lfm3ForCausalLM
        except ImportError:
            reference_dir = os.environ.get("LFM3_HF_REFERENCE_DIR")
            if not reference_dir:
                self.skipTest(
                    "transformers LFM3 unavailable; set LFM3_HF_REFERENCE_DIR to a local pinned HF snapshot"
                )
            try:
                from transformers.dynamic_module_utils import (
                    get_class_from_dynamic_module,
                )

                Lfm3Config = get_class_from_dynamic_module(
                    "configuration_lfm3.Lfm3Config",
                    reference_dir,
                    local_files_only=True,
                )
                Lfm3ForCausalLM = get_class_from_dynamic_module(
                    "modeling_lfm3.Lfm3ForCausalLM",
                    reference_dir,
                    local_files_only=True,
                )
            except ImportError as error:
                self.skipTest(f"transformers LFM3 unavailable: {error}")

        ctx, window, dim, head_dim, kv_heads = 32, 8, 32, 8, 2
        layer_types = ["conv", "full_attention", "conv", "sliding_attention"]
        hf_config = Lfm3Config(
            hidden_size=dim,
            intermediate_size=64,
            num_hidden_layers=len(layer_types),
            num_attention_heads=4,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            vocab_size=97,
            max_position_embeddings=ctx,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            conv_L_cache=7,
            conv_bias=False,
            sliding_window=window,
            use_sandwich_norm=True,
            tie_word_embeddings=True,
            layer_types=layer_types,
            rope_parameters={
                "full_attention": {
                    "rope_type": "default",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5,
                },
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            },
        )
        hf_config._attn_implementation = "eager"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            hf = Lfm3ForCausalLM(hf_config).float().eval()
            with torch.no_grad():
                # Non-uniform Q/K norm weights expose a missing RoPE permutation.
                for parameter in hf.parameters():
                    if parameter.ndim == 1:
                        parameter.uniform_(0.5, 1.5)
                    else:
                        parameter.normal_(mean=0.0, std=0.1)
            tokens = torch.randint(3, hf_config.vocab_size, (1, 20))

        shared_rope = {
            name: dict(rope) for name, rope in hf_config.rope_parameters.items()
        }
        full_rope = shared_rope["full_attention"]
        full_rope["rope_theta"] **= full_rope["partial_rotary_factor"]
        args = ModelArgs(
            dim=dim,
            hidden_dim=hf_config.intermediate_size,
            n_heads=hf_config.num_attention_heads,
            n_kv_heads=kv_heads,
            head_dim=head_dim,
            n_layers=len(layer_types),
            vocab_size=hf_config.vocab_size,
            norm_eps=hf_config.norm_eps,
            use_hf_rope=True,
            use_qk_norm=True,
            qk_norm_before_rope=True,
            headwise_attn_output_gate=True,
            post_attention_norm=True,
            post_ffn_norm=True,
            conv_L_cache=hf_config.conv_L_cache,
            sliding_window=window,
            layer_types=layer_types,
            rope_parameters=shared_rope,
            max_seq_len=ctx,
            max_context_len=ctx,
            use_kv_cache=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            hf.save_pretrained(
                directory, safe_serialization=True, max_shard_size="10KB"
            )
            index = json.loads(
                (Path(directory) / "model.safetensors.index.json").read_text()
            )
            self.assertGreater(len(set(index["weight_map"].values())), 1)
            hf_weights = load_checkpoint(directory)
        self.assertNotIn("lm_head.weight", hf_weights)
        converted = lfm_3_to_meta(
            hf_weights,
            {
                "head_dim": head_dim,
                "layer_types": layer_types,
                "rope_parameters": hf_config.rope_parameters,
            },
        )
        prefill = ShortConvHybridLlamaModel(args, ar_len=8).float().eval()
        decode = ShortConvHybridLlamaModel(args, ar_len=1).float().eval()
        prefill.load_state_dict(converted, strict=True)
        decode.load_state_dict(converted, strict=True)
        with torch.no_grad():
            reference_logits = hf(input_ids=tokens, use_cache=False).logits

        def run_chunks(prefill_model, decode_model):
            k = [
                torch.zeros(1, kv_heads, head_dim, ctx - 1)
                for _ in prefill_model.attention_layers
            ]
            v = [
                torch.zeros(1, kv_heads, ctx - 1, head_dim)
                for _ in prefill_model.attention_layers
            ]
            conv = [
                torch.full((1, prefill_model.conv_state_len, dim), 123.0)
                for _ in prefill_model.conv_layers
            ]
            outputs, n_past = [], 0
            for length in (8, 5, *([1] * 7)):
                model = decode_model if length == 1 else prefill_model
                ar, cache_len = model.ar_len, ctx - model.ar_len
                positions = n_past + torch.arange(ar)
                key_positions = torch.cat([torch.arange(cache_len), positions])
                valid = torch.cat(
                    [torch.arange(cache_len) < n_past, torch.ones(ar, dtype=torch.bool)]
                )
                causal = valid[None] & (key_positions[None] <= positions[:, None])
                sliding = causal & (positions[:, None] - key_positions[None] < window)
                chunk = torch.zeros(1, ar, dtype=torch.int32)
                chunk[:, :length] = tokens[:, n_past : n_past + length]
                with torch.no_grad():
                    logits, new_k, new_v_conv = model(
                        chunk,
                        torch.where(causal, 0.0, -255.0)[None, None],
                        torch.where(sliding, 0.0, -255.0)[None, None],
                        positions[None].int(),
                        *[c[..., :cache_len] for c in k],
                        *[c[:, :, :cache_len] for c in v],
                        *conv,
                    )
                outputs.append(logits[:, :length])
                for index, rows in enumerate(new_k):
                    k[index][..., n_past : n_past + length] = rows[..., :length]
                    v[index][:, :, n_past : n_past + length] = new_v_conv[index][
                        :, :, :length
                    ]
                for index, rows in enumerate(new_v_conv[len(new_k) :]):
                    conv[index] = torch.cat([conv[index], rows[:, :length]], dim=1)[
                        :, -model.conv_state_len :
                    ]
                n_past += length
            return torch.cat(outputs, dim=1)

        actual = run_chunks(prefill, decode)
        torch.testing.assert_close(actual, reference_logits, rtol=1e-4, atol=1e-4)

        # The same weights must still match after the attention/FFN export rewrites.
        for model in (prefill, decode):
            for index in model.attention_layers:
                model.layers[index].attention.prepare_attention_conv()
            for layer in model.layers:
                layer.feed_forward.prepare_feedforward_conv()
            model.prepare_output_conv()
        torch.testing.assert_close(
            run_chunks(prefill, decode), reference_logits, rtol=1e-4, atol=1e-4
        )

    def test_static_llm_eval_limit(self):
        # Verify calib and eval are truly separate: compile once with a fixed
        # calib, then eval the same pte with different eval limit.
        if not self.required_envs([self.model_name]):
            self.skipTest("missing required envs")
        assert (
            self.model_name in self.llm_specs
        ), f"Unable to find {self.model_name} under model_specs."

        def run_llama(extra_cmds):
            cmds = [
                "python",
                f"{self.executorch_root}/examples/qualcomm/oss_scripts/llama/llama.py",
                "--artifact",
                self.artifact_dir,
                "--build_folder",
                self.build_folder,
                "--prompt",
                "I would like to learn python, could you teach me with a simple example?",
                "--temperature",
                "0",
                "--decoder_model",
                self.model_name,
                "--model_mode",
                "kv",
                "--max_seq_len",
                "1024",
                "--max_context_len",
                "1024",
                "--soc_model",
                self.soc_model,
                "--target",
                self.target,
                "--ip",
                self.ip,
                "--port",
                str(self.port),
                "--seed",
                str(1126),
                "--backend",
                self.backend,
            ]
            cmds.extend(extra_cmds)
            if self.host:
                cmds.extend(["--host", self.host])
            elif self.enable_x86_64:
                cmds.extend(["--enable_x86_64"])

            p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
            with Listener((self.ip, self.port)) as listener:
                conn = listener.accept()
                p.communicate()
                msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            return msg

        # Compile once with a fixed calibration so quantization is identical
        # across the eval runs below.
        run_llama(
            [
                "--compile_only",
                "--calib_tasks",
                "wikitext",
                "--calib_limit",
                "1",
            ]
        )

        def eval_ppl(eval_limit):
            extra_cmds = [
                "--pre_gen_pte",
                self.artifact_dir,
                "--eval_methods",
                "tasks_eval",
                "--eval_tasks",
                "wikitext",
                "--eval_limit",
                str(eval_limit),
            ]
            if self.device:
                extra_cmds.extend(["--device", self.device])
            return run_llama(extra_cmds)["wiki_ppl"]

        ppl_eval_1 = eval_ppl(1)
        ppl_eval_3 = eval_ppl(3)
        logging.info(
            f"wiki_ppl: eval_limit=1: {ppl_eval_1}, eval_limit=3: {ppl_eval_3}"
        )
        self.assertNotEqual(ppl_eval_1, ppl_eval_3)

    def test_codegen2_1b(self):
        if not self.required_envs():
            self.skipTest("missing required envs")

        prompt = "def hello_world():"
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/llama/llama.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--prompt",
            prompt,
            "--temperature",
            "0",
            "--decoder_model",
            "codegen2_1b",
            "--model_mode",
            "kv",
            "--max_seq_len",
            "128",
            "--max_context_len",
            "128",
            "--calib_tasks",
            "wikitext",
            "--calib_limit",
            "1",
        ]
        self.add_default_cmds(cmds)

        golden_start_with = "def hello_world():"
        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                if not self.compile_only:
                    model_out = msg["result"][0]
                    self.assertTrue(
                        model_out.startswith(golden_start_with),
                        f"Expected Output: {golden_start_with}. Actual Output: {model_out}",
                    )
                if not self.enable_x86_64:
                    pte_size = msg["pte_size"]
                    self.assertLessEqual(pte_size, 1_200_000_000)  # 1200MB
                if not self.compile_only and not self.enable_x86_64:
                    self.assertGreaterEqual(msg["inference_speed"], 60)

    def test_llama_stories_260k(self):
        if not self.required_envs():
            self.skipTest("missing required envs")
        assert (
            self.llama_artifacts is not None
        ), "Please provide path to llama artifacts"

        prompt = "Once"
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/llama/llama.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--checkpoint",
            f"{self.llama_artifacts}/stories260K.pt",
            "--params",
            f"{self.llama_artifacts}/params.json",
            "--tokenizer_model",
            f"{self.llama_artifacts}/tokenizer.model",
            "--tokenizer_bin",
            f"{self.llama_artifacts}/tokenizer.bin",
            "--prompt",
            f"{prompt}",
            "--temperature",
            "0",
            "--decoder_model",
            "stories260k",
            "--model_mode",
            "hybrid",
            "--prefill_ar_len",
            "32",
            "--max_seq_len",
            "128",
            "--max_context_len",
            "128",
            "--calib_tasks",
            "wikitext",
            "--calib_limit",
            "1",
        ]
        self.add_default_cmds(cmds)

        golden_start_with = "Once upon a time,"
        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                if not self.compile_only:
                    model_out = msg["result"][0]
                    print(f"Model CI result:{model_out[: len(golden_start_with)]}")
                    self.assertTrue(
                        model_out.startswith(golden_start_with),
                        f"Expected Output: {golden_start_with}. Actual Output: {model_out}",
                    )
                # x86 does not allow weight sharing, so we don't check pte size
                if not self.enable_x86_64:
                    pte_size = msg["pte_size"]
                    self.assertLessEqual(pte_size, 2_020_000)  # 2MB
                if not self.compile_only and not self.enable_x86_64:
                    self.assertGreaterEqual(msg["inference_speed"], 1600)  # Lanai

    def test_llama_stories_110m(self):
        if not self.required_envs():
            self.skipTest("missing required envs")
        assert (
            self.llama_artifacts is not None
        ), "Please provide path to llama artifacts"

        prompt = "Once"
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/llama/llama.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--checkpoint",
            f"{self.llama_artifacts}/stories110M.pt",
            "--params",
            f"{self.llama_artifacts}/params.json",
            "--tokenizer_model",
            f"{self.llama_artifacts}/tokenizer.model",
            "--tokenizer_bin",
            f"{self.llama_artifacts}/tokenizer.bin",
            "--prompt",
            f"{prompt}",
            "--temperature",
            "0",
            "--decoder_model",
            "stories110m",
            "--model_mode",
            "hybrid",
            "--prefill_ar_len",
            "32",
            "--max_seq_len",
            "128",
            "--max_context_len",
            "128",
            "--calib_tasks",
            "wikitext",
            "--calib_limit",
            "1",
        ]
        if self.use_fp16:
            cmds.append("--use_fp16")
        self.add_default_cmds(cmds)
        golden_start_with = "Once upon a time,"
        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                if not self.compile_only:
                    model_out = msg["result"][0]
                    self.assertTrue(
                        model_out.startswith(golden_start_with),
                        f"Expected Output: {golden_start_with}. Actual Output: {model_out}",
                    )
                # x86 does not allow weight sharing, so we don't check pte size
                if not self.enable_x86_64:
                    pte_size = msg["pte_size"]
                    if self.use_fp16:
                        self.assertLessEqual(pte_size, 275_000_000)  # 275MB
                    else:
                        self.assertLessEqual(pte_size, 135_000_000)  # 135MB
                if not self.compile_only and not self.enable_x86_64:
                    self.assertGreaterEqual(msg["inference_speed"], 220)  # Lanai

    def test_attention_sink(self):
        if not self.required_envs():
            self.skipTest("missing required envs")

        model_name = "smollm2_135m"
        prompt = (
            "I would like to learn python, could you teach me with a simple example?"
        )
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/llama/llama.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--prompt",
            f"{prompt}",
            "--temperature",
            "0",
            "--decoder_model",
            model_name,
            "--model_mode",
            "kv",
            "--max_seq_len",
            "2048",
            "--max_context_len",
            "1024",
            "--eval_methods",
            "tasks_eval",
            "--eval_tasks",
            "wikitext",
            "--eval_limit",
            "1",
            "--calib_tasks",
            "wikitext",
            "--calib_limit",
            "1",
            "--use_attention_sink",
            "4,32",
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                if not self.compile_only:
                    self.assertLessEqual(
                        msg["attention_sink_evictor_pte_size"], 1_700_000
                    )  # 1.7 MB
                    self.assertLessEqual(
                        msg["wiki_ppl"], self.llm_specs[model_name].wikitext_ppl
                    )

    def test_hf_causal_lm(self):
        # This is the Hugging Face transformers flow, not the static llm flow.
        if not self.required_envs([]):
            self.skipTest("missing required envs")

        # TODO: Robust testing framework to check accuracy and performance metrics.
        golden_start_with = {
            "llama3_2-1b": "Simply put, the theory of relativity states that the speed of light",
            "qwen2_5-0_5b": "Simply put, the theory of relativity states that the laws of physics",
            "qwen3-0_6b": "Simply put, the theory of relativity states that the laws of physics",
            "smollm2_135m": "Simply put, the theory of relativity states that the speed of light",
            "granite-3_3-2b": "Simply put, the theory of relativity states that the laws of physics",
        }
        assert (
            self.model_name in golden_start_with
        ), f"{self.model_name} is not supported in test_hf_causal_lm. Currently support: {golden_start_with.keys()}"
        prompt = "Simply put, the theory of relativity states that"
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/hf_causal_lm.py",
            "--prompt",
            prompt,
            "--decoder_model",
            self.model_name,
            "--max_seq_len",
            "128",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                if not self.compile_only:
                    model_out = msg["result"][0]
                    self.assertTrue(
                        model_out.startswith(golden_start_with[self.model_name]),
                        f"Expected Output: '{golden_start_with[self.model_name]}' Actual Output: '{model_out}'",
                    )

    def test_static_llm_qat(self):
        if not self.required_envs():
            self.skipTest("missing required envs")
        if self.compile_only:
            self.skipTest("tasks_eval requires on-device inference")

        def run_eval(
            calib_limit: int, train_limit: int, extra_args: List[str] = None
        ) -> float:
            prompt = "I would like to learn python, could you teach me with a simple example?"
            cmds = [
                "python",
                f"{self.executorch_root}/examples/qualcomm/oss_scripts/llama/llama.py",
                "--artifact",
                self.artifact_dir,
                "--build_folder",
                self.build_folder,
                "--prompt",
                prompt,
                "--temperature",
                "0",
                "--decoder_model",
                "smollm2_135m",
                "--model_mode",
                "kv",
                "--max_seq_len",
                "1024",
                "--max_context_len",
                "1024",
                "--eval_methods",
                "tasks_eval",
                "--eval_tasks",
                "wikitext",
                "--eval_limit",
                "1",
                "--qat",
                "--calib_tasks",
                "wikitext",
                "--calib_limit",
                str(calib_limit),
                "--train_tasks",
                "wikitext",
                "--train_limit",
                str(train_limit),
            ]
            if extra_args:
                cmds.extend(extra_args)
            self.add_default_cmds(cmds)

            p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
            with Listener((self.ip, self.port)) as listener:
                conn = listener.accept()
                p.communicate()
                msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(
                    f"smollm2_135m QAT (limit={train_limit}) failed: {msg['Error']}"
                )
            return msg["wiki_ppl"]

        ptq_ppl = run_eval(
            calib_limit=1, train_limit=1, extra_args=["--freeze_all_params"]
        )
        qat_ppl = run_eval(calib_limit=1, train_limit=1)
        logging.info(f"QAT PPL={qat_ppl:.2f}")
        logging.info(f"PTQ PPL={ptq_ppl:.2f}")
        self.assertLess(
            qat_ppl,
            ptq_ppl,
            f"Expected QAT PPL ({qat_ppl:.2f}) < PTQ PPL({ptq_ppl:.2f})",
        )


class TestExampleMultimodalityScript(TestQNN):

    @dataclass(frozen=True)
    class MLLMSpecs:
        max_seq_len: int
        sm8650_token_rate: float
        sm8750_token_rate: float
        encoder_pte_size: float
        tok_embedding_pte_size: float
        decoder_pte_size: float

    @dataclass(frozen=True)
    class ALMSpecs(MLLMSpecs):
        audio_path: str
        golden_audio_feature: str

    @dataclass(frozen=True)
    class VLMSpecs(MLLMSpecs):
        image_path: str
        golden_image_feature: str

    # TODO: refactor to support different backends
    def setUp(self):
        self.alm_specs = {
            "granite_speech_3_3-2b": TestExampleMultimodalityScript.ALMSpecs(
                max_seq_len=1024,
                sm8650_token_rate=5,
                sm8750_token_rate=8,
                encoder_pte_size=900_000_000,  # 900MB
                tok_embedding_pte_size=240_000_000,  # 240MB
                decoder_pte_size=3_000_000_000,  # 3GB
                audio_path="https://huggingface.co/ibm-granite/granite-speech-3.3-2b/resolve/main/10226_10111_000000.wav?download=true",  # Audio content: after his nap,...
                golden_audio_feature="after his nap,",
            ),
        }
        self.vlm_specs = {
            "smolvlm_500m_instruct": TestExampleMultimodalityScript.VLMSpecs(
                max_seq_len=1024,
                sm8650_token_rate=50,
                sm8750_token_rate=55,
                encoder_pte_size=110_000_000,  # 110MB
                tok_embedding_pte_size=100_000_000,  # 100MB
                decoder_pte_size=400_000_000,  # 400MB
                image_path="https://cdn.britannica.com/61/93061-050-99147DCE/Statue-of-Liberty-Island-New-York-Bay.jpg",  # New York Bay
                golden_image_feature="city",
            ),
            "smolvlm_256m_instruct": TestExampleMultimodalityScript.VLMSpecs(
                max_seq_len=1024,
                sm8650_token_rate=85,
                sm8750_token_rate=100,
                encoder_pte_size=110_000_000,  # 110MB
                tok_embedding_pte_size=60_000_000,  # 60MB
                decoder_pte_size=150_000_000,  # 150MB
                image_path="https://cdn.britannica.com/61/93061-050-99147DCE/Statue-of-Liberty-Island-New-York-Bay.jpg",  # New York Bay
                golden_image_feature="city",
            ),
            "internvl3_1b": TestExampleMultimodalityScript.VLMSpecs(
                max_seq_len=1024,
                sm8650_token_rate=11,
                sm8750_token_rate=13,
                encoder_pte_size=425_000_000,  # 425MB
                tok_embedding_pte_size=300_000_000,  # 300MB
                decoder_pte_size=550_000_000,  # 550 MB
                image_path="http://images.cocodataset.org/val2017/000000039769.jpg",  # Two cats lying on a blanket
                golden_image_feature="cats",
            ),
        }

    def test_static_asr(self):
        if not self.required_envs([self.model_name]):
            self.skipTest("missing required envs")

        if self.enable_x86_64:
            # Running on host is extremely slow for large models, so we skip this check to avoid timeouts.
            # Please verify the output on the actual device instead.
            self.skipTest(
                "Skipping the check for the static ASR model on x86 due to long execution time."
            )

        alm_specs: TestExampleMultimodalityScript.ALMSpecs = self.alm_specs[
            self.model_name
        ]
        prompt = "can you transcribe the speech into a written format?"
        audio_path = alm_specs.audio_path
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/llama/llama.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--soc_model",
            self.soc_model,
            "--ip",
            self.ip,
            "--port",
            str(self.port),
            "--prompt",
            prompt,
            "--audio_path",
            audio_path,
            "--temperature",
            "0",
            "--decoder_model",
            f"{self.model_name}",
            "--model_mode",
            "kv",
            "--max_seq_len",
            f"{alm_specs.max_seq_len}",
            "--calib_samples",
            "./examples/qualcomm/oss_scripts/llama/assets/samples/audio.json",
        ]
        if self.compile_only:
            cmds.extend(["--compile_only"])
        elif self.device:
            cmds.extend(["--device", self.device])
        if self.host:
            cmds.extend(["--host", self.host])
        if self.pre_gen_pte:
            cmds.extend(["--pre_gen_pte", self.pre_gen_pte])

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                if not self.compile_only:
                    model_out = msg["result"][0]
                    self.assertTrue(
                        alm_specs.golden_audio_feature in model_out.lower(),
                        f"Expected Output contains feature: '{alm_specs.golden_audio_feature}'  Actual Output: '{model_out}'",
                    )
                    print(f"Audio Path: {audio_path}")
                    print(f"Query: {prompt}")
                    print(f"Answer: {model_out}")

                encoder_pte_size = msg["audio_encoder_pte_size"]
                tok_embedding_pte_size = msg["tok_embedding_pte_size"]
                decoder_pte_size = msg["pte_size"]
                self.assertLessEqual(encoder_pte_size, alm_specs.encoder_pte_size)
                self.assertLessEqual(
                    tok_embedding_pte_size, alm_specs.tok_embedding_pte_size
                )
                self.assertLessEqual(decoder_pte_size, alm_specs.decoder_pte_size)
                print(f"Encoder PTE Size: {encoder_pte_size} bytes")
                print(f"Token Embedding PTE Size: {tok_embedding_pte_size} bytes")
                print(f"Text Decoder PTE Size: {decoder_pte_size} bytes")

                attr_name = f"{self.soc_model.lower()}_token_rate"
                if not self.compile_only and hasattr(alm_specs, attr_name):
                    device_inference_speed = msg["inference_speed"]
                    expected_inference_speed = getattr(alm_specs, attr_name)
                    print(f"Prompt Evaluation: {device_inference_speed} tokens/second")
                    self.assertGreaterEqual(
                        device_inference_speed, expected_inference_speed
                    )

    def test_static_vlm(self):
        if not self.required_envs([self.model_name]):
            self.skipTest("missing required envs")

        vlm_specs: TestExampleMultimodalityScript.VLMSpecs = self.vlm_specs[
            self.model_name
        ]
        prompt = "Can you describe this image?"
        image_path = vlm_specs.image_path
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/llama/llama.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--soc_model",
            self.soc_model,
            "--ip",
            self.ip,
            "--port",
            str(self.port),
            "--prompt",
            prompt,
            "--image_path",
            image_path,
            "--temperature",
            "0",
            "--decoder_model",
            f"{self.model_name}",
            "--model_mode",
            "kv",
            "--max_seq_len",
            f"{vlm_specs.max_seq_len}",
            "--calib_samples",
            "./examples/qualcomm/oss_scripts/llama/assets/samples/vision.json",
        ]
        if self.compile_only:
            cmds.extend(["--compile_only"])
        elif self.device:
            cmds.extend(["--device", self.device])
        if self.host:
            cmds.extend(["--host", self.host])
        elif self.enable_x86_64:
            cmds.extend(["--enable_x86_64"])
        if self.pre_gen_pte:
            cmds.extend(["--pre_gen_pte", self.pre_gen_pte])

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                if not self.compile_only:
                    model_out = msg["result"][0]
                    self.assertTrue(
                        vlm_specs.golden_image_feature in model_out,
                        f"Expected Output contains feature: '{vlm_specs.golden_image_feature}'  Actual Output: '{model_out}'",
                    )
                    print(f"Image Path: {image_path}")
                    print(f"Query: {prompt}")
                    print(f"Answer: {model_out}")
                if not self.enable_x86_64:
                    encoder_pte_size = msg["vision_encoder_pte_size"]
                    tok_embedding_pte_size = msg["tok_embedding_pte_size"]
                    decoder_pte_size = msg["pte_size"]
                    self.assertLessEqual(encoder_pte_size, vlm_specs.encoder_pte_size)
                    self.assertLessEqual(
                        tok_embedding_pte_size, vlm_specs.tok_embedding_pte_size
                    )
                    self.assertLessEqual(decoder_pte_size, vlm_specs.decoder_pte_size)
                    print(f"Encoder PTE Size: {encoder_pte_size} bytes")
                    print(f"Token Embedding PTE Size: {tok_embedding_pte_size} bytes")
                    print(f"Text Decoder PTE Size: {decoder_pte_size} bytes")

                attr_name = f"{self.soc_model.lower()}_token_rate"
                if (
                    not self.compile_only
                    and not self.enable_x86_64
                    and hasattr(vlm_specs, attr_name)
                ):
                    device_inference_speed = msg["inference_speed"]
                    expected_inference_speed = getattr(vlm_specs, attr_name)
                    print(f"Prompt Evaluation: {device_inference_speed} tokens/second")
                    self.assertGreaterEqual(
                        device_inference_speed, expected_inference_speed
                    )


class TestExampleOssScript(TestQNN):
    def test_albert(self):
        if not self.required_envs([self.sentence_dataset]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/albert.py",
            "--dataset",
            self.sentence_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["accuracy"], 0.95)

    def test_bert(self):
        if not self.required_envs([self.sentence_dataset]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/bert.py",
            "--dataset",
            self.sentence_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["accuracy"], 0.55)

    def test_conv_former(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/conv_former.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 70)
                self.assertGreaterEqual(msg["top_5"], 92)

    def test_convnext_small(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/convnext_small.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 74)
                self.assertGreaterEqual(msg["top_5"], 96)

    def test_cvt(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/cvt.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 70)
                self.assertGreaterEqual(msg["top_5"], 90)

    def test_deit(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/deit.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 76)
                self.assertGreaterEqual(msg["top_5"], 92)

    def test_depthanything_v2_small(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/depthanything_v2_small.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["sqnr"], 15)

    def test_dino_v2(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/dino_v2.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 62)
                self.assertGreaterEqual(msg["top_5"], 87)

    def test_distilbert(self):
        if not self.required_envs([self.sentence_dataset]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/distilbert.py",
            "--dataset",
            self.sentence_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["accuracy"], 0.48)

    def test_dit(self):
        if not self.required_envs():
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/dit.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 78)
                self.assertGreaterEqual(msg["top_5"], 92)

    def test_efficientnet(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/efficientnet.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 61)
                self.assertGreaterEqual(msg["top_5"], 88)

    def test_efficientSAM(self):
        if not self.required_envs(
            [self.image_dataset, self.pretrained_weight, self.oss_repo]
        ):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kHtpBackend:
            self.skipTest("Bad accuracy, need investigation")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/efficientSAM/efficientSAM.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--oss_repo",
            self.oss_repo,
            "--pretrained_weight",
            self.pretrained_weight,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                # test with efficient_sam_vitt.pt
                self.assertGreaterEqual(msg["MIoU"], 0.95)

    def test_esrgan(self):
        if not self.required_envs([self.oss_repo]):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/esrgan.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--default_dataset",
            "--oss_repo",
            self.oss_repo,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["PSNR"], 23)
                self.assertGreaterEqual(msg["SSIM"], 0.85)

    @unittest.skip("Bad accuracy on source model since transformers v5")
    def test_eurobert(self):
        if not self.required_envs([self.sentence_dataset]):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/eurobert.py",
            "--dataset",
            self.sentence_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["accuracy"], 0.54)

    def test_fastvit(self):
        if not self.required_envs(
            [self.image_dataset, self.pretrained_weight, self.oss_repo]
        ):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has finalization error on GPU")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/fastvit.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--oss_repo",
            self.oss_repo,
            "--pretrained_weight",
            self.pretrained_weight,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 60)
                self.assertGreaterEqual(msg["top_5"], 77)

    def test_fbnet(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/fbnet.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 63)
                self.assertGreaterEqual(msg["top_5"], 88)

    def test_focalnet(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/focalnet.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 54)
                self.assertGreaterEqual(msg["top_5"], 80)

    def test_gMLP(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/gMLP_image_classification.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 70)
                self.assertGreaterEqual(msg["top_5"], 88)

    def test_maxvit_t(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/maxvit_t.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 71)
                self.assertGreaterEqual(msg["top_5"], 91)

    def test_mobilevit_v2(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kHtpBackend:
            self.skipTest("Only outputs good accuracy in QNN 2.29")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/mobilevit_v2.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 50)
                self.assertGreaterEqual(msg["top_5"], 85)

    def test_mobilevit_v1(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/mobilevit_v1.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 76)
                self.assertGreaterEqual(msg["top_5"], 93)

    def test_pvt(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/pvt.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                metric = {
                    # GPU has accuracy issue now
                    QnnExecuTorchBackendType.kGpuBackend: {"top_1": 0, "top_5": 0},
                    QnnExecuTorchBackendType.kHtpBackend: {"top_1": 65, "top_5": 83},
                }
                self.assertGreaterEqual(
                    msg["top_1"], metric[get_backend_type(self.backend)]["top_1"]
                )
                self.assertGreaterEqual(
                    msg["top_5"], metric[get_backend_type(self.backend)]["top_5"]
                )

    def test_regnet(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        weights = ["regnet_y_400mf", "regnet_x_400mf"]
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/regnet.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        for weight in weights:
            p = subprocess.Popen(
                cmds + ["--weights", weight], stdout=subprocess.DEVNULL
            )
            with Listener((self.ip, self.port)) as listener:
                conn = listener.accept()
                p.communicate()
                msg = json.loads(conn.recv())
                if "Error" in msg:
                    self.fail(msg["Error"])
                else:
                    self.assertGreaterEqual(msg["top_1"], 64)
                    self.assertGreaterEqual(msg["top_5"], 86)

    def test_retinanet(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/retinanet.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--dataset",
            self.image_dataset,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["mAP"], 0.6)

    def test_roberta(self):
        if not self.required_envs([self.sentence_dataset]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/roberta.py",
            "--dataset",
            self.sentence_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                metric = {
                    # GPU has accuracy issue now
                    QnnExecuTorchBackendType.kGpuBackend: {"accuracy": 0.0},
                    QnnExecuTorchBackendType.kHtpBackend: {"accuracy": 0.54},
                }
                self.assertGreaterEqual(
                    msg["accuracy"], metric[get_backend_type(self.backend)]["accuracy"]
                )

    def test_squeezenet(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/squeezenet.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 27)
                self.assertGreaterEqual(msg["top_5"], 59)

    def test_ssd300_vgg16(self):
        if not self.required_envs([self.pretrained_weight, self.oss_repo]):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/ssd300_vgg16.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--oss_repo",
            self.oss_repo,
            "--pretrained_weight",
            self.pretrained_weight,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["mAP"], 0.76)

    def test_swin_transformer(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/swin_transformer.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                metric = {
                    # GPU has accuracy issue now
                    QnnExecuTorchBackendType.kGpuBackend: {"top_1": 0, "top_5": 0},
                    QnnExecuTorchBackendType.kHtpBackend: {"top_1": 71, "top_5": 90},
                }
                self.assertGreaterEqual(
                    msg["top_1"], metric[get_backend_type(self.backend)]["top_1"]
                )
                self.assertGreaterEqual(
                    msg["top_5"], metric[get_backend_type(self.backend)]["top_5"]
                )

    def test_swin_v2_t(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/swin_v2_t.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 63)
                self.assertGreaterEqual(msg["top_5"], 91)

    def test_t5(self):
        if not self.required_envs([self.qa_dataset]):
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/t5/t5.py",
            "--dataset",
            self.qa_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["f1"], 0.72)

    def test_vit_b_16(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/vit_b_16.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                metric = {
                    # GPU has accuracy issue now
                    QnnExecuTorchBackendType.kGpuBackend: {"top_1": 0, "top_5": 0},
                    QnnExecuTorchBackendType.kHtpBackend: {"top_1": 72, "top_5": 96},
                }
                self.assertGreaterEqual(
                    msg["top_1"], metric[get_backend_type(self.backend)]["top_1"]
                )
                self.assertGreaterEqual(
                    msg["top_5"], metric[get_backend_type(self.backend)]["top_5"]
                )

    def test_whisper(self):
        if not self.required_envs():
            self.skipTest("missing required envs")
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("The model has op failed to validate on GPU")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/oss_scripts/whisper/whisper.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertLessEqual(msg["wer"], 0.25)


class TestExampleQaihubScript(TestQNN):
    def test_utils_export(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            module = ContextBinaryExample()  # noqa: F405
            generate_context_binary(
                module=module,
                inputs=module.example_inputs(),
                quantized=True,
                artifact_dir=tmp_dir,
            )
            ctx_path = f"{tmp_dir}/model_ctx.bin"
            fpath = f"{self.executorch_root}/examples/qualcomm/qaihub_scripts/utils/export.py"

            # do compilation
            compile_cmds = [
                "python",
                fpath,
                "compile",
                "-a",
                ctx_path,
                "-m",
                self.soc_model,
                "-l",
                "False",
                "-b",
                self.build_folder,
                "-o",
                f"{tmp_dir}/output_pte",
            ]
            compile_process = subprocess.Popen(
                compile_cmds, stdout=subprocess.DEVNULL, cwd=self.executorch_root
            )
            output_pte_dir = f"{tmp_dir}/output_pte/model_ctx"
            compile_process.communicate()

            # check artifacts are correctly generated
            self.assertTrue(
                all(
                    [
                        Path(output_pte_dir).exists(),
                        Path(f"{output_pte_dir}/model_ctx.json").exists(),
                        Path(f"{output_pte_dir}/model_ctx.svg").exists(),
                    ]
                )
            )

            # prepare input files
            input_list, inputs = [], module.example_inputs()
            for name, tensor in inputs.items():
                tensor_path = f"{output_pte_dir}/{name}.pt"
                torch.save(tensor, tensor_path)
                input_list.append(tensor_path)

            # do execution
            output_data_dir = f"{tmp_dir}/output_data"
            execute_cmds = [
                "python",
                fpath,
                "execute",
                "-p",
                output_pte_dir,
                "-i",
                *input_list,
                "-s",
                self.device,
                "-z",
                "-b",
                self.build_folder,
                "-o",
                output_data_dir,
            ]
            if self.host is not None:
                execute_cmds.append(f"-H {self.host}")
            execute_process = subprocess.Popen(execute_cmds, cwd=self.executorch_root)
            execute_process.communicate()

            # read outputs
            with open(f"{output_pte_dir}/model_ctx.json", "r") as f:
                graph_info = json.load(f)

            device_output = []
            for output in graph_info["outputs"]:
                with open(f"{output_data_dir}/{output['name']}.pt", "rb") as f:
                    buffer = io.BytesIO(f.read())
                    device_output.append(torch.load(buffer, weights_only=False))

            # validate outputs
            golden_output = module.forward(inputs["x"], inputs["y"])
            self.atol, self.rtol = 1e-1, 1
            self._assert_outputs_equal(golden_output, device_output)

    def test_llama2_7b(self):
        if not self.required_envs():
            self.skipTest("missing required envs")

        prompt = "Explain the rules of baseball"
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/qaihub_scripts/llama/llama2/qaihub_llama2_7b.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--tokenizer_bin",
            f"{self.artifact_dir}/tokenizer.bin",
            "--context_binaries",
            f"{self.artifact_dir}",
            "--prompt",
            f"{prompt}",
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                model_out = msg["result"]
                self.assertTrue(model_out.startswith(prompt))

    def test_llama3_8b(self):
        if not self.required_envs():
            self.skipTest("missing required envs")

        prompt = "Explain the rules of baseball"
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/qaihub_scripts/llama/llama3/qaihub_llama3_8b.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--tokenizer_model",
            f"{self.artifact_dir}/tokenizer.model",
            "--context_binaries",
            f"{self.artifact_dir}",
            "--prompt",
            f"{prompt}",
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                model_out = msg["result"]
                expected_result = (
                    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                    + prompt
                    + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
                )
                self.assertTrue(model_out.startswith(expected_result))

    def test_stable_diffusion(self):
        if not self.required_envs():
            self.skipTest("missing required envs")

        prompt = "a photo of an astronaut riding a horse on mars"
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/qaihub_scripts/stable_diffusion/qaihub_stable_diffusion.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--text_encoder_bin",
            f"{self.artifact_dir}/text_encoder.serialized.bin",
            "--unet_bin",
            f"{self.artifact_dir}/unet.serialized.bin",
            "--vae_bin",
            f"{self.artifact_dir}/vae.serialized.bin",
            "--vocab_json",
            f"{self.artifact_dir}/vocab.json",
            "--num_time_steps",
            "20",
            "--prompt",
            f"{prompt}",
            "--fix_latents",
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                # For the default settings and prompt, the expected results will be {PSNR: 23.258, SSIM: 0.852}
                self.assertGreaterEqual(msg["PSNR"], 20)
                self.assertGreaterEqual(msg["SSIM"], 0.8)


class TestExampleScript(TestQNN):
    def test_mobilenet_v2(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/scripts/mobilenet_v2.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 52)
                self.assertGreaterEqual(msg["top_5"], 84)

    def test_mobilenet_v3(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/scripts/mobilenet_v3.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                metric = {
                    # GPU has accuracy issue now
                    QnnExecuTorchBackendType.kGpuBackend: {"top_1": 0, "top_5": 0},
                    QnnExecuTorchBackendType.kHtpBackend: {"top_1": 51, "top_5": 76},
                }
                self.assertGreaterEqual(
                    msg["top_1"], metric[get_backend_type(self.backend)]["top_1"]
                )
                self.assertGreaterEqual(
                    msg["top_5"], metric[get_backend_type(self.backend)]["top_5"]
                )

    def test_inception_v3(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/scripts/inception_v3.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 59)
                self.assertGreaterEqual(msg["top_5"], 78)

    def test_inception_v4(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/scripts/inception_v4.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 64)
                self.assertGreaterEqual(msg["top_5"], 85)

    def test_vit(self):
        if not self.required_envs([self.image_dataset]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/scripts/torchvision_vit.py",
            "--dataset",
            self.image_dataset,
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["top_1"], 69)
                self.assertGreaterEqual(msg["top_5"], 91)

    def test_edsr(self):
        if not self.required_envs():
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/scripts/edsr.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--default_dataset",
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["PSNR"], 29)
                self.assertGreaterEqual(msg["SSIM"], 0.94)

    def test_deeplab_v3(self):
        if not self.required_envs():
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/scripts/deeplab_v3.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertGreaterEqual(msg["PA"], 0.88)
                self.assertGreaterEqual(msg["MPA"], 0.79)
                self.assertGreaterEqual(msg["MIoU"], 0.67)

    @unittest.skip("dynamic shape inputs appear in recent torch.export.export")
    def test_mobilebert(self):
        if not self.required_envs([self.pretrained_weight]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/scripts/mobilebert_fine_tune.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--pretrained_weight",
            self.pretrained_weight,
            str(self.port),
            "--use_fp16",
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                cpu, htp = msg["CPU"], msg["HTP"]
                for k, v in cpu.items():
                    self.assertLessEqual(abs(v[0] - htp[k][0]), 2)

    @unittest.skip("eagar mode fake quant works well, need further investigation")
    def test_ptq_mobilebert(self):
        if not self.required_envs([self.pretrained_weight]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/scripts/mobilebert_fine_tune.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--pretrained_weight",
            self.pretrained_weight,
            "--ptq",
            "16a16w",
        ]

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                cpu, htp = msg["CPU"], msg["HTP"]
                for k, v in cpu.items():
                    self.assertLessEqual(abs(v[0] - htp[k][0]), 5)

    @unittest.skip("encountered undefined symbol in mainline, reopen once resolved")
    def test_wav2letter(self):
        if not self.required_envs([self.pretrained_weight]):
            self.skipTest("missing required envs")

        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/scripts/wav2letter.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--pretrained_weight",
            self.pretrained_weight,
        ]
        self.add_default_cmds(cmds)

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                self.assertLessEqual(msg["wer"], 0.5)
                self.assertLessEqual(msg["cer"], 0.25)

    def test_export_example(self):
        if not self.required_envs([self.model_name]):
            self.skipTest("missing required envs")

        with tempfile.TemporaryDirectory() as tmp_dir:
            cmds = [
                "python",
                "qualcomm/scripts/export_example.py",
                "--model_name",
                self.model_name,
                "--output_folder",
                "{}/".format(tmp_dir),
                "--generate_etrecord",
            ]

            p = subprocess.Popen(
                cmds, stdout=subprocess.DEVNULL, cwd=f"{self.executorch_root}/examples"
            )
            p.communicate()
            self.assertTrue(
                Path("{0}/{1}.pte".format(tmp_dir, self.model_name)).exists()
            )


class TestUtilsScript(TestQNN):
    TestQNN.atol = 1e-1
    TestQNN.rtol = 1

    def required_envs(self, conditions=None) -> bool:
        conditions = [] if conditions is None else conditions
        return all(
            [
                self.executorch_root,
                self.artifact_dir,
                *conditions,
            ]
        )

    def test_cli(self):
        # TODO: Add gpu support in cli.py
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("Currently, the GPU does not support CLI.")
        with tempfile.TemporaryDirectory() as tmp_dir:
            sample_input = torch.randn(1, 2, 3, 4)
            ep = torch.export.export(Relu(), (sample_input,))  # noqa: F405
            torch.export.save(ep, f"{tmp_dir}/relu.pt2")
            torch.save(sample_input, f"{tmp_dir}/input_0_0.pt")
            with open(f"{tmp_dir}/input_list", "w") as f:
                f.write(f"{tmp_dir}/input_0_0.pt\n")

            # quantize
            cmds = [
                "python",
                "-m",
                "executorch.examples.qualcomm.util_scripts.cli",
                "quantize",
                "--artifact",
                f"{tmp_dir}/relu.pt2",
                "--output_folder",
                f"{tmp_dir}/q_out",
                "--input_list",
                f"{tmp_dir}/input_list",
                "--soc_model",
                self.soc_model,
                "--backend",
                self.backend,
            ]
            subprocess.run(cmds, stdout=subprocess.DEVNULL)
            self.assertTrue(os.path.isfile(f"{tmp_dir}/q_out/relu_quantized.pt2"))
            # compile
            cmds = [
                "python",
                "-m",
                "executorch.examples.qualcomm.util_scripts.cli",
                "compile",
                "--artifact",
                f"{tmp_dir}/q_out/relu_quantized.pt2",
                "--output_folder",
                f"{tmp_dir}/c_out",
                "--soc_model",
                self.soc_model,
                "--backend",
                self.backend,
            ]
            subprocess.run(cmds, stdout=subprocess.DEVNULL)
            self.assertTrue(os.path.isfile(f"{tmp_dir}/c_out/relu_quantized.pte"))
            self.assertTrue(os.path.isfile(f"{tmp_dir}/c_out/relu_quantized.svg"))
            # execute
            cmds = [
                "python",
                "-m",
                "executorch.examples.qualcomm.util_scripts.cli",
                "execute",
                "--artifact",
                f"{tmp_dir}/c_out/relu_quantized.pte",
                "--output_folder",
                f"{tmp_dir}/e_out",
                "--build_folder",
                self.build_folder,
                "--input_list",
                f"{tmp_dir}/input_list",
                "--soc_model",
                self.soc_model,
                "--target",
                self.target,
                "--device",
                self.device,
                "--backend",
                self.backend,
            ]
            if self.host:
                cmds.extend(["--host", self.host])
            subprocess.run(cmds, stdout=subprocess.DEVNULL)
            self.assertTrue(os.path.isfile(f"{tmp_dir}/e_out/Result_0/output_0.pt"))

    def test_cli_fcb(self):
        if get_backend_type(self.backend) != QnnExecuTorchBackendType.kHtpBackend:
            self.skipTest("FCB is only supported on HTP")
        if self.enable_x86_64:
            self.skipTest("FCB execution requires an Android HTP target")
        if is_qnn_sdk_version_less_than("2.48"):
            self.skipTest("FCB requires QNN SDK 2.48")

        with tempfile.TemporaryDirectory() as tmp_dir:
            sample_input = torch.randn(1, 2, 3, 4)
            ep = torch.export.export(Relu(), (sample_input,))  # noqa: F405
            torch.export.save(ep, f"{tmp_dir}/relu.pt2")
            torch.save(sample_input, f"{tmp_dir}/input_0_0.pt")
            with open(f"{tmp_dir}/input_list", "w") as f:
                f.write(f"{tmp_dir}/input_0_0.pt\n")

            soc_models = [
                model.name
                for model in fcb_target_socs(self.chipset_table[TestQNN.soc_model])
            ]
            subprocess.run(
                [
                    "python",
                    "-m",
                    "executorch.examples.qualcomm.util_scripts.cli",
                    "quantize",
                    "--artifact",
                    f"{tmp_dir}/relu.pt2",
                    "--output_folder",
                    f"{tmp_dir}/q_out",
                    "--input_list",
                    f"{tmp_dir}/input_list",
                    "--soc_model",
                    *soc_models,
                    "--backend",
                    self.backend,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "python",
                    "-m",
                    "executorch.examples.qualcomm.util_scripts.cli",
                    "compile",
                    "--artifact",
                    f"{tmp_dir}/q_out/relu_quantized.pt2",
                    "--output_folder",
                    f"{tmp_dir}/c_out",
                    "--soc_model",
                    *soc_models,
                    "--backend",
                    self.backend,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            self.assertTrue(os.path.isfile(f"{tmp_dir}/c_out/relu_quantized.pte"))

            cmds = [
                "python",
                "-m",
                "executorch.examples.qualcomm.util_scripts.cli",
                "execute",
                "--artifact",
                f"{tmp_dir}/c_out/relu_quantized.pte",
                "--output_folder",
                f"{tmp_dir}/e_out",
                "--build_folder",
                self.build_folder,
                "--input_list",
                f"{tmp_dir}/input_list",
                "--soc_model",
                self.soc_model,
                "--target",
                self.target,
                "--device",
                self.device,
                "--backend",
                self.backend,
            ]
            if self.host:
                cmds.extend(["--host", self.host])
            subprocess.run(cmds, check=True, stdout=subprocess.DEVNULL)
            self.assertTrue(os.path.isfile(f"{tmp_dir}/e_out/Result_0/output_0.pt"))

    def test_cli_with_input_list_assignment(self):
        # TODO: Add gpu support in cli.py
        if get_backend_type(self.backend) == QnnExecuTorchBackendType.kGpuBackend:
            self.skipTest("Currently, the GPU does not support CLI.")
        with tempfile.TemporaryDirectory() as tmp_dir:
            sample_input = torch.randn(1, 2, 3, 4)
            sample_input2 = torch.randn(1, 2, 3, 4)
            ep = torch.export.export(
                Sub_y_x_from_x_y(), (sample_input, sample_input2)  # noqa: F405
            )
            torch.export.save(ep, f"{tmp_dir}/sub.pt2")
            torch.save(sample_input, f"{tmp_dir}/input_0_0.pt")
            torch.save(sample_input2, f"{tmp_dir}/input_0_1.pt")
            with open(f"{tmp_dir}/input_list", "w") as f:
                f.write(f"x:={tmp_dir}/input_0_0.pt y:={tmp_dir}/input_0_1.pt\n")

            # quantize
            cmds = [
                "python",
                "-m",
                "executorch.examples.qualcomm.util_scripts.cli",
                "quantize",
                "--artifact",
                f"{tmp_dir}/sub.pt2",
                "--output_folder",
                f"{tmp_dir}/q_out",
                "--input_list",
                f"{tmp_dir}/input_list",
                "--soc_model",
                self.soc_model,
                "--backend",
                self.backend,
            ]
            subprocess.run(cmds, stdout=subprocess.DEVNULL)
            self.assertTrue(os.path.isfile(f"{tmp_dir}/q_out/sub_quantized.pt2"))
            # compile
            cmds = [
                "python",
                "-m",
                "executorch.examples.qualcomm.util_scripts.cli",
                "compile",
                "--artifact",
                f"{tmp_dir}/q_out/sub_quantized.pt2",
                "--output_folder",
                f"{tmp_dir}/c_out",
                "--soc_model",
                self.soc_model,
                "--backend",
                self.backend,
            ]
            subprocess.run(cmds, stdout=subprocess.DEVNULL)
            self.assertTrue(os.path.isfile(f"{tmp_dir}/c_out/sub_quantized.pte"))
            self.assertTrue(os.path.isfile(f"{tmp_dir}/c_out/sub_quantized.svg"))
            # execute
            cmds = [
                "python",
                "-m",
                "executorch.examples.qualcomm.util_scripts.cli",
                "execute",
                "--artifact",
                f"{tmp_dir}/c_out/sub_quantized.pte",
                "--output_folder",
                f"{tmp_dir}/e_out",
                "--soc_model",
                self.soc_model,
                "--target",
                self.target,
                "--device",
                self.device,
                "--build_folder",
                self.build_folder,
                "--input_list",
                f"{tmp_dir}/input_list",
                "--backend",
                self.backend,
            ]
            if self.host:
                cmds.extend(["--host", self.host])
            subprocess.run(cmds, stdout=subprocess.DEVNULL)
            output_file = f"{tmp_dir}/e_out/Result_0/output_0.pt"
            self.assertTrue(os.path.isfile(output_file))
            device_output = torch.load(output_file, weights_only=True)
            golden_output = ep.module()(sample_input, sample_input2)
            self._assert_outputs_equal(golden_output, device_output)

    def test_cli_execute_with_profile(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            sample_input = torch.randn(1, 2, 3, 4)
            sample_input2 = torch.randn(1, 2, 3, 4)
            ep = torch.export.export(
                Sub_y_x_from_x_y(), (sample_input, sample_input2)  # noqa: F405
            )
            torch.export.save(ep, f"{tmp_dir}/sub.pt2")
            torch.save(sample_input, f"{tmp_dir}/input_0_0.pt")
            torch.save(sample_input2, f"{tmp_dir}/input_0_1.pt")
            with open(f"{tmp_dir}/input_list", "w") as f:
                f.write(f"x:={tmp_dir}/input_0_0.pt y:={tmp_dir}/input_0_1.pt\n")

            # quantize
            cmds = [
                "python",
                "-m",
                "executorch.examples.qualcomm.util_scripts.cli",
                "quantize",
                "--artifact",
                f"{tmp_dir}/sub.pt2",
                "--output_folder",
                f"{tmp_dir}/q_out",
                "--input_list",
                f"{tmp_dir}/input_list",
                "--soc_model",
                self.soc_model,
            ]
            subprocess.run(cmds, stdout=subprocess.DEVNULL)
            self.assertTrue(os.path.isfile(f"{tmp_dir}/q_out/sub_quantized.pt2"))
            # compile
            cmds = [
                "python",
                "-m",
                "executorch.examples.qualcomm.util_scripts.cli",
                "compile",
                "--artifact",
                f"{tmp_dir}/q_out/sub_quantized.pt2",
                "--output_folder",
                f"{tmp_dir}/c_out",
                "--soc_model",
                self.soc_model,
            ]
            subprocess.run(cmds, stdout=subprocess.DEVNULL)
            self.assertTrue(os.path.isfile(f"{tmp_dir}/c_out/sub_quantized.pte"))
            self.assertTrue(os.path.isfile(f"{tmp_dir}/c_out/sub_quantized.svg"))
            # execute
            cmds = [
                "python",
                "-m",
                "executorch.examples.qualcomm.util_scripts.cli",
                "execute",
                "--artifact",
                f"{tmp_dir}/c_out/sub_quantized.pte",
                "--output_folder",
                f"{tmp_dir}/e_out",
                "--soc_model",
                self.soc_model,
                "--target",
                self.target,
                "--device",
                self.device,
                "--build_folder",
                self.build_folder,
                "--input_list",
                f"{tmp_dir}/input_list",
                "--profile",
            ]
            subprocess.run(cmds, stdout=subprocess.DEVNULL)
            performance_file = f"{tmp_dir}/e_out/performance.json"
            self.assertTrue(os.path.isfile(performance_file))

    def test_custom_op_1(self):
        if not self.required_envs([self.op_package_dir]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/custom_op/custom_ops_1.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--device",
            self.device,
            "--soc_model",
            self.soc_model,
            "--target",
            self.target,
            "--ip",
            self.ip,
            "--port",
            str(self.port),
            "--op_package_dir",
            self.op_package_dir,
            "--build_op_package",
        ]
        if self.host:
            cmds.extend(["--host", self.host])
        if self.enable_x86_64:
            cmds.extend(["--enable_x86_64"])

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            self.assertTrue(msg["is_close"])

    def test_custom_op_2(self):
        if not self.required_envs([self.op_package_dir]):
            self.skipTest("missing required envs")
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/custom_op/custom_ops_2.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--device",
            self.device,
            "--model",
            self.model,
            "--target",
            self.target,
            "--ip",
            self.ip,
            "--port",
            str(self.port),
            "--op_package_dir",
            self.op_package_dir,
            "--build_op_package",
        ]
        if self.host:
            cmds.extend(["--host", self.host])
        if self.enable_x86_64:
            cmds.extend(["--enable_x86_64"])

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            self.assertTrue(msg["is_close"])

    # Building an LPAI op package needs the LPAI op package headers and
    # makefiles, which are only shipped by Qualcomm AI Engine Direct SDK >= 2.48.
    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.48"),
        "LPAI op package support requires QNN SDK >= 2.48",
    )
    def test_custom_op_lpai(self):
        # Running the kernel on the DSP additionally requires direct mode, which
        # in turn requires SDK >= 2.49. Registering an op package over FastRPC is
        # not supported, so there is no non-direct on-device path to fall back to.
        if not self.enable_x86_64:
            if is_qnn_sdk_version_less_than("2.49"):
                self.skipTest(
                    "Running an LPAI op package on device requires QNN SDK >= 2.49"
                )
            if not self.direct_build_folder:
                self.skipTest(
                    "Running an LPAI op package on device requires direct mode; "
                    "please provide --direct_build_folder"
                )

        self._run_custom_op_lpai()

    @unittest.skipIf(
        is_qnn_sdk_version_less_than("2.48"),
        "LPAI op package support requires QNN SDK >= 2.48",
    )
    def test_custom_op_lpai_requant_edge_cases(self):
        # The kernel's requantization has two paths that the default run cannot
        # reach, because it calibrates and infers with the same tensor and so
        # always lands at the top of the calibrated range:
        #   * a small input, whose code is biased into the upper half of the
        #     stored byte and has to be un-biased modulo the storage width;
        #   * an input above the calibrated range, which has to saturate.
        # The arithmetic is identical in the x86 and the DSP build, so exercise
        # it on the simulator rather than paying for a DSP rebuild and re-sign.
        if not self.enable_x86_64:
            self.skipTest(
                "The requantization edge cases are checked on the x86 simulator; "
                "please provide --enable_x86_64"
            )

        # expected=EXPECT_EAGER compares against the eager result, which is the
        # right reference as long as the input is inside the calibrated range.
        EXPECT_EAGER = None
        RequantCase = namedtuple("RequantCase", "calibration inference expected")
        cases = [
            # code 64, stored as the byte 192 once biased by offset -128. A
            # kernel that un-biases without wrapping reads this as code 320,
            # saturates, and returns 3.0.
            RequantCase(calibration=1.0, inference=0.25, expected=EXPECT_EAGER),
            # Above the calibrated range: the graph's quantize node clamps the
            # input to 1.0, so the correct answer is 3.0 rather than 6.0.
            RequantCase(calibration=1.0, inference=2.0, expected=3.0),
        ]
        for index, case in enumerate(cases):
            with self.subTest(calibration=case.calibration, inference=case.inference):
                extra_args = [
                    "--calibration_value",
                    str(case.calibration),
                    "--inference_value",
                    str(case.inference),
                ]
                if case.expected is not EXPECT_EAGER:
                    extra_args.extend(["--expected_value", str(case.expected)])
                # The op package only has to be built once: the cases differ
                # only in the values passed to the already built kernel, and a
                # rebuild costs about as much as the run itself.
                self._run_custom_op_lpai(
                    extra_args=extra_args, build_op_package=index == 0
                )

    def _run_custom_op_lpai(self, extra_args=None, build_op_package=True):
        op_package_dir = (
            f"{self.executorch_root}/examples/qualcomm/custom_op/"
            "example_op_package_lpai/ExampleLpaiOpPackage"
        )
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/custom_op/custom_ops_lpai.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--soc_model",
            self.soc_model,
            "--backend",
            "lpai",
            "--ip",
            self.ip,
            "--port",
            str(self.port),
            "--op_package_dir",
            op_package_dir,
        ]
        if build_op_package:
            cmds.append("--build_op_package")
        cmds.extend(extra_args or [])
        # A device serial is only meaningful for an on-device run; the x86
        # simulator is driven without one.
        if self.device:
            cmds.extend(["--device", self.device])
        if self.host:
            cmds.extend(["--host", self.host])
        if self.enable_x86_64:
            cmds.extend(["--enable_x86_64"])
        else:
            # On device the op package is only reachable through direct mode,
            # which also selects the direct runner and passes --domain_id.
            cmds.extend(["--direct_build_folder", self.direct_build_folder])

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            # Checked separately from the output: the eager fallback computes
            # the same values, so a matching output does not by itself prove
            # that the op package ran.
            self.assertTrue(msg["is_delegated"])
            self.assertTrue(msg["is_close"])

    def test_debugger_generate_optrace(self):
        # This test drives the offline-prepare demo (profile_level=3, no
        # --online_prepare). See qairt_visualizer_demo_online.py for the
        # online path.
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/util_scripts/htp_profiling_on_device_op_trace_offline.py",
            "--artifact",
            self.artifact_dir,
            "--build_folder",
            self.build_folder,
            "--device",
            self.device,
            "--soc_model",
            self.soc_model,
            "--target",
            self.target,
            "--ip",
            self.ip,
            "--port",
            str(self.port),
            "--profile_level",
            "3",
        ]
        if self.host:
            cmds.extend(["--host", self.host])
        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            for a in msg["artifacts"]:
                with open(a["chrometrace_json"], "r") as f:
                    chrometrace = json.load(f)
                for row in chrometrace["traceEvents"]:
                    self.assertIn("pid", row)
                self.assertIsNotNone(
                    a["qhas_json"],
                    "optrace mode should produce a valid QHAS JSON.",
                )
                with open(a["qhas_json"], "r") as f:
                    self.assertIn("data", json.load(f))

    def test_intermediate_debugger(self):
        cmds = [
            "python",
            f"{self.executorch_root}/examples/qualcomm/util_scripts/qnn_intermediate_debugger_demo.py",
            "--artifact",
            self.artifact_dir,
            "--dataset",
            self.image_dataset,
            "--build_folder",
            self.build_folder,
            "--device",
            self.device,
            "--soc_model",
            self.soc_model,
            "--ip",
            self.ip,
            "--port",
            str(self.port),
            "--dump_intermediate_outputs",
        ]
        if self.host:
            cmds.extend(["--host", self.host])

        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
            if "Error" in msg:
                self.fail(msg["Error"])
            else:
                svg_path = msg["svg_path"]
                csv_path = msg["csv_path"]
                expected_accepted_events = 228
                assert os.path.exists(svg_path), f"Unable to find SVG file: {svg_path}"
                assert os.path.exists(csv_path), f"Unable to find CSV file: {csv_path}"

                csv_valid_count = 0
                with open(csv_path, mode="r", newline="") as csv_file:
                    reader = csv.reader(csv_file)
                    header = next(reader)
                    index = header.index("is_valid_score")
                    for row in reader:
                        if len(row) > index and row[index].strip().upper() == "TRUE":
                            csv_valid_count += 1
                # We assume csv_valid_count == expected_accepted_events, since all compared events meet metric's threshold
                self.assertEqual(
                    expected_accepted_events,
                    csv_valid_count,
                    msg=f"Expected CSV events: {expected_accepted_events}, found: {csv_valid_count}.",
                )

                svg_valid_count = 0
                with open(svg_path, "r", encoding="utf-8") as svg_file:
                    for line in svg_file:
                        svg_valid_count += line.count("is_valid_score=True")
                # We assume svg_valid_count == expected_accepted_events, since all compared events meet metric's threshold
                self.assertEqual(
                    expected_accepted_events,
                    svg_valid_count,
                    msg=f"Expected SVG events: {expected_accepted_events}, found: {svg_valid_count}.",
                )
                print(
                    f"CSV valid count: {csv_valid_count}. SVG valid count: {svg_valid_count}"
                )

    def test_analyzer_to_file_generation(self):
        """
        End-to-end test for PerLayerSqnrAnalyzer → SqnrReport → file generation.
        """
        from executorch.examples.qualcomm.oss_scripts.llama.mix_precision_analyzer import (
            PerLayerSqnrAnalyzer,
            save_suggest_recipes,
        )

        torch.manual_seed(8)
        n_layers = 20
        vocab_size, seq_len, n_heads = 128, 8, 4
        module = SimpleLLMDecoder(  # noqa: F405
            vocab_size=vocab_size, n_heads=n_heads, n_layers=n_layers
        )
        input_ids = torch.randint(0, vocab_size, (1, seq_len), dtype=torch.int32)
        atten_mask = torch.triu(
            torch.full((1, 1, seq_len, seq_len), float("-inf")), diagonal=1
        )
        sample_input = (input_ids, atten_mask)
        fp32_gm = torch.export.export(module, sample_input, strict=True).module()
        qdq_gm = self.get_qdq_module(
            module, sample_input, quant_dtype=QuantDtype.use_8a4w
        )

        class DecoderInference:
            def get_inputs(self, input_ids, attn_mask):
                return (input_ids, attn_mask)

        text_dataloader = [
            {
                "input_ids": input_ids,
                "attention_mask": atten_mask,
            }
        ]

        num_sharding = 5
        report = PerLayerSqnrAnalyzer(
            model_name="simple_llm_decoder",
            num_layers=n_layers,
            fp32_gm=fp32_gm,
            qdq_gm=qdq_gm,
        ).analyze(DecoderInference(), text_dataloader, num_sharding=num_sharding)

        overrides = report.suggest_recipe_overrides(sqnr_threshold=22.0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            report.save_analysis_summary(output_dir=tmp_dir)
            save_suggest_recipes(report, overrides, output_dir=tmp_dir)

            # --- save_analysis_summary csv file ---
            with open(f"{tmp_dir}/simple_llm_decoder_quantization_error.csv") as f:
                csv_content = f.read()
            rows = list(csv.reader(csv_content.splitlines()))
            # 1 header + per-shard conv groups (7 projections each: wq/wk/wv/wo,
            # w1/w2/w3) + the model-level output_conv. Layers are bucketed into
            # num_sharding contiguous shards (n_layers >= num_sharding).
            self.assertEqual(len(rows), 1 + num_sharding * 7 + 1)
            self.assertEqual(
                rows[0],
                [
                    "group_name",
                    "avg_sqnr",
                    "median_sqnr",
                    "min_sqnr",
                    "max_sqnr",
                    "count",
                ],
            )
            print(f"Sensitivity analysis:\n{csv_content}")

            # --- save_suggest_recipes .py file (only written when sensitive layers exist) ---
            if overrides:
                with open(f"{tmp_dir}/simple_llm_decoder_suggest_recipe.py") as f:
                    py_content = f.read()
                # generated file must be valid Python
                try:
                    compile(py_content, "simple_llm_decoder_suggest_recipe.py", "exec")
                except SyntaxError as e:
                    self.fail(
                        f"Generated recipe file has syntax error: {e}\n{py_content}"
                    )
                self.assertIn("HOW TO USE THESE RECIPES", py_content)


class TestQNNFcb(TestQNN):
    def test_fcb_compiler_spec_preserves_targets(self):
        options = [
            generate_htp_compiler_spec(use_fp16=False),
            generate_htp_compiler_spec(use_fp16=True),
        ]
        compiler_specs = generate_qnn_executorch_compiler_spec(
            soc_model=[QcomChipset.SM8650, QcomChipset.SM8750],
            backend_options=options,
        )
        option = flatbuffer_to_option(compiler_specs[0].value)

        self.assertEqual(
            [target.soc_info.soc_model for target in option.target_options.targets],
            [QcomChipset.SM8650, QcomChipset.SM8750],
        )
        self.assertEqual(
            [
                target.backend_options[0].htp_options.precision
                for target in option.target_options.targets
            ],
            [option.htp_options.precision for option in options],
        )
        self.assertTrue(option.target_options.fcb_reference_weight_sharing)

    def test_fcb_rejects_invalid_target_configuration(self):
        htp = generate_htp_compiler_spec(use_fp16=False)
        cases = [
            ({"soc_model": [], "backend_options": []}, "must not be empty"),
            (
                {
                    "soc_model": [QcomChipset.SM8650, QcomChipset.SM8750],
                    "backend_options": [htp],
                },
                "equal-length",
            ),
            (
                {
                    "soc_model": [QcomChipset.SM8650, QcomChipset.SM8750],
                    "backend_options": [htp, generate_gpu_compiler_spec()],
                },
                "HTP",
            ),
            (
                {
                    "soc_model": [QcomChipset.SM8650, QcomChipset.SM8750],
                    "backend_options": [htp, htp],
                    "online_prepare": True,
                },
                "offline_prepare",
            ),
            (
                {"soc_model": QcomChipset.SM8650, "backend_options": [htp, htp]},
                "equal-length",
            ),
            (
                {
                    "soc_model": [QcomChipset.SM8650, QcomChipset.SM8750],
                    "backend_options": htp,
                },
                "equal-length",
            ),
        ]
        for kwargs, message in cases:
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(ValueError, message),
            ):
                generate_qnn_executorch_compiler_spec(**kwargs)

    def test_fcb_rejects_dlbc_with_reference_weight_sharing(self):
        htp = generate_htp_compiler_spec(use_fp16=False, use_dlbc=True)
        with self.assertRaisesRegex(ValueError, "DLBC"):
            generate_qnn_executorch_compiler_spec(
                soc_model=[QcomChipset.SM8650, QcomChipset.SM8750],
                backend_options=[htp, htp],
            )

    def test_fcb_single_target_remains_scalar(self):
        htp = generate_htp_compiler_spec(use_fp16=False)
        for soc_model, backend_options in (
            (QcomChipset.SM8650, htp),
            ([QcomChipset.SM8650], [htp]),
            (QcomChipset.SM8650, [htp]),
            ([QcomChipset.SM8650], htp),
        ):
            with self.subTest(soc_model=soc_model, backend_options=backend_options):
                option = flatbuffer_to_option(
                    generate_qnn_executorch_compiler_spec(
                        soc_model=soc_model, backend_options=backend_options
                    )[0].value
                )
                self.assertIsNone(option.target_options)
                self.assertEqual(
                    option.backend_options.backend_type,
                    QnnExecuTorchBackendType.kHtpBackend,
                )

    def test_fcb_manager_cache_is_keyed_by_soc(self):
        managers = [Mock(), Mock(), Mock()]
        for manager in managers:
            manager.InitBackend.return_value = Mock(value=0)

        with (
            patch.object(qnn_manager_lifecycle, "setup_qnn_sdk"),
            patch.object(qnn_manager_lifecycle, "disable_mkldnn_on_amd"),
            patch.object(
                qnn_manager_lifecycle.PyQnnManager,
                "QnnManager",
                side_effect=managers,
            ) as create,
        ):
            registry = qnn_manager_lifecycle.QnnManagerRegistry()
            first = registry.get_or_create_qnn_manager(
                QnnExecuTorchBackendType.kHtpBackend, b"first", QcomChipset.SM8650
            )
            second = registry.get_or_create_qnn_manager(
                QnnExecuTorchBackendType.kHtpBackend, b"second", QcomChipset.SM8750
            )
            third = registry.get_or_create_qnn_manager(
                QnnExecuTorchBackendType.kHtpBackend, b"third", QcomChipset.SM8650
            )

        self.assertEqual(create.call_count, 2)
        self.assertEqual(len(registry._registry), 2)
        self.assertIsNot(first, second)
        self.assertIs(first, third)

    def _get_weight_sharing_model(self):
        if self.enable_x86_64:
            self.skipTest("FCB reference-weight sharing requires an Android HTP target")
        if is_qnn_sdk_version_less_than("2.48"):
            self.skipTest("FCB reference-weight sharing requires QNN SDK 2.48")

        module, inputs = make_fcb_weight_sharing_model()
        soc_models = fcb_target_socs(self.chipset_table[TestQNN.soc_model])
        return module, inputs, soc_models

    def test_fcb_reference_weight_sharing_reduces_pte_size(self):
        module, inputs, soc_models = self._get_weight_sharing_model()
        shared = lower_fcb_weight_sharing_model(
            module,
            inputs,
            make_fcb_weight_sharing_specs(soc_models, True),
        )
        unshared = lower_fcb_weight_sharing_model(
            module,
            inputs,
            make_fcb_weight_sharing_specs(soc_models, False),
        )

        self.assertLess(len(shared.buffer), len(unshared.buffer))

    def test_fcb_reference_weight_sharing_e2e(self):
        module, inputs, soc_models = self._get_weight_sharing_model()
        executorch_program = lower_fcb_weight_sharing_model(
            module,
            inputs,
            make_fcb_weight_sharing_specs(soc_models, True),
        )

        self.verify_output(module, inputs, executorch_program)

    def test_fcb_dump_qnn_graph(self):
        if is_qnn_sdk_version_less_than("2.48"):
            self.skipTest("FCB requires QNN SDK 2.48")
        htp = generate_htp_compiler_spec(use_fp16=True)
        with tempfile.TemporaryDirectory() as dump_dir:
            compile_specs = generate_qnn_executorch_compiler_spec(
                soc_model=[QcomChipset.SM8650, QcomChipset.SM8750],
                backend_options=[htp, htp],
                dump_qnn_graph_path=dump_dir,
            )
            module = torch.nn.ReLU()
            inputs = (torch.randn(1, 3, 4, 4),)
            to_edge_transform_and_lower_to_qnn(
                module, inputs, compile_specs
            ).to_executorch()
            # Backend-agnostic across FCB targets, so only the first target's
            # compile supplies the dump.
            validate_dlc(f"{dump_dir}/forward_0.dlc")

    def _reset_active_registry(self):
        qnn_manager_lifecycle._current_qnn_managers.active_registry = None
        self.addCleanup(
            setattr,
            qnn_manager_lifecycle._current_qnn_managers,
            "active_registry",
            None,
        )

    def _fcb_specs(self):
        htp = generate_htp_compiler_spec(use_fp16=True)
        return generate_qnn_executorch_compiler_spec(
            soc_model=[QcomChipset.SM8650, QcomChipset.SM8750],
            backend_options=[htp, htp],
        )

    def _scalar_specs(self):
        return generate_qnn_executorch_compiler_spec(
            soc_model=QcomChipset.SM8750,
            backend_options=generate_htp_compiler_spec(use_fp16=True),
        )

    def test_fcb_context_creates_each_target_once_and_destroys_them(self):
        self._reset_active_registry()
        specs = self._fcb_specs()
        managers = [Mock(), Mock()]
        for manager in managers:
            manager.InitBackend.return_value = Mock(value=0)

        with patch.object(
            qnn_manager_lifecycle.PyQnnManager, "QnnManager", side_effect=managers
        ) as create:
            with qnn_manager_lifecycle.QnnManagerContext({"forward": specs}):
                first = qnn_manager_lifecycle.get_current_qnn_manager(
                    specs, QcomChipset.SM8650
                )
                second = qnn_manager_lifecycle.get_current_qnn_manager(
                    specs, QcomChipset.SM8750
                )
                self.assertIs(
                    first,
                    qnn_manager_lifecycle.get_current_qnn_manager(
                        specs, QcomChipset.SM8650
                    ),
                )

        self.assertEqual(create.call_count, 2)
        self.assertIs(first, managers[0])
        self.assertIs(second, managers[1])
        for manager in managers:
            manager.Destroy.assert_called_once_with()

    def test_fcb_manager_outside_context_is_not_retained(self):
        self._reset_active_registry()
        specs = self._scalar_specs()
        managers = [Mock(), Mock()]
        for manager in managers:
            manager.InitBackend.return_value = Mock(value=0)

        with patch.object(
            qnn_manager_lifecycle.PyQnnManager, "QnnManager", side_effect=managers
        ) as create:
            first = qnn_manager_lifecycle.get_current_qnn_manager(specs)
            second = qnn_manager_lifecycle.get_current_qnn_manager(specs)

        self.assertIsNot(first, second)
        self.assertEqual(create.call_count, 2)
        self.assertIsNone(qnn_manager_lifecycle._current_qnn_managers.active_registry)

    def test_fcb_context_restores_previous_registry_when_cleanup_fails(self):
        self._reset_active_registry()
        previous_registry = Mock()
        qnn_manager_lifecycle._current_qnn_managers.active_registry = previous_registry
        current_registry = Mock()
        current_registry.destroy_all.side_effect = RuntimeError("cleanup failed")

        with (
            patch.object(
                qnn_manager_lifecycle,
                "QnnManagerRegistry",
                return_value=current_registry,
            ),
            self.assertRaisesRegex(RuntimeError, "cleanup failed"),
        ):
            with qnn_manager_lifecycle.QnnManagerContext({}):
                self.assertIs(
                    qnn_manager_lifecycle._current_qnn_managers.active_registry,
                    current_registry,
                )

        self.assertIs(
            qnn_manager_lifecycle._current_qnn_managers.active_registry,
            previous_registry,
        )

    def test_fcb_destroy_all_raises_first_failure_and_logs_rest(self):
        registry = qnn_manager_lifecycle.QnnManagerRegistry()
        managers = [Mock(), Mock(), Mock()]
        first_error = RuntimeError("first cleanup failed")
        managers[0].Destroy.side_effect = first_error
        managers[2].Destroy.side_effect = ValueError("second cleanup failed")
        registry._registry = {
            "first": managers[0],
            "second": managers[1],
            "third": managers[2],
        }

        with (
            self.assertLogs(level="ERROR") as logs,
            self.assertRaises(RuntimeError) as raised,
        ):
            registry.destroy_all()

        self.assertIs(raised.exception, first_error)
        self.assertIn("second cleanup failed", logs.output[0])
        for manager in managers:
            manager.Destroy.assert_called_once_with()
        self.assertEqual(registry._registry, {})

    def test_fcb_lookup_rejects_unknown_target(self):
        with self.assertRaisesRegex(ValueError, "do not target SM8850"):
            qnn_manager_lifecycle.get_current_qnn_manager(
                self._fcb_specs(), QcomChipset.SM8850
            )

    def test_fcb_single_program_uses_multimethod_compiler(self):
        program = Mock()
        specs = self._fcb_specs()
        expected = PreprocessResult(processed_bytes=b"fcb", debug_handle_map={})

        with patch.object(
            QnnBackend,
            "preprocess_multimethod",
            return_value={DEFAULT_GRAPH_NAME: [expected]},
        ) as preprocess_multimethod:
            actual = QnnBackend.preprocess(program, specs)

        self.assertIs(actual, expected)
        preprocess_multimethod.assert_called_once_with(
            {DEFAULT_GRAPH_NAME: [program]},
            {DEFAULT_GRAPH_NAME: [specs]},
        )

    def test_fcb_to_backend_produces_dlc(self):
        def edge_program():
            torch.manual_seed(0)
            exported = torch.export.export(
                Conv2dSingle().eval(),  # noqa: F405
                (torch.ones(1, 1, 16, 16),),
                strict=True,
            )
            return to_edge(exported).exported_program()

        scalar = to_backend(QnnBackend.__name__, edge_program(), self._scalar_specs())
        fcb = to_backend(QnnBackend.__name__, edge_program(), self._fcb_specs())

        self.assertGreater(len(scalar.processed_bytes), 0)
        dlc_bytes = bytes(PyQnnManagerAdaptor.StripProtocol(fcb.processed_bytes))
        self.assertEqual(dlc_bytes[:4], b"PK\x03\x04")
        with ZipFile(io.BytesIO(dlc_bytes)) as dlc:
            members = dlc.namelist()
        self.assertEqual(
            sorted(name for name in members if name.startswith("htp.cache.")),
            ["htp.cache.sm8650.0", "htp.cache.sm8750.0"],
        )
        self.assertEqual(
            sum(name.startswith("htp.shared.weights.") for name in members), 1
        )

    def _preprocess_fcb_with_managers(self, managers):
        op_wrapper = Mock()
        op_wrapper.GetOpWrapper.return_value = Mock()
        with (
            patch(
                "executorch.backends.qualcomm.qnn_preprocess.get_current_qnn_manager",
                side_effect=managers,
            ),
            patch.object(QnnBackend, "_build_op_wrappers", return_value=[op_wrapper]),
        ):
            return QnnBackend.preprocess_multimethod(
                {DEFAULT_GRAPH_NAME: [Mock()]},
                {DEFAULT_GRAPH_NAME: [self._fcb_specs()]},
            )

    def _preprocess_scalar_with_manager(self, manager):
        op_wrapper = Mock()
        op_wrapper.GetOpWrapper.return_value = Mock()
        manager.GetGraphNames.return_value = [DEFAULT_GRAPH_NAME]
        with (
            patch(
                "executorch.backends.qualcomm.qnn_preprocess.get_current_qnn_manager",
                return_value=manager,
            ),
            patch.object(QnnBackend, "_build_op_wrappers", return_value=[op_wrapper]),
            patch(
                "executorch.backends.qualcomm.qnn_preprocess._get_partition_index",
                return_value=0,
            ),
        ):
            return QnnBackend.preprocess(Mock(), self._scalar_specs())

    def test_fcb_scalar_preprocess_releases_context_after_init_failure(self):
        manager = Mock()
        manager.InitContext.return_value = Mock(value=1)

        with self.assertRaisesRegex(RuntimeError, "initialize QNN context"):
            self._preprocess_scalar_with_manager(manager)

        manager.Compile.assert_not_called()
        manager.DestroyContext.assert_called_once_with()

    def test_fcb_scalar_preprocess_releases_context_after_compile_failure(self):
        manager = Mock()
        manager.InitContext.return_value = Mock(value=0)
        manager.Compile.side_effect = RuntimeError("compile failed")

        with self.assertRaisesRegex(RuntimeError, "compile failed"):
            self._preprocess_scalar_with_manager(manager)

        manager.DestroyContext.assert_called_once_with()

    def _fcb_managers(self, init_values):
        managers = [Mock() for _ in init_values]
        for manager, value in zip(managers, init_values):
            manager.InitContext.return_value = Mock(value=value)
        dlc_context = MagicMock()
        dlc_context.__enter__.return_value = Mock()
        managers[0].CreateDlc.return_value = dlc_context
        managers[0].GetDlcBinary.return_value = b"fcb"
        return managers, dlc_context

    def test_fcb_compile_releases_contexts_and_dlc(self):
        managers, dlc_context = self._fcb_managers([0, 0])

        result = self._preprocess_fcb_with_managers(managers)

        self.assertEqual(result[DEFAULT_GRAPH_NAME][0].processed_bytes, b"fcb")
        for manager in managers:
            manager.CompileToDlc.assert_called_once()
            manager.DestroyContext.assert_called_once_with()
        dlc_context.__exit__.assert_called_once()

    def test_fcb_compile_releases_resources_after_compile_failure(self):
        managers, dlc_context = self._fcb_managers([0, 0])
        managers[1].CompileToDlc.side_effect = RuntimeError("append failed")

        with self.assertRaisesRegex(RuntimeError, "append failed"):
            self._preprocess_fcb_with_managers(managers)

        for manager in managers:
            manager.DestroyContext.assert_called_once_with()
        dlc_context.__exit__.assert_called_once()

    def test_fcb_compile_releases_resources_after_init_failure(self):
        managers, dlc_context = self._fcb_managers([0, 1])

        with self.assertRaisesRegex(RuntimeError, "initialize QNN context"):
            self._preprocess_fcb_with_managers(managers)

        managers[0].CompileToDlc.assert_called_once()
        managers[1].CompileToDlc.assert_not_called()
        for manager in managers:
            manager.DestroyContext.assert_called_once_with()
        dlc_context.__exit__.assert_called_once()

    def test_fcb_debug_mapping_built_after_wrappers(self):
        node = Mock(op="call_function", meta={DEBUG_HANDLE_KEY: 7})
        program = Mock()
        program.graph.nodes = [node]
        specs = generate_qnn_executorch_compiler_spec(
            soc_model=QcomChipset.SM8750,
            backend_options=generate_htp_compiler_spec(use_fp16=True),
            dump_intermediate_outputs=True,
        )

        def build_op_wrappers(*_args):
            node.meta[QCOM_TENSOR_NAME] = ["tensor_0"]
            return b"ctx"

        with (
            patch(
                "executorch.backends.qualcomm.qnn_preprocess.get_current_qnn_manager",
                return_value=Mock(),
            ),
            patch.object(
                QnnBackend, "_build_op_wrappers", side_effect=build_op_wrappers
            ),
        ):
            result = QnnBackend.preprocess_multimethod(
                {DEFAULT_GRAPH_NAME: [program]},
                {DEFAULT_GRAPH_NAME: [specs]},
            )

        self.assertEqual(
            result[DEFAULT_GRAPH_NAME][0].debug_handle_map, {"tensor_0": (7,)}
        )


def setup_environment():
    parser = setup_common_args_and_variables()

    parser.add_argument(
        "-r",
        "--executorch_root",
        help="Root location of current repo",
        type=str,
    )
    parser.add_argument(
        "-a",
        "--artifact_dir",
        help="Location for putting generated artifacts",
        type=str,
    )
    parser.add_argument(
        "-i",
        "--image_dataset",
        help="Location for imagenet dataset",
        type=str,
    )
    parser.add_argument(
        "--qa_dataset",
        help="Location for QA dataset",
        type=str,
    )
    parser.add_argument(
        "--sentence_dataset",
        help="Location for sentence dataset",
        type=str,
    )
    parser.add_argument(
        "-p",
        "--pretrained_weight",
        help="Location for pretrained weighting",
        default="",
        type=str,
    )
    parser.add_argument(
        "-n",
        "--model_name",
        help="Input the model to export",
        type=str,
    )
    parser.add_argument(
        "-e",
        "--error_only",
        help="Emit log only when error happened",
        action="store_true",
    )
    parser.add_argument(
        "--oss_repo",
        help="Path to open source software model repository",
        type=str,
    )
    parser.add_argument(
        "-d",
        "--op_package_dir",
        help="Path to operator package which generates from qnn-op-package-generator",
        default="",
        type=str,
    )
    parser.add_argument(
        "--llama_artifacts",
        help="A folder that contains: weight, tokenizer, and params.",
        type=str,
    )
    parser.add_argument(
        "--static_llm_eval_method",
        help="Methods for Static LLM evaluation.",
        choices=["wikitext_ppl", "hellaswag_acc_norm", "sqnr"],
        type=str,
    )
    parser.add_argument(
        "-F",
        "--use_fp16",
        help="If specified, will run in fp16 precision and discard ptq setting",
        action="store_true",
        default=False,
    )

    args, ns_args = parser.parse_known_args(namespace=unittest)
    TestQNN.host = args.host
    TestQNN.device = args.device
    TestQNN.soc_model = args.soc_model
    TestQNN.build_folder = args.build_folder
    TestQNN.executorch_root = args.executorch_root
    TestQNN.artifact_dir = args.artifact_dir
    TestQNN.image_dataset = args.image_dataset
    TestQNN.qa_dataset = args.qa_dataset
    TestQNN.sentence_dataset = args.sentence_dataset
    TestQNN.pretrained_weight = args.pretrained_weight
    TestQNN.model_name = args.model_name
    TestQNN.online_prepare = args.online_prepare
    TestQNN.profile_level = args.profile_level
    TestQNN.error_only = args.error_only
    TestQNN.oss_repo = args.oss_repo
    TestQNN.shared_buffer = args.shared_buffer
    TestQNN.enable_x86_64 = args.enable_x86_64
    TestQNN.compile_only = args.compile_only
    TestQNN.pre_gen_pte = args.pre_gen_pte
    TestQNN.llama_artifacts = args.llama_artifacts
    TestQNN.op_package_dir = args.op_package_dir
    TestQNN.target = args.target
    TestQNN.backend = args.backend
    TestQNN.static_llm_eval_method = args.static_llm_eval_method
    TestQNN.direct_build_folder = args.direct_build_folder
    TestQNN.use_fp16 = args.use_fp16
    TestQNN.seed = args.seed

    return sys.argv[:1] + ns_args


if __name__ == "__main__":
    ut_args = setup_environment()
    unittest.main(argv=ut_args)
