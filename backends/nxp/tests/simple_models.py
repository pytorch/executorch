# Copyright 2024-2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
from typing import Callable, Collection, Union

import torch
from torch import nn


class Conv1dModule(torch.nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 8,
        kernel_size: Union[int, tuple[int]] = 3,
        stride: Union[int, tuple[int]] = 2,
        padding: Union[str, int, tuple[int]] = 0,
        dilation: Union[int, tuple[int]] = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()

        self.conv = torch.nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
            groups=groups,
        )

    def forward(self, x):
        return self.conv(x)


class ConvTranspose1dModule(torch.nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 8,
        kernel_size: Union[int, tuple[int]] = 3,
        stride: Union[int, tuple[int]] = 1,
        padding: Union[int, tuple[int]] = 0,
        output_padding: Union[int, tuple[int]] = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: Union[int, tuple[int]] = 1,
    ):
        super().__init__()

        self.conv_transp = torch.nn.ConvTranspose1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
            dilation=dilation,
        )

    def forward(self, x):
        return self.conv_transp(x)


class Conv2dModule(torch.nn.Module):
    def __init__(
        self,
        bias: bool = True,
        dilation: Union[int, tuple[int, int]] = 1,
        in_channels: int = 4,
        kernel_size: Union[int, tuple[int, int]] = 3,
        out_channels: int = 8,
        padding: Union[str, int, Collection[int]] = 0,
        stride: Union[int, tuple[int, int]] = 2,
        group: int = 1,
    ):
        super().__init__()

        self.conv = torch.nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
            groups=group,
        )

    def forward(self, x):
        return self.conv(x)


class Conv2dTransposedModule(torch.nn.Module):
    def __init__(
        self,
        bias: bool = True,
        dilation: Union[int, tuple[int, int]] = 1,
        in_channels: int = 4,
        kernel_size: Union[int, tuple[int, int]] = 3,
        out_channels: int = 8,
        padding: Union[int, Collection[int]] = 0,
        output_padding: Union[int, tuple[int, int]] = 0,
        stride: Union[int, tuple[int, int]] = 2,
        groups: int = 1,
    ):
        super().__init__()

        self.conv_transp = torch.nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            dilation=dilation,
            bias=bias,
            groups=groups,
        )

    def forward(self, x):
        return self.conv_transp(x)


class Conv3dModule(torch.nn.Module):
    def __init__(
        self,
        bias: bool = True,
        dilation: Union[int, tuple[int, int]] = 1,
        in_channels: int = 4,
        kernel_size: Union[int, tuple[int, int]] = 3,
        out_channels: int = 8,
        padding: Union[str, int, Collection[int]] = 0,
        stride: Union[int, tuple[int, int]] = 2,
        group: int = 1,
    ):
        super().__init__()

        self.conv = torch.nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
            groups=group,
        )

    def forward(self, x):
        return self.conv(x)


class Conv2dAndMaxPool2DModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = torch.nn.Conv2d(
            in_channels=8, out_channels=32, kernel_size=5, bias=True
        )
        self.maxpool = torch.nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        return self.maxpool(x)


class SoftmaxModule(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.softmax = torch.nn.Softmax(dim=dim)

    def forward(self, x):
        return self.softmax(x)


class SoftmaxConvModule(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()

        self.conv = Conv2dModule()
        self.softmax = SoftmaxModule(dim=dim)

    def forward(self, x):
        x = self.conv(x)
        return self.softmax(x)


class ConvWithSigmoid(torch.nn.Module):
    def __init__(self, conv_in_channels: int = 3):
        super().__init__()
        self.block = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_channels=conv_in_channels,
                out_channels=3,
                kernel_size=(2, 2),
                stride=(2, 2),
            ),
            torch.nn.Sigmoid(),
        )

    def forward(self, x):
        return self.block(x)


class LinearModule(torch.nn.Module):
    def __init__(self, bias: bool, in_features: int = 32, out_features: int = 16):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        return self.linear(x)


class SliceTensorModule(torch.nn.Module):
    def __init__(self, dims, starts, ends):
        super().__init__()
        self.dims = dims
        self.starts = starts
        self.ends = ends

    def do_slice(self, x):
        slices = [slice(None)] * x.dim()
        for i, dim in enumerate(self.dims):
            slices[dim] = slice(self.starts[i], self.ends[i])
        return x[tuple(slices)]

    def forward(self, x):
        x = self.do_slice(x)

        return x


class HardTanhModule(torch.nn.Module):
    def __init__(self, min_val, max_val, inplace=True):
        super().__init__()
        self.hardtanh = torch.nn.Hardtanh(
            min_val=min_val, max_val=max_val, inplace=inplace
        )

    def forward(self, x):
        return self.hardtanh(x)


class SliceTensorConvModule(torch.nn.Module):
    def __init__(self, dims, starts, ends, in_channels, out_channels):
        super().__init__()
        self.conv = Conv2dModule(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.slice = SliceTensorModule(dims, starts, ends)

    def forward(self, x):
        x = self.conv(x)
        x = self.slice(x)

        return x


class AddmmModule(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int = 7,
        alpha: float | None = None,
        beta: float | None = None,
        bias_shape=None,
    ):
        if bias_shape is None:
            bias_shape = (out_channels,)
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(in_channels, out_channels))
        self.bias = torch.nn.Parameter(torch.empty(bias_shape))
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in)
        torch.nn.init.uniform_(self.bias, -bound, bound)
        self.eval()

        self.kwargs = {}
        if alpha is not None:
            self.kwargs["alpha"] = alpha
        if beta is not None:
            self.kwargs["beta"] = beta

    def forward(self, x):
        return torch.addmm(self.bias, x, self.weight, **self.kwargs)


class MmModule(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 7):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(in_channels, out_channels))
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.eval()

    def forward(self, x):
        return torch.mm(x, self.weight)


class LinearSoftmaxModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.linear = torch.nn.Linear(12, 10)
        self.softmax = torch.nn.Softmax(1)

    def forward(self, x):
        x = self.linear(x)
        x = self.softmax(x)

        return x


class ConvFCSoftmaxModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = torch.nn.Conv2d(4, 64, 2, bias=False)
        self.fc = torch.nn.Linear(1024, 10)
        self.softmax = torch.nn.Softmax(1)

    def forward(self, x):
        x = self.conv(x)
        x = torch.reshape(x, (-1, 1024))
        x = self.fc(x)
        x = self.softmax(x)

        return x


class ConvFCFCSoftmaxModuleWithoutReshape(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = torch.nn.Conv2d(4, 5, 2, bias=False)
        self.fc1 = torch.nn.Linear(32, 16)
        self.fc2 = torch.nn.Linear(16, 8)
        self.softmax = torch.nn.Softmax(1)

    def forward(self, x):
        x = self.conv(x)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.softmax(x)

        return x


class PadModule(torch.nn.Module):
    def __init__(
        self,
        paddings: Collection[int],
        mode: str = "constant",
        value: float | None = None,
    ):
        super().__init__()
        self.paddings = tuple(paddings)
        self.mode = mode
        self.value = value

    def forward(self, x):
        if self.mode == "constant":
            return torch.nn.functional.pad(x, self.paddings, self.mode, self.value)
        elif self.mode == "reflect":
            return torch.nn.functional.pad(x, self.paddings, self.mode)
        else:
            raise ValueError("Unsupported pad mode.")


class PadConvModule(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        paddings: Collection[int],
        mode: str = "constant",
        value: float | None = None,
    ):
        super().__init__()
        self.pad = PadModule(paddings, mode, value)
        self.conv = Conv2dModule(in_channels=in_channels)

    def forward(self, x):
        x = self.pad(x)
        return self.conv(x)


class MaxPool2dModule(torch.nn.Module):
    def __init__(self, padding=0, kernel_size=3, stride=2):
        super().__init__()

        self.max_pool2d = torch.nn.MaxPool2d(
            kernel_size=kernel_size, stride=stride, padding=padding, dilation=1
        )

    def forward(self, x):
        return self.max_pool2d(x)


class MaxPool2dConvModule(torch.nn.Module):
    def __init__(self, padding=0):
        super().__init__()

        self.conv = Conv2dModule()
        self.max_pool2d = torch.nn.MaxPool2d(
            kernel_size=3, stride=2, padding=padding, dilation=1
        )

    def forward(self, x):
        x = self.conv(x)
        return self.max_pool2d(x)


class AvgPool2dModule(torch.nn.Module):
    def __init__(self, count_include_pad=True, padding=0, kernel_size=3, stride=2):
        super().__init__()

        self.avg_pool = torch.nn.AvgPool2d(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            count_include_pad=count_include_pad,
        )

    def forward(self, x):
        return self.avg_pool(x)


class AvgPool2dConvModule(torch.nn.Module):
    def __init__(self, count_include_pad, padding=0):
        super().__init__()

        self.conv = Conv2dModule()
        self.avg_pool = torch.nn.AvgPool2d(
            kernel_size=3,
            stride=1,
            padding=padding,
            count_include_pad=count_include_pad,
        )

    def forward(self, x):
        x = self.conv(x)
        return self.avg_pool(x)


class AdaptiveAvgPool1dModule(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()

        self.adaptive_avg_pool = torch.nn.AdaptiveAvgPool1d(output_size=output_size)

    def forward(self, x):
        return self.adaptive_avg_pool(x)


class AdaptiveAvgPool2dModule(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()

        self.adaptive_avg_pool = torch.nn.AdaptiveAvgPool2d(output_size=output_size)

    def forward(self, x):
        return self.adaptive_avg_pool(x)


class AdaptiveAvgPool2dConvModule(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()

        self.conv = Conv2dModule(padding=1)
        self.adaptive_avg_pool = torch.nn.AdaptiveAvgPool2d(output_size=output_size)

    def forward(self, x):
        x = self.conv(x)
        return self.adaptive_avg_pool(x)


class AdaptiveAvgPool2dConvMeanDimModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = Conv2dModule()
        self.adaptive_avg_pool = torch.nn.AdaptiveAvgPool2d(output_size=(1, 1))

    def forward(self, x):
        x = self.conv(x)
        x = self.adaptive_avg_pool(x)
        return x


class ReLUModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.relu = torch.nn.ReLU()

    def forward(self, x):
        return self.relu(x)


class Conv2dWithActivation(torch.nn.Module):
    def __init__(
        self,
        activation: torch.nn.Module | Callable,
        in_channels: int = 3,
        out_channels: int = 64,
    ):
        super().__init__()

        self.conv = torch.nn.Conv2d(
            in_channels=in_channels, out_channels=out_channels, kernel_size=(3, 3)
        )
        self.activation = activation

    def forward(self, x):
        x = self.conv(x)
        return self.activation(x)


class Conv2dReLUModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = torch.nn.Conv2d(4, 64, 2, bias=False)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        return self.relu(x)


class Conv2dPermuteModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 64, 2, bias=False)

    def forward(self, x):
        x = self.conv(x)
        return torch.permute(x, [0, 2, 1, 3])


class Conv2dReLUMaxPoolModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 64, 2, bias=False)
        self.relu = torch.nn.ReLU()
        self.pool = torch.nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return self.pool(x)


class BatchNormModule(torch.nn.Module):
    def __init__(
        self, input_rank: int, num_features: int, affine: bool = True, eps: float = 1e-5
    ):
        super().__init__()
        match input_rank - 2:
            case 0 | 1:
                self.batch_norm = nn.BatchNorm1d(num_features, eps, affine=affine)
            case 2:
                self.batch_norm = nn.BatchNorm2d(num_features, eps, affine=affine)
            case 3:
                self.batch_norm = nn.BatchNorm3d(num_features, eps, affine=affine)
            case _:
                raise ValueError(f"Unsupported rank {input_rank}")
        self.eval()

    def forward(self, x):
        return self.batch_norm(x)


class ConvBatchNormModule(torch.nn.Module):
    def __init__(
        self,
        bias: bool,
        input_rank: int,
        num_features: int,
        transposed_conv: bool = False,
        bn_affine: bool = True,
        eps: float = 1e-5,
    ):
        super().__init__()

        if (input_rank == 2 or input_rank == 3) and not transposed_conv:
            self.conv = torch.nn.Conv1d(
                in_channels=num_features,
                out_channels=num_features,
                kernel_size=3,
                bias=bias,
            )
        elif input_rank == 4 and not transposed_conv:
            self.conv = torch.nn.Conv2d(
                in_channels=num_features,
                out_channels=num_features,
                kernel_size=3,
                bias=bias,
            )
        elif input_rank == 5 and not transposed_conv:
            self.conv = torch.nn.Conv3d(
                in_channels=num_features,
                out_channels=num_features,
                kernel_size=3,
                bias=bias,
            )
        elif (input_rank == 2 or input_rank == 3) and transposed_conv:
            self.conv = torch.nn.ConvTranspose1d(
                in_channels=num_features,
                out_channels=num_features,
                kernel_size=3,
                bias=bias,
            )
        elif input_rank == 4 and transposed_conv:
            self.conv = torch.nn.ConvTranspose2d(
                in_channels=num_features,
                out_channels=num_features,
                kernel_size=3,
                bias=bias,
            )
        elif input_rank == 5 and transposed_conv:
            self.conv = torch.nn.ConvTranspose3d(
                in_channels=num_features,
                out_channels=num_features,
                kernel_size=3,
                bias=bias,
            )
        else:
            raise ValueError(f"Unsupported rank {input_rank}")

        self.batch_norm = BatchNormModule(input_rank, num_features, bn_affine, eps)
        self.eval()

    def forward(self, x):
        x = self.conv(x)
        return self.batch_norm(x)


class LinearBatchNormModule(torch.nn.Module):
    def __init__(
        self,
        bias: bool,
        input_rank: int,
        fc_in_features: int,
        fc_out_features: int,
        bn_in_features: int,
        bn_affine: bool = True,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.linear = torch.nn.Linear(fc_in_features, fc_out_features, bias=bias)

        if input_rank == 2:
            bn_in_features = fc_out_features

        self.batch_norm = BatchNormModule(input_rank, bn_in_features, bn_affine, eps)
        self.eval()

    def forward(self, x):
        x = self.linear(x)
        return self.batch_norm(x)


class MulTensorModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(x, y):
        return x * y


class MulTensorConstantModule(torch.nn.Module):
    """Multiplies the input by a constant tensor. The constant is the first or the second operand."""

    def __init__(self, constant_shape, constant_first: bool = False):
        super().__init__()
        self.constant_first = constant_first
        self.register_buffer("constant", torch.rand(constant_shape) + 0.5)

    def forward(self, x):
        if self.constant_first:
            return self.constant * x
        return x * self.constant


class MaxPoolMulTensorModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.max_pool2d = torch.nn.MaxPool2d(
            kernel_size=1
        )  # No-op, but it enforces the channels first format.

    def forward(self, x, y):
        x = self.max_pool2d(x)
        return x * y


class MulTensorOneInputModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(x):
        return x * x


class AddTensorModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(x, y):
        return x + y


class MaxPoolAddTensorModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.max_pool2d = torch.nn.MaxPool2d(
            kernel_size=1
        )  # No-op, but it enforces the channels first format.

    def forward(self, x, y):
        x = self.max_pool2d(x)
        return x + y


class AddTensorOneInputModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(x):
        return x + x


class SubTensorModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(x, y):
        return x - y


class AddSubTensorModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(x, y):
        return x + y, x - y


class MaxPoolSubTensorModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.max_pool2d = torch.nn.MaxPool2d(
            kernel_size=1
        )  # No-op, but it enforces the channels first format.

    def forward(self, x, y):
        x = self.max_pool2d(x)
        return x - y


class SubTensorOneInputModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(x):
        return x - x


class MeanDimLinearModule(torch.nn.Module):
    def __init__(self, dim, keepdim):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim
        self.linear = torch.nn.Linear(32, 16)

    def forward(self, x):
        x = self.linear(x)
        return torch.mean(x, dim=self.dim, keepdim=self.keepdim)


class MeanDimConvModule(torch.nn.Module):
    def __init__(self, dim, keepdim, out_channels=8):
        super().__init__()
        self.conv = Conv2dModule(stride=1, padding=1, out_channels=out_channels)
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x):
        x = self.conv(x)
        return torch.mean(x, dim=self.dim, keepdim=self.keepdim)


def get_activation(activation, inplace):
    match activation:
        case "relu":
            return nn.ReLU(inplace=inplace)
        case "relu_hardtanh":
            return nn.Hardtanh(inplace=inplace, min_val=0.0, max_val=float("inf"))
        case "relu6":
            return nn.ReLU6(inplace=inplace)
        case "tanh":
            if inplace:
                return torch.tanh
            else:
                return torch.tanh_
        case "sigmoid":
            return nn.Sigmoid()
        case _:
            raise ValueError


class LinearActivationModule(torch.nn.Module):
    def __init__(
        self, activation: str, inplace: bool, in_channels: int, mode: str = "linear"
    ):
        super().__init__()
        self.mode = mode.lower()
        assert self.mode in [
            "linear",
            "addmm",
            "mm",
        ], "Mode must be 'linear', 'addmm', or 'mm'"

        if self.mode == "linear":
            self.linear = torch.nn.Linear(in_channels, in_channels)
        else:
            # Manual weight and bias for addmm/mm
            self.weight = torch.nn.Parameter(torch.empty(in_channels, in_channels))
            self.bias = torch.nn.Parameter(torch.empty(in_channels))
            torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)

        self.activation = get_activation(activation, inplace)
        self.eval()

    def forward(self, x):
        if self.mode == "linear":
            x = self.linear(x)
        if self.mode == "addmm":
            x = torch.addmm(self.bias, x, self.weight)
        elif self.mode == "mm":
            x = torch.mm(x, self.weight)
        return self.activation(x)


class ConvActivationModule(torch.nn.Module):
    def __init__(self, activation: str, inplace: bool, in_channels: int):
        super().__init__()

        self.conv = Conv2dModule(in_channels=in_channels)
        self.activation = get_activation(activation, inplace)
        self.eval()

    def forward(self, x):
        x = self.conv(x)
        return self.activation(x)


class GRUModel(nn.Module):
    def __init__(self, num_layers=1):
        super().__init__()
        self.gru = torch.nn.GRU(8, 8, num_layers=num_layers)

    def forward(self, input_):
        # `input_` has shape [sequence_length, batch_size, input_size] ([8, 1, 8])
        return self.gru(
            input_, None
        )  # The initial hidden is `None`, which will result in a `Zeros` node being added.


class SplitWithSize(torch.nn.Module):
    def __init__(self, split_size, dim):
        super().__init__()
        self.split_size = split_size
        self.dim = dim

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return torch.split(x, self.split_size, self.dim)


class SplitWithSections(torch.nn.Module):
    def __init__(self, sections, dim):
        super().__init__()
        self.sections = sections
        self.dim = dim

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return torch.split(x, self.sections, self.dim)


class MiniConvNetWithRegressionHead(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = Conv2dModule(in_channels=3, out_channels=16, stride=1, padding=1)
        self.relu = torch.nn.ReLU()
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.conv2 = Conv2dModule(in_channels=16, out_channels=32, stride=1, padding=1)
        self.relu2 = torch.nn.ReLU()
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.linear = torch.nn.Linear(32 * 8 * 8, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool(x)
        x = x.flatten()
        x = self.linear(x)
        return x


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.sequential = torch.nn.Sequential(
            torch.nn.Linear(1, 10),
            torch.nn.ReLU(),
            torch.nn.Linear(10, 10),
            torch.nn.ReLU(),
            torch.nn.Linear(10, 1),
        )

    def forward(self, x):
        return self.sequential(x)


class UnsqueezeAddModel(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        return torch.unsqueeze(x + y, self.dim)


class LinearPReLUModule(torch.nn.Module):
    def __init__(self, in_features, out_features, num_parameters=1):
        super().__init__()

        self.linear = nn.Linear(in_features=in_features, out_features=out_features)
        self.prelu = torch.nn.PReLU(num_parameters)
        # Initialize the weight alpha with random values to simulate learned model with non-constant data
        torch.nn.init.uniform(self.prelu.weight, -1.0, 1.0)

    def forward(self, x):
        x = self.linear(x)
        return self.prelu(x)


class PReLUModule(torch.nn.Module):
    def __init__(self, num_parameters=1):
        super().__init__()

        self.prelu = torch.nn.PReLU(num_parameters)
        # Initialize the weight alpha with random values to simulate learned model with non-constant data
        torch.nn.init.uniform(self.prelu.weight, -1.0, 1.0)

    def forward(self, x):
        return self.prelu(x)


class ConvPReLUModule(torch.nn.Module):
    def __init__(self, in_channels, num_parameters=1):
        super().__init__()

        self.conv = Conv2dModule(
            in_channels=in_channels, out_channels=in_channels, stride=1, padding=1
        )
        self.prelu = torch.nn.PReLU(num_parameters)
        # Initialize the weight alpha with random values to simulate learned model with non-constant data
        torch.nn.init.uniform(self.prelu.weight, -1.0, 1.0)

    def forward(self, x):
        x = self.conv(x)
        return self.prelu(x)


class TwoPartitionPReLUModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.prelu = torch.nn.PReLU()

    def forward(self, x, divisor):
        # partition 1
        x = self.prelu(x)

        # `div` with non-static divisor is not supported in Neutron
        x = torch.div(x, divisor)

        # partition 2
        x = self.prelu(x)
        return x


class SqueezeAddModel(torch.nn.Module):
    def __init__(self, dim=None):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        if self.dim is None:
            return torch.squeeze(x + y)
        else:
            return torch.squeeze(x + y, self.dim)


class StaticDivLinearModel(torch.nn.Module):
    def __init__(self, in_channels=8, out_channels=8, divisor=1):
        super().__init__()
        self.linear = torch.nn.Linear(in_channels, out_channels)
        self.divisor = divisor

    def forward(self, x):
        x = self.linear(x)
        return x / self.divisor


class NonstaticDivLinearModel(torch.nn.Module):
    def __init__(self, in_channels=8, out_channels=8):
        super().__init__()
        self.linear = torch.nn.Linear(in_channels, out_channels)

    def forward(self, x, divisor):
        x = self.linear(x)
        return x / divisor


class AddScalarModule(torch.nn.Module):
    def __init__(self, scalar: float | int = 2.0):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        return x + self.scalar


class MulScalarModule(torch.nn.Module):
    def __init__(self, scalar: float | int = 2.0):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        return x * self.scalar


class SubScalarModule(torch.nn.Module):
    def __init__(self, scalar: float | int = 2.0):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        return x - self.scalar


class BatchMatMulModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return torch.bmm(x, y)


class BatchMatMulMaxPoolModel(torch.nn.Module):

    @staticmethod
    def noop_max_pool_1d(x):
        """Call `torch.max_pool1d` that is a NoOp, but it enforces the ChannelsFirst format in the `NodeFormatInference`."""
        return torch.max_pool1d(x, kernel_size=1)

    def forward(self, x, y):
        x = torch.bmm(x, y)
        x = self.noop_max_pool_1d(x)
        return x


class MaximumModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(x, y):
        return torch.maximum(x, y)


class MaxPoolMaximumModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.max_pool2d = torch.nn.MaxPool2d(
            kernel_size=1
        )  # No-op, but it enforces the channels first format.

    def forward(self, x, y):
        x = self.max_pool2d(x)
        return torch.maximum(x, y)


class MinimumModule(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def forward(x, y):
        return torch.minimum(x, y)


class MaxPoolMinimumModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.max_pool2d = torch.nn.MaxPool2d(
            kernel_size=1
        )  # No-op, but it enforces the channels first format.

    def forward(self, x, y):
        x = self.max_pool2d(x)
        return torch.minimum(x, y)


class LinearHardswishModule(torch.nn.Module):
    def __init__(self, in_features, out_features, inplace=False):
        super().__init__()

        self.linear = nn.Linear(in_features=in_features, out_features=out_features)
        self.hardswish = torch.nn.Hardswish(inplace=inplace)

    def forward(self, x):
        x = self.linear(x)
        return self.hardswish(x)


class HardswishModule(torch.nn.Module):
    def __init__(self, inplace=False):
        super().__init__()

        self.hardswish = torch.nn.Hardswish(inplace=inplace)

    def forward(self, x):
        return self.hardswish(x)


class ConvHardswishModule(torch.nn.Module):
    def __init__(self, in_channels, inplace=False):
        super().__init__()

        self.conv = Conv2dModule(
            in_channels=in_channels, out_channels=in_channels, stride=1, padding=1
        )
        self.hardswish = torch.nn.Hardswish(inplace=inplace)

    def forward(self, x):
        x = self.conv(x)
        return self.hardswish(x)
