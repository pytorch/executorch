# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit boundary-permutation helpers for channels-last model I/O.

Unlike PyTorch ``memory_format=torch.channels_last`` (which relies on tensor
``dim_order`` and only exists for rank-4 tensors), these helpers change the
logical tensor shapes at the model boundary to contiguous ``(N, *spatial, C)``
and insert explicit ``permute`` ops around the original module's ``forward``.

When paired with ``get_fused_quant_passes(channels_last=True)``, the boundary
permutes cancel against ``ToChannelsLast`` so channels-last regions run with no
initial or final transposes, for any spatial rank (3-D ``NLC``, 4-D ``NHWC``,
5-D ``NDHWC``). Both the returned module and the returned inputs share the same
permuted contract, preserving ``model(*inputs) == pte(*inputs)``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any, overload, TypeVar

import torch
from torch import nn

_ModuleT = TypeVar("_ModuleT", bound=nn.Module)
_Sample = tuple[Any, ...]


def channels_last_perm(ndim: int) -> tuple[int, ...]:
    """Permutation moving channel dim 1 to the innermost axis: ``(0, 2, ..., ndim-1, 1)``."""
    if ndim < 3:
        raise ValueError(
            f"channels-last layout requires rank >= 3 (N, C, *spatial), got rank {ndim}"
        )
    return (0, *range(2, ndim), 1)


def inverse_perm(perm: Sequence[int]) -> tuple[int, ...]:
    """Return the inverse of permutation ``perm``."""
    ndim = len(perm)
    if sorted(perm) != list(range(ndim)):
        raise ValueError(f"Expected a permutation of 0..{ndim - 1}, got {tuple(perm)}")
    inv = [0] * ndim
    for new_axis, old_axis in enumerate(perm):
        inv[old_axis] = new_axis
    return tuple(inv)


def _permute_tensor(tensor: torch.Tensor, perm: Sequence[int]) -> torch.Tensor:
    if tensor.ndim != len(perm):
        raise ValueError(
            f"Permutation {tuple(perm)} does not match tensor rank {tensor.ndim} "
            f"(shape {tuple(tensor.shape)})"
        )
    return tensor.permute(*perm).contiguous()


def _resolve_input_perms(
    sample: _Sample,
    inputs: bool | Sequence[int],
) -> dict[int, tuple[int, ...]]:
    if isinstance(inputs, bool):
        if not inputs:
            return {}
        return {
            i: channels_last_perm(arg.ndim)
            for i, arg in enumerate(sample)
            if isinstance(arg, torch.Tensor) and arg.ndim >= 3
        }
    perms: dict[int, tuple[int, ...]] = {}
    for index in inputs:
        if index < 0 or index >= len(sample):
            raise IndexError(
                f"Input index {index} out of range for {len(sample)} positional inputs"
            )
        arg = sample[index]
        if not isinstance(arg, torch.Tensor):
            raise TypeError(
                f"Input index {index} is {type(arg).__name__}, expected torch.Tensor"
            )
        perms[index] = channels_last_perm(arg.ndim)
    return perms


def _permute_sample(
    sample: _Sample,
    input_perms: Mapping[int, Sequence[int]],
) -> _Sample:
    out = list(sample)
    for index, perm in input_perms.items():
        if index < 0 or index >= len(out):
            raise IndexError(
                f"Input index {index} out of range for {len(out)} positional inputs"
            )
        arg = out[index]
        if not isinstance(arg, torch.Tensor):
            raise TypeError(
                f"Input index {index} is {type(arg).__name__}, expected torch.Tensor"
            )
        out[index] = _permute_tensor(arg, perm)
    return tuple(out)


class _PermuteInputsPreHook:
    def __init__(self, inverse_input_perms: dict[int, tuple[int, ...]]) -> None:
        self.inverse_input_perms = inverse_input_perms

    def __call__(self, module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        if not self.inverse_input_perms:
            return args
        out = list(args)
        for index, perm in self.inverse_input_perms.items():
            if index >= len(out):
                raise IndexError(
                    f"Input index {index} out of range for {len(out)} positional inputs"
                )
            arg = out[index]
            if not isinstance(arg, torch.Tensor):
                raise TypeError(
                    f"Input index {index} is {type(arg).__name__}, expected torch.Tensor"
                )
            if arg.ndim != len(perm):
                raise ValueError(
                    f"Input {index} has rank {arg.ndim} (shape {tuple(arg.shape)}), "
                    f"expected rank {len(perm)}"
                )
            out[index] = arg.permute(*perm)
        return tuple(out)


class _PermuteOutputsHook:
    def __init__(self, output_perms: dict[int, tuple[int, ...]]) -> None:
        self.output_perms = output_perms

    def __call__(self, module: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
        if not self.output_perms:
            return output
        if isinstance(output, torch.Tensor):
            for index in self.output_perms:
                if index != 0:
                    raise IndexError(
                        f"Output index {index} out of range for single tensor output"
                    )
            perm = self.output_perms[0]
            if output.ndim != len(perm):
                raise ValueError(
                    f"Output 0 has rank {output.ndim} (shape {tuple(output.shape)}), "
                    f"expected rank {len(perm)}"
                )
            return output.permute(*perm)
        if isinstance(output, (tuple, list)):
            items = list(output)
            for index, perm in self.output_perms.items():
                if index < 0 or index >= len(items):
                    raise IndexError(
                        f"Output index {index} out of range for {len(items)} outputs"
                    )
                item = items[index]
                if not isinstance(item, torch.Tensor):
                    raise TypeError(
                        f"Output index {index} is {type(item).__name__}, "
                        "expected torch.Tensor"
                    )
                if item.ndim != len(perm):
                    raise ValueError(
                        f"Output {index} has rank {item.ndim} "
                        f"(shape {tuple(item.shape)}), expected rank {len(perm)}"
                    )
                items[index] = item.permute(*perm)
            return tuple(items) if isinstance(output, tuple) else items
        raise TypeError(
            f"Unsupported model output type {type(output).__name__} for output_perms"
        )


class _ChannelsLastOutputsHook:
    def __init__(self, outputs: bool | tuple[int, ...]) -> None:
        self.outputs = outputs

    def _permute_one(self, item: Any, index: int, strict: bool) -> Any:
        if not isinstance(item, torch.Tensor):
            if strict:
                raise TypeError(
                    f"Output index {index} is {type(item).__name__}, "
                    "expected torch.Tensor"
                )
            return item
        if item.ndim < 3:
            if strict:
                raise ValueError(
                    f"Output {index} has rank {item.ndim} (shape {tuple(item.shape)}); "
                    "channels-last requires rank >= 3"
                )
            return item
        return item.permute(*channels_last_perm(item.ndim))

    def __call__(self, module: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
        if self.outputs is False:
            return output
        if isinstance(output, torch.Tensor):
            if self.outputs is True:
                return self._permute_one(output, 0, strict=False)
            for index in self.outputs:
                if index != 0:
                    raise IndexError(
                        f"Output index {index} out of range for single tensor output"
                    )
            return (
                self._permute_one(output, 0, strict=True)
                if 0 in self.outputs
                else output
            )
        if isinstance(output, (tuple, list)):
            items = list(output)
            if self.outputs is True:
                items = [
                    self._permute_one(item, i, strict=False)
                    for i, item in enumerate(items)
                ]
            else:
                for index in self.outputs:
                    if index < 0 or index >= len(items):
                        raise IndexError(
                            f"Output index {index} out of range for {len(items)} outputs"
                        )
                    items[index] = self._permute_one(items[index], index, strict=True)
            return tuple(items) if isinstance(output, tuple) else items
        if isinstance(self.outputs, tuple) and self.outputs:
            raise TypeError(
                f"Unsupported model output type {type(output).__name__} for channels-last outputs"
            )
        return output


@overload
def permute_inputs(
    example_inputs: list[_Sample],
    input_perms: Mapping[int, Sequence[int]],
) -> list[_Sample]: ...


@overload
def permute_inputs(
    example_inputs: _Sample,
    input_perms: Mapping[int, Sequence[int]],
) -> _Sample: ...


def permute_inputs(
    example_inputs: list[_Sample] | _Sample,
    input_perms: Mapping[int, Sequence[int]],
) -> list[_Sample] | _Sample:
    """Permute positional tensors in a single input tuple or a calibration list."""
    normalized = {index: tuple(perm) for index, perm in input_perms.items()}
    for perm in normalized.values():
        inverse_perm(perm)
    if isinstance(example_inputs, list):
        return [_permute_sample(sample, normalized) for sample in example_inputs]
    return _permute_sample(example_inputs, normalized)


@overload
def to_channels_last_inputs(
    example_inputs: list[_Sample],
    *,
    inputs: bool | Sequence[int] = True,
) -> list[_Sample]: ...


@overload
def to_channels_last_inputs(
    example_inputs: _Sample,
    *,
    inputs: bool | Sequence[int] = True,
) -> _Sample: ...


def to_channels_last_inputs(
    example_inputs: list[_Sample] | _Sample,
    *,
    inputs: bool | Sequence[int] = True,
) -> list[_Sample] | _Sample:
    """Permute selected ``(N, C, *spatial)`` input tensors to contiguous ``(N, *spatial, C)``.

    Useful for converting runtime / evaluation inputs to match a model prepared
    with :func:`to_channels_last_io`.
    """
    if isinstance(example_inputs, list):
        if not example_inputs:
            return []
        perms = _resolve_input_perms(example_inputs[0], inputs)
        return [_permute_sample(sample, perms) for sample in example_inputs]
    perms = _resolve_input_perms(example_inputs, inputs)
    return _permute_sample(example_inputs, perms)


@overload
def permute_io(
    model: _ModuleT,
    example_inputs: list[_Sample],
    *,
    input_perms: Mapping[int, Sequence[int]] | None = None,
    output_perms: Mapping[int, Sequence[int]] | None = None,
    in_place: bool = False,
) -> tuple[_ModuleT, list[_Sample]]: ...


@overload
def permute_io(
    model: _ModuleT,
    example_inputs: _Sample,
    *,
    input_perms: Mapping[int, Sequence[int]] | None = None,
    output_perms: Mapping[int, Sequence[int]] | None = None,
    in_place: bool = False,
) -> tuple[_ModuleT, _Sample]: ...


def permute_io(
    model: _ModuleT,
    example_inputs: list[_Sample] | _Sample,
    *,
    input_perms: Mapping[int, Sequence[int]] | None = None,
    output_perms: Mapping[int, Sequence[int]] | None = None,
    in_place: bool = False,
) -> tuple[_ModuleT, list[_Sample] | _Sample]:
    """Attach explicit boundary permutes to ``model`` and permute ``example_inputs`` to match.

    ``input_perms`` maps positional input index -> permutation from the model's
    original input layout to the desired external layout (for example,
    ``{0: (0, 2, 3, 1)}`` converts an NCHW input to NHWC). ``output_perms`` maps
    output index -> permutation from the model's original output layout to the
    desired external layout.

    Hooks are attached directly to a copy of ``model`` (unless ``in_place=True``)
    rather than nesting ``model`` inside a wrapper module, so ``state_dict`` keys
    and ``nn_module_stack`` FQNs (used by ``QuantizationScheme.set_module_name``)
    are preserved unchanged.
    """
    in_perms = {index: tuple(perm) for index, perm in (input_perms or {}).items()}
    out_perms = {index: tuple(perm) for index, perm in (output_perms or {}).items()}
    inv_in_perms = {index: inverse_perm(perm) for index, perm in in_perms.items()}
    for perm in out_perms.values():
        inverse_perm(perm)

    permuted_inputs = permute_inputs(example_inputs, in_perms)
    wrapped = model if in_place else copy.deepcopy(model)
    if inv_in_perms:
        wrapped.register_forward_pre_hook(_PermuteInputsPreHook(inv_in_perms))
    if out_perms:
        wrapped.register_forward_hook(_PermuteOutputsHook(out_perms))
    return wrapped, permuted_inputs


@overload
def to_channels_last_io(
    model: _ModuleT,
    example_inputs: list[_Sample],
    *,
    inputs: bool | Sequence[int] = True,
    outputs: bool | Sequence[int] = True,
    in_place: bool = False,
) -> tuple[_ModuleT, list[_Sample]]: ...


@overload
def to_channels_last_io(
    model: _ModuleT,
    example_inputs: _Sample,
    *,
    inputs: bool | Sequence[int] = True,
    outputs: bool | Sequence[int] = True,
    in_place: bool = False,
) -> tuple[_ModuleT, _Sample]: ...


def to_channels_last_io(
    model: _ModuleT,
    example_inputs: list[_Sample] | _Sample,
    *,
    inputs: bool | Sequence[int] = True,
    outputs: bool | Sequence[int] = True,
    in_place: bool = False,
) -> tuple[_ModuleT, list[_Sample] | _Sample]:
    """Prepare ``(model, example_inputs)`` with contiguous ``(N, *spatial, C)`` I/O.

    Works for any spatial rank >= 3 (3-D ``NLC``, 4-D ``NHWC``, 5-D ``NDHWC``)
    with contiguous tensors and no ``dim_order``:

    - ``inputs=True`` permutes every positional tensor input of rank >= 3; a
      sequence of indices permutes only those inputs (raising if rank < 3).
    - ``outputs=True`` permutes every tensor output of rank >= 3; a sequence of
      indices permutes only those outputs (raising if rank < 3); ``False`` leaves
      outputs untouched.

    Preserves ``state_dict`` keys and ``nn_module_stack`` FQNs so anchored rules
    such as ``QuantizationScheme.set_module_name(r"^conv", ...)`` keep matching.
    """
    sample = (
        example_inputs[0]
        if isinstance(example_inputs, list) and example_inputs
        else (example_inputs if isinstance(example_inputs, tuple) else ())
    )
    in_perms = _resolve_input_perms(sample, inputs) if sample else {}
    inv_in_perms = {index: inverse_perm(perm) for index, perm in in_perms.items()}

    permuted_inputs = permute_inputs(example_inputs, in_perms)
    wrapped = model if in_place else copy.deepcopy(model)
    if inv_in_perms:
        wrapped.register_forward_pre_hook(_PermuteInputsPreHook(inv_in_perms))
    if outputs is True:
        wrapped.register_forward_hook(_ChannelsLastOutputsHook(True))
    elif outputs is not False:
        wrapped.register_forward_hook(_ChannelsLastOutputsHook(tuple(outputs)))
    return wrapped, permuted_inputs
