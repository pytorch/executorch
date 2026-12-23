# Copyright 2024-2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import multiprocessing
import pickle

import pytest
from executorch.backends.nxp.backend.neutron_compiler_manager import (
    _build_compilation_context,
    NeutronCompilerManager,
)
from executorch.backends.nxp.tests.executorch_pipeline import to_quantized_edge_program
from executorch.backends.nxp.tests.simple_models import LinearModule
from executorch.backends.nxp.tests.target_selection import TARGET_TO_MARKER


def test_conv2d_neutron_conversion__prefetching(mocker):
    model = LinearModule(True)
    input_shape = (1, 1, 32, 32)

    compiler_spy = mocker.spy(NeutronCompilerManager, "compile")
    _ = to_quantized_edge_program(
        model, input_shape, fetch_constants_to_sram=True
    ).exported_program()
    neutron_model_prefetch = compiler_spy.spy_return

    _ = to_quantized_edge_program(
        model, input_shape, fetch_constants_to_sram=False
    ).exported_program()
    neutron_model_regular = compiler_spy.spy_return

    assert len(neutron_model_prefetch) != len(
        neutron_model_regular
    ), "The weight prefetching flag does not make a difference!"


def _compilation_opts(target: str, fetch_constants_to_sram: bool) -> dict:
    return {
        "target": target,
        "minNumOpsPerGraph": 1,
        "excludeGraphPasses": "",
        "fetchConstantsToSRAM": fetch_constants_to_sram,
        "dumpKernelSelectionCode": False,
        "useProfiling": False,
        "useSequencer": False,
    }


@pytest.mark.neutron_c
@pytest.mark.neutron_s_single
@pytest.mark.neutron_s_multi
def test_fetch_constants_to_sram__applied_only_for_neutron_c(target: str):
    cctx = _build_compilation_context(_compilation_opts(target, True))

    assert cctx.compilationOpts.fetchConstantsToSRAM == (
        TARGET_TO_MARKER[target] == "neutron_c"
    )


def test_conv2d_neutron_conversion__sequencer(mocker):
    model = LinearModule(True)
    input_shape = (1, 1, 32, 32)

    compiler_spy = mocker.spy(NeutronCompilerManager, "compile")
    _ = to_quantized_edge_program(
        model, input_shape, use_sequencer=True
    ).exported_program()
    neutron_model_sequencer = compiler_spy.spy_return

    _ = to_quantized_edge_program(
        model, input_shape, use_sequencer=False
    ).exported_program()
    neutron_model_regular = compiler_spy.spy_return

    assert len(neutron_model_sequencer) > len(
        neutron_model_regular
    ), "The sequencer model is expected to be larger than the regular one!"


def test_compile_unsafe_args_are_picklable(mocker):
    """Verify that all args passed to `multiprocessing.Process` are picklable.

    The subprocess uses forkserver/spawn in some environments, which requires
    all Process args to be serializable via pickle.
    """
    model = LinearModule(True)
    input_shape = (1, 1, 32, 32)

    process_spy = mocker.spy(multiprocessing, "Process")
    to_quantized_edge_program(model, input_shape).exported_program()

    args = process_spy.call_args.kwargs["args"]
    for i, arg in enumerate(args):
        try:
            pickle.dumps(arg)
        except (pickle.PicklingError, TypeError) as e:
            raise AssertionError(
                f"Process arg at index {i} ({type(arg).__name__}) is not picklable: {e}"
            )
