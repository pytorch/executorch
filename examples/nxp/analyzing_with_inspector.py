# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Print profiling table for the NXP Neutron NPU model

from functools import partial

from executorch.backends.nxp.tests.profiling_utils import (
    get_neutron_compiler_version,
    get_neutron_driver_version,
    get_neutron_kernel_kinds,
    get_neutron_npu_frequency_mhz,
    parse_delegate_metadata,
)

from executorch.devtools.inspector import Inspector, TimeScale

if __name__ == "__main__":

    try:
        # Mapping of Neutron kernel IDs to names used by the delegate metadata parser.
        kernel_kinds = {}
        etrecord_path = "etrecord/etrecord.bin"
        etdump_path = "etdump/trace.etdump"

        # The NPU frequency is stored in the ETDump, the default is 324 MHz.
        npu_cycles_per_ms = get_neutron_npu_frequency_mhz(etdump_path) * 1_000
        driver_version = get_neutron_driver_version(etdump_path)
        compiler_version = get_neutron_compiler_version()
        if driver_version and driver_version == compiler_version:
            kernel_kinds = get_neutron_kernel_kinds()

        inspector = Inspector(
            etdump_path=etdump_path,
            etrecord=etrecord_path,
            source_time_scale=TimeScale.NS,
            target_time_scale=TimeScale.MS,
            delegate_metadata_parser=partial(
                parse_delegate_metadata, kernel_kinds=kernel_kinds
            ),
            # Convert NPU cycles to milliseconds.
            delegate_time_scale_converter=lambda _, cycles: cycles / npu_cycles_per_ms,
        )

        # Access raw event data and filter quantized_decomposed nodes
        for event_block in inspector.event_blocks:
            for event in event_block.events:
                if hasattr(event, "op_types") and isinstance(event.op_types, list):
                    # Filter out quantized_decomposed ops from the actual list
                    filtered = [
                        op for op in event.op_types if "quantized_decomposed" not in op
                    ]
                    event.op_types = filtered if filtered else event.op_types

        inspector.print_data_tabular(include_delegate_debug_data=True)
    except Exception as e:
        print(f"Error during inspection: {type(e).__name__}: {e}")
