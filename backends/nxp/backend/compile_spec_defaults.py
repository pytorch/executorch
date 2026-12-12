# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

#
# Single source of truth for the default values of the Neutron compile spec
# options and for the default Neutron target. Reference the names defined here
# instead of repeating the literal values.
#
# This module must stay free of any executorch imports, so that it can be
# imported by the low level backend modules (the Neutron compiler manager and
# the IR conversion config) as well as by `nxp_backend` itself.
#

from dataclasses import dataclass

# The Neutron target platform used when the caller does not request a specific one.
DEFAULT_TARGET = "imxrt700"


@dataclass(frozen=True)
class NeutronCompileSpecDefaults:
    """Default values of the Neutron compile spec options.

    Reference the `DEFAULT_COMPILE_SPEC` instance instead of repeating the literal values, so that a default is
    declared exactly once and all the producers and consumers of the compile spec stay in sync.
    """

    use_neutron_for_format_conversion: bool = True
    fetch_constants_to_sram: bool = False
    dump_kernel_selection_code: bool = False
    use_profiling: bool = False
    use_sequencer: bool = False


DEFAULT_COMPILE_SPEC = NeutronCompileSpecDefaults()
