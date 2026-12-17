===============
Partitioner API
===============

The Neutron partitioner API allows for configuration of the model delegation to Neutron. Passing an ``NeutronPartitioner`` instance with no additional parameters will run as much of the model as possible on the Neutron backend. This is the most common use-case.

It has the following arguments:

* `compile_spec` - list of key-value pairs defining compilation,
* `neutron_target_spec` - NeutronTargetSpec instance, initialized by SoC id, e.g. "imxrt700",
* `custom_delegation_options` - custom options for specifying node delegation,
* `post_quantization_state_dict` - state-dict of the model right after quantization. During partitioning, the
                                                `edge_program` only contains fake tensors without any data. In this case,
                                                this state dict is used instead (if provided). Notice: It may potentially
                                                contain outdated data,
* `preserve_ops` - list of aten operators to not decompose during the lowering.
* `check_op_support` - optional callable to check if an operator is supported.

--------------------
Compile Spec Options
--------------------
To generate the Compile Spec for Neutron backend, you can use the `generate_neutron_compile_spec` function or directly the `NeutronCompileSpecBuilder().neutron_compile_spec()`
Following fields can be set:

* `config` - NXP platform defining the Neutron NPU configuration, e.g. "imxrt700".
* `intermediates_dir` - Directory to store intermediate artifact files. Apart from the LiteRT models of the delegated
  partitions, the partitioned program is saved there as `model_partitioned_0.json`, which can be opened in the
  Model Explorer GUI. For programs with multiple methods, every method gets its own dump, numbered in the order in
  which the methods are partitioned, for example `model_partitioned_1.json`. The `model_explorer` package is required
  for the dump, otherwise it is skipped with a warning.
* `extra_flags` - Extra flags for the Neutron compiler.
* `operators_not_to_delegate` - List of operators that will not be delegated.
* `use_neutron_for_format_conversion` - If True, let the eIQ Neutron NPU to handle conversion between channel-first (NCHW) and channel-last (NHWC) data formats. That is the Neutron backend will insert `Transpose` ops to ensure that the IO matches the executorch partition, which will be delegated to Neutron.
* `fetch_constants_to_sram` - If True, the Neutron Compiler will insert microinstructions to prefetch weights from FLASH to SRAM. This should be used when the whole model does not fit into SRAM on Neutron-C devices, like i.MX RT700. The option is ignored for Neutron-S targets, like i.MX 95.
* `dump_kernel_selection_code` - Whether Neutron Compiler dumps kernel selection code, which is used by the selective kernel registration, see :doc:`Neutron Firmware Kernel Selection support <nxp-kernel-selection.md>`.
* `use_profiling` - If true Neutron Compiler will enable profiling for neutron delegated model.
* `use_sequencer` - If True, the Neutron Compiler will compile the delegated model in sequencer mode, generating bytecode for the Neutron sequencer hardware. Available only for Neutron-C targets, like i.MX RT700. See :doc:`Neutron sequencer mode <nxp-sequencer>`.

-------------------------
Custom Delegation Options
-------------------------
By default the Neutron backend is defensive, which means it does not delegate operators which cannot be decided statically during partitioning. But as the model author you typically have insight into the model and so you can allow opportunistic delegation for some cases. For list of options, see
`CustomDelegationOptions <https://github.com/pytorch/executorch/blob/main/backends/nxp/backend/custom_delegation_options.py#L11>`_

================
Operator Support
================

Operators are the building blocks of the ML model. See `IRs <https://docs.pytorch.org/docs/stable/torch.compiler_ir.html>`_ for more information on the PyTorch operator set.

This section lists the Edge operators supported by the Neutron backend.
For detailed constraints of the operators see the ``is_supported`` / ``_is_supported_in_IR`` / ``_is_supported_on_target`` checks in the `Node converters <https://github.com/pytorch/executorch/blob/main/backends/nxp/backend/ir/converter/node_converter.py#L105>`_


.. csv-table:: Operator Support
   :file: op-support.csv
   :header-rows: 1
   :widths: 20 15 30 30
   :align: center