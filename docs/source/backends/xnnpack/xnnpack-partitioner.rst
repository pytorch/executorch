===============
Partitioner API
===============

The XNNPACK partitioner API allows for configuration of the model delegation to XNNPACK. Passing an ``XnnpackPartitioner`` instance with no additional parameters will run as much of the model as possible on the XNNPACK backend. This is the most common use-case. For advanced use cases, the partitioner exposes the following options via the `constructor <https://github.com/pytorch/executorch/blob/main/backends/xnnpack/partition/xnnpack_partitioner.py#L31>`_:

- ``configs``: Control which operators are delegated to XNNPACK. By default, all available operators are delegated. A non-empty list replaces the whole default list, ``ALL_PARTITIONER_CONFIGS``. See `../config/__init__.py <https://github.com/pytorch/executorch/blob/main/backends/xnnpack/partition/config/__init__.py>`_ for an exhaustive list of available operator configs.
- ``config_precisions``: Filter operators by data type. By default, delegate all precisions. One or more of ``ConfigPrecisionType.FP32``, ``ConfigPrecisionType.STATIC_QUANT``, or ``ConfigPrecisionType.DYNAMIC_QUANT``. See `ConfigPrecisionType <https://github.com/pytorch/executorch/blob/main/backends/xnnpack/partition/config/xnnpack_config.py#L30>`_.
- ``per_op_mode``: If true, emit individual delegate calls for every operator. This is an advanced option intended to reduce memory overhead in some contexts at the cost of a small amount of runtime overhead. Defaults to false.
- ``verbose``: If true, print additional information during lowering.
- ``enable_bf16``: Delegate supported BF16 operators. Defaults to false. XNNPACK may compute in FP32 internally depending on the operator and CPU.
- ``force_non_static_weights_for_f32_linear``: Keep the weight and optional bias of unquantized FP16 and FP32 linear, addmm and mm operators outside the delegate. This also allows caller-supplied parameters. Defaults to false. BF16 fully connected requires a weight and optional bias that can be made constant at export.

A Conv3d whose kernel slides over the depth becomes one or more Conv2d operators, if it meets the limits in the table below (no depth padding, for example). This is usually much faster than the portable kernel, but it takes memory for copies of the input windows and of the output (most of it for a layer with a small filter) and, without the weights cache, for a packed filter in each of these operators. The weights cache (``weight_cache_enabled``, an option of ``XnnpackBackend``) is on by default in builds with ``EXECUTORCH_XNNPACK_ENABLE_WEIGHT_CACHE`` (set by the Android and Apple CMake presets). With several threads, a light layer (few channels or tiny frames) can get slower. The ``.pte`` and the export time grow with the number of output frames. To keep every Conv3d with more than one output frame on the portable kernel, replace ``ConvolutionConfig`` with a subclass that rejects it:

.. code-block:: python

    from executorch.backends.xnnpack import XnnpackPartitioner
    from executorch.backends.xnnpack.partition.config import (
        ALL_PARTITIONER_CONFIGS,
        ConvolutionConfig,
    )


    class NoSlidingConv3d(ConvolutionConfig):
        def get_deps(self, node, ep):
            slides = node.meta["val"].dim() == 5 and node.meta["val"].shape[2] > 1
            return (False, []) if slides else super().get_deps(node, ep)


    configs = [
        NoSlidingConv3d if config is ConvolutionConfig else config
        for config in ALL_PARTITIONER_CONFIGS
    ]
    partitioner = XnnpackPartitioner(configs=configs)

================
Operator Support
================

This section lists the operators supported by the XNNPACK backend. Operators are the building blocks of the ML model. See `IRs <https://docs.pytorch.org/docs/stable/torch.compiler_ir.html>`_ for more information on the PyTorch operator set.

XNNPACK delegates BF16 BatchNorm only when it can fuse it into a linear operator. Other BF16 BatchNorm operators run on portable kernels.

All operators support dynamic input shapes unless otherwise noted.

.. csv-table:: Operator Support
   :file: op-support.csv
   :header-rows: 1
   :widths: 20 15 30 30
   :align: center
