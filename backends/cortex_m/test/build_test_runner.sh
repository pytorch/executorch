#!/usr/bin/env bash
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# TODO: More separation from the regular arm executor runner and testing.

set -eu

target="cortex-m55"
toolchain="arm-none-eabi-gcc"
for arg in "$@"; do
    case $arg in
      --target=*) target="${arg#*=}";;
      --toolchain=*) toolchain="${arg#*=}";;
      *) ;;
    esac
done

# Forward to build_executorch.sh so the core libs share the runner's -mcpu.
if [[ ${target} =~ ^cortex-m([0-9]+(plus|p)?)(\+|$) ]]; then
    target_cpu="cortex-m${BASH_REMATCH[1]}"
else
    echo "Error: build_test_runner.sh only supports cortex-m<X> targets, got: ${target}"
    exit 1
fi

# Always rebuild executorch in case the cortex-m kernels has been updated.
script_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
et_root_dir=$(realpath "${script_dir}/../../..")
build_executorch="${et_root_dir}/backends/arm/scripts/build_executorch.sh"
${build_executorch} --devtools --toolchain="${toolchain}" --target_cpu="${target_cpu}" --cmake-args="-DCORTEX_M_ENABLE_RUNTIME_CHECKS=ON"

# Build executor runner with selected aten ops and semi hosting
build_dir="${et_root_dir}/arm_test"
build_executor_runner="${et_root_dir}/backends/arm/scripts/build_executor_runner.sh"
build_root_test_dir="${et_root_dir}/arm_test/arm_semihosting_executor_runner_corstone-300_${target}"

join_by_comma() {
    local IFS=,
    echo "$*"
}

ops_list=(
    aten::argmin.out
    aten::split_with_sizes_copy.out
    aten::relu.out
    aten::abs.out
    aten::mean.out
    aten::avg_pool2d.out
    aten::amin.out
    aten::argmax.out
    aten::index_put.out
    aten::index.Tensor_out
    aten::add.out
    aten::sub.out
    aten::ceil.out
    aten::arange.start_out
    aten::clamp.out
    aten::mul.out
    aten::elu.out
    aten::expand_copy.out
    aten::exp.out
    aten::embedding.out
    aten::floor.out
    aten::sigmoid.out
    aten::copy.out
    aten::slice_scatter.out
    aten::index_select.out
    aten::leaky_relu.out
    aten::minimum.out
    aten::neg.out
    aten::log1p.out
    aten::scalar_tensor.out
    aten::where.self_out
    aten::pow.Tensor_Scalar_out
    aten::gt.Scalar_out
    aten::round.out
    aten::le.Scalar_out
    aten::trunc.out
    aten::alias_copy.out
    aten::upsample_bilinear2d.vec_out
    aten::upsample_nearest2d.vec_out
    aten::flip.out
    aten::convolution.out
    aten::max_pool2d_with_indices.out
    dim_order_ops::_clone_dim_order.out
    dim_order_ops::_empty_dim_order.out
    dim_order_ops::_to_dim_order_copy.out
    aten::view_copy.out
    aten::cat.out
    aten::full.out
    aten::ge.Tensor_out
    aten::permute_copy.out
    aten::slice_copy.Tensor_out
    aten::unsqueeze_copy.out
    aten::squeeze_copy.dim_out
    aten::squeeze_copy.dims_out
    aten::select_copy.int_out
    aten::amax.out
    aten::_native_batch_norm_legit_no_training.out
    aten::bmm.out
    aten::native_layer_norm.out
    cortex_m::quantize_per_tensor.out
    cortex_m::dequantize_per_tensor.out
    cortex_m::quantized_add.out
    cortex_m::quantized_div.out
    cortex_m::quantized_mul.out
    cortex_m::quantized_activation.out
    cortex_m::minimum.out
    cortex_m::maximum.out
    cortex_m::quantized_linear.out
    cortex_m::quantized_linear_per_channel.out
    cortex_m::quantized_linear_s4.out
    cortex_m::softmax.out
    cortex_m::transpose.out
    cortex_m::pad.out
    cortex_m::quantized_conv2d.out
    cortex_m::quantized_conv2d_nhwc.out
    cortex_m::quantized_conv2d_packed.out
    cortex_m::quantized_conv2d_packed_nhwc.out
    cortex_m::quantized_depthwise_conv2d.out
    cortex_m::quantized_depthwise_conv2d_nhwc.out
    cortex_m::quantized_transpose_conv2d.out
    cortex_m::quantized_transpose_conv2d_nhwc.out
    cortex_m::quantized_avg_pool2d.out
    cortex_m::quantized_avg_pool2d_nhwc.out
    cortex_m::quantized_max_pool2d.out
    cortex_m::quantized_max_pool2d_nhwc.out
    cortex_m::quantized_batch_matmul.out
)

${build_executor_runner} --pte=semihosting --bundleio --toolchain="${toolchain}" --target="${target}" --output="${build_root_test_dir}" --select_ops_list="$(join_by_comma "${ops_list[@]}")" --extra_build_flags="-DCORTEX_M_ENABLE_RUNTIME_CHECKS=ON -DET_ATOL=5.0 -DET_RTOL=1.0 -DET_ARM_BAREMETAL_SCRATCH_TEMP_ALLOCATOR_POOL_SIZE=0 -DEXECUTORCH_ARM_ETHOSU_PMU_STATS=OFF"
