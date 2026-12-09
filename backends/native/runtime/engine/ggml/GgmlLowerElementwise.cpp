// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlGraphBuilder.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#include <ggml.h>

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlTypes.h>

namespace ptn::ggml_detail {

namespace {

int64_t
dimension_product(const std::vector<int64_t>& sizes, size_t begin, size_t end) {
  return std::accumulate(
      sizes.begin() + static_cast<std::ptrdiff_t>(begin),
      sizes.begin() + static_cast<std::ptrdiff_t>(end),
      int64_t{1},
      std::multiplies<>());
}

} // namespace

void GraphBuilder::lower_rms_norm(const Node& node) {
  const TensorRef input = tensor_arg(node, "input", 0);
  const std::vector<int64_t> normalized =
      int_list(require_arg(node, "normalized_shape", 1).arg);
  if (input.sizes.empty() || normalized.size() != 1 ||
      normalized[0] != input.sizes.back()) {
    throw std::runtime_error("ggml: rms_norm only normalizes the last dim");
  }
  const double eps =
      float_arg(node, "eps", 3, std::numeric_limits<float>::epsilon(), true);
  // ggml's norm kernels only read F32.
  ggml_tensor* result = ggml_rms_norm(
      instance_.context.get(), as_f32(input.tensor), static_cast<float>(eps));
  if (const std::optional<TensorRef> weight =
          optional_tensor(node, "weight", 2)) {
    result = ggml_mul(instance_.context.get(), result, as_f32(weight->tensor));
  }
  set_single_output(node, TensorRef{result, input.sizes});
}

void GraphBuilder::lower_layer_norm(const Node& node) {
  TensorRef input = tensor_arg(node, "input", 0);
  const std::vector<int64_t> normalized =
      int_list(require_arg(node, "normalized_shape", 1).arg);
  if (input.sizes.empty() || normalized.size() != 1 ||
      normalized[0] != input.sizes.back()) {
    throw std::runtime_error("ggml: layer_norm only normalizes the last dim");
  }
  require_only_first_output_used(node);
  // ggml's norm kernels only read F32. Computed in F32, as eager does for F16
  // and BF16; set() rounds back.
  input.tensor = half_as_f32(input.tensor);
  require_f32(node, input.tensor);
  const double eps = float_arg(node, "eps", 4, 1e-5, true);
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* result =
      ggml_norm(ctx, contiguous(input.tensor), static_cast<float>(eps));
  if (const std::optional<TensorRef> weight =
          optional_tensor(node, "weight", 2)) {
    result = ggml_mul(ctx, result, half_as_f32(weight->tensor));
  }
  if (const std::optional<TensorRef> bias = optional_tensor(node, "bias", 3)) {
    result = ggml_add(ctx, result, half_as_f32(bias->tensor));
  }
  set(output_ids(node).at(0), TensorRef{result, input.sizes});
}

void GraphBuilder::lower_gelu(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  require_float(node, input.tensor);
  const NamedArgument* approximate = find_arg(node, "approximate", 1);
  const bool tanh = approximate != nullptr &&
      approximate->arg.kind() == ArgKind::String &&
      approximate->arg.as_string().value == "tanh";
  ggml_context* ctx = instance_.context.get();
  if (!tanh) {
    set_single_output(
        node, TensorRef{ggml_gelu_erf(ctx, input.tensor), input.sizes});
    return;
  }
  // ggml_gelu, as llama.cpp: ggml-cpu reads it from an F16 table, a few 1e-4
  // off PyTorch's in F32, and GPU backends evaluate the formula in F32 in one
  // kernel. With exact_gelu_for_testing the CPU builds it from exact ops:
  // x * (1 + tanh(c * (x + 0.044715 x^3))) / 2 with c = sqrt(2 / pi).
  if (gpu_ || !exact_gelu_) {
    set_single_output(
        node, TensorRef{ggml_gelu(ctx, input.tensor), input.sizes});
    return;
  }
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  ggml_tensor* x = contiguous(as_f32(input.tensor));
  ggml_tensor* cube = ggml_mul(ctx, x, ggml_mul(ctx, x, x));
  ggml_tensor* inner = ggml_scale(
      ctx, ggml_add(ctx, x, ggml_scale(ctx, cube, 0.044715f)), kSqrt2OverPi);
  ggml_tensor* half_one_plus_tanh =
      ggml_scale_bias(ctx, ggml_tanh(ctx, inner), 0.5f, 0.5f);
  set_as_output_type(
      output_ids(node).at(0),
      TensorRef{ggml_mul(ctx, x, half_one_plus_tanh), input.sizes});
}

void GraphBuilder::lower_glu(const Node& node) {
  const ValueId id = tensor_arg_id(node, "self", 0);
  if (method_.graph.value(id).tensor_meta().dtype != ScalarType::Float) {
    throw std::runtime_error("ggml: glu requires float32 input");
  }
  const TensorRef input = tensor(id);
  require_f32(node, input.tensor);
  const size_t rank = input.sizes.size();
  if (rank == 0) {
    throw std::runtime_error("ggml: glu does not support scalars");
  }
  if (checked_numel(input.sizes) == 0) {
    throw std::runtime_error("ggml: glu does not support empty tensors");
  }
  const auto dim = static_cast<size_t>(
      normalize_dim(int_arg(node, "dim", 1, -1, true), rank));
  const int64_t split = input.sizes[dim];
  if (split % 2 != 0) {
    throw std::runtime_error(
        "ggml: glu needs an even size along its dimension");
  }
  // As [outer, 2, half] blocks, each half of a block is contiguous, so the
  // value and the gate are row views at the block stride.
  const int64_t half =
      split / 2 * dimension_product(input.sizes, dim + 1, rank);
  const int64_t outer = dimension_product(input.sizes, 0, dim);
  const size_t half_bytes = static_cast<size_t>(half) * sizeof(float);
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* x = contiguous(input.tensor);
  ggml_tensor* value = ggml_view_2d(ctx, x, half, outer, 2 * half_bytes, 0);
  ggml_tensor* gate =
      ggml_view_2d(ctx, x, half, outer, 2 * half_bytes, half_bytes);
  std::vector<int64_t> sizes = input.sizes;
  sizes[dim] = split / 2;
  ggml_tensor* result = ggml_mul(ctx, value, ggml_sigmoid(ctx, gate));
  set_single_output(node, TensorRef{reshape(ctx, result, sizes), sizes});
}

void GraphBuilder::lower_cast(const Node& node) {
  // ggml_cpy reads any strides, so a deferred permutation is consumed here.
  const ValueId input_id = tensor_arg_id(node, "self", 0);
  const TensorRef input = view(input_id);
  const std::vector<ValueId> ids = output_ids(node);
  if (ids.size() != 1) {
    throw std::runtime_error("ggml: cast must produce one output");
  }
  const TensorMeta& meta = method_.graph.value(ids.front()).tensor_meta();
  const ggml_type type = compute_type(meta);
  if (input.tensor->type == type) {
    // Already the target type: share it as materialize() would, keeping a
    // deferred view deferred.
    set_view(ids.front(), input);
    return;
  }
  // ggml-cpu converts I32 only to and from F32.
  ggml_tensor* source = input.tensor;
  if ((source->type == GGML_TYPE_I32) != (type == GGML_TYPE_I32) &&
      source->type != GGML_TYPE_F32 && type != GGML_TYPE_F32) {
    source = as_f32(source);
  }
  set(ids.front(),
      TensorRef{ggml_cast(instance_.context.get(), source, type), input.sizes});
}

// A product with a host flag of 1 (see host_flags_) is its other operand when
// that has the product's type: shared as materialize() shares, so storage the
// graph writes in place is copied, and copied when the graph returns it.
bool GraphBuilder::lower_mul_by_host_flag(const Node& node) {
  if (host_flags_.empty()) {
    return false;
  }
  const ValueId self = tensor_arg_id(node, "self", 0);
  const ValueId other = tensor_arg_id(node, "other", 1);
  auto flag = host_flags_.find(other);
  ValueId kept = self;
  if (flag == host_flags_.end()) {
    flag = host_flags_.find(self);
    kept = other;
  }
  if (flag == host_flags_.end() || flag->second != 1) {
    return false;
  }
  const ValueId out = output_ids(node).at(0);
  const TensorRef value = tensor(kept);
  const TensorMeta& meta = method_.graph.value(out).tensor_meta();
  if (method_.graph.value(flag->first).tensor_meta().ndim() >
          value.sizes.size() ||
      (meta.dtype != ScalarType::Float && meta.dtype != ScalarType::Half &&
       meta.dtype != ScalarType::BFloat16) ||
      value.tensor->type != compute_type(meta)) {
    return false;
  }
  const bool returned = std::ranges::find(method_.graph.output_ids, out) !=
      method_.graph.output_ids.end();
  set(out,
      TensorRef{
          returned ? ggml_cont(instance_.context.get(), value.tensor)
                   : materialize(value.tensor),
          value.sizes});
  return true;
}

// The sum `id` holds when only one op reads it, through reshapes that keep
// its shape, else nullptr.
ggml_tensor* GraphBuilder::single_use_sum(ValueId id) const {
  if (method_.graph.value(id).consumer_ids.size() != 1) {
    return nullptr;
  }
  ggml_tensor* t = view(id).tensor;
  while (t->op == GGML_OP_RESHAPE && ggml_are_same_shape(t, t->src[0])) {
    t = t->src[0];
  }
  return t->op == GGML_OP_ADD && t->type == GGML_TYPE_F32 ? t : nullptr;
}

// The top k of a router's softmax divided by their sum over the last dim
// lowers to llama.cpp's normalization of its routing weights: reshape,
// sum_rows, clamp, div and reshape, entered right after the top k's
// get_rows, so ggml-cuda runs them with the softmax and top k as one kernel.
// llama.cpp clamps the sum to at least 2^-14; this clamp's -inf bound keeps
// every sum, as eager does.
bool GraphBuilder::lower_normalized_topk(const Node& node) {
  const ValueId self = tensor_arg_id(node, "self", 0);
  const NodeId producer =
      method_.graph.value(tensor_arg_id(node, "other", 1)).producer_id;
  if (!valid(producer)) {
    return false;
  }
  const Node& sum = method_.graph.node(producer);
  const size_t rank = method_.graph.value(self).tensor_meta().sizes.size();
  const NamedArgument* dim = find_arg(sum, "dim", 1);
  const NamedArgument* dtype = find_arg(sum, "dtype", 3);
  if (!sum.is_call() || op_key(sum.target) != "aten.sum.dim_IntList" ||
      tensor_arg_id(sum, "self", 0) != self ||
      !bool_arg(sum, "keepdim", 2, false) || dim == nullptr ||
      dim->arg.kind() == ArgKind::None ||
      (dtype != nullptr && dtype->arg.kind() != ArgKind::None)) {
    return false;
  }
  const std::vector<int64_t> dims = int_list(dim->arg);
  if (dims.size() != 1 ||
      normalize_dim(dims.front(), rank) != static_cast<int64_t>(rank) - 1) {
    return false;
  }
  const TensorRef values = view(self);
  ggml_tensor* picked = values.tensor;
  while (picked->op == GGML_OP_VIEW || picked->op == GGML_OP_RESHAPE) {
    picked = picked->src[0];
  }
  // The views back to the router's gather, [1, k, rows], keep all of it as
  // rows of k, so the sum's rows are the top k's.
  const int nodes = ggml_graph_n_nodes(instance_.graph);
  if (picked->op != GGML_OP_GET_ROWS || picked->type != GGML_TYPE_F32 ||
      nodes == 0 || ggml_graph_node(instance_.graph, nodes - 1) != picked ||
      picked->ne[0] != 1 || picked->ne[3] != 1 ||
      !ggml_is_contiguous(values.tensor) ||
      ggml_nelements(values.tensor) != ggml_nelements(picked) ||
      values.sizes.back() != picked->ne[1]) {
    return false;
  }
  ggml_context* ctx = instance_.context.get();
  const int64_t k = picked->ne[1];
  const int64_t rows = picked->ne[2];
  ggml_tensor* weights = ggml_reshape_2d(ctx, picked, k, rows);
  ggml_tensor* total = ggml_clamp(
      ctx,
      ggml_sum_rows(ctx, weights),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity());
  ggml_tensor* normalized =
      ggml_reshape_3d(ctx, ggml_div(ctx, weights, total), 1, k, rows);
  ggml_build_forward_expand(instance_.graph, normalized);
  // The call's sizes: the declared ones bound dynamic dims.
  const std::vector<int64_t>& sizes = values.sizes;
  ggml_tensor* weights_view =
      ggml_view_2d(ctx, normalized, k, rows, normalized->nb[2], 0);
  set_single_output(
      node,
      TensorRef{
          sizes.size() > 2 ? reshape(ctx, weights_view, sizes) : weights_view,
          sizes});
  return true;
}

namespace {

// A block of each row of a matmul's result: `t` views columns [first, first +
// rows) of every one of `mm`'s rows, through views and reshapes, which ggml
// records as one view of `mm` at an offset.
struct RowBlock {
  ggml_tensor* mm = nullptr;
  int64_t first = 0;
  int64_t rows = 0;
};

std::optional<RowBlock> row_block(const ggml_tensor* t) {
  ggml_tensor* mm = t->view_src;
  if (mm == nullptr ||
      (mm->op != GGML_OP_MUL_MAT && mm->op != GGML_OP_MUL_MAT_ID) ||
      mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
      t->type != GGML_TYPE_F32) {
    return std::nullopt;
  }
  const size_t element = ggml_element_size(mm);
  const int64_t width = mm->ne[0];
  const int64_t first = static_cast<int64_t>(t->view_offs / element);
  const int64_t rows = t->ne[0];
  const int64_t count = ggml_nelements(t) / rows;
  if (t->view_offs % element != 0 || first + rows > width ||
      count * width != ggml_nelements(mm)) {
    return std::nullopt;
  }
  // Row r of the view is row r of the result; a dim of one has any stride.
  size_t stride = static_cast<size_t>(width) * element;
  for (int dim = 1; dim < 4; ++dim) {
    if (t->ne[dim] != 1 && t->nb[dim] != stride) {
      return std::nullopt;
    }
    stride *= t->ne[dim];
  }
  return RowBlock{mm, first, rows};
}

} // namespace

// The GLU `op` of gate and up. When gate and up are two blocks of one
// matmul's output rows for one token, as a packed gate_up projection's halves
// are in a decode step, each is its own matmul of the weight's rows, then one
// GLU, as llama.cpp's FFN and MoE graphs are, which ggml-cuda fuses (with a
// shared expert's gate and up when one follows).
ggml_tensor* GraphBuilder::glu_of_row_blocks(
    ggml_glu_op op,
    ggml_tensor* gate,
    ggml_tensor* up) {
  ggml_context* ctx = instance_.context.get();
  const std::optional<RowBlock> g = row_block(gate);
  const std::optional<RowBlock> u = row_block(up);
  ggml_tensor* mm = g ? g->mm : nullptr;
  ggml_tensor* weight = mm ? mm->src[0] : nullptr;
  // One token's matrix-vector products only, which ggml-cuda fuses with the
  // GLU; over more tokens one matmul of the packed rows is the faster.
  const int64_t tokens = mm && mm->op == GGML_OP_MUL_MAT_ID
      ? mm->src[1]->ne[2]
      : (mm ? ggml_nrows(mm->src[1]) : 0);
  // ggml-hip's fused gate, up and GLU matrix-vector kernel is wrong for rows
  // shorter than its 64-lane wavefront, so shorter rows keep one matmul.
  constexpr int64_t kMinFusedRow = 64;
  if (!g || !u || u->mm != mm || g->rows != u->rows || tokens != 1 ||
      weight->op != GGML_OP_NONE || weight->buffer == nullptr ||
      weight->ne[1] != mm->ne[0] || weight->ne[3] != 1 ||
      weight->ne[0] < kMinFusedRow) {
    return ggml_glu_split(ctx, gate, up, op);
  }
  // The rows as a weight of their own: a leaf over the weight's memory, as a
  // separately stored gate or up matrix is, not a view node between the
  // matmuls.
  const auto rows_of = [&](const RowBlock& block) {
    ggml_tensor* rows = ggml_new_tensor_3d(
        ctx, weight->type, weight->ne[0], block.rows, weight->ne[2]);
    rows->nb[1] = weight->nb[1];
    rows->nb[2] = weight->nb[2];
    rows->nb[3] = weight->nb[3];
    rows->view_src = weight->view_src ? weight->view_src : weight;
    rows->view_offs = weight->view_offs + block.first * weight->nb[1];
    rows->buffer = weight->buffer;
    rows->data = static_cast<char*>(weight->data) + block.first * weight->nb[1];
    return mm->op == GGML_OP_MUL_MAT_ID
        ? ggml_mul_mat_id(ctx, rows, mm->src[1], mm->src[2])
        : mul_mat(rows, mm->src[1]);
  };
  ggml_tensor* gates = rows_of(*g);
  ggml_tensor* ups = rows_of(*u);
  return ggml_reshape(ctx, ggml_glu_split(ctx, gates, ups, op), gate);
}

void GraphBuilder::lower_binary(const Node& node, const std::string& key) {
  const NamedArgument& rhs_arg = require_arg(node, "other", 1);
  if (key == "aten.mul.Tensor" && rhs_arg.arg.kind() == ArgKind::Tensor &&
      lower_mul_by_host_flag(node)) {
    return;
  }
  if (key == "aten.div.Tensor" && rhs_arg.arg.kind() == ArgKind::Tensor &&
      lower_normalized_topk(node)) {
    return;
  }
  // ggml's binary kernels read the right operand at any strides and the left
  // one at any outer strides; a scalar right operand needs ggml_scale's
  // contiguous input.
  const TensorRef left = rhs_arg.arg.kind() == ArgKind::Tensor
      ? rows_arg(node, "self", 0)
      : tensor_arg(node, "self", 0);
  if (float_arg(node, "alpha", 2, 1.0, true) != 1.0) {
    throw std::runtime_error("ggml: add/sub alpha must be one");
  }
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* result = nullptr;
  std::vector<int64_t> sizes = left.sizes;
  if (rhs_arg.arg.kind() == ArgKind::Tensor) {
    // ggml broadcasts only the right operand, so a sum or product whose left
    // operand broadcasts takes it as the right one rather than repeating it.
    TensorRef lhs_ref = left;
    TensorRef rhs_ref = view(rhs_arg.arg.as_tensor().id);
    const std::vector<int64_t> out_sizes =
        broadcast_shape(left.sizes, rhs_ref.sizes);
    if ((key == "aten.add.Tensor" || key == "aten.mul.Tensor") &&
        reversed_extents(left.sizes) != reversed_extents(out_sizes) &&
        reversed_extents(rhs_ref.sizes) == reversed_extents(out_sizes)) {
      lhs_ref = rows_arg(node, "other", 1);
      rhs_ref = view(tensor_arg_id(node, "self", 0));
    }
    // ggml-cuda adds consecutive sums that chain through their left operand
    // in one kernel, so a sum of a value other ops read too and a sum only
    // this one reads, e.g. a residual and a MoE layer's routed plus shared
    // output, puts the latter on the left, as llama.cpp adds them.
    if (key == "aten.add.Tensor" && lhs_ref.sizes == rhs_ref.sizes &&
        lhs_ref.tensor->type == GGML_TYPE_F32 &&
        rhs_ref.tensor->type == GGML_TYPE_F32) {
      const ValueId self = tensor_arg_id(node, "self", 0);
      const ValueId other = rhs_arg.arg.as_tensor().id;
      ggml_tensor* left_sum = single_use_sum(self);
      if (ggml_tensor* right_sum = single_use_sum(other);
          left_sum == nullptr && right_sum != nullptr) {
        lhs_ref = TensorRef{right_sum, rhs_ref.sizes};
        rhs_ref = view(self);
      } else if (left_sum != nullptr) {
        lhs_ref.tensor = left_sum;
      }
    }
    BinaryOperands operands =
        tensor_operands(lhs_ref, rhs_ref, /*force_f32=*/false);
    ggml_tensor* lhs = operands.lhs;
    ggml_tensor* right = operands.rhs;
    sizes = std::move(operands.sizes);
    if (key == "aten.add.Tensor") {
      result = ggml_add(ctx, lhs, right);
    } else if (key == "aten.mul.Tensor") {
      // Recognize the backend-independent arithmetic spellings of SiLU,
      // SwiGLU and GeGLU. A single ggml GLU node also lets CUDA use its
      // generic fused quantized matvec path when the operands qualify.
      const auto is_unary = [](const ggml_tensor* t, ggml_unary_op op) {
        return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
      };
      // The rewrites move the read of x from the activation to the product,
      // so an x in storage the graph has written in place keeps its
      // activation.
      const auto unwritten = [this](const ggml_tensor* x) {
        return !written_storage_.contains(storage_root(x));
      };
      // The GLU node for activation(x) * up, if gate is SiLU or GELU of x.
      const auto glu = [&](ggml_tensor* gate, ggml_tensor* up) -> ggml_tensor* {
        ggml_tensor* x = gate->src[0];
        if (gate->op != GGML_OP_UNARY || x == nullptr || !unwritten(x) ||
            gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(gate, up) || !ggml_is_contiguous_1(x) ||
            !ggml_is_contiguous_1(up)) {
          return nullptr;
        }
        const ggml_unary_op op = ggml_get_unary_op(gate);
        if (op == GGML_UNARY_OP_SILU) {
          return glu_of_row_blocks(GGML_GLU_OP_SWIGLU, x, up);
        }
        if (op == GGML_UNARY_OP_GELU) {
          return glu_of_row_blocks(GGML_GLU_OP_GEGLU, x, up);
        }
        if (op == GGML_UNARY_OP_GELU_ERF) {
          return glu_of_row_blocks(GGML_GLU_OP_GEGLU_ERF, x, up);
        }
        return nullptr;
      };
      const auto matches_silu = [&](ggml_tensor* sigmoid, ggml_tensor* x) {
        return is_unary(sigmoid, GGML_UNARY_OP_SIGMOID) &&
            sigmoid->src[0] == x && unwritten(x) && x->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(sigmoid, x);
      };
      ggml_tensor* fused = glu(lhs, right);
      if (fused == nullptr) {
        fused = glu(right, lhs);
      }
      if (fused != nullptr) {
        result = fused;
      } else if (matches_silu(lhs, right)) {
        result = ggml_silu(ctx, right);
      } else if (matches_silu(right, lhs)) {
        result = ggml_silu(ctx, lhs);
      } else {
        result = ggml_mul(ctx, lhs, right);
      }
    } else if (key == "aten.sub.Tensor") {
      result = ggml_sub(ctx, lhs, right);
    } else {
      result = ggml_div(ctx, lhs, right);
    }
  } else {
    const float scalar = static_cast<float>(float_arg(node, "other", 1, 0));
    // ggml_scale only takes contiguous F32.
    ggml_tensor* lhs = contiguous(as_f32(left.tensor));
    if (key == "aten.mul.Tensor") {
      result = ggml_scale(ctx, lhs, scalar);
    } else if (key == "aten.div.Tensor") {
      result = ggml_scale(ctx, lhs, 1.0f / scalar);
    } else if (key == "aten.add.Tensor") {
      result = ggml_scale_bias(ctx, lhs, 1.0f, scalar);
    } else {
      result = ggml_scale_bias(ctx, lhs, 1.0f, -scalar);
    }
  }
  // Bools are carried as 0/1 floats, and Bool add is a logical or.
  const std::vector<ValueId> ids = output_ids(node);
  if (key == "aten.add.Tensor" && ids.size() == 1 &&
      method_.graph.value(ids.front()).tensor_meta().dtype ==
          ScalarType::Bool) {
    result = ggml_step(ctx, result);
  }
  set_single_output(node, TensorRef{result, std::move(sizes)});
}

// ggml-cpu's unary kernels abort on integer tensors.
void GraphBuilder::require_float(const Node& node, const ggml_tensor* tensor) {
  if (tensor->type == GGML_TYPE_I8 || tensor->type == GGML_TYPE_I16 ||
      tensor->type == GGML_TYPE_I32 || tensor->type == GGML_TYPE_I64) {
    throw std::runtime_error(
        "ggml: op '" + node.target + "' supports floating-point tensors only");
  }
}

void GraphBuilder::lower_unary(const Node& node, Unary fn) {
  // ggml's GGML_OP_UNARY kernels read rows at any outer strides but the
  // first; other ops get a contiguous input.
  static const std::unordered_set<Unary> kStrided = {
      ggml_abs,
      ggml_exp,
      ggml_neg,
      ggml_relu,
      ggml_sigmoid,
      ggml_silu,
      ggml_tanh};
  const ValueId id = tensor_arg_id(node, "self", 0);
  TensorRef input = view(id);
  if (!kStrided.contains(fn) || !ggml_is_contiguous_1(input.tensor)) {
    input = tensor(id);
  }
  require_float(node, input.tensor);
  set_single_output(
      node, TensorRef{fn(instance_.context.get(), input.tensor), input.sizes});
}

void GraphBuilder::lower_sqrt(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  // ggml's sqrt reads F16 and BF16 as they are and computes in F32, as eager
  // does.
  if (input.tensor->type != GGML_TYPE_F16 &&
      input.tensor->type != GGML_TYPE_BF16) {
    require_f32(node, input.tensor);
  }
  set_single_output(
      node,
      TensorRef{
          ggml_sqrt(instance_.context.get(), contiguous(input.tensor)),
          input.sizes});
}

void GraphBuilder::lower_hardtanh(const Node& node) {
  TensorRef input = tensor_arg(node, "self", 0);
  require_float(node, input.tensor);
  // ggml-cpu clamps F32 and F16 only, so BF16 clamps in F32, exactly; set()
  // rounds back.
  if (input.tensor->type == GGML_TYPE_BF16) {
    input.tensor = as_f32(input.tensor);
  }
  const float min =
      static_cast<float>(float_arg(node, "min_val", 1, -1.0, true));
  const float max =
      static_cast<float>(float_arg(node, "max_val", 2, 1.0, true));
  set_single_output(
      node,
      TensorRef{
          ggml_clamp(instance_.context.get(), input.tensor, min, max),
          input.sizes});
}

// ATen's elu is x > 0 ? scale * x : alpha * scale * expm1(input_scale * x), and
// ggml's x > 0 ? x : expm1(x).
void GraphBuilder::lower_elu(const Node& node) {
  for (const auto& [name, index] :
       {std::pair{"alpha", 1}, {"scale", 2}, {"input_scale", 3}}) {
    if (float_arg(node, name, index, 1.0, true) != 1.0) {
      throw std::runtime_error(
          "ggml: elu supports only alpha, scale and input_scale 1");
    }
  }
  lower_unary(node, ggml_elu);
}

// Reduces any dimensions: they are permuted to the end, where ggml sees them
// as one row.
std::pair<ggml_tensor*, std::vector<int64_t>> GraphBuilder::reduced_rows(
    const Node& node,
    const std::string& op) {
  TensorRef input = tensor_arg(node, "self", 0);
  // Computed in F32, as eager does for F16 and BF16; set() rounds back.
  input.tensor = half_as_f32(input.tensor);
  require_f32(node, input.tensor);
  const NamedArgument* dtype = find_arg(node, "dtype", 3);
  if (dtype != nullptr && dtype->arg.kind() != ArgKind::None) {
    throw std::runtime_error("ggml: " + op + " does not support dtype");
  }
  const size_t rank = input.sizes.size();
  const NamedArgument* dim_arg = find_arg(node, "dim", 1);
  std::vector<int64_t> dims;
  if (dim_arg != nullptr && dim_arg->arg.kind() != ArgKind::None) {
    dims = int_list(dim_arg->arg);
  }
  if (dims.empty()) {
    dims.resize(rank);
    std::iota(dims.begin(), dims.end(), 0);
  }
  std::ranges::transform(dims, dims.begin(), [rank](int64_t dim) {
    return normalize_dim(dim, rank);
  });
  std::ranges::sort(dims);
  if (std::ranges::adjacent_find(dims) != dims.end()) {
    throw std::runtime_error("ggml: " + op + " repeats a dimension");
  }
  const bool keepdim = bool_arg(node, "keepdim", 2, false);
  std::vector<int64_t> order;
  std::vector<int64_t> sizes;
  int64_t row = 1;
  for (size_t i = 0; i < rank; ++i) {
    const auto dim = static_cast<int64_t>(i);
    if (!std::ranges::binary_search(dims, dim)) {
      order.push_back(dim);
      sizes.push_back(input.sizes[i]);
    } else if (keepdim) {
      sizes.push_back(1);
    }
  }
  for (const int64_t dim : dims) {
    order.push_back(dim);
    row *= input.sizes[static_cast<size_t>(dim)];
  }
  if (row == 0) {
    throw std::runtime_error("ggml: " + op + " over an empty dimension");
  }
  if (!std::ranges::is_sorted(order)) {
    input = permuted(input, order);
  }
  ggml_tensor* rows = ggml_reshape_2d(
      instance_.context.get(),
      contiguous(input.tensor),
      row,
      static_cast<int64_t>(checked_numel(input.sizes)) / row);
  return {rows, std::move(sizes)};
}

void GraphBuilder::lower_mean(const Node& node) {
  auto [rows, sizes] = reduced_rows(node, "mean");
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* result = reshape(ctx, ggml_mean(ctx, rows), sizes);
  set_single_output(node, TensorRef{result, std::move(sizes)});
}

namespace {

// ggml-cuda adds up to 15 weighted slices in one kernel.
constexpr int64_t kMaxSummedSlices = 15;

// `product`'s operands when it multiplies a tensor of its shape by one scale
// per row (ne0 1), as MoE weights its experts' rows.
std::optional<std::pair<ggml_tensor*, ggml_tensor*>> row_scaled(
    const ggml_tensor* product) {
  if (product->op != GGML_OP_MUL || product->type != GGML_TYPE_F32) {
    return std::nullopt;
  }
  const auto scales = [product](const ggml_tensor* t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == 1 &&
        t->ne[1] == product->ne[1] && t->ne[2] == product->ne[2] &&
        t->ne[3] == product->ne[3];
  };
  const auto full = [product](const ggml_tensor* t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        ggml_are_same_shape(t, product);
  };
  ggml_tensor* a = product->src[0];
  ggml_tensor* b = product->src[1];
  if (full(a) && scales(b)) {
    return std::pair{a, b};
  }
  if (full(b) && scales(a)) {
    return std::pair{b, a};
  }
  return std::nullopt;
}

} // namespace

// A sum over one middle dim of 2 to 15 slices adds strided views of them
// rather than copying the dim innermost for a row reduction. A row-scaled
// product, as MoE weights its experts, is formed in the [inner, n, outer] shape
// the views read, as llama.cpp does, so ggml-cuda runs the product and the sum
// as one kernel.
bool GraphBuilder::lower_sum_of_slices(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  const NamedArgument* dtype = find_arg(node, "dtype", 3);
  const NamedArgument* dim_arg = find_arg(node, "dim", 1);
  if ((dtype != nullptr && dtype->arg.kind() != ArgKind::None) ||
      dim_arg == nullptr || dim_arg->arg.kind() == ArgKind::None ||
      (input.tensor->type != GGML_TYPE_F32 &&
       input.tensor->type != GGML_TYPE_F16 &&
       input.tensor->type != GGML_TYPE_BF16)) {
    return false;
  }
  const std::vector<int64_t> dims = int_list(dim_arg->arg);
  const size_t rank = input.sizes.size();
  if (dims.size() != 1 || rank < 2) {
    return false;
  }
  const auto dim = static_cast<size_t>(normalize_dim(dims[0], rank));
  const int64_t n = input.sizes[dim];
  if (dim == rank - 1 || n < 2 || n > kMaxSummedSlices) {
    return false;
  }
  const int64_t outer = dimension_product(input.sizes, 0, dim);
  const int64_t inner = dimension_product(input.sizes, dim + 1, rank);
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* x = contiguous(as_f32(input.tensor));
  const ggml_tensor* source = x;
  while (source->op == GGML_OP_RESHAPE) {
    source = source->src[0];
  }
  // The product is formed again here, after any in-place write lowered since
  // the original: so only when the sum is its one reader, through views, and
  // neither operand is storage the graph may write.
  const auto sole_reader = [this](ValueId id) {
    while (method_.graph.value(id).consumer_ids.size() == 1) {
      const NodeId producer = method_.graph.value(id).producer_id;
      if (!valid(producer)) {
        return true;
      }
      const Node& view = method_.graph.node(producer);
      const std::string key = view.is_call() ? op_key(view.target) : "";
      if (key != "aten.view.default" && key != "aten.view_copy.default" &&
          key != "aten.reshape.default" && key != "aten._unsafe_view.default") {
        return true;
      }
      id = tensor_arg_id(view, "self", 0);
    }
    return false;
  };
  const auto writable = [this](const ggml_tensor* t) {
    const ggml_tensor* root = storage_root(t);
    return persistent_storage_.contains(root) ||
        written_storage_.contains(root);
  };
  auto scaled =
      source->ne[0] == inner && sole_reader(tensor_arg_id(node, "self", 0))
      ? row_scaled(source)
      : std::nullopt;
  if (scaled && (writable(scaled->first) || writable(scaled->second))) {
    scaled.reset();
  }
  ggml_tensor* slices = scaled
      ? ggml_mul(
            ctx,
            ggml_reshape_3d(ctx, scaled->first, inner, n, outer),
            ggml_reshape_3d(ctx, scaled->second, 1, n, outer))
      : ggml_reshape_3d(ctx, x, inner, n, outer);
  // The views enter the graph before the adds, as llama.cpp orders them, which
  // ggml-cuda's fusion of consecutive adds needs.
  std::vector<ggml_tensor*> views;
  for (int64_t j = 0; j < n; ++j) {
    views.push_back(ggml_view_2d(
        ctx,
        slices,
        inner,
        outer,
        slices->nb[2],
        static_cast<size_t>(j) * slices->nb[1]));
    ggml_build_forward_expand(instance_.graph, views.back());
  }
  ggml_tensor* sum = views.front();
  for (size_t j = 1; j < views.size(); ++j) {
    sum = ggml_add(ctx, sum, views[j]);
    ggml_build_forward_expand(instance_.graph, sum);
  }
  std::vector<int64_t> sizes = input.sizes;
  if (bool_arg(node, "keepdim", 2, false)) {
    sizes[dim] = 1;
  } else {
    sizes.erase(sizes.begin() + static_cast<std::ptrdiff_t>(dim));
  }
  set_as_output_type(
      output_ids(node).at(0), TensorRef{reshape(ctx, sum, sizes), sizes});
  return true;
}

void GraphBuilder::lower_sum(const Node& node) {
  if (lower_sum_of_slices(node)) {
    return;
  }
  auto [rows, sizes] = reduced_rows(node, "sum");
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* result = reshape(ctx, ggml_sum_rows(ctx, rows), sizes);
  set_single_output(node, TensorRef{result, std::move(sizes)});
}

// ggml_argmax of each row as I32 indices for ggml_get_rows. GPU kernels give
// -1 for a row with no value above -FLT_MAX (all -inf, -FLT_MAX or NaN), so
// there the index is clamped to 0, an element of that row, in F32, which
// holds it exactly for rows of up to 2^24 values; row_max corrects the value.
ggml_tensor* GraphBuilder::row_argmax(ggml_tensor* rows) {
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* index = ggml_argmax(ctx, rows);
  if (!gpu_) {
    return index;
  }
  if (rows->ne[0] > kExactF32Integer) {
    throw std::runtime_error(
        "ggml: GPUs reduce rows of up to 2^24 values with an argmax");
  }
  return ggml_cast(
      ctx, ggml_relu(ctx, ggml_cast(ctx, index, GGML_TYPE_F32)), GGML_TYPE_I32);
}

// Each row's largest value, [1, 1, count], gathered at row_argmax. On GPUs a
// row with no value above -FLT_MAX gathers its first element instead, so a row
// select gives it -FLT_MAX if it holds one, else -inf; NaN is for the callers.
ggml_tensor* GraphBuilder::row_max(ggml_tensor* rows) {
  ggml_context* ctx = instance_.context.get();
  const int64_t width = rows->ne[0];
  const int64_t count = rows->ne[1];
  ggml_tensor* index = ggml_reshape_2d(ctx, row_argmax(rows), 1, count);
  ggml_tensor* values =
      ggml_get_rows(ctx, ggml_reshape_3d(ctx, rows, 1, width, count), index);
  if (!gpu_) {
    return values;
  }
  constexpr float kMax = std::numeric_limits<float>::max();
  const auto any_positive = [&](ggml_tensor* t) {
    return ggml_step(ctx, ggml_sum_rows(ctx, ggml_step(ctx, t)));
  };
  // x + FLT_MAX > 0 exactly where x > -FLT_MAX; x / 2 + FLT_MAX > 0 for every
  // x but -inf and NaN.
  ggml_tensor* found = any_positive(ggml_scale_bias(ctx, rows, 1.0f, kMax));
  ggml_tensor* holds_max = any_positive(ggml_scale_bias(ctx, rows, 0.5f, kMax));
  // -FLT_MAX where the row holds it, else -FLT_MAX - FLT_MAX = -inf.
  ggml_tensor* largest = ggml_scale_bias(
      ctx, ggml_scale_bias(ctx, holds_max, kMax, -kMax), 1.0f, -kMax);
  ggml_tensor* candidates = ggml_concat(
      ctx,
      ggml_reshape_3d(ctx, values, 1, 1, count),
      ggml_reshape_3d(ctx, largest, 1, 1, count),
      /*dim=*/1);
  ggml_tensor* picks = ggml_cast(
      ctx,
      ggml_reshape_2d(ctx, ggml_scale_bias(ctx, found, -1.0f, 1.0f), 1, count),
      GGML_TYPE_I32);
  return ggml_get_rows(ctx, candidates, picks);
}

// `values`, one per row of `rows`, with NaN where the row holds one: a row
// select picks the row's sum there, NaN too.
ggml_tensor* GraphBuilder::nan_where_rows_hold_nan(
    ggml_tensor* rows,
    ggml_tensor* values) {
  ggml_context* ctx = instance_.context.get();
  const int64_t count = rows->ne[1];
  ggml_tensor* candidates = ggml_concat(
      ctx,
      ggml_reshape_3d(ctx, values, 1, 1, count),
      ggml_reshape_3d(ctx, ggml_sum_rows(ctx, rows), 1, 1, count),
      /*dim=*/1);
  ggml_tensor* has_nan = ggml_step(ctx, ggml_sum_rows(ctx, nan_mask(rows)));
  ggml_tensor* picks =
      ggml_cast(ctx, ggml_reshape_2d(ctx, has_nan, 1, count), GGML_TYPE_I32);
  return ggml_get_rows(ctx, candidates, picks);
}

// Each row's largest element. Unlike max pooling, which starts from -FLT_MAX,
// this keeps an all -inf row at -inf. argmax skips NaN, which eager returns
// for a row holding one.
void GraphBuilder::lower_amax(const Node& node) {
  auto [rows, sizes] = reduced_rows(node, "amax");
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* result =
      reshape(ctx, nan_where_rows_hold_nan(rows, row_max(rows)), sizes);
  set_single_output(node, TensorRef{result, std::move(sizes)});
}

// ggml normalizes rows, so another dim is permuted to the end and back.
void GraphBuilder::lower_softmax(const Node& node) {
  TensorRef input = tensor_arg(node, "self", 0);
  // Computed in F32, as eager does for F16 and BF16; set() rounds back.
  input.tensor = half_as_f32(input.tensor);
  require_f32(node, input.tensor);
  const size_t rank = input.sizes.size();
  if (rank == 0) {
    throw std::runtime_error("ggml: softmax of a scalar is not supported");
  }
  const int64_t dim = normalize_dim(int_arg(node, "dim", 1, -1), rank);
  std::vector<int64_t> order;
  for (int64_t d = 0; d < static_cast<int64_t>(rank); ++d) {
    if (d != dim) {
      order.push_back(d);
    }
  }
  order.push_back(dim);
  const bool moved = dim != static_cast<int64_t>(rank) - 1;
  const TensorRef last = moved ? permuted(input, order) : input;
  ggml_context* ctx = instance_.context.get();
  const int64_t width = last.sizes.back();
  if (width == 0) {
    throw std::runtime_error("ggml: softmax over an empty dimension");
  }
  ggml_tensor* rows = ggml_reshape_2d(
      ctx,
      contiguous(last.tensor),
      width,
      static_cast<int64_t>(checked_numel(last.sizes)) / width);
  const ValueId id = output_ids(node).at(0);
  ggml_tensor* result = reshape(ctx, ggml_soft_max(ctx, rows), last.sizes);
  if (!moved) {
    set(id, TensorRef{result, input.sizes});
    return;
  }
  std::vector<int64_t> inverse(rank);
  for (size_t i = 0; i < rank; ++i) {
    inverse[static_cast<size_t>(order[i])] = static_cast<int64_t>(i);
  }
  set_view(id, permuted(TensorRef{result, last.sizes}, inverse));
}

namespace {

// The dtype eager compares two tensors in, as far as it matters here: two
// floating types in the wider one, F16 with BF16 in F32; a 0-d tensor takes a
// dimensioned one's dtype unless its category is higher. Two integer types
// compare exactly in F32 whatever their widths, so the left one stands in.
ScalarType compare_dtype(
    ScalarType a,
    bool a_dimensioned,
    ScalarType b,
    bool b_dimensioned) {
  const auto category = [](ScalarType t) {
    return t == ScalarType::Bool ? 0 : is_integer(t) ? 1 : 2;
  };
  if (a_dimensioned != b_dimensioned) {
    const ScalarType dimensioned = a_dimensioned ? a : b;
    const ScalarType zero_dim = a_dimensioned ? b : a;
    return category(zero_dim) > category(dimensioned) ? zero_dim : dimensioned;
  }
  if (a == b) {
    return a;
  }
  if (category(a) != category(b)) {
    return category(a) > category(b) ? a : b;
  }
  return category(a) == 2 ? ScalarType::Float : a;
}

} // namespace

// Comparisons produce 0/1 floats, with d = a - b and positive n where an
// operand is NaN. a <= b is 1 - step(step(d) + n), a >= b is
// 1 - step(step(-d) + n), a < b is step(-d), and a != b is
// step(step(d) + step(-d) + n). Non-strict comparisons omit n for integer
// and bool operands. Each operand is first rounded to its own dtype (a lowering
// may have left an F16 result in F32), then to the dtype eager compares in
// when that is F16 or BF16; a scalar takes a tensor's dtype within its
// category. Two integers compare exactly, which F32 matches within +-2^24, so
// integer operands must be ones F32 holds exactly (see
// require_exact_integers). Every comparison also defers integers computed
// from those by adds and subtracts, such as the positions an attention mask
// compares, to the host, which bounds each integer of that computation within
// +-2^24 from constants and shapes, or else on every run. F32 then keeps the
// sign of a - b and whether it is 0, which is all a comparison reads.
void GraphBuilder::lower_compare(const Node& node, Comparison comparison) {
  const ValueId left_id = tensor_arg_id(node, "self", 0);
  TensorRef left = tensor_arg(node, "self", 0);
  const NamedArgument& other = require_arg(node, "other", 1);
  ggml_context* ctx = instance_.context.get();
  const std::string op = comparison == Comparison::Le ? "le"
      : comparison == Comparison::Lt                  ? "lt"
      : comparison == Comparison::Ge                  ? "ge"
                                                      : "ne";
  const ScalarType left_dtype =
      method_.graph.value(left_id).tensor_meta().dtype;
  constexpr bool defer_to_host = true;
  const auto round_to = [&](ggml_tensor* t, ScalarType dtype) {
    if (dtype != ScalarType::Half && dtype != ScalarType::BFloat16) {
      return t;
    }
    const ggml_type half =
        dtype == ScalarType::Half ? GGML_TYPE_F16 : GGML_TYPE_BF16;
    return t->type == half ? t : ggml_cast(ctx, as_f32(t), half);
  };
  ggml_tensor* difference = nullptr;
  const bool equality = comparison == Comparison::Ne;
  // Positive where an operand is NaN, for equality and non-strict comparisons.
  ggml_tensor* nan_operand = nullptr;
  std::vector<int64_t> sizes = left.sizes;
  // Non-strict comparisons also read nan_operand for floating operands.
  const auto needs_nan = [&](ScalarType dtype) {
    return equality ||
        ((comparison == Comparison::Le || comparison == Comparison::Ge) &&
         !is_integer(dtype) && dtype != ScalarType::Bool);
  };
  if (other.arg.kind() == ArgKind::Tensor) {
    const ValueId right_id = other.arg.as_tensor().id;
    TensorRef right = tensor(right_id);
    const ScalarType right_dtype =
        method_.graph.value(right_id).tensor_meta().dtype;
    const ScalarType dtype = compare_dtype(
        left_dtype, !left.sizes.empty(), right_dtype, !right.sizes.empty());
    if (is_integer(dtype)) {
      require_exact_integers(left_id, op + "'s self", defer_to_host);
      require_exact_integers(right_id, op + "'s other", defer_to_host);
    }
    left.tensor = round_to(round_to(left.tensor, left_dtype), dtype);
    right.tensor = round_to(round_to(right.tensor, right_dtype), dtype);
    if (const std::optional<int64_t> extent = key_extent_of(node)) {
      // An attention mask over a key prefix: only the per-key operand
      // spans the key axis.
      left = last_axis_prefix(left, *extent);
      right = last_axis_prefix(right, *extent);
    }
    BinaryOperands operands = tensor_operands(left, right, /*force_f32=*/true);
    difference = ggml_sub(ctx, operands.lhs, operands.rhs);
    if (needs_nan(dtype)) {
      nan_operand =
          ggml_add(ctx, nan_mask(operands.lhs), nan_mask(operands.rhs));
    }
    sizes = std::move(operands.sizes);
  } else {
    auto scalar = static_cast<float>(float_arg(node, "other", 1, 0));
    if (is_integer(left_dtype) && other.arg.kind() == ArgKind::Int) {
      require_exact_integers(left_id, op + "'s self", defer_to_host);
      const int64_t value = int_value(other.arg);
      if (value < -kExactF32Integer || value > kExactF32Integer) {
        throw std::out_of_range(
            "ggml: " + op +
            "'s other is outside +-2^24, which F32 holds "
            "exactly");
      }
    } else if (left_dtype == ScalarType::Half) {
      scalar = ggml_fp16_to_fp32(ggml_fp32_to_fp16(scalar));
    } else if (left_dtype == ScalarType::BFloat16) {
      scalar = ggml_bf16_to_fp32(ggml_fp32_to_bf16(scalar));
    }
    ggml_tensor* self = contiguous(as_f32(round_to(left.tensor, left_dtype)));
    difference = ggml_scale_bias(ctx, self, 1.0f, -scalar);
    if (needs_nan(std::isnan(scalar) ? ScalarType::Float : left_dtype)) {
      // A NaN scalar makes every difference NaN.
      nan_operand = nan_mask(std::isnan(scalar) ? difference : self);
    }
  }
  ggml_tensor* result = nullptr;
  switch (comparison) {
    case Comparison::Le:
    case Comparison::Ge: {
      // A NaN operand makes either non-strict comparison false.
      ggml_tensor* ordered_difference =
          comparison == Comparison::Ge ? ggml_neg(ctx, difference) : difference;
      ggml_tensor* above = ggml_step(ctx, ordered_difference);
      if (nan_operand != nullptr) {
        above = ggml_step(ctx, ggml_add(ctx, above, nan_operand));
      }
      result = ggml_scale_bias(ctx, above, -1.0f, 1.0f);
      break;
    }
    case Comparison::Lt:
      result = ggml_step(ctx, ggml_neg(ctx, difference));
      break;
    case Comparison::Ne:
      result = ggml_step(
          ctx,
          ggml_add(
              ctx,
              ggml_add(
                  ctx,
                  ggml_step(ctx, difference),
                  ggml_step(ctx, ggml_neg(ctx, difference))),
              nan_operand));
      break;
  }
  set_single_output(node, TensorRef{result, std::move(sizes)});
}

// Sets `id` to `result` in the value's declared type. Bools stay 0/1 floats.
void GraphBuilder::set_as_output_type(ValueId id, TensorRef result) {
  result.tensor = in_output_type(id, result.tensor);
  set(id, std::move(result));
}

void GraphBuilder::lower_log10(const Node& node) {
  const ValueId id = tensor_arg_id(node, "self", 0);
  if (method_.graph.value(id).tensor_meta().dtype != ScalarType::Float) {
    throw std::runtime_error("ggml: log10 requires float32 input");
  }
  const TensorRef input = tensor(id);
  require_f32(node, input.tensor);
  ggml_context* ctx = instance_.context.get();
  constexpr float kInvLn10 = 0.4342944819032518f;
  ggml_tensor* result =
      ggml_scale(ctx, ggml_log(ctx, contiguous(input.tensor)), kInvLn10);
  set_single_output(node, TensorRef{result, input.sizes});
}

// 1 where x is NaN, else 0, in F32: |x| + 1 is NaN only for a NaN x.
ggml_tensor* GraphBuilder::nan_mask(ggml_tensor* x) {
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* plus_one =
      ggml_scale_bias(ctx, ggml_abs(ctx, contiguous(as_f32(x))), 1.0f, 1.0f);
  return ggml_scale_bias(ctx, ggml_step(ctx, plus_one), -1.0f, 1.0f);
}

// The result is F32, which holds integers exactly up to 2^24, and ggml
// derives the length from the F32 bounds.
void GraphBuilder::lower_arange(const Node& node) {
  const double start = float_arg(node, "start", 0, 0.0);
  const double end = float_arg(node, "end", 1, 0.0);
  const double step = float_arg(node, "step", 2, 1.0, true);
  if (step <= 0.0 || end <= start) {
    throw std::runtime_error(
        "ggml: arange needs a positive step and end above start");
  }
  constexpr double kExactF32 = 1 << 24;
  if (std::abs(start) > kExactF32 || std::abs(end) > kExactF32) {
    throw std::runtime_error("ggml: arange bounds must be within 2^24");
  }
  ggml_tensor* result = ggml_arange(
      instance_.context.get(),
      static_cast<float>(start),
      static_cast<float>(end),
      static_cast<float>(step));
  if (result->ne[0] != static_cast<int64_t>(std::ceil((end - start) / step))) {
    throw std::runtime_error("ggml: arange length changes in F32");
  }
  set_single_output(node, TensorRef{result, {result->ne[0]}});
}

// softplus(x) = x where beta * x > threshold, else log1p(exp(beta * x)) / beta.
// ggml_softplus is the beta 1, threshold 20 case; its value past 20 is
// log1p(exp(y)) rounded to F32, so other betas and thresholds scale its input
// and output and pick x by row gather, as where does.
void GraphBuilder::lower_softplus(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  const double beta = float_arg(node, "beta", 1, 1.0);
  const double threshold = float_arg(node, "threshold", 2, 20.0);
  if (beta == 0.0) {
    throw std::runtime_error("ggml: softplus needs a nonzero beta");
  }
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* x = contiguous(as_f32(input.tensor));
  if (beta == 1.0 && threshold == 20.0) {
    set_as_output_type(
        output_ids(node).at(0), TensorRef{ggml_softplus(ctx, x), input.sizes});
    return;
  }
  ggml_tensor* y = ggml_scale(ctx, x, static_cast<float>(beta));
  ggml_tensor* soft =
      ggml_scale(ctx, ggml_softplus(ctx, y), static_cast<float>(1.0 / beta));
  const int64_t count = ggml_nelements(x);
  ggml_tensor* candidates = ggml_concat(
      ctx,
      ggml_reshape_3d(ctx, soft, 1, 1, count),
      ggml_reshape_3d(ctx, x, 1, 1, count),
      /*dim=*/1);
  ggml_tensor* past = ggml_step(
      ctx, ggml_scale_bias(ctx, y, 1.0f, -static_cast<float>(threshold)));
  ggml_tensor* picks =
      ggml_cast(ctx, ggml_reshape_2d(ctx, past, 1, count), GGML_TYPE_I32);
  set_as_output_type(
      output_ids(node).at(0),
      TensorRef{
          reshape(ctx, ggml_get_rows(ctx, candidates, picks), input.sizes),
          input.sizes});
}

// `ref` in F32, repeated to `sizes` if it broadcasts, contiguous.
ggml_tensor* GraphBuilder::broadcast_f32(
    const TensorRef& ref,
    const std::vector<int64_t>& sizes) {
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* t = as_f32(ref.tensor);
  if (reversed_extents(ref.sizes) != reversed_extents(sizes)) {
    t = ggml_repeat(ctx, t, new_tensor(ctx, GGML_TYPE_F32, sizes));
  }
  return contiguous(t);
}

void GraphBuilder::lower_where(const Node& node) {
  const ValueId condition_id = tensor_arg_id(node, "condition", 0);
  if (method_.graph.value(condition_id).tensor_meta().dtype !=
      ScalarType::Bool) {
    throw std::runtime_error("ggml: where's condition must be a bool tensor");
  }
  const TensorRef condition = tensor(condition_id);
  const ValueId output = output_ids(node).at(0);
  const bool integer_output =
      is_integer(method_.graph.value(output).tensor_meta().dtype);
  ggml_context* ctx = instance_.context.get();
  const auto candidate = [&](const char* name, size_t index) {
    const ValueId id = tensor_arg_id(node, name, index);
    TensorRef ref = tensor(id);
    const ScalarType dtype = method_.graph.value(id).tensor_meta().dtype;
    if (dtype == ScalarType::Bool) {
      ref.tensor =
          ggml_step(ctx, ggml_abs(ctx, contiguous(as_f32(ref.tensor))));
    } else if (integer_output) {
      if (!is_integer(dtype)) {
        throw std::runtime_error(
            "ggml: floating where candidate for integer output");
      }
      require_exact_integers(
          id, std::string("where's ") + name, /*defer_to_host=*/true);
    }
    return ref;
  };
  const TensorRef self = candidate("self", 1);
  const TensorRef other = candidate("other", 2);
  const std::vector<int64_t> sizes = broadcast_shape(
      broadcast_shape(condition.sizes, self.sizes), other.sizes);
  const auto count = static_cast<int64_t>(checked_numel(sizes));
  if (count == 0) {
    throw std::runtime_error(
        "ggml: tensors without elements are not supported");
  }
  ggml_tensor* self_values = broadcast_f32(self, sizes);
  ggml_tensor* other_rows =
      ggml_reshape_3d(ctx, broadcast_f32(other, sizes), 1, 1, count);
  ggml_tensor* truth =
      ggml_step(ctx, ggml_abs(ctx, broadcast_f32(condition, sizes)));
  ggml_tensor* picks =
      ggml_cast(ctx, ggml_reshape_2d(ctx, truth, 1, count), GGML_TYPE_I32);
  ggml_tensor* result;
  if (gpu_ && count <= std::numeric_limits<int>::max() / 2) {
    // CUDA and HIP scatter one element per thread. False entries overwrite
    // self in the first plane and true entries write to the scratch plane.
    // The pad kernel indexes both planes in signed 32-bit arithmetic.
    ggml_tensor* planes =
        ggml_pad(ctx, ggml_reshape_1d(ctx, self_values, count), 0, 1, 0, 0);
    ggml_tensor* rows =
        ggml_view_3d(ctx, planes, 1, 2, count, planes->nb[1], planes->nb[0], 0);
    result = ggml_view_1d(
        ctx, ggml_set_rows(ctx, rows, other_rows, picks), count, 0);
  } else {
    ggml_tensor* candidates = ggml_concat(
        ctx,
        other_rows,
        ggml_reshape_3d(ctx, self_values, 1, 1, count),
        /*dim=*/1);
    result = ggml_get_rows(ctx, candidates, picks);
  }
  set_as_output_type(output, TensorRef{reshape(ctx, result, sizes), sizes});
}

// ggml_fill only writes, so the tensor it takes the shape from is never read.
// The size must fit the declared output, whose bounds the package's limits
// hold, before a tensor of that size is made.
void GraphBuilder::lower_full(
    const Node& node,
    const std::vector<int64_t>& sizes) {
  const std::vector<ValueId> ids = output_ids(node);
  if (ids.size() != 1) {
    throw std::runtime_error(
        "ggml: " + node.target + " must produce one tensor");
  }
  const TensorMeta& meta = method_.graph.value(ids.front()).tensor_meta();
  if (!meta.accepts_sizes(sizes)) {
    throw std::runtime_error(
        "ggml: " + node.target + "'s size does not fit its output");
  }
  const auto [fill_name, fill_position] =
      fill_parameter(op_key(node.target)).value();
  const NamedArgument& fill = require_arg(node, fill_name, fill_position);
  double value = fill.arg.kind() == ArgKind::Bool
      ? (bool_arg(node, fill_name, fill_position, false) ? 1.0 : 0.0)
      : float_arg(node, fill_name, fill_position, 0.0);
  const ScalarType dtype = meta.dtype;
  if (dtype == ScalarType::Bool) {
    value = value != 0.0 ? 1.0 : 0.0;
  }
  if (is_integer(dtype)) {
    if (!std::isfinite(value)) {
      throw std::runtime_error(
          "ggml: " + node.target + " needs a finite integer fill value");
    }
    value = std::trunc(value);
    if (std::abs(value) > static_cast<double>(kExactF32Integer)) {
      throw std::out_of_range(
          "ggml: " + node.target +
          "'s integer fill value is outside +-2^24, which F32 holds exactly");
    }
  }
  ggml_context* ctx = instance_.context.get();
  // ggml fills F32 and F16 tensors; other dtypes fill in F32 and convert.
  if (dtype == ScalarType::Half) {
    ggml_tensor* result = ggml_fill(
        ctx, new_tensor(ctx, GGML_TYPE_F16, sizes), static_cast<float>(value));
    set(ids.front(), TensorRef{result, sizes});
    return;
  }
  ggml_tensor* result = ggml_fill(
      ctx, new_tensor(ctx, GGML_TYPE_F32, sizes), static_cast<float>(value));
  set_as_output_type(ids.front(), TensorRef{result, sizes});
}

// The functional form of copy_: src broadcast to self's shape, in self's
// dtype. Bools are carried as 0/1 floats, so only a bool src fills one, and an
// integer src must be exact in F32.
void GraphBuilder::lower_functional_copy(const Node& node) {
  const TensorRef self = tensor_arg(node, "self", 0);
  const ValueId src_id = tensor_arg_id(node, "src", 1);
  const TensorRef src = tensor(src_id);
  const ValueId id = output_ids(node).at(0);
  const ScalarType dtype = method_.graph.value(id).tensor_meta().dtype;
  const ScalarType src_dtype = method_.graph.value(src_id).tensor_meta().dtype;
  if (dtype == ScalarType::Bool && src_dtype != ScalarType::Bool) {
    throw std::runtime_error("ggml: copy into a bool tensor needs a bool src");
  }
  if (broadcast_shape(src.sizes, self.sizes) != self.sizes) {
    throw std::runtime_error("ggml: copy's src does not broadcast to self");
  }
  if (dtype == ScalarType::Long && !is_integer(src_dtype) &&
      src_dtype != ScalarType::Bool) {
    if (written_values_.contains(src_id)) {
      throw std::runtime_error(
          "ggml: cannot bound a floating copy source modified in place");
    }
    instance_.float_to_long_sources.insert(src_id);
  } else if (is_integer(dtype)) {
    require_exact_integers(src_id, "copy's src", /*defer_to_host=*/true);
  }
  set(id,
      TensorRef{
          materialize(in_output_type(id, broadcast_f32(src, self.sizes))),
          self.sizes});
}

// `result` in value `id`'s declared type. Bools stay 0/1 floats.
ggml_tensor* GraphBuilder::in_output_type(ValueId id, ggml_tensor* result) {
  const TensorMeta& meta = method_.graph.value(id).tensor_meta();
  if (meta.dtype == ScalarType::Bool) {
    return result;
  }
  const ggml_type type = compute_type(meta);
  return result->type == type
      ? result
      : ggml_cast(instance_.context.get(), result, type);
}

} // namespace ptn::ggml_detail
