// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlGraphBuilder.h>

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <ggml.h>

#include <executorch/backends/native/runtime/Method.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlTypes.h>

namespace ptn::ggml_detail {

// pad lists (left, right) pairs from the last dim inward, which is ggml's
// ne order.
void GraphBuilder::lower_constant_pad(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  const std::vector<int64_t> pad = int_list(require_arg(node, "pad", 1).arg);
  const size_t rank = input.sizes.size();
  if (pad.size() % 2 != 0 || pad.size() / 2 > rank || rank > 4) {
    throw std::runtime_error("ggml: invalid constant_pad_nd padding");
  }
  std::array<int, 8> amounts{};
  std::vector<int64_t> sizes = input.sizes;
  for (size_t i = 0; i < pad.size(); ++i) {
    if (pad[i] < 0) {
      throw std::runtime_error("ggml: constant_pad_nd cannot crop");
    }
    amounts[i] = static_cast<int>(pad[i]);
    sizes[rank - 1 - i / 2] += pad[i];
  }
  if (std::ranges::all_of(amounts, [](int p) { return p == 0; })) {
    set_single_output(node, TensorRef{materialize(input.tensor), input.sizes});
    return;
  }
  if (float_arg(node, "value", 2, 0.0, true) != 0.0) {
    throw std::runtime_error("ggml: constant_pad_nd only pads with zeros");
  }
  // Exact in F32; set() rounds an F16 or BF16 result back.
  ggml_tensor* x = half_as_f32(input.tensor);
  require_f32(node, x);
  ggml_tensor* result = ggml_pad_ext(
      instance_.context.get(),
      contiguous(x),
      amounts[0],
      amounts[1],
      amounts[2],
      amounts[3],
      amounts[4],
      amounts[5],
      amounts[6],
      amounts[7]);
  set_single_output(node, TensorRef{result, std::move(sizes)});
}

void GraphBuilder::lower_reflection_pad(const Node& node, size_t spatial_dims) {
  const ValueId id = tensor_arg_id(node, "self", 0);
  const auto dtype = method_.graph.value(id).tensor_meta().dtype;
  if (dtype != ScalarType::Float && dtype != ScalarType::Half &&
      dtype != ScalarType::BFloat16) {
    throw std::runtime_error(
        "ggml: reflection padding requires floating-point input");
  }
  TensorRef input = view(id);
  auto& sizes = input.sizes;
  const size_t rank = sizes.size();
  if ((rank != spatial_dims + 1 && rank != spatial_dims + 2) ||
      sizes[rank - spatial_dims - 1] <= 0) {
    throw std::runtime_error(
        "ggml: reflection padding requires channel and spatial dimensions, with an optional batch");
  }
  const auto pad = int_list(require_arg(node, "padding", 1).arg);
  if (pad.size() != 2 * spatial_dims) {
    throw std::runtime_error(
        "ggml: reflection padding requires two amounts per spatial dimension");
  }

  ggml_context* ctx = instance_.context.get();
  ggml_tensor* result = half_as_f32(input.tensor);
  require_f32(node, result);
  for (size_t axis = 0; axis < spatial_dims; ++axis) {
    auto& extent = sizes[rank - 1 - axis];
    const int64_t left = pad[2 * axis];
    const int64_t right = pad[2 * axis + 1];
    // GGML's CPU kernel copies each input row with an int-sized count.
    if (extent > std::numeric_limits<int>::max() || left < 0 ||
        left >= extent || right < 0 || right >= extent) {
      throw std::runtime_error(
          "ggml: reflection padding requires an int-sized dimension and "
          "nonnegative amounts smaller than that dimension");
    }
    if (left == 0 && right == 0) {
      continue;
    }
    std::array<int, 4> axes{0, 1, 2, 3};
    std::swap(axes[0], axes[axis]);
    const auto swap_with_width = [&](ggml_tensor* t) {
      return axis == 0
          ? t
          : ggml_permute(ctx, t, axes[0], axes[1], axes[2], axes[3]);
    };
    result = ggml_pad_reflect_1d(
        ctx,
        contiguous(swap_with_width(result)),
        static_cast<int>(left),
        static_cast<int>(right));
    result = swap_with_width(result);
    extent += left + right;
  }
  result = result == input.tensor ? materialize(result) : contiguous(result);
  set_single_output(node, TensorRef{result, std::move(sizes)});
}

void GraphBuilder::lower_reshape(const Node& node) {
  TensorRef input = tensor_arg(node, "self", 0);
  if (op_key(node.target) == "aten.view_copy.default") {
    input.tensor = snapshot(input.tensor);
  }
  std::vector<int64_t> sizes = int_list(require_arg(node, "shape", 1).arg);
  int64_t inferred = -1;
  size_t known = 1;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] == -1) {
      if (inferred != -1) {
        throw std::runtime_error("ggml: reshape has multiple inferred dims");
      }
      inferred = static_cast<int64_t>(i);
    } else if (sizes[i] < 0) {
      throw std::runtime_error("ggml: reshape has invalid dimension");
    } else {
      const size_t extent = static_cast<size_t>(sizes[i]);
      if (extent != 0 && known > SIZE_MAX / extent) {
        throw std::runtime_error("ggml: reshape shape is not representable");
      }
      known *= extent;
    }
  }
  if (inferred >= 0) {
    const size_t total = checked_numel(input.sizes);
    if (known == 0 || total % known != 0) {
      throw std::runtime_error("ggml: reshape cannot infer dimension");
    }
    sizes[static_cast<size_t>(inferred)] = static_cast<int64_t>(total / known);
  }
  if (checked_numel(sizes) != checked_numel(input.sizes)) {
    throw std::runtime_error("ggml: reshape changes the element count");
  }
  set_single_output(
      node,
      TensorRef{reshape(instance_.context.get(), input.tensor, sizes), sizes});
}

// `input` with its dims in `dims` order, as aten.permute; a view.
TensorRef GraphBuilder::permuted(
    const TensorRef& input,
    const std::vector<int64_t>& dims) {
  const size_t rank = input.sizes.size();
  if (dims.size() != rank) {
    throw std::runtime_error("ggml: invalid permutation rank");
  }
  std::vector<size_t> src(rank);
  std::vector<bool> seen(rank);
  for (size_t out_dim = 0; out_dim < rank; ++out_dim) {
    src[out_dim] = static_cast<size_t>(normalize_dim(dims[out_dim], rank));
    if (seen[src[out_dim]]) {
      throw std::runtime_error("ggml: repeated permutation dimension");
    }
    seen[src[out_dim]] = true;
  }
  std::vector<int64_t> sizes(rank);
  for (size_t d = 0; d < rank; ++d) {
    sizes[d] = input.sizes[src[d]];
  }
  const size_t lead = rank - fold_leading_ones(input.sizes).size();
  const bool keeps_leading = std::all_of(
      src.begin(), src.begin() + lead, [lead](size_t d) { return d < lead; });
  if (needs_flat_storage(input.sizes) || needs_flat_storage(sizes) ||
      !keeps_leading) {
    if (rank > kMaxFlatStorageRank) {
      throw std::runtime_error(
          "ggml: high-rank permutation supports logical rank at most " +
          std::to_string(kMaxFlatStorageRank));
    }
    storage_shape(input.sizes);
    storage_shape(sizes);
    ggml_context* ctx = instance_.context.get();
    ggml_tensor* result = contiguous(input.tensor);
    std::vector<size_t> order(rank);
    std::iota(order.begin(), order.end(), 0);
    std::vector<int64_t> current = input.sizes;
    const auto product = [&](size_t begin, size_t end) {
      return static_cast<int64_t>(checked_numel(std::vector<int64_t>(
          current.begin() + begin, current.begin() + end)));
    };
    // Move one logical axis across a block of adjacent axes at a time.
    for (size_t i = 0; i < rank; ++i) {
      const size_t j = static_cast<size_t>(
          std::find(order.begin() + i, order.end(), src[i]) - order.begin());
      if (i == j) {
        continue;
      }
      result = ggml_reshape_4d(
          ctx,
          result,
          product(j + 1, rank),
          current[j],
          product(i, j),
          product(0, i));
      result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));
      std::rotate(order.begin() + i, order.begin() + j, order.begin() + j + 1);
      std::rotate(
          current.begin() + i, current.begin() + j, current.begin() + j + 1);
    }
    return TensorRef{reshape(ctx, result, sizes), std::move(sizes)};
  }
  std::array<int, 4> axes{0, 1, 2, 3};
  for (size_t out_dim = lead; out_dim < rank; ++out_dim) {
    // ggml_permute maps source axis i to result axis axes[i].
    axes[rank - 1 - src[out_dim]] = static_cast<int>(rank - 1 - out_dim);
  }
  ggml_tensor* result = ggml_permute(
      instance_.context.get(),
      input.tensor,
      axes[0],
      axes[1],
      axes[2],
      axes[3]);
  return TensorRef{result, std::move(sizes)};
}

void GraphBuilder::lower_permute(const Node& node) {
  set_single_view(
      node,
      permuted(
          view_arg(node, "self", 0),
          int_list(require_arg(node, "dims", 1).arg)));
}

void GraphBuilder::lower_transpose(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  const int64_t d0 =
      normalize_dim(int_arg(node, "dim0", 1, 0), input.sizes.size());
  const int64_t d1 =
      normalize_dim(int_arg(node, "dim1", 2, 0), input.sizes.size());
  std::vector<int64_t> dims(input.sizes.size());
  std::iota(dims.begin(), dims.end(), 0);
  std::swap(dims[static_cast<size_t>(d0)], dims[static_cast<size_t>(d1)]);
  Node synthetic = node;
  synthetic.inputs = {
      {.name = "self", .arg = require_arg(node, "self", 0).arg},
      {.name = "dims", .arg = IntListArg{dims, {}}},
  };
  lower_permute(synthetic);
}

void GraphBuilder::lower_copy_or_alias(const Node& node, bool alias) {
  const TensorRef input = tensor_arg(node, "self", 0);
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* in = input.tensor;
  ggml_tensor* result = nullptr;
  if (alias) {
    // ggml_view_tensor sets only view_src, so the graph would not reach the
    // producer of the aliased tensor.
    result = ggml_view_4d(
        ctx,
        in,
        in->ne[0],
        in->ne[1],
        in->ne[2],
        in->ne[3],
        in->nb[1],
        in->nb[2],
        in->nb[3],
        0);
  } else {
    result = materialize(in);
  }
  set_single_output(node, TensorRef{result, input.sizes});
}

namespace {

// The ggml axis of `dim`, or none for a leading 1 that a tensor above rank 4
// folds away; a view along such a dim can only start at 0.
std::optional<size_t> ggml_axis(const std::vector<int64_t>& sizes, size_t dim) {
  if (sizes.size() - dim > fold_leading_ones(sizes).size()) {
    return std::nullopt;
  }
  return sizes.size() - 1 - dim;
}

// A contiguous tensor seen as [inner, mid, outer] around ggml dim `gdim`.
struct Split {
  int64_t inner = 1;
  int64_t mid = 1;
  int64_t outer = 1;
};

Split split_at(const ggml_tensor* tensor, size_t gdim) {
  Split split;
  for (size_t i = 0; i < gdim; ++i) {
    split.inner *= tensor->ne[i];
  }
  split.mid = tensor->ne[gdim];
  for (size_t i = gdim + 1; i < GGML_MAX_DIMS; ++i) {
    split.outer *= tensor->ne[i];
  }
  return split;
}

// ggml_concat of `a` and `b` along ggml dim `gdim`. ggml-cuda concatenates
// contiguous operands with one kernel per ne[3] slice, so contiguous operands
// with several are concatenated as [inner, mid, outer] around `gdim` instead.
ggml_tensor*
concat(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b, size_t gdim) {
  if (gdim == 3 || a->ne[3] == 1 || !ggml_is_contiguous(a) ||
      !ggml_is_contiguous(b)) {
    return ggml_concat(ctx, a, b, static_cast<int>(gdim));
  }
  const Split left = split_at(a, gdim);
  const Split right = split_at(b, gdim);
  ggml_tensor* out = ggml_concat(
      ctx,
      ggml_reshape_3d(ctx, a, left.inner, left.mid, left.outer),
      ggml_reshape_3d(ctx, b, right.inner, right.mid, right.outer),
      1);
  std::array<int64_t, GGML_MAX_DIMS> ne{};
  std::copy(std::begin(a->ne), std::end(a->ne), ne.begin());
  ne[gdim] += b->ne[gdim];
  return ggml_reshape_4d(ctx, out, ne[0], ne[1], ne[2], ne[3]);
}

} // namespace

void GraphBuilder::lower_slice(const Node& node, bool copy) {
  const TensorRef input = tensor_arg(node, "self", 0);
  const int64_t dim =
      normalize_dim(int_arg(node, "dim", 1, 0), input.sizes.size());
  int64_t start = int_arg(node, "start", 2, 0, true);
  int64_t end =
      int_arg(node, "end", 3, input.sizes[static_cast<size_t>(dim)], true);
  const int64_t step = int_arg(node, "step", 4, 1, true);
  if (step != 1) {
    throw std::runtime_error("ggml: slice step must be one");
  }
  const int64_t extent = input.sizes[static_cast<size_t>(dim)];
  start = std::clamp(start < 0 ? start + extent : start, int64_t{0}, extent);
  end = std::clamp(end < 0 ? end + extent : end, start, extent);
  std::vector<int64_t> sizes = input.sizes;
  sizes[static_cast<size_t>(dim)] = end - start;
  const std::optional<size_t> gdim =
      ggml_axis(input.sizes, static_cast<size_t>(dim));
  ggml_tensor* result = view_with_shape(
      instance_.context.get(),
      input.tensor,
      sizes,
      gdim ? static_cast<size_t>(start) * input.tensor->nb[*gdim] : 0);
  if (copy) {
    set_single_view(node, TensorRef{result, std::move(sizes)});
    return;
  }
  set_single_output(node, TensorRef{result, std::move(sizes)});
}

void GraphBuilder::lower_select(const Node& node, bool copy) {
  const TensorRef input = tensor_arg(node, "self", 0);
  const int64_t dim =
      normalize_dim(int_arg(node, "dim", 1, 0), input.sizes.size());
  int64_t index = int_arg(node, "index", 2, 0);
  const int64_t extent = input.sizes[static_cast<size_t>(dim)];
  index = index < 0 ? index + extent : index;
  if (index < 0 || index >= extent) {
    throw std::runtime_error("ggml: select index is out of range");
  }
  std::vector<int64_t> view_sizes = input.sizes;
  view_sizes[static_cast<size_t>(dim)] = 1;
  const std::optional<size_t> gdim =
      ggml_axis(input.sizes, static_cast<size_t>(dim));
  ggml_tensor* result = view_with_shape(
      instance_.context.get(),
      input.tensor,
      view_sizes,
      gdim ? static_cast<size_t>(index) * input.tensor->nb[*gdim] : 0);
  result = copy ? materialize(result) : contiguous(result);
  std::vector<int64_t> sizes = input.sizes;
  sizes.erase(sizes.begin() + dim);
  result = reshape(instance_.context.get(), result, sizes);
  set_single_output(node, TensorRef{result, std::move(sizes)});
}

void GraphBuilder::lower_unsqueeze(const Node& node) {
  TensorRef input = tensor_arg(node, "self", 0);
  if (op_key(node.target) == "aten.unsqueeze_copy.default") {
    input.tensor = snapshot(input.tensor);
  }
  int64_t dim = int_arg(node, "dim", 1, 0);
  const int64_t rank = static_cast<int64_t>(input.sizes.size() + 1);
  if (dim < 0) {
    dim += rank;
  }
  if (dim < 0 || dim >= rank) {
    throw std::runtime_error("ggml: unsqueeze dimension is out of range");
  }
  std::vector<int64_t> sizes = input.sizes;
  sizes.insert(sizes.begin() + dim, 1);
  set_single_output(
      node,
      TensorRef{reshape(instance_.context.get(), input.tensor, sizes), sizes});
}

void GraphBuilder::lower_squeeze(const Node& node) {
  TensorRef input = tensor_arg(node, "self", 0);
  if (op_key(node.target) == "aten.squeeze_copy.dims") {
    input.tensor = snapshot(input.tensor);
  }
  std::vector<int64_t> dims = int_list(require_arg(node, "dim", 1).arg);
  std::vector<bool> remove(input.sizes.size());
  for (int64_t dim : dims) {
    dim = normalize_dim(dim, input.sizes.size());
    if (input.sizes[static_cast<size_t>(dim)] == 1) {
      remove[static_cast<size_t>(dim)] = true;
    }
  }
  std::vector<int64_t> sizes;
  for (size_t i = 0; i < input.sizes.size(); ++i) {
    if (!remove[i]) {
      sizes.push_back(input.sizes[i]);
    }
  }
  set_single_output(
      node,
      TensorRef{reshape(instance_.context.get(), input.tensor, sizes), sizes});
}

void GraphBuilder::lower_expand(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  std::vector<int64_t> sizes = int_list(require_arg(node, "size", 1).arg);
  if (sizes.size() < input.sizes.size()) {
    throw std::runtime_error("ggml: expand cannot drop dimensions");
  }
  // A mask expanded over its key prefix only (see key_extents_).
  if (const std::optional<int64_t> extent = key_extent_of(node)) {
    sizes.back() = *extent;
  }
  const size_t offset = sizes.size() - input.sizes.size();
  for (size_t i = 0; i < sizes.size(); ++i) {
    const int64_t in = i < offset ? 1 : input.sizes[i - offset];
    if (sizes[i] == -1 && i >= offset) {
      sizes[i] = in;
    }
    if (sizes[i] < 0 || (in != 1 && in != sizes[i])) {
      throw std::runtime_error("ggml: expand size is incompatible with input");
    }
  }
  if (needs_flat_storage(input.sizes) || needs_flat_storage(sizes)) {
    storage_shape(sizes);
    ggml_context* ctx = instance_.context.get();
    ggml_tensor* result = contiguous(input.tensor);
    std::vector<int64_t> current(sizes.size(), 1);
    std::copy(input.sizes.begin(), input.sizes.end(), current.begin() + offset);
    for (size_t d = 0; d < sizes.size(); ++d) {
      if (current[d] == sizes[d]) {
        continue;
      }
      const int64_t inner = static_cast<int64_t>(checked_numel(
          std::vector<int64_t>(current.begin() + d + 1, current.end())));
      const int64_t outer = static_cast<int64_t>(checked_numel(
          std::vector<int64_t>(current.begin(), current.begin() + d)));
      result = ggml_reshape_3d(ctx, result, inner, 1, outer);
      ggml_tensor* shape =
          ggml_new_tensor_3d(ctx, result->type, inner, sizes[d], outer);
      result = ggml_repeat(ctx, result, shape);
      current[d] = sizes[d];
    }
    set_single_output(node, TensorRef{reshape(ctx, result, sizes), sizes});
    return;
  }
  ggml_tensor* shape =
      new_tensor(instance_.context.get(), input.tensor->type, sizes);
  ggml_tensor* result =
      ggml_repeat(instance_.context.get(), input.tensor, shape);
  set_single_output(node, TensorRef{result, std::move(sizes)});
}

void GraphBuilder::lower_repeat(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  if (input.tensor == nullptr) {
    throw std::runtime_error("ggml: repeat input has no tensor");
  }
  std::vector<int64_t> sizes = int_list(require_arg(node, "repeats", 1).arg);
  if (sizes.size() < input.sizes.size() || sizes.size() > 4) {
    throw std::runtime_error(
        "ggml: repeat needs input rank <= repeats rank <= 4");
  }
  const size_t offset = sizes.size() - input.sizes.size();
  for (size_t i = 0; i < sizes.size(); ++i) {
    const int64_t extent = i < offset ? 1 : input.sizes[i - offset];
    if (extent <= 0 || sizes[i] <= 0 ||
        sizes[i] > std::numeric_limits<int64_t>::max() / extent) {
      throw std::runtime_error("ggml: repeat requires positive, bounded sizes");
    }
    sizes[i] *= extent;
  }
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* shape = new_tensor(ctx, input.tensor->type, sizes);
  ggml_tensor* result = ggml_repeat(ctx, input.tensor, shape);
  // A no-op repeat must still snapshot storage that can be written later.
  set_single_output(node, TensorRef{snapshot(result), std::move(sizes)});
}

void GraphBuilder::lower_cat(const Node& node) {
  const Argument& tensors_arg = require_arg(node, "tensors", 0).arg;
  if (tensors_arg.kind() != ArgKind::TensorList) {
    throw std::runtime_error("ggml: cat expects a tensor list");
  }
  const std::vector<ValueId>& ids = tensors_arg.as_tensor_list().ids;
  if (ids.empty()) {
    throw std::runtime_error("ggml: cat tensor list is empty");
  }
  // ggml_concat reads its operands at any strides.
  TensorRef result = ids.size() > 1 ? view(ids.front()) : tensor(ids.front());
  const int64_t dim =
      normalize_dim(int_arg(node, "dim", 1, 0, true), result.sizes.size());
  const std::optional<size_t> gdim =
      ggml_axis(result.sizes, static_cast<size_t>(dim));
  if (!gdim && ids.size() > 1) {
    throw std::runtime_error(
        "ggml: cat along a leading 1 folded away above rank 4 is not "
        "supported");
  }
  // Producers may carry one dtype as different ggml types (an F16 linear
  // result is F32), so mismatched operands take the output's type. ggml
  // converts I32 only to F32.
  const auto to_output_type = [&](ggml_tensor* t) {
    ggml_context* ctx = instance_.context.get();
    const ggml_type type =
        compute_type(method_.graph.value(output_ids(node).at(0)).tensor_meta());
    if (t->type == GGML_TYPE_I32 && type != GGML_TYPE_I32) {
      t = ggml_cast(ctx, t, GGML_TYPE_F32);
    }
    return t->type == type ? t : ggml_cast(ctx, t, type);
  };
  for (size_t i = 1; i < ids.size(); ++i) {
    TensorRef next = view(ids[i]);
    bool compatible = next.sizes.size() == result.sizes.size();
    for (size_t d = 0; compatible && d < next.sizes.size(); ++d) {
      compatible =
          d == static_cast<size_t>(dim) || next.sizes[d] == result.sizes[d];
    }
    if (!compatible) {
      throw std::runtime_error(
          "ggml: cat inputs must match in rank and every other dim");
    }
    if (next.tensor->type != result.tensor->type) {
      result.tensor = to_output_type(result.tensor);
      next.tensor = to_output_type(next.tensor);
    }
    result.tensor =
        concat(instance_.context.get(), result.tensor, next.tensor, *gdim);
    result.sizes[static_cast<size_t>(dim)] +=
        next.sizes.at(static_cast<size_t>(dim));
  }
  set_single_output(node, std::move(result));
}

void GraphBuilder::lower_split(const Node& node, const std::string& key) {
  const TensorRef input = tensor_arg(node, "self", 0);
  const size_t rank = input.sizes.size();
  const auto dim = static_cast<size_t>(
      normalize_dim(int_arg(node, "dim", 2, 0, true), rank));
  const int64_t extent = input.sizes[dim];
  if (node.outputs.size() != 1 ||
      node.outputs.front().kind != OutputValueKind::TensorList) {
    throw std::runtime_error("ggml: split must produce one tensor per piece");
  }
  const size_t outputs = node.outputs.front().elem_ids.size();
  std::vector<int64_t> pieces;
  if (key == "aten.split_with_sizes_copy.default" ||
      key == "aten.split_with_sizes.default") {
    pieces = int_list(require_arg(node, "split_sizes", 1).arg);
  } else {
    const int64_t size = int_arg(node, "split_size", 1, 0);
    if (size <= 0) {
      throw std::runtime_error("ggml: split size must be positive");
    }
    // Counted before the pieces are listed, so a huge extent costs nothing.
    if (static_cast<uint64_t>(extent / size + (extent % size != 0)) !=
        outputs) {
      throw std::runtime_error("ggml: split must produce one tensor per piece");
    }
    for (int64_t start = 0; start < extent; start += size) {
      pieces.push_back(std::min(size, extent - start));
    }
  }
  if (pieces.size() != outputs) {
    throw std::runtime_error("ggml: split must produce one tensor per piece");
  }
  int64_t total = 0;
  for (const int64_t size : pieces) {
    if (size < 0 || __builtin_add_overflow(total, size, &total)) {
      throw std::runtime_error(
          "ggml: split sizes must add up to the dimension's size");
    }
  }
  if (total != extent) {
    throw std::runtime_error(
        "ggml: split sizes must add up to the dimension's size");
  }
  const std::optional<size_t> gdim = ggml_axis(input.sizes, dim);
  int64_t start = 0;
  for (size_t i = 0; i < pieces.size(); ++i) {
    std::vector<int64_t> sizes = input.sizes;
    sizes[dim] = pieces[i];
    if (const ValueId id = node.outputs.front().elem_ids[i]; valid(id)) {
      set_view(
          id,
          TensorRef{
              view_with_shape(
                  instance_.context.get(),
                  input.tensor,
                  sizes,
                  gdim ? static_cast<size_t>(start) * input.tensor->nb[*gdim]
                       : 0),
              sizes});
    }
    start += pieces[i];
  }
}

// result[..., j] = table[..., indices[..., j]] for an F32 or I32 table and
// I32 indices with the same leading dims: each table row is a batch of
// one-element rows for ggml_get_rows. Returns [1, k, rows].
ggml_tensor* GraphBuilder::last_dim_gather(
    ggml_tensor* table,
    ggml_tensor* indices) {
  ggml_context* ctx = instance_.context.get();
  table = contiguous(table);
  indices = contiguous(indices);
  const int64_t rows = ggml_nrows(table);
  return ggml_get_rows(
      ctx,
      ggml_reshape_3d(ctx, table, 1, table->ne[0], rows),
      ggml_reshape_2d(ctx, indices, indices->ne[0], rows));
}

// The ggml_soft_max rows [n, rows] of `id` when it is a softmax over its last
// dim, else nullptr.
ggml_tensor* GraphBuilder::softmax_rows(ValueId id) const {
  const NodeId producer = method_.graph.value(id).producer_id;
  if (!valid(producer)) {
    return nullptr;
  }
  const Node& softmax = method_.graph.node(producer);
  const size_t rank = method_.graph.value(id).tensor_meta().sizes.size();
  if (op_key(softmax.target) != "aten._softmax.default" || rank == 0 ||
      normalize_dim(int_arg(softmax, "dim", 1, -1), rank) !=
          static_cast<int64_t>(rank) - 1) {
    return nullptr;
  }
  ggml_tensor* rows = view(id).tensor;
  while (rows->op == GGML_OP_RESHAPE) {
    rows = rows->src[0];
  }
  return rows->op == GGML_OP_SOFT_MAX ? rows : nullptr;
}

ggml_tensor* GraphBuilder::gpu_argmax(ggml_tensor* rows) {
  ggml_context* ctx = instance_.context.get();
  const int64_t width = rows->ne[0];
  const int64_t count = rows->ne[1];
  const int64_t numel = ggml_nelements(rows);
  // Split the IEEE bits into two exactly representable integer keys. Floating
  // comparisons and differences can flush subnormals on CUDA.
  const auto bit_view = [&](ggml_tensor* source, ggml_type type) {
    ggml_tensor* view = ggml_view_1d(ctx, source, ggml_nelements(source), 0);
    view->type = type;
    view->nb[0] = ggml_type_size(type);
    view->ne[0] = static_cast<int64_t>(ggml_nbytes(source) / view->nb[0]);
    return view;
  };
  const auto halfwords = [&](ggml_tensor* source) {
    return ggml_reshape_2d(ctx, bit_view(source, GGML_TYPE_I16), 1, 2 * numel);
  };
  // Zero-extend each little-endian halfword to I32 before converting to F32.
  ggml_tensor* pairs = ggml_concat(
      ctx, halfwords(rows), halfwords(ggml_fill(ctx, rows, 0.0f)), 0);
  ggml_tensor* digits = ggml_reshape_2d(
      ctx,
      ggml_cast(ctx, bit_view(pairs, GGML_TYPE_I32), GGML_TYPE_F32),
      2,
      numel);
  const auto digit = [&](size_t offset) {
    return ggml_cont_2d(
        ctx,
        ggml_view_2d(ctx, digits, 1, numel, digits->nb[1], offset),
        width,
        count);
  };
  ggml_tensor* low = digit(0);
  ggml_tensor* high = digit(sizeof(float));
  ggml_tensor* negative =
      ggml_step(ctx, ggml_scale_bias(ctx, high, 1.0f, -32767.0f));
  ggml_tensor* sign = ggml_scale_bias(ctx, negative, -2.0f, 1.0f);
  high = ggml_mul(
      ctx, ggml_sub(ctx, high, ggml_scale(ctx, negative, 32768.0f)), sign);
  low = ggml_mul(ctx, low, sign);

  // First maximize the signed high word, then the signed low word. The
  // penalty exceeds the distance between any two signed low words.
  const auto below_max = [&](ggml_tensor* values) {
    ggml_tensor* indices =
        ggml_reshape_2d(ctx, ggml_argmax(ctx, values), 1, count);
    ggml_tensor* maximum =
        ggml_reshape_2d(ctx, last_dim_gather(values, indices), 1, count);
    return ggml_step(ctx, ggml_neg(ctx, ggml_sub(ctx, values, maximum)));
  };
  ggml_tensor* numeric_key =
      ggml_sub(ctx, low, ggml_scale(ctx, below_max(high), 131072.0f));
  ggml_tensor* nan = nan_mask(rows);
  ggml_tensor* numeric = ggml_scale_bias(ctx, nan, -1.0f, 1.0f);
  ggml_tensor* priority =
      ggml_sub(ctx, nan, ggml_mul(ctx, numeric, below_max(numeric_key)));
  // NaNs have priority 1, numeric maxima 0, and other numbers -1.
  // Subtracting the column makes the winning key unique and exact in F32.
  const float row_width = static_cast<float>(width);
  ggml_tensor* positions = ggml_arange(ctx, 0.0f, row_width, 1.0f);
  ggml_tensor* keys =
      ggml_sub(ctx, ggml_scale(ctx, priority, row_width), positions);
  return ggml_argmax(ctx, keys);
}

void GraphBuilder::lower_argmax(const Node& node) {
  const ValueId id = tensor_arg_id(node, "self", 0);
  const ScalarType dtype = method_.graph.value(id).tensor_meta().dtype;
  if (dtype != ScalarType::Float && dtype != ScalarType::Half &&
      dtype != ScalarType::BFloat16) {
    throw std::runtime_error("ggml: argmax requires a floating-point input");
  }
  TensorRef input = tensor(id);
  const size_t rank = input.sizes.size();
  const auto numel = static_cast<int64_t>(checked_numel(input.sizes));
  if (numel == 0) {
    throw std::runtime_error("ggml: argmax does not support empty tensors");
  }
  const NamedArgument* dim_arg = find_arg(node, "dim", 1);
  const bool keepdim = bool_arg(node, "keepdim", 2, false);
  std::vector<int64_t> sizes;
  int64_t width = numel;
  if (dim_arg == nullptr || dim_arg->arg.kind() == ArgKind::None) {
    if (keepdim) {
      sizes.assign(rank, 1);
    }
  } else if (rank == 0) {
    // A zero-dim tensor reduces to itself over dim 0 or -1.
    normalize_dim(int_value(dim_arg->arg), 1);
  } else {
    const auto dim =
        static_cast<size_t>(normalize_dim(int_value(dim_arg->arg), rank));
    width = input.sizes[dim];
    std::vector<int64_t> order;
    for (size_t i = 0; i < rank; ++i) {
      if (i != dim) {
        order.push_back(static_cast<int64_t>(i));
        sizes.push_back(input.sizes[i]);
      } else if (keepdim) {
        sizes.push_back(1);
      }
    }
    if (dim + 1 != rank) {
      order.push_back(static_cast<int64_t>(dim));
      input = permuted(input, order);
    }
  }
  if (width > kExactF32Integer) {
    throw std::runtime_error("ggml: argmax supports rows of up to 2^24 values");
  }
  ggml_context* ctx = instance_.context.get();
  ggml_tensor* rows = ggml_reshape_2d(
      ctx, contiguous(half_as_f32(input.tensor)), width, numel / width);
  require_f32(node, rows);
  set_single_output(
      node, TensorRef{reshape(ctx, first_argmax(rows), sizes), sizes});
}

// Eager's argmax of each F32 row of up to 2^24: its first largest value, or
// its first NaN. Returns I32 [rows].
ggml_tensor* GraphBuilder::first_argmax(ggml_tensor* rows) {
  if (gpu_) {
    return gpu_argmax(rows);
  }
  ggml_context* ctx = instance_.context.get();
  const int64_t width = rows->ne[0];
  const int64_t count = rows->ne[1];
  // ggml's argmax keeps the last of equal values; eager keeps the first.
  // Reflecting a row by width - 1 on the left puts it, reversed, in front of
  // itself, where the last of the equal values is eager's first.
  const auto reversed_argmax = [&](ggml_tensor* t) {
    ggml_tensor* padded =
        ggml_pad_reflect_1d(ctx, t, static_cast<int>(width - 1), 0);
    ggml_tensor* reversed =
        ggml_view_2d(ctx, padded, width, count, padded->nb[1], 0);
    return ggml_cast(ctx, ggml_argmax(ctx, reversed), GGML_TYPE_F32);
  };
  ggml_tensor* nan = nan_mask(rows);
  ggml_tensor* has_nan =
      ggml_reshape_1d(ctx, ggml_step(ctx, ggml_sum_rows(ctx, nan)), count);
  ggml_tensor* at_max = reversed_argmax(rows);
  ggml_tensor* at_nan = reversed_argmax(nan);
  // Eager ranks NaN above every value, so a row holding NaN returns its
  // first NaN. Every index stays within 2^24, which F32 holds exactly.
  ggml_tensor* reversed_index = ggml_add(
      ctx, at_max, ggml_mul(ctx, has_nan, ggml_sub(ctx, at_nan, at_max)));
  return as_i32(ggml_scale_bias(
      ctx, reversed_index, -1.0f, static_cast<float>(width - 1)));
}

// The order of each row of `picked` [k, rows], picked in column order, by
// value and then by column: I32 [k, rows]. Each value's rank counts the values
// ahead of it, greater or equal on its left; -0 equals 0 and infinities equal
// themselves. CUDA builds with fast math, which flushes subnormal differences,
// so values closer than 2^-126 may come out in any order there. Its F32
// [k, k, rows] intermediates are 4 * k * k bytes a row each.
ggml_tensor* GraphBuilder::select_order(ggml_tensor* picked) {
  ggml_context* ctx = instance_.context.get();
  const int64_t k = picked->ne[0];
  const int64_t count = picked->ne[1];
  // differences[a, b] = picked[a] - picked[b].
  ggml_tensor* differences = ggml_sub(
      ctx,
      ggml_repeat_4d(
          ctx, ggml_reshape_3d(ctx, picked, k, 1, count), k, k, count, 1),
      ggml_reshape_3d(ctx, picked, 1, k, count));
  ggml_tensor* greater = ggml_step(ctx, differences);
  ggml_tensor* tied = ggml_scale_bias(
      ctx,
      ggml_add(ctx, greater, ggml_step(ctx, ggml_neg(ctx, differences))),
      -1.0f,
      1.0f);
  // left[a, b] = 1 where a < b.
  ggml_tensor* positions = ggml_arange(ctx, 0.0f, static_cast<float>(k), 1.0f);
  ggml_tensor* left = ggml_step(
      ctx,
      ggml_sub(
          ctx,
          ggml_repeat_4d(
              ctx, ggml_reshape_2d(ctx, positions, 1, k), k, k, 1, 1),
          ggml_reshape_2d(ctx, positions, k, 1)));
  ggml_tensor* ahead =
      ggml_sum_rows(ctx, ggml_add(ctx, greater, ggml_mul(ctx, tied, left)));
  return ggml_argsort(
      ctx, ggml_reshape_2d(ctx, ahead, k, count), GGML_SORT_ORDER_ASC);
}

// Sorted, but for a largest top 1 of a row of kEagerPartialSortWidth to 2^24
// values, which is an argmax. Ties may come out in another order than
// PyTorch's unless exact_topk_for_testing is set.
void GraphBuilder::lower_topk(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  const size_t rank = input.sizes.size();
  if (rank == 0 ||
      normalize_dim(int_arg(node, "dim", 2, -1, true), rank) !=
          static_cast<int64_t>(rank) - 1) {
    throw std::runtime_error("ggml: topk supports the last dimension only");
  }
  const int64_t k = int_arg(node, "k", 1, 0);
  if (k < 1 || k > input.sizes.back()) {
    throw std::runtime_error(
        "ggml: topk needs k between one and the dimension's size");
  }
  if (node.outputs.size() != 2) {
    throw std::runtime_error("ggml: topk must produce values and indices");
  }
  require_exact_integers(tensor_arg_id(node, "self", 0), "topk's self");
  ggml_context* ctx = instance_.context.get();
  const bool largest = bool_arg(node, "largest", 3, true);
  std::vector<int64_t> sizes = input.sizes;
  sizes.back() = k;
  // A largest top 1 of a row eager partial-sorts is an argmax: by default
  // ggml_argmax, the reference runtime's greedy pick, whose tie and NaN index
  // differ by device; exact_topk_for_testing takes eager's first maximum or
  // first NaN.
  // Past 2^24 values a row sorts.
  const int64_t width = input.sizes.back();
  const bool argmax = k == 1 && largest && width >= kEagerPartialSortWidth &&
      width <= kExactF32Integer;
  if (argmax) {
    ggml_tensor* rows = ggml_reshape_2d(
        ctx,
        contiguous(as_f32(input.tensor)),
        width,
        ggml_nelements(input.tensor) / width);
    // ggml-cuda's argmax returns -1 for a row of NaN only; clamped, every
    // index stays in the row.
    ggml_tensor* picked = exact_topk_
        ? first_argmax(rows)
        : as_i32(ggml_clamp(
              ctx,
              ggml_cast(ctx, ggml_argmax(ctx, rows), GGML_TYPE_F32),
              0.0f,
              static_cast<float>(width - 1)));
    ggml_tensor* index = ggml_reshape_2d(ctx, picked, 1, rows->ne[1]);
    if (const ValueId id = node.outputs[0].value_id; valid(id)) {
      set_as_output_type(
          id,
          TensorRef{reshape(ctx, last_dim_gather(rows, index), sizes), sizes});
    }
    if (const ValueId id = node.outputs[1].value_id; valid(id)) {
      set(id, TensorRef{reshape(ctx, index, sizes), sizes});
    }
    return;
  }
  // A softmax row holds no NaN or only NaN, so its largest k need no NaN
  // order: llama.cpp's routing graph, argsort, view and get_rows of the
  // probabilities, entered at once so ggml-cuda runs it and the softmax as
  // one kernel. That kernel ranks NaN as -FLT_MAX and returns it as such;
  // exact_topk_for_testing takes the exact order instead.
  // The values are a view, not a reshape: ggml-cuda reads past the graph's
  // last node looking for the routing graph's reshape and sum after it.
  // Columns are sorted in F32, which holds them exactly up to 2^24.
  const bool select = largest && !exact_topk_ && width >= kSelectTopkWidth &&
      width <= kExactF32Integer && k <= kSelectTopkMaxK;
  if (ggml_tensor* probs = largest && !exact_topk_ && !select
          ? softmax_rows(tensor_arg_id(node, "self", 0))
          : nullptr) {
    ggml_tensor* ids = ggml_argsort_top_k(ctx, probs, static_cast<int>(k));
    ggml_tensor* picked = ggml_get_rows(
        ctx, ggml_reshape_3d(ctx, probs, 1, probs->ne[0], probs->ne[1]), ids);
    ggml_build_forward_expand(instance_.graph, picked);
    ggml_tensor* values =
        ggml_view_2d(ctx, picked, k, picked->ne[2], picked->nb[2], 0);
    if (const ValueId id = node.outputs[0].value_id; valid(id)) {
      set_as_output_type(
          id,
          TensorRef{
              sizes.size() > 2 ? reshape(ctx, values, sizes) : values, sizes});
    }
    if (const ValueId id = node.outputs[1].value_id; valid(id)) {
      set(id, TensorRef{reshape(ctx, ids, sizes), sizes});
    }
    return;
  }
  ggml_tensor* values = contiguous(as_f32(input.tensor));
  const int64_t n = values->ne[0];
  ggml_tensor* rows = ggml_reshape_2d(ctx, values, n, ggml_nrows(values));
  if (select) {
    // A wide row selects its largest k with ggml_top_k, as the reference
    // runtime's samplers and selectors do, then sorts only those k: an
    // argsort of the whole row is slower, and ggml-hip runs it on the CPU
    // once the row no longer fits in shared memory. The k come out by value,
    // ties by column, select_order breaking the ties within. Which columns of
    // a tied k-th value are kept is ggml_top_k's: the lowest in the vendored
    // radix kernel of CUDA and HIP (0 ranks above -0 there), others in the
    // CPU's partial sort. A ggml-cuda built with CCCL 3.4.3 or newer sends one
    // or two rows to CUB's DeviceTopK, whose tied columns are unspecified. A
    // row holding NaN keeps an unspecified k in an unspecified order.
    ggml_tensor* unordered = ggml_top_k(ctx, rows, static_cast<int>(k));
    ggml_tensor* columns = ggml_reshape_2d(
        ctx,
        last_dim_gather(
            unordered,
            ggml_argsort(
                ctx,
                ggml_cast(ctx, unordered, GGML_TYPE_F32),
                GGML_SORT_ORDER_ASC)),
        k,
        rows->ne[1]);
    ggml_tensor* picked =
        ggml_reshape_2d(ctx, last_dim_gather(rows, columns), k, rows->ne[1]);
    ggml_tensor* order = select_order(picked);
    if (const ValueId id = node.outputs[0].value_id; valid(id)) {
      set_as_output_type(
          id,
          TensorRef{
              reshape(ctx, last_dim_gather(picked, order), sizes), sizes});
    }
    if (const ValueId id = node.outputs[1].value_id; valid(id)) {
      set(id,
          TensorRef{
              reshape(ctx, last_dim_gather(columns, order), sizes), sizes});
    }
    return;
  }
  if (!exact_topk_) {
    // llama.cpp's ggml_argsort_top_k: one argsort, its first k and their
    // values. ggml's argsort compares values as they are, so a row holding
    // NaN comes out in an unspecified order, its other values included.
    ggml_tensor* ids = nullptr;
    if (largest) {
      ids = ggml_argsort_top_k(ctx, rows, static_cast<int>(k));
    } else {
      ggml_tensor* order = ggml_argsort(ctx, rows, GGML_SORT_ORDER_ASC);
      ids = ggml_view_2d(ctx, order, k, order->ne[1], order->nb[1], 0);
    }
    if (const ValueId id = node.outputs[0].value_id; valid(id)) {
      ggml_tensor* picked = ggml_get_rows(
          ctx, ggml_reshape_3d(ctx, rows, 1, n, rows->ne[1]), ids);
      set_as_output_type(id, TensorRef{reshape(ctx, picked, sizes), sizes});
    }
    if (const ValueId id = node.outputs[1].value_id; valid(id)) {
      set(id, TensorRef{reshape(ctx, ids, sizes), sizes});
    }
    return;
  }
  // Eager ranks NaN above every value, +inf included. A first sort ranks NaN
  // as +inf. A second sort moves each row's NaNs ahead of the rest (behind it
  // for the smallest), keeping the first order within both: position j sorts
  // as j - n for a NaN when largest, j + n when smallest. Both stay within
  // +-2^24, which F32 holds exactly, for rows of up to 2^23 values.
  constexpr int64_t kMaxRow = kExactF32Integer / 2;
  if (n > kMaxRow) {
    throw std::runtime_error("ggml: topk supports rows of up to 2^23 values");
  }
  const int64_t count = ggml_nelements(values);
  const auto rows_like = [&](ggml_tensor* t) {
    return ggml_reshape_4d(
        ctx, t, values->ne[0], values->ne[1], values->ne[2], values->ne[3]);
  };
  ggml_tensor* infinities = ggml_fill(
      ctx,
      new_tensor(ctx, GGML_TYPE_F32, input.sizes),
      std::numeric_limits<float>::infinity());
  ggml_tensor* keys = rows_like(ggml_get_rows(
      ctx,
      ggml_concat(
          ctx,
          ggml_reshape_3d(ctx, values, 1, 1, count),
          ggml_reshape_3d(ctx, infinities, 1, 1, count),
          /*dim=*/1),
      ggml_cast(
          ctx,
          ggml_reshape_2d(ctx, nan_mask(values), 1, count),
          GGML_TYPE_I32)));
  ggml_tensor* first = ggml_argsort(
      ctx, keys, largest ? GGML_SORT_ORDER_DESC : GGML_SORT_ORDER_ASC);
  ggml_tensor* sorted = rows_like(last_dim_gather(values, first));
  ggml_tensor* positions = ggml_repeat(
      ctx, ggml_arange(ctx, 0.0f, static_cast<float>(n), 1.0f), sorted);
  ggml_tensor* second = ggml_argsort(
      ctx,
      ggml_add(
          ctx,
          positions,
          ggml_scale(
              ctx, nan_mask(sorted), static_cast<float>(largest ? -n : n))),
      GGML_SORT_ORDER_ASC);
  ggml_tensor* order = ggml_cast(
      ctx,
      rows_like(last_dim_gather(ggml_cast(ctx, first, GGML_TYPE_F32), second)),
      GGML_TYPE_I32);
  ggml_tensor* indices = ggml_cont(
      ctx,
      ggml_view_4d(
          ctx,
          order,
          k,
          order->ne[1],
          order->ne[2],
          order->ne[3],
          order->nb[1],
          order->nb[2],
          order->nb[3],
          0));
  if (const ValueId id = node.outputs[0].value_id; valid(id)) {
    set_as_output_type(
        id,
        TensorRef{
            reshape(ctx, last_dim_gather(values, indices), sizes), sizes});
  }
  if (const ValueId id = node.outputs[1].value_id; valid(id)) {
    set(id, TensorRef{reshape(ctx, indices, sizes), sizes});
  }
}

// The selected dim is permuted to the front, where ggml_get_rows gathers rows
// of everything after it, and back.
void GraphBuilder::lower_index_select(const Node& node) {
  const TensorRef input = tensor_arg(node, "self", 0);
  const size_t rank = input.sizes.size();
  if (rank == 0) {
    throw std::runtime_error("ggml: index_select of a scalar is not supported");
  }
  const int64_t dim = normalize_dim(int_arg(node, "dim", 1, 0), rank);
  const ValueId index_id = tensor_arg_id(node, "index", 2);
  const TensorRef index = tensor(index_id);
  if (index.sizes.size() > 1) {
    throw std::runtime_error(
        "ggml: index_select needs a one-dimensional index");
  }
  if (input.sizes[static_cast<size_t>(dim)] == 0 ||
      checked_numel(index.sizes) == 0) {
    throw std::runtime_error(
        "ggml: index_select of an empty dimension or with an empty index is "
        "not supported");
  }
  check_row_indices(index_id, input.sizes[static_cast<size_t>(dim)]);
  std::vector<int64_t> order = {dim};
  for (int64_t d = 0; d < static_cast<int64_t>(rank); ++d) {
    if (d != dim) {
      order.push_back(d);
    }
  }
  const bool moved = dim != 0;
  const TensorRef front = moved ? permuted(input, order) : input;
  ggml_context* ctx = instance_.context.get();
  const int64_t rows = front.sizes.front();
  const int64_t row = static_cast<int64_t>(checked_numel(front.sizes)) / rows;
  ggml_tensor* indices = as_i32(index.tensor);
  const int64_t count = ggml_nelements(indices);
  ggml_tensor* gathered = ggml_get_rows(
      ctx,
      ggml_reshape_2d(ctx, contiguous(front.tensor), row, rows),
      ggml_reshape_1d(ctx, contiguous(indices), count));
  std::vector<int64_t> sizes = front.sizes;
  sizes.front() = count;
  const ValueId id = output_ids(node).at(0);
  ggml_tensor* result = in_output_type(id, reshape(ctx, gathered, sizes));
  if (!moved) {
    set(id, TensorRef{result, std::move(sizes)});
    return;
  }
  std::vector<int64_t> inverse(rank);
  for (size_t i = 0; i < rank; ++i) {
    inverse[static_cast<size_t>(order[i])] = static_cast<int64_t>(i);
  }
  set_view(id, permuted(TensorRef{result, std::move(sizes)}, inverse));
}

} // namespace ptn::ggml_detail
