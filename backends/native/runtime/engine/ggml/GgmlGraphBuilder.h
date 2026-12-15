// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>

#include <executorch/backends/native/runtime/graph/Argument.h>
#include <executorch/backends/native/runtime/graph/Ids.h>
#include <executorch/backends/native/runtime/graph/Node.h>
#include <executorch/backends/native/runtime/graph/TensorMeta.h>

namespace ptn {

struct Method;

namespace ggml_detail {

// Bounds on the sparse resize graph, checked before allocating its metadata.
inline constexpr int64_t kResizeMaxTapSpan = 4096;
inline constexpr int64_t kResizeMaxGatherRows = (int64_t{1} << 31) - 1;
inline constexpr size_t kResizeMaxMetadataTensors = size_t{1} << 20;

std::string op_key(std::string_view target);

const NamedArgument*
find_arg(const Node& node, std::string_view name, size_t positional);

const NamedArgument&
require_arg(const Node& node, std::string_view name, size_t positional);

struct FillParameter {
  std::string_view name;
  size_t position;
};

std::optional<FillParameter> fill_parameter(std::string_view op);

std::vector<ValueId> output_ids(const Node& node);

int64_t normalize_dim(int64_t dim, size_t rank);
std::vector<int64_t> broadcast_shape(
    const std::vector<int64_t>& a,
    const std::vector<int64_t>& b);

struct TensorRef {
  ggml_tensor* tensor = nullptr;
  std::vector<int64_t> sizes;
};

// A torchao activation quantize/dequantize chain in flight; `input` is the
// float tensor it started from.
struct DynamicQuant {
  TensorRef input;
};

using RuntimeValue = std::
    variant<std::monostate, TensorRef, DynamicQuant, int64_t, double, bool>;

struct InputSlot {
  ValueId id = kInvalid;
  TensorMeta meta;
  std::vector<int64_t> sizes;
  std::vector<uint8_t> bytes;
  // A floating-point input copied to Long must fit the engine's I32 storage.
  bool check_long_copy = false;

  std::vector<uint8_t> upload_bytes() const;
};

struct OutputSlot {
  ValueId id = kInvalid;
  TensorMeta meta;
  std::vector<int64_t> sizes;
  // Points into the executable's output staging until the next execute.
  const uint8_t* data = nullptr;
  size_t nbytes = 0;
};

struct Upload {
  ggml_tensor* tensor = nullptr;
  std::vector<uint8_t> bytes;
  // Signature position of the graph input these bytes come from; empty for
  // tensors that lowering fills itself, such as causal masks.
  std::optional<size_t> input;
};

struct RowIndexCheck {
  ValueId input_id = kInvalid;
  int64_t rows = 0;
};

// The off-graph KV cache as one graph sees it.
struct OffGraphCacheBinding {
  struct Layer {
    // K and V storage, ggml [head_dim, rows, n_kv_heads].
    ggml_tensor* k = nullptr;
    ggml_tensor* v = nullptr;
    // The layer's sliding window, 0 for none; layers sharing one share a mask.
    int window = 0;
    // A ring layer attends all its rows; any other, the first `keys`.
    bool ring = false;
    // Block type rows are quantized and dequantized through before they are
    // written to floating storage (emulated quantized storage);
    // GGML_TYPE_COUNT for none.
    ggml_type emulate = GGML_TYPE_COUNT;
  };
  std::vector<Layer> layers;
  // Rows a non-ring layer's attention reads, a prefix of its storage.
  int64_t keys = 0;
  // A DFlash cell cache: q holds only the step's query_rows, at most the K/V
  // rows it writes.
  bool block_queries = false;
};

// Uploads of a graph's off-graph attention, which the executor fills from the
// cache's plan before every run. Layers with the same window share them.
struct OffGraphUploads {
  struct Group {
    int window = 0;
    // A layer with this window, whose plan fills the uploads.
    int layer = 0;
    // I32 [tokens]: the cache row each token writes.
    size_t rows = 0;
    // F16 [queries, keys]: additive mask of the rows each query attends.
    size_t mask = 0;
    int64_t keys = 0;
  };
  // K/V rows the step writes.
  int64_t tokens = 0;
  // Query rows; equal to tokens unless the cache's block_queries.
  int64_t queries = 0;
  std::vector<Group> groups;
};

// An integer a comparison leaves to the host, such as an attention position
// that adds and subtracts compute from a graph input, which the host bounds
// on every run.
struct HostIntegerCheck {
  ValueId id = kInvalid;
  std::string what;
};

// The row indices a graph reads an input from, or writes an output to, in a
// rows buffer: an I32 input filled on every run, and the op that uses it.
struct RowsIndex {
  ggml_tensor* index = nullptr;
  ggml_tensor* op = nullptr;
  bool output = false;
  size_t slot = 0;
};

// A rows buffer's tensor, and the column an output's rows start at in it.
struct RowsColumns {
  ggml_tensor* rows = nullptr;
  int64_t first_column = 0;
};

struct GraphInstance {
  ggml_context_ptr context;
  ggml_cgraph* graph = nullptr;
  std::vector<Upload> uploads;
  std::vector<TensorRef> outputs;
  std::vector<RowsIndex> rows_indices;
  // Input-driven row indices, rechecked on every replay.
  std::vector<RowIndexCheck> row_index_checks;
  std::optional<OffGraphUploads> offgraph;
  // Integer inputs some op computes on in F32, rechecked on every replay.
  std::vector<ValueId> exact_integer_checks;
  std::unordered_set<ValueId> float_to_long_sources;
  std::vector<HostIntegerCheck> host_integer_checks;
  // The nodes in the order built. A backend may reorder a split's nodes in
  // place, as ggml-cuda moves an MoE layer's shared expert next to its routed
  // experts to fuse them, so a graph allocated again starts from these.
  std::vector<ggml_tensor*> nodes;
  // Each node's sources as built. A scheduler's split points sources that
  // cross backends at copies it owns, so a graph allocated again, by a
  // scheduler that may have split others since, starts from these.
  std::vector<std::array<ggml_tensor*, GGML_MAX_SRC>> sources;
  // The tensors a scheduler allocates, with their data as built (a view of
  // a persistent tensor has data but no buffer). A graph allocated again
  // starts from these, since the buffers it was laid out in may be gone.
  std::vector<std::pair<ggml_tensor*, void*>> unallocated;
};

// Results of nodes that read only constants, computed once: `instance` outputs
// `values` in order.
struct FoldGraph {
  GraphInstance instance;
  std::vector<ValueId> values;
};

// Inference batch norm is the per-channel map x * scale + shift of its
// constants, computed once at load. A convolution read only by the batch norm
// absorbs it: its weight is scaled at load and its bias replaced, leaving the
// batch norm a no-op. Keyed by output value.
struct FoldedBatchNorms {
  // Batch norm outputs absorbed by their convolution.
  std::unordered_set<ValueId> absorbed;
  // The other batch norm outputs: scale and shift.
  std::unordered_map<ValueId, std::pair<ggml_tensor*, ggml_tensor*>> affine;
  // Absorbing convolution outputs: the bias replacing the convolution's own.
  std::unordered_map<ValueId, ggml_tensor*> conv_bias;
};

// Node capacity of a method's graphs: at least `graph_size`, and at least the
// metadata room GraphBuilder sizes for every lowering's tensors, so no graph
// can outgrow it.
size_t graph_capacity(const Method& method, size_t graph_size);

const ggml_tensor* storage_root(const ggml_tensor* tensor);

void check_index_bytes(const InputSlot& input, int64_t rows);

// F32 holds every integer within +-2^24 exactly.
inline constexpr int64_t kExactF32Integer = int64_t{1} << 24;
// Eager's topk partial-sorts a row of n values when 64 * k <= n.
inline constexpr int64_t kEagerPartialSortWidth = 64;
// A largest topk of up to kSelectTopkMaxK of rows this wide, up to
// kExactF32Integer, selects with ggml_top_k, then sorts the k by comparing each
// with each. 8192 is where the selection overtakes the argsort on an A100;
// MI300X and the CPU win from 4096, so a per-backend width could follow.
inline constexpr int64_t kSelectTopkWidth = 8192;
inline constexpr int64_t kSelectTopkMaxK = 64;

bool is_integer(ScalarType dtype);
bool keeps_integer_values(const std::string& key);
void check_exact_integer_bytes(const InputSlot& input);
void check_long_copy_range(const std::vector<float>& values);

// Whether the attention lowerings accept these query, key and value sizes:
// [B, H, T, D] for aten SDPA, [B, T, H, D] for custom_sdpa. ggml asserts on
// the sizes they refuse.
bool sdpa_shapes_compatible(
    const std::vector<int64_t>& query,
    const std::vector<int64_t>& key,
    const std::vector<int64_t>& value);
bool custom_sdpa_shapes_compatible(
    const std::vector<int64_t>& query,
    const std::vector<int64_t>& key,
    const std::vector<int64_t>& value);

ggml_tensor* reshape(
    ggml_context* ctx,
    ggml_tensor* tensor,
    const std::vector<int64_t>& sizes);

ggml_tensor* view_with_shape(
    ggml_context* ctx,
    ggml_tensor* tensor,
    const std::vector<int64_t>& sizes,
    size_t offset);

// The bmm that reads `index`'s result as its weight side when `index` gathers
// whole matrices of a 3-D constant [E, O, I] by one 1-D integer index on dim 0
// and that bmm, with activations [S, I, 1], is its only reader: the batched
// MoE expert form, lowered to one ggml_mul_mat_id. Otherwise nullptr.
const Node* expert_matmul(const Method& method, const Node& index);

// The expert gather whose expert_matmul is `matmul`, or nullptr.
const Node* expert_gather(const Method& method, const Node& matmul);

// The values of a small integer constant, or nullopt if it has none.
using ConstantInts =
    std::function<std::optional<std::vector<int64_t>>(ValueId)>;

class GraphBuilder {
 public:
  GraphBuilder(
      const Method& method,
      const std::vector<InputSlot>& inputs,
      const std::vector<OutputSlot>& outputs,
      const std::unordered_map<ValueId, ggml_tensor*>& persistent,
      const std::unordered_map<ValueId, ggml_tensor*>& row_scales,
      const std::unordered_map<ValueId, ggml_tensor*>& rope_factors,
      const FoldedBatchNorms& batch_norms,
      std::unordered_map<ValueId, int64_t> key_extents,
      std::unordered_map<ValueId, int64_t> key_starts,
      std::unordered_map<ValueId, int64_t> host_flags,
      size_t graph_size,
      ggml_backend_dev_t gpu,
      bool exact_topk,
      bool exact_gelu,
      ConstantInts constant_ints,
      bool f32_accumulation,
      bool flash_attention,
      bool f32_attention_kv,
      const OffGraphCacheBinding* offgraph_cache = nullptr);

  GraphInstance build();

  // Inputs that gather their rows from, and outputs that set their rows in,
  // the [row width, rows] tensor at their position; null for the others.
  void bind_rows(
      std::vector<ggml_tensor*> input_rows,
      std::vector<RowsColumns> output_rows);

  // A graph of `nodes` alone, which read only persistent tensors, whose
  // outputs are those of `values` that compute something; a value that only
  // views a persistent tensor costs nothing per call and is left out.
  FoldGraph build_folds(
      const std::vector<NodeId>& nodes,
      const std::vector<ValueId>& values);

 private:
  void begin();
  bool folded(const Node& node) const;
  ggml_tensor* as_output(ggml_tensor* result, const TensorMeta& meta);
  void expand_write(ggml_tensor* write);
  ggml_tensor* write_back(ValueId value_id, ValueId target_id);
  ggml_tensor* snapshot(ggml_tensor* tensor);
  void seed_values();
  void seed_from_rows(size_t i, ggml_tensor* rows);
  void set(ValueId id, RuntimeValue value);
  ggml_tensor* narrowed_to_declared(ValueId id, ggml_tensor* tensor);
  const RuntimeValue& value(ValueId id) const;
  TensorRef view(ValueId id) const;
  TensorRef tensor(ValueId id) const;
  TensorRef
  tensor_arg(const Node& node, std::string_view name, size_t positional) const;
  TensorRef view_arg(const Node& node, std::string_view name, size_t positional)
      const;
  TensorRef rows_arg(const Node& node, std::string_view name, size_t positional)
      const;
  ValueId tensor_arg_id(
      const Node& node,
      std::string_view name,
      size_t positional) const;
  void set_view(ValueId id, TensorRef ref);
  void set_single_view(const Node& node, TensorRef result);
  std::optional<int64_t> key_extent_of(const Node& node) const;
  TensorRef last_axis_prefix(TensorRef ref, int64_t extent);
  int64_t int_value(const Argument& arg) const;
  int64_t int_arg(
      const Node& node,
      std::string_view name,
      size_t positional,
      int64_t fallback,
      bool optional = false) const;
  double float_arg(
      const Node& node,
      std::string_view name,
      size_t positional,
      double fallback,
      bool optional = false) const;
  bool bool_arg(
      const Node& node,
      std::string_view name,
      size_t positional,
      bool fallback) const;
  std::vector<int64_t> int_list(const Argument& arg) const;
  void set_single_output(const Node& node, TensorRef result);
  void check_high_rank_node(const Node& node, const std::string& key) const;
  void lower(const Node& node);
  void lower_linear(const Node& node);
  void lower_row_gather(const Node& node);
  void lower_expert_matmul(const Node& bmm, const Node& index);
  std::optional<std::pair<ValueId, int64_t>> repeated_tokens(
      ValueId mat2) const;
  int64_t experts_per_row(ValueId ids, int64_t count) const;
  void check_row_indices(ValueId id, int64_t rows);
  void require_exact_integers(
      ValueId id,
      const std::string& what,
      bool defer_to_host = false);
  void lower_rms_norm(const Node& node);
  void lower_layer_norm(const Node& node);
  void lower_gelu(const Node& node);
  void lower_glu(const Node& node);
  void lower_constant_pad(const Node& node);
  void lower_reshape(const Node& node);
  void lower_permute(const Node& node);
  void lower_transpose(const Node& node);
  void lower_copy_or_alias(const Node& node, bool alias);
  void lower_cast(const Node& node);
  ggml_tensor* as_f32(ggml_tensor* tensor);
  // An F16 or BF16 tensor in F32, for lowerings that compute in F32 only.
  ggml_tensor* half_as_f32(ggml_tensor* tensor);
  ggml_tensor* as_i32(ggml_tensor* tensor);
  void invalidate_cached_transforms(const ggml_tensor* target);
  ggml_tensor* contiguous(ggml_tensor* tensor);
  ggml_tensor* mul_mat(ggml_tensor* a, ggml_tensor* b);
  void index_written_values();
  bool touches_written_value(const Node& node) const;
  ggml_tensor* materialize(ggml_tensor* tensor);
  void mark_written(const ggml_tensor* target);

  struct BinaryOperands {
    ggml_tensor* lhs = nullptr;
    ggml_tensor* rhs = nullptr;
    std::vector<int64_t> sizes;
  };

  BinaryOperands tensor_operands(
      const TensorRef& left,
      const TensorRef& right,
      bool force_f32);
  void lower_binary(const Node& node, const std::string& key);
  ggml_tensor*
  glu_of_row_blocks(ggml_glu_op op, ggml_tensor* gate, ggml_tensor* up);
  static void require_float(const Node& node, const ggml_tensor* tensor);

  using Unary = ggml_tensor* (*)(ggml_context*, ggml_tensor*);

  void lower_unary(const Node& node, Unary fn);
  void lower_sqrt(const Node& node);
  void lower_hardtanh(const Node& node);
  void lower_elu(const Node& node);
  std::array<int, 2> pair_arg(
      const Node& node,
      std::string_view name,
      size_t positional,
      std::array<int, 2> fallback,
      int64_t min_value) const;
  std::optional<TensorRef> optional_tensor(
      const Node& node,
      std::string_view name,
      size_t positional) const;
  void require_only_first_output_used(const Node& node) const;
  static void require_f32(const Node& node, const ggml_tensor* tensor);
  void lower_bicubic2d_aa(const Node& node);
  void lower_patch_conv3d(const Node& node);
  void lower_convolution(const Node& node);
  void lower_batch_norm(const Node& node);
  void lower_max_pool2d(const Node& node);
  void lower_mean(const Node& node);
  void lower_reflection_pad(const Node& node, size_t spatial_dims);
  void lower_log10(const Node& node);
  void lower_sum(const Node& node);
  bool lower_sum_of_slices(const Node& node);
  void lower_amax(const Node& node);
  void lower_softmax(const Node& node);
  void lower_softplus(const Node& node);
  bool lower_mul_by_host_flag(const Node& node);
  bool lower_normalized_topk(const Node& node);
  ggml_tensor* single_use_sum(ValueId id) const;
  ggml_tensor* nan_mask(ggml_tensor* x);
  TensorRef permuted(const TensorRef& input, const std::vector<int64_t>& dims);
  // The `self` of a reduction as ggml rows of the reduced elements, and the
  // result sizes.
  std::pair<ggml_tensor*, std::vector<int64_t>> reduced_rows(
      const Node& node,
      const std::string& op);
  ggml_tensor* row_argmax(ggml_tensor* rows);
  ggml_tensor* row_max(ggml_tensor* rows);
  ggml_tensor* nan_where_rows_hold_nan(ggml_tensor* rows, ggml_tensor* values);
  void lower_split(const Node& node, const std::string& key);
  void lower_topk(const Node& node);
  void lower_argmax(const Node& node);
  ggml_tensor* first_argmax(ggml_tensor* rows);
  ggml_tensor* gpu_argmax(ggml_tensor* rows);
  ggml_tensor* softmax_rows(ValueId id) const;
  ggml_tensor* select_order(ggml_tensor* picked);
  void set_as_output_type(ValueId id, TensorRef result);
  void lower_where(const Node& node);
  void lower_index_select(const Node& node);
  ggml_tensor* broadcast_f32(
      const TensorRef& ref,
      const std::vector<int64_t>& sizes);
  void lower_full(const Node& node, const std::vector<int64_t>& sizes);
  void lower_functional_copy(const Node& node);
  ggml_tensor* in_output_type(ValueId id, ggml_tensor* result);
  ggml_tensor* last_dim_gather(ggml_tensor* table, ggml_tensor* indices);
  void lower_slice(const Node& node, bool copy);
  void lower_select(const Node& node, bool copy);
  void lower_unsqueeze(const Node& node);
  void lower_squeeze(const Node& node);
  void lower_expand(const Node& node);
  void lower_repeat(const Node& node);
  void lower_cat(const Node& node);
  void lower_matmul(const Node& node);
  void lower_update_cache(const Node& node);
  TensorRef active_cache(const TensorRef& cache, int64_t length);
  TensorRef causal_mask(int64_t tokens, int64_t keys, int64_t start);
  // Attention of q [D, T, H, B] over k, v [D, keys, Hkv, B] under an
  // additive mask, as [Dv, H, T, B].
  ggml_tensor* attend(
      ggml_tensor* q,
      ggml_tensor* k,
      ggml_tensor* v,
      ggml_tensor* mask,
      float scale);
  void lower_custom_sdpa(const Node& node);
  enum class Comparison { Le, Lt, Ge, Ne };
  void lower_compare(const Node& node, Comparison comparison);
  void lower_arange(const Node& node);
  DynamicQuant dynamic_quant_arg(
      const Node& node,
      std::string_view name,
      size_t positional) const;
  void set_dynamic_quant(const Node& node, const DynamicQuant& quant);
  void lower_choose_qparams(const Node& node);
  void lower_quantize_affine(const Node& node);
  void lower_dequantize_affine(const Node& node);
  void lower_rope(const Node& node);
  void lower_gated_delta_rule(const Node& node);
  ggml_tensor* skip_f16_cast(ggml_tensor* rows) const;
  void lower_index_put(const Node& node);
  ggml_tensor*
  attention_mask(ValueId id, int64_t tokens, int64_t start, int64_t keys);
  void lower_sdpa(const Node& node);
  ggml_tensor* attention_kv(ggml_tensor* kv) const;
  void lower_update_and_attend(const Node& node);
  void lower_sym_size(const Node& node);
  int64_t symbolic_operand(const Argument& arg) const;
  void lower_symbolic(const Node& node, const std::string& key);

  const Method& method_;
  const std::vector<InputSlot>& inputs_;
  const std::vector<OutputSlot>& outputs_;
  const std::unordered_map<ValueId, ggml_tensor*>& persistent_;
  const std::unordered_map<ValueId, ggml_tensor*>& row_scales_;
  const std::unordered_map<ValueId, ggml_tensor*>& rope_factors_;
  const FoldedBatchNorms& batch_norms_;
  // Mask values (and their producers) computed over a key prefix only.
  std::unordered_map<ValueId, int64_t> key_extents_;
  // SDPA masks under which every query masks the keys before a start.
  std::unordered_map<ValueId, int64_t> key_starts_;
  // One-element product operands the host computed to be 1 for this call.
  std::unordered_map<ValueId, int64_t> host_flags_;
  size_t graph_size_;
  // Primary GPU device, or nullptr on CPU.
  ggml_backend_dev_t gpu_;
  // GgmlEngineOptions::exact_topk_for_testing.
  bool exact_topk_;
  // GgmlEngineOptions::exact_gelu_for_testing.
  bool exact_gelu_;
  // Matrix multiplies with an F16 operand request F32 accumulation.
  bool f32_accumulation_;
  bool flash_attention_;
  // GgmlEngineOptions::f32_attention_kv_for_testing.
  bool f32_attention_kv_;
  ConstantInts constant_ints_;
  const OffGraphCacheBinding* offgraph_cache_;
  std::vector<RuntimeValue> values_;
  std::map<std::pair<ValueId, int64_t>, ggml_tensor*> attention_masks_;
  std::unordered_map<ggml_tensor*, ggml_tensor*> i32_casts_;
  std::unordered_set<const ggml_tensor*> persistent_storage_;
  std::unordered_set<const ggml_tensor*> aliased_storage_;
  std::unordered_set<const ggml_tensor*> written_storage_;
  std::unordered_set<ValueId> written_values_;
  // Set while lowering a node that touches a written value.
  bool copy_required_ = false;
  // Values lowered as non-contiguous views of shared storage, and their
  // copies.
  std::unordered_set<ValueId> deferred_;
  mutable std::unordered_map<ValueId, ggml_tensor*> deferred_copies_;
  GraphInstance instance_;
  std::vector<ggml_tensor*> input_rows_;
  std::vector<RowsColumns> output_rows_;
};

} // namespace ggml_detail
} // namespace ptn
