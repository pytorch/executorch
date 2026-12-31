// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/engine/ggml/GgmlTypes.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

namespace ptn::ggml_detail {
namespace {

constexpr std::string_view kGgufCodecPrefix = "gguf:";
constexpr size_t kQ40BlockElements = 32;

struct BlockQ40 {
  ggml_fp16_t d;
  uint8_t qs[kQ40BlockElements / 2];
};

bool is_lowercase_of(std::string_view lower, std::string_view name) {
  return std::ranges::equal(lower, name, [](char l, char c) {
    return l == std::tolower(static_cast<unsigned char>(c));
  });
}

// GGUF weight types validated against eager, each added with its op samples.
// Every other ggml type is rejected until it is.
constexpr ggml_type kValidatedGgufTypes[] = {
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
};

// The ggml type a "gguf:<type>" codec names, in lower case. GGUF stores
// ggml's blocks as they are, so every quantized type ggml can dequantize is a
// weight type, the same types ggml-cpu, the scheduler's fallback, can
// multiply; activation-only types such as q8_K are not. Asking ggml-base, not
// ggml-cpu, also works when the CPU backend is a loaded module.
ggml_type gguf_type(const PackedQuant& packed) {
  const std::string_view codec = packed.codec;
  if (codec.starts_with(kGgufCodecPrefix)) {
    const std::string_view name = codec.substr(kGgufCodecPrefix.size());
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
      const auto type = static_cast<ggml_type>(i);
      const char* type_name = ggml_type_name(type);
      if (ggml_is_quantized(type) && ggml_blck_size(type) > 0 &&
          ggml_get_type_traits(type)->to_float != nullptr &&
          type_name != nullptr && is_lowercase_of(name, type_name)) {
        if (std::ranges::find(kValidatedGgufTypes, type) ==
            std::end(kValidatedGgufTypes)) {
          throw std::runtime_error(
              "ggml: codec " + packed.codec + " not yet validated");
        }
        return type;
      }
    }
  }
  throw std::runtime_error(
      "ggml: unsupported PackedQuant codec '" + packed.codec +
      "'; expected 'gguf:' and a ggml weight quantization type");
}

} // namespace

size_t checked_numel(const std::vector<int64_t>& sizes) {
  size_t out = 1;
  for (const int64_t size : sizes) {
    if (size < 0 || static_cast<uint64_t>(size) > SIZE_MAX ||
        (size != 0 && out > SIZE_MAX / static_cast<size_t>(size))) {
      throw std::runtime_error("ggml: tensor shape is not representable");
    }
    out *= static_cast<size_t>(size);
  }
  return out;
}

// cppcheck-suppress unusedFunction
size_t checked_nbytes(const std::vector<int64_t>& sizes, ScalarType dtype) {
  const size_t numel = checked_numel(sizes);
  const size_t width = element_size(dtype);
  if (width != 0 && numel > SIZE_MAX / width) {
    throw std::runtime_error("ggml: tensor byte size overflows");
  }
  return numel * width;
}

const PackedQuant* packed_quant(const TensorMeta& meta) {
  if (!meta.quant) {
    return nullptr;
  }
  return std::get_if<PackedQuant>(&*meta.quant);
}

size_t packed_nbytes(const TensorMeta& meta) {
  const PackedQuant* packed = packed_quant(meta);
  if (packed == nullptr) {
    throw std::runtime_error("ggml: tensor has no PackedQuant scheme");
  }
  const ggml_type type = gguf_type(*packed);
  const int64_t block = ggml_blck_size(type);
  // A 3-D weight stacks E experts' [O, I] matrices, expert-major as in GGUF.
  if ((meta.sizes.size() != 2 && meta.sizes.size() != 3) ||
      std::ranges::any_of(meta.sizes, [](int64_t size) { return size <= 0; }) ||
      meta.sizes.back() % block != 0) {
    throw std::runtime_error(
        "ggml: " + packed->codec +
        " weight must have logical shape [O, I] or [E, O, I] with I "
        "divisible by " +
        std::to_string(block));
  }
  const std::vector<int64_t> leading(meta.sizes.begin(), meta.sizes.end() - 1);
  const size_t rows = checked_numel(leading);
  const size_t blocks = static_cast<size_t>(meta.sizes.back() / block);
  const size_t block_bytes = ggml_type_size(type);
  if (blocks > SIZE_MAX / block_bytes ||
      rows > SIZE_MAX / (blocks * block_bytes)) {
    throw std::runtime_error("ggml: packed weight byte size overflows");
  }
  return rows * blocks * block_bytes;
}

const AffineGroupQuant* affine_quant(const TensorMeta& meta) {
  if (!meta.quant) {
    return nullptr;
  }
  return std::get_if<AffineGroupQuant>(&*meta.quant);
}

// Q4_0 and Q8_0 store an fp16 scale for every 32 weights.
const AffineGroupQuant& checked_affine(const TensorMeta& meta) {
  const AffineGroupQuant* quant = affine_quant(meta);
  if (quant == nullptr ||
      !((quant->quant_min == -8 && quant->quant_max == 7) ||
        (quant->quant_min == -128 && quant->quant_max == 127)) ||
      quant->group_size <= 0 || quant->group_size % kQ40BlockElements != 0 ||
      meta.sizes.size() != 2 || meta.sizes[0] <= 0 || meta.sizes[1] <= 0 ||
      meta.sizes[1] % quant->group_size != 0) {
    throw std::runtime_error(
        "ggml: affine weights must be int4 or int8 [N, K] with groups divisible by 32");
  }
  return *quant;
}

// cppcheck-suppress unusedFunction
std::vector<float> to_float_vector(ByteSpan bytes, ScalarType dtype) {
  const size_t count = bytes.size() / std::max<size_t>(element_size(dtype), 1);
  std::vector<float> out(count);
  switch (dtype) {
    case ScalarType::Float:
      std::memcpy(out.data(), bytes.data(), count * sizeof(float));
      return out;
    case ScalarType::Half:
      ggml_fp16_to_fp32_row(
          reinterpret_cast<const ggml_fp16_t*>(bytes.data()),
          out.data(),
          static_cast<int64_t>(count));
      return out;
    case ScalarType::BFloat16:
      ggml_bf16_to_fp32_row(
          reinterpret_cast<const ggml_bf16_t*>(bytes.data()),
          out.data(),
          static_cast<int64_t>(count));
      return out;
    default:
      throw std::runtime_error(
          "ggml: expected a floating-point constant, got " +
          std::string(scalar_type_name(dtype)));
  }
}

// cppcheck-suppress unusedFunction
std::vector<uint8_t> affine_to_ggml_blocks(
    const TensorMeta& meta,
    ByteSpan packed,
    const std::vector<float>& scales) {
  static_assert(
      sizeof(BlockQ40) == sizeof(ggml_fp16_t) + kQ40BlockElements / 2);
  if (ggml_type_size(GGML_TYPE_Q4_0) != sizeof(BlockQ40) ||
      ggml_blck_size(GGML_TYPE_Q4_0) != kQ40BlockElements) {
    throw std::runtime_error("ggml: unexpected Q4_0 block layout");
  }
  const AffineGroupQuant& quant = checked_affine(meta);
  const size_t rows = static_cast<size_t>(meta.sizes[0]);
  const size_t cols = static_cast<size_t>(meta.sizes[1]);
  const size_t groups = cols / static_cast<size_t>(quant.group_size);
  if (quant.quant_min == -128) {
    constexpr size_t block_elements = 32;
    constexpr size_t block_bytes = sizeof(ggml_fp16_t) + block_elements;
    if (ggml_type_size(GGML_TYPE_Q8_0) != block_bytes ||
        ggml_blck_size(GGML_TYPE_Q8_0) != block_elements ||
        packed.size() != checked_numel(meta.sizes) ||
        scales.size() != rows * groups ||
        packed.size() / block_elements > SIZE_MAX / block_bytes) {
      throw std::runtime_error("ggml: invalid Q8_0 weight or scale size");
    }
    std::vector<uint8_t> out(packed.size() / block_elements * block_bytes);
    for (size_t offset = 0; offset < packed.size(); offset += block_elements) {
      const auto scale = ggml_fp32_to_fp16(scales[offset / quant.group_size]);
      auto* block = out.data() + offset / block_elements * block_bytes;
      std::memcpy(block, &scale, sizeof(scale));
      std::memcpy(
          block + sizeof(scale), packed.data() + offset, block_elements);
    }
    return out;
  }
  if (packed.size() != rows * cols / 2 || scales.size() != rows * groups) {
    throw std::runtime_error("ggml: affine weight or scale size mismatch");
  }
  std::vector<uint8_t> out(
      rows * (cols / kQ40BlockElements) * sizeof(BlockQ40));
  auto* block = reinterpret_cast<BlockQ40*>(out.data());
  // Column c sits in the low nibble when c is even, stored as q + 8: the same
  // offset encoding Q4_0 uses, so only the nibble order changes.
  for (size_t r = 0; r < rows; ++r) {
    const uint8_t* row = packed.data() + r * cols / 2;
    const auto nibble = [row](size_t c) -> uint8_t {
      return (row[c / 2] >> (4 * (c & 1))) & 0xF;
    };
    for (size_t c0 = 0; c0 < cols; c0 += kQ40BlockElements, ++block) {
      block->d = ggml_fp32_to_fp16(
          scales[r * groups + c0 / static_cast<size_t>(quant.group_size)]);
      for (size_t j = 0; j < kQ40BlockElements / 2; ++j) {
        block->qs[j] = static_cast<uint8_t>(
            nibble(c0 + j) | (nibble(c0 + j + kQ40BlockElements / 2) << 4));
      }
    }
  }
  return out;
}

// cppcheck-suppress unusedFunction
std::vector<uint8_t> affine_to_f32(
    const TensorMeta& meta,
    ByteSpan packed,
    const std::vector<float>& scales) {
  const AffineGroupQuant& quant = checked_affine(meta);
  const size_t rows = static_cast<size_t>(meta.sizes[0]);
  const size_t cols = static_cast<size_t>(meta.sizes[1]);
  const size_t group = static_cast<size_t>(quant.group_size);
  const size_t values_per_byte = quant.quant_min == -8 ? 2 : 1;
  if (packed.size() != checked_numel(meta.sizes) / values_per_byte ||
      scales.size() != rows * cols / group) {
    throw std::runtime_error("ggml: affine weight or scale size mismatch");
  }
  std::vector<uint8_t> out(checked_nbytes(meta.sizes, ScalarType::Float));
  // cppcheck-suppress invalidPointerCast ; the byte buffer is sized for floats
  // and only accessed as float
  auto* values = reinterpret_cast<float*>(out.data());
  for (size_t r = 0; r < rows; ++r) {
    const uint8_t* row = packed.data() + r * cols / values_per_byte;
    for (size_t c = 0; c < cols; ++c) {
      const int q = values_per_byte == 1
          ? static_cast<int8_t>(row[c])
          : ((row[c / 2] >> (4 * (c & 1))) & 0xF) - 8;
      values[r * cols + c] =
          static_cast<float>(q) * scales[r * (cols / group) + c / group];
    }
  }
  return out;
}

static ggml_type to_ggml_type(const TensorMeta& meta) {
  if (affine_quant(meta) != nullptr) {
    return checked_affine(meta).quant_min == -8 ? GGML_TYPE_Q4_0
                                                : GGML_TYPE_Q8_0;
  }
  if (const PackedQuant* packed = packed_quant(meta)) {
    packed_nbytes(meta);
    return gguf_type(*packed);
  }
  switch (meta.dtype) {
    case ScalarType::Float:
      return GGML_TYPE_F32;
    case ScalarType::Half:
      return GGML_TYPE_F16;
    case ScalarType::BFloat16:
      return GGML_TYPE_BF16;
    case ScalarType::Int:
      return GGML_TYPE_I32;
    case ScalarType::Long:
      return GGML_TYPE_I64;
    // Byte, Char, Short and Double would be I8, I16 and F64, which ggml
    // cannot convert to any other type.
    default:
      throw std::runtime_error(
          "ggml: unsupported tensor dtype " +
          std::string(scalar_type_name(meta.dtype)));
  }
}

// ggml has no int64 kernels, so int64 values are carried as I32.
// cppcheck-suppress unusedFunction
ggml_type compute_type(const TensorMeta& meta) {
  return meta.dtype == ScalarType::Long ? GGML_TYPE_I32 : to_ggml_type(meta);
}

// Leading size-1 dims add nothing to the layout, so a tensor above rank 4
// whose extra leading dims are all 1 runs at rank 4.
std::vector<int64_t> fold_leading_ones(const std::vector<int64_t>& sizes) {
  size_t lead = 0;
  while (sizes.size() - lead > GGML_MAX_DIMS && sizes[lead] == 1) {
    ++lead;
  }
  return {sizes.begin() + static_cast<std::ptrdiff_t>(lead), sizes.end()};
}

std::array<int64_t, GGML_MAX_DIMS> reversed_extents(
    const std::vector<int64_t>& full_sizes) {
  const std::vector<int64_t> sizes = fold_leading_ones(full_sizes);
  if (sizes.size() > GGML_MAX_DIMS) {
    throw std::runtime_error(
        "ggml: a tensor above rank 4 needs every extra leading dim to be 1");
  }
  std::array<int64_t, GGML_MAX_DIMS> ne{1, 1, 1, 1};
  for (size_t i = 0; i < sizes.size(); ++i) {
    ne[i] = sizes[sizes.size() - 1 - i];
  }
  return ne;
}

// cppcheck-suppress unusedFunction
ggml_tensor* new_tensor(
    ggml_context* ctx,
    ggml_type type,
    const std::vector<int64_t>& sizes) {
  const auto ne = reversed_extents(sizes);
  return ggml_new_tensor(
      ctx,
      type,
      std::max(1, static_cast<int>(fold_leading_ones(sizes).size())),
      ne.data());
}

// cppcheck-suppress unusedFunction
std::vector<uint8_t> narrow_to_int32(ByteSpan bytes) {
  const size_t numel = bytes.size() / sizeof(int64_t);
  std::vector<uint8_t> out(numel * sizeof(int32_t));
  const auto* src = reinterpret_cast<const int64_t*>(bytes.data());
  auto* dst = reinterpret_cast<int32_t*>(out.data());
  for (size_t i = 0; i < numel; ++i) {
    if (src[i] < std::numeric_limits<int32_t>::min() ||
        src[i] > std::numeric_limits<int32_t>::max()) {
      throw std::runtime_error("ggml: int64 input does not fit in int32");
    }
    dst[i] = static_cast<int32_t>(src[i]);
  }
  return out;
}

// cppcheck-suppress unusedFunction
ggml_tensor* set_rows_checked(
    ggml_context* ctx,
    ggml_tensor* dst,
    ggml_tensor* values,
    ggml_tensor* index,
    const std::string& what) {
  const int64_t count = ggml_nelements(values);
  if (count > static_cast<int64_t>(UINT32_MAX)) {
    throw std::runtime_error(
        "ggml: " + what + " writes " + std::to_string(count) +
        " values into a rows buffer, more than one row write supports (" +
        std::to_string(UINT32_MAX) + ")");
  }
  return ggml_set_rows(ctx, dst, values, index);
}

// cppcheck-suppress unusedFunction
void check_quantized_conversions(ggml_cgraph* graph) {
  for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
    const ggml_tensor* node = ggml_graph_node(graph, i);
    const ggml_tensor* source = node->src[0];
    const bool copy = node->op == GGML_OP_CPY || node->op == GGML_OP_DUP ||
        node->op == GGML_OP_CONT;
    if (copy && source != nullptr && ggml_is_quantized(source->type) &&
        node->type != source->type &&
        ggml_nelements(source) > kMaxQuantizedConversionElements) {
      throw std::runtime_error(
          "ggml: converting " + std::to_string(ggml_nelements(source)) + " " +
          ggml_type_name(source->type) + " elements to " +
          ggml_type_name(node->type) +
          " in one op, more than ggml's conversion indexes (" +
          std::to_string(kMaxQuantizedConversionElements) + ")");
    }
  }
}

} // namespace ptn::ggml_detail
