/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <emscripten.h>
#include <emscripten/bind.h>
#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <cstdlib>

#ifdef EXECUTORCH_ENABLE_EVENT_TRACER
#include <executorch/devtools/etdump/etdump_flatcc.h>
#endif

#ifdef EXECUTORCH_WASM_WEBGPU
#include <executorch/backends/webgpu/runtime/WebGPUDevice.h>
#include <memory>
#include <stdexcept>
#endif

#define THROW_JS_ERROR(errorType, message, ...)                           \
  ({                                                                      \
    char msg_buf[256];                                                    \
    int len = snprintf(msg_buf, sizeof(msg_buf), message, ##__VA_ARGS__); \
    if (len < sizeof(msg_buf)) {                                          \
      EM_ASM(throw new errorType(UTF8ToString($0)), msg_buf);             \
    } else {                                                              \
      std::string msg;                                                    \
      msg.resize(len);                                                    \
      snprintf(&msg[0], len + 1, message, ##__VA_ARGS__);                 \
      EM_ASM(throw new errorType(UTF8ToString($0)), msg.c_str());         \
    }                                                                     \
    __builtin_unreachable();                                              \
  })

/// Throws a JavaScript Error with the provided message if `error` is not `Ok`.
#define THROW_IF_ERROR(error, message, ...)          \
  ({                                                 \
    if ET_UNLIKELY ((error) != Error::Ok) {          \
      THROW_JS_ERROR(Error, message, ##__VA_ARGS__); \
    }                                                \
  })

/// Throws a JavaScript Error with the provided message if `cond` is not `true`.
#define THROW_IF_FALSE(cond, message, ...)           \
  ({                                                 \
    if ET_UNLIKELY (!(cond)) {                       \
      THROW_JS_ERROR(Error, message, ##__VA_ARGS__); \
    }                                                \
  })

using namespace emscripten;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;
using ::executorch::extension::BufferDataLoader;
using ::executorch::runtime::Error;
using ::executorch::runtime::EValue;
using ::executorch::runtime::EventTracer;
using ::executorch::runtime::Result;
using ::executorch::runtime::Tag;
using ::executorch::runtime::TensorInfo;

#ifdef EXECUTORCH_ENABLE_EVENT_TRACER
using executorch::etdump::ETDumpGen;
#endif

#ifdef EXECUTORCH_WASM_WEBGPU
using ::executorch::backends::webgpu::create_webgpu_context;
using ::executorch::backends::webgpu::destroy_webgpu_context;
using ::executorch::backends::webgpu::set_default_webgpu_context;
using ::executorch::backends::webgpu::WebGPUContext;
#endif

namespace executorch {
namespace extension {
namespace wasm {

namespace {

// val represents all JS values. Using val_array to specify that we specifically
// want an array.
template <typename T>
using val_array = val;

template <typename T>
inline void js_array_push(val_array<T>& array, const T& value) {
  array.call<void>("push", value);
}

#define JS_FORALL_SUPPORTED_TENSOR_TYPES(_) \
  _(float, Float)                           \
  _(int64_t, Long)

inline ::executorch::runtime::Result<ssize_t> compute_expected_numel(
    const std::vector<torch::executor::Tensor::SizesType>& sizes) {
  return executorch::aten::safe_numel(sizes.data(), sizes.size());
}

template <typename T>
inline void assert_valid_numel(
    const std::vector<T>& data,
    const std::vector<torch::executor::Tensor::SizesType>& sizes) {
  auto computed_numel = compute_expected_numel(sizes);
  THROW_IF_ERROR(
      computed_numel.error(), "Invalid tensor sizes: numel computation failed");
  THROW_IF_FALSE(
      data.size() == static_cast<size_t>(computed_numel.get()),
      "Required %ld elements, given %ld",
      computed_numel.get(),
      data.size());
}

constexpr size_t MAX_ELEMENTS = 8 * 1024 * 1024;

template <typename T>
std::vector<T> convertJSGeneratorToNumberVector(val generator) {
  std::vector<T> data;
  while (true) {
    val next = generator.call<val>("next");
    if (next["done"].as<bool>()) {
      break;
    }
    data.push_back(next["value"].as<T>());
    if (data.size() >= MAX_ELEMENTS) {
      THROW_JS_ERROR(
          RangeError,
          "Generator exceeded maximum element count of %zu",
          MAX_ELEMENTS);
    }
  }
  return data;
}

// make_tensor_ptr() aborts the program on an invalid layout. This throws a JS
// error instead.
void assert_layout_valid(
    const std::vector<executorch::aten::SizesType>& sizes,
    const std::vector<executorch::aten::DimOrderType>& dim_order,
    const std::vector<executorch::aten::StridesType>& strides) {
  THROW_IF_ERROR(
      validate_tensor_layout(sizes, dim_order, strides),
      "Invalid tensor layout.");
}

/**
 * EXPERIMENTAL: JavaScript wrapper for ExecuTorch Tensor.
 */
class ET_EXPERIMENTAL JsTensor {
 public:
  JsTensor() = delete;
  JsTensor(const JsTensor&) = delete;
  JsTensor& operator=(const JsTensor&) = delete;
  JsTensor(JsTensor&&) = default;
  JsTensor& operator=(JsTensor&&) = default;

  explicit JsTensor(TensorPtr tensor) : tensor_(std::move(tensor)) {}
  explicit JsTensor(Tensor&& tensor)
      : tensor_(std::make_shared<Tensor>(tensor)) {}

  const Tensor& get_tensor() const {
    THROW_IF_FALSE(tensor_, "Tensor is null");
    return *tensor_;
  }

  ScalarType get_scalar_type() const {
    THROW_IF_FALSE(tensor_, "Tensor is null");
    return tensor_->scalar_type();
  }
  val get_data() const {
    switch (get_scalar_type()) {
#define JS_CASE_TENSOR_TO_VAL_TYPE(T, NAME)                        \
  case ScalarType::NAME:                                           \
    THROW_IF_FALSE(tensor_->data_ptr<T>(), "Tensor data is null"); \
    return val(typed_memory_view(tensor_->numel(), tensor_->data_ptr<T>()));
      JS_FORALL_SUPPORTED_TENSOR_TYPES(JS_CASE_TENSOR_TO_VAL_TYPE)
      default:
        THROW_JS_ERROR(
            TypeError, "Unsupported Tensor type: %d", get_scalar_type());
    }
  }
  val_array<int> get_sizes() const {
    return val::array(get_tensor().sizes().begin(), get_tensor().sizes().end());
  }

  static std::unique_ptr<JsTensor> full(val_array<int> sizes, val fill_value) {
    // If type is unspecified, infer the type from the fill value.
    // Assume it is a Bigint if not Number.
    return full(
        sizes,
        fill_value,
        fill_value.isNumber() ? ScalarType::Float : ScalarType::Long);
  }

  static std::unique_ptr<JsTensor>
  full(val_array<int> sizes, val fill_value, ScalarType type) {
    auto sizes_vec =
        convertJSArrayToNumberVector<executorch::aten::SizesType>(sizes);
    switch (type) {
#define JS_CASE_FULL_VECTOR_TYPE(T, NAME)                                 \
  case ScalarType::NAME: {                                                \
    TensorPtr tensor =                                                    \
        extension::full(sizes_vec, fill_value.as<T>(), ScalarType::NAME); \
    return std::make_unique<JsTensor>(std::move(tensor));                 \
  }
      JS_FORALL_SUPPORTED_TENSOR_TYPES(JS_CASE_FULL_VECTOR_TYPE)
      default:
        THROW_JS_ERROR(TypeError, "Unsupported Tensor type: %d", type);
    }
  }

  static std::unique_ptr<JsTensor> zeros(val_array<int> sizes) {
    return zeros(sizes, ScalarType::Float);
  }

  static std::unique_ptr<JsTensor> zeros(
      val_array<int> sizes,
      ScalarType type) {
    auto sizes_vec =
        convertJSArrayToNumberVector<executorch::aten::SizesType>(sizes);
    TensorPtr tensor = extension::zeros(sizes_vec, type);
    return std::make_unique<JsTensor>(std::move(tensor));
  }

  static std::unique_ptr<JsTensor> ones(val_array<int> sizes) {
    return ones(sizes, ScalarType::Float);
  }

  static std::unique_ptr<JsTensor> ones(val_array<int> sizes, ScalarType type) {
    auto sizes_vec =
        convertJSArrayToNumberVector<executorch::aten::SizesType>(sizes);
    TensorPtr tensor = extension::ones(sizes_vec, type);
    return std::make_unique<JsTensor>(std::move(tensor));
  }

  static std::unique_ptr<JsTensor> from_array(
      val_array<int> sizes,
      val_array<val> data) {
    // If type is unspecified, infer the type from the data.
    // Assume it is a Bigint if not Number.
    return from_array(
        sizes,
        data,
        data["length"].as<size_t>() == 0 || data[0].isNumber()
            ? ScalarType::Float
            : ScalarType::Long);
  }

  static std::unique_ptr<JsTensor>
  from_array(val_array<int> sizes, val_array<val> data, ScalarType type) {
    return from_array(sizes, data, type, val::array());
  }

  static std::unique_ptr<JsTensor> from_array(
      val_array<int> sizes,
      val_array<val> data,
      ScalarType type,
      val_array<int> dim_order) {
    return from_array(sizes, data, type, dim_order, val::array());
  }

  static std::unique_ptr<JsTensor> from_array(
      val_array<int> sizes,
      val_array<val> data,
      ScalarType type,
      val_array<int> dim_order,
      val_array<int> strides) {
    auto sizes_vec =
        convertJSArrayToNumberVector<executorch::aten::SizesType>(sizes);

    auto dim_order_vec =
        convertJSArrayToNumberVector<executorch::aten::DimOrderType>(dim_order);
    auto strides_vec =
        convertJSArrayToNumberVector<executorch::aten::StridesType>(strides);

    assert_layout_valid(sizes_vec, dim_order_vec, strides_vec);
    switch (type) {
#define JS_CASE_FROM_ARRAY_VECTOR_TYPE(T, NAME)            \
  case ScalarType::NAME: {                                 \
    auto data_vec = convertJSArrayToNumberVector<T>(data); \
    assert_valid_numel(data_vec, sizes_vec);               \
    TensorPtr tensor = make_tensor_ptr(                    \
        std::move(sizes_vec),                              \
        std::move(data_vec),                               \
        std::move(dim_order_vec),                          \
        std::move(strides_vec),                            \
        ScalarType::NAME);                                 \
    return std::make_unique<JsTensor>(std::move(tensor));  \
  }
      JS_FORALL_SUPPORTED_TENSOR_TYPES(JS_CASE_FROM_ARRAY_VECTOR_TYPE)
      default:
        THROW_JS_ERROR(TypeError, "Unsupported Tensor type: %d", type);
    }
  }

  static std::unique_ptr<JsTensor> from_iter(
      val_array<int> sizes,
      val_array<val> data) {
    return from_iter(sizes, data, ScalarType::Float);
  }

  static std::unique_ptr<JsTensor>
  from_iter(val_array<int> sizes, val_array<val> data, ScalarType type) {
    return from_iter(sizes, data, type, val::array());
  }

  static std::unique_ptr<JsTensor> from_iter(
      val_array<int> sizes,
      val_array<val> data,
      ScalarType type,
      val_array<int> dim_order) {
    return from_iter(sizes, data, type, dim_order, val::array());
  }

  static std::unique_ptr<JsTensor> from_iter(
      val_array<int> sizes,
      val_array<val> data,
      ScalarType type,
      val_array<int> dim_order,
      val_array<int> strides) {
    auto sizes_vec =
        convertJSArrayToNumberVector<executorch::aten::SizesType>(sizes);
    auto dim_order_vec =
        convertJSArrayToNumberVector<executorch::aten::DimOrderType>(dim_order);
    auto strides_vec =
        convertJSArrayToNumberVector<executorch::aten::StridesType>(strides);

    assert_layout_valid(sizes_vec, dim_order_vec, strides_vec);

    switch (type) {
#define JS_CASE_FROM_ITER_VECTOR_TYPE(T, NAME)                 \
  case ScalarType::NAME: {                                     \
    auto data_vec = convertJSGeneratorToNumberVector<T>(data); \
    assert_valid_numel(data_vec, sizes_vec);                   \
    TensorPtr tensor = make_tensor_ptr(                        \
        std::move(sizes_vec),                                  \
        std::move(data_vec),                                   \
        std::move(dim_order_vec),                              \
        std::move(strides_vec),                                \
        ScalarType::NAME);                                     \
    return std::make_unique<JsTensor>(std::move(tensor));      \
  }
      JS_FORALL_SUPPORTED_TENSOR_TYPES(JS_CASE_FROM_ITER_VECTOR_TYPE)
      default:
        THROW_JS_ERROR(TypeError, "Unsupported Tensor type: %d", type);
    }
  }

 private:
  TensorPtr tensor_;
};

// Converts JS value to EValue.
EValue to_evalue(val v) {
  if (v.isUndefined()) {
    THROW_JS_ERROR(TypeError, "Value cannot be undefined");
  }
  if (v.isNull()) {
    return EValue();
  } else if (v.isNumber()) {
    return EValue(v.as<double>());
  } else if (v.isTrue()) {
    return EValue(true);
  } else if (v.isFalse()) {
    return EValue(false);
  } else {
    const std::string& type_str = v.typeOf().as<std::string>();
    if (type_str == "bigint") {
      return EValue(v.as<int64_t>());
    } else if (type_str == "object") {
      // If it is an object, assume it is a tensor.
      THROW_IF_FALSE(
          v.instanceof
          (val::module_property("Tensor")),
          "Received non-tensor object: %s",
          val::global("JSON").call<std::string>("stringify", v).c_str());
      return EValue(v.as<JsTensor&>().get_tensor());
    }
    THROW_JS_ERROR(
        TypeError, "Unsupported JavaScript type: %s", type_str.c_str());
  }
}

// Converts EValue to JS value.
val to_val(EValue&& v) {
  if (v.isNone()) {
    return val::null();
  } else if (v.isInt()) {
    return val(v.toInt());
  } else if (v.isDouble()) {
    return val(v.toDouble());
  } else if (v.isBool()) {
    return val(v.toBool());
  } else if (v.isTensor()) {
    Tensor tensor = std::move(v).toTensor();
    std::unique_ptr<JsTensor> wrapper =
        std::make_unique<JsTensor>(std::move(tensor));
    return val(std::move(wrapper));
  } else {
    char tag_buf[32];
    runtime::tag_to_string(v.tag, tag_buf, sizeof(tag_buf));
    THROW_JS_ERROR(TypeError, "Unsupported EValue type: %s", tag_buf);
  }
}

/**
 * EXPERIMENTAL: JavaScript object containing tensor metadata.
 */
struct ET_EXPERIMENTAL JsTensorInfo {
  val_array<int32_t> sizes;
  val_array<uint8_t> dim_order;
  ScalarType scalar_type;
  bool is_memory_planned;
  size_t nbytes;
  std::string name;

  static JsTensorInfo from_tensor_info(const TensorInfo& info) {
    return {
        val::array(info.sizes().begin(), info.sizes().end()),
        val::array(info.dim_order().begin(), info.dim_order().end()),
        info.scalar_type(),
        info.is_memory_planned(),
        info.nbytes(),
        std::string(info.name())};
  }
};

/**
 * EXPERIMENTAL: JavaScript object containing method metadata.
 */
struct ET_EXPERIMENTAL JsMethodMeta {
  std::string name;
  val_array<Tag> input_tags;
  val_array<JsTensorInfo> input_tensor_meta;
  val_array<Tag> output_tags;
  val_array<JsTensorInfo> output_tensor_meta;
  val_array<JsTensorInfo> attribute_tensor_meta;
  val_array<int64_t> memory_planned_buffer_sizes;
  val_array<std::string> backends;
  ET_DEPRECATED size_t num_instructions;

  static JsMethodMeta from_method_meta(const MethodMeta& meta) {
    JsMethodMeta new_meta{
        meta.name(),
        val::array(),
        val::array(),
        val::array(),
        val::array(),
        val::array(),
        val::array(),
        val::array(),
        meta.num_instructions()};
    for (int i = 0; i < meta.num_inputs(); i++) {
      Tag tag = meta.input_tag(i).get();
      js_array_push(new_meta.input_tags, tag);
      if (tag == Tag::Tensor) {
        js_array_push(
            new_meta.input_tensor_meta,
            JsTensorInfo::from_tensor_info(meta.input_tensor_meta(i).get()));
      } else {
        js_array_push(new_meta.input_tensor_meta, val::undefined());
      }
    }
    for (int i = 0; i < meta.num_outputs(); i++) {
      Tag tag = meta.output_tag(i).get();
      js_array_push(new_meta.output_tags, tag);
      if (tag == Tag::Tensor) {
        js_array_push(
            new_meta.output_tensor_meta,
            JsTensorInfo::from_tensor_info(meta.output_tensor_meta(i).get()));
      } else {
        js_array_push(new_meta.output_tensor_meta, val::undefined());
      }
    }
    for (int i = 0; i < meta.num_attributes(); i++) {
      js_array_push(
          new_meta.attribute_tensor_meta,
          JsTensorInfo::from_tensor_info(meta.attribute_tensor_meta(i).get()));
    }
    for (int i = 0; i < meta.num_memory_planned_buffers(); i++) {
      js_array_push(
          new_meta.memory_planned_buffer_sizes,
          meta.memory_planned_buffer_size(i).get());
    }
    for (int i = 0; i < meta.num_backends(); i++) {
      js_array_push(
          new_meta.backends, val::u8string(meta.get_backend_name(i).get()));
    }
    return new_meta;
  }
};

/**
 * EXPERIMENTAL: Wrapper around ETDumpResult for JavaScript.
 */
#ifdef EXECUTORCH_ENABLE_EVENT_TRACER
class ET_EXPERIMENTAL JsETDumpResult final {
 public:
  JsETDumpResult() = delete;
  JsETDumpResult(const JsETDumpResult&) = delete;
  JsETDumpResult& operator=(const JsETDumpResult&) = delete;
  JsETDumpResult(JsETDumpResult&&) = default;
  JsETDumpResult& operator=(JsETDumpResult&&) = default;

  explicit JsETDumpResult(uint8_t* buffer, size_t size)
      : buffer_(buffer), size_(size) {}

  ~JsETDumpResult() {
    free(buffer_);
  }

  val get_buffer() const {
    return val(typed_memory_view(size_, buffer_));
  }

 private:
  uint8_t* buffer_;
  size_t size_;
};
#endif

// EM_ASYNC_JS needs Asyncify, which only the WebGPU build links with.
#ifdef EXECUTORCH_WASM_WEBGPU
// Reads [offset, offset + size) of the Blob registered as Module.__etBlobs[id]
// into dst. Suspends the Wasm stack (Asyncify) until the read finishes. Returns
// 0, or a negative code on failure.
EM_ASYNC_JS(
    int,
    et_blob_read,
    (int id, double offset, double size, void* dst),
    {
      const blob = Module.__etBlobs && Module.__etBlobs[id];
      if (!blob)
        return -1;
      try {
        const bytes = new Uint8Array(
            await blob.slice(offset, offset + size).arrayBuffer());
        if (bytes.byteLength != size)
          return -2;
        HEAPU8.set(bytes, dst);
        return 0;
      } catch (e) {
        return -3;
      }
    });

// Synchronous fast path: if the registered object has a trySync(start, end)
// method that returns the bytes already in memory (e.g. prefetched), copy them
// without suspending. Returns 0 on success, 1 when the caller must make the
// asynchronous read, or a negative code on failure.
EM_JS(int, et_blob_read_sync, (int id, double offset, double size, void* dst), {
  const blob = Module.__etBlobs && Module.__etBlobs[id];
  if (!blob || typeof blob.trySync != 'function')
    return 1;
  const ab = blob.trySync(offset, offset + size);
  if (!ab)
    return 1;
  if (ab.byteLength != size)
    return -2;
  HEAPU8.set(new Uint8Array(ab), dst);
  return 0;
});

/**
 * EXPERIMENTAL: a DataLoader over a JavaScript Blob (e.g. an OPFS File), read
 * segment by segment, so a program never has to be resident in memory as a
 * whole. Each load() allocates just that segment; constants freed after upload
 * leave the heap at about the largest segment.
 */
class ET_EXPERIMENTAL BlobDataLoader final
    : public executorch::runtime::DataLoader {
 public:
  BlobDataLoader(int id, size_t size) : id_(id), size_(size) {}

  ET_NODISCARD Result<executorch::runtime::FreeableBuffer> load(
      size_t offset,
      size_t size,
      const executorch::runtime::DataLoader::SegmentInfo& segment_info)
      const override {
    if (offset > size_ || size > size_ - offset) {
      return Error::InvalidArgument;
    }
    if (size == 0) {
      return executorch::runtime::FreeableBuffer(nullptr, 0, nullptr);
    }
    void* data = std::aligned_alloc(
        kAlignment, (size + kAlignment - 1) / kAlignment * kAlignment);
    if (data == nullptr) {
      return Error::MemoryAllocationFailed;
    }
    const Error err = load_into(offset, size, segment_info, data);
    if (err != Error::Ok) {
      std::free(data);
      return err;
    }
    return executorch::runtime::FreeableBuffer(
        data, size, [](void*, void* d, size_t) { std::free(d); });
  }

  ET_NODISCARD Error load_into(
      size_t offset,
      size_t size,
      const executorch::runtime::DataLoader::SegmentInfo& /*segment_info*/,
      void* buffer) const override {
    if (offset > size_ || size > size_ - offset) {
      return Error::InvalidArgument;
    }
    if (size == 0) {
      return Error::Ok;
    }
    int rc = et_blob_read_sync(
        id_, static_cast<double>(offset), static_cast<double>(size), buffer);
    if (rc == 1) {
      rc = et_blob_read(
          id_, static_cast<double>(offset), static_cast<double>(size), buffer);
    }
    if (rc != 0) {
      ET_LOG(
          Error,
          "BlobDataLoader: read of %zu bytes at %zu failed (%d)",
          size,
          offset,
          rc);
      return Error::AccessFailed;
    }
    return Error::Ok;
  }

  ET_NODISCARD Result<size_t> size() const override {
    return size_;
  }

 private:
  static constexpr size_t kAlignment = 64;
  int id_;
  size_t size_;
};
#endif

/**
 * EXPERIMENTAL: Wrapper around extension/Module for JavaScript.
 */
class ET_EXPERIMENTAL JsModule final {
 public:
  JsModule() = delete;
  JsModule(const JsModule&) = delete;
  JsModule& operator=(const JsModule&) = delete;
  JsModule(JsModule&&) = default;
  JsModule& operator=(JsModule&&) = default;

  explicit JsModule(std::unique_ptr<Module> module)
      : buffer_(0), module_(std::move(module)) {}

  explicit JsModule(std::vector<uint8_t> buffer, std::unique_ptr<Module> module)
      : buffer_(std::move(buffer)), module_(std::move(module)) {}

  static std::unique_ptr<JsModule> load_from_uint8_array(val data) {
    size_t length = data["length"].as<size_t>();
    std::vector<uint8_t> buffer(length);
    val memory_view = val(typed_memory_view(length, buffer.data()));
    memory_view.call<void>("set", data);
    auto loader = std::make_unique<BufferDataLoader>(buffer.data(), length);

#ifdef EXECUTORCH_ENABLE_EVENT_TRACER
    std::unique_ptr<EventTracer> etdump_gen = std::make_unique<ETDumpGen>();
#else
    std::unique_ptr<EventTracer> etdump_gen = nullptr;
#endif
    return std::make_unique<JsModule>(
        std::move(buffer),
        std::make_unique<Module>(
            std::move(loader), nullptr, nullptr, std::move(etdump_gen)));
  }

#ifdef EXECUTORCH_WASM_WEBGPU
  // `id`: the key of a Blob in Module.__etBlobs (registered by the caller),
  // `size`: its byte length.
  static std::unique_ptr<JsModule> load_from_blob(int id, double size) {
#ifdef EXECUTORCH_ENABLE_EVENT_TRACER
    std::unique_ptr<EventTracer> etdump_gen = std::make_unique<ETDumpGen>();
#else
    std::unique_ptr<EventTracer> etdump_gen = nullptr;
#endif
    return std::make_unique<JsModule>(std::make_unique<Module>(
        std::make_unique<BlobDataLoader>(id, static_cast<size_t>(size)),
        nullptr,
        nullptr,
        std::move(etdump_gen)));
  }
#endif

  static std::unique_ptr<JsModule> load(val data) {
    if (data.isNull() || data.isUndefined()) {
      THROW_JS_ERROR(TypeError, "Data cannot be null or undefined");
    }
    if (data.isString()) {
#ifdef EXECUTORCH_ENABLE_EVENT_TRACER
      std::unique_ptr<EventTracer> etdump_gen = std::make_unique<ETDumpGen>();
#else
      std::unique_ptr<EventTracer> etdump_gen = nullptr;
#endif
      return std::make_unique<JsModule>(std::make_unique<Module>(
          data.as<std::string>(),
          Module::LoadMode::File,
          std::move(etdump_gen)));
    } else if (data.instanceof (val::global("Uint8Array"))) {
      return load_from_uint8_array(data);
    } else if (data.instanceof (val::global("ArrayBuffer"))) {
      return load_from_uint8_array(val::global("Uint8Array").new_(data));
    } else {
      THROW_JS_ERROR(
          TypeError,
          "Unsupported data type: %s",
          data.typeOf().as<std::string>().c_str());
    }
  }

  val get_methods() {
    auto res = module_->method_names();
    THROW_IF_ERROR(
        res.error(),
        "Failed to get methods, error: 0x%" PRIx32,
        static_cast<uint32_t>(res.error()));
    return val::array(res.get().begin(), res.get().end());
  }

  void load_method(const std::string& method_name) {
    Error res = module_->load_method(method_name);
    THROW_IF_ERROR(
        res,
        "Failed to load method %s, error: 0x%" PRIx32,
        method_name.c_str(),
        static_cast<uint32_t>(res));
  }

  JsMethodMeta get_method_meta(const std::string& method_name) {
    auto res = module_->method_meta(method_name);
    THROW_IF_ERROR(
        res.error(),
        "Failed to get method meta for %s, error: 0x%" PRIx32,
        method_name.c_str(),
        static_cast<uint32_t>(res.error()));
    return JsMethodMeta::from_method_meta(res.get());
  }

#ifdef EXECUTORCH_ENABLE_EVENT_TRACER
  std::unique_ptr<JsETDumpResult> etdump() {
    ETDumpGen* etdump_gen = dynamic_cast<ETDumpGen*>(module_->event_tracer());
    if (etdump_gen == nullptr) {
      return nullptr;
    }
    auto etdump_data = etdump_gen->get_etdump_data();
    return std::make_unique<JsETDumpResult>(
        static_cast<uint8_t*>(etdump_data.buf), etdump_data.size);
  }
#endif

  val_array<val> execute(const std::string& method, val js_inputs) {
    std::vector<EValue> inputs;
    if (js_inputs.isArray()) {
      size_t len = js_inputs["length"].as<size_t>();
      inputs.reserve(len);
      for (int i = 0; i < len; i++) {
        inputs.push_back(to_evalue(js_inputs[i]));
      }
    } else {
      inputs.push_back(to_evalue(js_inputs));
    }
    auto res = module_->execute(method, inputs);
    THROW_IF_ERROR(
        res.error(),
        "Failed to execute method %s, error: 0x%" PRIx32,
        method.c_str(),
        static_cast<uint32_t>(res.error()));
    std::vector<EValue> outputs = res.get();
    val js_outputs = val::array();
    for (auto& output : outputs) {
      js_array_push(js_outputs, to_val(std::move(output)));
    }
    return js_outputs;
  }

  val_array<val> forward(val inputs) {
    return execute("forward", inputs);
  }

 private:
  // If loaded from a buffer, keeps it alive for the lifetime of the module.
  std::vector<uint8_t> buffer_;
  std::unique_ptr<Module> module_;
};

#ifdef EXECUTORCH_WASM_WEBGPU
/**
 * EXPERIMENTAL: Owns the process-wide WebGPU context. The backend keeps a raw
 * pointer to whatever set_default_webgpu_context() was given, so the context
 * has to outlive every module loaded against it, and only one may ever be
 * registered.
 */
class ET_EXPERIMENTAL WebGPUContextOwner final {
 public:
  static WebGPUContextOwner& instance() {
    static WebGPUContextOwner owner;
    return owner;
  }

  void initialize() {
    if (context_) {
      return;
    }
    auto context = std::make_unique<WebGPUContext>(create_webgpu_context());
    set_default_webgpu_context(context.get());
    context_ = std::move(context);
  }

  ~WebGPUContextOwner() {
    if (context_) {
      set_default_webgpu_context(nullptr);
      destroy_webgpu_context(*context_);
    }
  }

 private:
  WebGPUContextOwner() = default;

  std::unique_ptr<WebGPUContext> context_;
};

void init_webgpu() {
  try {
    WebGPUContextOwner::instance().initialize();
  } catch (const std::exception& e) {
    THROW_JS_ERROR(Error, "Failed to initialize WebGPU: %s", e.what());
  }
}
#endif

} // namespace

EMSCRIPTEN_BINDINGS(WasmBindings) {
#ifdef EXECUTORCH_WASM_WEBGPU
  function("initWebGPU", &init_webgpu);
#endif
  enum_<ScalarType>("ScalarType")
#define JS_DECLARE_SCALAR_TYPE(T, NAME) .value(#NAME, ScalarType::NAME)
      JS_FORALL_SUPPORTED_TENSOR_TYPES(JS_DECLARE_SCALAR_TYPE);
  enum_<Tag>("Tag")
#define JS_DECLARE_TAG(NAME) .value(#NAME, Tag::NAME)
      EXECUTORCH_FORALL_TAGS(JS_DECLARE_TAG);

#ifdef EXECUTORCH_ENABLE_EVENT_TRACER
  class_<JsETDumpResult>("ETDumpResult")
      .property("buffer", &JsETDumpResult::get_buffer);
#endif

  class_<JsModule>("Module")
      .class_function("load", &JsModule::load)
#ifdef EXECUTORCH_WASM_WEBGPU
      .class_function("loadFromBlob", &JsModule::load_from_blob)
#endif
      .function("getMethods", &JsModule::get_methods)
      .function("loadMethod", &JsModule::load_method)
      .function("getMethodMeta", &JsModule::get_method_meta)
#ifdef EXECUTORCH_ENABLE_EVENT_TRACER
      .function("etdump", &JsModule::etdump)
#endif
      .function("execute", &JsModule::execute)
      .function("forward", &JsModule::forward);
  class_<JsTensor>("Tensor")
      .class_function(
          "zeros",
          select_overload<std::unique_ptr<JsTensor>(val)>(&JsTensor::zeros))
      .class_function(
          "zeros",
          select_overload<std::unique_ptr<JsTensor>(val, ScalarType)>(
              &JsTensor::zeros))
      .class_function(
          "ones",
          select_overload<std::unique_ptr<JsTensor>(val)>(&JsTensor::ones))
      .class_function(
          "ones",
          select_overload<std::unique_ptr<JsTensor>(val, ScalarType)>(
              &JsTensor::ones))
      .class_function(
          "full",
          select_overload<std::unique_ptr<JsTensor>(val, val)>(&JsTensor::full))
      .class_function(
          "full",
          select_overload<std::unique_ptr<JsTensor>(val, val, ScalarType)>(
              &JsTensor::full))
      .class_function(
          "fromArray",
          select_overload<std::unique_ptr<JsTensor>(val, val)>(
              &JsTensor::from_array))
      .class_function(
          "fromArray",
          select_overload<std::unique_ptr<JsTensor>(val, val, ScalarType)>(
              &JsTensor::from_array))
      .class_function(
          "fromArray",
          select_overload<std::unique_ptr<JsTensor>(val, val, ScalarType, val)>(
              &JsTensor::from_array))
      .class_function(
          "fromArray",
          select_overload<std::unique_ptr<JsTensor>(
              val, val, ScalarType, val, val)>(&JsTensor::from_array))
      .class_function(
          "fromIter",
          select_overload<std::unique_ptr<JsTensor>(val, val)>(
              &JsTensor::from_iter))
      .class_function(
          "fromIter",
          select_overload<std::unique_ptr<JsTensor>(val, val, ScalarType)>(
              &JsTensor::from_iter))
      .class_function(
          "fromIter",
          select_overload<std::unique_ptr<JsTensor>(val, val, ScalarType, val)>(
              &JsTensor::from_iter))
      .class_function(
          "fromIter",
          select_overload<std::unique_ptr<JsTensor>(
              val, val, ScalarType, val, val)>(&JsTensor::from_iter))
      .property("scalarType", &JsTensor::get_scalar_type)
      .property("data", &JsTensor::get_data)
      .property("sizes", &JsTensor::get_sizes);
  value_object<JsTensorInfo>("TensorInfo")
      .field("sizes", &JsTensorInfo::sizes)
      .field("dimOrder", &JsTensorInfo::dim_order)
      .field("scalarType", &JsTensorInfo::scalar_type)
      .field("isMemoryPlanned", &JsTensorInfo::is_memory_planned)
      .field("nbytes", &JsTensorInfo::nbytes)
      .field("name", &JsTensorInfo::name);
  value_object<JsMethodMeta>("MethodMeta")
      .field("name", &JsMethodMeta::name)
      .field("inputTags", &JsMethodMeta::input_tags)
      .field("inputTensorMeta", &JsMethodMeta::input_tensor_meta)
      .field("outputTags", &JsMethodMeta::output_tags)
      .field("outputTensorMeta", &JsMethodMeta::output_tensor_meta)
      .field("attributeTensorMeta", &JsMethodMeta::attribute_tensor_meta)
      .field(
          "memoryPlannedBufferSizes",
          &JsMethodMeta::memory_planned_buffer_sizes)
      .field("backends", &JsMethodMeta::backends)
      .field("numInstructions", &JsMethodMeta::num_instructions);

// For some reason Embind doesn't make it easy to get the names of enums.
// Additionally, different enums of the same type are considered to be equal.
// Assigning the name field fixes both of these issues.
#define JS_ASSIGN_SCALAR_TYPE_NAME(T, NAME) \
  val::module_property("ScalarType")[#NAME].set("name", #NAME);
  JS_FORALL_SUPPORTED_TENSOR_TYPES(JS_ASSIGN_SCALAR_TYPE_NAME)
#define JS_ASSIGN_TAG_NAME(NAME) \
  val::module_property("Tag")[#NAME].set("name", #NAME);
  EXECUTORCH_FORALL_TAGS(JS_ASSIGN_TAG_NAME)
}

} // namespace wasm
} // namespace extension
} // namespace executorch
