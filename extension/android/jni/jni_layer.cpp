/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/android/jni/jni_helper.h>
#include <executorch/extension/android/jni/jni_layer_constants.h>

#include <executorch/extension/android/jni/log.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/runner_util/inputs.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/runtime/backend/backend_options_map.h>
#include <executorch/runtime/core/exec_aten/util/scalar_type_util.h>
#include <executorch/runtime/core/portable_type/tensor_impl.h>
#include <executorch/runtime/platform/log.h>
#include <executorch/runtime/platform/platform.h>
#include <executorch/runtime/platform/runtime.h>
#include <array>
#include <cassert>
#include <chrono>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef ET_USE_THREADPOOL
#include <cpuinfo.h>
#include <executorch/extension/threadpool/threadpool.h>
#ifdef EXECUTORCH_HAS_THREADPOOL_USE_N_THREADS_GUARD
#include <executorch/extension/threadpool/fb/threadpool_use_n_threads.h>
#endif
#endif

#ifdef EXECUTORCH_ANDROID_PROFILING
#include <executorch/devtools/etdump/etdump_flatcc.h>
#include <fcntl.h>
#include <unistd.h>
#endif

#include <fbjni/ByteBuffer.h>
#include <fbjni/fbjni.h>

using namespace executorch::extension;
using namespace torch::executor;

namespace executorch::extension {
class TensorHybrid : public facebook::jni::HybridClass<TensorHybrid> {
 public:
  constexpr static const char* kJavaDescriptor =
      "Lorg/pytorch/executorch/Tensor;";

  explicit TensorHybrid(executorch::aten::Tensor tensor) {}

  static facebook::jni::local_ref<TensorHybrid::javaobject>
  newJTensorFromTensor(const executorch::aten::Tensor& tensor) {
    const auto scalarType = tensor.scalar_type();
    if (scalar_type_to_java_dtype.count(scalarType) == 0) {
      std::stringstream ss;
      ss << "executorch::aten::Tensor scalar type "
         << static_cast<int>(scalarType) << " is not supported on java side";
      jni_helper::throwExecutorchException(
          static_cast<uint32_t>(Error::InvalidArgument), ss.str().c_str());
      return nullptr;
    }
    int jdtype = scalar_type_to_java_dtype.at(scalarType);

    const auto& tensor_shape = tensor.sizes();
    std::vector<jlong> tensor_shape_vec;
    for (const auto& s : tensor_shape) {
      tensor_shape_vec.push_back(s);
    }
    facebook::jni::local_ref<jlongArray> jTensorShape =
        facebook::jni::make_long_array(tensor_shape_vec.size());
    jTensorShape->setRegion(
        0, tensor_shape_vec.size(), tensor_shape_vec.data());

    std::vector<jint> dim_order_vec;
    dim_order_vec.reserve(tensor_shape_vec.size());
    const auto tensor_dim_order = tensor.dim_order();
    if (tensor_dim_order.size() == tensor_shape_vec.size()) {
      for (const auto& d : tensor_dim_order) {
        dim_order_vec.push_back(static_cast<jint>(d));
      }
    } else {
      for (size_t i = 0; i < tensor_shape_vec.size(); ++i) {
        dim_order_vec.push_back(static_cast<jint>(i));
      }
    }
    facebook::jni::local_ref<facebook::jni::JArrayInt> jDimOrder =
        facebook::jni::make_int_array(dim_order_vec.size());
    jDimOrder->setRegion(0, dim_order_vec.size(), dim_order_vec.data());

    static auto cls = TensorHybrid::javaClassStatic();
    // Note: this is safe as long as the data stored in tensor is valid; the
    // data won't go out of scope as long as the Method for the inference is
    // valid and there is no other inference call. Java layer picks up this
    // value immediately so the data is valid.
    facebook::jni::local_ref<facebook::jni::JByteBuffer> jTensorBuffer =
        facebook::jni::JByteBuffer::wrapBytes(
            (uint8_t*)tensor.data_ptr(), tensor.nbytes());
    jTensorBuffer->order(facebook::jni::JByteOrder::nativeOrder());

    static const auto jMethodNewTensor =
        cls->getStaticMethod<facebook::jni::local_ref<TensorHybrid::javaobject>(
            facebook::jni::alias_ref<facebook::jni::JByteBuffer>,
            facebook::jni::alias_ref<jlongArray>,
            facebook::jni::alias_ref<facebook::jni::JArrayInt>,
            jint,
            facebook::jni::alias_ref<jhybriddata>)>("nativeNewTensor");
    return jMethodNewTensor(
        cls,
        jTensorBuffer,
        jTensorShape,
        jDimOrder,
        jdtype,
        makeCxxInstance(tensor));
  }

  static TensorPtr newTensorFromJTensor(
      facebook::jni::alias_ref<TensorHybrid::javaobject> jtensor) {
    static auto cls = TensorHybrid::javaClassStatic();
    static const auto dtypeMethod = cls->getMethod<jint()>("dtypeJniCode");
    jint jdtype = dtypeMethod(jtensor);

    static const auto shapeField = cls->getField<jlongArray>("shape");
    auto jshape = jtensor->getFieldValue(shapeField);

    static const auto dimOrderField =
        cls->getField<facebook::jni::JArrayInt>("dimOrder");
    auto jdim_order = jtensor->getFieldValue(dimOrderField);

    static auto dataBufferMethod = cls->getMethod<
        facebook::jni::local_ref<facebook::jni::JBuffer::javaobject>()>(
        "getRawDataBuffer");
    facebook::jni::local_ref<facebook::jni::JBuffer> jbuffer =
        dataBufferMethod(jtensor);

    const auto rank = jshape->size();

    const auto shapeArr = jshape->getRegion(0, rank);
    std::vector<executorch::aten::SizesType> shape_vec;
    shape_vec.reserve(rank);

    int64_t numel = 1;
    for (int i = 0; i < rank; i++) {
      shape_vec.push_back(shapeArr[i]);
    }
    for (int i = rank - 1; i >= 0; --i) {
      numel *= shapeArr[i];
    }

    std::vector<executorch::aten::DimOrderType> dim_order_vec;
    dim_order_vec.reserve(rank);
    if (!jdim_order || jdim_order->size() != rank) {
      jni_helper::throwExecutorchException(
          static_cast<uint32_t>(Error::InvalidArgument),
          "Tensor dim_order size must match shape size");
      return nullptr;
    }
    const auto dimOrderArr = jdim_order->getRegion(0, rank);
    std::vector<char> seen_dim(rank, 0);
    for (int i = 0; i < rank; i++) {
      const jint d = dimOrderArr[i];
      if (d < 0 || d >= static_cast<jint>(rank) || seen_dim[d] != 0) {
        jni_helper::throwExecutorchException(
            static_cast<uint32_t>(Error::InvalidArgument),
            "Tensor dim_order must be a permutation of shape dimensions");
        return nullptr;
      }
      seen_dim[d] = 1;
      dim_order_vec.push_back(static_cast<executorch::aten::DimOrderType>(d));
    }

    JNIEnv* jni = facebook::jni::Environment::current();
    if (java_dtype_to_scalar_type.count(jdtype) == 0) {
      std::stringstream ss;
      ss << "Unknown Tensor jdtype: [" << jdtype << "]";
      jni_helper::throwExecutorchException(
          static_cast<uint32_t>(Error::InvalidArgument), ss.str().c_str());
      return nullptr;
    }
    ScalarType scalar_type = java_dtype_to_scalar_type.at(jdtype);
    const jlong dataCapacity = jni->GetDirectBufferCapacity(jbuffer.get());
    if (dataCapacity < 0) {
      std::stringstream ss;
      ss << "Tensor buffer is not direct or has invalid capacity";
      jni_helper::throwExecutorchException(
          static_cast<uint32_t>(Error::InvalidArgument), ss.str().c_str());
      return nullptr;
    }
    const size_t elementSize = executorch::runtime::elementSize(scalar_type);
    const jlong expectedElements = static_cast<jlong>(numel);
    const jlong expectedBytes =
        expectedElements * static_cast<jlong>(elementSize);
    const bool matchesElements = dataCapacity == expectedElements;
    const bool matchesBytes = dataCapacity == expectedBytes;
    if (!matchesElements && !matchesBytes) {
      std::stringstream ss;
      ss << "Tensor dimensions(elements number: " << numel
         << ") inconsistent with buffer capacity " << dataCapacity
         << " (element size bytes: " << elementSize << ")";
      jni_helper::throwExecutorchException(
          static_cast<uint32_t>(Error::InvalidArgument), ss.str().c_str());
      return nullptr;
    }
    return for_blob(
               jni->GetDirectBufferAddress(jbuffer.get()),
               shape_vec,
               scalar_type)
        .dim_order(std::move(dim_order_vec))
        .make_tensor_ptr();
  }

 private:
  friend HybridBase;
};

class JEValue : public facebook::jni::JavaClass<JEValue> {
 public:
  constexpr static const char* kJavaDescriptor =
      "Lorg/pytorch/executorch/EValue;";

  constexpr static int kTypeCodeTensor = 1;
  constexpr static int kTypeCodeString = 2;
  constexpr static int kTypeCodeDouble = 3;
  constexpr static int kTypeCodeInt = 4;
  constexpr static int kTypeCodeBool = 5;

  static facebook::jni::local_ref<JEValue> newJEValueFromEValue(EValue evalue) {
    if (evalue.isTensor()) {
      static auto jMethodTensor =
          JEValue::javaClassStatic()
              ->getStaticMethod<facebook::jni::local_ref<JEValue>(
                  facebook::jni::local_ref<TensorHybrid::javaobject>)>("from");
      return jMethodTensor(
          JEValue::javaClassStatic(),
          TensorHybrid::newJTensorFromTensor(evalue.toTensor()));
    } else if (evalue.isInt()) {
      static auto jMethodTensor =
          JEValue::javaClassStatic()
              ->getStaticMethod<facebook::jni::local_ref<JEValue>(jlong)>(
                  "from");
      return jMethodTensor(JEValue::javaClassStatic(), evalue.toInt());
    } else if (evalue.isDouble()) {
      static auto jMethodTensor =
          JEValue::javaClassStatic()
              ->getStaticMethod<facebook::jni::local_ref<JEValue>(jdouble)>(
                  "from");
      return jMethodTensor(JEValue::javaClassStatic(), evalue.toDouble());
    } else if (evalue.isBool()) {
      static auto jMethodTensor =
          JEValue::javaClassStatic()
              ->getStaticMethod<facebook::jni::local_ref<JEValue>(jboolean)>(
                  "from");
      return jMethodTensor(JEValue::javaClassStatic(), evalue.toBool());
    } else if (evalue.isString()) {
      static auto jMethodTensor =
          JEValue::javaClassStatic()
              ->getStaticMethod<facebook::jni::local_ref<JEValue>(
                  facebook::jni::local_ref<jstring>)>("from");
      std::string str =
          std::string(evalue.toString().begin(), evalue.toString().end());
      return jMethodTensor(
          JEValue::javaClassStatic(), facebook::jni::make_jstring(str));
    }
    std::stringstream ss;
    ss << "Unknown EValue type: [" << static_cast<int>(evalue.tag) << "]";
    jni_helper::throwExecutorchException(
        static_cast<uint32_t>(Error::InvalidArgument), ss.str().c_str());
    return {};
  }

  static TensorPtr JEValueToTensorImpl(
      facebook::jni::alias_ref<JEValue> JEValue) {
    static const auto typeCodeField =
        JEValue::javaClassStatic()->getField<jint>("mTypeCode");
    const auto typeCode = JEValue->getFieldValue(typeCodeField);
    if (JEValue::kTypeCodeTensor == typeCode) {
      static const auto jMethodGetTensor =
          JEValue::javaClassStatic()
              ->getMethod<facebook::jni::alias_ref<TensorHybrid::javaobject>()>(
                  "toTensor");
      auto jtensor = jMethodGetTensor(JEValue);
      return TensorHybrid::newTensorFromJTensor(jtensor);
    }
    std::stringstream ss;
    ss << "Unknown EValue typeCode: " << typeCode;
    jni_helper::throwExecutorchException(
        static_cast<uint32_t>(Error::InvalidArgument), ss.str().c_str());
    return {};
  }
};

class ExecuTorchJni : public facebook::jni::HybridClass<ExecuTorchJni> {
 private:
  friend HybridBase;
  std::unique_ptr<Module> module_;
#if defined(ET_USE_THREADPOOL) && \
    defined(EXECUTORCH_HAS_THREADPOOL_USE_N_THREADS_GUARD)
  int num_threads_{0};
#endif

 public:
  constexpr static auto kJavaDescriptor = "Lorg/pytorch/executorch/Module;";

  static facebook::jni::local_ref<jhybriddata> initHybrid(
      facebook::jni::alias_ref<jclass>,
      facebook::jni::alias_ref<jstring> modelPath,
      jint loadMode,
      jint numThreads) {
    return makeCxxInstance(modelPath, loadMode, numThreads);
  }

  static facebook::jni::local_ref<jhybriddata> initHybridWithOptions(
      facebook::jni::alias_ref<jclass>,
      facebook::jni::alias_ref<jstring> modelPath,
      jint loadMode,
      jint numThreads,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>>
          backendNames,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>> optionKeys,
      facebook::jni::alias_ref<facebook::jni::JArrayInt> optionValues) {
    return makeCxxInstance(
        modelPath,
        loadMode,
        numThreads,
        backendNames,
        optionKeys,
        optionValues);
  }

  static facebook::jni::local_ref<jhybriddata> initHybridWithTypedOptions(
      facebook::jni::alias_ref<jclass>,
      facebook::jni::alias_ref<jstring> modelPath,
      jint loadMode,
      jint numThreads,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>>
          backendNames,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>> optionKeys,
      facebook::jni::alias_ref<facebook::jni::JArrayInt> optionTypes,
      facebook::jni::alias_ref<facebook::jni::JArrayInt> optionIntValues,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>>
          optionStringValues) {
    return makeCxxInstance(
        modelPath,
        loadMode,
        numThreads,
        backendNames,
        optionKeys,
        optionTypes,
        optionIntValues,
        optionStringValues);
  }

  ExecuTorchJni(
      facebook::jni::alias_ref<jstring> modelPath,
      jint loadMode,
      jint numThreads) {
    Module::LoadMode load_mode = Module::LoadMode::Mmap;
    if (loadMode == 0) {
      load_mode = Module::LoadMode::File;
    } else if (loadMode == 1) {
      load_mode = Module::LoadMode::Mmap;
    } else if (loadMode == 2) {
      load_mode = Module::LoadMode::MmapUseMlock;
    } else if (loadMode == 3) {
      load_mode = Module::LoadMode::MmapUseMlockIgnoreErrors;
    }
#ifdef EXECUTORCH_ANDROID_PROFILING
    auto etdump_gen = std::make_unique<executorch::etdump::ETDumpGen>();
#else
    auto etdump_gen = nullptr;
#endif
    try {
      module_ = std::make_unique<Module>(
          modelPath->toStdString(), load_mode, std::move(etdump_gen));
    } catch (const std::exception& e) {
      executorch::jni_helper::throwExecutorchException(
          static_cast<uint32_t>(Error::Internal),
          std::string("Failed to create Module: ") + e.what());
    } catch (...) {
      executorch::jni_helper::throwExecutorchException(
          static_cast<uint32_t>(Error::Internal),
          "Failed to create Module: unknown native error");
    }

#ifdef ET_USE_THREADPOOL
    // Default to using cores/2 threadpool threads. The long-term plan is to
    // improve performant core detection in CPUInfo, but for now we can use
    // cores/2 as a sane default.
    //
    // Based on testing, this is almost universally faster than using all
    // cores, as efficiency cores can be quite slow. In extreme cases, using
    // all cores can be 10x slower than using cores/2.
#ifdef __ANDROID__
    int thread_count =
        numThreads != 0 ? numThreads : cpuinfo_get_processors_count() / 2;
#else
    int thread_count = numThreads;
    if (thread_count == 0) {
      // A backend-free desktop build reaches this before backend registration.
      if (cpuinfo_initialize()) {
        thread_count = cpuinfo_get_processors_count() / 2;
      } else {
        ET_LOG(
            Error,
            "cpuinfo initialization failed; keeping thread count unchanged");
      }
    }
#endif
#ifdef EXECUTORCH_HAS_THREADPOOL_USE_N_THREADS_GUARD
    num_threads_ = thread_count;
#else
    auto threadpool = executorch::extension::threadpool::get_threadpool();
    if (threadpool) {
      if (thread_count > 0) {
        threadpool->_unsafe_reset_threadpool(thread_count);
      }
    }
#endif
#endif
  }

  // Loads with the backend options after base construction, so the real load
  // error surfaces here instead of being masked by the base ctor's "Failed to
  // create Module".
  ExecuTorchJni(
      facebook::jni::alias_ref<jstring> modelPath,
      jint loadMode,
      jint numThreads,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>>
          backendNames,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>> optionKeys,
      facebook::jni::alias_ref<facebook::jni::JArrayInt> optionValues)
      : ExecuTorchJni(modelPath, loadMode, numThreads) {
    const size_t count = backendNames->size();
    if (optionKeys->size() != count || optionValues->size() != count) {
      executorch::jni_helper::throwExecutorchException(
          static_cast<uint32_t>(Error::InvalidArgument),
          "backend option arrays must have equal length");
      return;
    }
    auto values = optionValues->pin();
    load_with_backend_options(
        backendNames,
        optionKeys,
        [&](size_t i, executorch::runtime::BackendOption& option) {
          option.value = static_cast<int>(values[i]);
          return true;
        });
  }

  ExecuTorchJni(
      facebook::jni::alias_ref<jstring> modelPath,
      jint loadMode,
      jint numThreads,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>>
          backendNames,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>> optionKeys,
      facebook::jni::alias_ref<facebook::jni::JArrayInt> optionTypes,
      facebook::jni::alias_ref<facebook::jni::JArrayInt> optionIntValues,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>>
          optionStringValues)
      : ExecuTorchJni(modelPath, loadMode, numThreads) {
    const size_t count = backendNames->size();
    if (optionKeys->size() != count || optionTypes->size() != count ||
        optionIntValues->size() != count ||
        optionStringValues->size() != count) {
      executorch::jni_helper::throwExecutorchException(
          static_cast<uint32_t>(Error::InvalidArgument),
          "backend option arrays must have equal length");
      return;
    }
    auto types = optionTypes->pin();
    auto int_values = optionIntValues->pin();
    load_with_backend_options(
        backendNames,
        optionKeys,
        [&](size_t i, executorch::runtime::BackendOption& option) {
          switch (types[i]) {
            case kBackendOptionTypeInt:
              option.value = static_cast<int>(int_values[i]);
              return true;
            case kBackendOptionTypeBool:
              option.value = int_values[i] != 0;
              return true;
            case kBackendOptionTypeString: {
              const std::string value =
                  optionStringValues->getElement(i)->toStdString();
              if (value.size() >= executorch::runtime::kMaxOptionValueLength) {
                executorch::jni_helper::throwExecutorchException(
                    static_cast<uint32_t>(Error::InvalidArgument),
                    std::string("backend option value too long for key: ") +
                        option.key);
                return false;
              }
              std::array<char, executorch::runtime::kMaxOptionValueLength>
                  chars{};
              value.copy(chars.data(), value.size());
              option.value = chars;
              return true;
            }
            default:
              executorch::jni_helper::throwExecutorchException(
                  static_cast<uint32_t>(Error::InvalidArgument),
                  std::string("unknown backend option type for key: ") +
                      option.key);
              return false;
          }
        });
  }

 private:
  // Must match the type tags in BackendOptionsMap.kt.
  static constexpr jint kBackendOptionTypeInt = 0;
  static constexpr jint kBackendOptionTypeBool = 1;
  static constexpr jint kBackendOptionTypeString = 2;

  template <typename SetValue>
  void load_with_backend_options(
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>>
          backendNames,
      facebook::jni::alias_ref<facebook::jni::JArrayClass<jstring>> optionKeys,
      SetValue set_value) {
    // Group entries by backend; the grouped vectors back the map's Spans, so
    // they must outlive the load() call (which deep-copies).
    std::map<std::string, std::vector<executorch::runtime::BackendOption>>
        grouped;
    const size_t count = backendNames->size();
    for (size_t i = 0; i < count; ++i) {
      executorch::runtime::BackendOption option{};
      const std::string key = optionKeys->getElement(i)->toStdString();
      if (key.size() >= executorch::runtime::kMaxOptionKeyLength) {
        executorch::jni_helper::throwExecutorchException(
            static_cast<uint32_t>(Error::InvalidArgument),
            "backend option key too long: " + key);
        return;
      }
      std::strncpy(
          option.key,
          key.c_str(),
          executorch::runtime::kMaxOptionKeyLength - 1);
      option.key[executorch::runtime::kMaxOptionKeyLength - 1] = '\0';
      if (!set_value(i, option)) {
        return;
      }
      grouped[backendNames->getElement(i)->toStdString()].push_back(option);
    }

    executorch::runtime::LoadBackendOptionsMap options_map;
    for (auto& entry : grouped) {
      const auto set_error = options_map.set_options(
          entry.first.c_str(),
          executorch::runtime::Span<executorch::runtime::BackendOption>(
              entry.second.data(), entry.second.size()));
      if (set_error != Error::Ok) {
        executorch::jni_helper::throwExecutorchException(
            static_cast<uint32_t>(set_error),
            "Failed to set backend options for " + entry.first);
        return;
      }
    }

    const auto load_error = module_->load(options_map);
    if (load_error != Error::Ok) {
      executorch::jni_helper::throwExecutorchException(
          static_cast<uint32_t>(load_error),
          "Failed to load Module with backend options");
    }
  }

 public:
  facebook::jni::local_ref<facebook::jni::JArrayClass<JEValue>> execute(
      facebook::jni::alias_ref<jstring> methodName,
      facebook::jni::alias_ref<
          facebook::jni::JArrayClass<JEValue::javaobject>::javaobject>
          jinputs) {
    return execute_method(methodName->toStdString(), jinputs);
  }

  jint load_method(facebook::jni::alias_ref<jstring> methodName) {
    return static_cast<jint>(module_->load_method(methodName->toStdString()));
  }

  facebook::jni::local_ref<facebook::jni::JArrayClass<JEValue>> execute_method(
      std::string method,
      facebook::jni::alias_ref<
          facebook::jni::JArrayClass<JEValue::javaobject>::javaobject>
          jinputs) {
    // If no inputs is given, it will run with sample inputs (ones)
    if (jinputs->size() == 0) {
      auto result = module_->load_method(method);
      if (result != Error::Ok) {
        // Format hex string
        std::stringstream ss;
        ss << "Cannot get method names [Native Error: 0x" << std::hex
           << std::uppercase << static_cast<uint32_t>(result) << "]";

        jni_helper::throwExecutorchException(
            static_cast<uint32_t>(result), ss.str());
        return {};
      }
      auto&& underlying_method = module_->methods_[method].method;
      auto&& buf = prepare_input_tensors(*underlying_method);
      result = underlying_method->execute();
      if (result != Error::Ok) {
        jni_helper::throwExecutorchException(
            static_cast<uint32_t>(result),
            "Execution failed for method: " + method);
        return {};
      }
      facebook::jni::local_ref<facebook::jni::JArrayClass<JEValue>> jresult =
          facebook::jni::JArrayClass<JEValue>::newArray(
              underlying_method->outputs_size());

      for (int i = 0; i < underlying_method->outputs_size(); i++) {
        auto jevalue =
            JEValue::newJEValueFromEValue(underlying_method->get_output(i));
        jresult->setElement(i, *jevalue);
      }
      return jresult;
    }

    std::vector<EValue> evalues;
    std::vector<TensorPtr> tensors;

    static const auto typeCodeField =
        JEValue::javaClassStatic()->getField<jint>("mTypeCode");

    for (int i = 0; i < jinputs->size(); i++) {
      auto jevalue = jinputs->getElement(i);
      const auto typeCode = jevalue->getFieldValue(typeCodeField);
      if (typeCode == JEValue::kTypeCodeTensor) {
        tensors.emplace_back(JEValue::JEValueToTensorImpl(jevalue));
        evalues.emplace_back(tensors.back());
      } else if (typeCode == JEValue::kTypeCodeInt) {
        static const auto toIntMethod =
            JEValue::javaClassStatic()->getMethod<jlong()>("toInt");
        evalues.emplace_back(static_cast<int64_t>(toIntMethod(jevalue)));
      } else if (typeCode == JEValue::kTypeCodeDouble) {
        static const auto toDoubleMethod =
            JEValue::javaClassStatic()->getMethod<jdouble()>("toDouble");
        evalues.emplace_back(static_cast<double>(toDoubleMethod(jevalue)));
      } else if (typeCode == JEValue::kTypeCodeBool) {
        static const auto toBoolMethod =
            JEValue::javaClassStatic()->getMethod<jboolean()>("toBool");
        evalues.emplace_back(static_cast<bool>(toBoolMethod(jevalue)));
      } else {
        std::stringstream ss;
        ss << "Unsupported input EValue type code: " << typeCode;
        jni_helper::throwExecutorchException(
            static_cast<uint32_t>(Error::InvalidArgument), ss.str());
        return {};
      }
    }

#if defined(ET_USE_THREADPOOL) && \
    defined(EXECUTORCH_HAS_THREADPOOL_USE_N_THREADS_GUARD)
    ::executorch::extension::threadpool::UseNThreadsThreadPoolGuard
        thread_pool_guard(num_threads_);
#endif

#ifdef EXECUTORCH_ANDROID_PROFILING
    auto start = std::chrono::high_resolution_clock::now();
    auto result = module_->execute(method, evalues);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
            .count();
    ET_LOG(Debug, "Execution time: %lld ms.", duration);

#else
    auto result = module_->execute(method, evalues);

#endif

    if (!result.ok()) {
      jni_helper::throwExecutorchException(
          static_cast<uint32_t>(result.error()),
          "Execution failed for method: " + method);
      return {};
    }

    facebook::jni::local_ref<facebook::jni::JArrayClass<JEValue>> jresult =
        facebook::jni::JArrayClass<JEValue>::newArray(result.get().size());

    for (int i = 0; i < result.get().size(); i++) {
      auto jevalue = JEValue::newJEValueFromEValue(result.get()[i]);
      jresult->setElement(i, *jevalue);
    }
    return jresult;
  }

  facebook::jni::local_ref<facebook::jni::JArrayClass<jstring>>
  readLogBuffer() {
    return readLogBufferUtil();
  }

  static facebook::jni::local_ref<facebook::jni::JArrayClass<jstring>>
  readLogBufferStatic(facebook::jni::alias_ref<jclass>) {
    return readLogBufferUtil();
  }

  static facebook::jni::local_ref<facebook::jni::JArrayClass<jstring>>
  readLogBufferUtil() {
#ifdef __ANDROID__

    facebook::jni::local_ref<facebook::jni::JArrayClass<jstring>> ret;

    access_log_buffer([&](std::vector<log_entry>& buffer) {
      const auto size = buffer.size();
      ret = facebook::jni::JArrayClass<jstring>::newArray(size);
      for (auto i = 0u; i < size; i++) {
        const auto& entry = buffer[i];
        // Format the log entry as "[TIMESTAMP FUNCTION FILE:LINE] LEVEL
        // MESSAGE".
        std::stringstream ss;
        ss << "[" << entry.timestamp << " " << entry.function << " "
           << entry.filename << ":" << entry.line << "] "
           << static_cast<char>(entry.level) << " " << entry.message;

        facebook::jni::local_ref<facebook::jni::JString> jstr_message =
            facebook::jni::make_jstring(ss.str().c_str());
        (*ret)[i] = jstr_message;
      }
    });

    return ret;
#else
    return facebook::jni::JArrayClass<jstring>::newArray(0);
#endif
  }

  jboolean etdump() {
    return etdump_to_path("/data/local/tmp/result.etdump");
  }

  jboolean etdumpTo(facebook::jni::alias_ref<jstring> outputPath) {
    if (!outputPath) {
      ET_LOG(Error, "etdumpTo called with null outputPath");
      return false;
    }
    return etdump_to_path(outputPath->toStdString().c_str());
  }

  facebook::jni::local_ref<facebook::jni::JArrayClass<jstring>> getMethods() {
    const auto& names_result = module_->method_names();
    if (!names_result.ok()) {
      // Format hex string
      std::stringstream ss;
      ss << "Cannot get load module [Native Error: 0x" << std::hex
         << std::uppercase << static_cast<uint32_t>(names_result.error())
         << "]";

      jni_helper::throwExecutorchException(
          static_cast<uint32_t>(names_result.error()), ss.str());
      return {};
    }
    const auto& methods = names_result.get();
    facebook::jni::local_ref<facebook::jni::JArrayClass<jstring>> ret =
        facebook::jni::JArrayClass<jstring>::newArray(methods.size());
    int i = 0;
    for (auto s : methods) {
      facebook::jni::local_ref<facebook::jni::JString> method_name =
          facebook::jni::make_jstring(s.c_str());
      (*ret)[i] = method_name;
      i++;
    }
    return ret;
  }

  facebook::jni::local_ref<facebook::jni::JArrayClass<jstring>> getUsedBackends(
      facebook::jni::alias_ref<jstring> methodName) {
    auto method_name = methodName->toStdString();
    auto methodMetaResult = module_->method_meta(method_name);
    if (!methodMetaResult.ok()) {
      std::stringstream ss;
      ss << "Cannot get method meta for '" << method_name
         << "' [Native Error: 0x" << std::hex << std::uppercase
         << static_cast<uint32_t>(methodMetaResult.error()) << "]";
      jni_helper::throwExecutorchException(
          static_cast<uint32_t>(methodMetaResult.error()), ss.str());
      return {};
    }
    auto methodMeta = methodMetaResult.get();
    std::unordered_set<std::string> backends;
    for (auto i = 0; i < methodMeta.num_backends(); i++) {
      auto backend_name_result = methodMeta.get_backend_name(i);
      if (backend_name_result.ok()) {
        backends.insert(backend_name_result.get());
      }
    }

    facebook::jni::local_ref<facebook::jni::JArrayClass<jstring>> ret =
        facebook::jni::JArrayClass<jstring>::newArray(backends.size());
    int i = 0;
    for (auto s : backends) {
      facebook::jni::local_ref<facebook::jni::JString> backend_name =
          facebook::jni::make_jstring(s.c_str());
      (*ret)[i] = backend_name;
      i++;
    }
    return ret;
  }

  static void registerNatives() {
    registerHybrid({
        makeNativeMethod("initHybrid", ExecuTorchJni::initHybrid),
        makeNativeMethod(
            "initHybridWithOptions", ExecuTorchJni::initHybridWithOptions),
        makeNativeMethod(
            "initHybridWithTypedOptions",
            ExecuTorchJni::initHybridWithTypedOptions),
        makeNativeMethod("executeNative", ExecuTorchJni::execute),
        makeNativeMethod("loadMethodNative", ExecuTorchJni::load_method),
        makeNativeMethod("readLogBufferNative", ExecuTorchJni::readLogBuffer),
        makeNativeMethod(
            "readLogBufferStaticNative", ExecuTorchJni::readLogBufferStatic),
        makeNativeMethod("etdumpNative", ExecuTorchJni::etdump),
        makeNativeMethod("etdumpToNative", ExecuTorchJni::etdumpTo),
        makeNativeMethod("getMethodsNative", ExecuTorchJni::getMethods),
        makeNativeMethod("getUsedBackends", ExecuTorchJni::getUsedBackends),
    });
  }

 private:
  jboolean etdump_to_path(const char* path) {
#ifdef EXECUTORCH_ANDROID_PROFILING
    auto* tracer = module_->event_tracer();
    if (!tracer) {
      ET_LOG(Error, "ETDump not available: no event tracer attached");
      return false;
    }
    auto* etdumpgen = static_cast<executorch::etdump::ETDumpGen*>(tracer);
    auto etdump_data = etdumpgen->get_etdump_data();

    if (etdump_data.buf != nullptr && etdump_data.size > 0) {
      int etdump_file = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (etdump_file == -1) {
        ET_LOG(Error, "Cannot create %s error: %d", path, errno);
        free(etdump_data.buf);
        return false;
      }
      ssize_t bytes_written =
          write(etdump_file, (uint8_t*)etdump_data.buf, etdump_data.size);
      if (bytes_written == -1) {
        ET_LOG(Error, "Cannot write %s error: %d", path, errno);
        close(etdump_file);
        free(etdump_data.buf);
        return false;
      } else {
        ET_LOG(Info, "ETDump written %zd bytes to %s.", bytes_written, path);
      }
      close(etdump_file);
      free(etdump_data.buf);
      return true;
    } else {
      ET_LOG(Error, "No ETDump data available!");
    }
#else
    (void)path;
#endif
    return false;
  }
};
} // namespace executorch::extension

#ifdef EXECUTORCH_BUILD_LLAMA_JNI
extern void register_natives_for_llm();
#else
// No op if we don't build LLM
void register_natives_for_llm() {}
#endif
extern void register_natives_for_runtime();

#ifdef EXECUTORCH_BUILD_EXTENSION_TRAINING
extern void register_natives_for_training();
#else
// No op if we don't build training JNI
void register_natives_for_training() {}
#endif

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  return facebook::jni::initialize(vm, [] {
    executorch::extension::ExecuTorchJni::registerNatives();
    register_natives_for_llm();
    register_natives_for_runtime();
    register_natives_for_training();
  });
}
