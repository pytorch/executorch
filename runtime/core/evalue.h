/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/result.h>
#include <executorch/runtime/core/tag.h>
#include <executorch/runtime/platform/assert.h>

namespace executorch {
namespace ET_RUNTIME_NAMESPACE {

struct EValue;

template <typename T>
class BoxedEvalueList;

namespace internal {

// Returns the read-only value-table pointers backing a BoxedEvalueList without
// materializing unwrapped elements. For BoxedEvalueList<std::optional<Tensor>>,
// individual entries may be nullptr (the serialized form of None, index -1);
// for BoxedEvalueList<Tensor>, every entry must be non-null.
template <typename T>
executorch::aten::ArrayRef<const EValue*> boxed_evalue_list_elements(
    const BoxedEvalueList<T>& list);

// Tensor gets proper reference treatment because its expensive to copy in aten
// mode, all other types are just copied.
template <typename T>
struct evalue_to_const_ref_overload_return {
  using type = T;
};

template <>
struct evalue_to_const_ref_overload_return<executorch::aten::Tensor> {
  using type = const executorch::aten::Tensor&;
};

template <typename T>
struct evalue_to_ref_overload_return {
  using type = T;
};

template <>
struct evalue_to_ref_overload_return<executorch::aten::Tensor> {
  using type = executorch::aten::Tensor&;
};

} // namespace internal

/*
 * Helper class used to correlate EValues in the executor table, with the
 * unwrapped list of the proper type. Because values in the runtime's values
 * table can change during execution, we cannot statically allocate list of
 * objects at deserialization. Imagine the serialized list says index 0 in the
 * value table is element 2 in the list, but during execution the value in
 * element 2 changes (in the case of tensor this means the TensorImpl* stored in
 * the tensor changes). To solve this instead they must be created dynamically
 * whenever they are used.
 */
template <typename T>
class BoxedEvalueList {
 public:
  BoxedEvalueList() = default;
  /*
   * Wrapped_vals is a list of pointers into the values table of the runtime
   * whose destinations correlate with the elements of the list, unwrapped_vals
   * is a container of the same size whose serves as memory to construct the
   * unwrapped vals.
   */
  BoxedEvalueList(EValue** wrapped_vals, T* unwrapped_vals, int size)
      : wrapped_vals_(checkWrappedVals(wrapped_vals, size), size),
        unwrapped_vals_(checkUnwrappedVals(unwrapped_vals)) {}

  /*
   * Constructs and returns the list of T specified by the EValue pointers
   */
  executorch::aten::ArrayRef<T> get() const;

  /**
   * Result-returning counterpart of get(). Validates each wrapped EValue's
   * tag before materializing; returns Error::InvalidType if any element's
   * tag does not match T and Error::InvalidState if any element pointer is
   * null. Use this when materializing lists from untrusted .pte data so that
   * a malformed program cannot force a process abort inside to<T>() /
   * ET_CHECK.
   */
  Result<executorch::aten::ArrayRef<T>> tryGet() const;

  /**
   * Destroys the unwrapped elements without re-dereferencing wrapped_vals_.
   * This is safe to call during EValue destruction because it does not
   * dereference wrapped_vals_, which may point to EValues mutated by
   * MoveCall instructions.
   */
  void destroy_elements() {
    for (typename executorch::aten::ArrayRef<T>::size_type i = 0;
         i < wrapped_vals_.size();
         i++) {
      unwrapped_vals_[i].~T();
    }
  }

 private:
  template <typename U>
  friend executorch::aten::ArrayRef<const EValue*>
  internal::boxed_evalue_list_elements(const BoxedEvalueList<U>& list);

  static EValue** checkWrappedVals(EValue** wrapped_vals, int size) {
    ET_CHECK_MSG(wrapped_vals != nullptr, "wrapped_vals cannot be null");
    ET_CHECK_MSG(size >= 0, "size cannot be negative");
    return wrapped_vals;
  }

  static T* checkUnwrappedVals(T* unwrapped_vals) {
    ET_CHECK_MSG(unwrapped_vals != nullptr, "unwrapped_vals cannot be null");
    return unwrapped_vals;
  }

  // Source of truth for the list
  executorch::aten::ArrayRef<EValue*> wrapped_vals_;
  // Same size as wrapped_vals
  mutable T* unwrapped_vals_;
};

template <>
executorch::aten::ArrayRef<std::optional<executorch::aten::Tensor>>
BoxedEvalueList<std::optional<executorch::aten::Tensor>>::get() const;

template <>
Result<executorch::aten::ArrayRef<std::optional<executorch::aten::Tensor>>>
BoxedEvalueList<std::optional<executorch::aten::Tensor>>::tryGet() const;

// Aggregate typing system similar to IValue only slimmed down with less
// functionality, no dependencies on atomic, and fewer supported types to better
// suit embedded systems (ie no intrusive ptr)
struct EValue {
  union Payload {
    // When in ATen mode at::Tensor is not trivially copyable, this nested union
    // lets us handle tensor as a special case while leaving the rest of the
    // fields in a simple state instead of requiring a switch on tag everywhere.
    union TriviallyCopyablePayload {
      TriviallyCopyablePayload() : as_int(0) {}
      // Scalar supported through these 3 types
      int64_t as_int;
      double as_double;
      bool as_bool;

      executorch::aten::ArrayRef<char>* as_string_ptr;
      executorch::aten::ArrayRef<double>* as_double_list_ptr;
      executorch::aten::ArrayRef<bool>* as_bool_list_ptr;
      BoxedEvalueList<int64_t>* as_int_list_ptr;
      BoxedEvalueList<executorch::aten::Tensor>* as_tensor_list_ptr;
      BoxedEvalueList<std::optional<executorch::aten::Tensor>>*
          as_list_optional_tensor_ptr;
    } copyable_union;

    // Since a Tensor just holds a TensorImpl*, there's no value to use Tensor*
    // here.
    executorch::aten::Tensor as_tensor;

    Payload() {}
    ~Payload() {}
  };

  // Data storage and type tag
  Payload payload;
  Tag tag;

  // Basic ctors and assignments
  EValue(const EValue& rhs) : EValue(rhs.payload, rhs.tag) {}

  EValue(EValue&& rhs) noexcept : tag(rhs.tag) {
    moveFrom(std::move(rhs));
  }

  EValue& operator=(EValue&& rhs) & noexcept {
    if (&rhs == this) {
      return *this;
    }

    destroy();
    moveFrom(std::move(rhs));
    return *this;
  }

  EValue& operator=(EValue const& rhs) & {
    // Define copy assignment through copy ctor and move assignment
    *this = EValue(rhs);
    return *this;
  }

  ~EValue() {
    destroy();
  }

  /****** None Type ******/
  EValue() : tag(Tag::None) {
    payload.copyable_union.as_int = 0;
  }

  bool isNone() const {
    return tag == Tag::None;
  }

  /****** Int Type ******/
  /*implicit*/ EValue(int64_t i) : tag(Tag::Int) {
    payload.copyable_union.as_int = i;
  }

  bool isInt() const {
    return tag == Tag::Int;
  }

  int64_t toInt() const {
    ET_CHECK_MSG(isInt(), "EValue is not an int.");
    return payload.copyable_union.as_int;
  }

  Result<int64_t> tryToInt() const {
    if (!isInt()) {
      return Error::InvalidType;
    }
    return payload.copyable_union.as_int;
  }

  /****** Double Type ******/
  /*implicit*/ EValue(double d) : tag(Tag::Double) {
    payload.copyable_union.as_double = d;
  }

  bool isDouble() const {
    return tag == Tag::Double;
  }

  double toDouble() const {
    ET_CHECK_MSG(isDouble(), "EValue is not a Double.");
    return payload.copyable_union.as_double;
  }

  Result<double> tryToDouble() const {
    if (!isDouble()) {
      return Error::InvalidType;
    }
    return payload.copyable_union.as_double;
  }

  /****** Bool Type ******/
  /*implicit*/ EValue(bool b) : tag(Tag::Bool) {
    payload.copyable_union.as_bool = b;
  }

  bool isBool() const {
    return tag == Tag::Bool;
  }

  bool toBool() const {
    ET_CHECK_MSG(isBool(), "EValue is not a Bool.");
    return payload.copyable_union.as_bool;
  }

  Result<bool> tryToBool() const {
    if (!isBool()) {
      return Error::InvalidType;
    }
    return payload.copyable_union.as_bool;
  }

  /****** Scalar Type ******/
  /// Construct an EValue using the implicit value of a Scalar.
  /*implicit*/ EValue(executorch::aten::Scalar s) {
    if (s.isIntegral(false)) {
      tag = Tag::Int;
      payload.copyable_union.as_int = s.to<int64_t>();
    } else if (s.isFloatingPoint()) {
      tag = Tag::Double;
      payload.copyable_union.as_double = s.to<double>();
    } else if (s.isBoolean()) {
      tag = Tag::Bool;
      payload.copyable_union.as_bool = s.to<bool>();
    } else {
      ET_CHECK_MSG(false, "Scalar passed to EValue is not initialized.");
    }
  }

  bool isScalar() const {
    return tag == Tag::Int || tag == Tag::Double || tag == Tag::Bool;
  }

  executorch::aten::Scalar toScalar() const {
    // Convert from implicit value to Scalar using implicit constructors.

    if (isDouble()) {
      return toDouble();
    } else if (isInt()) {
      return toInt();
    } else if (isBool()) {
      return toBool();
    } else {
      ET_CHECK_MSG(false, "EValue is not a Scalar.");
    }
  }

  Result<executorch::aten::Scalar> tryToScalar() const {
    if (isDouble()) {
      return executorch::aten::Scalar(payload.copyable_union.as_double);
    }
    if (isInt()) {
      return executorch::aten::Scalar(payload.copyable_union.as_int);
    }
    if (isBool()) {
      return executorch::aten::Scalar(payload.copyable_union.as_bool);
    }
    return Error::InvalidType;
  }

  /****** Tensor Type ******/
  /*implicit*/ EValue(executorch::aten::Tensor t) : tag(Tag::Tensor) {
    // When built in aten mode, at::Tensor has a non trivial constructor
    // destructor, so regular assignment to a union field is UB. Instead we must
    // go through placement new (which causes a refcount bump).
    new (&payload.as_tensor) executorch::aten::Tensor(t);
  }

  // Template constructor that allows construction from types that can be
  // dereferenced to produce a type that EValue can be implicitly constructed
  // from.
  template <
      typename T,
      typename = typename std::enable_if<std::is_convertible<
          decltype(*std::forward<T>(std::declval<T>())), // declval to simulate
                                                         // forwarding
          EValue>::value>::type>
  /*implicit*/ EValue(T&& value) {
    ET_CHECK_MSG(value != nullptr, "Pointer is null.");
    // Note that this ctor does not initialize this->tag directly; it is set by
    // moving in the new value.
    moveFrom(*std::forward<T>(value));
  }

  // Delete constructor for raw pointers to ensure they cannot be used.
  template <typename T>
  explicit EValue(T* value) = delete;

  bool isTensor() const {
    return tag == Tag::Tensor;
  }

  executorch::aten::Tensor toTensor() && {
    ET_CHECK_MSG(isTensor(), "EValue is not a Tensor.");
    auto res = std::move(payload.as_tensor);
    clearToNone();
    return res;
  }

  executorch::aten::Tensor& toTensor() & {
    ET_CHECK_MSG(isTensor(), "EValue is not a Tensor.");
    return payload.as_tensor;
  }

  const executorch::aten::Tensor& toTensor() const& {
    ET_CHECK_MSG(isTensor(), "EValue is not a Tensor.");
    return payload.as_tensor;
  }

  // Returns a copy of the Tensor handle (one intrusive_ptr refcount bump in
  // ATen mode; free in lean mode). Unlike toTensor()'s const& / & overloads,
  // tryToTensor() cannot return a reference — Result<T> wraps by value.
  Result<executorch::aten::Tensor> tryToTensor() const {
    if (!isTensor()) {
      return Error::InvalidType;
    }
    return payload.as_tensor;
  }

  /****** String Type ******/
  /*implicit*/ EValue(executorch::aten::ArrayRef<char>* s) : tag(Tag::String) {
    ET_CHECK_MSG(s != nullptr, "ArrayRef<char> pointer cannot be null");
    payload.copyable_union.as_string_ptr = s;
  }

  bool isString() const {
    return tag == Tag::String;
  }

  std::string_view toString() const {
    ET_CHECK_MSG(isString(), "EValue is not a String.");
    ET_CHECK_MSG(
        payload.copyable_union.as_string_ptr != nullptr,
        "EValue string pointer is null.");
    return std::string_view(
        payload.copyable_union.as_string_ptr->data(),
        payload.copyable_union.as_string_ptr->size());
  }

  Result<std::string_view> tryToString() const {
    if (!isString()) {
      return Error::InvalidType;
    }
    if (payload.copyable_union.as_string_ptr == nullptr) {
      return Error::InvalidState;
    }
    return std::string_view(
        payload.copyable_union.as_string_ptr->data(),
        payload.copyable_union.as_string_ptr->size());
  }

  /****** Int List Type ******/
  /*implicit*/ EValue(BoxedEvalueList<int64_t>* i) : tag(Tag::ListInt) {
    ET_CHECK_MSG(
        i != nullptr, "BoxedEvalueList<int64_t> pointer cannot be null");
    payload.copyable_union.as_int_list_ptr = i;
  }

  bool isIntList() const {
    return tag == Tag::ListInt;
  }

  executorch::aten::ArrayRef<int64_t> toIntList() const {
    ET_CHECK_MSG(isIntList(), "EValue is not an Int List.");
    ET_CHECK_MSG(
        payload.copyable_union.as_int_list_ptr != nullptr,
        "EValue int list pointer is null.");
    return (payload.copyable_union.as_int_list_ptr)->get();
  }

  Result<executorch::aten::ArrayRef<int64_t>> tryToIntList() const {
    if (!isIntList()) {
      return Error::InvalidType;
    }
    if (payload.copyable_union.as_int_list_ptr == nullptr) {
      return Error::InvalidState;
    }
    return (payload.copyable_union.as_int_list_ptr)->tryGet();
  }

  /****** Bool List Type ******/
  /*implicit*/ EValue(executorch::aten::ArrayRef<bool>* b)
      : tag(Tag::ListBool) {
    ET_CHECK_MSG(b != nullptr, "ArrayRef<bool> pointer cannot be null");
    payload.copyable_union.as_bool_list_ptr = b;
  }

  bool isBoolList() const {
    return tag == Tag::ListBool;
  }

  executorch::aten::ArrayRef<bool> toBoolList() const {
    ET_CHECK_MSG(isBoolList(), "EValue is not a Bool List.");
    ET_CHECK_MSG(
        payload.copyable_union.as_bool_list_ptr != nullptr,
        "EValue bool list pointer is null.");
    return *(payload.copyable_union.as_bool_list_ptr);
  }

  Result<executorch::aten::ArrayRef<bool>> tryToBoolList() const {
    if (!isBoolList()) {
      return Error::InvalidType;
    }
    if (payload.copyable_union.as_bool_list_ptr == nullptr) {
      return Error::InvalidState;
    }
    return *(payload.copyable_union.as_bool_list_ptr);
  }

  /****** Double List Type ******/
  /*implicit*/ EValue(executorch::aten::ArrayRef<double>* d)
      : tag(Tag::ListDouble) {
    ET_CHECK_MSG(d != nullptr, "ArrayRef<double> pointer cannot be null");
    payload.copyable_union.as_double_list_ptr = d;
  }

  bool isDoubleList() const {
    return tag == Tag::ListDouble;
  }

  executorch::aten::ArrayRef<double> toDoubleList() const {
    ET_CHECK_MSG(isDoubleList(), "EValue is not a Double List.");
    ET_CHECK_MSG(
        payload.copyable_union.as_double_list_ptr != nullptr,
        "EValue double list pointer is null.");
    return *(payload.copyable_union.as_double_list_ptr);
  }

  Result<executorch::aten::ArrayRef<double>> tryToDoubleList() const {
    if (!isDoubleList()) {
      return Error::InvalidType;
    }
    if (payload.copyable_union.as_double_list_ptr == nullptr) {
      return Error::InvalidState;
    }
    return *(payload.copyable_union.as_double_list_ptr);
  }

  /****** Tensor List Type ******/
  /*implicit*/ EValue(BoxedEvalueList<executorch::aten::Tensor>* t)
      : tag(Tag::ListTensor) {
    ET_CHECK_MSG(
        t != nullptr, "BoxedEvalueList<Tensor> pointer cannot be null");
    payload.copyable_union.as_tensor_list_ptr = t;
  }

  bool isTensorList() const {
    return tag == Tag::ListTensor;
  }

  executorch::aten::ArrayRef<executorch::aten::Tensor> toTensorList() const {
    ET_CHECK_MSG(isTensorList(), "EValue is not a Tensor List.");
    ET_CHECK_MSG(
        payload.copyable_union.as_tensor_list_ptr != nullptr,
        "EValue tensor list pointer is null.");
    return payload.copyable_union.as_tensor_list_ptr->get();
  }

  Result<executorch::aten::ArrayRef<executorch::aten::Tensor>> tryToTensorList()
      const {
    if (!isTensorList()) {
      return Error::InvalidType;
    }
    if (payload.copyable_union.as_tensor_list_ptr == nullptr) {
      return Error::InvalidState;
    }
    return payload.copyable_union.as_tensor_list_ptr->tryGet();
  }

  /****** List Optional Tensor Type ******/
  /*implicit*/ EValue(
      BoxedEvalueList<std::optional<executorch::aten::Tensor>>* t)
      : tag(Tag::ListOptionalTensor) {
    ET_CHECK_MSG(
        t != nullptr,
        "BoxedEvalueList<optional<Tensor>> pointer cannot be null");
    payload.copyable_union.as_list_optional_tensor_ptr = t;
  }

  bool isListOptionalTensor() const {
    return tag == Tag::ListOptionalTensor;
  }

  executorch::aten::ArrayRef<std::optional<executorch::aten::Tensor>>
  toListOptionalTensor() const {
    ET_CHECK_MSG(
        isListOptionalTensor(), "EValue is not a List Optional Tensor.");
    ET_CHECK_MSG(
        payload.copyable_union.as_list_optional_tensor_ptr != nullptr,
        "EValue list optional tensor pointer is null.");
    return payload.copyable_union.as_list_optional_tensor_ptr->get();
  }

  Result<executorch::aten::ArrayRef<std::optional<executorch::aten::Tensor>>>
  tryToListOptionalTensor() const {
    if (!isListOptionalTensor()) {
      return Error::InvalidType;
    }
    if (payload.copyable_union.as_list_optional_tensor_ptr == nullptr) {
      return Error::InvalidState;
    }
    return payload.copyable_union.as_list_optional_tensor_ptr->tryGet();
  }

  /****** ScalarType Type ******/
  executorch::aten::ScalarType toScalarType() const {
    ET_CHECK_MSG(isInt(), "EValue is not a ScalarType.");
    return static_cast<executorch::aten::ScalarType>(
        payload.copyable_union.as_int);
  }

  Result<executorch::aten::ScalarType> tryToScalarType() const {
    if (!isInt()) {
      return Error::InvalidType;
    }
    return static_cast<executorch::aten::ScalarType>(
        payload.copyable_union.as_int);
  }

  /****** MemoryFormat Type ******/
  executorch::aten::MemoryFormat toMemoryFormat() const {
    ET_CHECK_MSG(isInt(), "EValue is not a MemoryFormat.");
    return static_cast<executorch::aten::MemoryFormat>(
        payload.copyable_union.as_int);
  }

  Result<executorch::aten::MemoryFormat> tryToMemoryFormat() const {
    if (!isInt()) {
      return Error::InvalidType;
    }
    return static_cast<executorch::aten::MemoryFormat>(
        payload.copyable_union.as_int);
  }

  /****** Layout Type ******/
  executorch::aten::Layout toLayout() const {
    ET_CHECK_MSG(isInt(), "EValue is not a Layout.");
    return static_cast<executorch::aten::Layout>(payload.copyable_union.as_int);
  }

  Result<executorch::aten::Layout> tryToLayout() const {
    if (!isInt()) {
      return Error::InvalidType;
    }
    return static_cast<executorch::aten::Layout>(payload.copyable_union.as_int);
  }

  /****** Device Type ******/
  executorch::aten::Device toDevice() const {
    ET_CHECK_MSG(isInt(), "EValue is not a Device.");
    return executorch::aten::Device(
        static_cast<executorch::aten::DeviceType>(
            payload.copyable_union.as_int),
        -1);
  }

  Result<executorch::aten::Device> tryToDevice() const {
    if (!isInt()) {
      return Error::InvalidType;
    }
    return executorch::aten::Device(
        static_cast<executorch::aten::DeviceType>(
            payload.copyable_union.as_int),
        -1);
  }

  template <typename T>
  T to() &&;
  template <typename T>
  typename internal::evalue_to_const_ref_overload_return<T>::type to() const&;
  template <typename T>
  typename internal::evalue_to_ref_overload_return<T>::type to() &;

  /**
   * Result-returning equivalent of `to<T>()`. Tag mismatch returns
   * `Error::InvalidType`; a null list/string payload returns
   * `Error::InvalidState`. Specializations are defined below via
   * `EVALUE_DEFINE_TRY_TO`.
   */
  template <typename T>
  Result<T> tryTo() const;

  /**
   * Converts the EValue to an optional object that can represent both T and
   * an uninitialized state.
   */
  template <typename T>
  inline std::optional<T> toOptional() const {
    if (this->isNone()) {
      return executorch::aten::nullopt;
    }
    return this->to<T>();
  }

  /**
   * Result-returning equivalent of `toOptional<T>()`. None maps to an empty
   * optional; any other tag that doesn't match T propagates `tryTo<T>()`'s
   * error (`Error::InvalidType`).
   */
  template <typename T>
  inline Result<std::optional<T>> tryToOptional() const {
    if (this->isNone()) {
      return std::optional<T>(std::nullopt);
    }
    auto r = this->tryTo<T>();
    if (!r.ok()) {
      return r.error();
    }
    return std::optional<T>(std::move(r.get()));
  }

 private:
  // Pre cond: the payload value has had its destructor called
  void clearToNone() noexcept {
    payload.copyable_union.as_int = 0;
    tag = Tag::None;
  }

  // Shared move logic
  void moveFrom(EValue&& rhs) noexcept {
    if (rhs.isTensor()) {
      new (&payload.as_tensor)
          executorch::aten::Tensor(std::move(rhs.payload.as_tensor));
      rhs.payload.as_tensor.~Tensor();
    } else {
      payload.copyable_union = rhs.payload.copyable_union;
    }
    tag = rhs.tag;
    rhs.clearToNone();
  }

  // Destructs stored tensor if there is one
  void destroy() {
    // Necessary for ATen tensor to refcount decrement the intrusive_ptr to
    // tensorimpl that got a refcount increment when we placed it in the evalue,
    // no-op if executorch tensor #ifdef could have a
    // minor performance bump for a code maintainability hit
    if (isTensor()) {
      payload.as_tensor.~Tensor();
    } else if (
        isTensorList() &&
        payload.copyable_union.as_tensor_list_ptr != nullptr) {
      payload.copyable_union.as_tensor_list_ptr->destroy_elements();
    } else if (
        isListOptionalTensor() &&
        payload.copyable_union.as_list_optional_tensor_ptr != nullptr) {
      payload.copyable_union.as_list_optional_tensor_ptr->destroy_elements();
    }
  }

  EValue(const Payload& p, Tag t) : tag(t) {
    if (isTensor()) {
      new (&payload.as_tensor) executorch::aten::Tensor(p.as_tensor);
    } else {
      payload.copyable_union = p.copyable_union;
    }
  }
};

#define EVALUE_DEFINE_TO(T, method_name)                          \
  template <>                                                     \
  inline T EValue::to<T>()&& {                                    \
    return static_cast<T>(std::move(*this).method_name());        \
  }                                                               \
  template <>                                                     \
  inline ::executorch::ET_RUNTIME_NAMESPACE::internal::           \
      evalue_to_const_ref_overload_return<T>::type                \
      EValue::to<T>() const& {                                    \
    typedef ::executorch::ET_RUNTIME_NAMESPACE::internal::        \
        evalue_to_const_ref_overload_return<T>::type return_type; \
    return static_cast<return_type>(this->method_name());         \
  }                                                               \
  template <>                                                     \
  inline ::executorch::ET_RUNTIME_NAMESPACE::internal::           \
      evalue_to_ref_overload_return<T>::type                      \
      EValue::to<T>()& {                                          \
    typedef ::executorch::ET_RUNTIME_NAMESPACE::internal::        \
        evalue_to_ref_overload_return<T>::type return_type;       \
    return static_cast<return_type>(this->method_name());         \
  }

EVALUE_DEFINE_TO(executorch::aten::Scalar, toScalar)
EVALUE_DEFINE_TO(int64_t, toInt)
EVALUE_DEFINE_TO(bool, toBool)
EVALUE_DEFINE_TO(double, toDouble)
EVALUE_DEFINE_TO(std::string_view, toString)
EVALUE_DEFINE_TO(executorch::aten::ScalarType, toScalarType)
EVALUE_DEFINE_TO(executorch::aten::MemoryFormat, toMemoryFormat)
EVALUE_DEFINE_TO(executorch::aten::Layout, toLayout)
EVALUE_DEFINE_TO(executorch::aten::Device, toDevice)
// Tensor and Optional Tensor
EVALUE_DEFINE_TO(
    std::optional<executorch::aten::Tensor>,
    toOptional<executorch::aten::Tensor>)
EVALUE_DEFINE_TO(executorch::aten::Tensor, toTensor)

// IntList and Optional IntList
EVALUE_DEFINE_TO(executorch::aten::ArrayRef<int64_t>, toIntList)
EVALUE_DEFINE_TO(
    std::optional<executorch::aten::ArrayRef<int64_t>>,
    toOptional<executorch::aten::ArrayRef<int64_t>>)

// DoubleList and Optional DoubleList
EVALUE_DEFINE_TO(executorch::aten::ArrayRef<double>, toDoubleList)
EVALUE_DEFINE_TO(
    std::optional<executorch::aten::ArrayRef<double>>,
    toOptional<executorch::aten::ArrayRef<double>>)

// BoolList and Optional BoolList
EVALUE_DEFINE_TO(executorch::aten::ArrayRef<bool>, toBoolList)
EVALUE_DEFINE_TO(
    std::optional<executorch::aten::ArrayRef<bool>>,
    toOptional<executorch::aten::ArrayRef<bool>>)

// TensorList and Optional TensorList
EVALUE_DEFINE_TO(
    executorch::aten::ArrayRef<executorch::aten::Tensor>,
    toTensorList)
EVALUE_DEFINE_TO(
    std::optional<executorch::aten::ArrayRef<executorch::aten::Tensor>>,
    toOptional<executorch::aten::ArrayRef<executorch::aten::Tensor>>)

// List of Optional Tensor
EVALUE_DEFINE_TO(
    executorch::aten::ArrayRef<std::optional<executorch::aten::Tensor>>,
    toListOptionalTensor)
#undef EVALUE_DEFINE_TO

#define EVALUE_DEFINE_TRY_TO(T, method_name)  \
  template <>                                 \
  inline Result<T> EValue::tryTo<T>() const { \
    return this->method_name();               \
  }

EVALUE_DEFINE_TRY_TO(executorch::aten::Scalar, tryToScalar)
EVALUE_DEFINE_TRY_TO(int64_t, tryToInt)
EVALUE_DEFINE_TRY_TO(bool, tryToBool)
EVALUE_DEFINE_TRY_TO(double, tryToDouble)
EVALUE_DEFINE_TRY_TO(std::string_view, tryToString)
EVALUE_DEFINE_TRY_TO(executorch::aten::ScalarType, tryToScalarType)
EVALUE_DEFINE_TRY_TO(executorch::aten::MemoryFormat, tryToMemoryFormat)
EVALUE_DEFINE_TRY_TO(executorch::aten::Layout, tryToLayout)
EVALUE_DEFINE_TRY_TO(executorch::aten::Device, tryToDevice)
// Tensor and Optional Tensor
EVALUE_DEFINE_TRY_TO(executorch::aten::Tensor, tryToTensor)
EVALUE_DEFINE_TRY_TO(
    std::optional<executorch::aten::Tensor>,
    tryToOptional<executorch::aten::Tensor>)

// IntList and Optional IntList
EVALUE_DEFINE_TRY_TO(executorch::aten::ArrayRef<int64_t>, tryToIntList)
EVALUE_DEFINE_TRY_TO(
    std::optional<executorch::aten::ArrayRef<int64_t>>,
    tryToOptional<executorch::aten::ArrayRef<int64_t>>)

// DoubleList and Optional DoubleList
EVALUE_DEFINE_TRY_TO(executorch::aten::ArrayRef<double>, tryToDoubleList)
EVALUE_DEFINE_TRY_TO(
    std::optional<executorch::aten::ArrayRef<double>>,
    tryToOptional<executorch::aten::ArrayRef<double>>)

// BoolList and Optional BoolList
EVALUE_DEFINE_TRY_TO(executorch::aten::ArrayRef<bool>, tryToBoolList)
EVALUE_DEFINE_TRY_TO(
    std::optional<executorch::aten::ArrayRef<bool>>,
    tryToOptional<executorch::aten::ArrayRef<bool>>)

// TensorList and Optional TensorList
EVALUE_DEFINE_TRY_TO(
    executorch::aten::ArrayRef<executorch::aten::Tensor>,
    tryToTensorList)
EVALUE_DEFINE_TRY_TO(
    std::optional<executorch::aten::ArrayRef<executorch::aten::Tensor>>,
    tryToOptional<executorch::aten::ArrayRef<executorch::aten::Tensor>>)

// List of Optional Tensor
EVALUE_DEFINE_TRY_TO(
    executorch::aten::ArrayRef<std::optional<executorch::aten::Tensor>>,
    tryToListOptionalTensor)
#undef EVALUE_DEFINE_TRY_TO

template <typename T>
executorch::aten::ArrayRef<T> BoxedEvalueList<T>::get() const {
  for (typename executorch::aten::ArrayRef<T>::size_type i = 0;
       i < wrapped_vals_.size();
       i++) {
    ET_CHECK(wrapped_vals_[i] != nullptr);
    unwrapped_vals_[i] = wrapped_vals_[i]->template to<T>();
  }
  return executorch::aten::ArrayRef<T>{unwrapped_vals_, wrapped_vals_.size()};
}

template <typename T>
Result<executorch::aten::ArrayRef<T>> BoxedEvalueList<T>::tryGet() const {
  for (typename executorch::aten::ArrayRef<T>::size_type i = 0;
       i < wrapped_vals_.size();
       i++) {
    if (wrapped_vals_[i] == nullptr) {
      return Error::InvalidState;
    }
    auto r = wrapped_vals_[i]->template tryTo<T>();
    if (!r.ok()) {
      return r.error();
    }
    unwrapped_vals_[i] = std::move(r.get());
  }
  return executorch::aten::ArrayRef<T>{unwrapped_vals_, wrapped_vals_.size()};
}

namespace internal {

template <typename T>
inline executorch::aten::ArrayRef<const EValue*> boxed_evalue_list_elements(
    const BoxedEvalueList<T>& list) {
  return executorch::aten::ArrayRef<const EValue*>(
      list.wrapped_vals_.data(), list.wrapped_vals_.size());
}

} // namespace internal

} // namespace ET_RUNTIME_NAMESPACE
} // namespace executorch

#ifdef USE_ATEN_LIB
namespace executorch {
namespace runtime {
// ATen-mode EValue lives in runtime::aten; keep the runtime:: spelling working.
using ::executorch::ET_RUNTIME_NAMESPACE::BoxedEvalueList;
using ::executorch::ET_RUNTIME_NAMESPACE::EValue;
} // namespace runtime
} // namespace executorch
#endif

namespace torch {
namespace executor {
// TODO(T197294990): Remove these deprecated aliases once all users have moved
// to the new `::executorch` namespaces.
using ::executorch::ET_RUNTIME_NAMESPACE::BoxedEvalueList;
using ::executorch::ET_RUNTIME_NAMESPACE::EValue;
} // namespace executor
} // namespace torch
