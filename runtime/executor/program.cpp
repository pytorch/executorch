/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * Copyright 2026 Arm Limited and/or its affiliates.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/runtime/executor/program.h>

#include <cinttypes>
#include <cstddef>
#include <cstdint>

#include <c10/util/safe_numerics.h>
#include <executorch/runtime/core/event_tracer_hooks.h>
#include <executorch/runtime/executor/memory_manager.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program_validation.h>
#include <executorch/runtime/platform/profiler.h>
#include <executorch/schema/extended_header.h>
#include <executorch/schema/program_generated.h>

/*
 * Program verification can increase code size by ~30k. Targets that need to
 * save this space can avoid building it by passing
 * -DET_ENABLE_PROGRAM_VERIFICATION=0 on the compile line.
 */
#ifndef ET_ENABLE_PROGRAM_VERIFICATION
#define ET_ENABLE_PROGRAM_VERIFICATION 1
#endif

/*
 * The constant_buffer path is deprecated from ExecuTorch 0.7. Disable it by
 * passing -DET_ENABLE_DEPRECATED_CONSTANT_BUFFER=0.
 */
#ifndef ET_ENABLE_DEPRECATED_CONSTANT_BUFFER
#define ET_ENABLE_DEPRECATED_CONSTANT_BUFFER 1
#endif

namespace executorch {
namespace ET_RUNTIME_NAMESPACE {
namespace {

/**
 * Program data must be aligned to this value to properly parse it. Must be a
 * power of 2. Note that max_align_t is the alignment that malloc() and new
 * guarantee.
 */
constexpr size_t kMinimumAlignment = alignof(std::max_align_t);

bool IsAligned(const void* data) {
  uintptr_t addr = reinterpret_cast<uintptr_t>(data);
  return addr % kMinimumAlignment == 0;
}

Result<executorch_flatbuffer::ExecutionPlan*> get_execution_plan(
    const executorch_flatbuffer::Program* program,
    const char* method_name) {
  auto execution_plans = program->execution_plan();
  ET_CHECK_OR_RETURN_ERROR(
      execution_plans != nullptr,
      InvalidProgram,
      "Program has no execution plans");
  for (size_t i = 0; i < execution_plans->size(); i++) {
    auto plan = execution_plans->GetMutableObject(i);
    if (plan != nullptr && plan->name() != nullptr &&
        std::strcmp(plan->name()->c_str(), method_name) == 0) {
      return plan;
    }
  }
  ET_LOG(Error, "No method named '%s' in program", method_name);
  return Error::InvalidArgument;
}

} // namespace

/* static */ Result<Program> Program::load(
    DataLoader* loader,
    Program::Verification verification) {
  EXECUTORCH_SCOPE_PROF("Program::load");

  // See if the program size is in the header.
  size_t program_size = 0;
  size_t segment_base_offset = 0;
  size_t segment_data_size = 0;
  {
    EXECUTORCH_SCOPE_PROF("Program::check_header");
    Result<FreeableBuffer> header = loader->load(
        /*offset=*/0,
        ExtendedHeader::kNumHeadBytes,
        DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
    // Asked after the first read, since some loaders learn their size on it.
    // A loader that cannot report its size still loads a program whose header
    // does not need it.
    const Result<size_t> data_size = loader->size();
    if (!header.ok()) {
      if (data_size.ok() && data_size.get() < ExtendedHeader::kNumHeadBytes) {
        ET_LOG(
            Error,
            "Program data is %zu bytes, shorter than the %zu bytes read for its header",
            data_size.get(),
            ExtendedHeader::kNumHeadBytes);
        return Error::InvalidProgram;
      }
      return header.error();
    }
    Result<ExtendedHeader> eh =
        ExtendedHeader::Parse(header->data(), header->size());
    if (eh.ok()) {
      // Compared before program_size narrows it on 32-bit platforms.
      ET_CHECK_OR_RETURN_ERROR(
          !data_size.ok() || eh->program_size <= data_size.get(),
          InvalidProgram,
          "Program size %" PRIu64
          " from the header is larger than the %zu bytes of data",
          eh->program_size,
          data_size.get());
#if SIZE_MAX < UINT64_MAX
      // Narrowed to size_t below. Only program_size is compared with the data
      // size above, and only when the loader reports it.
      ET_CHECK_OR_RETURN_ERROR(
          eh->program_size <= SIZE_MAX && eh->segment_base_offset <= SIZE_MAX &&
              eh->segment_data_size <= SIZE_MAX,
          InvalidProgram,
          "Header program_size %" PRIu64 ", segment_base_offset %" PRIu64
          " or segment_data_size %" PRIu64 " does not fit in size_t",
          eh->program_size,
          eh->segment_base_offset,
          eh->segment_data_size);
#endif
      // The header has the program size.
      program_size = eh->program_size;
      segment_base_offset = eh->segment_base_offset;
      segment_data_size = eh->segment_data_size;

      // Headers written before segment_data_size existed read it as 0, so the
      // end of the segments is only checked when it is set. Without segments,
      // the program size check above covers the data when the loader reports
      // its size.
      if (segment_base_offset != 0 && segment_data_size > 0) {
        ET_CHECK_OR_RETURN_ERROR(
            segment_base_offset <= SIZE_MAX - segment_data_size,
            InvalidProgram,
            "segment_base_offset %zu + segment_data_size %zu overflows",
            segment_base_offset,
            segment_data_size);
        size_t expected = segment_base_offset + segment_data_size;
        if (!data_size.ok()) {
          ET_LOG(
              Error,
              "Checking the end of the segments needs the data size, which the loader cannot report");
          return data_size.error();
        }
        size_t actual = data_size.get();
        ET_CHECK_OR_RETURN_ERROR(
            expected <= actual,
            InvalidProgram,
            "File size is too small. Expected file size from extended header is %zu, actual file size from data loader is %zu",
            expected,
            actual);
      }
    } else if (eh.error() == Error::NotFound) {
      // No header; the program consumes the whole file, and there are no
      // segments.
      if (!data_size.ok()) {
        ET_LOG(
            Error,
            "A program without a header needs the data size, which the loader cannot report");
        return data_size.error();
      }
      program_size = data_size.get();
    } else {
      ET_LOG(Error, "Extended header may be corrupt");
      return eh.error();
    }
  }

  // Load the flatbuffer data as a segment.
  uint32_t prof_tok = EXECUTORCH_BEGIN_PROF("Program::load_data");
  Result<FreeableBuffer> program_data = loader->load(
      /*offset=*/0,
      program_size,
      DataLoader::SegmentInfo(DataLoader::SegmentInfo::Type::Program));
  if (!program_data.ok()) {
    return program_data.error();
  }
  EXECUTORCH_END_PROF(prof_tok);

  // The flatbuffer data must start at an aligned address to ensure internal
  // alignment of flatbuffer fields.
  ET_CHECK_OR_RETURN_ERROR(
      IsAligned(program_data->data()),
      InvalidArgument,
      "Program data 0x%p must be aligned to %zu",
      program_data->data(),
      kMinimumAlignment);

  // Minimum size: root offset + file identifier (i.e., the flatbuffer header
  // before the extended header begins).
  constexpr size_t kMinBufferSize = ExtendedHeader::kHeaderOffset;
  ET_CHECK_OR_RETURN_ERROR(
      program_data->size() >= kMinBufferSize,
      InvalidProgram,
      "Program data size %zu is too small (minimum %zu)",
      program_data->size(),
      kMinBufferSize);

  // Make sure the magic header matches the expected version.
  if (!executorch_flatbuffer::ProgramBufferHasIdentifier(
          program_data->data())) {
    ET_LOG(
        Error,
        "Program identifier '%.4s' != expected '%.4s'",
        flatbuffers::GetBufferIdentifier(program_data->data()),
        executorch_flatbuffer::ProgramIdentifier());
    return Error::InvalidProgram;
  }

  // Do verification based on the requested level.
  if (verification == Verification::InternalConsistency) {
#if ET_ENABLE_PROGRAM_VERIFICATION
    EXECUTORCH_SCOPE_PROF("Program::verify_internal_consistency");
    flatbuffers::Verifier verifier(
        reinterpret_cast<const uint8_t*>(program_data->data()),
        program_data->size());
    bool ok = executorch_flatbuffer::VerifyProgramBuffer(verifier);
    ET_CHECK_OR_RETURN_ERROR(
        ok,
        InvalidProgram,
        "Verification failed; data may be truncated or corrupt");
    const executorch_flatbuffer::Program* flatbuffer_program =
        executorch_flatbuffer::GetProgram(program_data->data());
    Error err = validate_program(flatbuffer_program);
    ET_CHECK_OR_RETURN_ERROR(
        err == Error::Ok,
        InvalidProgram,
        "Program validation failed: likely a corrupt file");
#else
    ET_LOG(
        Info,
        "InternalConsistency verification requested but not available; "
        "falling back to Minimal verification. "
        "Build with ET_ENABLE_PROGRAM_VERIFICATION=1 for full verification.");
#endif
  }

  if (verification == Verification::Minimal
#if !ET_ENABLE_PROGRAM_VERIFICATION
      || verification == Verification::InternalConsistency
#endif
  ) {
    // Verify that the root table offset is within bounds.
    // In InternalConsistency mode this is done by VerifyProgramBuffer above.
    uint32_t root_offset =
        flatbuffers::ReadScalar<flatbuffers::uoffset_t>(program_data->data());
    // The root table is at buf + root_offset. It must not point into the
    // header (offset + file identifier = 8 bytes) and must leave room for
    // at least a vtable offset (soffset_t) at its position.
    ET_CHECK_OR_RETURN_ERROR(
        root_offset >= kMinBufferSize &&
            root_offset <=
                program_data->size() - sizeof(flatbuffers::soffset_t),
        InvalidProgram,
        "Root table offset %" PRIu32 " is invalid for program size %zu",
        root_offset,
        program_data->size());
  }
  // Get the pointer to the root flatbuffer table.
  const executorch_flatbuffer::Program* flatbuffer_program =
      executorch_flatbuffer::GetProgram(program_data->data());

  // The file identifier above ("ET12") is bumped by convention only on a
  // backward-incompatible schema change, so it selects a schema family. The
  // version is the finer gate within that family: a file written by a newer
  // exporter is refused here instead of being misread field by field. Older
  // files stay loadable because the schema only grows by appending optional
  // fields.
  ET_CHECK_OR_RETURN_ERROR(
      flatbuffer_program->version() <= kMaxSupportedSchemaVersion,
      InvalidProgram,
      "Program schema version %" PRIu32
      " is newer than the highest this runtime supports (%" PRIu32
      "). Export the model with an older ExecuTorch, or update "
      "the runtime.",
      flatbuffer_program->version(),
      kMaxSupportedSchemaVersion);

  // Instantiate PteDataMap if named_data is present.
  const auto named_data = flatbuffer_program->named_data();
  std::optional<internal::PteDataMap> pte_data_map = std::nullopt;
  if (named_data != nullptr) {
    Result<internal::PteDataMap> pte_data_map_result =
        internal::PteDataMap::create(
            loader,
            segment_base_offset,
            named_data,
            flatbuffer_program->segments());
    if (!pte_data_map_result.ok()) {
      return pte_data_map_result.error();
    }
    pte_data_map.emplace(std::move(pte_data_map_result.get()));
  }

  // Constant data may live inside the flatbuffer data (constant_buffer) or in a
  // separate segment (constant_segment). It should not be in both.
  // Check constant_segment->offsets()->size() > 1, as the offsets list will
  // always contain a placeholder value 0 for non-const tensors. If this is the
  // only offset, the constant segment is empty and does not need to be loaded.
  const auto* constant_segment = flatbuffer_program->constant_segment();
  if (constant_segment != nullptr && constant_segment->offsets() != nullptr &&
      constant_segment->offsets()->size() > 0) {
    if (constant_segment->offsets()->size() == 1) {
      // No constants; the constant segment is empty and does not
      // need to be loaded.
      return Program(
          loader,
          segment_base_offset,
          std::move(program_data.get()),
          flatbuffer_program,
          /*constant_segment_data=*/FreeableBuffer{},
          std::move(pte_data_map));
    }
    // The constant data is inside a separate segment.
    const auto* constant_buffer = flatbuffer_program->constant_buffer();
    ET_CHECK_OR_RETURN_ERROR(
        constant_buffer == nullptr || constant_buffer->size() == 0,
        InvalidProgram,
        "constant_buffer contains %zu items, "
        "constant_segment.offsets contains %zu items. Only one should be used.",
        static_cast<size_t>(constant_buffer->size()),
        static_cast<size_t>(constant_segment->offsets()->size()));
    const auto* segments = flatbuffer_program->segments();
    ET_CHECK_OR_RETURN_ERROR(
        segments != nullptr, InvalidProgram, "No segments in program");

    // Load constant segment.
    // TODO(T171839323): Add test for segment_index > num available segments.
    ET_CHECK_OR_RETURN_ERROR(
        constant_segment->segment_index() < segments->size(),
        InvalidProgram,
        "Constant segment index %zu invalid for program segments range %zu",
        static_cast<size_t>(constant_segment->segment_index()),
        static_cast<size_t>(segments->size()));

    // flatbuffers::Vector<Offset<DataSegment>>::Get() computes
    // offset_location + ReadScalar<uoffset_t>(offset_location), so the element
    // pointer is non-null once `segments` is non-null and `segment_index` is in
    // bounds (matching Program::LoadSegment()).
    const executorch_flatbuffer::DataSegment* data_segment =
        segments->Get(constant_segment->segment_index());
    // Resolve the constant segment range with checked arithmetic (matching
    // LoadSegment()). A non-empty constant segment must live in a declared
    // segment region after the program flatbuffer rather than aliasing
    // program_data: loaders such as BufferDataLoader and MmapDataLoader hand
    // out views of the backing buffer/file.
    const uint64_t offset = data_segment->offset();
    const uint64_t size = data_segment->size();
    ET_CHECK_OR_RETURN_ERROR(
        offset <= SIZE_MAX - segment_base_offset,
        InvalidProgram,
        "segment_base_offset %zu + segment offset %" PRIu64 " overflows",
        segment_base_offset,
        offset);
    const size_t constant_segment_offset =
        segment_base_offset + static_cast<size_t>(offset);
    ET_CHECK_OR_RETURN_ERROR(
        size <= SIZE_MAX - constant_segment_offset &&
            (size == 0 ||
             (segment_base_offset != 0 &&
              constant_segment_offset >= program_size)),
        InvalidProgram,
        "Invalid constant segment at offset %zu with size %" PRIu64
        " (segment base %zu, program size %zu)",
        constant_segment_offset,
        size,
        segment_base_offset,
        program_size);
    Result<FreeableBuffer> constant_segment_data = loader->load(
        constant_segment_offset,
        static_cast<size_t>(size),
        DataLoader::SegmentInfo(
            DataLoader::SegmentInfo::Type::Constant,
            constant_segment->segment_index()));
    if (!constant_segment_data.ok()) {
      return constant_segment_data.error();
    }
    // The FreeableBuffer owns the data that flatbuffer_program points into.
    // Also keep a pointer to the loader so it can load more segments when
    // necessary.
    return Program(
        loader,
        segment_base_offset,
        std::move(program_data.get()),
        flatbuffer_program,
        std::move(constant_segment_data.get()),
        std::move(pte_data_map));
  } else {
    // The constant data is stored inside the flatbuffer, so this program does
    // not contain a separate segment for it.

    // NOTE: This branch is deprecated from ExecuTorch 0.7 onwards.
    // Please regenerate your PTE file to ensure newer ExecuTorch runtimes can
    // support it. ExecuTorch deprecation policy:
    // https://docs.pytorch.org/executorch/stable/api-life-cycle.html#deprecation-policy.
    // For support, contact the PyTorch Edge team or make an issue in:
    // https://github.com/pytorch/executorch/issues.
#if ET_ENABLE_DEPRECATED_CONSTANT_BUFFER
    ET_LOG(
        Error,
        "!!DEPRECATED!! This branch is deprecated from ExecuTorch 0.7; re-export this PTE file to ensure support on newer runtimes.");
    return Program(
        loader,
        segment_base_offset,
        std::move(program_data.get()),
        flatbuffer_program,
        /*constant_segment_data=*/FreeableBuffer{},
        std::move(pte_data_map));
#else
    ET_LOG(
        Error,
        "PTE file relies on the constant_buffer path, which is disabled in this"
        " build (ET_ENABLE_DEPRECATED_CONSTANT_BUFFER=0). Please re-export the PTE file.");
    return Error::InvalidProgram;
#endif
  }
}

size_t Program::num_methods() const {
  auto internal_program =
      static_cast<const executorch_flatbuffer::Program*>(internal_program_);
  const auto execution_plan = internal_program->execution_plan();
  if (execution_plan != nullptr) {
    return execution_plan->size();
  } else {
    return 0;
  }
}

Result<const char*> Program::get_method_name(size_t plan_index) const {
  if (plan_index >= this->num_methods()) {
    ET_LOG(
        Error,
        "Plan index %zu >= num methods %zu",
        plan_index,
        this->num_methods());
    return Error::InvalidArgument;
  }
  auto internal_program =
      static_cast<const executorch_flatbuffer::Program*>(internal_program_);
  // We know that the execution plan exists because num_methods() returned > 0.
  auto name = internal_program->execution_plan()->Get(plan_index)->name();
  if (name == nullptr) {
    ET_LOG(Error, "Execution plan %zu has null name", plan_index);
    return Error::InvalidProgram;
  }
  return name->c_str();
}

Result<Method> Program::load_method(
    const char* method_name,
    MemoryManager* memory_manager,
    EventTracer* event_tracer,
    const NamedDataMap* named_data_map,
    const LoadBackendOptionsMap* backend_options,
    Span<const Kernel> kernel_registry) const {
  EXECUTORCH_SCOPE_PROF("Program::load_method");
  internal::event_tracer_create_event_block(event_tracer, "Default");
  internal::EventTracerProfileMethodScope event_tracer_scope =
      internal::EventTracerProfileMethodScope(
          event_tracer, "Program::load_method");
  // If we can't create a MethodMeta for the Method, the Method is corrupt;
  // Method::method_meta() assumes success, so we must fail here.
  Result<MethodMeta> meta = method_meta(method_name);
  if (!meta.ok()) {
    return meta.error();
  }

  auto plan = get_execution_plan(internal_program_, method_name);
  if (!plan.ok()) {
    return plan.error();
  }
  return Method::load(
      plan.get(),
      this,
      memory_manager,
      event_tracer,
      named_data_map,
      backend_options,
      kernel_registry);
}

Result<MethodMeta> Program::method_meta(const char* method_name) const {
  auto plan = get_execution_plan(internal_program_, method_name);
  if (!plan.ok()) {
    return plan.error();
  }
  // Check any fields whose accessors don't return Result<> in case they're
  // missing or corrupt.
  ET_CHECK_OR_RETURN_ERROR(
      plan.get()->name() != nullptr, InvalidProgram, "Missing name field");
  ET_CHECK_OR_RETURN_ERROR(
      plan.get()->non_const_buffer_sizes() != nullptr,
      InvalidProgram,
      "Missing non_const_buffer_sizes field");
  ET_CHECK_OR_RETURN_ERROR(
      plan.get()->inputs() != nullptr, InvalidProgram, "Missing inputs field");
  ET_CHECK_OR_RETURN_ERROR(
      plan.get()->outputs() != nullptr,
      InvalidProgram,
      "Missing outputs field");
  return MethodMeta(plan.get());
}

Result<const void*> Program::get_constant_buffer_data(
    size_t buffer_index,
    size_t nbytes) const {
  auto internal_program =
      static_cast<const executorch_flatbuffer::Program*>(internal_program_);

  // Constant data is either in a separate segment (constant_segment_data) and
  // loaded during Program::load, or stored inside the flatbuffer data
  // (constant_buffer).
  //
  // Decide which one by what the program declares, not by whether the loaded
  // segment has a non-null pointer. A constant segment holding only
  // zero-length tensors is itself zero bytes, and loading it yields a null
  // pointer even though the program does use the segment path. Testing the
  // pointer sends those programs down the deprecated constant_buffer path,
  // which fails outright when it is compiled out.
  const auto* constant_segment = internal_program->constant_segment();
  const bool uses_constant_segment = constant_segment != nullptr &&
      constant_segment->offsets() != nullptr &&
      constant_segment->offsets()->size() > 0;

  if (uses_constant_segment) {
    size_t num_elems = constant_segment->offsets()->size();
    ET_CHECK_OR_RETURN_ERROR(
        buffer_index < num_elems,
        InvalidArgument,
        "Constant segment buffer index %zu invalid for program constant segment range %zu",
        buffer_index,
        num_elems);

    // All constant data is stored in one segment, with each tensor aligned to
    // @executorch_tensor_alignment. Tensor offsets are stored in the flatbuffer
    // data in Program.constant_segment.offsets.
    // The constant data at buffer_index is located at: base address of the
    // constant segment + offset for tensor at buffer_index.
    uint64_t offset = static_cast<uint64_t>(
        (*internal_program->constant_segment()->offsets())[buffer_index]);

    size_t size = constant_segment_data_.size();
    ET_CHECK_OR_RETURN_ERROR(
        offset <= size && nbytes <= size - offset,
        InvalidArgument,
        "Constant segment offset %" PRIu64
        " + size_bytes %zu invalid for program constant segment size %zu",
        offset,
        nbytes,
        size);

    // Offset is wrt the beginning of the constant segment. An empty segment
    // has a null base; the bounds check above has already established that
    // nbytes is 0 in that case, so there is nothing to point at.
    const auto* base =
        static_cast<const unsigned char*>(constant_segment_data_.data());
    if (base == nullptr) {
      return static_cast<const void*>(nullptr);
    }
    return static_cast<const void*>(base + offset);
  } else {
#if ET_ENABLE_DEPRECATED_CONSTANT_BUFFER
    // Otherwise, the constant data is stored inside Program.constant_buffer.
    const auto* constant_buffer_ptr = internal_program->constant_buffer();
    size_t num_elems =
        constant_buffer_ptr == nullptr ? 0 : constant_buffer_ptr->size();
    ET_CHECK_OR_RETURN_ERROR(
        buffer_index < num_elems,
        InvalidArgument,
        "Constant buffer index %zu invalid for program constant buffer range %zu",
        buffer_index,
        num_elems);

    const auto& constant_buffer = *constant_buffer_ptr;
    const auto* storage = constant_buffer[buffer_index]->storage();
    auto storage_size = storage == nullptr ? 0 : storage->size();
    // nbytes (requested from the program) should be less than storage_size
    // (size of the constant buffer from PTE), to prevent reading out of bounds.
    // in some cases storage size may be larger than nbytes because of padding;
    // executorch-tensor-alignment, or 16 by default.
    ET_CHECK_OR_RETURN_ERROR(
        nbytes <= storage_size,
        InvalidArgument,
        "Requested nbytes %zu exceeds constant buffer storage size %zu",
        nbytes,
        static_cast<size_t>(storage_size));

    return storage->data();
#else
    (void)buffer_index;
    (void)nbytes;
    ET_LOG(
        Error,
        "constant_buffer path is disabled (ET_ENABLE_DEPRECATED_CONSTANT_BUFFER=0). Please re-export the PTE file.");
    return Error::InvalidProgram;
#endif
  }
}

Result<const NamedDataMap*> Program::get_named_data_map() const {
  if (pte_data_map_.has_value()) {
    return &pte_data_map_.value();
  }
  return Error::NotFound;
}

Result<const char*> Program::get_output_flattening_encoding(
    const char* method_name) const {
  auto plan = get_execution_plan(internal_program_, method_name);
  if (!plan.ok()) {
    return plan.error();
  }
  auto* container_meta_type = plan.get()->container_meta_type();
  ET_CHECK_OR_RETURN_ERROR(
      container_meta_type != nullptr,
      InvalidProgram,
      "Missing container_meta_type in execution plan");
  auto* encoded_out_str = container_meta_type->encoded_out_str();
  ET_CHECK_OR_RETURN_ERROR(
      encoded_out_str != nullptr,
      InvalidProgram,
      "Missing encoded_out_str in container_meta_type");
  return encoded_out_str->c_str();
}

Error Program::get_backend_delegate_data(
    size_t index,
    const void** out_data,
    size_t* out_size) const {
  const auto* data_list =
      static_cast<const executorch_flatbuffer::Program*>(internal_program_)
          ->backend_delegate_data();
  ET_CHECK_OR_RETURN_ERROR(
      index < data_list->size(),
      NotFound,
      "index %zu >= list size %" PRIu32,
      index,
      data_list->size());
  auto data = data_list->Get(index)->data();
  *out_data = data->data();
  *out_size = data->size();
  return Error::Ok;
}

/* static */ Program::HeaderStatus Program::check_header(
    const void* data,
    size_t size) {
  if (size < kMinHeadBytes) {
    return HeaderStatus::ShortData;
  }
  if (executorch_flatbuffer::ProgramBufferHasIdentifier(data)) {
    // The data has the same file_identifier string as the schema.fbs file
    // that this runtime was built with.
    return HeaderStatus::CompatibleVersion;
  }
  const char* id = flatbuffers::GetBufferIdentifier(data);
  if (id[0] == 'E' && id[1] == 'T') {
    // It looks like an executorch file, but not the version we expect.
    return HeaderStatus::IncompatibleVersion;
  }
  return HeaderStatus::NotPresent;
}

Result<FreeableBuffer> Program::LoadSegment(
    const DataLoader::SegmentInfo& segment_info) const {
  EXECUTORCH_SCOPE_PROF("Program::LoadSegment");
  size_t index = segment_info.segment_index;
  if (loader_ == nullptr || segment_base_offset_ == 0) {
    ET_LOG(Error, "No segments in program: requested index %zu", index);
    return Error::NotFound;
  }
  ET_CHECK_OR_RETURN_ERROR(
      internal_program_->segments() != nullptr,
      InvalidProgram,
      "No segments in program: requested index %zu",
      index);
  size_t num_segments = internal_program_->segments()->size();
  if (index >= num_segments) {
    ET_LOG(
        Error, "Segment index %zu out of range (>= %zu)", index, num_segments);
    return Error::NotFound;
  }
  const executorch_flatbuffer::DataSegment* segment =
      internal_program_->segments()->Get(index);
  // Could fail if offset and size are out of bound for the data, or if this
  // is reading from a file and fails, or for many other reasons depending on
  // the implementation of the loader.
  uint64_t seg_offset = segment->offset();
  uint64_t absolute_offset = 0;
  ET_CHECK_OR_RETURN_ERROR(
      !c10::add_overflows<uint64_t>(
          segment_base_offset_, seg_offset, &absolute_offset) &&
          absolute_offset <= SIZE_MAX,
      InvalidProgram,
      "segment_base_offset %zu + segment offset %" PRIu64 " overflows",
      segment_base_offset_,
      seg_offset);
  return loader_->load(
      static_cast<size_t>(absolute_offset), segment->size(), segment_info);
}

Result<Program::MutableSubsegment> Program::locate_mutable_subsegment(
    size_t mutable_data_segments_index,
    size_t offset_index,
    size_t size) const {
  // Check that the program has segments.
  if (loader_ == nullptr || segment_base_offset_ == 0) {
    ET_LOG(Error, "No segments in program");
    return Error::NotFound;
  }

  // Check that the program has mutable data segments.
  if (internal_program_->mutable_data_segments() == nullptr) {
    ET_LOG(Error, "No mutable data segments in program");
    return Error::NotFound;
  }
  if (mutable_data_segments_index >=
      internal_program_->mutable_data_segments()->size()) {
    ET_LOG(
        Error,
        "mutable_data_segments_index %zu out of range >= %" PRIu64,
        mutable_data_segments_index,
        (uint64_t)internal_program_->mutable_data_segments()->size());
    return Error::NotFound;
  }

  // Grab the mutable data segment info.
  const auto& segment_offsets = internal_program_->mutable_data_segments()->Get(
      mutable_data_segments_index);

  // Check that the offset is valid.
  if (segment_offsets->offsets() == nullptr) {
    ET_LOG(Error, "No offsets in mutable data segment");
    return Error::NotFound;
  }
  if (offset_index >= segment_offsets->offsets()->size()) {
    ET_LOG(
        Error,
        "offset index %zu out of range >= %" PRIu64,
        offset_index,
        (uint64_t)segment_offsets->offsets()->size());
    return Error::NotFound;
  }

  // Grab the offset. Note: This offset is relative to the start of the segment,
  // so we will need to adjust when calling the loader.
  size_t offset = segment_offsets->offsets()->Get(offset_index);

  // Grab the segment index
  ET_CHECK_OR_RETURN_ERROR(
      internal_program_->segments() != nullptr,
      InvalidProgram,
      "No segments in program");
  size_t num_segments = internal_program_->segments()->size();
  if (segment_offsets->segment_index() >= num_segments) {
    ET_LOG(
        Error,
        "Segment index %zu out of range (>= %zu)",
        static_cast<size_t>(segment_offsets->segment_index()),
        num_segments);
    return Error::NotFound;
  }

  // Grab the segment
  auto segment =
      internal_program_->segments()->Get(segment_offsets->segment_index());

  // Check size (with overflow protection)
  size_t end_offset = 0;
  ET_CHECK_OR_RETURN_ERROR(
      !c10::add_overflows(offset, size, &end_offset),
      InvalidProgram,
      "offset %zu + size %zu overflows",
      offset,
      size);
  if (end_offset > segment->size()) {
    ET_LOG(
        Error,
        "offset %zu + size %zu out of range > %" PRIu64,
        offset,
        size,
        segment->size());
    return Error::InvalidArgument;
  }

  DataLoader::SegmentInfo info = DataLoader::SegmentInfo(
      DataLoader::SegmentInfo::Type::Mutable,
      segment_offsets->segment_index(),
      nullptr);

  // Load the data (with overflow protection on the addition chain)
  uint64_t seg_offset = segment->offset();
  uint64_t base_plus_seg_64 = 0;
  ET_CHECK_OR_RETURN_ERROR(
      !c10::add_overflows<uint64_t>(
          segment_base_offset_, seg_offset, &base_plus_seg_64) &&
          base_plus_seg_64 <= SIZE_MAX,
      InvalidProgram,
      "segment_base_offset %zu + segment offset %" PRIu64 " overflows",
      segment_base_offset_,
      seg_offset);
  size_t base_plus_seg = static_cast<size_t>(base_plus_seg_64);
  size_t total_offset = 0;
  ET_CHECK_OR_RETURN_ERROR(
      !c10::add_overflows(base_plus_seg, offset, &total_offset),
      InvalidProgram,
      "segment base+offset %zu + subsegment offset %zu overflows",
      base_plus_seg,
      offset);
  return MutableSubsegment{total_offset, info};
}

Error Program::load_mutable_subsegment_into(
    size_t mutable_data_segments_index,
    size_t offset_index,
    size_t size,
    void* buffer) const {
  EXECUTORCH_SCOPE_PROF("Program::load_subsegment_into");
  Result<MutableSubsegment> subsegment = locate_mutable_subsegment(
      mutable_data_segments_index, offset_index, size);
  if (!subsegment.ok()) {
    return subsegment.error();
  }
  return loader_->load_into(subsegment->offset, size, subsegment->info, buffer);
}

Result<FreeableBuffer> Program::load_mutable_subsegment(
    size_t mutable_data_segments_index,
    size_t offset_index,
    size_t size) const {
  EXECUTORCH_SCOPE_PROF("Program::load_mutable_subsegment");
  Result<MutableSubsegment> subsegment = locate_mutable_subsegment(
      mutable_data_segments_index, offset_index, size);
  if (!subsegment.ok()) {
    return subsegment.error();
  }
  return loader_->load(subsegment->offset, size, subsegment->info);
}

} // namespace ET_RUNTIME_NAMESPACE
} // namespace executorch
