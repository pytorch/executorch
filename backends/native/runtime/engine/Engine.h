// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <executorch/backends/native/runtime/graph/ScalarType.h>

namespace ptn {

struct Method;
class Package;
class Program;

// Rows of one dtype that executables of an engine host write outputs into and
// read inputs from inside the engine, without copies through the caller.
// Mutable state shared by every executable bound to it: the caller serializes
// those executables, whatever their contexts, as if they shared one context,
// and an execute sees the writes of every execute run before it. Within one
// execute every input reads the rows as they were before it, and outputs
// write after all reads; outputs of one execute must write disjoint rows or
// columns, or the overlap holds unspecified values. Must not outlive the
// EngineHost that created it. Engine-specific; see
// EngineHost::create_rows_buffer.
class RowsBuffer {
 public:
  RowsBuffer(const RowsBuffer&) = delete;
  RowsBuffer& operator=(const RowsBuffer&) = delete;
  RowsBuffer(RowsBuffer&&) = delete;
  RowsBuffer& operator=(RowsBuffer&&) = delete;
  virtual ~RowsBuffer();

  // The engine host that created it. An engine binds only rows buffers its
  // own host created, which identifies their type in builds without RTTI.
  const void* host() const {
    return host_;
  }

 protected:
  explicit RowsBuffer(const void* host) : host_(host) {}

 private:
  const void* host_;
};

// Thrown by EngineExecutable::execute when the device lacks memory to start
// the call. Nothing ran and no state moved, so the same call may succeed once
// memory is freed.
class ResourceExhausted : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Rows `first_row` to `first_row + rows` of a RowsBuffer, where `rows` is a
// non-negative count.
struct RowRange {
  int64_t first_row = 0;
  int64_t rows = 0;
};

// A backend-compiled region of a Method. Full delegation produces one per
// Method; partitioning may produce several. Not thread-safe or re-entrant.
// Executables from the same context may alias mutable state and must be
// serialized; executables from different contexts may run concurrently,
// unless bound to the same caller-owned state, such as a KV cache option or a
// RowsBuffer.
class EngineExecutable {
 protected:
  EngineExecutable() = default;

 public:
  EngineExecutable(const EngineExecutable&) = delete;
  EngineExecutable& operator=(const EngineExecutable&) = delete;
  EngineExecutable(EngineExecutable&&) = delete;
  EngineExecutable& operator=(EngineExecutable&&) = delete;
  virtual ~EngineExecutable();

  // Counts, dtypes, and current shapes of user inputs and outputs in graph
  // order. Dynamic inputs start at their allocation upper bounds. A dynamic
  // output's shape describes the result after execute().
  virtual size_t num_inputs() const = 0;
  virtual size_t num_outputs() const = 0;
  virtual std::vector<int64_t> input_sizes(size_t i) const = 0;
  virtual std::vector<int64_t> output_sizes(size_t i) const = 0;
  virtual ScalarType input_dtype(size_t i) const = 0;
  virtual ScalarType output_dtype(size_t i) const = 0;

  // Change a dynamic input's logical shape within its serialized bounds.
  // Finish all resizes before calling set_input() for any input. The C++
  // Session does this for its callers. The Module adapter uses upper bounds.
  // The default throws, for engines that run only at the upper-bound shape.
  virtual void resize_input(size_t i, const std::vector<int64_t>& sizes);

  // Copy `numel` elements from host `data` into input i, converting from
  // `src_dtype` to the input's dtype when they differ. `numel` must equal the
  // input's element count; `data` may be null only when `numel` is zero.
  virtual void
  set_input(size_t i, const void* data, size_t numel, ScalarType src_dtype) = 0;

  // Run the compiled Method. Blocks until every output is readable, so a
  // get_output right after it needs no further synchronization.
  virtual void execute() = 0;

  // Copy output i back into host `data`, converting to `dst_dtype` from the
  // output's dtype when they differ. `data` may be null only when `numel` is
  // zero. Only meaningful after an execute().
  virtual void
  get_output(size_t i, void* data, size_t numel, ScalarType dst_dtype) = 0;

  // Each later execute writes output i, as rows of its last dimension, into
  // `buffer` from row `first_row` and column `first_column` instead of
  // returning it through get_output, so outputs may fill one buffer's rows
  // side by side; a null buffer restores get_output. An execute writes the
  // columns the output computes from `first_column`: one computing fewer than
  // its declared width leaves the rest of the rows unchanged, and one
  // computing more throws std::runtime_error. The call itself throws
  // std::invalid_argument for a buffer of another host or not of Float rows,
  // a first row outside the buffer, or a first column from which the output's
  // rows do not fit. While output i is bound, get_output(i) throws
  // std::logic_error, and an execute that would write past the buffer's last
  // row throws std::out_of_range. The default throws std::runtime_error, for
  // engines without rows buffers: copy through get_output instead.
  virtual void write_output_rows(
      size_t i,
      std::shared_ptr<RowsBuffer> buffer,
      int64_t first_row,
      int64_t first_column);

  // Each later execute reads input i, at its current shape, from `ranges` of
  // `buffer` in order, whose rows add up to the input's, until set_input or
  // another call; a null buffer unbinds. Rows are those of the last
  // dimension. The call itself throws std::invalid_argument for a buffer of
  // another host, not of Float rows or of another width than the input's
  // rows, an input that is not Float, and no ranges or one with a negative
  // first row or row count or outside the buffer. An execute throws
  // std::invalid_argument once the input is resized to another width,
  // std::out_of_range when the ranges pass the buffer's end or their rows do
  // not add up to the input's, and std::logic_error when a null buffer
  // unbound the input and no set_input has given it values since. The default
  // throws std::runtime_error: copy through set_input instead.
  virtual void read_input_rows(
      size_t i,
      std::shared_ptr<const RowsBuffer> buffer,
      std::vector<RowRange> ranges);
};

// Edits applied to a private copy of a Method before it compiles, naming SSA
// values of its top-level graph.
struct MethodRewrite {
  // Values returned as extra user outputs, after the method's own and in this
  // order, with every row. A tap of one of the method's own outputs returns
  // it again.
  std::vector<std::string> taps;
};

// The SSA names of an executable's inputs and user outputs, in the order its
// set_input and get_output index them.
struct PreparedSignature {
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
};

// What prepare() returns: the rewritten Method's executable and the names its
// inputs and outputs are indexed by.
struct PreparedExecutable {
  std::unique_ptr<EngineExecutable> executable;
  PreparedSignature signature;
};

// Immutable constants one context lends to other contexts of its host, by
// data key. Holding it, or a context using one of them, keeps their device
// storage alive, whichever context goes first; an engine may keep more of the
// source's storage alive with them, such as the buffer they were loaded into.
// Engine-specific; see EngineContext::export_constants.
class SharedConstants {
 public:
  SharedConstants(const SharedConstants&) = delete;
  SharedConstants& operator=(const SharedConstants&) = delete;
  SharedConstants(SharedConstants&&) = delete;
  SharedConstants& operator=(SharedConstants&&) = delete;
  virtual ~SharedConstants();

  // The engine host that lent them. An engine reads only constants its own
  // host lent, which identifies their type in builds without RTTI.
  const void* host() const {
    return host_;
  }

 protected:
  explicit SharedConstants(const void* host) : host_(host) {}

 private:
  const void* host_;
};

// A constant of the new context, `local_key`, that may use the storage
// `source_key` names in a SharedConstants instead of loading its own copy.
// An `imported` one is a bound import (Package::import_source) of that very
// constant of the source context's package, so the engine proves it identical
// from metadata alone and refuses it if it is not such an import.
struct ShareCandidate {
  std::string local_key;
  std::string source_key;
  bool imported = false;
};

enum class SharePolicy {
  // Share each candidate the engine proves identical, in content, metadata
  // and how it loads; load the others from the context's own package.
  kIfIdentical,
  // Share every candidate, or throw std::invalid_argument: when the context
  // is created, or from the compile whose method would load one another way.
  kRequired,
};

struct SharedConstantCandidates {
  std::shared_ptr<const SharedConstants> source;
  std::vector<ShareCandidate> keys;
  SharePolicy policy = SharePolicy::kIfIdentical;
};

// Engine-owned state for one loaded Program. Matching non-empty DataBinding
// keys share storage within a context; contexts never share mutable buffers
// of their own, only caller-owned state bound into them (a KV cache option, a
// RowsBuffer).
//
// Owns its Program and Package and must outlive its executables. Compilation
// and execution through one context are not thread-safe.
class EngineContext {
 protected:
  EngineContext(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package);

  const Program& program() const;
  const Package& package() const;

  // Implement the backend-specific lowering for `method`. Return a non-null
  // executable or throw; returning null violates the interface contract.
  virtual std::unique_ptr<EngineExecutable> compile_method(
      const Method& method) = 0;

 public:
  EngineContext(const EngineContext&) = delete;
  EngineContext& operator=(const EngineContext&) = delete;
  EngineContext(EngineContext&&) = delete;
  EngineContext& operator=(EngineContext&&) = delete;
  virtual ~EngineContext();

  // Compile the named Method and prepack its constants. Returns non-null or
  // throws std::runtime_error for an absent, invalid, or unsupported method,
  // and std::invalid_argument for a method that would load another way a
  // constant this context must share (SharePolicy::kRequired).
  // A method is unsupported if the engine cannot honor all of its semantics,
  // including remaining assert ops, mutation writeback, and the dim_order of
  // graph inputs and user outputs; engines reject rather than approximate.
  std::unique_ptr<EngineExecutable> compile(const std::string& method_name);

  // Compile a private copy of the named Method with `rewrite` applied, which
  // the context keeps until it is destroyed; the Method, and what compile()
  // returns for it, stay unchanged. Throws std::invalid_argument for a rewrite
  // the method cannot take, and otherwise as compile().
  PreparedExecutable prepare(
      const std::string& method_name,
      const MethodRewrite& rewrite);

  // Lend the device storage of these immutable constants, which an executable
  // of this context has loaded, to other contexts of the same host, as loaded:
  // no copy, no conversion. Throws std::invalid_argument for a key that no
  // live executable of this context holds as a constant. The default throws
  // std::runtime_error, for engines that cannot share storage in place.
  virtual std::shared_ptr<const SharedConstants> export_constants(
      const std::vector<std::string>& data_keys) const;

  // The local keys of the constants this context's executables have used
  // another context's storage for, since the context was created. The default
  // shares none.
  virtual std::vector<std::string> shared_constant_keys() const;

 private:
  std::unique_ptr<EngineExecutable> compile_checked(const Method& method);

  std::shared_ptr<const Program> program_;
  std::shared_ptr<const Package> package_;
  std::vector<std::unique_ptr<const Method>> prepared_;
};

// Named resource bindings for one context, such as the registry key of an
// off-graph KV cache the caller installed.
using EngineContextOptions = std::map<std::string, std::string>;

struct EngineExecutionPolicy {
  // Zero inherits the engine's context-local CPU thread policy.
  int cpu_threads = 0;
  // Require F32 key/value inputs to off-graph attention. This neither changes
  // storage nor selects an accumulation precision. False inherits the default.
  bool f32_attention_kv_for_testing = false;
};

// Process-wide backend and device resources shared by its contexts. Must
// outlive every context, executable and rows buffer it creates.
// Callers serialize create_context(); distinct contexts may execute
// concurrently, unless bound to the same caller-owned state, so process-wide
// resources must support that concurrency.
class EngineHost {
 protected:
  EngineHost() = default;

 public:
  EngineHost(const EngineHost&) = delete;
  EngineHost& operator=(const EngineHost&) = delete;
  EngineHost(EngineHost&&) = delete;
  EngineHost& operator=(EngineHost&&) = delete;
  virtual ~EngineHost();

  // Diagnostic backend and device names; neither controls dispatch.
  virtual const std::string& name() const = 0;
  virtual const std::string& device_name() const = 0;

  // Storage dtype for an off-graph KV cache when its caller requests auto.
  // The cache builder still validates that it can store the chosen dtype.
  virtual ScalarType default_kv_dtype() const {
    return ScalarType::Float;
  }

  // Create an isolated state domain, sharing ownership of `program` and
  // `package`. Returns non-null or throws on invalid or unsupported resources.
  virtual std::unique_ptr<EngineContext> create_context(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package) = 0;

  // create_context with `options`. Throws std::invalid_argument on an option
  // the engine does not recognize; the default recognizes none. An option may
  // bind caller-owned state, such as a KV cache, into the context. Contexts
  // bound to the same state are not isolated from each other: the caller must
  // serialize their executables as if they shared one context.
  virtual std::unique_ptr<EngineContext> create_context_with_options(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      const EngineContextOptions& options);

  // Nonmutating preflight for callers that have not allocated their cache yet.
  // nullopt means no off-graph cache. Throws invalid_argument for malformed
  // requests and runtime_error for requests the engine cannot honor.
  virtual void validate_execution_policy(
      const EngineExecutionPolicy& policy,
      std::optional<ScalarType> offgraph_kv_dtype) const;

  // Bind resources and set the execution policy for this context only. An
  // engine must validate against the actual bound resources, not assume the
  // caller ran preflight. The default only accepts the inherited policy.
  virtual std::unique_ptr<EngineContext> create_context_with_policy(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      const EngineContextOptions& bindings,
      const EngineExecutionPolicy& policy);

  // `rows` rows of `row_elements` elements of `dtype` for the executables of
  // this host's contexts to write and read in place. Float only: another
  // `dtype` throws std::invalid_argument. The default throws
  // std::runtime_error, for engines without rows buffers.
  virtual std::shared_ptr<RowsBuffer>
  create_rows_buffer(ScalarType dtype, int64_t rows, int64_t row_elements);

  // Copy `rows` of `from` into `to` from row `first_row`, in the memory that
  // holds them, and return once it is done. Both come from this host's
  // create_rows_buffer, with one dtype and row width; rows of one buffer must
  // not overlap. The caller serializes it with the executables bound to
  // either buffer. Throws std::invalid_argument for overlapping rows of one
  // buffer, buffers of another width or host, and std::out_of_range for rows
  // past either buffer's end. The default throws std::runtime_error, for
  // engines without rows buffers.
  virtual void copy_rows(
      const RowsBuffer& from,
      RowRange rows,
      RowsBuffer& to,
      int64_t first_row);

  // create_context_with_options whose executables use the source's storage
  // for each candidate the engine proves identical to what loading it would
  // give, before loading anything, and load the rest; never copies. Under
  // SharePolicy::kRequired, a candidate it cannot share throws
  // std::invalid_argument, here or from a later compile (see SharePolicy).
  // The default shares nothing.
  virtual std::unique_ptr<EngineContext> create_context_sharing_constants(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      const EngineContextOptions& options,
      SharedConstantCandidates candidates);

  // create_context_sharing_constants under `policy`, which the engine
  // validates against the resources `options` bind, as
  // create_context_with_policy does. The default only accepts the inherited
  // policy.
  virtual std::unique_ptr<EngineContext>
  create_context_sharing_constants_with_policy(
      std::shared_ptr<const Program> program,
      std::shared_ptr<const Package> package,
      const EngineContextOptions& options,
      SharedConstantCandidates candidates,
      const EngineExecutionPolicy& policy);
};

} // namespace ptn
