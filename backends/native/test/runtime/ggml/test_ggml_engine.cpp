// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

// This suite tests the experimental KV cache API.
// @lint-ignore-every CLANGTIDY facebook-hte-Deprecated
// @lint-ignore-every CLANGTIDY clang-diagnostic-deprecated-declarations

#include <executorch/backends/native/runtime/engine/ggml/GgmlBackendReportJson.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngine.h>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <latch>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <executorch/backends/native/runtime/Program.h>
#include <executorch/backends/native/runtime/deserialize/OwnedBytes.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>
#include <executorch/backends/native/runtime/deserialize/ZipReader.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>
#include <executorch/backends/native/runtime/engine/Engine.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlCache.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlExecutor.h>
#include <executorch/backends/native/runtime/engine/ggml/GgmlTypes.h>
#include <executorch/backends/native/runtime/native_graph_generated.h>
#include <executorch/backends/native/test/runtime/TestProgram.h>
#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/cache/kv_codec.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/platform/runtime.h>
#include <flatbuffers/flatbuffers.h>
#include <ggml-backend.h>
#include <ggml.h>
#include <gtest/gtest.h>

#ifndef PTN_GGML_TEST_DEVICE_GPU
#include <executorch/backends/native/runtime/engine/ggml/GgmlEngineFlags.h>
#include <gflags/gflags.h>
#endif

namespace ptn {
namespace {

class RuntimeEnvironment final : public ::testing::Environment {
 public:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

[[maybe_unused]] auto* const runtime_environment =
    ::testing::AddGlobalTestEnvironment(new RuntimeEnvironment);

namespace fbs = ::native_backend;

using testing::BoolValue;
using testing::create_none_arg;
using testing::create_strings;
using testing::create_tensor_arg;
using testing::create_tensor_meta;
using testing::float_constants_header;
using testing::FloatConstant;
using testing::iota_floats;
using testing::kQ4KBlockBytes;
using testing::load_program;
using testing::make_float_constant_package;
using testing::make_package;
using testing::TestArg;
using testing::TestOptionalTensors;
using testing::TestProgram;

constexpr size_t kQ4_0BlockBytes = 18;
constexpr size_t kQ8_0BlockBytes = 34;

// The safetensors header of the affine linear program's constants.
constexpr const char* kQ4_0SafeTensorsHeader =
    R"({"weight_scale":{"dtype":"F16","shape":[1,8],"data_offsets":[0,16]},)"
    R"("weight":{"dtype":"U8","shape":[128],"data_offsets":[16,144]}})";

// A [1, 256] x [256] linear with gguf:q4_k weights, or with symmetric int4
// AffineGroup weights whose fp16 scales `weight_scale` cover groups of 32.
// `cache` is an unused mutable buffer.
std::vector<uint8_t> make_linear_program(
    const char* target = "torch.ops.aten.linear.default",
    bool with_cache = false,
    bool affine = false) {
  flatbuffers::FlatBufferBuilder builder;
  const auto quant = affine
      ? fbs::CreateQuantSpec(
            builder,
            fbs::QuantScheme::AffineGroup,
            fbs::CreateAffineGroupDirect(
                builder, "weight_scale", fbs::ScalarType::HALF, -8, 7, 32)
                .Union())
      : fbs::CreateQuantSpec(
            builder,
            fbs::QuantScheme::PackedQuant,
            fbs::CreatePackedQuantDirect(builder, "gguf:q4_k").Union());
  const auto input_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 256});
  const auto weight_meta =
      create_tensor_meta(builder, fbs::ScalarType::BYTE, {1, 256}, quant);
  const auto output_meta =
      create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 1});

  std::vector<flatbuffers::Offset<fbs::TensorValue>> values = {
      fbs::CreateTensorValueDirect(builder, "input", input_meta),
      fbs::CreateTensorValueDirect(builder, "weight", weight_meta),
      fbs::CreateTensorValueDirect(builder, "output", output_meta),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> linear_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "input", create_tensor_arg(builder, "input")),
      fbs::CreateNamedArgumentDirect(
          builder, "weight", create_tensor_arg(builder, "weight")),
      fbs::CreateNamedArgumentDirect(builder, "bias", create_none_arg(builder)),
  };
  const std::vector<flatbuffers::Offset<fbs::NamedArgument>> output_inputs = {
      fbs::CreateNamedArgumentDirect(
          builder, "", create_tensor_arg(builder, "output")),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> input_outputs = {
      fbs::CreateOutputDirect(builder, "input"),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> weight_outputs = {
      fbs::CreateOutputDirect(builder, "weight"),
  };
  const std::vector<flatbuffers::Offset<fbs::Output>> linear_outputs = {
      fbs::CreateOutputDirect(builder, "output"),
  };
  std::vector<flatbuffers::Offset<fbs::Node>> nodes = {
      fbs::CreateNodeDirect(
          builder,
          "input",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &input_outputs),
      fbs::CreateNodeDirect(
          builder,
          "weight",
          fbs::OpKind::PLACEHOLDER,
          "",
          nullptr,
          &weight_outputs),
      fbs::CreateNodeDirect(
          builder,
          "linear",
          fbs::OpKind::CALL_FUNCTION,
          target,
          &linear_inputs,
          &linear_outputs),
      fbs::CreateNodeDirect(
          builder, "output", fbs::OpKind::OUTPUT, "", &output_inputs),
  };
  std::vector<flatbuffers::Offset<fbs::MutableBufferSpec>> mutable_buffers;
  if (with_cache) {
    const std::vector<flatbuffers::Offset<fbs::Output>> cache_outputs = {
        fbs::CreateOutputDirect(builder, "cache"),
    };
    values.push_back(fbs::CreateTensorValueDirect(
        builder,
        "cache",
        create_tensor_meta(builder, fbs::ScalarType::FLOAT, {1, 256})));
    nodes.insert(
        nodes.begin(),
        fbs::CreateNodeDirect(
            builder,
            "cache",
            fbs::OpKind::PLACEHOLDER,
            "",
            nullptr,
            &cache_outputs));
    mutable_buffers.push_back(
        fbs::CreateMutableBufferSpecDirect(builder, "cache", "cache"));
  }
  std::vector<flatbuffers::Offset<fbs::NamedTensorRef>> bindings = {
      fbs::CreateNamedTensorRefDirect(
          builder, "weight", "weight", weight_meta, fbs::InputKind::PARAMETER),
  };
  if (affine) {
    const std::vector<flatbuffers::Offset<fbs::Output>> scale_outputs = {
        fbs::CreateOutputDirect(builder, "weight_scale"),
    };
    const auto scale_meta =
        create_tensor_meta(builder, fbs::ScalarType::HALF, {1, 8});
    values.push_back(
        fbs::CreateTensorValueDirect(builder, "weight_scale", scale_meta));
    nodes.insert(
        nodes.begin(),
        fbs::CreateNodeDirect(
            builder,
            "weight_scale",
            fbs::OpKind::PLACEHOLDER,
            "",
            nullptr,
            &scale_outputs));
    bindings.push_back(fbs::CreateNamedTensorRefDirect(
        builder,
        "weight_scale",
        "weight_scale",
        scale_meta,
        fbs::InputKind::PARAMETER));
  }
  const auto graph = fbs::CreateGraph(
      builder,
      builder.CreateVector(nodes),
      create_strings(builder, {"input"}),
      create_strings(builder, {"output"}),
      builder.CreateVector(values));
  const auto output_spec = fbs::CreateOutputSpecDirect(builder, "output");
  const auto method = fbs::CreateMethod(
      builder,
      builder.CreateString("forward"),
      graph,
      builder.CreateVector(bindings),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<fbs::OutputSpec>>{output_spec}),
      builder.CreateVector(mutable_buffers));
  const auto program = fbs::CreateProgram(
      builder,
      builder.CreateString("1.0"),
      builder.CreateVector(
          std::vector<flatbuffers::Offset<fbs::Method>>{method}));
  fbs::FinishProgramBuffer(builder, program);
  return {
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize()};
}

// For tests of quantized linears whose activation numerics aren't under test.
const GgmlEngineOptions kAllowActivationQuant{
    .dequantize_weight_only_for_testing = false};

std::unique_ptr<GgmlEngineContext> make_context(
    GgmlEngineHost& host,
    const std::vector<uint8_t>& program_bytes,
    const EngineContextOptions& options = {},
    const std::string& weight_key = "weight",
    const std::string& aliases = "") {
  return host.create_ggml_context(
      load_program(program_bytes),
      make_package(program_bytes, weight_key, aliases),
      options);
}

// old = cache * 1.0 (or a same-shape view_copy of cache if `view`), then rows
// [start_pos, start_pos + 1) of cache = value.
std::vector<uint8_t> make_cache_update_program(
    int64_t start_pos,
    bool view = false) {
  TestProgram program;
  program.input("value", fbs::ScalarType::FLOAT, {1, 1, 2, 4});
  program.buffer("cache", {1, 8, 2, 4});
  program.call(
      "old",
      view ? "torch.ops.aten.view_copy.default" : "torch.ops.aten.mul.Tensor",
      {{"self", std::string("cache")},
       {view ? "size" : "other",
        view ? TestArg(std::vector<int64_t>{1, 8, 2, 4}) : TestArg(1.0)}},
      fbs::ScalarType::FLOAT,
      {1, 8, 2, 4});
  program.call(
      "updated",
      "torch.ops.llama.update_cache.default",
      {{"value", std::string("value")},
       {"cache", std::string("cache")},
       {"start_pos", start_pos}},
      fbs::ScalarType::FLOAT,
      {1, 1, 2, 4});
  return program.finish("old");
}

// cppcheck-suppress syntaxError
TEST(GgmlEngineTest, ExecutesPackedQ4KLinear) {
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  auto context = make_context(*host, make_linear_program());
  auto executable = context->compile("forward");

  EXPECT_EQ(context->materialized_constant_bytes(), kQ4KBlockBytes);
  ASSERT_EQ(executable->num_inputs(), 1);
  ASSERT_EQ(executable->num_outputs(), 1);
  const std::vector<float> input(256, 1.0f);
  executable->set_input(0, input.data(), input.size(), ScalarType::Float);
  executable->execute();
  float output = 0.0f;
  executable->get_output(0, &output, 1, ScalarType::Float);
  EXPECT_NEAR(output, 128.0f * 1.0f + 128.0f * 2.0f, 1e-2f);
}

TEST(GgmlEngineTest, RepeatedExecutionsReadFreshInputs) {
  for (const size_t max_cached_graphs : {size_t{0}, size_t{1}}) {
    SCOPED_TRACE(max_cached_graphs);
    auto host = GgmlEngineHost::create(GgmlEngineOptions{
        .max_cached_graphs = max_cached_graphs,
        .dequantize_weight_only_for_testing = false});
    auto context = make_context(*host, make_linear_program());
    auto executable = context->compile("forward");
    for (const float value : {1.0f, 2.0f, -1.0f}) {
      const std::vector<float> input(256, value);
      executable->set_input(0, input.data(), input.size(), ScalarType::Float);
      executable->execute();
      float output = 0.0f;
      executable->get_output(0, &output, 1, ScalarType::Float);
      EXPECT_NEAR(output, 384.0f * value, 1e-2f);
    }
  }
}

TEST(GgmlEngineTest, ReplayRecoversAfterRejectedIndices) {
  TestProgram program;
  program.q4_k_weight("weight");
  program.input("ids", fbs::ScalarType::LONG, {1, 2});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("ids")}},
      fbs::ScalarType::FLOAT,
      {1, 2, 256});
  auto host = GgmlEngineHost::create(GgmlEngineOptions{.max_cached_graphs = 1});
  auto context = make_context(*host, program.finish("rows"));
  auto executable = context->compile("forward");
  const std::vector<int64_t> good = {0, 0};
  const std::vector<int64_t> bad = {0, 1};
  std::vector<float> rows(512);
  for (const auto* ids : {&good, &bad, &good}) {
    executable->set_input(0, ids->data(), 2, ScalarType::Long);
    if (ids == &bad) {
      EXPECT_THROW(executable->execute(), std::out_of_range);
      continue;
    }
    executable->execute();
    executable->get_output(0, rows.data(), rows.size(), ScalarType::Float);
    EXPECT_EQ(std::accumulate(rows.begin(), rows.end(), 0.0f), 768.0f);
  }
}

TEST(GgmlEngineTest, RejectsOutputReadsAfterInputChangesOrFailedExecute) {
  TestProgram program;
  program.q4_k_weight("weight");
  program.input("ids", fbs::ScalarType::LONG, {1, 2});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("ids")}},
      fbs::ScalarType::FLOAT,
      {1, 2, 256});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("rows"));
  auto executable = context->compile("forward");
  const std::vector<int64_t> good = {0, 0};
  const std::vector<int64_t> bad = {0, 1};
  std::vector<float> rows(512);
  const auto read = [&] {
    executable->get_output(0, rows.data(), rows.size(), ScalarType::Float);
  };
  executable->set_input(0, good.data(), 2, ScalarType::Long);
  executable->execute();
  EXPECT_NO_THROW(read());
  executable->set_input(0, good.data(), 2, ScalarType::Long);
  EXPECT_THROW(read(), std::logic_error);
  executable->execute();
  executable->resize_input(0, {1, 2});
  EXPECT_THROW(read(), std::logic_error);
  executable->set_input(0, bad.data(), 2, ScalarType::Long);
  EXPECT_THROW(executable->execute(), std::out_of_range);
  EXPECT_THROW(read(), std::logic_error);
}

TEST(GgmlEngineTest, RejectsMoreThan16CachedGraphs) {
  GgmlEngineOptions options;
  options.max_cached_graphs = 17;
  EXPECT_THROW(GgmlEngineHost::create(options), std::invalid_argument);
}

// New options go last, so an initializer that lists the earlier ones by
// position still compiles and means what it did.
TEST(GgmlEngineTest, KeepsPositionalOptionsInitializers) {
  // Leaves out the later fields on purpose, as an older caller would.
  // NOLINTNEXTLINE(clang-diagnostic-missing-field-initializers)
  const GgmlEngineOptions options{GgmlDevice::Cpu, 0, 0, 4096};
  EXPECT_EQ(options.cpu_threads, 0);
  EXPECT_EQ(options.graph_size, 4096u);
  EXPECT_TRUE(options.backend_dir.empty());
  EXPECT_TRUE(options.gpu_backend.empty());
  EXPECT_NE(GgmlEngineHost::create(options), nullptr);
}

#ifdef GGML_BACKEND_DL
// A new directory under the test's temporary directory, named `name` plus a
// unique suffix, with links to the backend modules beside the executable that
// `keep` accepts. A death test makes it in its statement, so only the
// child does, and the child removes it with exit_removing().
std::filesystem::path linked_module_dir(
    const std::string& name,
    const std::function<bool(const std::string&)>& keep) {
  namespace fs = std::filesystem;
  std::string dir =
      (fs::path(::testing::TempDir()) / (name + ".XXXXXX")).string();
  if (mkdtemp(dir.data()) == nullptr) {
    throw std::runtime_error("mkdtemp failed for " + dir);
  }
  try {
    for (const fs::directory_entry& entry : fs::directory_iterator(
             fs::path(ggml_executable_path()).parent_path())) {
      const std::string file = entry.path().filename().string();
      if (file.starts_with("libggml-") && keep(file)) {
        fs::create_symlink(entry.path(), fs::path(dir) / file);
      }
    }
  } catch (...) {
    fs::remove_all(dir);
    throw;
  }
  return dir;
}

// Removes `dir`, then exits 0 if `ok`, else 1.
[[noreturn]] void exit_removing(const std::filesystem::path& dir, bool ok) {
  std::filesystem::remove_all(dir);
  std::exit(ok ? 0 : 1);
}

// Exits 0 if hosts load the backend modules from `dir`, a host naming it
// another way or not at all uses that load, and one naming another directory
// throws.
[[noreturn]] void load_backends_from(const std::filesystem::path& dir) {
  GgmlEngineHost::create(GgmlEngineOptions{.backend_dir = dir.string()});
  GgmlEngineHost::create(GgmlEngineOptions{.backend_dir = dir.string() + "/"});
  GgmlEngineHost::create();
  bool pinned = false;
  try {
    GgmlEngineHost::create(
        GgmlEngineOptions{.backend_dir = dir.string() + "/other"});
  } catch (const std::invalid_argument&) {
    pinned = true;
  }
  exit_removing(dir, pinned);
}

// Modules load once per process, so a re-executed child loads them, from
// links to the CPU modules.
TEST(GgmlEngineTest, LoadsBackendModulesFromADirectory) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      load_backends_from(linked_module_dir(
          "ptn_ggml_modules",
          [](const std::string& file) {
            return file.starts_with("libggml-cpu");
          })),
      ::testing::ExitedWithCode(0),
      "loaded CPU backend from .*ptn_ggml_modules[.][^/]*/libggml-cpu");
}
#else
TEST(GgmlEngineTest, RejectsBackendDirWhenBackendsAreLinked) {
  try {
    GgmlEngineHost::create(GgmlEngineOptions{.backend_dir = "backends"});
    FAIL() << "a ggml that links its backends took a backend directory";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(
        std::string_view(error.what()).find("GGML_BACKEND_DL"),
        std::string_view::npos)
        << error.what();
  }
}
#endif

#ifdef GGML_BACKEND_DL
// Exits 0 if the report from `dir` has no CPU device but names the module
// that does not load and the missing CPU backend, host creation refuses for
// that reason, a later report from `dir` registers nothing more, and the load
// stays with `dir`, refusing another directory, exactly when it registered a
// backend.
[[noreturn]] void report_without_a_cpu_module(
    const std::filesystem::path& path) {
  // ggml also loads the module GGML_BACKEND_PATH names, which the report
  // would name too.
  unsetenv("GGML_BACKEND_PATH");
  const std::string dir = path.string();
  const GgmlBackendReport report = ggml_backend_report(dir);
  const size_t registered = ggml_backend_reg_count();
  const std::string missing = "no CPU backend module loaded from '" + dir + "'";
  const bool no_cpu =
      std::ranges::none_of(report.devices, [](const GgmlDeviceInfo& device) {
        return device.type == GgmlDeviceType::Cpu;
      });
  const auto names = [&](const std::string& module, const std::string& reason) {
    return std::ranges::any_of(
        report.issues, [&](const GgmlBackendIssue& issue) {
          return issue.module == module &&
              (reason.empty() ? !issue.reason.empty() : issue.reason == reason);
        });
  };
  bool refused = false;
  try {
    GgmlEngineHost::create(GgmlEngineOptions{.backend_dir = dir});
  } catch (const std::runtime_error& error) {
    const std::string_view what = error.what();
    refused = what.find(missing) != std::string_view::npos &&
        what.find("libggml-cpu-broken.so") != std::string_view::npos;
  }
  ggml_backend_report(dir);
  const bool reloaded = ggml_backend_reg_count() != registered;
  bool pinned = false;
  try {
    ggml_backend_report(dir + "/other");
  } catch (const std::invalid_argument&) {
    pinned = true;
  }
  std::fprintf(
      stderr,
      "no_cpu=%d says_why=%d refused=%d reloaded=%d pinned=%d\n",
      no_cpu,
      names("libggml-cpu-broken.so", "") && names("CPU", missing),
      refused,
      reloaded,
      pinned);
  exit_removing(
      path,
      report.dynamic && no_cpu && names("libggml-cpu-broken.so", "") &&
          names("CPU", missing) && refused && !reloaded &&
          pinned == (registered > 0));
}

// A module directory whose only CPU module does not load: the report says why
// instead of throwing. In a build with GPU modules, they register, so loading
// again would register them twice. Modules load once per process, so the
// check runs in a re-executed child.
TEST(GgmlEngineTest, BackendReportNamesAMissingCpuModule) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        const std::filesystem::path dir =
            linked_module_dir("ptn_ggml_no_cpu", [](const std::string& file) {
              return !file.starts_with("libggml-cpu") &&
                  !file.starts_with("libggml-base");
            });
        std::ofstream(dir / "libggml-cpu-broken.so") << "not a module";
        report_without_a_cpu_module(dir);
      },
      ::testing::ExitedWithCode(0),
      "");
}

// Exits 0 if, after the report from `empty` registered no backend, the report
// from `dir` loads the CPU module without the first load's issues, and the
// load then stays with `dir`.
[[noreturn]] void retry_after_an_empty_load(
    const std::filesystem::path& empty,
    const std::filesystem::path& dir) {
  unsetenv("GGML_BACKEND_PATH");
  const bool none = ggml_backend_report(empty.string()).devices.empty();
  const GgmlBackendReport report = ggml_backend_report(dir.string());
  const bool has_cpu =
      std::ranges::any_of(report.devices, [](const GgmlDeviceInfo& device) {
        return device.type == GgmlDeviceType::Cpu;
      });
  const bool fresh = std::ranges::none_of(
      report.issues,
      [](const GgmlBackendIssue& issue) { return issue.module == "CPU"; });
  bool pinned = false;
  try {
    ggml_backend_report(empty.string());
  } catch (const std::invalid_argument&) {
    pinned = true;
  }
  std::filesystem::remove_all(empty);
  exit_removing(
      dir,
      none && has_cpu && fresh && pinned && report.backend_dir == dir.string());
}

// A first load from a wrong or empty directory registers nothing, so the next
// call can still load the right one.
TEST(GgmlEngineTest, RetriesALoadThatRegisteredNothing) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        const std::filesystem::path empty = linked_module_dir(
            "ptn_ggml_empty", [](const std::string&) { return false; });
        retry_after_an_empty_load(
            empty,
            linked_module_dir("ptn_ggml_retry", [](const std::string& file) {
              return file.starts_with("libggml-cpu");
            }));
      },
      ::testing::ExitedWithCode(0),
      "");
}

// Exits 0 if, while another thread loads from `dir`, the report from `empty`,
// if this thread got one, and the other thread's each agree with themselves: a
// report lists the CPU or names it missing, never both. The last thread to
// reach the latch usually takes the lock first, so this thread's load of
// nothing usually runs first and its device list overlaps the other's load.
[[noreturn]] void report_during_another_load(
    const std::filesystem::path& empty,
    const std::filesystem::path& dir) {
  unsetenv("GGML_BACKEND_PATH");
  const auto agrees = [](const GgmlBackendReport& report) {
    const bool has_cpu =
        std::ranges::any_of(report.devices, [](const GgmlDeviceInfo& device) {
          return device.type == GgmlDeviceType::Cpu;
        });
    const bool no_cpu = std::ranges::any_of(
        report.issues,
        [](const GgmlBackendIssue& issue) { return issue.module == "CPU"; });
    return has_cpu != no_cpu;
  };
  std::latch start(2);
  GgmlBackendReport dir_report;
  std::thread other([&] {
    start.arrive_and_wait();
    dir_report = ggml_backend_report(dir.string());
  });
  start.arrive_and_wait();
  std::optional<GgmlBackendReport> empty_report;
  try {
    empty_report = ggml_backend_report(empty.string());
  } catch (const std::invalid_argument&) {
    // The load from `dir` came first and stays.
  }
  other.join();
  std::filesystem::remove_all(empty);
  exit_removing(
      dir, agrees(dir_report) && (!empty_report || agrees(*empty_report)));
}

// A smoke test of concurrent first loads: it does not force the interleaving
// that races, so a thread sanitizer run, not a pass here, shows the race is
// gone. Loads race only until one registers a backend, so each try runs in a
// new child.
TEST(GgmlEngineTest, ConcurrentLoadsGiveConsistentReports) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  for (int attempt = 0; attempt < 8; ++attempt) {
    EXPECT_EXIT(
        {
          const std::filesystem::path empty = linked_module_dir(
              "ptn_ggml_race_empty", [](const std::string&) { return false; });
          report_during_another_load(
              empty,
              linked_module_dir("ptn_ggml_race", [](const std::string& file) {
                return file.starts_with("libggml-cpu");
              }));
        },
        ::testing::ExitedWithCode(0),
        "");
  }
}

// Exits 0 if the report from `dir` lists the CPU and names only the GPU
// module that does not load, not the CPU variants ggml did not choose, a
// report with no directory reuses that load, and a GPU host's error names the
// module.
[[noreturn]] void report_a_broken_gpu_module(
    const std::filesystem::path& path) {
  unsetenv("GGML_BACKEND_PATH");
  const std::string dir = path.string();
  const GgmlBackendReport report = ggml_backend_report(dir);
  const bool has_cpu =
      std::ranges::any_of(report.devices, [](const GgmlDeviceInfo& device) {
        return device.type == GgmlDeviceType::Cpu;
      });
  const bool says_why = report.issues.size() == 1 &&
      report.issues[0].module == "libggml-cuda.so" &&
      !report.issues[0].reason.empty();
  const bool reused = ggml_backend_report("").backend_dir == dir;
  bool refused = false;
  try {
    GgmlEngineHost::create(GgmlEngineOptions{.device = GgmlDevice::Gpu});
  } catch (const std::runtime_error& error) {
    refused = std::string_view(error.what()).find("libggml-cuda.so: ") !=
        std::string_view::npos;
  }
  std::fprintf(
      stderr,
      "has_cpu=%d says_why=%d reused=%d refused=%d\n",
      has_cpu,
      says_why,
      reused,
      refused);
  exit_removing(path, has_cpu && says_why && reused && refused);
}

TEST(GgmlEngineTest, BackendReportNamesAGpuModuleThatDoesNotLoad) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        const std::filesystem::path dir = linked_module_dir(
            "ptn_ggml_broken_gpu", [](const std::string& file) {
              return file.starts_with("libggml-cpu");
            });
        std::ofstream(dir / "libggml-cuda.so") << "not a module";
        report_a_broken_gpu_module(dir);
      },
      ::testing::ExitedWithCode(0),
      "");
}

#if defined(PTN_GGML_TEST_MODULE_UNRESOLVED) &&  \
    defined(PTN_GGML_TEST_MODULE_SCORED_ONLY) && \
    defined(PTN_GGML_TEST_MODULE_NO_DEVICE)
// A new directory with links to the CPU modules beside the executable and a
// copy of `stand_in` named `file`.
std::filesystem::path cpu_modules_and(
    const std::string& name,
    const char* stand_in,
    const std::string& file) {
  const std::filesystem::path dir =
      linked_module_dir(name, [](const std::string& linked) {
        return linked.starts_with("libggml-cpu");
      });
  std::filesystem::copy_file(stand_in, dir / file);
  return dir;
}

// Exits 0 if the report from `dir` names the stand-in backend as registering
// no device, keeps what it logged in `log`, and a GPU host's error carries
// that line.
[[noreturn]] void report_a_backend_without_devices(
    const std::filesystem::path& dir) {
  unsetenv("GGML_BACKEND_PATH");
  const GgmlBackendReport report = ggml_backend_report(dir.string());
  const bool says_why =
      std::ranges::any_of(report.issues, [](const GgmlBackendIssue& issue) {
        return issue.module == "NODEVICE" &&
            issue.reason == "registered no device";
      });
  const bool logged =
      report.log.find("nodevice: no device found") != std::string::npos;
  bool refused = false;
  try {
    GgmlEngineHost::create(GgmlEngineOptions{.device = GgmlDevice::Gpu});
  } catch (const std::runtime_error& error) {
    refused = std::string_view(error.what())
                  .find("ggml logged: nodevice: no device found") !=
        std::string_view::npos;
  }
  exit_removing(dir, says_why && logged && refused);
}

TEST(GgmlEngineTest, BackendReportNamesABackendWithoutDevices) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      report_a_backend_without_devices(cpu_modules_and(
          "ptn_ggml_no_device",
          PTN_GGML_TEST_MODULE_NO_DEVICE,
          "libggml-cuda.so")),
      ::testing::ExitedWithCode(0),
      "");
}

// A backend the embedding registered before the first load does not make an
// empty directory's load one that worked.
TEST(GgmlEngineTest, RetriesAfterAnEmbeddingRegisteredABackend) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        ggml_backend_load(PTN_GGML_TEST_MODULE_NO_DEVICE);
        const std::filesystem::path empty = linked_module_dir(
            "ptn_ggml_embedded_empty",
            [](const std::string&) { return false; });
        retry_after_an_empty_load(
            empty,
            linked_module_dir(
                "ptn_ggml_embedded_retry", [](const std::string& file) {
                  return file.starts_with("libggml-cpu");
                }));
      },
      ::testing::ExitedWithCode(0),
      "");
}

// Exits 0 if, with an app logger set before the first load, the report keeps
// the stand-in's line and the app logger receives it, and a line logged after
// the load.
[[noreturn]] void report_with_an_app_logger(const std::filesystem::path& dir) {
  unsetenv("GGML_BACKEND_PATH");
  static std::string received;
  ggml_log_set(
      [](ggml_log_level, const char* text, void*) { received += text; },
      nullptr);
  const GgmlBackendReport report = ggml_backend_report(dir.string());
  ggml_log_callback callback = nullptr;
  void* user_data = nullptr;
  ggml_log_get(&callback, &user_data);
  callback(GGML_LOG_LEVEL_WARN, "after the load\n", user_data);
  const bool kept =
      report.log.find("nodevice: no device found") != std::string::npos;
  const bool passed_on =
      received.find("nodevice: no device found\n") != std::string::npos &&
      received.find("after the load\n") != std::string::npos;
  exit_removing(dir, kept && passed_on);
}

TEST(GgmlEngineTest, BackendReportPassesLinesToTheAppLogger) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      report_with_an_app_logger(cpu_modules_and(
          "ptn_ggml_app_logger",
          PTN_GGML_TEST_MODULE_NO_DEVICE,
          "libggml-cuda.so")),
      ::testing::ExitedWithCode(0),
      "");
}

int g_app_logger_calls = 0;
bool g_app_logger_replaced = false;

// Counts its calls and notes any made while another logger was installed.
void counting_app_logger(ggml_log_level, const char*, void*) {
  ggml_log_callback current = nullptr;
  void* user_data = nullptr;
  ggml_log_get(&current, &user_data);
  ++g_app_logger_calls;
  g_app_logger_replaced =
      g_app_logger_replaced || current != &counting_app_logger;
}

// Exits 0 if an app logger set after the first load stays the process's
// logger through a second load, which runs because the first, from `empty`,
// registered nothing.
[[noreturn]] void reload_after_an_app_logger(
    const std::filesystem::path& empty,
    const std::filesystem::path& dir) {
  unsetenv("GGML_BACKEND_PATH");
  ggml_backend_report(empty.string());
  ggml_log_set(&counting_app_logger, nullptr);
  const GgmlBackendReport report = ggml_backend_report(dir.string());
  ggml_log_callback current = nullptr;
  void* user_data = nullptr;
  ggml_log_get(&current, &user_data);
  std::filesystem::remove_all(empty);
  exit_removing(
      dir,
      !report.devices.empty() && g_app_logger_calls > 0 &&
          !g_app_logger_replaced && current == &counting_app_logger);
}

TEST(GgmlEngineTest, LaterLoadsLeaveTheLoggerAlone) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        const std::filesystem::path empty = linked_module_dir(
            "ptn_ggml_logger_empty", [](const std::string&) { return false; });
        reload_after_an_app_logger(
            empty,
            cpu_modules_and(
                "ptn_ggml_logger_reload",
                PTN_GGML_TEST_MODULE_NO_DEVICE,
                "libggml-cuda.so"));
      },
      ::testing::ExitedWithCode(0),
      "");
}

// Exits 0 if, run from `cwd`, the first report loads the CPU module next to
// the executable and never opens the module planted in `cwd`.
[[noreturn]] void load_beside_a_planted_module(
    const std::filesystem::path& cwd) {
  unsetenv("GGML_BACKEND_PATH");
  std::filesystem::current_path(cwd);
  const GgmlBackendReport report = ggml_backend_report("");
  const bool has_cpu =
      std::ranges::any_of(report.devices, [](const GgmlDeviceInfo& device) {
        return device.type == GgmlDeviceType::Cpu;
      });
  const bool untouched =
      std::ranges::none_of(report.issues, [](const GgmlBackendIssue& issue) {
        return issue.module == "libggml-cpu-planted.so";
      });
  exit_removing(cwd, has_cpu && untouched);
}

// The planted module outscores every CPU variant but cannot register, so
// loading it would leave the process without a CPU backend.
TEST(GgmlEngineTest, IgnoresModulesInTheWorkingDirectory) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        const std::filesystem::path cwd = linked_module_dir(
            "ptn_ggml_cwd", [](const std::string&) { return false; });
        std::filesystem::copy_file(
            PTN_GGML_TEST_MODULE_SCORED_ONLY, cwd / "libggml-cpu-planted.so");
        load_beside_a_planted_module(cwd);
      },
      ::testing::ExitedWithCode(0),
      "");
}

// Exits 0 if the report from `dir` names `module` with a reason that contains
// `reason`, and no other module of its backend that this machine supports.
[[noreturn]] void report_names(
    const std::filesystem::path& dir,
    const std::string& module,
    const std::string& reason) {
  unsetenv("GGML_BACKEND_PATH");
  const GgmlBackendReport report = ggml_backend_report(dir.string());
  // "libggml-cpu" for "libggml-cpu-stub.so".
  const std::string backend =
      module.substr(0, module.find_first_of("-.", std::strlen("libggml-")));
  std::vector<GgmlBackendIssue> named;
  std::ranges::copy_if(
      report.issues,
      std::back_inserter(named),
      [&](const GgmlBackendIssue& issue) {
        return issue.module.starts_with(backend) &&
            !issue.reason.starts_with("not supported");
      });
  exit_removing(
      dir,
      named.size() == 1 && named[0].module == module &&
          named[0].reason.find(reason) != std::string::npos);
}

// ggml opens modules with RTLD_NOW, so the report gives the loader's error for
// one that needs a symbol nothing defines.
TEST(GgmlEngineTest, BackendReportNamesAnUndefinedSymbol) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      report_names(
          cpu_modules_and(
              "ptn_ggml_undefined",
              PTN_GGML_TEST_MODULE_UNRESOLVED,
              "libggml-cuda.so"),
          "libggml-cuda.so",
          "undefined symbol"),
      ::testing::ExitedWithCode(0),
      "");
}

// ggml tries only the best scoring CPU variant, so the report names that one,
// and only that one, when it cannot register.
TEST(GgmlEngineTest, BackendReportNamesTheCpuVariantGgmlTried) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      report_names(
          cpu_modules_and(
              "ptn_ggml_scored_only",
              PTN_GGML_TEST_MODULE_SCORED_ONLY,
              "libggml-cpu-stub.so"),
          "libggml-cpu-stub.so",
          "exports no ggml_backend_init"),
      ::testing::ExitedWithCode(0),
      "");
}
#endif // PTN_GGML_TEST_MODULE_UNRESOLVED && ...

// Exits 0 if a report from `bad` says once why no module can load from it,
// ggml logs nothing while it looks, host creation refuses for that reason,
// and a later report from `good` still registers a CPU backend.
[[noreturn]] void report_from_an_unusable_dir(
    const std::filesystem::path& bad,
    const std::string& why,
    const std::filesystem::path& good,
    const std::filesystem::path& scratch) {
  unsetenv("GGML_BACKEND_PATH");
  static std::string received;
  ggml_log_set(
      [](ggml_log_level, const char* text, void*) { received += text; },
      nullptr);
  const GgmlBackendReport report = ggml_backend_report(bad.string());
  const auto lines = static_cast<size_t>(std::ranges::count(received, '\n'));
  const bool says_why =
      std::ranges::any_of(report.issues, [&](const GgmlBackendIssue& issue) {
        return issue.module == "backend_dir" && issue.reason.starts_with(why);
      });
  bool refused = false;
  try {
    GgmlEngineHost::create(GgmlEngineOptions{.backend_dir = bad.string()});
  } catch (const std::runtime_error& error) {
    refused = std::string_view(error.what()).find(why) != std::string::npos;
  }
  const GgmlBackendReport retried = ggml_backend_report(good.string());
  const bool has_cpu =
      std::ranges::any_of(retried.devices, [](const GgmlDeviceInfo& device) {
        return device.type == GgmlDeviceType::Cpu;
      });
  std::fprintf(
      stderr,
      "ggml_lines=%zu says_why=%d refused=%d has_cpu=%d\n",
      lines,
      says_why,
      refused,
      has_cpu);
  std::error_code ec;
  std::filesystem::permissions(bad, std::filesystem::perms::owner_all, ec);
  std::filesystem::remove_all(scratch, ec);
  exit_removing(
      good,
      report.devices.empty() && lines == 0 && says_why && refused && has_cpu);
}

std::filesystem::path cpu_modules(const std::string& name) {
  return linked_module_dir(name, [](const std::string& linked) {
    return linked.starts_with("libggml-cpu");
  });
}

// `name` in a new private directory, not created: nobody else can make it
// first.
std::filesystem::path private_temp_path(const std::string& name) {
  std::string parent =
      (std::filesystem::path(::testing::TempDir()) / (name + ".XXXXXX"))
          .string();
  if (mkdtemp(parent.data()) == nullptr) {
    throw std::runtime_error("mkdtemp failed for " + parent);
  }
  return std::filesystem::path(parent) / name;
}

// The CPU module in `dir` that loads on any host of its architecture, or
// empty if the build names its modules otherwise.
std::filesystem::path baseline_cpu_module(const std::filesystem::path& dir) {
  for (const char* name :
       {"libggml-cpu.so", "libggml-cpu-x64.so", "libggml-cpu-armv8.0_1.so"}) {
    if (std::filesystem::exists(dir / name)) {
      return dir / name;
    }
  }
  return {};
}

TEST(GgmlEngineTest, MissingBackendDirIsReportedOnce) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        const std::filesystem::path missing =
            private_temp_path("ptn_ggml_missing_dir");
        report_from_an_unusable_dir(
            missing,
            "does not exist",
            cpu_modules("ptn_ggml_after_missing"),
            missing.parent_path());
      },
      ::testing::ExitedWithCode(0),
      "");
}

TEST(GgmlEngineTest, BackendDirThatIsAFileIsReportedOnce) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        const std::filesystem::path file =
            private_temp_path("ptn_ggml_file_dir");
        std::ofstream(file) << "not a directory\n";
        report_from_an_unusable_dir(
            file,
            "is not a directory",
            cpu_modules("ptn_ggml_after_file"),
            file.parent_path());
      },
      ::testing::ExitedWithCode(0),
      "");
}

// Exits 0 if, with backend_dir unusable, the CPU module GGML_BACKEND_PATH names
// still loads, as ggml loads it whatever the directory holds: the report has
// a CPU device and no missing-CPU issue, and a host starts.
[[noreturn]] void load_the_backend_path_module(
    const std::filesystem::path& bad,
    const std::filesystem::path& modules,
    const std::filesystem::path& scratch) {
  const std::filesystem::path module = baseline_cpu_module(modules);
  std::error_code ec;
  if (module.empty()) {
    std::filesystem::remove_all(scratch, ec);
    exit_removing(modules, false);
  }
  setenv("GGML_BACKEND_PATH", module.c_str(), 1);
  const GgmlBackendReport report = ggml_backend_report(bad.string());
  const auto issues = [&](std::string_view module_name) {
    return std::ranges::count_if(
        report.issues, [&](const GgmlBackendIssue& issue) {
          return issue.module == module_name;
        });
  };
  const bool has_cpu =
      std::ranges::any_of(report.devices, [](const GgmlDeviceInfo& device) {
        return device.type == GgmlDeviceType::Cpu;
      });
  bool started = true;
  try {
    GgmlEngineHost::create(GgmlEngineOptions{.backend_dir = bad.string()});
  } catch (const std::exception& error) {
    std::fprintf(stderr, "host: %s\n", error.what());
    started = false;
  }
  std::fprintf(
      stderr,
      "has_cpu=%d cpu_issues=%td backend_dir_issues=%td started=%d\n",
      has_cpu,
      issues("CPU"),
      issues("backend_dir"),
      started);
  std::filesystem::remove_all(scratch, ec);
  exit_removing(
      modules,
      has_cpu && issues("CPU") == 0 && issues("backend_dir") <= 1 && started);
}

TEST(GgmlEngineTest, BackendPathModuleLoadsWhenBackendDirIsUnusable) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        const std::filesystem::path missing =
            private_temp_path("ptn_ggml_env_missing");
        load_the_backend_path_module(
            missing,
            cpu_modules("ptn_ggml_env_modules"),
            missing.parent_path());
      },
      ::testing::ExitedWithCode(0),
      "");
  EXPECT_EXIT(
      {
        const std::filesystem::path file =
            private_temp_path("ptn_ggml_env_file");
        std::ofstream(file) << "not a directory\n";
        load_the_backend_path_module(
            file, cpu_modules("ptn_ggml_env_modules"), file.parent_path());
      },
      ::testing::ExitedWithCode(0),
      "");
}

TEST(GgmlEngineTest, BackendDirThatCannotBeSearchedIsReportedOnce) {
  if (geteuid() == 0) {
    GTEST_SKIP() << "permissions do not bind root";
  }
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  // Listable or not, a directory that cannot be searched has no module ggml
  // could open.
  for (const std::filesystem::perms perms :
       {std::filesystem::perms::owner_read |
            std::filesystem::perms::owner_write,
        std::filesystem::perms::none}) {
    EXPECT_EXIT(
        {
          const std::filesystem::path dir = cpu_modules("ptn_ggml_no_search");
          std::filesystem::permissions(dir, perms);
          report_from_an_unusable_dir(
              dir,
              "cannot be searched",
              cpu_modules("ptn_ggml_after_search"),
              dir);
        },
        ::testing::ExitedWithCode(0),
        "");
  }
}

// Exits 0 if a directory that can be searched but not listed is still left to
// ggml, which opens a module there by its plain name. It passes without the
// check too: it guards against refusing a directory ggml can still load from.
[[noreturn]] void load_from_a_searchable_dir(const std::filesystem::path& dir) {
  unsetenv("GGML_BACKEND_PATH");
  std::filesystem::permissions(dir, std::filesystem::perms::owner_exec);
  const GgmlBackendReport report = ggml_backend_report(dir.string());
  std::filesystem::permissions(dir, std::filesystem::perms::owner_all);
  const bool refused =
      std::ranges::any_of(report.issues, [](const GgmlBackendIssue& issue) {
        return issue.module == "backend_dir";
      });
  const bool has_cpu =
      std::ranges::any_of(report.devices, [](const GgmlDeviceInfo& device) {
        return device.type == GgmlDeviceType::Cpu;
      });
  std::fprintf(stderr, "refused=%d has_cpu=%d\n", refused, has_cpu);
  exit_removing(dir, !refused && has_cpu);
}

TEST(GgmlEngineTest, BackendDirThatCanOnlyBeSearchedIsLeftToGgml) {
  if (geteuid() == 0) {
    GTEST_SKIP() << "permissions do not bind root";
  }
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      {
        // ggml opens a module by its plain name without listing the
        // directory, so give the CPU module one.
        const std::filesystem::path dir = cpu_modules("ptn_ggml_search_only");
        const std::filesystem::path cpu = baseline_cpu_module(dir);
        if (cpu.empty()) {
          exit_removing(dir, false);
        }
        if (cpu.filename() != "libggml-cpu.so") {
          std::filesystem::create_symlink(
              std::filesystem::read_symlink(cpu), dir / "libggml-cpu.so");
        }
        load_from_a_searchable_dir(dir);
      },
      ::testing::ExitedWithCode(0),
      "");
}
#endif // GGML_BACKEND_DL

// Exits 0 if, while another thread keeps logging through ggml's logger, the
// first report records none of that thread's lines.
[[noreturn]] void report_while_another_thread_logs() {
  unsetenv("GGML_BACKEND_PATH");
  ggml_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
  std::atomic<bool> done = false;
  std::thread other([&done] {
    while (!done) {
      ggml_log_callback callback = nullptr;
      void* user_data = nullptr;
      ggml_log_get(&callback, &user_data);
      callback(GGML_LOG_LEVEL_WARN, "another thread\n", user_data);
    }
  });
  const GgmlBackendReport report = ggml_backend_report("");
  done = true;
  other.join();
  std::exit(report.log.find("another thread") == std::string::npos ? 0 : 1);
}

#if defined(__SANITIZE_THREAD__)
#define PTN_TEST_THREAD_SANITIZED
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define PTN_TEST_THREAD_SANITIZED
#endif
#endif

// ggml's logger is one process-wide global, so another thread that logs while
// the backends load calls the capture. The first load runs in a re-executed
// child. The other thread races the capture logger's one-time install into
// ggml's unlocked global, formally undefined behavior; it stays as the one
// check that the capture keeps only the loading thread's lines.
TEST(GgmlEngineTest, BackendReportKeepsOtherThreadsLinesOut) {
#ifdef PTN_TEST_THREAD_SANITIZED
  GTEST_SKIP() << "the other thread races the capture logger's one-time "
                  "install into ggml's unlocked logger global";
#endif
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(
      report_while_another_thread_logs(), ::testing::ExitedWithCode(0), "");
}

TEST(GgmlEngineTest, BackendReportListsTheCpuDevice) {
  const GgmlBackendReport report = ggml_backend_report("");
  const auto cpu = std::ranges::find(
      report.devices, GgmlDeviceType::Cpu, &GgmlDeviceInfo::type);
  ASSERT_NE(cpu, report.devices.end());
  EXPECT_EQ(cpu->backend, "CPU");
  EXPECT_EQ(cpu->gpu_index, -1);
  EXPECT_EQ(cpu->id, "cpu");
  EXPECT_EQ(
      cpu->name,
      ggml_backend_dev_name(
          ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)));
  EXPECT_EQ(cpu->device_id, "");
  EXPECT_GT(cpu->memory_total, 0u);
#ifdef GGML_BACKEND_DL
  EXPECT_TRUE(report.dynamic);
#else
  EXPECT_FALSE(report.dynamic);
#endif
}

// Bytes that are not well-formed UTF-8, such as a Latin-1 path, an overlong
// form or a truncated sequence, become U+FFFD; UTF-8 passes through.
TEST(GgmlEngineTest, BackendReportJsonEscapesStrings) {
  const GgmlBackendReport report{
      .backend_dir = "/opt/\"b\"/caf\xc3\xa9/caf\xe9",
      .dynamic = true,
      .devices =
          {{.name = "CPU",
            .description = "a\nb\\",
            .backend = "CPU",
            .type = GgmlDeviceType::Cpu,
            .memory_free = 1,
            .memory_total = 2,
            .id = "cpu"},
           {.name = "CUDA0",
            .description = "GPU \xe2\x82\xac\xe2\x82",
            .backend = "CUDA",
            .type = GgmlDeviceType::Gpu,
            .gpu_index = 0,
            .memory_free = 3,
            .memory_total = 4,
            .id = "cuda:0",
            .device_id = "0000:c1:00.0"}},
      .issues = {{.module = "libggml-hip.so", .reason = "x\ty\x01\xc0\xaf"}},
      .log = "w\r"};
  EXPECT_EQ(
      ggml_backend_report_json(report),
      R"({"schema":1,"dynamic":true,"backend_dir":"/opt/\"b\"/caf)"
      "\xc3\xa9"
      R"(/caf\ufffd","devices":[)"
      R"({"name":"CPU","description":"a\nb\\","backend":"CPU","type":"cpu",)"
      R"("gpu_index":-1,"memory_free":1,"memory_total":2,"id":"cpu",)"
      R"("device_id":""},)"
      R"({"name":"CUDA0","description":"GPU )"
      "\xe2\x82\xac"
      R"(\ufffd\ufffd","backend":"CUDA","type":"gpu",)"
      R"("gpu_index":0,"memory_free":3,"memory_total":4,"id":"cuda:0",)"
      R"("device_id":"0000:c1:00.0"}],)"
      R"("issues":[{"module":"libggml-hip.so",)"
      R"("reason":"x\ty\u0001\ufffd\ufffd"}],"log":"w\r"})");
}

// Device names as the runners' --device and the report's ids spell them; the
// CPU and any-backend GPU names keep their meaning. ROCm:1 is not spelled as
// an id: backend names match in any case.
TEST(GgmlEngineTest, SetsTheDeviceFromItsName) {
  struct Expected {
    GgmlDevice device;
    int device_index;
    std::string gpu_backend;
    bool indexed;
    bool operator==(const Expected&) const = default;
  };
  const std::vector<std::pair<std::string, Expected>> cases = {
      {"cpu", {GgmlDevice::Cpu, 0, "", false}},
      {"gpu", {GgmlDevice::Gpu, 0, "", false}},
      {"gpu:2", {GgmlDevice::Gpu, 2, "", true}},
      {"cuda", {GgmlDevice::Gpu, 0, "cuda", false}},
      {"rocm:1", {GgmlDevice::Gpu, 1, "rocm", true}},
      {"ROCm:1", {GgmlDevice::Gpu, 1, "ROCm", true}},
      {"ggml-virtgpu:0", {GgmlDevice::Gpu, 0, "ggml-virtgpu", true}},
  };
  for (const auto& [name, expected] : cases) {
    SCOPED_TRACE(name);
    GgmlEngineOptions options{
        .device = GgmlDevice::Gpu, .device_index = 7, .gpu_backend = "stale"};
    const bool indexed = set_ggml_device(options, name);
    EXPECT_EQ(
        (Expected{
            options.device,
            options.device_index,
            options.gpu_backend,
            indexed}),
        expected);
  }
}

// The last is a report's device_id, a PCI bus id; the name is its id.
TEST(GgmlEngineTest, RefusesMalformedDeviceNames) {
  for (const std::string name :
       {"",
        "gpu:",
        "gpu:-1",
        "gpu:-0",
        "cuda:-00",
        "gpu:+1",
        "gpu: 1",
        "gpu:x",
        "gpu:1x",
        "gpu:1:2",
        ":0",
        "cpu:0",
        "0000:c1:00.0"}) {
    SCOPED_TRACE(name);
    GgmlEngineOptions options;
    EXPECT_THROW(set_ggml_device(options, name), std::invalid_argument);
  }
}

// Every id the report gives is a device name that picks that device.
TEST(GgmlEngineTest, BackendReportIdsAreDeviceNames) {
  for (const GgmlDeviceInfo& device : ggml_backend_report("").devices) {
    if (device.id.empty()) {
      continue;
    }
    SCOPED_TRACE(device.id);
    GgmlEngineOptions options;
    set_ggml_device(options, device.id);
    if (device.type == GgmlDeviceType::Cpu) {
      EXPECT_EQ(options.device, GgmlDevice::Cpu);
      continue;
    }
    EXPECT_EQ(options.device, GgmlDevice::Gpu);
    EXPECT_EQ(
        ascii_lowercase(options.gpu_backend) + ":" +
            std::to_string(options.device_index),
        device.id);
  }
}

// GPU numbering over two vendors' GPUs: gpu:<n> counts every backend's GPUs, a
// backend name only its own, so rocm:1 skips the CUDA GPUs, and every id picks
// the device it was given for.
TEST(GgmlEngineTest, NumbersGpusPerBackend) {
  const std::vector<GgmlRegistryDevice> registry = {
      {.backend = "CPU"},
      {.backend = "CUDA", .gpu = true},
      {.backend = "ROCm", .gpu = true},
      {.backend = "BLAS"},
      {.backend = "CUDA", .gpu = true},
      {.backend = "ROCm", .gpu = true},
      {.backend = "ggml-virtgpu", .gpu = true},
  };
  const std::vector<GgmlGpuNumber> gpus = number_ggml_gpus(registry);
  std::vector<std::tuple<size_t, int, std::string>> numbered;
  numbered.reserve(gpus.size());
  for (const GgmlGpuNumber& gpu : gpus) {
    numbered.emplace_back(gpu.registry_index, gpu.gpu_index, gpu.id);
  }
  const std::vector<std::tuple<size_t, int, std::string>> expected = {
      {1, 0, "cuda:0"},
      {2, 1, "rocm:0"},
      {4, 2, "cuda:1"},
      {5, 3, "rocm:1"},
      {6, 4, "ggml-virtgpu:0"}};
  EXPECT_EQ(numbered, expected);
  constexpr size_t kNone = std::numeric_limits<size_t>::max();
  const auto pick = [&gpus](const std::string& name) {
    GgmlEngineOptions options;
    set_ggml_device(options, name);
    const std::optional<GgmlGpuNumber> gpu =
        find_ggml_gpu(gpus, options.gpu_backend, options.device_index);
    return gpu ? gpu->registry_index : kNone;
  };
  EXPECT_EQ(pick("rocm:1"), 5u);
  EXPECT_EQ(pick("ROCm"), 2u);
  EXPECT_EQ(pick("gpu:1"), 2u);
  EXPECT_EQ(pick("rocm:2"), kNone);
  EXPECT_EQ(pick("gpu:5"), kNone);
  for (const GgmlGpuNumber& gpu : gpus) {
    EXPECT_EQ(pick(gpu.id), gpu.registry_index) << gpu.id;
    EXPECT_EQ(pick("gpu:" + std::to_string(gpu.gpu_index)), gpu.registry_index)
        << gpu.id;
  }
}

// Of two CPU devices, only the first, the one a CPU host opens, is "cpu".
TEST(GgmlEngineTest, NamesOnlyTheCpuAHostOpens) {
  const std::vector<GgmlRegistryDevice> registry = {
      {.backend = "CPU", .cpu = true},
      {.backend = "CUDA", .gpu = true},
      {.backend = "CPU", .cpu = true},
      {.backend = "BLAS"},
  };
  const std::vector<std::string> expected = {"cpu", "cuda:0", "", ""};
  EXPECT_EQ(ggml_device_ids(registry), expected);
}

#ifndef PTN_GGML_TEST_DEVICE_GPU
// --device_index applies to a --device without :<n> and conflicts with one.
TEST(GgmlEngineTest, ReadsTheDeviceFlags) {
  const gflags::FlagSaver saver;
  struct Case {
    std::string device;
    int device_index;
    int expected_index;
    std::string expected_backend;
  };
  for (const Case& c :
       {Case{"gpu:2", 0, 2, ""},
        Case{"rocm:1", 0, 1, "rocm"},
        Case{"cuda", 1, 1, "cuda"}}) {
    SCOPED_TRACE(c.device);
    gflags::SetCommandLineOption("device", c.device.c_str());
    gflags::SetCommandLineOption(
        "device_index", std::to_string(c.device_index).c_str());
    const GgmlEngineOptions options = ggml_engine_options_from_flags();
    EXPECT_EQ(options.device, GgmlDevice::Gpu);
    EXPECT_EQ(options.device_index, c.expected_index);
    EXPECT_EQ(options.gpu_backend, c.expected_backend);
  }
  gflags::SetCommandLineOption("device", "gpu:1");
  gflags::SetCommandLineOption("device_index", "2");
  EXPECT_THROW(ggml_engine_options_from_flags(), std::invalid_argument);
}
#endif

// A backend that registered no GPU device is refused by name, whatever other
// backends registered; the CPU name still makes a host.
TEST(GgmlEngineTest, RefusesAGpuBackendWithoutDevices) {
  GgmlEngineOptions options;
  set_ggml_device(options, "nosuch:0");
  try {
    GgmlEngineHost::create(options);
    FAIL() << "made a host on backend nosuch";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string(error.what())
            .find("ggml: nosuch GPU device 0 is unavailable (0 registered "
                  "by that backend; GPU devices by backend: "),
        std::string::npos)
        << error.what();
  }
  set_ggml_device(options, "gpu:1000");
  try {
    GgmlEngineHost::create(options);
    FAIL() << "made a host on GPU device 1000";
  } catch (const std::runtime_error& error) {
    const std::string message = error.what();
    EXPECT_TRUE(message.starts_with("ggml: GPU device 1000 is unavailable ("))
        << message;
    EXPECT_NE(
        message.find(" GPU devices registered by ggml's backends)"),
        std::string::npos)
        << message;
  }
  set_ggml_device(options, "cpu");
  EXPECT_NE(GgmlEngineHost::create(options), nullptr);
}

TEST(GgmlEngineTest, RefusesAGpuBackendOnTheCpuDevice) {
  EXPECT_THROW(
      GgmlEngineHost::create(GgmlEngineOptions{.gpu_backend = "cuda"}),
      std::invalid_argument);
}

#if defined(__linux__) || defined(__APPLE__)
// The default backend search looks next to the executable, on macOS too: the
// path names the file that holds this test's code.
TEST(GgmlEngineTest, FindsItsOwnExecutable) {
  Dl_info image{};
  ASSERT_NE(
      dladdr(reinterpret_cast<const void*>(&make_linear_program), &image), 0);
  const std::string exe = ggml_executable_path();
  ASSERT_FALSE(exe.empty());
  EXPECT_TRUE(std::filesystem::path(exe).is_absolute()) << exe;
  EXPECT_TRUE(std::filesystem::equivalent(exe, image.dli_fname))
      << exe << " vs " << image.dli_fname;
}
#endif

TEST(GgmlEngineTest, RejectsUnsupportedOpAtCompile) {
  auto host = GgmlEngineHost::create();
  auto context = make_context(
      *host, make_linear_program("torch.ops.aten.unsupported.default"));
  EXPECT_THROW(context->compile("forward"), std::runtime_error);
}

// Method "add" adds x to buffer `state` and returns the sum; method "read"
// returns state * 1. "read" binds `state` with `read_shape`.
std::vector<uint8_t> make_counter_program(
    const std::vector<int64_t>& read_shape = {4}) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {4});
  program.buffer("state", {4});
  program.call(
      "sum",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("state")}, {"other", std::string("x")}},
      fbs::ScalarType::FLOAT,
      {4});
  program.mutate("state", "sum");
  program.end_method("add", "sum");
  program.buffer("state", read_shape);
  program.call(
      "value",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("state")}, {"other", 1.0}},
      fbs::ScalarType::FLOAT,
      read_shape);
  program.end_method("read", "value");
  return program.finish_program();
}

std::vector<float> run_add(EngineExecutable& executable, float x) {
  const std::vector<float> input(4, x);
  executable.set_input(0, input.data(), input.size(), ScalarType::Float);
  executable.execute();
  std::vector<float> sum(4);
  executable.get_output(0, sum.data(), sum.size(), ScalarType::Float);
  return sum;
}

std::vector<float> run_read(EngineExecutable& executable) {
  executable.execute();
  std::vector<float> value(4);
  executable.get_output(0, value.data(), value.size(), ScalarType::Float);
  return value;
}

std::vector<float> filled(float value) {
  return std::vector<float>(4, value);
}

// Every call after the first of each method replays a cached graph unless
// max_cached_graphs is 0.
TEST(GgmlEngineTest, MethodsShareMutableBuffersByKey) {
  for (const size_t max_cached_graphs : {size_t{0}, size_t{1}, size_t{2}}) {
    SCOPED_TRACE(max_cached_graphs);
    auto host = GgmlEngineHost::create(
        GgmlEngineOptions{.max_cached_graphs = max_cached_graphs});
    auto context = make_context(*host, make_counter_program());
    auto reader = context->compile("read");
    auto adder = context->compile("add");
    EXPECT_EQ(run_read(*reader), filled(0.0f));
    EXPECT_EQ(run_add(*adder, 1.0f), filled(1.0f));
    EXPECT_EQ(run_read(*reader), filled(1.0f));
    EXPECT_EQ(run_add(*adder, 2.0f), filled(3.0f));
    EXPECT_EQ(run_add(*adder, 3.0f), filled(6.0f));
    EXPECT_EQ(run_read(*reader), filled(6.0f));
  }
}

TEST(GgmlEngineTest, ExecutablesOfOneMethodShareItsBuffers) {
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, make_counter_program());
  auto first = context->compile("add");
  auto second = context->compile("add");
  EXPECT_EQ(run_add(*first, 1.0f), filled(1.0f));
  EXPECT_EQ(run_add(*second, 1.0f), filled(2.0f));
}

// Storage lives with the context, so releasing every executable that binds it
// keeps its value.
// A rows-buffer write of more values than the CUDA and HIP kernels index in
// 32 bits is refused by name, on every device; one up to the limit builds.
TEST(GgmlEngineTest, RowWritesRefuseMoreValuesThanTheKernelsIndex) {
  const ggml_init_params params{
      .mem_size = 8 * ggml_tensor_overhead(),
      .mem_buffer = nullptr,
      .no_alloc = true};
  ggml_context* ctx = ggml_init(params);
  ASSERT_NE(ctx, nullptr);
  constexpr int64_t kWidth = 64;
  constexpr int64_t kRows = int64_t{UINT32_MAX} / kWidth;
  ggml_tensor* dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, 4);
  const auto write = [&](int64_t rows) {
    return ggml_detail::set_rows_checked(
        ctx,
        dst,
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, rows),
        ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows),
        "output 0");
  };
  EXPECT_NE(write(kRows), nullptr);
  try {
    write(kRows + 1);
    ADD_FAILURE() << "a write past the kernels' 32-bit index was accepted";
  } catch (const std::runtime_error& error) {
    EXPECT_STREQ(
        error.what(),
        "ggml: output 0 writes 4294967296 values into a rows buffer, more "
        "than one row write supports (4294967295)");
  }
  ggml_free(ctx);
}

TEST(GgmlEngineTest, SharedBufferLivesWithItsContext) {
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, make_counter_program());
  auto adder = context->compile("add");
  auto reader = context->compile("read");
  EXPECT_EQ(run_add(*adder, 5.0f), filled(5.0f));
  adder.reset();
  EXPECT_EQ(run_read(*reader), filled(5.0f));
  adder = context->compile("add");
  EXPECT_EQ(run_add(*adder, 1.0f), filled(6.0f));
  adder.reset();
  reader.reset();
  reader = context->compile("read");
  EXPECT_EQ(run_read(*reader), filled(6.0f));
}

TEST(GgmlEngineTest, ContextsDoNotShareMutableBuffers) {
  auto host = GgmlEngineHost::create();
  const std::vector<uint8_t> program = make_counter_program();
  auto first = make_context(*host, program);
  auto second = make_context(*host, program);
  auto adder = first->compile("add");
  auto reader = second->compile("read");
  EXPECT_EQ(run_add(*adder, 1.0f), filled(1.0f));
  EXPECT_EQ(run_read(*reader), filled(0.0f));
}

// "read" binds `state` as an unmutated constant, but "add" writes it, so
// "read" must see the shared storage, which loads its initial value once.
TEST(GgmlEngineTest, MethodReadingABufferAnotherWritesSharesIt) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {4});
  program.persistent_buffer("state", {4}, /*mutated=*/true);
  program.call(
      "sum",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("state")}, {"other", std::string("x")}},
      fbs::ScalarType::FLOAT,
      {4});
  program.mutate("state", "sum");
  program.end_method("add", "sum");
  program.persistent_buffer("state", {4}, /*mutated=*/false);
  program.call(
      "value",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("state")}, {"other", 1.0}},
      fbs::ScalarType::FLOAT,
      {4});
  program.end_method("read", "value");
  const std::vector<uint8_t> program_bytes = program.finish_program();
  const std::string header =
      R"({"state":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
  std::vector<uint8_t> safetensors = testing::make_safetensors(header, 16);
  const std::vector<float> initial = {1.0f, 2.0f, 3.0f, 4.0f};
  std::memcpy(safetensors.data() + safetensors.size() - 16, initial.data(), 16);
  auto host = GgmlEngineHost::create();
  auto context = host->create_ggml_context(
      std::make_shared<const Program>(
          Program::load(program_bytes.data(), program_bytes.size())),
      std::make_shared<const Package>(
          Package::load(OwnedBytes::from_vector(testing::make_zip({
              {kProgramEntry, program_bytes},
              {kSafeTensorsEntry, std::move(safetensors)},
          })))));
  auto adder = context->compile("add");
  const std::vector<float> once = {2.0f, 3.0f, 4.0f, 5.0f};
  EXPECT_EQ(run_add(*adder, 1.0f), once);
  auto reader = context->compile("read");
  EXPECT_EQ(run_read(*reader), once);
  const std::vector<float> twice = {3.0f, 4.0f, 5.0f, 6.0f};
  EXPECT_EQ(run_add(*adder, 1.0f), twice);
  EXPECT_EQ(run_read(*reader), twice);
}

// Engine-neutral program validation refuses this when the context loads.
TEST(GgmlEngineTest, RejectsMethodsBindingABufferWithDifferentShapes) {
  auto host = GgmlEngineHost::create();
  try {
    make_context(*host, make_counter_program({2, 2}));
    FAIL() << "the context accepted the program";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(
        std::string(error.what())
            .find("state 'state' has inconsistent definitions across methods"),
        std::string::npos)
        << error.what();
  }
}

void expect_compile_error(
    GgmlEngineContext& context,
    const std::string& message) {
  try {
    context.compile("forward");
    FAIL() << "compile accepted the program";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find(message), std::string::npos)
        << error.what();
  }
}

void expect_compile_error(
    const std::vector<uint8_t>& program,
    const std::string& message) {
  auto host = GgmlEngineHost::create();
  expect_compile_error(*make_context(*host, program), message);
}

struct InvalidDimOpInput {
  std::vector<int64_t> sizes;
  fbs::ScalarType dtype;
  std::optional<int64_t> dim;
  const char* error;
};

void expect_dim_op_rejections(
    const char* target,
    fbs::ScalarType output_dtype,
    const std::vector<InvalidDimOpInput>& cases) {
  for (const auto& input : cases) {
    SCOPED_TRACE(input.error);
    TestProgram program;
    program.input("x", input.dtype, input.sizes);
    std::vector<std::pair<std::string, TestArg>> args{
        {"self", std::string("x")}};
    if (input.dim) {
      args.emplace_back("dim", *input.dim);
    }
    program.call("y", target, args, output_dtype, {1});
    expect_compile_error(program.finish("y"), input.error);
  }
}

// Without activation quantization, a weight-only quantized linear runs on its
// weights dequantized to F32: its result is the exact product, where ggml's
// 8-bit activations put the GGUF one off by about 3e-2. Both GGUF and int4
// weights.
TEST(GgmlEngineTest, WeightOnlyQuantizedLinearsRunInF32WithoutActivationQuant) {
  std::vector<float> input(256);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(i % 7) / 7 - 0.3f;
  }
  // int4 weights: column c holds (c % 16) - 8, every group of 32 scaled by
  // 1/8 (fp16 0x3000).
  std::vector<uint8_t> int4(16 + 128);
  for (size_t g = 0; g < 8; ++g) {
    int4[2 * g + 1] = 0x30;
  }
  for (size_t c = 0; c < 256; c += 2) {
    int4[16 + c / 2] = static_cast<uint8_t>((c % 16) | (((c + 1) % 16) << 4));
  }
  const std::vector<uint8_t> int4_program = make_linear_program(
      "torch.ops.aten.linear.default", /*with_cache=*/false, /*affine=*/true);
  const auto int4_context = [&](GgmlEngineHost& host) {
    std::vector<uint8_t> safetensors =
        testing::make_safetensors(kQ4_0SafeTensorsHeader, int4.size());
    std::ranges::copy(int4, safetensors.end() - int4.size());
    return host.create_ggml_context(
        std::make_shared<const Program>(
            Program::load(int4_program.data(), int4_program.size())),
        std::make_shared<const Package>(
            Package::load(OwnedBytes::from_vector(testing::make_zip({
                {kProgramEntry, int4_program},
                {kSafeTensorsEntry, std::move(safetensors)},
            })))));
  };
  // make_linear_program's q4_k weights: of every 64, 32 ones then 32 twos.
  double q4_k_exact = 0;
  double int4_exact = 0;
  for (size_t i = 0; i < input.size(); ++i) {
    q4_k_exact += (i % 64 < 32 ? 1.0 : 2.0) * input[i];
    int4_exact += (static_cast<double>(i % 16) - 8) / 8 * input[i];
  }
  for (const bool gguf : {true, false}) {
    SCOPED_TRACE(gguf ? "gguf:q4_k" : "int4");
    std::vector<float> outputs;
    for (const bool allow : {true, false}) {
      auto host = GgmlEngineHost::create(
          GgmlEngineOptions{.dequantize_weight_only_for_testing = !allow});
      auto context = gguf ? make_context(*host, make_linear_program())
                          : int4_context(*host);
      auto executable = context->compile("forward");
      executable->set_input(0, input.data(), input.size(), ScalarType::Float);
      executable->execute();
      float output = 0.0f;
      executable->get_output(0, &output, 1, ScalarType::Float);
      outputs.push_back(output);
      EXPECT_EQ(
          context->materialized_constant_bytes(),
          !allow     ? 256 * sizeof(float)
              : gguf ? kQ4KBlockBytes
                     : size_t{8 * (2 + 16)});
    }
    const double exact = gguf ? q4_k_exact : int4_exact;
    if (gguf) {
      EXPECT_GT(std::abs(outputs[0] - exact), 1e-2);
    }
    EXPECT_NEAR(outputs[1], exact, 1e-5);
  }
}

TEST(GgmlEngineTest, SqrtPreservesNonFiniteValuesAndSignedZeroOnReplay) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (const size_t cached : {size_t{0}, size_t{1}}) {
    for (const bool transposed : {false, true}) {
      TestProgram program;
      program.input("x", fbs::ScalarType::FLOAT, {2, 4});
      std::string input = "x";
      if (transposed) {
        program.call(
            "xt",
            "torch.ops.aten.permute_copy.default",
            {{"self", input}, {"dims", std::vector<int64_t>{1, 0}}},
            fbs::ScalarType::FLOAT,
            {4, 2});
        input = "xt";
      }
      program.call(
          "y",
          "torch.ops.aten.sqrt.default",
          {{"self", input}},
          fbs::ScalarType::FLOAT,
          transposed ? std::vector<int64_t>{4, 2} : std::vector<int64_t>{2, 4});
      auto host = GgmlEngineHost::create(
          GgmlEngineOptions{.cpu_threads = 4, .max_cached_graphs = cached});
      auto context = make_context(*host, program.finish("y"));
      auto executable = context->compile("forward");
      for (const float scale : {1.0f, 4.0f}) {
        const std::vector<float> x{
            0.0f,
            -0.0f,
            scale * 4.0f,
            scale * 2.0f,
            inf,
            -scale,
            nan,
            scale * 9.0f};
        executable->set_input(0, x.data(), x.size(), ScalarType::Float);
        executable->execute();
        std::vector<float> y(x.size());
        executable->get_output(0, y.data(), y.size(), ScalarType::Float);
        for (size_t i = 0; i < y.size(); ++i) {
          const size_t source = transposed ? (i % 2) * 4 + i / 2 : i;
          const float expected =
              static_cast<float>(std::sqrt(static_cast<double>(x[source])));
          if (std::isnan(expected)) {
            EXPECT_TRUE(std::isnan(y[i]));
          } else {
            EXPECT_EQ(y[i], expected);
            EXPECT_EQ(std::signbit(y[i]), std::signbit(expected));
          }
        }
      }
    }
  }
}

TEST(GgmlEngineTest, SqrtRejectsUnsupportedTypes) {
  TestProgram program;
  program.input("x", fbs::ScalarType::LONG, {2, 4});
  program.call(
      "y",
      "torch.ops.aten.sqrt.default",
      {{"self", std::string("x")}},
      fbs::ScalarType::FLOAT,
      {2, 4});
  expect_compile_error(program.finish("y"), "F32");
}

// tanh of x [4, 3], or of its transpose.
std::vector<uint8_t> make_tanh_program(
    bool transposed,
    fbs::ScalarType dtype = fbs::ScalarType::FLOAT) {
  TestProgram program;
  program.input("x", dtype, {4, 3});
  std::string self = "x";
  if (transposed) {
    program.call(
        "xt",
        "torch.ops.aten.permute_copy.default",
        {{"self", std::string("x")}, {"dims", std::vector<int64_t>{1, 0}}},
        dtype,
        {3, 4});
    self = "xt";
  }
  program.call(
      "y",
      "torch.ops.aten.tanh.default",
      {{"self", self}},
      dtype,
      transposed ? std::vector<int64_t>{3, 4} : std::vector<int64_t>{4, 3});
  return program.finish("y");
}

// Within 1e-6 relative of tanh in double; NaN, +-1 and signed zero exactly.
TEST(GgmlEngineTest, TanhMatchesLibmIncludingNonFiniteValues) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const std::vector<float> x = {
      -0.0f,
      0.0f,
      1.5f,
      -2.25f,
      30.0f,
      -30.0f,
      kInf,
      -kInf,
      std::nanf(""),
      1e-20f,
      3e38f,
      0.75f};
  for (const bool transposed : {false, true}) {
    for (const size_t cached : {size_t{0}, size_t{1}}) {
      SCOPED_TRACE(std::to_string(transposed) + std::to_string(cached));
      auto host = GgmlEngineHost::create(
          GgmlEngineOptions{.max_cached_graphs = cached});
      auto context = make_context(*host, make_tanh_program(transposed));
      auto executable = context->compile("forward");
      for (const float scale : {1.0f, -0.5f}) {
        std::vector<float> input = x;
        for (float& value : input) {
          value *= scale;
        }
        executable->set_input(0, input.data(), input.size(), ScalarType::Float);
        executable->execute();
        std::vector<float> y(input.size());
        executable->get_output(0, y.data(), y.size(), ScalarType::Float);
        for (size_t i = 0; i < y.size(); ++i) {
          // y[r][c] reads x[c][r] when transposed.
          const size_t source = transposed ? (i % 4) * 3 + i / 4 : i;
          const auto expected =
              static_cast<float>(std::tanh(static_cast<double>(input[source])));
          SCOPED_TRACE(input[source]);
          if (std::isnan(expected)) {
            EXPECT_TRUE(std::isnan(y[i])) << y[i];
          } else if (std::abs(expected) == 1.0f || expected == 0.0f) {
            EXPECT_EQ(y[i], expected);
            EXPECT_EQ(std::signbit(y[i]), std::signbit(expected));
          } else {
            EXPECT_NEAR(y[i], expected, 1e-6 * std::abs(expected));
          }
        }
      }
    }
  }
}

TEST(GgmlEngineTest, RejectsIntegerTanh) {
  expect_compile_error(
      make_tanh_program(false, fbs::ScalarType::INT),
      "supports floating-point tensors only");
}

std::vector<uint8_t> make_elu_program(
    bool transposed,
    double alpha = 1.0,
    double scale = 1.0,
    double input_scale = 1.0) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {4, 3});
  std::string self = "x";
  if (transposed) {
    program.call(
        "xt",
        "torch.ops.aten.permute_copy.default",
        {{"self", std::string("x")}, {"dims", std::vector<int64_t>{1, 0}}},
        fbs::ScalarType::FLOAT,
        {3, 4});
    self = "xt";
  }
  program.call(
      "y",
      "torch.ops.aten.elu.default",
      {{"self", self},
       {"alpha", alpha},
       {"scale", scale},
       {"input_scale", input_scale}},
      fbs::ScalarType::FLOAT,
      transposed ? std::vector<int64_t>{3, 4} : std::vector<int64_t>{4, 3});
  return program.finish("y");
}

// Within 1e-6 relative of expm1 in double; NaN, -1, infinities and zero
// exactly.
TEST(GgmlEngineTest, EluMatchesExpm1IncludingNonFiniteValues) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const std::vector<float> x = {
      -0.0f,
      0.0f,
      1.5f,
      -2.25f,
      -1e-7f,
      -120.0f,
      kInf,
      -kInf,
      std::nanf(""),
      -1e-30f,
      3e38f,
      -0.75f};
  for (const bool transposed : {false, true}) {
    for (const size_t cached : {size_t{0}, size_t{1}}) {
      SCOPED_TRACE(std::to_string(transposed) + std::to_string(cached));
      auto host = GgmlEngineHost::create(
          GgmlEngineOptions{.max_cached_graphs = cached});
      auto context = make_context(*host, make_elu_program(transposed));
      auto executable = context->compile("forward");
      for (const float scale : {1.0f, -0.5f}) {
        std::vector<float> input = x;
        for (float& value : input) {
          value *= scale;
        }
        executable->set_input(0, input.data(), input.size(), ScalarType::Float);
        executable->execute();
        std::vector<float> y(input.size());
        executable->get_output(0, y.data(), y.size(), ScalarType::Float);
        for (size_t i = 0; i < y.size(); ++i) {
          // y[r][c] reads x[c][r] when transposed.
          const double v = input[transposed ? (i % 4) * 3 + i / 4 : i];
          const auto expected = static_cast<float>(v > 0 ? v : std::expm1(v));
          SCOPED_TRACE(v);
          if (std::isnan(expected)) {
            EXPECT_TRUE(std::isnan(y[i])) << y[i];
          } else if (
              std::isinf(expected) || expected == -1.0f || expected == 0.0f) {
            EXPECT_EQ(y[i], expected);
          } else {
            EXPECT_NEAR(y[i], expected, 1e-6 * std::abs(expected));
          }
        }
      }
    }
  }
}

TEST(GgmlEngineTest, RejectsEluWithOtherParameters) {
  for (const auto& [alpha, scale, input_scale] :
       {std::tuple{0.5, 1.0, 1.0},
        std::tuple{1.0, 2.0, 1.0},
        std::tuple{1.0, 1.0, 0.5}}) {
    expect_compile_error(
        make_elu_program(false, alpha, scale, input_scale),
        "supports only alpha, scale and input_scale 1");
  }
}

TEST(GgmlEngineTest, RejectsIntegerGelu) {
  TestProgram program;
  program.input("x", fbs::ScalarType::LONG, {2, 3});
  program.call(
      "y",
      "torch.ops.aten.gelu.default",
      {{"self", std::string("x")}},
      fbs::ScalarType::LONG,
      {2, 3});
  expect_compile_error(program.finish("y"), "floating-point");
}

TEST(GgmlEngineTest, RejectsUnsupportedGluBeforeExecution) {
  constexpr auto kFloat = fbs::ScalarType::FLOAT;
  expect_dim_op_rejections(
      "torch.ops.aten.glu.default",
      kFloat,
      {{{3, 5}, kFloat, std::nullopt, "even size"},
       {{}, kFloat, std::nullopt, "scalars"},
       {{2, 4}, fbs::ScalarType::HALF, std::nullopt, "float32"},
       {{0, 4}, kFloat, std::nullopt, "empty"},
       {{2, 4}, kFloat, 2, "out of range"}});
}

// exp of x [4, 3], or of its transpose.
std::vector<uint8_t> make_exp_program(
    bool transposed,
    fbs::ScalarType dtype = fbs::ScalarType::FLOAT) {
  TestProgram program;
  program.input("x", dtype, {4, 3});
  std::string self = "x";
  if (transposed) {
    program.call(
        "xt",
        "torch.ops.aten.permute_copy.default",
        {{"self", std::string("x")}, {"dims", std::vector<int64_t>{1, 0}}},
        dtype,
        {3, 4});
    self = "xt";
  }
  program.call(
      "y",
      "torch.ops.aten.exp.default",
      {{"self", self}},
      dtype,
      transposed ? std::vector<int64_t>{3, 4} : std::vector<int64_t>{4, 3});
  return program.finish("y");
}

// Within 1e-6 relative of exp in double; NaN, infinities and zero exactly.
TEST(GgmlEngineTest, ExpMatchesLibmIncludingNonFiniteValues) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const std::vector<float> x = {
      -0.0f,
      0.0f,
      1.5f,
      -2.25f,
      30.0f,
      -30.0f,
      100.0f,
      -80.0f,
      kInf,
      -kInf,
      std::nanf(""),
      1e-20f};
  for (const bool transposed : {false, true}) {
    for (const size_t cached : {size_t{0}, size_t{1}}) {
      SCOPED_TRACE(std::to_string(transposed) + std::to_string(cached));
      auto host = GgmlEngineHost::create(
          GgmlEngineOptions{.max_cached_graphs = cached});
      auto context = make_context(*host, make_exp_program(transposed));
      auto executable = context->compile("forward");
      for (const float scale : {1.0f, -0.5f}) {
        std::vector<float> input = x;
        for (float& value : input) {
          value *= scale;
        }
        executable->set_input(0, input.data(), input.size(), ScalarType::Float);
        executable->execute();
        std::vector<float> y(input.size());
        executable->get_output(0, y.data(), y.size(), ScalarType::Float);
        for (size_t i = 0; i < y.size(); ++i) {
          // y[r][c] reads x[c][r] when transposed.
          const size_t source = transposed ? (i % 4) * 3 + i / 4 : i;
          const auto expected =
              static_cast<float>(std::exp(static_cast<double>(input[source])));
          SCOPED_TRACE(input[source]);
          if (std::isnan(expected)) {
            EXPECT_TRUE(std::isnan(y[i])) << y[i];
          } else if (std::isinf(expected) || expected == 0.0f) {
            EXPECT_EQ(y[i], expected);
            EXPECT_EQ(std::signbit(y[i]), std::signbit(expected));
          } else {
            EXPECT_NEAR(y[i], expected, 1e-6 * std::abs(expected));
          }
        }
      }
    }
  }
}

// The Half or BFloat16 bits of x, which must be exact in that dtype.
uint16_t to_16_bit(float x, fbs::ScalarType dtype) {
  uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if (dtype == fbs::ScalarType::BFLOAT16) {
    return static_cast<uint16_t>(bits >> 16);
  }
  const auto sign = static_cast<uint16_t>((bits >> 16) & 0x8000);
  if (std::isnan(x)) {
    return sign | 0x7E00;
  }
  if (std::isinf(x)) {
    return sign | 0x7C00;
  }
  if (x == 0.0f) {
    return sign;
  }
  const uint32_t exponent = ((bits >> 23) & 0xFF) - 127 + 15;
  return static_cast<uint16_t>(
      sign | (exponent << 10) | ((bits >> 13) & 0x3FF));
}

// Within one unit in the last place of exp in double, overflowing to infinity
// and underflowing to zero at the range of each dtype.
TEST(GgmlEngineTest, ExpOfHalfAndBFloat16) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  struct Case {
    fbs::ScalarType dtype;
    ScalarType runtime_dtype;
    // Each exact in dtype.
    std::vector<float> x;
    // The smallest exp that rounds to infinity in dtype.
    float overflow;
    float epsilon;
    float min_subnormal;
  };
  const std::vector<Case> cases = {
      {fbs::ScalarType::HALF,
       ScalarType::Half,
       {-0.0f,
        0.0f,
        1.5f,
        -2.25f,
        0.75f,
        -8.0f,
        11.0f,
        12.0f,
        -20.0f,
        kInf,
        -kInf,
        std::nanf("")},
       65520.0f,
       0x1p-10f,
       0x1p-24f},
      {fbs::ScalarType::BFLOAT16,
       ScalarType::BFloat16,
       {-0.0f,
        0.0f,
        1.5f,
        -2.25f,
        -8.0f,
        80.0f,
        100.0f,
        -80.0f,
        -110.0f,
        kInf,
        -kInf,
        std::nanf("")},
       std::numeric_limits<float>::max(),
       0x1p-7f,
       0x1p-133f},
  };
  for (const Case& test_case : cases) {
    for (const bool transposed : {false, true}) {
      SCOPED_TRACE(
          std::to_string(static_cast<int>(test_case.dtype)) +
          std::to_string(transposed));
      auto host = GgmlEngineHost::create();
      auto context =
          make_context(*host, make_exp_program(transposed, test_case.dtype));
      auto executable = context->compile("forward");
      std::vector<uint16_t> input(test_case.x.size());
      std::ranges::transform(
          test_case.x, input.begin(), [&test_case](float value) {
            return to_16_bit(value, test_case.dtype);
          });
      executable->set_input(
          0, input.data(), input.size(), test_case.runtime_dtype);
      executable->execute();
      std::vector<float> y(input.size());
      executable->get_output(0, y.data(), y.size(), ScalarType::Float);
      for (size_t i = 0; i < y.size(); ++i) {
        // y[r][c] reads x[c][r] when transposed.
        const size_t source = transposed ? (i % 4) * 3 + i / 4 : i;
        const double expected =
            std::exp(static_cast<double>(test_case.x[source]));
        SCOPED_TRACE(test_case.x[source]);
        if (std::isnan(expected)) {
          EXPECT_TRUE(std::isnan(y[i])) << y[i];
        } else if (expected >= test_case.overflow) {
          EXPECT_EQ(y[i], kInf);
        } else {
          EXPECT_NEAR(
              y[i],
              expected,
              test_case.epsilon * expected + test_case.min_subnormal);
        }
      }
    }
  }
}

TEST(GgmlEngineTest, RejectsIntegerExp) {
  for (const fbs::ScalarType dtype :
       {fbs::ScalarType::INT, fbs::ScalarType::LONG}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    expect_compile_error(
        make_exp_program(false, dtype), "supports floating-point tensors only");
  }
}

TEST(GgmlEngineTest, RejectsUserInputMutation) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {2, 3});
  program.call(
      "doubled",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("x")}, {"other", std::string("x")}},
      fbs::ScalarType::FLOAT,
      {2, 3});
  expect_compile_error(
      program.finish("doubled", fbs::OutputKind::USER_INPUT_MUTATION, "x"),
      "user input mutation");
}

TEST(GgmlEngineTest, RejectsCustomSdpaDropout) {
  TestProgram program;
  program.input("query", fbs::ScalarType::FLOAT, {1, 2, 2, 8});
  program.buffer("key", {1, 8, 2, 8});
  program.buffer("value", {1, 8, 2, 8});
  program.call(
      "attention",
      "torch.ops.llama.custom_sdpa.default",
      {{"query", std::string("query")},
       {"key", std::string("key")},
       {"value", std::string("value")},
       {"start_pos", int64_t{0}},
       {"dropout_p", 0.5}},
      fbs::ScalarType::FLOAT,
      {1, 2, 2, 8});
  expect_compile_error(program.finish("attention"), "dropout");
}

// conv2d of a [1, 2, 4, 4] input with [2, 2, 3, 3] weights.
std::vector<uint8_t> make_convolution_program(
    const std::vector<int64_t>& bias_shape,
    const std::vector<int64_t>& stride) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {1, 2, 4, 4});
  program.input("w", fbs::ScalarType::FLOAT, {2, 2, 3, 3});
  program.input("b", fbs::ScalarType::FLOAT, bias_shape);
  program.call(
      "y",
      "torch.ops.aten.convolution.default",
      {{"input", std::string("x")},
       {"weight", std::string("w")},
       {"bias", std::string("b")},
       {"stride", stride},
       {"padding", std::vector<int64_t>{1, 1}},
       {"dilation", std::vector<int64_t>{1, 1}}},
      fbs::ScalarType::FLOAT,
      {1, 2, 4, 4});
  return program.finish("y");
}

TEST(GgmlEngineTest, RejectsMalformedConvolutionAndBatchNorm) {
  auto host = GgmlEngineHost::create();
  EXPECT_NO_THROW(make_context(*host, make_convolution_program({2}, {1, 1}))
                      ->compile("forward"));
  expect_compile_error(make_convolution_program({3}, {1, 1}), "bias");
  expect_compile_error(make_convolution_program({2}, {-1, 1}), "stride");

  TestProgram norm;
  norm.input("x", fbs::ScalarType::FLOAT, {1, 2, 4, 4});
  norm.input("mean", fbs::ScalarType::FLOAT, {3});
  norm.input("var", fbs::ScalarType::FLOAT, {2});
  norm.call(
      "y",
      "torch.ops.aten._native_batch_norm_legit_no_training.default",
      {{"input", std::string("x")},
       {"weight", std::monostate{}},
       {"bias", std::monostate{}},
       {"running_mean", std::string("mean")},
       {"running_var", std::string("var")}},
      fbs::ScalarType::FLOAT,
      {1, 2, 4, 4});
  expect_compile_error(norm.finish("y"), "one value per channel");
}

// m = 2 * x, or x times a tensor of twos, is a reusable attention mask; an
// in-place write to head 1 of m between two attention ops must reach the
// second one.
void expect_write_to_cached_mask_reaches_later_attention(bool tensor_factor) {
  TestProgram program;
  program.input("q", fbs::ScalarType::FLOAT, {1, 2, 3, 8});
  program.input("k", fbs::ScalarType::FLOAT, {1, 2, 8, 8});
  program.input("v", fbs::ScalarType::FLOAT, {1, 2, 8, 8});
  program.input("x", fbs::ScalarType::FLOAT, {1, 2, 3, 8});
  program.input("row", fbs::ScalarType::FLOAT, {1, 1, 3, 8});
  if (tensor_factor) {
    program.input("twos", fbs::ScalarType::FLOAT, {1, 2, 3, 8});
  }
  program.call(
      "m",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("x")},
       {"other", tensor_factor ? TestArg(std::string("twos")) : TestArg(2.0)}},
      fbs::ScalarType::FLOAT,
      {1, 2, 3, 8});
  const std::vector<std::pair<std::string, TestArg>> attention = {
      {"query", std::string("q")},
      {"key", std::string("k")},
      {"value", std::string("v")},
      {"attn_mask", std::string("m")}};
  program.call(
      "before",
      "torch.ops.aten.scaled_dot_product_attention.default",
      attention,
      fbs::ScalarType::FLOAT,
      {1, 2, 3, 8});
  program.call(
      "written",
      "torch.ops.llama.update_cache.default",
      {{"value", std::string("row")},
       {"cache", std::string("m")},
       {"start_pos", int64_t{1}}},
      fbs::ScalarType::FLOAT,
      {1, 1, 3, 8});
  program.call(
      "after",
      "torch.ops.aten.scaled_dot_product_attention.default",
      attention,
      fbs::ScalarType::FLOAT,
      {1, 2, 3, 8});
  program.call(
      "difference",
      "torch.ops.aten.sub.Tensor",
      {{"self", std::string("after")}, {"other", std::string("before")}},
      fbs::ScalarType::FLOAT,
      {1, 2, 3, 8});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("difference"));
  auto executable = context->compile("forward");
  std::vector<float> q(48), kv(128), x(48, 0.0f);
  for (size_t i = 0; i < kv.size(); ++i) {
    kv[i] = static_cast<float>(i % 7) * 0.25f;
  }
  std::fill(q.begin(), q.end(), 0.5f);
  // Key 0 of head 1 becomes masked out for every query after the write.
  std::vector<float> row(24, 0.0f);
  for (size_t query = 0; query < 3; ++query) {
    row[query * 8] = -1e4f;
  }
  executable->set_input(0, q.data(), q.size(), ScalarType::Float);
  executable->set_input(1, kv.data(), kv.size(), ScalarType::Float);
  executable->set_input(2, kv.data(), kv.size(), ScalarType::Float);
  executable->set_input(3, x.data(), x.size(), ScalarType::Float);
  executable->set_input(4, row.data(), row.size(), ScalarType::Float);
  const std::vector<float> twos(48, 2.0f);
  if (tensor_factor) {
    executable->set_input(5, twos.data(), twos.size(), ScalarType::Float);
  }
  executable->execute();
  std::vector<float> difference(48);
  executable->get_output(
      0, difference.data(), difference.size(), ScalarType::Float);
  const auto max_abs = [&](size_t head) {
    float result = 0.0f;
    for (size_t i = head * 24; i < (head + 1) * 24; ++i) {
      result = std::max(result, std::abs(difference[i]));
    }
    return result;
  };
  EXPECT_EQ(max_abs(0), 0.0f);
  EXPECT_GT(max_abs(1), 1e-2f);
}

TEST(GgmlEngineTest, WriteToCachedMaskReachesLaterAttention) {
  expect_write_to_cached_mask_reaches_later_attention(/*tensor_factor=*/false);
}

TEST(GgmlEngineTest, WriteToCachedProductMaskReachesLaterAttention) {
  expect_write_to_cached_mask_reaches_later_attention(/*tensor_factor=*/true);
}

TEST(GgmlEngineTest, ReleasesMutableBufferWithItsExecutable) {
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  auto context = make_context(
      *host,
      make_linear_program(
          "torch.ops.aten.linear.default", /*with_cache=*/true));
  auto executable = context->compile("forward");
  executable.reset();
  EXPECT_NO_THROW(context->compile("forward"));
}

TEST(GgmlEngineTest, ReadBeforeInPlaceWriteSeesOldValue) {
  for (const bool view : {false, true}) {
    SCOPED_TRACE(view);
    auto host = GgmlEngineHost::create();
    auto context = make_context(*host, make_cache_update_program(3, view));
    auto executable = context->compile("forward");
    const std::vector<float> value(8, 1.0f);
    std::vector<float> old(64);
    for (const float expected_sum : {0.0f, 8.0f}) {
      executable->set_input(0, value.data(), value.size(), ScalarType::Float);
      executable->execute();
      executable->get_output(0, old.data(), old.size(), ScalarType::Float);
      EXPECT_EQ(std::accumulate(old.begin(), old.end(), 0.0f), expected_sum);
    }
  }
}

// Each step returns prev + x, then sets prev to cur and cur to 2 * x, so prev
// must take cur's value from before the step, whether prev's new value is
// computed from cur or is cur itself.
TEST(GgmlEngineTest, WriteBacksReadBuffersBeforeAnyIsOverwritten) {
  for (const bool alias : {false, true}) {
    SCOPED_TRACE(alias);
    TestProgram program;
    program.input("x", fbs::ScalarType::FLOAT, {4});
    program.buffer("cur", {4});
    program.buffer("prev", {4});
    program.call(
        "out",
        "torch.ops.aten.add.Tensor",
        {{"self", std::string("prev")}, {"other", std::string("x")}},
        fbs::ScalarType::FLOAT,
        {4});
    program.call(
        "next_cur",
        "torch.ops.aten.mul.Tensor",
        {{"self", std::string("x")}, {"other", 2.0}},
        fbs::ScalarType::FLOAT,
        {4});
    program.mutate("cur", "next_cur");
    if (alias) {
      program.mutate("prev", "cur");
    } else {
      program.call(
          "next_prev",
          "torch.ops.aten.mul.Tensor",
          {{"self", std::string("cur")}, {"other", 1.0}},
          fbs::ScalarType::FLOAT,
          {4});
      program.mutate("prev", "next_prev");
    }
    auto host = GgmlEngineHost::create();
    auto context = make_context(*host, program.finish("out"));
    auto executable = context->compile("forward");
    const std::vector<float> x(4, 1.0f);
    std::vector<float> out(4);
    for (const float expected : {1.0f, 1.0f, 3.0f}) {
      executable->set_input(0, x.data(), x.size(), ScalarType::Float);
      executable->execute();
      executable->get_output(0, out.data(), out.size(), ScalarType::Float);
      EXPECT_EQ(out, std::vector<float>(4, expected));
    }
  }
}

// A *_copy view of a buffer, returned as an output, keeps the buffer's value
// from before the step's write-back.
TEST(GgmlEngineTest, CopyingViewsOfABufferKeepTheOldValue) {
  struct View {
    const char* target;
    std::pair<std::string, TestArg> arg;
    std::vector<int64_t> shape;
  };
  const std::vector<View> views = {
      {"torch.ops.aten.view_copy.default",
       {"size", std::vector<int64_t>{8}},
       {8}},
      {"torch.ops.aten.squeeze_copy.dims",
       {"dim", std::vector<int64_t>{0}},
       {8}},
      {"torch.ops.aten.unsqueeze_copy.default", {"dim", int64_t{0}}, {1, 1, 8}},
  };
  for (const View& view : views) {
    SCOPED_TRACE(view.target);
    TestProgram program;
    program.input("x", fbs::ScalarType::FLOAT, {1, 8});
    program.buffer("state", {1, 8});
    program.call(
        "old",
        view.target,
        {{"self", std::string("state")}, view.arg},
        fbs::ScalarType::FLOAT,
        view.shape);
    program.call(
        "next",
        "torch.ops.aten.add.Tensor",
        {{"self", std::string("state")}, {"other", std::string("x")}},
        fbs::ScalarType::FLOAT,
        {1, 8});
    program.mutate("state", "next");
    auto host = GgmlEngineHost::create();
    auto context = make_context(*host, program.finish("old"));
    auto executable = context->compile("forward");
    const std::vector<float> x(8, 1.0f);
    std::vector<float> old(8);
    for (const float expected_sum : {0.0f, 8.0f}) {
      executable->set_input(0, x.data(), x.size(), ScalarType::Float);
      executable->execute();
      executable->get_output(0, old.data(), old.size(), ScalarType::Float);
      EXPECT_EQ(std::accumulate(old.begin(), old.end(), 0.0f), expected_sum);
    }
  }
}

// Rows [3, 4) of an F16 cache = (2 * x or a buffer) cast to F16. The CPY into
// the cache converts a fresh source itself, but a buffer could change before
// the write, so its cast stays.
TEST(GgmlEngineTest, Fp16CacheUpdateSkipsCastOfFreshSource) {
  const auto run = [](const char* rows, std::vector<float>& cache) {
    TestProgram program;
    program.input("x", fbs::ScalarType::FLOAT, {1, 1, 2, 4});
    program.buffer("state", {1, 1, 2, 4});
    program.buffer("cache", {1, 8, 2, 4}, fbs::ScalarType::HALF);
    program.call(
        "doubled",
        "torch.ops.aten.mul.Tensor",
        {{"self", std::string("x")}, {"other", 2.0}},
        fbs::ScalarType::FLOAT,
        {1, 1, 2, 4});
    program.call(
        "half",
        "torch.ops.aten._to_copy.default",
        {{"self", std::string(rows)}},
        fbs::ScalarType::HALF,
        {1, 1, 2, 4});
    program.call(
        "updated",
        "torch.ops.llama.update_cache.default",
        {{"value", std::string("half")},
         {"cache", std::string("cache")},
         {"start_pos", int64_t{3}}},
        fbs::ScalarType::HALF,
        {1, 1, 2, 4});
    program.call(
        "result",
        "torch.ops.aten._to_copy.default",
        {{"self", std::string("cache")}},
        fbs::ScalarType::FLOAT,
        {1, 8, 2, 4});
    auto host =
        GgmlEngineHost::create(GgmlEngineOptions{.print_graph_ops = true});
    auto context = make_context(*host, program.finish("result"));
    auto executable = context->compile("forward");
    const std::vector<float> x(8, 1.0f / 3);
    executable->set_input(0, x.data(), x.size(), ScalarType::Float);
    ::testing::internal::CaptureStderr();
    executable->execute();
    const std::string ops = ::testing::internal::GetCapturedStderr();
    executable->get_output(0, cache.data(), cache.size(), ScalarType::Float);
    const size_t cpy = ops.find(" CPY=");
    return cpy == std::string::npos ? -1 : std::stoi(ops.substr(cpy + 5));
  };
  std::vector<float> cache(64);
  const int fresh_copies = run("doubled", cache);
  for (size_t i = 0; i < cache.size(); ++i) {
    SCOPED_TRACE(i);
    // 2 / 3 rounded to F16.
    EXPECT_EQ(cache[i], i / 8 == 3 ? 1365.0f / 2048 : 0.0f);
  }
  EXPECT_EQ(run("state", cache), fresh_copies + 1);
}

// --flash_attention: auto and on lower attention to one flash_attn_ext; off to
// the attention without it (two mul_mats around a masked soft_max).
TEST(GgmlEngineTest, FlashAttentionOptionSelectsTheAttentionLowering) {
  const auto run = [](GgmlFlashAttention mode, std::vector<float>& out) {
    TestProgram program;
    program.input("q", fbs::ScalarType::FLOAT, {1, 2, 3, 8});
    program.input("k", fbs::ScalarType::FLOAT, {1, 2, 5, 8});
    program.input("v", fbs::ScalarType::FLOAT, {1, 2, 5, 8});
    program.call(
        "attended",
        "torch.ops.aten.scaled_dot_product_attention.default",
        {{"query", std::string("q")},
         {"key", std::string("k")},
         {"value", std::string("v")},
         {"is_causal", BoolValue{true}}},
        fbs::ScalarType::FLOAT,
        {1, 2, 3, 8});
    // F32 keys and values reach flash attention, so both lowerings attend in
    // F32.
    auto host = GgmlEngineHost::create(GgmlEngineOptions{
        .print_graph_ops = true,
        .f32_attention_kv_for_testing = true,
        .flash_attention = mode});
    auto context = make_context(*host, program.finish("attended"));
    auto executable = context->compile("forward");
    for (size_t input = 0; input < 3; ++input) {
      const size_t n = input == 0 ? 48 : 80;
      std::vector<float> x(n);
      for (size_t i = 0; i < n; ++i) {
        x[i] = static_cast<float>((i * 7 + input * 3) % 11) / 8.0f - 0.6f;
      }
      executable->set_input(input, x.data(), x.size(), ScalarType::Float);
    }
    ::testing::internal::CaptureStderr();
    executable->execute();
    const std::string ops = ::testing::internal::GetCapturedStderr();
    out.resize(48);
    executable->get_output(0, out.data(), out.size(), ScalarType::Float);
    const auto count = [&](const std::string& op) {
      const size_t at = ops.find(" " + op + "=");
      return at == std::string::npos
          ? 0
          : std::stoi(ops.substr(at + op.size() + 2));
    };
    return std::array<int, 3>{
        count("FLASH_ATTN_EXT"), count("SOFT_MAX"), count("MUL_MAT")};
  };
  std::vector<float> automatic, on, off;
  const auto automatic_ops = run(GgmlFlashAttention::Auto, automatic);
  EXPECT_EQ(automatic_ops, (std::array<int, 3>{1, 0, 0}));
  EXPECT_EQ(run(GgmlFlashAttention::On, on), automatic_ops);
  EXPECT_EQ(on, automatic);
  EXPECT_EQ(run(GgmlFlashAttention::Off, off), (std::array<int, 3>{0, 1, 2}));
  for (size_t i = 0; i < off.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_NEAR(off[i], on[i], 1e-5f);
  }
}

// A prepared executable and the method's own load the context's constants
// once, as the methods of one context do (the engine contract checks that
// they compute alike).
TEST(GgmlEngineTest, PreparedExecutablesShareTheContextConstants) {
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  auto context = make_context(*host, make_linear_program());
  auto plain = context->compile("forward");
  PreparedExecutable prepared = context->prepare("forward", MethodRewrite{});
  EXPECT_EQ(context->materialized_constant_bytes(), kQ4KBlockBytes);
}

TEST(GgmlEngineTest, RejectsDtypesGgmlCannotConvert) {
  for (const fbs::ScalarType dtype :
       {fbs::ScalarType::BYTE,
        fbs::ScalarType::CHAR,
        fbs::ScalarType::SHORT,
        fbs::ScalarType::DOUBLE}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    TestProgram program;
    program.input("x", dtype, {2, 3});
    program.call(
        "y",
        "torch.ops.aten._to_copy.default",
        {{"self", std::string("x")}},
        fbs::ScalarType::FLOAT,
        {2, 3});
    auto host = GgmlEngineHost::create();
    auto context = make_context(*host, program.finish("y"));
    try {
      context->compile("forward");
      FAIL() << "compile accepted a dtype ggml cannot convert";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(
          std::string(error.what()).find("unsupported tensor dtype"),
          std::string::npos)
          << error.what();
    }
  }
}

// rms_norm of x = 2 with a Half weight of 0.5 gives 0.5, for a Half or a
// Float x.
TEST(GgmlEngineTest, RmsNormWithAHalfWeight) {
  for (const bool half_input : {true, false}) {
    SCOPED_TRACE(half_input);
    const fbs::ScalarType dtype =
        half_input ? fbs::ScalarType::HALF : fbs::ScalarType::FLOAT;
    TestProgram program;
    program.input("x", dtype, {2, 16});
    program.input("w", fbs::ScalarType::HALF, {16});
    program.call(
        "y",
        "torch.ops.aten.rms_norm.default",
        {{"input", std::string("x")},
         {"normalized_shape", std::vector<int64_t>{16}},
         {"weight", std::string("w")},
         {"eps", 1e-6}},
        dtype,
        {2, 16});
    auto host = GgmlEngineHost::create();
    auto context = make_context(*host, program.finish("y"));
    auto executable = context->compile("forward");
    // IEEE half bit patterns of 2.0 and 0.5.
    const std::vector<uint16_t> half_x(32, 0x4000);
    const std::vector<float> float_x(32, 2.0f);
    const std::vector<uint16_t> w(16, 0x3800);
    if (half_input) {
      executable->set_input(0, half_x.data(), 32, ScalarType::Half);
    } else {
      executable->set_input(0, float_x.data(), 32, ScalarType::Float);
    }
    executable->set_input(1, w.data(), w.size(), ScalarType::Half);
    executable->execute();
    std::vector<float> y(32);
    executable->get_output(0, y.data(), y.size(), ScalarType::Float);
    for (const float element : y) {
      EXPECT_NEAR(element, 0.5f, 1e-3f);
    }
  }
}

// x = 1, w = 1 and b = 0.5, all Half, so each output is 4.5.
TEST(GgmlEngineTest, HalfLinearAddsAHalfBias) {
  TestProgram program;
  program.input("x", fbs::ScalarType::HALF, {1, 4});
  program.input("w", fbs::ScalarType::HALF, {2, 4});
  program.input("b", fbs::ScalarType::HALF, {2});
  program.call(
      "y",
      "torch.ops.aten.linear.default",
      {{"input", std::string("x")},
       {"weight", std::string("w")},
       {"bias", std::string("b")}},
      fbs::ScalarType::HALF,
      {1, 2});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("y"));
  auto executable = context->compile("forward");
  // IEEE half bit patterns of 1.0 and 0.5.
  const std::vector<uint16_t> x(4, 0x3C00);
  const std::vector<uint16_t> w(8, 0x3C00);
  const std::vector<uint16_t> b(2, 0x3800);
  executable->set_input(0, x.data(), x.size(), ScalarType::Half);
  executable->set_input(1, w.data(), w.size(), ScalarType::Half);
  executable->set_input(2, b.data(), b.size(), ScalarType::Half);
  executable->execute();
  std::vector<float> y(2);
  executable->get_output(0, y.data(), y.size(), ScalarType::Float);
  EXPECT_EQ(y, std::vector<float>(2, 4.5f));
}

// make_context's Q4_K weight against a Half input of 1s, as in
// ExecutesPackedQ4KLinear.
TEST(GgmlEngineTest, Q4KLinearOfAHalfInput) {
  TestProgram program;
  program.q4_k_weight("weight");
  program.input("x", fbs::ScalarType::HALF, {1, 256});
  program.call(
      "y",
      "torch.ops.aten.linear.default",
      {{"input", std::string("x")}, {"weight", std::string("weight")}},
      fbs::ScalarType::HALF,
      {1, 1});
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  auto context = make_context(*host, program.finish("y"));
  auto executable = context->compile("forward");
  // The IEEE half bit pattern of 1.0.
  const std::vector<uint16_t> x(256, 0x3C00);
  executable->set_input(0, x.data(), x.size(), ScalarType::Half);
  executable->execute();
  float y = 0.0f;
  executable->get_output(0, &y, 1, ScalarType::Float);
  EXPECT_NEAR(y, 128.0f * 1.0f + 128.0f * 2.0f, 0.5f);
}

TEST(GgmlEngineTest, RejectsKvCacheUpdateOutsideCache) {
  auto host = GgmlEngineHost::create();
  EXPECT_NO_THROW(
      make_context(*host, make_cache_update_program(7))->compile("forward"));
  for (const int64_t start :
       {int64_t{8}, int64_t{-1}, std::numeric_limits<int64_t>::max()}) {
    SCOPED_TRACE(start);
    EXPECT_THROW(
        make_context(*host, make_cache_update_program(start))
            ->compile("forward"),
        std::runtime_error);
  }
}

TEST(GgmlEngineTest, RejectsCustomSdpaStartOutsideCache) {
  for (const auto& [start, valid] :
       {std::pair{int64_t{6}, true},
        std::pair{int64_t{7}, false},
        std::pair{int64_t{-1}, false}}) {
    SCOPED_TRACE(start);
    TestProgram program;
    program.input("query", fbs::ScalarType::FLOAT, {1, 2, 2, 8});
    program.buffer("key", {1, 8, 2, 8});
    program.buffer("value", {1, 8, 2, 8});
    program.call(
        "attention",
        "torch.ops.llama.custom_sdpa.default",
        {{"query", std::string("query")},
         {"key", std::string("key")},
         {"value", std::string("value")},
         {"start_pos", start}},
        fbs::ScalarType::FLOAT,
        {1, 2, 2, 8});
    auto host = GgmlEngineHost::create();
    auto context = make_context(*host, program.finish("attention"));
    if (valid) {
      EXPECT_NO_THROW(context->compile("forward"));
    } else {
      EXPECT_THROW(context->compile("forward"), std::runtime_error);
    }
  }
}

// With a mask, custom_sdpa attends the whole cache whatever start_pos is. The
// query is zero, so each output is the mean of the value rows the mask leaves
// open, rows 0 to 3, where row r holds r.
TEST(GgmlEngineTest, MaskedCustomSdpaAttendsTheWholeCache) {
  TestProgram program;
  program.input("query", fbs::ScalarType::FLOAT, {1, 1, 2, 8});
  program.input("key", fbs::ScalarType::FLOAT, {1, 8, 2, 8});
  program.input("value", fbs::ScalarType::FLOAT, {1, 8, 2, 8});
  program.input("mask", fbs::ScalarType::FLOAT, {1, 8});
  program.call(
      "attention",
      "torch.ops.llama.custom_sdpa.default",
      {{"query", std::string("query")},
       {"key", std::string("key")},
       {"value", std::string("value")},
       {"start_pos", int64_t{0}},
       {"attn_mask", std::string("mask")}},
      fbs::ScalarType::FLOAT,
      {1, 1, 2, 8});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("attention"));
  auto executable = context->compile("forward");
  const std::vector<float> query(16, 0.0f);
  const std::vector<float> key(128, 0.0f);
  std::vector<float> value(128);
  for (size_t i = 0; i < value.size(); ++i) {
    value[i] = static_cast<float>(i / 16);
  }
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<float> mask = {
      0.0f, 0.0f, 0.0f, 0.0f, -inf, -inf, -inf, -inf};
  executable->set_input(0, query.data(), query.size(), ScalarType::Float);
  executable->set_input(1, key.data(), key.size(), ScalarType::Float);
  executable->set_input(2, value.data(), value.size(), ScalarType::Float);
  executable->set_input(3, mask.data(), mask.size(), ScalarType::Float);
  executable->execute();
  std::vector<float> output(16);
  executable->get_output(0, output.data(), output.size(), ScalarType::Float);
  for (const float element : output) {
    EXPECT_NEAR(element, 1.5f, 1e-5f);
  }
}

// A Half query of 1s against Half caches whose row 1 holds keys of 0.25 and
// values of 1, other rows 0: at start_pos 1 with scale 1, each output is
// sigmoid(8 * 0.25).
TEST(GgmlEngineTest, CustomSdpaReadsAHalfQuery) {
  TestProgram program;
  program.input("query", fbs::ScalarType::HALF, {1, 1, 2, 8});
  program.input("key", fbs::ScalarType::HALF, {1, 8, 2, 8});
  program.input("value", fbs::ScalarType::HALF, {1, 8, 2, 8});
  program.call(
      "attention",
      "torch.ops.llama.custom_sdpa.default",
      {{"query", std::string("query")},
       {"key", std::string("key")},
       {"value", std::string("value")},
       {"start_pos", int64_t{1}},
       {"scale", 1.0}},
      fbs::ScalarType::HALF,
      {1, 1, 2, 8});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("attention"));
  auto executable = context->compile("forward");
  // IEEE half bit patterns of 1.0 and 0.25.
  constexpr uint16_t kOne = 0x3C00;
  constexpr uint16_t kQuarter = 0x3400;
  const std::vector<uint16_t> query(16, kOne);
  std::vector<uint16_t> key(128, 0);
  std::vector<uint16_t> value(128, 0);
  std::fill_n(key.begin() + 16, 16, kQuarter);
  std::fill_n(value.begin() + 16, 16, kOne);
  executable->set_input(0, query.data(), query.size(), ScalarType::Half);
  executable->set_input(1, key.data(), key.size(), ScalarType::Half);
  executable->set_input(2, value.data(), value.size(), ScalarType::Half);
  executable->execute();
  std::vector<float> output(16);
  executable->get_output(0, output.data(), output.size(), ScalarType::Float);
  for (const float element : output) {
    EXPECT_NEAR(element, 0.8808f, 1e-2f);
  }
}

TEST(GgmlEngineTest, RejectsCustomSdpaIncompatibleShapes) {
  struct Shapes {
    std::vector<int64_t> query;
    std::vector<int64_t> key;
    std::vector<int64_t> value;
    bool valid;
  };
  // After the valid case: head dim, batch, query heads that are not a
  // multiple of the KV heads, and a value cache shaped unlike the key cache.
  const std::vector<Shapes> cases = {
      {{1, 2, 2, 8}, {1, 8, 2, 8}, {1, 8, 2, 8}, true},
      {{1, 2, 2, 8}, {1, 8, 2, 4}, {1, 8, 2, 4}, false},
      {{2, 2, 2, 8}, {1, 8, 2, 8}, {1, 8, 2, 8}, false},
      {{1, 2, 3, 8}, {1, 8, 2, 8}, {1, 8, 2, 8}, false},
      {{1, 2, 2, 8}, {1, 8, 2, 8}, {1, 8, 1, 8}, false},
  };
  for (size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(i);
    TestProgram program;
    program.input("query", fbs::ScalarType::FLOAT, cases[i].query);
    program.buffer("key", cases[i].key);
    program.buffer("value", cases[i].value);
    program.call(
        "attention",
        "torch.ops.llama.custom_sdpa.default",
        {{"query", std::string("query")},
         {"key", std::string("key")},
         {"value", std::string("value")},
         {"start_pos", int64_t{0}}},
        fbs::ScalarType::FLOAT,
        cases[i].query);
    auto host = GgmlEngineHost::create();
    auto context = make_context(*host, program.finish("attention"));
    if (cases[i].valid) {
      EXPECT_NO_THROW(context->compile("forward"));
    } else {
      EXPECT_THROW(context->compile("forward"), std::runtime_error);
    }
  }
}

// softmax(q k^T / sqrt(D)) v over cache rows [0, keys) for every query, with
// query head h reading KV head h / (H / Hkv). q is [T, H, D]; k and v are
// [S, Hkv, D].
std::vector<float> reference_custom_sdpa(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    int64_t heads,
    int64_t kv_heads,
    int64_t dim,
    int64_t keys) {
  std::vector<float> out(q.size());
  for (int64_t row = 0; row < static_cast<int64_t>(q.size()) / dim; ++row) {
    const float* query = &q[row * dim];
    const int64_t kv = row % heads / (heads / kv_heads);
    std::vector<double> weights(keys);
    for (int64_t s = 0; s < keys; ++s) {
      weights[s] = std::exp(
          std::inner_product(
              query, query + dim, &k[(s * kv_heads + kv) * dim], 0.0) /
          std::sqrt(static_cast<double>(dim)));
    }
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    for (int64_t d = 0; d < dim; ++d) {
      double sum = 0.0;
      for (int64_t s = 0; s < keys; ++s) {
        sum += weights[s] * v[(s * kv_heads + kv) * dim + d];
      }
      out[row * dim + d] = static_cast<float>(sum / total);
    }
  }
  return out;
}

TEST(GgmlEngineTest, CustomSdpaMatchesReferenceWithoutMask) {
  constexpr int64_t kHeads = 4;
  constexpr int64_t kKvHeads = 2;
  constexpr int64_t kDim = 8;
  constexpr int64_t kCache = 8;
  // A decode step and a two-token prefill, both past the start of the cache.
  for (const auto& [tokens, start] :
       {std::pair{int64_t{1}, int64_t{3}}, std::pair{int64_t{2}, int64_t{2}}}) {
    SCOPED_TRACE(tokens);
    TestProgram program;
    program.input("query", fbs::ScalarType::FLOAT, {1, tokens, kHeads, kDim});
    program.input("key", fbs::ScalarType::FLOAT, {1, kCache, kKvHeads, kDim});
    program.input("value", fbs::ScalarType::FLOAT, {1, kCache, kKvHeads, kDim});
    program.call(
        "attention",
        "torch.ops.llama.custom_sdpa.default",
        {{"query", std::string("query")},
         {"key", std::string("key")},
         {"value", std::string("value")},
         {"start_pos", start}},
        fbs::ScalarType::FLOAT,
        {1, tokens, kHeads, kDim});
    auto host = GgmlEngineHost::create();
    auto context = make_context(*host, program.finish("attention"));
    auto executable = context->compile("forward");
    std::vector<float> q(tokens * kHeads * kDim);
    std::vector<float> k(kCache * kKvHeads * kDim);
    std::vector<float> v(k.size());
    for (size_t i = 0; i < q.size(); ++i) {
      q[i] = static_cast<float>(i * 5 % 7) / 7.0f - 0.5f;
    }
    for (size_t i = 0; i < k.size(); ++i) {
      k[i] = static_cast<float>(i * 3 % 11) / 11.0f - 0.5f;
      v[i] = static_cast<float>(i % 13);
    }
    executable->set_input(0, q.data(), q.size(), ScalarType::Float);
    executable->set_input(1, k.data(), k.size(), ScalarType::Float);
    executable->set_input(2, v.data(), v.size(), ScalarType::Float);
    executable->execute();
    std::vector<float> out(q.size());
    executable->get_output(0, out.data(), out.size(), ScalarType::Float);
    const std::vector<float> expected =
        reference_custom_sdpa(q, k, v, kHeads, kKvHeads, kDim, start + tokens);
    for (size_t i = 0; i < out.size(); ++i) {
      EXPECT_NEAR(out[i], expected[i], 1e-3f) << i;
    }
  }
}

namespace kv = ::executorch::extension::llm::cache;

constexpr int64_t kOffGraphHeads = 4;
constexpr int64_t kOffGraphKvHeads = 2;
constexpr int64_t kOffGraphDim = 8;
const double kOffGraphScale =
    1.0 / std::sqrt(static_cast<double>(kOffGraphDim));

// One kvcache::update_and_attend over q [1, 4, T, D] and k, v [1, 2, T, D] at
// positions [T, 1], addressing cache layer `layer`, with D = `dim`. With
// `gather_row`, the program returns the row of the output, viewed as
// [4 * T, D], that a fifth input [1] names; the engine checks it on the host
// while building the graph.
std::vector<uint8_t> make_update_and_attend_program(
    int64_t tokens,
    int64_t layer = 0,
    bool gather_row = false,
    int64_t dim = kOffGraphDim) {
  TestProgram program;
  program.input("q", fbs::ScalarType::FLOAT, {1, kOffGraphHeads, tokens, dim});
  program.input(
      "k", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, dim});
  program.input(
      "v", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, dim});
  program.input("position", fbs::ScalarType::LONG, {tokens, 1});
  if (gather_row) {
    program.input("row", fbs::ScalarType::LONG, {1});
  }
  program.call(
      "attention",
      "torch.ops.kvcache.update_and_attend.default",
      {{"q", std::string("q")},
       {"k", std::string("k")},
       {"v", std::string("v")},
       {"position", std::string("position")},
       {"layer_id", layer},
       {"scale", kOffGraphScale}},
      fbs::ScalarType::FLOAT,
      {1, kOffGraphHeads, tokens, dim});
  if (!gather_row) {
    return program.finish("attention");
  }
  program.call(
      "rows",
      "torch.ops.aten.view_copy.default",
      {{"self", std::string("attention")},
       {"size", std::vector<int64_t>{kOffGraphHeads * tokens, dim}}},
      fbs::ScalarType::FLOAT,
      {kOffGraphHeads * tokens, dim});
  program.call(
      "selected",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("rows")}, {"indices", std::string("row")}},
      fbs::ScalarType::FLOAT,
      {1, dim});
  return program.finish("selected");
}

// make_update_and_attend_program's attention once per cache layer in
// [0, layers), over the same q, k and v, summed.
std::vector<uint8_t> make_layered_attention_program(
    int64_t tokens,
    int64_t layers,
    int64_t dim = kOffGraphDim) {
  TestProgram program;
  program.input("q", fbs::ScalarType::FLOAT, {1, kOffGraphHeads, tokens, dim});
  program.input(
      "k", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, dim});
  program.input(
      "v", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, dim});
  program.input("position", fbs::ScalarType::LONG, {tokens, 1});
  std::string sum;
  for (int64_t layer = 0; layer < layers; ++layer) {
    const std::string attention = "attention" + std::to_string(layer);
    program.call(
        attention,
        "torch.ops.kvcache.update_and_attend.default",
        {{"q", std::string("q")},
         {"k", std::string("k")},
         {"v", std::string("v")},
         {"position", std::string("position")},
         {"layer_id", layer},
         {"scale", 1.0 / std::sqrt(static_cast<double>(dim))}},
        fbs::ScalarType::FLOAT,
        {1, kOffGraphHeads, tokens, dim});
    if (sum.empty()) {
      sum = attention;
      continue;
    }
    const std::string next = "sum" + std::to_string(layer);
    program.call(
        next,
        "torch.ops.aten.add.Tensor",
        {{"self", sum}, {"other", attention}},
        fbs::ScalarType::FLOAT,
        {1, kOffGraphHeads, tokens, dim});
    sum = next;
  }
  return program.finish(sum);
}

// One kvcache::update_and_attend whose q [1, 4, Q, 8] holds only the query
// rows of k, v [1, 2, T, 8] at positions [T, 1], as a DFlash draft's does.
std::vector<uint8_t> make_dflash_attention_program(
    int64_t queries,
    int64_t tokens) {
  TestProgram program;
  program.input(
      "q", fbs::ScalarType::FLOAT, {1, kOffGraphHeads, queries, kOffGraphDim});
  program.input(
      "k", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, kOffGraphDim});
  program.input(
      "v", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, kOffGraphDim});
  program.input("position", fbs::ScalarType::LONG, {tokens, 1});
  program.call(
      "attention",
      "torch.ops.kvcache.update_and_attend.default",
      {{"q", std::string("q")},
       {"k", std::string("k")},
       {"v", std::string("v")},
       {"position", std::string("position")},
       {"layer_id", int64_t{0}},
       {"scale", kOffGraphScale}},
      fbs::ScalarType::FLOAT,
      {1, kOffGraphHeads, queries, kOffGraphDim});
  return program.finish("attention");
}

// A ggml cache built through the factory and published under a registry key,
// with the context option that names it.
struct InstalledCache {
  std::shared_ptr<kv::Cache> cache;
  std::unique_ptr<kv::InstallGuard> guard;
  EngineContextOptions options;

  kv::SequenceControl& control() {
    return *cache->as<kv::SequenceControl>();
  }
  kv::BatchControl& batch() {
    return *cache->as<kv::BatchControl>();
  }
};

// One layer per entry of `windows`: flat for 0, else a ring of that window.
InstalledCache install_cache(
    int capacity,
    int initial_capacity,
    ScalarType kv_dtype = ScalarType::Float,
    int head_dim = static_cast<int>(kOffGraphDim),
    const std::vector<int>& windows = {0},
    std::optional<int> max_write = std::nullopt,
    const char* kind = kv::kind::kSingle,
    std::vector<kv::KVStorage> layer_storage = {},
    kv::KVQuantImpl kv_quant_impl = kv::KVQuantImpl::Auto,
    std::optional<int> dflash_block_size = std::nullopt) {
  register_ggml_cache_builders();
  kv::CacheGeometry geometry;
  geometry.dflash_block_size = dflash_block_size;
  for (const int window : windows) {
    geometry.layers.push_back(kv::LayerGeometry{
        .policy = window > 0
            ? kv::LayerPolicy{kv::LayerPolicy::Kind::Ring, window}
            : kv::LayerPolicy{},
        .n_kv_heads = static_cast<int>(kOffGraphKvHeads),
        .head_dim = head_dim});
  }
  const kv::CacheConfig cfg{
      .capacity = capacity,
      .kv_dtype = static_cast<int>(kv_dtype),
      .initial_capacity = initial_capacity,
      .max_write = max_write,
      .layer_storage = std::move(layer_storage),
      .kv_quant_impl = kv_quant_impl};
  auto built = kv::CacheFactory::global().build(
      kGgmlCacheBackendId, kind, geometry, cfg);
  if (!built.ok()) {
    throw std::runtime_error("failed to build the test cache");
  }
  InstalledCache out;
  out.cache = built.get();
  out.guard = std::make_unique<kv::InstallGuard>(out.cache);
  ::executorch::runtime::BackendOptions<1> options;
  const char* key = nullptr;
  if (out.guard->set_option(options) != ::executorch::runtime::Error::Ok ||
      options.get_option(kv::kCacheKeyOption, key) !=
          ::executorch::runtime::Error::Ok) {
    throw std::runtime_error("failed to publish the test cache");
  }
  out.options.emplace(kv::kCacheKeyOption, key);
  return out;
}

// Mix the two row encodings with both fixed rings and growing flat layers.
void kv_growth_preserves_bytes_and_decode(const GgmlEngineOptions& options) {
  constexpr int kDim = 64;
  constexpr int kInitial = 4;
  constexpr int kCapacity = 8;
  const std::vector<int> windows = {0, 4, 0, 4};
  const std::vector<kv::KVStorage> formats = {
      kv::KVStorage::FP32,
      kv::KVStorage::FP32,
      kv::KVStorage::Q4_1,
      kv::KVStorage::Q4_1};
  auto host = GgmlEngineHost::create(options);
  const bool gpu = options.device == GgmlDevice::Gpu;
  ggml_backend_ptr backend(ggml_backend_init_by_type(
      gpu ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU,
      nullptr));
  ASSERT_NE(backend, nullptr);
  const auto make_cache = [&](int rows) {
    return install_cache(
        kCapacity,
        rows,
        ScalarType::Half,
        kDim,
        windows,
        1,
        kv::kind::kSingle,
        formats);
  };
  {
    auto cache = make_cache(kInitial);
    auto& pool = static_cast<GgmlSequenceCache&>(*cache.cache).pool();
    pool.reserve(backend.get(), 1);
    const auto initial = pool.storage();
    ASSERT_EQ(initial->rows, kInitial);
    EXPECT_EQ(ggml_backend_buffer_is_host(initial->buffer.get()), !gpu);
    std::vector<std::vector<uint8_t>> source_bytes;
    for (size_t layer = 0; layer < initial->layers.size(); ++layer) {
      for (ggml_tensor* tensor :
           {initial->layers[layer].k, initial->layers[layer].v}) {
        ASSERT_EQ(tensor->type, layer < 2 ? GGML_TYPE_F16 : GGML_TYPE_Q4_1);
        auto& bytes = source_bytes.emplace_back(ggml_nbytes(tensor));
        const size_t first = source_bytes.size() * 31;
        for (size_t i = 0; i < bytes.size(); ++i) {
          bytes[i] = static_cast<uint8_t>(1 + (first + i * 13) % 251);
        }
        ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
      }
    }
    pool.reserve(backend.get(), kInitial + 1);
    const auto grown = pool.storage();
    ASSERT_NE(grown, initial);
    ASSERT_EQ(grown->rows, kCapacity);
    size_t i = 0;
    for (size_t layer = 0; layer < grown->layers.size(); ++layer) {
      const auto& old = initial->layers[layer];
      const auto& next = grown->layers[layer];
      for (const auto& [from, to] :
           {std::pair{old.k, next.k}, std::pair{old.v, next.v}}) {
        SCOPED_TRACE(i);
        const auto& old_bytes = source_bytes[i++];
        const size_t prefix = static_cast<size_t>(from->ne[1]) * from->nb[1];
        std::vector<uint8_t> expected(ggml_nbytes(to), 0);
        for (int64_t head = 0; head < from->ne[2]; ++head) {
          std::memcpy(
              expected.data() + head * to->nb[2],
              old_bytes.data() + head * from->nb[2],
              prefix);
        }
        std::vector<uint8_t> actual(expected.size());
        ggml_backend_tensor_get(to, actual.data(), 0, actual.size());
        EXPECT_EQ(actual, expected);
      }
    }
  }
  auto growing = make_cache(kInitial);
  auto fixed = make_cache(kCapacity);
  const auto program = make_layered_attention_program(1, windows.size(), kDim);
  auto a_context = make_context(*host, program, growing.options);
  auto b_context = make_context(*host, program, fixed.options);
  auto a = a_context->compile("forward");
  auto b = b_context->compile("forward");
  auto& pool = static_cast<GgmlSequenceCache&>(*growing.cache).pool();
  ASSERT_EQ(pool.storage()->rows, kInitial);
  std::vector<float> q(kOffGraphHeads * kDim);
  std::vector<float> k(kOffGraphKvHeads * kDim), v(k.size());
  for (int64_t position = 0; position < kCapacity; ++position) {
    SCOPED_TRACE(position);
    for (size_t i = 0; i < q.size(); ++i) {
      q[i] = std::sin(0.13 * i + 0.2 * position);
    }
    for (size_t i = 0; i < k.size(); ++i) {
      k[i] = std::cos(0.07 * i + 0.6 * position);
      v[i] = std::sin(0.21 * i + 0.3 * position);
    }
    const auto decode = [&](EngineExecutable& exec) {
      exec.set_input(0, q.data(), q.size(), ScalarType::Float);
      exec.set_input(1, k.data(), k.size(), ScalarType::Float);
      exec.set_input(2, v.data(), v.size(), ScalarType::Float);
      exec.set_input(3, &position, 1, ScalarType::Long);
      exec.execute();
      std::vector<float> out(q.size());
      exec.get_output(0, out.data(), out.size(), ScalarType::Float);
      return out;
    };
    const auto actual = decode(*a);
    const auto expected = decode(*b);
    if (position >= kInitial) {
      ASSERT_EQ(pool.storage()->rows, kCapacity);
      EXPECT_EQ(
          std::memcmp(
              actual.data(), expected.data(), actual.size() * sizeof(float)),
          0);
    }
  }
}

TEST(GgmlEngineTest, KvGrowthPreservesBytesAndDecode) {
  kv_growth_preserves_bytes_and_decode(GgmlEngineOptions{});
}

// A host whose flash attention reads F32 keys and values as they are, so that
// KV-cache tests match their F32 references at 1e-4.
std::unique_ptr<GgmlEngineHost> f32_attention_host(
    size_t max_cached_graphs = 1) {
  return GgmlEngineHost::create(
      {.max_cached_graphs = max_cached_graphs,
       .f32_attention_kv_for_testing = true});
}

// What the cache should hold: K and V [Hkv, D] per position, written by each
// step, attended causally by naive softmax attention once per entry of
// `windows`, over the last `window` positions when it is nonzero, and summed.
class OffGraphReference {
 public:
  // With `codec`, the cache holds each K/V row rounded through that storage's
  // quantize and dequantize, as emulated quantized storage writes it.
  explicit OffGraphReference(
      std::vector<int> windows = {0},
      int64_t dim = kOffGraphDim,
      std::optional<kv::KVStorage> codec = std::nullopt)
      : windows_(std::move(windows)), dim_(dim), codec_(codec) {}

  // Runs `tokens` tokens from `start` through `executable`, with inputs that
  // depend on the position and `seed`, and returns the largest difference
  // from the reference.
  float step(
      EngineExecutable& executable,
      int64_t start,
      int64_t tokens,
      int seed = 0) {
    const int64_t kv_row = kOffGraphKvHeads * dim_;
    std::vector<float> q(kOffGraphHeads * tokens * dim_);
    std::vector<float> k(kOffGraphKvHeads * tokens * dim_);
    std::vector<float> v(k.size());
    std::vector<int64_t> positions(tokens);
    for (int64_t t = 0; t < tokens; ++t) {
      const int64_t pos = start + t;
      positions[t] = pos;
      if (static_cast<int64_t>(k_.size()) <= pos) {
        k_.resize(pos + 1, std::vector<float>(kv_row));
        v_.resize(pos + 1, std::vector<float>(kv_row));
      }
      for (int64_t h = 0; h < kOffGraphHeads; ++h) {
        for (int64_t d = 0; d < dim_; ++d) {
          q[(h * tokens + t) * dim_ + d] = static_cast<float>(
              std::sin(0.17 * pos + 0.9 * h - 0.21 * d + seed));
        }
      }
      for (int64_t h = 0; h < kOffGraphKvHeads; ++h) {
        for (int64_t d = 0; d < dim_; ++d) {
          const auto key = static_cast<float>(
              std::sin(0.3 * pos + 0.7 * h + 0.13 * d + 2 * seed));
          const auto value = static_cast<float>(
              std::cos(0.2 * pos - 0.5 * h + 0.31 * d + seed) * (1 + pos % 3));
          k[(h * tokens + t) * dim_ + d] = key;
          v[(h * tokens + t) * dim_ + d] = value;
          k_[pos][h * dim_ + d] = key;
          v_[pos][h * dim_ + d] = value;
        }
      }
      for (int64_t h = 0; codec_ && h < kOffGraphKvHeads; ++h) {
        std::vector<uint8_t> bytes(
            kv::encoded_row_bytes(*codec_, dim_).value());
        for (std::vector<float>* row : {&k_[pos], &v_[pos]}) {
          float* head = row->data() + h * dim_;
          kv::encode_row(*codec_, head, bytes.data(), static_cast<int>(dim_));
          kv::decode_row(*codec_, bytes.data(), head, static_cast<int>(dim_));
        }
      }
    }
    executable.set_input(0, q.data(), q.size(), ScalarType::Float);
    executable.set_input(1, k.data(), k.size(), ScalarType::Float);
    executable.set_input(2, v.data(), v.size(), ScalarType::Float);
    executable.set_input(
        3, positions.data(), positions.size(), ScalarType::Long);
    executable.execute();
    std::vector<float> out(q.size());
    executable.get_output(0, out.data(), out.size(), ScalarType::Float);

    float worst = 0.0f;
    for (int64_t h = 0; h < kOffGraphHeads; ++h) {
      const int64_t kv_head = h / (kOffGraphHeads / kOffGraphKvHeads);
      for (int64_t t = 0; t < tokens; ++t) {
        const float* query = &q[(h * tokens + t) * dim_];
        const int64_t keys = start + t + 1;
        std::vector<double> want(dim_, 0.0);
        for (const int window : windows_) {
          const int64_t first =
              window > 0 ? std::max<int64_t>(0, keys - window) : 0;
          std::vector<double> weights(keys);
          for (int64_t s = first; s < keys; ++s) {
            weights[s] = std::exp(
                std::inner_product(
                    query, query + dim_, &k_[s][kv_head * dim_], 0.0) *
                kOffGraphScale);
          }
          const double total =
              std::accumulate(weights.begin() + first, weights.end(), 0.0);
          for (int64_t d = 0; d < dim_; ++d) {
            double sum = 0.0;
            for (int64_t s = first; s < keys; ++s) {
              sum += weights[s] * v_[s][kv_head * dim_ + d];
            }
            want[d] += sum / total;
          }
        }
        for (int64_t d = 0; d < dim_; ++d) {
          worst = std::max(
              worst,
              std::abs(
                  out[(h * tokens + t) * dim_ + d] -
                  static_cast<float>(want[d])));
        }
      }
    }
    return worst;
  }

 private:
  std::vector<int> windows_;
  int64_t dim_;
  std::optional<kv::KVStorage> codec_;
  std::vector<std::vector<float>> k_;
  std::vector<std::vector<float>> v_;
};

// A three-token prefill and decode steps in two contexts sharing one cache,
// across graph caching modes and both storage types. Storage starts at one
// row, so it regrows in the prefill and twice while decoding.
TEST(GgmlEngineTest, OffGraphAttentionMatchesReferenceAsTheCacheGrows) {
  for (const size_t graphs : {size_t{0}, size_t{1}, size_t{4}}) {
    for (const auto& [dtype, tol] :
         {std::pair{ScalarType::Float, 1e-4f},
          std::pair{ScalarType::Half, 2e-2f}}) {
      SCOPED_TRACE(
          "graphs " + std::to_string(graphs) + ", " +
          std::string(scalar_type_name(dtype)));
      InstalledCache cache = install_cache(64, 1, dtype);
      auto host = f32_attention_host(graphs);
      auto prefill_context =
          make_context(*host, make_update_and_attend_program(3), cache.options);
      auto decode_context =
          make_context(*host, make_update_and_attend_program(1), cache.options);
      auto prefill = prefill_context->compile("forward");
      auto decode = decode_context->compile("forward");
      OffGraphReference reference;
      EXPECT_LT(reference.step(*prefill, 0, 3), tol);
      for (int64_t pos = 3; pos < 12; ++pos) {
        SCOPED_TRACE(pos);
        EXPECT_LT(reference.step(*decode, pos, 1), tol);
      }
    }
  }
}

// By default an F32 cache's keys and values reach flash attention cast to F16,
// as the reference GGUF runtime does, a few 1e-4 from F32 attention;
// f32_attention_kv_for_testing feeds them as they are.
TEST(GgmlEngineTest, OffGraphAttentionCastsF32KeysAndValuesToF16ByDefault) {
  for (const bool f32 : {false, true}) {
    SCOPED_TRACE(f32 ? "f32_attention_kv_for_testing" : "default");
    InstalledCache cache = install_cache(64, 4);
    auto host = GgmlEngineHost::create({.f32_attention_kv_for_testing = f32});
    auto prefill_context =
        make_context(*host, make_update_and_attend_program(3), cache.options);
    auto decode_context =
        make_context(*host, make_update_and_attend_program(1), cache.options);
    auto prefill = prefill_context->compile("forward");
    auto decode = decode_context->compile("forward");
    OffGraphReference reference;
    std::vector<float> errors{reference.step(*prefill, 0, 3)};
    for (int64_t pos = 3; pos < 8; ++pos) {
      errors.push_back(reference.step(*decode, pos, 1));
    }
    const float worst = *std::max_element(errors.begin(), errors.end());
    if (f32) {
      EXPECT_LT(worst, 1e-4f);
    } else {
      EXPECT_GT(worst, 1e-4f);
      EXPECT_LT(worst, 2e-3f);
    }
  }
}

TEST(GgmlEngineTest, OffGraphAttentionPolicyDoesNotChangeTheSharedHost) {
  const auto bytes = make_update_and_attend_program(3);
  auto program = std::make_shared<const Program>(
      Program::load(bytes.data(), bytes.size()));
  auto package = std::make_shared<const Package>(Package::load(
      OwnedBytes::from_vector(testing::make_zip({{kProgramEntry, bytes}}))));
  auto host = GgmlEngineHost::create({.cpu_threads = 1});
  auto f32_cache = install_cache(64, 4);
  auto inherited_cache = install_cache(64, 4);
  const EngineExecutionPolicy requested{
      .cpu_threads = 2, .f32_attention_kv_for_testing = true};
  auto f32 = host->create_context_with_policy(
      program, package, f32_cache.options, requested);
  auto inherited = host->create_context_with_options(
      program, package, inherited_cache.options);
  auto f32_forward = f32->compile("forward");
  auto inherited_forward = inherited->compile("forward");
  EXPECT_LT(OffGraphReference().step(*f32_forward, 0, 3), 1e-4f);
  EXPECT_GT(OffGraphReference().step(*inherited_forward, 0, 3), 1e-4f);

  auto half_cache = install_cache(64, 4, ScalarType::Half);
  EXPECT_THROW(
      host->create_context_with_policy(
          program, package, half_cache.options, requested),
      std::runtime_error);
  EXPECT_THROW(
      host->create_context_with_policy(program, package, {}, requested),
      std::runtime_error);
}

TEST(GgmlEngineTest, OffGraphF32PolicyChecksEveryLayerStorageType) {
  constexpr int kDim = 32;
  const auto bytes = make_update_and_attend_program(3, 0, false, kDim);
  auto program = std::make_shared<const Program>(
      Program::load(bytes.data(), bytes.size()));
  auto package = std::make_shared<const Package>(Package::load(
      OwnedBytes::from_vector(testing::make_zip({{kProgramEntry, bytes}}))));
  auto host = GgmlEngineHost::create();
  const EngineExecutionPolicy policy{.f32_attention_kv_for_testing = true};
  auto mixed_cache = install_cache(
      64,
      4,
      ScalarType::Float,
      kDim,
      {0, 0},
      std::nullopt,
      kv::kind::kSingle,
      {kv::KVStorage::FP32, kv::KVStorage::Q4_1});
  EXPECT_THROW(
      host->create_context_with_policy(
          program, package, mixed_cache.options, policy),
      std::runtime_error);

  // Emulation rounds rows on write, but their physical inputs remain F32.
  auto emulated_cache = install_cache(
      64,
      4,
      ScalarType::Float,
      kDim,
      {0, 0},
      std::nullopt,
      kv::kind::kSingle,
      {kv::KVStorage::FP32, kv::KVStorage::Q4_1},
      kv::KVQuantImpl::Emulated);
  EXPECT_NO_THROW(host->create_context_with_policy(
      program, package, emulated_cache.options, policy));
}

// After a clear, the old rows are masked out, including in an executable
// whose storage binding went stale when another regrew the cache.
TEST(GgmlEngineTest, OffGraphAttentionReplaysFromEmptyAfterClear) {
  InstalledCache cache = install_cache(64, 2);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_update_and_attend_program(3), cache.options);
  auto decode_context =
      make_context(*host, make_update_and_attend_program(1), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto decode = decode_context->compile("forward");
  {
    OffGraphReference reference;
    EXPECT_LT(reference.step(*prefill, 0, 3), 1e-4f);
    for (int64_t pos = 3; pos < 10; ++pos) {
      EXPECT_LT(reference.step(*decode, pos, 1), 1e-4f);
    }
  }
  cache.control().clear();
  OffGraphReference reference;
  EXPECT_LT(reference.step(*prefill, 0, 3, /*seed=*/5), 1e-4f);
  EXPECT_LT(reference.step(*decode, 3, 1, /*seed=*/5), 1e-4f);
}

// After a rewind, the next step overwrites the rewound rows and attends
// nothing past them.
TEST(GgmlEngineTest, OffGraphAttentionContinuesFromARewind) {
  InstalledCache cache = install_cache(64, 4);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_update_and_attend_program(3), cache.options);
  auto decode_context =
      make_context(*host, make_update_and_attend_program(1), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto decode = decode_context->compile("forward");
  OffGraphReference reference;
  EXPECT_LT(reference.step(*prefill, 0, 3), 1e-4f);
  for (int64_t pos = 3; pos < 8; ++pos) {
    EXPECT_LT(reference.step(*decode, pos, 1), 1e-4f);
  }
  ASSERT_TRUE(cache.control().rewind(2));
  EXPECT_LT(reference.step(*decode, 2, 1, /*seed=*/9), 1e-4f);
  EXPECT_LT(reference.step(*decode, 3, 1, /*seed=*/9), 1e-4f);
}

// A step starts at the sequence's length: one past it would attend rows
// nothing wrote, and running earlier positions again takes an explicit rewind.
TEST(GgmlEngineTest, OffGraphStepsStartAtTheLength) {
  InstalledCache cache = install_cache(64, 4);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_update_and_attend_program(3), cache.options);
  auto decode_context =
      make_context(*host, make_update_and_attend_program(1), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto decode = decode_context->compile("forward");
  OffGraphReference reference;
  EXPECT_LT(reference.step(*prefill, 0, 3), 1e-4f);
  EXPECT_THROW(reference.step(*prefill, 0, 3), std::invalid_argument);
  EXPECT_THROW(reference.step(*decode, 4, 1), std::invalid_argument);
  for (int64_t pos = 3; pos < 8; ++pos) {
    EXPECT_LT(reference.step(*decode, pos, 1), 1e-4f);
  }
  ASSERT_TRUE(cache.control().rewind(0));
  EXPECT_LT(reference.step(*prefill, 0, 3, /*seed=*/3), 1e-4f);
  EXPECT_LT(reference.step(*decode, 3, 1, /*seed=*/3), 1e-4f);
}

// A step that fails, here on a row outside the output, leaves the sequence's
// length where it was.
TEST(GgmlEngineTest, FailedOffGraphStepLeavesTheSequence) {
  InstalledCache cache = install_cache(64, 4);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_update_and_attend_program(3), cache.options);
  auto decode_context =
      make_context(*host, make_update_and_attend_program(1), cache.options);
  auto gather_context = make_context(
      *host, make_update_and_attend_program(1, 0, true), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto decode = decode_context->compile("forward");
  auto gather = gather_context->compile("forward");
  OffGraphReference reference;
  EXPECT_LT(reference.step(*prefill, 0, 3), 1e-4f);
  for (int64_t pos = 3; pos < 6; ++pos) {
    EXPECT_LT(reference.step(*decode, pos, 1), 1e-4f);
  }
  const std::vector<float> q(kOffGraphHeads * kOffGraphDim);
  const std::vector<float> kv_step(kOffGraphKvHeads * kOffGraphDim);
  const int64_t position = 6;
  const int64_t row = kOffGraphHeads;
  gather->set_input(0, q.data(), q.size(), ScalarType::Float);
  gather->set_input(1, kv_step.data(), kv_step.size(), ScalarType::Float);
  gather->set_input(2, kv_step.data(), kv_step.size(), ScalarType::Float);
  gather->set_input(3, &position, 1, ScalarType::Long);
  gather->set_input(4, &row, 1, ScalarType::Long);
  EXPECT_THROW(gather->execute(), std::out_of_range);
  EXPECT_LT(reference.step(*decode, 6, 1), 1e-4f);
}

TEST(GgmlEngineTest, RejectsOffGraphStepsPastCapacityOrNotConsecutive) {
  InstalledCache cache = install_cache(4, 4);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_update_and_attend_program(3), cache.options);
  auto decode_context =
      make_context(*host, make_update_and_attend_program(1), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto decode = decode_context->compile("forward");
  OffGraphReference reference;
  EXPECT_THROW(reference.step(*decode, 1, 1), std::invalid_argument);
  EXPECT_LT(reference.step(*prefill, 0, 3), 1e-4f);
  EXPECT_LT(reference.step(*decode, 3, 1), 1e-4f);
  EXPECT_THROW(reference.step(*decode, 4, 1), std::out_of_range);
  EXPECT_THROW(reference.step(*prefill, 2, 3), std::out_of_range);

  const std::vector<float> q(kOffGraphHeads * 3 * kOffGraphDim);
  const std::vector<float> kv_step(kOffGraphKvHeads * 3 * kOffGraphDim);
  const std::vector<int64_t> positions = {0, 2, 3};
  prefill->set_input(0, q.data(), q.size(), ScalarType::Float);
  prefill->set_input(1, kv_step.data(), kv_step.size(), ScalarType::Float);
  prefill->set_input(2, kv_step.data(), kv_step.size(), ScalarType::Float);
  prefill->set_input(3, positions.data(), positions.size(), ScalarType::Long);
  EXPECT_THROW(prefill->execute(), std::invalid_argument);
}

// A ring layer attends each query's window, within a prefill wider than the
// window too, while decoding wraps the ring several times.
TEST(GgmlEngineTest, OffGraphRingAttentionMatchesReference) {
  for (const size_t graphs : {size_t{0}, size_t{4}}) {
    for (const int window : {2, 5}) {
      for (const auto& [dtype, tol] :
           {std::pair{ScalarType::Float, 1e-4f},
            std::pair{ScalarType::Half, 2e-2f}}) {
        SCOPED_TRACE(
            "graphs " + std::to_string(graphs) + ", window " +
            std::to_string(window) + ", " +
            std::string(scalar_type_name(dtype)));
        InstalledCache cache = install_cache(
            64, 1, dtype, static_cast<int>(kOffGraphDim), {window}, 3);
        auto host = f32_attention_host(graphs);
        auto prefill_context = make_context(
            *host, make_update_and_attend_program(3), cache.options);
        auto decode_context = make_context(
            *host, make_update_and_attend_program(1), cache.options);
        auto prefill = prefill_context->compile("forward");
        auto decode = decode_context->compile("forward");
        OffGraphReference reference({window});
        EXPECT_LT(reference.step(*prefill, 0, 3), tol);
        for (int64_t pos = 3; pos < 20; ++pos) {
          SCOPED_TRACE(pos);
          EXPECT_LT(reference.step(*decode, pos, 1), tol);
        }
        EXPECT_LT(reference.step(*prefill, 20, 3), tol);
      }
    }
  }
}

// A flat and a ring layer share one sequence in one forward.
TEST(GgmlEngineTest, OffGraphFlatAndRingLayersShareASequence) {
  InstalledCache cache = install_cache(
      64, 1, ScalarType::Float, static_cast<int>(kOffGraphDim), {0, 3}, 3);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_layered_attention_program(3, 2), cache.options);
  auto decode_context =
      make_context(*host, make_layered_attention_program(1, 2), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto decode = decode_context->compile("forward");
  OffGraphReference reference({0, 3});
  EXPECT_LT(reference.step(*prefill, 0, 3), 1e-4f);
  for (int64_t pos = 3; pos < 12; ++pos) {
    SCOPED_TRACE(pos);
    EXPECT_LT(reference.step(*decode, pos, 1), 1e-4f);
  }
}

// A ring layer can rewind only as far as the rows it still holds.
TEST(GgmlEngineTest, OffGraphRingRewindsWithinTheRowsItHolds) {
  InstalledCache cache = install_cache(
      64, 1, ScalarType::Float, static_cast<int>(kOffGraphDim), {4}, 3);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_update_and_attend_program(3), cache.options);
  auto decode_context =
      make_context(*host, make_update_and_attend_program(1), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto decode = decode_context->compile("forward");
  OffGraphReference reference({4});
  EXPECT_LT(reference.step(*prefill, 0, 3), 1e-4f);
  for (int64_t pos = 3; pos < 10; ++pos) {
    EXPECT_LT(reference.step(*decode, pos, 1), 1e-4f);
  }
  // The ring holds positions 4..9; the step after a rewind to 7 reads 4..7.
  EXPECT_FALSE(cache.control().rewind(6));
  ASSERT_TRUE(cache.control().rewind(7));
  EXPECT_LT(reference.step(*decode, 7, 1, /*seed=*/4), 1e-4f);
  EXPECT_LT(reference.step(*decode, 8, 1, /*seed=*/4), 1e-4f);
}

// What a cell cache should hold: K and V [Hkv, D] per (sequence, position),
// a history per sequence that a clone copies, attended causally within the
// sequence by naive softmax attention once per entry of `windows`, over the
// last `window` positions when it is nonzero, and summed.
class CellReference {
 public:
  // With `codec`, the cache holds each K/V row rounded through that storage's
  // quantize and dequantize, as emulated quantized storage writes it.
  explicit CellReference(
      std::vector<int> windows = {0},
      int64_t dim = kOffGraphDim,
      std::optional<kv::KVStorage> codec = std::nullopt)
      : windows_(std::move(windows)), dim_(dim), codec_(codec) {}

  void clone(int32_t source, int32_t target, int upto) {
    history_[target].assign(
        history_[source].begin(), history_[source].begin() + upto);
  }
  void rewind(int32_t seq, int position) {
    history_[seq].resize(static_cast<size_t>(position));
  }

  // Runs one token per (sequence, position) through `executable`, after
  // `batch` declares their sequences, and returns the largest difference from
  // the reference.
  float step(
      EngineExecutable& executable,
      kv::BatchControl& batch,
      const std::vector<std::pair<int32_t, int64_t>>& tokens,
      int seed = 0) {
    const auto n = static_cast<int64_t>(tokens.size());
    const int64_t kv_row = kOffGraphKvHeads * dim_;
    std::vector<float> q(kOffGraphHeads * n * dim_);
    std::vector<float> k(kOffGraphKvHeads * n * dim_);
    std::vector<float> v(k.size());
    std::vector<int64_t> positions;
    std::vector<int32_t> seq_ids;
    for (int64_t t = 0; t < n; ++t) {
      const auto [seq, pos] = tokens[t];
      positions.push_back(pos);
      seq_ids.push_back(seq);
      const double salt = 1.3 * seq + seed;
      std::vector<std::vector<float>>& history = history_[seq];
      if (static_cast<int64_t>(history.size()) != pos) {
        throw std::logic_error("reference: positions must continue");
      }
      history.emplace_back(2 * kv_row);
      for (int64_t h = 0; h < kOffGraphHeads; ++h) {
        for (int64_t d = 0; d < dim_; ++d) {
          q[(h * n + t) * dim_ + d] = static_cast<float>(
              std::sin(0.17 * pos + 0.9 * h - 0.21 * d + salt));
        }
      }
      for (int64_t h = 0; h < kOffGraphKvHeads; ++h) {
        for (int64_t d = 0; d < dim_; ++d) {
          const auto key = static_cast<float>(
              std::sin(0.3 * pos + 0.7 * h + 0.13 * d + 2 * salt));
          const auto value = static_cast<float>(
              std::cos(0.2 * pos - 0.5 * h + 0.31 * d + salt) * (1 + pos % 3));
          k[(h * n + t) * dim_ + d] = key;
          v[(h * n + t) * dim_ + d] = value;
          history.back()[h * dim_ + d] = key;
          history.back()[kv_row + h * dim_ + d] = value;
        }
      }
      if (codec_) {
        std::vector<uint8_t> bytes(
            kv::encoded_row_bytes(*codec_, dim_).value());
        for (int64_t row = 0; row < 2 * kOffGraphKvHeads; ++row) {
          float* head = history.back().data() + row * dim_;
          kv::encode_row(*codec_, head, bytes.data(), static_cast<int>(dim_));
          kv::decode_row(*codec_, bytes.data(), head, static_cast<int>(dim_));
        }
      }
    }
    if (!batch.declare_step(seq_ids)) {
      throw std::runtime_error("reference: the cache refused the step");
    }
    executable.set_input(0, q.data(), q.size(), ScalarType::Float);
    executable.set_input(1, k.data(), k.size(), ScalarType::Float);
    executable.set_input(2, v.data(), v.size(), ScalarType::Float);
    executable.set_input(
        3, positions.data(), positions.size(), ScalarType::Long);
    executable.execute();
    std::vector<float> out(q.size());
    executable.get_output(0, out.data(), out.size(), ScalarType::Float);

    float worst = 0.0f;
    for (int64_t t = 0; t < n; ++t) {
      const auto [seq, pos] = tokens[t];
      const std::vector<std::vector<float>>& history = history_[seq];
      for (int64_t h = 0; h < kOffGraphHeads; ++h) {
        const int64_t kv_head = h / (kOffGraphHeads / kOffGraphKvHeads);
        const float* query = &q[(h * n + t) * dim_];
        std::vector<double> want(dim_, 0.0);
        for (const int window : windows_) {
          const int64_t first =
              window > 0 ? std::max<int64_t>(0, pos + 1 - window) : 0;
          std::vector<double> weights(static_cast<size_t>(pos + 1), 0.0);
          double total = 0.0;
          for (int64_t s = first; s <= pos; ++s) {
            weights[s] = std::exp(
                std::inner_product(
                    query, query + dim_, &history[s][kv_head * dim_], 0.0) *
                kOffGraphScale);
            total += weights[s];
          }
          for (int64_t d = 0; d < dim_; ++d) {
            double sum = 0.0;
            for (int64_t s = first; s <= pos; ++s) {
              sum += weights[s] * history[s][kv_row + kv_head * dim_ + d];
            }
            want[d] += sum / total;
          }
        }
        for (int64_t d = 0; d < dim_; ++d) {
          worst = std::max(
              worst,
              std::abs(
                  out[(h * n + t) * dim_ + d] - static_cast<float>(want[d])));
        }
      }
    }
    return worst;
  }

 private:
  std::vector<int> windows_;
  int64_t dim_;
  std::optional<kv::KVStorage> codec_;
  std::map<int32_t, std::vector<std::vector<float>>> history_;
};

InstalledCache install_cell_cache(
    int capacity,
    int initial_capacity,
    ScalarType kv_dtype = ScalarType::Float,
    const std::vector<int>& windows = {0}) {
  return install_cache(
      capacity,
      initial_capacity,
      kv_dtype,
      static_cast<int>(kOffGraphDim),
      windows,
      std::nullopt,
      kv::kind::kBatchedCell);
}

struct DecoderCacheLayer {
  int64_t id;
  int64_t dim;
  int64_t query_heads = kOffGraphHeads;
  int64_t extra_tokens = 0;
};

void add_decoder_cache_method(
    TestProgram& program,
    const std::string& name,
    const std::vector<DecoderCacheLayer>& layers,
    int64_t tokens,
    int64_t queries,
    const char* op = "torch.ops.kvcache.update_and_attend.default",
    int64_t position_columns = 1) {
  program.input("position", fbs::ScalarType::LONG, {tokens, position_columns});
  std::string output = "position";
  for (size_t i = 0; i < layers.size(); ++i) {
    const auto [layer, dim, heads, extra] = layers[i];
    const auto suffix = std::to_string(i);
    const auto q = "q" + suffix;
    const auto k = "k" + suffix;
    const auto v = "v" + suffix;
    program.input(q, fbs::ScalarType::FLOAT, {1, heads, queries + extra, dim});
    program.input(
        k, fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens + extra, dim});
    program.input(
        v, fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens + extra, dim});
    output = "attention" + suffix;
    program.call(
        output,
        op,
        {{"q", q},
         {"k", k},
         {"v", v},
         {"position", std::string("position")},
         {"layer_id", layer},
         {"scale", 1.0 / std::sqrt(static_cast<double>(dim))}},
        fbs::ScalarType::FLOAT,
        {1, heads, queries + extra, dim});
  }
  program.end_method(name, output);
}

TEST(GgmlEngineTest, ExplicitDecoderCacheValidatesBothMethodsAtStartup) {
  const DecoderCacheLayer first{0, kOffGraphDim};
  const DecoderCacheLayer second{1, kOffGraphDim, 2 * kOffGraphHeads};
  auto host = GgmlEngineHost::create();
  InstalledCache cache = install_cell_cache(32, 4, ScalarType::Half, {0, 8});
  const auto create = [&](const std::vector<DecoderCacheLayer>& layers,
                          int64_t queries = 3) {
    TestProgram program;
    add_decoder_cache_method(program, "forward", {first, second}, 1, 1);
    add_decoder_cache_method(program, "text_decoder", layers, 3, queries);
    return make_context(*host, program.finish_program(), cache.options);
  };
  auto valid = create({first, second});
  EXPECT_NO_THROW(valid->compile("text_decoder"));
  EXPECT_NO_THROW(valid->compile("forward"));

  const auto rejects = [&](const std::vector<DecoderCacheLayer>& layers,
                           std::string_view reason,
                           int64_t queries = 3) {
    try {
      static_cast<void>(create(layers, queries));
      ADD_FAILURE() << "accepted incompatible decoder cache geometry";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(
          std::string_view(error.what()).find(reason), std::string_view::npos)
          << error.what();
    }
  };
  rejects({first}, "missing layer_id 1");
  rejects({first, first}, "duplicate layer_id 0");
  rejects({first, {2, kOffGraphDim}}, "layer_id 2 is outside the pool");
  rejects(
      {first, {1, 2 * kOffGraphDim}},
      "K/V head dimension disagrees with the cache pool at layer 1");
  rejects(
      {{1, kOffGraphDim}, {0, kOffGraphDim, 2 * kOffGraphHeads}},
      "Q/K/V layout differs from forward at layer 0");
  rejects({first, second}, "query and K/V write row bounds must match", 2);
  rejects(
      {first, {1, kOffGraphDim, 2 * kOffGraphHeads, 1}},
      "layers must advance the same rows");
}

TEST(GgmlEngineTest, ExplicitDecoderCacheValidatesNamedMethodsInIsolation) {
  constexpr char kUnprefixed[] = "kvcache.update_and_attend.default";
  const DecoderCacheLayer first{0, kOffGraphDim};
  auto host = GgmlEngineHost::create();
  auto cache = install_cell_cache(32, 4, ScalarType::Half, {0, 8});
  const auto rejects = [&](const char* method,
                           const char* op,
                           const EngineContextOptions& options,
                           std::string_view reason,
                           int64_t columns = 1) {
    TestProgram program;
    add_decoder_cache_method(program, method, {first}, 3, 3, op, columns);
    try {
      static_cast<void>(make_context(*host, program.finish_program(), options));
      ADD_FAILURE() << "accepted invalid explicit method: " << method;
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(
          std::string_view(error.what()).find(reason), std::string_view::npos)
          << error.what();
    }
  };
  rejects("token_embedding", kUnprefixed, {}, "must not advance KV");
  rejects("text_decoder", kUnprefixed, {}, "need a shared KV cache");
  rejects("text_decoder", kUnprefixed, cache.options, "missing layer_id 1");

  auto single = install_cell_cache(32, 4);
  rejects(
      "text_decoder", kUnprefixed, single.options, "one index per K/V row", 2);
  TestProgram program;
  add_decoder_cache_method(program, "text_decoder", {first}, 3, 3, kUnprefixed);
  auto context = make_context(*host, program.finish_program(), single.options);
  EXPECT_NO_THROW(context->compile("text_decoder"));
}

// Two sequences prefill separately, then decode together in one forward,
// across graph caching modes and both storage types. Storage starts at one
// row, so it regrows as the cells fill.
TEST(GgmlEngineTest, CellCacheServesInterleavedSequences) {
  for (const size_t graphs : {size_t{0}, size_t{4}}) {
    for (const auto& [dtype, tol] :
         {std::pair{ScalarType::Float, 1e-4f},
          std::pair{ScalarType::Half, 2e-2f}}) {
      SCOPED_TRACE(
          "graphs " + std::to_string(graphs) + ", " +
          std::string(scalar_type_name(dtype)));
      InstalledCache cache = install_cell_cache(64, 1, dtype);
      auto host = f32_attention_host(graphs);
      auto prefill_context =
          make_context(*host, make_update_and_attend_program(3), cache.options);
      auto decode_context =
          make_context(*host, make_update_and_attend_program(2), cache.options);
      auto prefill = prefill_context->compile("forward");
      auto decode = decode_context->compile("forward");
      const int32_t a = *cache.batch().seq_new();
      const int32_t b = *cache.batch().seq_new();
      CellReference reference;
      EXPECT_LT(
          reference.step(*prefill, cache.batch(), {{a, 0}, {a, 1}, {a, 2}}),
          tol);
      EXPECT_LT(
          reference.step(*prefill, cache.batch(), {{b, 0}, {b, 1}, {b, 2}}),
          tol);
      for (int64_t pos = 3; pos < 12; ++pos) {
        SCOPED_TRACE(pos);
        EXPECT_LT(
            reference.step(*decode, cache.batch(), {{a, pos}, {b, pos}}), tol);
      }
      EXPECT_EQ(cache.batch().pos(a), 12);
      EXPECT_EQ(cache.batch().pos(b), 12);
    }
  }
}

// A clone shares its source's cells below the fork, and each continues on its
// own; a rewind drops the positions it passes.
TEST(GgmlEngineTest, CellCacheClonesAndRewindsSequences) {
  InstalledCache cache = install_cell_cache(64, 4);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_update_and_attend_program(3), cache.options);
  auto decode_context =
      make_context(*host, make_update_and_attend_program(2), cache.options);
  auto single_context =
      make_context(*host, make_update_and_attend_program(1), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto decode = decode_context->compile("forward");
  auto single = single_context->compile("forward");
  const int32_t a = *cache.batch().seq_new();
  CellReference reference;
  EXPECT_LT(
      reference.step(*prefill, cache.batch(), {{a, 0}, {a, 1}, {a, 2}}), 1e-4f);
  for (int64_t pos = 3; pos < 6; ++pos) {
    EXPECT_LT(reference.step(*single, cache.batch(), {{a, pos}}), 1e-4f);
  }
  const auto b = cache.batch().seq_clone(a, 4);
  ASSERT_TRUE(b.has_value());
  reference.clone(a, *b, 4);
  EXPECT_EQ(cache.batch().pos(*b), 4);
  for (int64_t i = 0; i < 3; ++i) {
    SCOPED_TRACE(i);
    EXPECT_LT(
        reference.step(*decode, cache.batch(), {{a, 6 + i}, {*b, 4 + i}}),
        1e-4f);
  }
  ASSERT_TRUE(cache.batch().rewind(a, 3));
  reference.rewind(a, 3);
  EXPECT_LT(
      reference.step(*single, cache.batch(), {{a, 3}}, /*seed=*/7), 1e-4f);
  EXPECT_LT(
      reference.step(*decode, cache.batch(), {{a, 4}, {*b, 7}}, /*seed=*/7),
      1e-4f);
  // Closing the clone frees its own cells and leaves the source's.
  ASSERT_TRUE(cache.batch().seq_rm(*b));
  EXPECT_LT(
      reference.step(*single, cache.batch(), {{a, 5}}, /*seed=*/7), 1e-4f);
}

// A windowed layer keeps every cell and its mask narrows to the window, within
// a prefill wider than the window too.
TEST(GgmlEngineTest, CellCacheMasksSlidingWindows) {
  for (const int window : {2, 5}) {
    SCOPED_TRACE(window);
    InstalledCache cache =
        install_cell_cache(64, 2, ScalarType::Float, {window});
    auto host = f32_attention_host();
    auto prefill_context =
        make_context(*host, make_update_and_attend_program(3), cache.options);
    auto decode_context =
        make_context(*host, make_update_and_attend_program(2), cache.options);
    auto prefill = prefill_context->compile("forward");
    auto decode = decode_context->compile("forward");
    const int32_t a = *cache.batch().seq_new();
    const int32_t b = *cache.batch().seq_new();
    CellReference reference({window});
    EXPECT_LT(
        reference.step(*prefill, cache.batch(), {{a, 0}, {a, 1}, {a, 2}}),
        1e-4f);
    EXPECT_LT(
        reference.step(*prefill, cache.batch(), {{b, 0}, {a, 3}, {b, 1}}),
        1e-4f);
    for (int64_t i = 0; i < 6; ++i) {
      EXPECT_LT(
          reference.step(*decode, cache.batch(), {{a, 4 + i}, {b, 2 + i}}),
          1e-4f);
    }
  }
}

// The cache places only a declared step whose positions continue each
// sequence.
TEST(GgmlEngineTest, CellCacheRefusesUndeclaredSteps) {
  InstalledCache cache = install_cell_cache(64, 4);
  auto host = f32_attention_host();
  auto context =
      make_context(*host, make_update_and_attend_program(1), cache.options);
  auto executable = context->compile("forward");
  const int32_t a = *cache.batch().seq_new();
  CellReference reference;
  const std::vector<float> q(kOffGraphHeads * kOffGraphDim);
  const std::vector<float> kv_step(kOffGraphKvHeads * kOffGraphDim);
  const auto run_at = [&](int64_t position) {
    executable->set_input(0, q.data(), q.size(), ScalarType::Float);
    executable->set_input(1, kv_step.data(), kv_step.size(), ScalarType::Float);
    executable->set_input(2, kv_step.data(), kv_step.size(), ScalarType::Float);
    executable->set_input(3, &position, 1, ScalarType::Long);
    executable->execute();
  };
  EXPECT_THROW(run_at(0), std::invalid_argument);
  ASSERT_TRUE(cache.batch().declare_step({a}));
  EXPECT_THROW(run_at(1), std::invalid_argument);
  EXPECT_LT(reference.step(*executable, cache.batch(), {{a, 0}}), 1e-4f);
}

// One forward serves a sliding and a full layer from the same cells.
TEST(GgmlEngineTest, CellCacheServesSlidingAndFullLayersInOneForward) {
  InstalledCache cache = install_cell_cache(64, 2, ScalarType::Float, {3, 0});
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_layered_attention_program(3, 2), cache.options);
  auto decode_context =
      make_context(*host, make_layered_attention_program(2, 2), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto decode = decode_context->compile("forward");
  const int32_t a = *cache.batch().seq_new();
  const int32_t b = *cache.batch().seq_new();
  CellReference reference({3, 0});
  EXPECT_LT(
      reference.step(*prefill, cache.batch(), {{a, 0}, {a, 1}, {a, 2}}), 1e-4f);
  EXPECT_LT(
      reference.step(*prefill, cache.batch(), {{b, 0}, {a, 3}, {b, 1}}), 1e-4f);
  for (int64_t i = 0; i < 5; ++i) {
    EXPECT_LT(
        reference.step(*decode, cache.batch(), {{a, 4 + i}, {b, 2 + i}}),
        1e-4f);
  }
}

// A full pool refuses a step until a rewind frees cells.
TEST(GgmlEngineTest, CellCacheRefusesStepsPastAFullPool) {
  InstalledCache cache = install_cell_cache(4, 1);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_update_and_attend_program(3), cache.options);
  auto decode_context =
      make_context(*host, make_update_and_attend_program(2), cache.options);
  auto single_context =
      make_context(*host, make_update_and_attend_program(1), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto decode = decode_context->compile("forward");
  auto single = single_context->compile("forward");
  const int32_t a = *cache.batch().seq_new();
  const int32_t b = *cache.batch().seq_new();
  CellReference reference;
  EXPECT_LT(
      reference.step(*prefill, cache.batch(), {{a, 0}, {a, 1}, {a, 2}}), 1e-4f);
  EXPECT_THROW(
      reference.step(*decode, cache.batch(), {{a, 3}, {b, 0}}),
      std::runtime_error);
  reference.rewind(a, 3);
  reference.rewind(b, 0);
  EXPECT_LT(reference.step(*single, cache.batch(), {{b, 0}}), 1e-4f);
  EXPECT_EQ(cache.batch().pos(a), 3);
  ASSERT_TRUE(cache.batch().rewind(a, 1));
  reference.rewind(a, 1);
  EXPECT_LT(
      reference.step(*decode, cache.batch(), {{a, 1}, {b, 1}}, /*seed=*/2),
      1e-4f);
}

// A forward that fails after placing its step, here on a row outside the
// output, gives its cells back, so the sequences continue where they were.
TEST(GgmlEngineTest, FailedCellStepGivesBackItsCells) {
  InstalledCache cache = install_cell_cache(64, 4);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_update_and_attend_program(3), cache.options);
  auto gather_context = make_context(
      *host, make_update_and_attend_program(2, 0, true), cache.options);
  auto decode_context =
      make_context(*host, make_update_and_attend_program(2), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto gather = gather_context->compile("forward");
  auto decode = decode_context->compile("forward");
  const int32_t a = *cache.batch().seq_new();
  const int32_t b = *cache.batch().seq_new();
  CellReference reference;
  EXPECT_LT(
      reference.step(*prefill, cache.batch(), {{a, 0}, {a, 1}, {a, 2}}), 1e-4f);
  const std::vector<float> q(kOffGraphHeads * 2 * kOffGraphDim);
  const std::vector<float> kv_step(kOffGraphKvHeads * 2 * kOffGraphDim);
  const std::vector<int64_t> positions = {3, 0};
  const int64_t row = 2 * kOffGraphHeads;
  ASSERT_TRUE(cache.batch().declare_step({a, b}));
  gather->set_input(0, q.data(), q.size(), ScalarType::Float);
  gather->set_input(1, kv_step.data(), kv_step.size(), ScalarType::Float);
  gather->set_input(2, kv_step.data(), kv_step.size(), ScalarType::Float);
  gather->set_input(3, positions.data(), positions.size(), ScalarType::Long);
  gather->set_input(4, &row, 1, ScalarType::Long);
  EXPECT_THROW(gather->execute(), std::out_of_range);
  EXPECT_EQ(cache.batch().pos(a), 3);
  EXPECT_EQ(cache.batch().pos(b), 0);
  EXPECT_LT(reference.step(*decode, cache.batch(), {{a, 3}, {b, 0}}), 1e-4f);
}

// A forward ends its step, so running it again without a declaration is
// refused rather than re-served, and cannot undo the step that ran.
TEST(GgmlEngineTest, CellStepEndsWithItsForward) {
  InstalledCache cache = install_cell_cache(64, 4);
  auto host = GgmlEngineHost::create();
  auto gather_context = make_context(
      *host, make_update_and_attend_program(1, 0, true), cache.options);
  auto gather = gather_context->compile("forward");
  const int32_t a = *cache.batch().seq_new();
  const std::vector<float> q(kOffGraphHeads * kOffGraphDim);
  const std::vector<float> kv_step(kOffGraphKvHeads * kOffGraphDim);
  const int64_t position = 0;
  int64_t row = 0;
  gather->set_input(0, q.data(), q.size(), ScalarType::Float);
  gather->set_input(1, kv_step.data(), kv_step.size(), ScalarType::Float);
  gather->set_input(2, kv_step.data(), kv_step.size(), ScalarType::Float);
  gather->set_input(3, &position, 1, ScalarType::Long);
  gather->set_input(4, &row, 1, ScalarType::Long);
  ASSERT_TRUE(cache.batch().declare_step({a}));
  gather->execute();
  row = kOffGraphHeads;
  gather->set_input(4, &row, 1, ScalarType::Long);
  EXPECT_THROW(gather->execute(), std::invalid_argument);
  EXPECT_EQ(cache.batch().pos(a), 1);
}

// positions = raw[order] of a [1, tokens] raw: each of the tokens rows is all
// of raw, so the gather holds tokens * tokens values.
std::vector<uint8_t> make_square_gathered_position_program(int64_t tokens) {
  TestProgram program;
  program.input(
      "q", fbs::ScalarType::FLOAT, {1, kOffGraphHeads, tokens, kOffGraphDim});
  program.input(
      "k", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, kOffGraphDim});
  program.input(
      "v", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, kOffGraphDim});
  program.input("raw", fbs::ScalarType::LONG, {1, tokens});
  program.input("order", fbs::ScalarType::LONG, {tokens});
  program.call(
      "position",
      "torch.ops.aten.index.Tensor",
      {{"self", std::string("raw")}, {"indices", TestOptionalTensors{"order"}}},
      fbs::ScalarType::LONG,
      {tokens, tokens});
  program.call(
      "attention",
      "torch.ops.kvcache.update_and_attend.default",
      {{"q", std::string("q")},
       {"k", std::string("k")},
       {"v", std::string("v")},
       {"position", std::string("position")},
       {"layer_id", int64_t{0}},
       {"scale", kOffGraphScale}},
      fbs::ScalarType::FLOAT,
      {1, kOffGraphHeads, tokens, kOffGraphDim});
  return program.finish("attention");
}

// make_update_and_attend_program whose positions [T, 1] gather a [T] input
// by a second [T] input, as a draft reorders its K/V rows.
std::vector<uint8_t> make_gathered_position_attention_program(int64_t tokens) {
  TestProgram program;
  program.input(
      "q", fbs::ScalarType::FLOAT, {1, kOffGraphHeads, tokens, kOffGraphDim});
  program.input(
      "k", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, kOffGraphDim});
  program.input(
      "v", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, kOffGraphDim});
  program.input("raw", fbs::ScalarType::LONG, {tokens});
  program.input("order", fbs::ScalarType::LONG, {tokens});
  program.call(
      "gathered",
      "torch.ops.aten.index.Tensor",
      {{"self", std::string("raw")}, {"indices", TestOptionalTensors{"order"}}},
      fbs::ScalarType::LONG,
      {tokens});
  program.call(
      "position",
      "torch.ops.aten.unsqueeze.default",
      {{"self", std::string("gathered")}, {"dim", int64_t{-1}}},
      fbs::ScalarType::LONG,
      {tokens, 1});
  program.call(
      "attention",
      "torch.ops.kvcache.update_and_attend.default",
      {{"q", std::string("q")},
       {"k", std::string("k")},
       {"v", std::string("v")},
       {"position", std::string("position")},
       {"layer_id", int64_t{0}},
       {"scale", kOffGraphScale}},
      fbs::ScalarType::FLOAT,
      {1, kOffGraphHeads, tokens, kOffGraphDim});
  return program.finish("attention");
}

// The host reads off-graph positions through a gather of inputs, attending as
// if they were given directly, and refuses a gather outside its source,
// negative rows included.
TEST(GgmlEngineTest, OffGraphPositionsMayGatherInputs) {
  InstalledCache direct_cache = install_cache(16, 16);
  InstalledCache gathered_cache = install_cache(16, 16);
  auto host = GgmlEngineHost::create();
  auto direct_context = make_context(
      *host, make_update_and_attend_program(3), direct_cache.options);
  auto gathered_context = make_context(
      *host,
      make_gathered_position_attention_program(3),
      gathered_cache.options);
  auto direct = direct_context->compile("forward");
  auto gathered = gathered_context->compile("forward");
  std::vector<float> q(kOffGraphHeads * 3 * kOffGraphDim);
  std::vector<float> kv(kOffGraphKvHeads * 3 * kOffGraphDim);
  const std::vector<int64_t> order = {1, 2, 0};
  for (const int64_t start : {0, 3}) {
    for (size_t i = 0; i < q.size(); ++i) {
      q[i] = static_cast<float>(std::sin(0.37 * i + start));
    }
    for (size_t i = 0; i < kv.size(); ++i) {
      kv[i] = static_cast<float>(std::cos(0.23 * i - start));
    }
    const std::vector<int64_t> positions = {start, start + 1, start + 2};
    // raw[order] is positions.
    const std::vector<int64_t> raw = {start + 2, start, start + 1};
    std::vector<float> want(q.size());
    std::vector<float> got(q.size());
    for (EngineExecutable* run : {direct.get(), gathered.get()}) {
      run->set_input(0, q.data(), q.size(), ScalarType::Float);
      run->set_input(1, kv.data(), kv.size(), ScalarType::Float);
      run->set_input(2, kv.data(), kv.size(), ScalarType::Float);
    }
    direct->set_input(3, positions.data(), 3, ScalarType::Long);
    gathered->set_input(3, raw.data(), 3, ScalarType::Long);
    gathered->set_input(4, order.data(), 3, ScalarType::Long);
    direct->execute();
    gathered->execute();
    direct->get_output(0, want.data(), want.size(), ScalarType::Float);
    gathered->get_output(0, got.data(), got.size(), ScalarType::Float);
    EXPECT_EQ(got, want);
  }
  for (const std::vector<int64_t>& outside :
       {std::vector<int64_t>{0, 1, 3}, std::vector<int64_t>{0, 1, -1}}) {
    gathered->set_input(4, outside.data(), 3, ScalarType::Long);
    EXPECT_THROW(gathered->execute(), std::runtime_error);
  }
}

// The peak resident set in KiB: Linux reports ru_maxrss in KiB, macOS in
// bytes.
int64_t peak_rss_kib() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    return -1;
  }
#ifdef __APPLE__
  return usage.ru_maxrss / 1024;
#else
  return usage.ru_maxrss;
#endif
}

// Runs make_square_gathered_position_program(4096) once and exits 0 if execute
// threw while the peak resident set grew by less than 64 MiB.
[[noreturn]] void run_gather_over_the_budget() {
  constexpr int64_t kTokens = 4096;
  InstalledCache cache = install_cache(kTokens, kTokens);
  auto host = GgmlEngineHost::create();
  auto context = make_context(
      *host, make_square_gathered_position_program(kTokens), cache.options);
  auto executable = context->compile("forward");
  const std::vector<float> q(kOffGraphHeads * kTokens * kOffGraphDim);
  const std::vector<float> kv(kOffGraphKvHeads * kTokens * kOffGraphDim);
  std::vector<int64_t> raw(kTokens);
  std::iota(raw.begin(), raw.end(), 0);
  const std::vector<int64_t> order(kTokens, 0);
  executable->set_input(0, q.data(), q.size(), ScalarType::Float);
  executable->set_input(1, kv.data(), kv.size(), ScalarType::Float);
  executable->set_input(2, kv.data(), kv.size(), ScalarType::Float);
  executable->set_input(3, raw.data(), raw.size(), ScalarType::Long);
  executable->set_input(4, order.data(), order.size(), ScalarType::Long);
  const int64_t before = peak_rss_kib();
  bool threw = false;
  try {
    executable->execute();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  const int64_t after = peak_rss_kib();
  std::exit(threw && before >= 0 && after - before < 64 * 1024 ? 0 : 1);
}

// A gather of inputs within the host budget whose result is not (4096 x 4096
// values) is refused before it is built: execute throws without the 128 MiB
// the result would take. It runs in a fresh child process, whose peak
// resident set no earlier test has raised.
TEST(GgmlEngineTest, OffGraphPositionsRefuseAGatherOverTheBudget) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(run_gather_over_the_budget(), ::testing::ExitedWithCode(0), "");
}

// A gather of exactly the host budget (256 x 256 values) is evaluated, and so
// refused as positions of the wrong shape; one more row is over the budget
// and refused as not computable.
TEST(GgmlEngineTest, OffGraphPositionsGatherUpToTheBudget) {
  for (const int tokens : {256, 257}) {
    SCOPED_TRACE(tokens);
    InstalledCache cache = install_cache(tokens, tokens);
    auto host = GgmlEngineHost::create();
    auto context = make_context(
        *host, make_square_gathered_position_program(tokens), cache.options);
    auto executable = context->compile("forward");
    const std::vector<float> q(kOffGraphHeads * tokens * kOffGraphDim);
    const std::vector<float> kv(kOffGraphKvHeads * tokens * kOffGraphDim);
    std::vector<int64_t> raw(tokens);
    std::iota(raw.begin(), raw.end(), 0);
    const std::vector<int64_t> order(tokens, 0);
    executable->set_input(0, q.data(), q.size(), ScalarType::Float);
    executable->set_input(1, kv.data(), kv.size(), ScalarType::Float);
    executable->set_input(2, kv.data(), kv.size(), ScalarType::Float);
    executable->set_input(3, raw.data(), raw.size(), ScalarType::Long);
    executable->set_input(4, order.data(), order.size(), ScalarType::Long);
    try {
      executable->execute();
      ADD_FAILURE() << "execute accepted [T, T] positions";
    } catch (const std::exception& error) {
      EXPECT_NE(
          std::string(error.what())
              .find(
                  tokens == 256 ? "must be [T] or [T, 1]"
                                : "computable on the host"),
          std::string::npos)
          << error.what();
    }
  }
}

// where(raw[order] < 2, a, b): the comparison needs the gathered integers
// exact in F32, which the host bounds by the values of raw.
std::vector<uint8_t> make_gathered_comparison_program(int64_t raw_rows = 4) {
  TestProgram program;
  program.input("raw", fbs::ScalarType::LONG, {raw_rows});
  program.input("order", fbs::ScalarType::LONG, {4});
  program.input("a", fbs::ScalarType::FLOAT, {4});
  program.input("b", fbs::ScalarType::FLOAT, {4});
  program.call(
      "gathered",
      "torch.ops.aten.index.Tensor",
      {{"self", std::string("raw")}, {"indices", TestOptionalTensors{"order"}}},
      fbs::ScalarType::LONG,
      {4});
  program.call(
      "small",
      "torch.ops.aten.lt.Scalar",
      {{"self", std::string("gathered")}, {"other", int64_t{2}}},
      fbs::ScalarType::BOOL,
      {4});
  program.call(
      "y",
      "torch.ops.aten.where.self",
      {{"condition", std::string("small")},
       {"self", std::string("a")},
       {"other", std::string("b")}},
      fbs::ScalarType::FLOAT,
      {4});
  return program.finish("y");
}

TEST(GgmlEngineTest, GatheredIntegersAreBoundedByTheirSource) {
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, make_gathered_comparison_program());
  auto executable = context->compile("forward");
  const std::vector<int64_t> order = {3, 0, 2, 1};
  const std::vector<float> a(4, 1.0f);
  const std::vector<float> b(4, 0.0f);
  executable->set_input(1, order.data(), order.size(), ScalarType::Long);
  executable->set_input(2, a.data(), a.size(), ScalarType::Float);
  executable->set_input(3, b.data(), b.size(), ScalarType::Float);
  const std::vector<int64_t> raw = {0, 1, 2, 3};
  executable->set_input(0, raw.data(), raw.size(), ScalarType::Long);
  executable->execute();
  std::vector<float> y(4);
  executable->get_output(0, y.data(), y.size(), ScalarType::Float);
  EXPECT_EQ(y, (std::vector<float>{0.0f, 1.0f, 0.0f, 1.0f}));
  // 2^24 + 1 is not an F32 integer.
  const std::vector<int64_t> wide = {0, 1, 2, (int64_t{1} << 24) + 1};
  executable->set_input(0, wide.data(), wide.size(), ScalarType::Long);
  EXPECT_THROW(executable->execute(), std::out_of_range);
}

// A source over the host budget is not evaluated, so the gather is bounded by
// every value of its source: one the order never reads still counts.
TEST(GgmlEngineTest, GatheredIntegersOfALargeSourceAreBoundedByIt) {
  constexpr int64_t kRows = int64_t{1} << 16 | 1;
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, make_gathered_comparison_program(kRows));
  auto executable = context->compile("forward");
  const std::vector<int64_t> order = {3, 0, 2, 1};
  const std::vector<float> a(4, 1.0f);
  const std::vector<float> b(4, 0.0f);
  executable->set_input(1, order.data(), order.size(), ScalarType::Long);
  executable->set_input(2, a.data(), a.size(), ScalarType::Float);
  executable->set_input(3, b.data(), b.size(), ScalarType::Float);
  std::vector<int64_t> raw(kRows, 0);
  std::iota(raw.begin(), raw.begin() + 4, 0);
  executable->set_input(0, raw.data(), raw.size(), ScalarType::Long);
  executable->execute();
  std::vector<float> y(4);
  executable->get_output(0, y.data(), y.size(), ScalarType::Float);
  EXPECT_EQ(y, (std::vector<float>{0.0f, 1.0f, 0.0f, 1.0f}));
  raw.back() = (int64_t{1} << 24) + 1;
  executable->set_input(0, raw.data(), raw.size(), ScalarType::Long);
  EXPECT_THROW(executable->execute(), std::out_of_range);
}

// The DFlash cell cache tests use the experimental cache API, as
// cache_test.cpp does.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

// What a DFlash cell cache should hold and attend: per sequence, the K/V of
// the positions it keeps. A step appends each owner's rows, its context then
// its block, at the positions continuing the owner's history. Its queries are
// the owner's last `block` rows (the last row when `block` is 0), and each
// attends every kept row of its owner, or on a windowed layer the rows
// strictly within `window` positions of it either way, by naive softmax
// attention.
class DFlashReference {
 public:
  struct Run {
    int32_t seq;
    int64_t rows;
  };

  DFlashReference(int block, int window) : block_(block), window_(window) {}

  void rewind(int32_t seq, int position) {
    history_[seq].resize(static_cast<size_t>(position));
  }

  // `target` keeps `source`'s first `upto` rows, and its later rows are the
  // ones `source` would write, so the two draft alike.
  void clone(int32_t source, int32_t target, int upto) {
    history_[target].assign(
        history_[source].begin(), history_[source].begin() + upto);
    salt_seq_[target] = salt_seq(source);
  }

  // Runs `runs` through `executable` after `batch` declares them, and returns
  // the largest difference from the reference.
  float step(
      EngineExecutable& executable,
      kv::BatchControl& batch,
      const std::vector<Run>& runs,
      int seed = 0) {
    const int64_t per_owner = std::max(block_, 1);
    int64_t n = 0;
    for (const Run& run : runs) {
      n += run.rows;
    }
    const auto queries = static_cast<int64_t>(runs.size()) * per_owner;
    const int64_t kv_row = kOffGraphKvHeads * kOffGraphDim;
    std::vector<float> q(kOffGraphHeads * queries * kOffGraphDim);
    std::vector<float> k(kOffGraphKvHeads * n * kOffGraphDim);
    std::vector<float> v(k.size());
    std::vector<int64_t> positions;
    std::vector<int32_t> seq_ids;
    // Per query, its sequence and position.
    std::vector<std::pair<int32_t, int64_t>> asked;
    for (const Run& run : runs) {
      std::vector<std::vector<float>>& history = history_[run.seq];
      for (int64_t r = 0; r < run.rows; ++r) {
        const auto t = static_cast<int64_t>(positions.size());
        const auto pos = static_cast<int64_t>(history.size());
        const double salt = 1.3 * salt_seq(run.seq) + seed;
        positions.push_back(pos);
        seq_ids.push_back(run.seq);
        history.emplace_back(2 * kv_row);
        for (int64_t h = 0; h < kOffGraphKvHeads; ++h) {
          for (int64_t d = 0; d < kOffGraphDim; ++d) {
            const auto key = static_cast<float>(
                std::sin(0.3 * pos + 0.7 * h + 0.13 * d + 2 * salt));
            const auto value = static_cast<float>(
                std::cos(0.2 * pos - 0.5 * h + 0.31 * d + salt) *
                (1 + pos % 3));
            k[(h * n + t) * kOffGraphDim + d] = key;
            v[(h * n + t) * kOffGraphDim + d] = value;
            history.back()[h * kOffGraphDim + d] = key;
            history.back()[kv_row + h * kOffGraphDim + d] = value;
          }
        }
        if (r < run.rows - per_owner) {
          continue;
        }
        const auto i = static_cast<int64_t>(asked.size());
        asked.emplace_back(run.seq, pos);
        for (int64_t h = 0; h < kOffGraphHeads; ++h) {
          for (int64_t d = 0; d < kOffGraphDim; ++d) {
            q[(h * queries + i) * kOffGraphDim + d] = static_cast<float>(
                std::sin(0.17 * pos + 0.9 * h - 0.21 * d + salt));
          }
        }
      }
    }
    if (!batch.declare_step(seq_ids)) {
      throw std::runtime_error("reference: the cache refused the step");
    }
    executable.set_input(0, q.data(), q.size(), ScalarType::Float);
    executable.set_input(1, k.data(), k.size(), ScalarType::Float);
    executable.set_input(2, v.data(), v.size(), ScalarType::Float);
    executable.set_input(
        3, positions.data(), positions.size(), ScalarType::Long);
    executable.execute();
    std::vector<float> out(q.size());
    executable.get_output(0, out.data(), out.size(), ScalarType::Float);

    float worst = 0.0f;
    for (int64_t i = 0; i < queries; ++i) {
      const auto [seq, pos] = asked[i];
      const std::vector<std::vector<float>>& history = history_[seq];
      for (int64_t h = 0; h < kOffGraphHeads; ++h) {
        const int64_t kv_head = h / (kOffGraphHeads / kOffGraphKvHeads);
        const float* query = &q[(h * queries + i) * kOffGraphDim];
        std::vector<double> weights(history.size(), 0.0);
        double total = 0.0;
        for (size_t s = 0; s < history.size(); ++s) {
          if (window_ > 0 &&
              std::abs(static_cast<int64_t>(s) - pos) >= window_) {
            continue;
          }
          weights[s] = std::exp(
              std::inner_product(
                  query,
                  query + kOffGraphDim,
                  &history[s][kv_head * kOffGraphDim],
                  0.0) *
              kOffGraphScale);
          total += weights[s];
        }
        for (int64_t d = 0; d < kOffGraphDim; ++d) {
          double sum = 0.0;
          for (size_t s = 0; s < history.size(); ++s) {
            sum += weights[s] * history[s][kv_row + kv_head * kOffGraphDim + d];
          }
          worst = std::max(
              worst,
              std::abs(
                  out[(h * queries + i) * kOffGraphDim + d] -
                  static_cast<float>(sum / total)));
        }
      }
    }
    return worst;
  }

 private:
  int32_t salt_seq(int32_t seq) const {
    const auto it = salt_seq_.find(seq);
    return it == salt_seq_.end() ? seq : it->second;
  }

  int block_;
  int window_;
  std::map<int32_t, std::vector<std::vector<float>>> history_;
  std::map<int32_t, int32_t> salt_seq_;
};

InstalledCache install_dflash_cache(
    int block,
    int window = 0,
    ScalarType kv_dtype = ScalarType::Float) {
  return install_cache(
      64,
      1,
      kv_dtype,
      static_cast<int>(kOffGraphDim),
      {window},
      std::nullopt,
      kv::kind::kBatchedCell,
      {},
      kv::KVQuantImpl::Auto,
      block);
}

// Owners of unequal contexts, the larger id first, draft their blocks in one
// forward: each block attends its owner's context and whole block, including
// later rows, and nothing of the other owner. Rewinding the blocks keeps the
// context for the next round, across graph caching modes and both storage
// types.
TEST(GgmlEngineTest, DFlashCellCacheAttendsContextAndBlocksNonCausally) {
  for (const size_t graphs : {size_t{0}, size_t{4}}) {
    for (const auto& [dtype, tol] :
         {std::pair{ScalarType::Float, 1e-4f},
          std::pair{ScalarType::Half, 2e-2f}}) {
      SCOPED_TRACE(
          "graphs " + std::to_string(graphs) + ", " +
          std::string(scalar_type_name(dtype)));
      InstalledCache cache = install_dflash_cache(2, 0, dtype);
      auto host = f32_attention_host(graphs);
      auto context = make_context(
          *host, make_dflash_attention_program(4, 8), cache.options);
      auto draft = context->compile("forward");
      const int32_t a = *cache.batch().seq_new();
      const int32_t b = *cache.batch().seq_new();
      DFlashReference reference(2, 0);
      for (int round = 0; round < 3; ++round) {
        SCOPED_TRACE(round);
        // Contexts of 3 and 1 rows on the first round, 1 and 3 after.
        const int64_t b_rows = round == 0 ? 5 : 3;
        EXPECT_LT(
            reference.step(
                *draft, cache.batch(), {{b, b_rows}, {a, 8 - b_rows}}, round),
            tol);
        for (const int32_t seq : {a, b}) {
          const int kept = cache.batch().pos(seq) - 2;
          ASSERT_TRUE(cache.batch().rewind(seq, kept));
          reference.rewind(seq, kept);
        }
      }
      EXPECT_EQ(cache.batch().pos(b), 3 + 1 + 1);
      EXPECT_EQ(cache.batch().pos(a), 1 + 3 + 3);
    }
  }
}

// On a windowed layer a query attends the rows strictly within the window on
// either side, so a block's first query sees later block rows and the newest
// context, and not the oldest.
TEST(GgmlEngineTest, DFlashCellCacheWindowsAreSymmetric) {
  InstalledCache cache = install_dflash_cache(4, 3);
  auto host = f32_attention_host();
  auto first_context =
      make_context(*host, make_dflash_attention_program(4, 10), cache.options);
  auto next_context =
      make_context(*host, make_dflash_attention_program(4, 6), cache.options);
  auto first = first_context->compile("forward");
  auto next = next_context->compile("forward");
  const int32_t a = *cache.batch().seq_new();
  DFlashReference reference(4, 3);
  EXPECT_LT(reference.step(*first, cache.batch(), {{a, 10}}), 1e-4f);
  ASSERT_TRUE(cache.batch().rewind(a, 6));
  reference.rewind(a, 6);
  EXPECT_LT(reference.step(*next, cache.batch(), {{a, 6}}, 3), 1e-4f);
}

// A clone of a drafting sequence keeps its context and never its block, cloned
// while the block is in the cache or after the block's rewind, and then drafts
// as its source does.
TEST(GgmlEngineTest, DFlashCellCacheClonesContextWithoutTheBlock) {
  InstalledCache cache = install_dflash_cache(2);
  auto host = f32_attention_host();
  auto first_context =
      make_context(*host, make_dflash_attention_program(2, 5), cache.options);
  auto next_context =
      make_context(*host, make_dflash_attention_program(2, 3), cache.options);
  auto first = first_context->compile("forward");
  auto next = next_context->compile("forward");
  const int32_t a = *cache.batch().seq_new();
  DFlashReference reference(2, 0);
  EXPECT_LT(reference.step(*first, cache.batch(), {{a, 5}}), 1e-4f);
  const std::optional<int32_t> during = cache.batch().seq_clone(a, 3);
  ASSERT_TRUE(cache.batch().rewind(a, 3));
  reference.rewind(a, 3);
  const std::optional<int32_t> after = cache.batch().seq_clone(a, std::nullopt);
  ASSERT_TRUE(during.has_value());
  ASSERT_TRUE(after.has_value());
  std::vector<float> drafted;
  for (const int32_t seq : {a, *during, *after}) {
    SCOPED_TRACE(seq);
    EXPECT_EQ(cache.batch().pos(seq), 3);
    if (seq != a) {
      reference.clone(a, seq, 3);
    }
    EXPECT_LT(reference.step(*next, cache.batch(), {{seq, 3}}, 1), 1e-4f);
    std::vector<float> out(kOffGraphHeads * 2 * kOffGraphDim);
    next->get_output(0, out.data(), out.size(), ScalarType::Float);
    if (seq == a) {
      drafted = out;
    } else {
      EXPECT_EQ(out, drafted);
    }
    ASSERT_TRUE(cache.batch().rewind(seq, 4));
    reference.rewind(seq, 4);
  }
}

// A zero block keeps every row it writes and queries each owner's last row.
TEST(GgmlEngineTest, DFlashCellCacheZeroBlockKeepsItsRows) {
  InstalledCache cache = install_dflash_cache(0);
  auto host = f32_attention_host();
  auto prefill_context =
      make_context(*host, make_dflash_attention_program(2, 5), cache.options);
  auto step_context =
      make_context(*host, make_dflash_attention_program(2, 2), cache.options);
  auto prefill = prefill_context->compile("forward");
  auto step = step_context->compile("forward");
  const int32_t a = *cache.batch().seq_new();
  const int32_t b = *cache.batch().seq_new();
  DFlashReference reference(0, 0);
  EXPECT_LT(reference.step(*prefill, cache.batch(), {{a, 3}, {b, 2}}), 1e-4f);
  EXPECT_LT(reference.step(*step, cache.batch(), {{b, 1}, {a, 1}}), 1e-4f);
  EXPECT_EQ(cache.batch().pos(a), 4);
  EXPECT_EQ(cache.batch().pos(b), 3);
}

// A step whose declared owners query more rows than q holds is refused, and
// gives back its cells: both owners then fill the whole cache.
TEST(GgmlEngineTest, DFlashCellCacheRefusesAQShortOfTheDeclaredQueries) {
  InstalledCache cache = install_dflash_cache(2);
  auto host = f32_attention_host();
  auto context =
      make_context(*host, make_dflash_attention_program(2, 4), cache.options);
  auto draft = context->compile("forward");
  const int32_t a = *cache.batch().seq_new();
  const int32_t b = *cache.batch().seq_new();
  const std::vector<float> q(kOffGraphHeads * 2 * kOffGraphDim);
  const std::vector<float> kv_rows(kOffGraphKvHeads * 4 * kOffGraphDim);
  const std::vector<int64_t> positions = {0, 1, 0, 1};
  ASSERT_TRUE(cache.batch().declare_step({a, a, b, b}));
  draft->set_input(0, q.data(), q.size(), ScalarType::Float);
  draft->set_input(1, kv_rows.data(), kv_rows.size(), ScalarType::Float);
  draft->set_input(2, kv_rows.data(), kv_rows.size(), ScalarType::Float);
  draft->set_input(3, positions.data(), positions.size(), ScalarType::Long);
  EXPECT_THROW(draft->execute(), std::invalid_argument);
  EXPECT_EQ(cache.batch().pos(a), 0);
  EXPECT_EQ(cache.batch().pos(b), 0);
  auto fill_context =
      make_context(*host, make_dflash_attention_program(4, 64), cache.options);
  auto fill = fill_context->compile("forward");
  DFlashReference reference(2, 0);
  EXPECT_LT(reference.step(*fill, cache.batch(), {{a, 32}, {b, 32}}), 1e-4f);
}

// A single-sequence cache cannot hold a DFlash geometry, and a method whose q
// holds fewer rows than its K/V needs one: it compiles over a DFlash cell
// cache only.
TEST(GgmlEngineTest, DFlashAttentionNeedsADFlashCellCache) {
  kv::CacheGeometry geometry;
  geometry.layers.push_back(kv::LayerGeometry{
      .n_kv_heads = static_cast<int>(kOffGraphKvHeads),
      .head_dim = static_cast<int>(kOffGraphDim)});
  geometry.dflash_block_size = 2;
  const kv::CacheConfig cfg{
      .capacity = 16, .kv_dtype = static_cast<int>(ScalarType::Float)};
  EXPECT_THROW(GgmlSequenceCache(geometry, cfg), std::invalid_argument);
  InstalledCache cells = install_cell_cache(16, 4);
  auto host = GgmlEngineHost::create();
  EXPECT_THROW(
      make_context(*host, make_dflash_attention_program(2, 4), cells.options)
          ->compile("forward"),
      std::runtime_error);
  InstalledCache dflash = install_dflash_cache(2);
  EXPECT_NO_THROW(
      make_context(*host, make_dflash_attention_program(2, 4), dflash.options)
          ->compile("forward"));
}

// Every update_and_attend of a DFlash method must query the same rows.
TEST(GgmlEngineTest, DFlashAttentionsOfAMethodQueryTheSameRows) {
  InstalledCache cache = install_cache(
      64,
      1,
      ScalarType::Float,
      kOffGraphDim,
      {0, 0},
      std::nullopt,
      kv::kind::kBatchedCell,
      {},
      kv::KVQuantImpl::Auto,
      2);
  TestProgram program;
  program.input(
      "q2", fbs::ScalarType::FLOAT, {1, kOffGraphHeads, 2, kOffGraphDim});
  program.input(
      "q4", fbs::ScalarType::FLOAT, {1, kOffGraphHeads, 4, kOffGraphDim});
  program.input(
      "k", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, 4, kOffGraphDim});
  program.input(
      "v", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, 4, kOffGraphDim});
  program.input("position", fbs::ScalarType::LONG, {4, 1});
  for (const int64_t layer : {0, 1}) {
    program.call(
        "attention" + std::to_string(layer),
        "torch.ops.kvcache.update_and_attend.default",
        {{"q", std::string(layer == 0 ? "q2" : "q4")},
         {"k", std::string("k")},
         {"v", std::string("v")},
         {"position", std::string("position")},
         {"layer_id", layer},
         {"scale", kOffGraphScale}},
        fbs::ScalarType::FLOAT,
        {1, kOffGraphHeads, layer == 0 ? 2 : 4, kOffGraphDim});
  }
  for (const int64_t layer : {0, 1}) {
    program.call(
        "rows" + std::to_string(layer),
        "torch.ops.aten.sum.dim_IntList",
        {{"self", "attention" + std::to_string(layer)},
         {"dim", std::vector<int64_t>{2}},
         {"keepdim", BoolValue{true}}},
        fbs::ScalarType::FLOAT,
        {1, kOffGraphHeads, 1, kOffGraphDim});
  }
  program.call(
      "sum",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("rows0")}, {"other", std::string("rows1")}},
      fbs::ScalarType::FLOAT,
      {1, kOffGraphHeads, 1, kOffGraphDim});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("sum"), cache.options);
  expect_compile_error(*context, "must see the same tokens and query rows");
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

TEST(GgmlEngineTest, OffGraphAttentionNeedsAMatchingCache) {
  auto host = GgmlEngineHost::create();
  // No cache option.
  EXPECT_THROW(
      make_context(*host, make_update_and_attend_program(1))
          ->compile("forward"),
      std::runtime_error);
  // A key nothing is installed under, and an option the engine does not know.
  EXPECT_THROW(
      make_context(
          *host,
          make_update_and_attend_program(1),
          {{std::string(kv::kCacheKeyOption), "no-such-cache"}}),
      std::invalid_argument);
  EXPECT_THROW(
      make_context(
          *host, make_update_and_attend_program(1), {{"unknown", "value"}}),
      std::invalid_argument);
  // A layer the cache does not have, and K/V shaped unlike the cache.
  InstalledCache cache = install_cache(8, 8);
  EXPECT_THROW(
      make_context(*host, make_update_and_attend_program(1, 1), cache.options)
          ->compile("forward"),
      std::runtime_error);
  InstalledCache narrow = install_cache(8, 8, ScalarType::Float, 4);
  EXPECT_THROW(
      make_context(*host, make_update_and_attend_program(1), narrow.options)
          ->compile("forward"),
      std::runtime_error);
}

// The largest difference from the Q4_1 codec reference over steps that keep
// regrowing a Q4_1 off-graph cache that already holds rows: a 3-token prefill
// and decode to position 12 (from 1 row it grows at 4 and 8), a 72-token
// chunk (to 128 rows), then decode.
float q4_1_cache_error(
    const GgmlEngineOptions& options,
    ScalarType kv_dtype,
    kv::KVQuantImpl impl,
    const char* kind,
    int64_t dim = 32) {
  constexpr int64_t kChunk = 72;
  InstalledCache cache = install_cache(
      128,
      1,
      kv_dtype,
      dim,
      {0},
      std::nullopt,
      kind,
      {kv::KVStorage::Q4_1},
      impl);
  auto host = GgmlEngineHost::create(options);
  const int64_t sizes[] = {3, 1, kChunk};
  std::vector<std::unique_ptr<GgmlEngineContext>> contexts;
  std::vector<std::unique_ptr<EngineExecutable>> executables;
  for (const int64_t tokens : sizes) {
    contexts.push_back(make_context(
        *host,
        make_update_and_attend_program(tokens, 0, false, dim),
        cache.options));
    executables.push_back(contexts.back()->compile("forward"));
  }
  const auto executable = [&](int64_t tokens) -> EngineExecutable& {
    return *executables
        [std::find(std::begin(sizes), std::end(sizes), tokens) -
         std::begin(sizes)];
  };
  std::vector<std::pair<int64_t, int64_t>> steps = {{0, 3}};
  for (int64_t pos = 3; pos < 12; ++pos) {
    steps.emplace_back(pos, 1);
  }
  steps.emplace_back(12, kChunk);
  for (int64_t pos = 12 + kChunk; pos < 16 + kChunk; ++pos) {
    steps.emplace_back(pos, 1);
  }
  float worst = 0.0f;
  if (std::string_view(kind) == kv::kind::kSingle) {
    OffGraphReference reference({0}, dim, kv::KVStorage::Q4_1);
    for (const auto& [start, tokens] : steps) {
      worst =
          std::max(worst, reference.step(executable(tokens), start, tokens));
    }
    return worst;
  }
  const int32_t seq = *cache.batch().seq_new();
  CellReference reference({0}, dim, kv::KVStorage::Q4_1);
  for (const auto& [start, tokens] : steps) {
    std::vector<std::pair<int32_t, int64_t>> cells;
    for (int64_t t = 0; t < tokens; ++t) {
      cells.emplace_back(seq, start + t);
    }
    worst = std::max(
        worst, reference.step(executable(tokens), cache.batch(), cells));
  }
  return worst;
}

// Q4_1 storage matches attention over K/V rounded through the Q4_1 codec, in
// a single-sequence and a cell cache, while the cache regrows around stored
// rows. Emulated rows are dequantized into a floating cache: F32 attention
// over an F32 cache matches at 1e-4, and an F16 cache adds F16 rounding of the
// stored values. Auto stores the blocks: the 72-token chunk converts them to
// F32 for the tiled kernels, which then round them to F16 by default, and
// decode reads them directly, which also rounds Q to 8 bits (measured error
// about 1.3e-3; storing the unrounded values would miss by 0.17). With flash
// attention off or the F32 attention knob set, blocks are converted to F32
// and match like emulated rows.
TEST(GgmlEngineTest, OffGraphQ4_1StorageMatchesTheCodecReference) {
  const GgmlEngineOptions f32_attention{.f32_attention_kv_for_testing = true};
  const GgmlEngineOptions no_flash{.flash_attention = GgmlFlashAttention::Off};
  struct Case {
    const char* name;
    kv::KVQuantImpl impl;
    ScalarType kv_dtype;
    GgmlEngineOptions options;
    float tol;
  };
  const Case cases[] = {
      {"emulated",
       kv::KVQuantImpl::Emulated,
       ScalarType::Float,
       f32_attention,
       1e-4f},
      {"emulated F16",
       kv::KVQuantImpl::Emulated,
       ScalarType::Half,
       f32_attention,
       5e-3f},
      {"auto, F32 attention",
       kv::KVQuantImpl::Auto,
       ScalarType::Float,
       f32_attention,
       1e-4f},
      {"auto, no flash",
       kv::KVQuantImpl::Auto,
       ScalarType::Float,
       no_flash,
       1e-4f},
      {"auto, packed",
       kv::KVQuantImpl::Auto,
       ScalarType::Float,
       GgmlEngineOptions{},
       5e-3f},
  };
  for (const Case& c : cases) {
    for (const char* kind : {kv::kind::kSingle, kv::kind::kBatchedCell}) {
      SCOPED_TRACE(std::string(c.name) + ", " + kind);
      EXPECT_LT(q4_1_cache_error(c.options, c.kv_dtype, c.impl, kind), c.tol);
    }
  }
}

// Auto stores Q4_1 blocks, 20 bytes per 32 values against F32's 128;
// emulated stores the rounded rows as kv_dtype values, as floating storage
// does.
TEST(GgmlEngineTest, OffGraphQ4_1AutoStoresBlocks) {
  constexpr int64_t kDim = 32;
  const auto bytes = [&](std::vector<kv::KVStorage> storage,
                         kv::KVQuantImpl impl) {
    std::optional<kv::KVStorage> codec;
    if (!storage.empty()) {
      codec = storage.front();
    }
    InstalledCache cache = install_cache(
        64,
        64,
        ScalarType::Float,
        kDim,
        {0},
        std::nullopt,
        kv::kind::kSingle,
        std::move(storage),
        impl);
    auto host = GgmlEngineHost::create({});
    auto context = make_context(
        *host,
        make_update_and_attend_program(3, 0, false, kDim),
        cache.options);
    OffGraphReference reference({0}, kDim, codec);
    EXPECT_LT(reference.step(*context->compile("forward"), 0, 3), 5e-3f);
    return context->offgraph_kv_cache_bytes();
  };
  const size_t floating = bytes({}, kv::KVQuantImpl::Auto);
  ASSERT_GT(floating, 0u);
  EXPECT_EQ(bytes({kv::KVStorage::Q4_1}, kv::KVQuantImpl::Emulated), floating);
  EXPECT_EQ(
      bytes({kv::KVStorage::Q4_1}, kv::KVQuantImpl::Auto) * 128, floating * 20);
}

// kv_codec.h's Q4_1 is ggml's block_q4_1 byte for byte, ties included, and
// decodes like ggml's dequantizer.
TEST(GgmlEngineTest, Q4_1CodecMatchesGgmlByteForByte) {
  constexpr int kDim = 256;
  const ggml_type_traits* traits = ggml_get_type_traits(GGML_TYPE_Q4_1);
  std::mt19937 gen(3);
  std::normal_distribution<float> normal(0.0f, 2.0f);
  for (int row = 0; row < 64; ++row) {
    SCOPED_TRACE(row);
    std::vector<float> x(kDim);
    for (int j = 0; j < kDim; ++j) {
      // Every fourth row sits on halves of a 0..15 grid, so codes hit ties.
      x[j] = row % 4 == 0 ? 0.5f * static_cast<float>(j % 31) : normal(gen);
    }
    const size_t bytes =
        kv::encoded_row_bytes(kv::KVStorage::Q4_1, kDim).value();
    ASSERT_EQ(bytes, ggml_row_size(GGML_TYPE_Q4_1, kDim));
    std::vector<uint8_t> ours(bytes);
    std::vector<uint8_t> theirs(bytes);
    ASSERT_TRUE(
        kv::encode_row(kv::KVStorage::Q4_1, x.data(), ours.data(), kDim));
    traits->from_float_ref(x.data(), theirs.data(), kDim);
    EXPECT_EQ(ours, theirs);
    std::vector<float> ours_back(kDim);
    std::vector<float> theirs_back(kDim);
    ASSERT_TRUE(kv::decode_row(
        kv::KVStorage::Q4_1, ours.data(), ours_back.data(), kDim));
    traits->to_float(theirs.data(), theirs_back.data(), kDim);
    // ggml's q * d + m may be contracted to a fused multiply-add.
    for (int j = 0; j < kDim; ++j) {
      EXPECT_NEAR(
          ours_back[j],
          theirs_back[j],
          std::abs(theirs_back[j]) * 0x1p-23f + 0x1p-126f)
          << j;
    }
  }
}

// One packed Q4_1 cache serves contexts with every attention mode: each
// reads the blocks the first one wrote, directly or converted to F32.
TEST(GgmlEngineTest, OffGraphPackedQ4_1ServesEveryAttentionMode) {
  constexpr int64_t kDim = 32;
  InstalledCache packed = install_cache(
      16,
      16,
      ScalarType::Float,
      kDim,
      {0},
      std::nullopt,
      kv::kind::kSingle,
      {kv::KVStorage::Q4_1});
  OffGraphReference reference({0}, kDim, kv::KVStorage::Q4_1);
  auto first = GgmlEngineHost::create({});
  auto prefill = make_context(
      *first,
      make_update_and_attend_program(3, 0, false, kDim),
      packed.options);
  EXPECT_LT(reference.step(*prefill->compile("forward"), 0, 3), 5e-3f);
  int64_t pos = 3;
  for (const GgmlEngineOptions& options :
       {GgmlEngineOptions{.f32_attention_kv_for_testing = true},
        GgmlEngineOptions{.flash_attention = GgmlFlashAttention::Off}}) {
    auto host = GgmlEngineHost::create(options);
    auto decode = make_context(
        *host,
        make_update_and_attend_program(1, 0, false, kDim),
        packed.options);
    EXPECT_LT(reference.step(*decode->compile("forward"), pos++, 1), 1e-4f);
  }
}

// ggml's CPU conversion of quantized blocks indexes elements in 32 bits, so a
// graph refuses an op that converts more; a copy that keeps the blocks moves
// bytes and has no such limit. Nothing here allocates the tensors.
TEST(GgmlEngineTest, QuantizedConversionsStopAtTheirIndexRange) {
  constexpr int64_t kRange = ggml_detail::kMaxQuantizedConversionElements;
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
      ggml_init({
          .mem_size = 16 * ggml_tensor_overhead() + 4 * ggml_graph_overhead(),
          .mem_buffer = nullptr,
          .no_alloc = true,
      }),
      &ggml_free);
  ASSERT_NE(ctx, nullptr);
  const auto graph = [&](int64_t rows, int64_t heads, auto op) {
    ggml_tensor* blocks =
        ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q4_1, 32, rows, heads);
    ggml_cgraph* out = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(out, op(blocks));
    return out;
  };
  const auto to = [&](ggml_type type) {
    return [&, type](ggml_tensor* t) { return ggml_cast(ctx.get(), t, type); };
  };
  const auto keep = [&](ggml_tensor* t) { return ggml_cont(ctx.get(), t); };
  ggml_cgraph* const fits = graph(kRange / 32, 1, to(GGML_TYPE_F32));
  ggml_cgraph* const over = graph(kRange / 32 + 1, 1, to(GGML_TYPE_F32));
  ggml_cgraph* const over_f16 = graph(kRange / 64 + 1, 2, to(GGML_TYPE_F16));
  ggml_cgraph* const kept = graph(kRange / 32 + 1, 1, keep);
  using ggml_detail::check_quantized_conversions;
  EXPECT_NO_THROW(check_quantized_conversions(fits));
  EXPECT_THROW(check_quantized_conversions(over), std::runtime_error);
  EXPECT_THROW(check_quantized_conversions(over_f16), std::runtime_error);
  EXPECT_NO_THROW(check_quantized_conversions(kept));
}

// One packed Q4_1 layer of 32 KV heads x 256 dims, a ring of `window` rows or
// none, which one conversion takes at most kPackedRows rows of.
constexpr int kPackedHeads = 32;
constexpr int kPackedDim = 256;
constexpr int kPackedRows = static_cast<int>(
    ggml_detail::kMaxQuantizedConversionElements / (kPackedHeads * kPackedDim));

kv::CacheGeometry packed_geometry(int window) {
  return kv::CacheGeometry{{kv::LayerGeometry{
      .policy = window > 0
          ? kv::LayerPolicy{kv::LayerPolicy::Kind::Ring, window}
          : kv::LayerPolicy{},
      .n_kv_heads = kPackedHeads,
      .head_dim = kPackedDim}}};
}

kv::CacheConfig packed_config(
    int capacity,
    kv::KVQuantImpl impl = kv::KVQuantImpl::Auto) {
  return kv::CacheConfig{
      .capacity = capacity,
      .kv_dtype = static_cast<int>(ScalarType::Float),
      .initial_capacity = 16,
      .layer_storage = {kv::KVStorage::Q4_1},
      .kv_quant_impl = impl};
}

// Attention converts every KV head of the rows a packed layer holds: a ring's
// rows or, growing, every row up to the capacity, which a cell cache shares
// among its sequences and stores every layer growing in. A CPU context, which
// converts from its tiled kernel's rows, refuses a layer past one conversion.
// The caches allocate no storage before a context reserves it.
TEST(GgmlEngineTest, PackedQ4_1CachesStopAtOneConversion) {
  const auto on_cpu = [](const GgmlKvPool& pool) {
    pool.check_packed_conversions(
        /*gpu=*/false, /*flash_attention=*/true, /*f32_attention_kv=*/false);
  };
  GgmlSequenceCache sequence(packed_geometry(0), packed_config(kPackedRows));
  GgmlCellCache cells(packed_geometry(0), packed_config(kPackedRows));
  EXPECT_NO_THROW(on_cpu(sequence.pool()));
  EXPECT_NO_THROW(on_cpu(cells.pool()));
  GgmlSequenceCache long_sequence(
      packed_geometry(0), packed_config(kPackedRows + 1));
  GgmlCellCache more_cells(packed_geometry(0), packed_config(kPackedRows + 1));
  EXPECT_THROW(on_cpu(long_sequence.pool()), std::invalid_argument);
  EXPECT_THROW(on_cpu(more_cells.pool()), std::invalid_argument);
  GgmlSequenceCache ring(packed_geometry(1024), packed_config(kPackedRows + 1));
  GgmlCellCache ring_cells(
      packed_geometry(1024), packed_config(kPackedRows + 1));
  EXPECT_NO_THROW(on_cpu(ring.pool()));
  EXPECT_THROW(on_cpu(ring_cells.pool()), std::invalid_argument);
  // Emulated layers store floats and convert no blocks.
  GgmlSequenceCache emulated(
      packed_geometry(0),
      packed_config(kPackedRows + 1, kv::KVQuantImpl::Emulated));
  EXPECT_NO_THROW(on_cpu(emulated.pool()));
}

// A device without a free-memory report, such as the CPU, grows its K/V
// storage directly (never host-staged) whatever headroom is asked for.
TEST(GgmlEngineTest, KvGrowthWithoutADeviceMemoryReportIsNotChecked) {
  GgmlCellCache cells(
      kv::CacheGeometry{{kv::LayerGeometry{.n_kv_heads = 2, .head_dim = 64}}},
      kv::CacheConfig{
          .capacity = 64,
          .kv_dtype = static_cast<int>(ScalarType::Float),
          .initial_capacity = 16});
  GgmlKvPool& pool = cells.pool();
  ggml_backend_ptr cpu(
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
  ASSERT_NE(cpu, nullptr);
  const GgmlKvGrowthLimit limit{
      .headroom_bytes = std::numeric_limits<size_t>::max()};

  pool.reserve(cpu.get(), 16, limit);
  pool.reserve(cpu.get(), 17, limit);
  EXPECT_EQ(pool.storage()->rows, 32);
}

// A growth takes the doubling if it fits, else the most rows in multiples of
// 64 that fit, else exactly the rows asked for; storage here takes 1,000
// bytes a row, padded to 4,096.
TEST(GgmlEngineTest, KvGrowthFitsTheLargestStepThatLeavesRoom) {
  const auto bytes = [](int rows) {
    return (static_cast<size_t>(rows) * 1000 + 4095) / 4096 * 4096;
  };
  const auto fit = [&](int least, int most, size_t room) {
    return fit_kv_growth_rows(least, most, 64, room, bytes);
  };

  EXPECT_EQ(fit(129, 256, bytes(256)), 256);
  EXPECT_EQ(fit(129, 256, bytes(200)), 192);
  // The padding gives 191 rows' room to 192.
  EXPECT_EQ(fit(129, 256, bytes(191)), 192);
  EXPECT_EQ(fit(129, 256, bytes(192) - 1), 129);
  EXPECT_EQ(fit(1000, 2048, bytes(1024)), 1024);
  EXPECT_EQ(fit(1000, 2048, bytes(1024) - 1), 1000);
  EXPECT_EQ(fit(1000, 2048, bytes(1000) - 1), std::nullopt);
}

// Growth takes the direct device-to-device path whenever doubling fits in
// `free - headroom`, and falls back to host staging ONLY when it does not,
// reclaiming `old_bytes` before allocating the fitted row count.
TEST(GgmlEngineTest, KvGrowthStagesToHostOnlyWhenDirectGrowthDoesNotFit) {
  const auto bytes = [](int rows) {
    return (static_cast<size_t>(rows) * 1000 + 4095) / 4096 * 4096;
  };
  constexpr size_t kOld = 128000;
  constexpr size_t kHeadroom = 50000;
  const auto plan = [&](size_t free_bytes) {
    return plan_kv_growth(129, 256, 64, free_bytes, kOld, kHeadroom, bytes);
  };

  // 1. Direct doubling fits -> Direct, full `most` (256).
  const auto direct = plan(kHeadroom + bytes(256));
  ASSERT_TRUE(direct.has_value());
  EXPECT_EQ(direct->mode, GgmlKvGrowthMode::Direct);
  EXPECT_EQ(direct->rows, 256);

  // 2. Direct doubling misses by 1 byte, reclaiming old fits 256 -> HostStaged.
  const auto staged_full = plan(kHeadroom + bytes(256) - 1);
  ASSERT_TRUE(staged_full.has_value());
  EXPECT_EQ(staged_full->mode, GgmlKvGrowthMode::HostStaged);
  EXPECT_EQ(staged_full->rows, 256);

  // 3. Reclaiming old fits 192 (largest multiple of 64) -> HostStaged, 192.
  const auto staged_step = plan(kHeadroom + bytes(200) - kOld);
  ASSERT_TRUE(staged_step.has_value());
  EXPECT_EQ(staged_step->mode, GgmlKvGrowthMode::HostStaged);
  EXPECT_EQ(staged_step->rows, 192);

  // 4. Reclaiming old fits only exact `least` (129) -> HostStaged, 129.
  const auto staged_min = plan(kHeadroom + bytes(192) - 1 - kOld);
  ASSERT_TRUE(staged_min.has_value());
  EXPECT_EQ(staged_min->mode, GgmlKvGrowthMode::HostStaged);
  EXPECT_EQ(staged_min->rows, 129);

  // 5. Even reclaiming old cannot fit `least` + headroom -> nullopt (OOM).
  const auto oom = plan(kHeadroom + bytes(129) - 1 - kOld);
  EXPECT_FALSE(oom.has_value());
}

// Host-staged round-trip preserves bytes across mixed F16/Q4_1 flat and ring
// layers after releasing the old allocation, and rejects incompatible target
// tensor layouts or layer counts.
TEST(GgmlEngineTest, KvHostStageRoundTripAndLayoutCheck) {
  ggml_backend_ptr cpu(
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
  ASSERT_NE(cpu, nullptr);
  ggml_backend_buffer_type_t buft =
      ggml_backend_get_default_buffer_type(cpu.get());

  auto make_storage = [&](int flat_rows, int head_dim, int n_kv_heads) {
    GgmlKvPool::Storage storage;
    storage.rows = flat_rows;
    storage.context.reset(ggml_init({
        .mem_size = ggml_tensor_overhead() * 7,
        .mem_buffer = nullptr,
        .no_alloc = true,
    }));
    EXPECT_NE(storage.context, nullptr);
    const std::array<std::pair<ggml_type, bool>, 3> specs = {{
        {GGML_TYPE_F16, false},
        {GGML_TYPE_Q4_1, false},
        {GGML_TYPE_F16, true},
    }};
    for (const auto& [type, is_ring] : specs) {
      GgmlKvPool::Layer layer{.ring = is_ring};
      const int rows = is_ring ? 4 : flat_rows;
      layer.k = ggml_new_tensor_3d(
          storage.context.get(), type, head_dim, rows, n_kv_heads);
      layer.v = ggml_new_tensor_3d(
          storage.context.get(), type, head_dim, rows, n_kv_heads);
      storage.layers.push_back(layer);
    }
    storage.buffer.reset(
        ggml_backend_alloc_ctx_tensors_from_buft(storage.context.get(), buft));
    EXPECT_NE(storage.buffer, nullptr);
    ggml_backend_buffer_clear(storage.buffer.get(), 0);
    return storage;
  };

  std::vector<std::vector<uint8_t>> source_bytes;
  std::vector<GgmlStagedKvTensor> staged;
  {
    auto old_storage = make_storage(/*flat_rows=*/4, /*head_dim=*/64, /*n_kv_heads=*/2);
    for (const auto& layer : old_storage.layers) {
      for (ggml_tensor* tensor : {layer.k, layer.v}) {
        auto& bytes = source_bytes.emplace_back(ggml_nbytes(tensor));
        const size_t seed = source_bytes.size() * 29;
        for (size_t i = 0; i < bytes.size(); ++i) {
          bytes[i] = static_cast<uint8_t>(1 + (seed + i * 17) % 251);
        }
        ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
      }
    }
    staged = stage_kv_storage_to_host(old_storage);
    // old_storage is released here before allocating the grown buffer.
  }

  // Happy path: flat layers grow 4 -> 8 rows, ring stays 4 rows.
  auto grown = make_storage(/*flat_rows=*/8, /*head_dim=*/64, /*n_kv_heads=*/2);
  EXPECT_NO_THROW(restore_kv_storage_from_host(staged, grown));
  size_t idx = 0;
  for (const auto& layer : grown.layers) {
    for (ggml_tensor* to : {layer.k, layer.v}) {
      SCOPED_TRACE(idx);
      const auto& entry = staged[idx];
      const auto& old_bytes = source_bytes[idx++];
      const size_t prefix = static_cast<size_t>(entry.ne1) * entry.nb1;
      std::vector<uint8_t> expected(ggml_nbytes(to), 0);
      for (int64_t h = 0; h < entry.ne2; ++h) {
        std::memcpy(
            expected.data() + static_cast<size_t>(h) * to->nb[2],
            old_bytes.data() + static_cast<size_t>(h) * entry.nb2,
            prefix);
      }
      std::vector<uint8_t> actual(expected.size());
      ggml_backend_tensor_get(to, actual.data(), 0, actual.size());
      EXPECT_EQ(actual, expected);
    }
  }

  // 1. Mismatched nb[1] (head_dim 96 vs 64).
  auto bad_nb1 = make_storage(8, 96, 2);
  EXPECT_THROW(restore_kv_storage_from_host(staged, bad_nb1), std::runtime_error);

  // 2. Shrunk ne[1] (rows 2 < 4).
  auto bad_ne1 = make_storage(2, 64, 2);
  EXPECT_THROW(restore_kv_storage_from_host(staged, bad_ne1), std::runtime_error);

  // 3. Mismatched ne[2] (n_kv_heads 3 != 2).
  auto bad_ne2 = make_storage(8, 64, 3);
  EXPECT_THROW(restore_kv_storage_from_host(staged, bad_ne2), std::runtime_error);

  // 4. Insufficient nb[2] (< head_bytes).
  auto bad_nb2 = make_storage(8, 64, 2);
  const size_t saved_nb2 = bad_nb2.layers[0].k->nb[2];
  bad_nb2.layers[0].k->nb[2] =
      static_cast<size_t>(staged[0].ne1) * staged[0].nb1 - 1;
  EXPECT_THROW(restore_kv_storage_from_host(staged, bad_nb2), std::runtime_error);
  bad_nb2.layers[0].k->nb[2] = saved_nb2;

  // 5. Layer count mismatch (staged truncated by 1).
  auto truncated = staged;
  truncated.pop_back();
  EXPECT_THROW(restore_kv_storage_from_host(truncated, grown), std::runtime_error);
}

// Only where attention converts packed K/V: GPU flash attention reads the
// blocks, so a GPU context with it on serves any capacity; one with it off,
// or with F32 attention K/V for testing, converts like the CPU.
TEST(GgmlEngineTest, PackedQ4_1CachesStopWhereAttentionConverts) {
  GgmlCellCache cells(packed_geometry(0), packed_config(kPackedRows + 1));
  const GgmlKvPool& pool = cells.pool();
  EXPECT_NO_THROW(pool.check_packed_conversions(true, true, false));
  EXPECT_THROW(
      pool.check_packed_conversions(true, false, false), std::invalid_argument);
  EXPECT_THROW(
      pool.check_packed_conversions(true, true, true), std::invalid_argument);
  EXPECT_THROW(
      pool.check_packed_conversions(false, true, false), std::invalid_argument);
}

// A CPU context refuses such a cache when it binds it.
TEST(GgmlEngineTest, CpuContextRefusesAPackedLayerPastOneConversion) {
  constexpr int kDim = 256;
  constexpr int kRows = static_cast<int>(
      ggml_detail::kMaxQuantizedConversionElements / (kOffGraphKvHeads * kDim));
  const auto compile = [&](int capacity) {
    InstalledCache cache = install_cache(
        capacity,
        16,
        ScalarType::Float,
        kDim,
        {0},
        1,
        kv::kind::kSingle,
        {kv::KVStorage::Q4_1});
    auto host = GgmlEngineHost::create(GgmlEngineOptions{});
    make_context(
        *host, make_layered_attention_program(1, 1, kDim), cache.options)
        ->compile("forward");
  };
  EXPECT_NO_THROW(compile(kRows));
  try {
    compile(kRows + 1);
    ADD_FAILURE() << "bound a packed layer past one conversion";
  } catch (const std::exception& error) {
    EXPECT_NE(
        std::string(error.what()).find("convert to floats in one op"),
        std::string::npos)
        << error.what();
  }
}

// The ggml engine stores no Q4_GS32_ZPF16 layer, packed or emulated: the cache
// refuses it at creation rather than storing floats.
TEST(GgmlEngineTest, OffGraphCacheRefusesQ4Gs32Zpf16Storage) {
  register_ggml_cache_builders();
  const kv::LayerGeometry layer{
      .n_kv_heads = static_cast<int>(kOffGraphKvHeads), .head_dim = 32};
  const kv::CacheGeometry geometry{{layer, layer}};
  for (const kv::KVQuantImpl impl :
       {kv::KVQuantImpl::Auto, kv::KVQuantImpl::Emulated}) {
    const kv::CacheConfig cfg{
        .capacity = 8,
        .kv_dtype = static_cast<int>(ScalarType::Float),
        .layer_storage = {kv::KVStorage::FP32, kv::KVStorage::Q4_GS32_ZPF16},
        .kv_quant_impl = impl};
    try {
      (void)GgmlCellCache(geometry, cfg);
      ADD_FAILURE() << "accepted unsupported K/V storage";
    } catch (const std::invalid_argument& error) {
      EXPECT_STREQ(
          error.what(),
          "ggml cache: layer 1 requests unsupported KV storage q4_gs32_zpf16");
    }
    for (const char* kind :
         {kv::kind::kSingle, kv::kind::kBatched, kv::kind::kBatchedCell}) {
      EXPECT_FALSE(kv::CacheFactory::global()
                       .build(kGgmlCacheBackendId, kind, geometry, cfg)
                       .ok())
          << kind;
    }
  }
}

// x[:, rows] of a [1, T, D] x, as Hugging Face selects logits_to_keep rows.
TEST(GgmlEngineTest, GathersRowsAfterALeadingOne) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {1, 6, 8});
  program.input("rows", fbs::ScalarType::LONG, {2});
  program.call(
      "selected",
      "torch.ops.aten.index.Tensor",
      {{"self", std::string("x")},
       {"indices", TestOptionalTensors{std::nullopt, "rows"}}},
      fbs::ScalarType::FLOAT,
      {1, 2, 8});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("selected"));
  auto executable = context->compile("forward");
  std::vector<float> x(48);
  std::iota(x.begin(), x.end(), 0.0f);
  const std::vector<int64_t> rows = {4, 1};
  executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  executable->set_input(1, rows.data(), rows.size(), ScalarType::Long);
  executable->execute();
  EXPECT_EQ(executable->output_sizes(0), (std::vector<int64_t>{1, 2, 8}));
  std::vector<float> out(16);
  executable->get_output(0, out.data(), out.size(), ScalarType::Float);
  for (int64_t i = 0; i < 8; ++i) {
    EXPECT_EQ(out[i], x[4 * 8 + i]);
    EXPECT_EQ(out[8 + i], x[1 * 8 + i]);
  }
  const std::vector<int64_t> outside = {6, 0};
  executable->set_input(1, outside.data(), outside.size(), ScalarType::Long);
  EXPECT_ANY_THROW(executable->execute());
}

TEST(GgmlEngineTest, RejectsQuantizedGraphInputsAndOutputs) {
  TestProgram as_input;
  as_input.input("x", fbs::ScalarType::FLOAT, {1, 256});
  as_input.input("w", fbs::ScalarType::BYTE, {1, 256}, "gguf:q4_k");
  as_input.call(
      "y",
      "torch.ops.aten.linear.default",
      {{"input", std::string("x")}, {"weight", std::string("w")}},
      fbs::ScalarType::FLOAT,
      {1, 1});
  TestProgram as_output;
  as_output.q4_k_weight("weight");
  auto host = GgmlEngineHost::create();
  for (const std::vector<uint8_t>& program :
       {as_input.finish("y"), as_output.finish("weight")}) {
    auto context = make_context(*host, program);
    EXPECT_THROW(context->compile("forward"), std::runtime_error);
  }
}

TEST(GgmlEngineTest, ChecksEmbeddingIndicesOnTheHost) {
  TestProgram program;
  program.q4_k_weight("weight");
  program.input("ids", fbs::ScalarType::LONG, {1, 2});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("ids")}},
      fbs::ScalarType::FLOAT,
      {1, 2, 256});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("rows"));
  auto executable = context->compile("forward");
  std::vector<float> rows(512);
  const std::vector<int64_t> in_range = {0, 0};
  executable->set_input(0, in_range.data(), 2, ScalarType::Long);
  executable->execute();
  executable->get_output(0, rows.data(), rows.size(), ScalarType::Float);
  EXPECT_EQ(std::accumulate(rows.begin(), rows.end(), 0.0f), 768.0f);
  for (const int64_t bad : {int64_t{1}, int64_t{-1}}) {
    SCOPED_TRACE(bad);
    const std::vector<int64_t> ids = {0, bad};
    executable->set_input(0, ids.data(), 2, ScalarType::Long);
    EXPECT_THROW(executable->execute(), std::out_of_range);
  }
}

// A context for `program_bytes` with a `rows`-row int4 weight of 32-weight
// groups and float `scales`. Row r holds q = r + 1, stored as the nibble q + 8.
std::unique_ptr<GgmlEngineContext> make_int4_context(
    GgmlEngineHost& host,
    const std::vector<uint8_t>& program_bytes,
    size_t rows,
    const std::vector<float>& scales) {
  const size_t scale_bytes = scales.size() * sizeof(float);
  const size_t weight_bytes = scales.size() * 16;
  std::vector<uint8_t> safetensors = testing::make_safetensors(
      R"({"weight_scale":{"dtype":"F32","shape":[)" + std::to_string(rows) +
          "," + std::to_string(scales.size() / rows) +
          R"(],"data_offsets":[0,)" + std::to_string(scale_bytes) +
          R"(]},"weight":{"dtype":"U8","shape":[)" +
          std::to_string(weight_bytes) + R"(],"data_offsets":[)" +
          std::to_string(scale_bytes) + "," +
          std::to_string(scale_bytes + weight_bytes) + "]}}",
      scale_bytes + weight_bytes);
  uint8_t* payload =
      safetensors.data() + safetensors.size() - scale_bytes - weight_bytes;
  if (!scales.empty()) {
    std::memcpy(payload, scales.data(), scale_bytes);
  }
  const size_t row_bytes = weight_bytes / rows;
  for (size_t r = 0; r < rows; ++r) {
    std::fill_n(
        payload + scale_bytes + r * row_bytes,
        row_bytes,
        static_cast<uint8_t>(0x99 + 0x11 * r));
  }
  return host.create_ggml_context(
      std::make_shared<const Program>(
          Program::load(program_bytes.data(), program_bytes.size())),
      std::make_shared<const Package>(
          Package::load(OwnedBytes::from_vector(testing::make_zip({
              {kProgramEntry, program_bytes},
              {kSafeTensorsEntry, std::move(safetensors)},
          })))));
}

TEST(GgmlEngineTest, EmbedsInt4RowsWithExactFloatScales) {
  // Three rows of two groups, with scales fp16 can't hold.
  const std::vector<float> scales = {0.1f, 0.3f, 0.7f, 1.1f, 1.3f, 1.7f};
  TestProgram program;
  program.affine_weight("weight", {3, 64});
  program.input("ids", fbs::ScalarType::LONG, {2, 2});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("ids")}},
      fbs::ScalarType::FLOAT,
      {2, 2, 64});
  auto host = GgmlEngineHost::create();
  auto context = make_int4_context(*host, program.finish("rows"), 3, scales);
  auto executable = context->compile("forward");
  EXPECT_EQ(
      context->materialized_constant_bytes(),
      6 * kQ4_0BlockBytes + 6 * sizeof(float));
  const std::vector<int64_t> ids = {2, 0, 1, 2};
  executable->set_input(0, ids.data(), ids.size(), ScalarType::Long);
  executable->execute();
  std::vector<float> rows(4 * 64);
  executable->get_output(0, rows.data(), rows.size(), ScalarType::Float);
  for (size_t i = 0; i < rows.size(); ++i) {
    const int64_t id = ids[i / 64];
    EXPECT_EQ(
        rows[i], static_cast<float>(id + 1) * scales[2 * id + i % 64 / 32])
        << i;
  }
}

TEST(GgmlEngineTest, KeepsFp16ExactScalesOfInt4EmbeddingsInBlocks) {
  const std::vector<float> scales = {0.5f, 0.25f, 0.125f, 2.0f};
  TestProgram program;
  program.affine_weight("weight", {2, 64});
  program.input("ids", fbs::ScalarType::LONG, {3});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("ids")}},
      fbs::ScalarType::FLOAT,
      {3, 64});
  auto host = GgmlEngineHost::create();
  auto context = make_int4_context(*host, program.finish("rows"), 2, scales);
  auto executable = context->compile("forward");
  EXPECT_EQ(context->materialized_constant_bytes(), 4 * kQ4_0BlockBytes);
  const std::vector<int64_t> ids = {1, 0, 1};
  executable->set_input(0, ids.data(), ids.size(), ScalarType::Long);
  executable->execute();
  std::vector<float> rows(3 * 64);
  executable->get_output(0, rows.data(), rows.size(), ScalarType::Float);
  for (size_t i = 0; i < rows.size(); ++i) {
    const int64_t id = ids[i / 64];
    EXPECT_EQ(
        rows[i], static_cast<float>(id + 1) * scales[2 * id + i % 64 / 32])
        << i;
  }
}

// Only an embedding reads the weight, but its write-back updates the Q4_0
// blocks, so they keep the scales: 0.1 and 0.3 narrow to fp16.
TEST(GgmlEngineTest, KeepsScalesOfMutableInt4EmbeddingsInBlocks) {
  const std::vector<float> narrowed = {0.0999755859375f, 0.300048828125f};
  TestProgram program;
  program.affine_weight("weight", {2, 32}, /*mutated=*/true);
  program.input("ids", fbs::ScalarType::LONG, {2});
  program.input("update", fbs::ScalarType::FLOAT, {2, 32});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("ids")}},
      fbs::ScalarType::FLOAT,
      {2, 32});
  program.mutate("weight", "update");
  auto host = GgmlEngineHost::create();
  auto context =
      make_int4_context(*host, program.finish("rows"), 2, {0.1f, 0.3f});
  auto executable = context->compile("forward");
  const std::vector<int64_t> ids = {0, 1};
  const std::vector<float> update(2 * 32, 2.0f);
  std::vector<float> initial;
  for (const int64_t id : ids) {
    initial.insert(
        initial.end(), 32, static_cast<float>(id + 1) * narrowed[id]);
  }
  std::vector<float> rows(2 * 32);
  for (const std::vector<float>& expected : {initial, update}) {
    executable->set_input(0, ids.data(), ids.size(), ScalarType::Long);
    executable->set_input(1, update.data(), update.size(), ScalarType::Float);
    executable->execute();
    executable->get_output(0, rows.data(), rows.size(), ScalarType::Float);
    EXPECT_EQ(rows, expected);
  }
}

// It passes with or without the float row scales;
// EmbedsInt4RowsWithExactFloatScales is the test that needs them.
TEST(GgmlEngineTest, NarrowsScalesOfInt4EmbeddingsSharedWithLinear) {
  // A linear also reads the weight, so its Q4_0 blocks hold the scales in
  // fp16: 0.1 and 0.3 narrow to these.
  const std::vector<float> narrowed = {0.0999755859375f, 0.300048828125f};
  TestProgram program;
  program.affine_weight("weight", {2, 32});
  program.input("ids", fbs::ScalarType::LONG, {3});
  program.input("x", fbs::ScalarType::FLOAT, {1, 32});
  program.call(
      "y",
      "torch.ops.aten.linear.default",
      {{"input", std::string("x")}, {"weight", std::string("weight")}},
      fbs::ScalarType::FLOAT,
      {1, 2});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("ids")}},
      fbs::ScalarType::FLOAT,
      {3, 32});
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  auto context =
      make_int4_context(*host, program.finish("rows"), 2, {0.1f, 0.3f});
  auto executable = context->compile("forward");
  const std::vector<int64_t> ids = {1, 0, 1};
  const std::vector<float> x(32, 1.0f);
  executable->set_input(0, ids.data(), ids.size(), ScalarType::Long);
  executable->set_input(1, x.data(), x.size(), ScalarType::Float);
  executable->execute();
  std::vector<float> rows(3 * 32);
  executable->get_output(0, rows.data(), rows.size(), ScalarType::Float);
  for (size_t i = 0; i < rows.size(); ++i) {
    const int64_t id = ids[i / 32];
    EXPECT_EQ(rows[i], static_cast<float>(id + 1) * narrowed[id]) << i;
  }
}

// Each (method, data key) runs make_context's q4_k linear over an input whose
// row count is the method's position plus one.
std::vector<uint8_t> make_q4k_linear_methods(
    const std::vector<std::pair<std::string, std::string>>& methods) {
  TestProgram program;
  int64_t rows = 1;
  for (const auto& [name, key] : methods) {
    program.input("x", fbs::ScalarType::FLOAT, {rows, 256});
    program.q4_k_weight("w", {1, 256}, "gguf:q4_k", key.c_str());
    program.call(
        "y",
        "torch.ops.aten.linear.default",
        {{"input", std::string("x")}, {"weight", std::string("w")}},
        fbs::ScalarType::FLOAT,
        {rows, 1});
    program.end_method(name, "y");
    ++rows;
  }
  return program.finish_program();
}

std::vector<float> run_linear(EngineExecutable& executable) {
  const std::vector<float> input(executable.input_sizes(0).at(0) * 256, 1.0f);
  executable.set_input(0, input.data(), input.size(), ScalarType::Float);
  executable.execute();
  std::vector<float> output(executable.output_sizes(0).at(0));
  executable.get_output(0, output.data(), output.size(), ScalarType::Float);
  return output;
}

TEST(GgmlEngineTest, MethodsShareConstantStorage) {
  const std::vector<uint8_t> program = make_q4k_linear_methods(
      {{"a", "weight"}, {"b", "weight"}, {"c", "weight"}});
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  auto shared = make_context(*host, program);
  std::vector<std::unique_ptr<EngineExecutable>> executables;
  for (const char* method : {"a", "b", "c"}) {
    executables.push_back(shared->compile(method));
    EXPECT_EQ(shared->materialized_constant_bytes(), kQ4KBlockBytes) << method;
  }
  for (size_t i = 0; i < executables.size(); ++i) {
    auto alone = make_context(*host, program);
    auto reference = alone->compile(std::string(1, static_cast<char>('a' + i)));
    EXPECT_EQ(run_linear(*executables[i]), run_linear(*reference));
  }
}

// The methods share one compute buffer, reserved at compile for the largest
// worst case; running them in turn, cached or not, allocates nothing more.
// Method "a" doubles x; method "b" adds x to itself `adds` times, so its
// graph has more nodes.
std::vector<uint8_t> make_short_and_long_methods(int adds) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {4});
  program.call(
      "y",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("x")}, {"other", 2.0}},
      fbs::ScalarType::FLOAT,
      {4});
  program.end_method("a", "y");
  program.input("x", fbs::ScalarType::FLOAT, {4});
  std::string sum = "x";
  for (int i = 0; i < adds; ++i) {
    const std::string next = "s" + std::to_string(i);
    program.call(
        next,
        "torch.ops.aten.add.Tensor",
        {{"self", sum}, {"other", std::string("x")}},
        fbs::ScalarType::FLOAT,
        {4});
    sum = next;
  }
  program.end_method("b", sum);
  return program.finish_program();
}

std::vector<float> run_on(EngineExecutable& executable, float x) {
  const std::vector<float> input(4, x);
  executable.set_input(0, input.data(), input.size(), ScalarType::Float);
  executable.execute();
  std::vector<float> output(4);
  executable.get_output(0, output.data(), output.size(), ScalarType::Float);
  return output;
}

// Compiling "b" after "a" ran frees the compute buffers "a"'s cached graph
// was laid out in: they grow for "b"'s larger worst case, or, with no minimum
// graph size, a larger scheduler replaces them. "a" must replay from its
// built state, not those buffers.
TEST(GgmlEngineTest, CachedGraphReplaysAfterItsComputeBuffersAreFreed) {
  for (const size_t graph_size : {size_t{1}, size_t{4096}}) {
    SCOPED_TRACE(graph_size);
    auto host = GgmlEngineHost::create(
        GgmlEngineOptions{.graph_size = graph_size, .max_cached_graphs = 2});
    auto context = make_context(*host, make_short_and_long_methods(64));
    auto a = context->compile("a");
    EXPECT_EQ(run_on(*a, 1.0f), std::vector<float>(4, 2.0f));
    auto b = context->compile("b");
    EXPECT_EQ(run_on(*a, 2.0f), std::vector<float>(4, 4.0f));
    EXPECT_EQ(run_on(*b, 1.0f), std::vector<float>(4, 65.0f));
    EXPECT_EQ(run_on(*a, 3.0f), std::vector<float>(4, 6.0f));
  }
}

// Two methods whose graphs have as many nodes and leafs, of equal sizes, but
// whose results live differently: "chain" consumes each result in the next
// node, "fan" adds two results computed from x.
std::vector<uint8_t> make_chain_and_fan_methods() {
  TestProgram program;
  const auto call = [&program](
                        const std::string& name,
                        const char* op,
                        const std::string& self,
                        const std::string& other) {
    program.call(
        name,
        op,
        {{"self", self}, {"other", other}},
        fbs::ScalarType::FLOAT,
        {4});
  };
  program.input("x", fbs::ScalarType::FLOAT, {4});
  call("y1", "torch.ops.aten.add.Tensor", "x", "x");
  call("y2", "torch.ops.aten.mul.Tensor", "y1", "x");
  call("y3", "torch.ops.aten.add.Tensor", "y2", "x");
  program.end_method("chain", "y3");
  program.input("x", fbs::ScalarType::FLOAT, {4});
  call("y1", "torch.ops.aten.add.Tensor", "x", "x");
  call("y2", "torch.ops.aten.mul.Tensor", "x", "x");
  call("y3", "torch.ops.aten.add.Tensor", "y1", "y2");
  program.end_method("fan", "y3");
  return program.finish_program();
}

// ggml's allocator lays a graph out from the plan it made last when the two
// graphs' node and leaf counts match and every tensor fits. Laid out from
// "chain"'s plan, "fan" would overwrite x + x with x * x before adding them.
TEST(GgmlEngineTest, EachGraphIsLaidOutFromItsOwnPlan) {
  for (const size_t max_cached_graphs : {size_t{0}, size_t{1}, size_t{2}}) {
    SCOPED_TRACE(max_cached_graphs);
    auto host = GgmlEngineHost::create(
        GgmlEngineOptions{.max_cached_graphs = max_cached_graphs});
    auto context = make_context(*host, make_chain_and_fan_methods());
    auto fan = context->compile("fan");
    auto chain = context->compile("chain");
    EXPECT_EQ(run_on(*fan, 3.0f), std::vector<float>(4, 15.0f));
    EXPECT_EQ(run_on(*chain, 3.0f), std::vector<float>(4, 21.0f));
    EXPECT_EQ(run_on(*fan, 2.0f), std::vector<float>(4, 8.0f));
  }
}

TEST(GgmlEngineTest, MethodsShareOneComputeBuffer) {
  const std::vector<std::string> methods = {"a", "b", "c"};
  const std::vector<uint8_t> program = make_q4k_linear_methods(
      {{"a", "weight"}, {"b", "weight"}, {"c", "weight"}});
  for (const size_t max_cached_graphs : {size_t{0}, size_t{1}, size_t{2}}) {
    SCOPED_TRACE(max_cached_graphs);
    auto host = GgmlEngineHost::create(GgmlEngineOptions{
        .max_cached_graphs = max_cached_graphs,
        .dequantize_weight_only_for_testing = false});
    size_t largest = 0;
    std::vector<std::vector<float>> expected;
    for (const std::string& method : methods) {
      auto alone = make_context(*host, program);
      auto executable = alone->compile(method);
      largest = std::max(largest, alone->compute_buffer_bytes());
      expected.push_back(run_linear(*executable));
    }
    auto shared = make_context(*host, program);
    std::vector<std::unique_ptr<EngineExecutable>> executables;
    executables.reserve(methods.size());
    for (const std::string& method : methods) {
      executables.push_back(shared->compile(method));
    }
    EXPECT_EQ(shared->compute_buffer_bytes(), largest);
    const size_t allocations = shared->compute_buffer_allocations();
    for (int round = 0; round < 3; ++round) {
      for (size_t i = 0; i < methods.size(); ++i) {
        EXPECT_EQ(run_linear(*executables[i]), expected[i]);
      }
    }
    EXPECT_EQ(shared->compute_buffer_allocations(), allocations);
    EXPECT_EQ(shared->compute_buffer_bytes(), largest);
  }
}

// to_native names a method's constants by method, and the package dedupes
// equal bytes to one owner.
TEST(GgmlEngineTest, MethodsShareConstantsTheirKeysAlias) {
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  auto context = make_context(
      *host,
      make_q4k_linear_methods({{"a", "a/weight"}, {"b", "b/weight"}}),
      {},
      "a/weight",
      R"({"b/weight":"a/weight"})");
  auto a = context->compile("a");
  auto b = context->compile("b");
  EXPECT_EQ(context->materialized_constant_bytes(), kQ4KBlockBytes);
  EXPECT_EQ(run_linear(*b), std::vector<float>(2, 384.0f));
}

// A shared constant is loaded again once no executable holds it.
TEST(GgmlEngineTest, SharedConstantLivesWithItsLastExecutable) {
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  auto context = make_context(
      *host, make_q4k_linear_methods({{"a", "weight"}, {"b", "weight"}}));
  auto a = context->compile("a");
  auto b = context->compile("b");
  a.reset();
  EXPECT_EQ(run_linear(*b), std::vector<float>(2, 384.0f));
  EXPECT_EQ(context->materialized_constant_bytes(), kQ4KBlockBytes);
  b.reset();
  b = context->compile("b");
  EXPECT_EQ(context->materialized_constant_bytes(), 2 * kQ4KBlockBytes);
}

SharedConstantCandidates share_weight(
    std::shared_ptr<const SharedConstants> source,
    SharePolicy policy,
    std::string source_key = "weight") {
  return {
      .source = std::move(source),
      .keys = {{"weight", std::move(source_key)}},
      .policy = policy};
}

// A context that shares another's packed weight uses its storage instead of
// loading it, under either policy, and only the source lends it (the engine
// contract checks what sharing contexts compute and keep).
TEST(GgmlEngineTest, SharedConstantsReuseIdenticalStorage) {
  for (const SharePolicy policy :
       {SharePolicy::kIfIdentical, SharePolicy::kRequired}) {
    auto host = GgmlEngineHost::create(kAllowActivationQuant);
    const std::vector<uint8_t> program = make_linear_program();
    auto source = make_context(*host, program);
    auto source_linear = source->compile("forward");
    std::unique_ptr<EngineContext> context =
        host->create_context_sharing_constants(
            load_program(program),
            make_package(program),
            {},
            share_weight(source->export_constants({"weight"}), policy));
    auto& sharing = dynamic_cast<GgmlEngineContext&>(*context);
    auto linear = sharing.compile("forward");
    EXPECT_EQ(sharing.materialized_constant_bytes(), 0);
    EXPECT_EQ(sharing.deduped_constant_bytes(), kQ4KBlockBytes);
    EXPECT_EQ(source->deduped_constant_bytes(), 0);
    try {
      sharing.export_constants({"weight"});
      ADD_FAILURE() << "a borrower lent the source's weight";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(
          std::string(error.what()).find("only that context lends"),
          std::string::npos)
          << error.what();
    }
  }
}

// Keys that alias one stored constant, as a tied head's do, use one copy of
// the source's storage (the engine contract checks their bindings).
TEST(GgmlEngineTest, SharedConstantsServeAliasedKeys) {
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  auto source = make_context(*host, make_linear_program());
  auto source_linear = source->compile("forward");
  const std::vector<uint8_t> program =
      make_q4k_linear_methods({{"a", "a/weight"}, {"b", "b/weight"}});
  std::unique_ptr<EngineContext> context =
      host->create_context_sharing_constants(
          load_program(program),
          make_package(program, "a/weight", R"({"b/weight":"a/weight"})"),
          {},
          {.source = source->export_constants({"weight"}),
           .keys = {{"a/weight", "weight"}, {"b/weight", "weight"}},
           .policy = SharePolicy::kRequired});
  auto& sharing = dynamic_cast<GgmlEngineContext&>(*context);
  auto a = sharing.compile("a");
  auto b = sharing.compile("b");
  EXPECT_EQ(sharing.materialized_constant_bytes(), 0);
  EXPECT_EQ(sharing.deduped_constant_bytes(), kQ4KBlockBytes);
}

// A context sharing constants runs on the CPU threads its policy names, F32
// attention inputs change its attention as they do a context's without
// sharing, and that policy is refused over an F16 cache or none (the engine
// contract checks that it still shares and computes alike).
TEST(GgmlEngineTest, SharingContextsRunUnderAnExecutionPolicy) {
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  const std::vector<uint8_t> linear_program = make_linear_program();
  auto source = make_context(*host, linear_program);
  auto source_linear = source->compile("forward");
  std::unique_ptr<EngineContext> context =
      host->create_context_sharing_constants_with_policy(
          load_program(linear_program),
          make_package(linear_program),
          {},
          share_weight(
              source->export_constants({"weight"}), SharePolicy::kRequired),
          {.cpu_threads = 2});
  auto& sharing = dynamic_cast<GgmlEngineContext&>(*context);
  auto linear = sharing.compile("forward");
  EXPECT_EQ(sharing.materialized_constant_bytes(), 0);
  EXPECT_EQ(sharing.cpu_threads(), 2);
  EXPECT_EQ(source->cpu_threads(), 0);

  const auto bytes = make_update_and_attend_program(3);
  auto program = std::make_shared<const Program>(
      Program::load(bytes.data(), bytes.size()));
  auto package = std::make_shared<const Package>(Package::load(
      OwnedBytes::from_vector(testing::make_zip({{kProgramEntry, bytes}}))));
  const EngineExecutionPolicy f32{.f32_attention_kv_for_testing = true};
  auto f32_cache = install_cache(64, 4);
  auto inherited_cache = install_cache(64, 4);
  auto f32_context = host->create_context_sharing_constants_with_policy(
      program, package, f32_cache.options, {}, f32);
  auto inherited = host->create_context_sharing_constants(
      program, package, inherited_cache.options, {});
  auto f32_forward = f32_context->compile("forward");
  auto inherited_forward = inherited->compile("forward");
  EXPECT_LT(OffGraphReference().step(*f32_forward, 0, 3), 1e-4f);
  EXPECT_GT(OffGraphReference().step(*inherited_forward, 0, 3), 1e-4f);

  auto half_cache = install_cache(64, 4, ScalarType::Half);
  for (const EngineContextOptions& options :
       {half_cache.options, EngineContextOptions{}}) {
    try {
      host->create_context_sharing_constants_with_policy(
          program, package, options, {}, f32);
      ADD_FAILURE() << "F32 attention inputs ran without an FP32 cache";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(
          std::string(error.what())
              .find("F32 attention inputs require CPU and an off-graph "
                    "FP32 KV cache"),
          std::string::npos)
          << error.what();
    }
  }
}

// A weight of another checkpoint, with the same metadata and other bytes,
// loads its own storage (the engine contract checks what it computes and
// that required sharing refuses it).
TEST(GgmlEngineTest, SharedConstantsOfOtherBytesLoadTheirOwn) {
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  const std::vector<uint8_t> program = make_linear_program();
  auto source = make_context(*host, program);
  auto source_linear = source->compile("forward");
  std::unique_ptr<EngineContext> context =
      host->create_context_sharing_constants(
          load_program(program),
          make_package(program, "weight", "", /*nibbles=*/0x31),
          {},
          share_weight(
              source->export_constants({"weight"}), SharePolicy::kIfIdentical));
  auto& own = dynamic_cast<GgmlEngineContext&>(*context);
  auto linear = own.compile("forward");
  EXPECT_EQ(own.materialized_constant_bytes(), kQ4KBlockBytes);
  EXPECT_EQ(own.deduped_constant_bytes(), 0);
}

// Constants are lent only self-contained: an AffineGroup weight's values
// depend on its scales. Candidates with no source name none (the engine
// contract checks the other mismatches).
TEST(GgmlEngineTest, SharedConstantsMustMatchTheSourceExactly) {
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  const std::vector<uint8_t> program = make_linear_program();
  try {
    host->create_context_sharing_constants(
        load_program(program),
        make_package(program),
        {},
        share_weight(nullptr, SharePolicy::kRequired));
    ADD_FAILURE() << "kRequired accepted candidates with no source";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(
        std::string(error.what()).find("name no source"), std::string::npos)
        << error.what();
  }
  const std::vector<uint8_t> int4_program = make_linear_program(
      "torch.ops.aten.linear.default", /*with_cache=*/false, /*affine=*/true);
  std::vector<uint8_t> safetensors =
      testing::make_safetensors(kQ4_0SafeTensorsHeader, 16 + 128);
  auto int4 = host->create_ggml_context(
      load_program(int4_program),
      std::make_shared<const Package>(
          Package::load(OwnedBytes::from_vector(testing::make_zip({
              {kProgramEntry, int4_program},
              {kSafeTensorsEntry, std::move(safetensors)},
          })))));
  auto int4_linear = int4->compile("forward");
  EXPECT_THROW(int4->export_constants({"weight"}), std::invalid_argument);
}

// An embedding-only weight loads as unit-scale blocks with float row scales,
// a linear's as blocks holding the scales, so each method keeps its own copy.
TEST(GgmlEngineTest, MethodsTransformingAConstantDifferentlyKeepCopies) {
  TestProgram program;
  program.affine_weight("weight", {2, 32});
  program.input("ids", fbs::ScalarType::LONG, {3});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("ids")}},
      fbs::ScalarType::FLOAT,
      {3, 32});
  program.end_method("rows", "rows");
  program.affine_weight("weight", {2, 32});
  program.input("x", fbs::ScalarType::FLOAT, {1, 32});
  program.call(
      "y",
      "torch.ops.aten.linear.default",
      {{"input", std::string("x")}, {"weight", std::string("weight")}},
      fbs::ScalarType::FLOAT,
      {1, 2});
  program.end_method("project", "y");
  const std::vector<uint8_t> bytes = program.finish_program();
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  const auto alone = [&](const char* method) {
    auto context = make_int4_context(*host, bytes, 2, {0.1f, 0.3f});
    context->compile(method);
    return context->materialized_constant_bytes();
  };
  auto shared = make_int4_context(*host, bytes, 2, {0.1f, 0.3f});
  auto rows = shared->compile("rows");
  auto project = shared->compile("project");
  EXPECT_EQ(
      shared->materialized_constant_bytes(), alone("rows") + alone("project"));
  const std::vector<int64_t> ids = {1, 0, 1};
  rows->set_input(0, ids.data(), ids.size(), ScalarType::Long);
  rows->execute();
  std::vector<float> gathered(3 * 32);
  rows->get_output(0, gathered.data(), gathered.size(), ScalarType::Float);
  // Row r holds q = r + 1 at scale 0.1 or 0.3, exact in the float row scales.
  for (size_t i = 0; i < gathered.size(); ++i) {
    const int64_t id = ids[i / 32];
    EXPECT_EQ(gathered[i], static_cast<float>(id + 1) * (id == 0 ? 0.1f : 0.3f))
        << i;
  }
}

// Two embedding-only methods load the weight as unit-scale blocks plus float
// row scales once, and both gather the exact rows.
TEST(GgmlEngineTest, MethodsShareSplitInt4RowScales) {
  TestProgram program;
  for (const char* method : {"a", "b"}) {
    program.affine_weight("weight", {2, 32});
    program.input("ids", fbs::ScalarType::LONG, {2});
    program.call(
        "rows",
        "torch.ops.aten.embedding.default",
        {{"weight", std::string("weight")}, {"indices", std::string("ids")}},
        fbs::ScalarType::FLOAT,
        {2, 32});
    program.end_method(method, "rows");
  }
  const std::vector<uint8_t> bytes = program.finish_program();
  auto host = GgmlEngineHost::create();
  auto alone = make_int4_context(*host, bytes, 2, {0.1f, 0.3f});
  alone->compile("a");
  auto shared = make_int4_context(*host, bytes, 2, {0.1f, 0.3f});
  auto a = shared->compile("a");
  auto b = shared->compile("b");
  EXPECT_EQ(
      shared->materialized_constant_bytes(),
      alone->materialized_constant_bytes());
  const std::vector<int64_t> ids = {1, 0};
  std::vector<float> expected(32, 2.0f * 0.3f);
  expected.insert(expected.end(), 32, 1.0f * 0.1f);
  for (EngineExecutable* executable : {a.get(), b.get()}) {
    executable->set_input(0, ids.data(), ids.size(), ScalarType::Long);
    executable->execute();
    std::vector<float> rows(64);
    executable->get_output(0, rows.data(), rows.size(), ScalarType::Float);
    EXPECT_EQ(rows, expected);
  }
}

// An int64 constant loads narrowed to int32 once for both methods.
TEST(GgmlEngineTest, MethodsShareNarrowedInt64Constants) {
  TestProgram program;
  for (const char* method : {"a", "b"}) {
    program.input("x", fbs::ScalarType::LONG, {3});
    program.long_constant("offsets", {3});
    program.call(
        "y",
        "torch.ops.aten.add.Tensor",
        {{"self", std::string("x")}, {"other", std::string("offsets")}},
        fbs::ScalarType::LONG,
        {3});
    program.end_method(method, "y");
  }
  const std::vector<uint8_t> bytes = program.finish_program();
  const std::vector<int64_t> offsets = {10, 20, 30};
  std::vector<uint8_t> safetensors = testing::make_safetensors(
      R"({"offsets":{"dtype":"I64","shape":[3],"data_offsets":[0,24]}})", 24);
  std::memcpy(safetensors.data() + safetensors.size() - 24, offsets.data(), 24);
  auto host = GgmlEngineHost::create();
  auto context = host->create_ggml_context(
      std::make_shared<const Program>(
          Program::load(bytes.data(), bytes.size())),
      std::make_shared<const Package>(
          Package::load(OwnedBytes::from_vector(testing::make_zip({
              {kProgramEntry, bytes},
              {kSafeTensorsEntry, std::move(safetensors)},
          })))));
  auto a = context->compile("a");
  auto b = context->compile("b");
  EXPECT_EQ(context->materialized_constant_bytes(), 3 * sizeof(int32_t));
  const std::vector<int64_t> x = {1, 2, 3};
  for (EngineExecutable* executable : {a.get(), b.get()}) {
    executable->set_input(0, x.data(), x.size(), ScalarType::Long);
    executable->execute();
    std::vector<int64_t> y(3);
    executable->get_output(0, y.data(), y.size(), ScalarType::Long);
    EXPECT_EQ(y, (std::vector<int64_t>{11, 22, 33}));
  }
}

// A file removed when it goes out of scope.
struct TempPath {
  std::filesystem::path path;
  ~TempPath() {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
  }
};

// A package of `program_bytes` and a safetensors member of `header` and
// `payload`, written to `path` and mapped, its payload starting
// `misalignment` bytes past a multiple of 64 in the file, and so in the
// page-aligned mapping.
Package load_mapped_package(
    const std::filesystem::path& path,
    const std::vector<uint8_t>& program_bytes,
    std::string header,
    ByteSpan payload,
    size_t misalignment,
    const std::string& metadata = "") {
  // The safetensors member comes first, so its payload starts right after the
  // local header, name, size prefix and JSON header.
  const size_t payload_offset =
      30 + std::strlen(kSafeTensorsEntry) + sizeof(uint64_t) + header.size();
  header.append((64 + misalignment - payload_offset % 64) % 64, ' ');
  std::vector<uint8_t> safetensors =
      testing::make_safetensors(header, payload.size());
  std::ranges::copy(payload, safetensors.end() - payload.size());
  std::vector<testing::StoredMember> members = {
      {kSafeTensorsEntry, std::move(safetensors)},
      {kProgramEntry, program_bytes},
  };
  if (!metadata.empty()) {
    members.push_back(
        {kMetadataEntry,
         std::vector<uint8_t>(metadata.begin(), metadata.end())});
  }
  const std::vector<uint8_t> zip = testing::make_zip(members);
  std::ofstream(path, std::ios::binary)
      .write(
          reinterpret_cast<const char*>(zip.data()),
          static_cast<std::streamsize>(zip.size()));
  return Package::load(path.string());
}

std::shared_ptr<const Package> make_mapped_package(
    const std::filesystem::path& path,
    const std::vector<uint8_t>& program_bytes,
    std::string header,
    ByteSpan payload,
    size_t misalignment) {
  return std::make_shared<const Package>(load_mapped_package(
      path, program_bytes, std::move(header), payload, misalignment));
}

template <typename T>
ByteSpan bytes_of(const std::vector<T>& values) {
  return ByteSpan(
      reinterpret_cast<const uint8_t*>(values.data()),
      values.size() * sizeof(T));
}

// A context for `program_bytes` whose package holds float `constants`.
std::unique_ptr<GgmlEngineContext> make_float_constant_context(
    GgmlEngineHost& host,
    const std::vector<uint8_t>& program_bytes,
    const std::vector<FloatConstant>& constants) {
  return host.create_ggml_context(
      load_program(program_bytes),
      make_float_constant_package(program_bytes, constants));
}

// scaled = 2 * table[tokens] over [1, 3, 4], hidden = scaled + bias, and
// out = 3 * hidden: an embedding a prepared method may take as an input.
std::vector<uint8_t> make_embedding_program() {
  TestProgram program;
  program.input("tokens", fbs::ScalarType::LONG, {1, 3});
  program.input("bias", fbs::ScalarType::FLOAT, {1, 3, 4});
  program.float_constant("table", {5, 4});
  const std::vector<int64_t> rows = {1, 3, 4};
  program.call(
      "embedded",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("table")}, {"indices", std::string("tokens")}},
      fbs::ScalarType::FLOAT,
      rows);
  program.call(
      "scaled",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("embedded")}, {"other", 2.0}},
      fbs::ScalarType::FLOAT,
      rows);
  program.call(
      "hidden",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("scaled")}, {"other", std::string("bias")}},
      fbs::ScalarType::FLOAT,
      rows);
  program.call(
      "out",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("hidden")}, {"other", 3.0}},
      fbs::ScalarType::FLOAT,
      rows);
  return program.finish("out");
}

// out = factor * x over a float input of `shape`.
std::vector<uint8_t> make_scale_program(
    const std::vector<int64_t>& shape,
    double factor) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, shape);
  program.call(
      "out",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("x")}, {"other", factor}},
      fbs::ScalarType::FLOAT,
      shape);
  return program.finish("out");
}

// An output that computes more columns than it declares cannot write past
// its rows, drop its column, or write over the columns of the output beside
// it, even inside the buffer: execute throws instead.
TEST(GgmlEngineTest, RowsBufferOutputsRefuseColumnsPastTheRow) {
  const auto declares_4_columns = [](int64_t computed) {
    TestProgram program;
    program.input("x", fbs::ScalarType::FLOAT, {2, computed});
    program.call(
        "out",
        "torch.ops.aten.mul.Tensor",
        {{"self", std::string("x")}, {"other", 2.0}},
        fbs::ScalarType::FLOAT,
        {2, 4});
    return program.finish("out");
  };
  for (const auto& [computed, column] :
       {std::pair<int64_t, int64_t>{8, 2},
        std::pair<int64_t, int64_t>{6, 3},
        std::pair<int64_t, int64_t>{6, 0}}) {
    SCOPED_TRACE(computed);
    auto host = GgmlEngineHost::create();
    const std::shared_ptr<RowsBuffer> rows =
        host->create_rows_buffer(ScalarType::Float, 2, 8);
    auto neighbour_context = make_context(*host, make_scale_program({2, 4}, 1));
    auto neighbour = neighbour_context->compile("forward");
    neighbour->write_output_rows(0, rows, 0, 4);
    const std::vector<float> theirs = iota_floats(8, 100.0f);
    neighbour->set_input(0, theirs.data(), theirs.size(), ScalarType::Float);
    neighbour->execute();
    auto context = make_context(*host, declares_4_columns(computed));
    auto executable = context->compile("forward");
    executable->write_output_rows(0, rows, 0, column);
    const std::vector<float> x(2 * computed, 1.0f);
    executable->set_input(0, x.data(), x.size(), ScalarType::Float);
    EXPECT_THROW(executable->execute(), std::runtime_error);
    auto reader_context = make_context(*host, make_scale_program({2, 8}, 1));
    auto reader = reader_context->compile("forward");
    reader->read_input_rows(0, rows, {{0, 2}});
    reader->execute();
    std::vector<float> out(16), kept;
    reader->get_output(0, out.data(), out.size(), ScalarType::Float);
    for (size_t row = 0; row < 2; ++row) {
      const auto first = out.begin() + static_cast<std::ptrdiff_t>(row * 8);
      kept.insert(kept.end(), first + 4, first + 8);
    }
    EXPECT_EQ(kept, theirs);
  }
}

// An output whose dynamic last dim is 0 at run time cannot write a rows
// buffer: execute throws rather than dividing by its width.
TEST(GgmlEngineTest, RowsBufferOutputsRefuseRunsOfNoColumns) {
  TestProgram program;
  program.dynamic_input("x", {1, 4, 0}, {1, 4, 8});
  program.dynamic_call(
      "out",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("x")}, {"other", 2.0}},
      {1, 4, 0},
      {1, 4, 8});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("out"));
  auto executable = context->compile("forward");
  executable->write_output_rows(
      0, host->create_rows_buffer(ScalarType::Float, 8, 8), 0, 0);
  executable->resize_input(0, {1, 4, 0});
  executable->set_input(0, nullptr, 0, ScalarType::Float);
  EXPECT_THROW(executable->execute(), std::runtime_error);
}

// An off-graph attention method and a 64-mul method that forces scheduler
// growth when compiled later. With `two_decoders`, forward runs one token
// and text_decoder runs four on the same cache.
std::vector<uint8_t> make_attention_and_wide_program(
    bool two_decoders = false,
    int64_t dim = kOffGraphDim) {
  TestProgram program;
  const auto decoder = [&](const char* name, int64_t tokens) {
    program.input(
        "q", fbs::ScalarType::FLOAT, {1, kOffGraphHeads, tokens, dim});
    program.input(
        "k", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, dim});
    program.input(
        "v", fbs::ScalarType::FLOAT, {1, kOffGraphKvHeads, tokens, dim});
    program.input("position", fbs::ScalarType::LONG, {tokens, 1});
    program.call(
        "attention",
        "torch.ops.kvcache.update_and_attend.default",
        {{"q", std::string("q")},
         {"k", std::string("k")},
         {"v", std::string("v")},
         {"position", std::string("position")},
         {"layer_id", int64_t{0}},
         {"scale", kOffGraphScale}},
        fbs::ScalarType::FLOAT,
        {1, kOffGraphHeads, tokens, dim});
    program.end_method(name, "attention");
  };
  decoder("forward", two_decoders ? 1 : 4);
  if (two_decoders) {
    decoder("text_decoder", 4);
  }
  program.input("x", fbs::ScalarType::FLOAT, {64, 64});
  std::string last = "x";
  for (int i = 0; i < 64; ++i) {
    const std::string name = "m" + std::to_string(i);
    program.call(
        name,
        "torch.ops.aten.mul.Tensor",
        {{"self", last}, {"other", 2.0}},
        fbs::ScalarType::FLOAT,
        {64, 64});
    last = name;
  }
  program.end_method("wide", last);
  return program.finish_program();
}

TEST(GgmlEngineTest, FullInitialCellCapacityDoesNotMoveStorage) {
  auto host = GgmlEngineHost::create();
  ggml_backend_ptr cpu(
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
  ASSERT_NE(cpu, nullptr);
  constexpr int kCapacity = 1024;
  for (const int initial : {512, kCapacity}) {
    SCOPED_TRACE(initial);
    auto cache = install_cache(
        kCapacity,
        initial,
        ScalarType::Float,
        kOffGraphDim,
        {0},
        std::nullopt,
        kv::kind::kBatchedCell);
    auto& pool = static_cast<GgmlCellCache&>(*cache.cache).pool();
    pool.reserve(cpu.get(), 1);
    const auto startup = pool.storage();
    ASSERT_EQ(startup->rows, initial);
    pool.reserve(cpu.get(), kCapacity);
    EXPECT_EQ(pool.storage()->rows, kCapacity);
    EXPECT_EQ(pool.storage() == startup, initial == kCapacity);
  }
}

// A rows buffer bound while the off-graph cache grows, then unbound and freed:
// growing the context's scheduler later reserves no graph that writes it.
TEST(GgmlEngineTest, RowsBuffersFreedAfterTheCacheGrewAreNotReservedAgain) {
  InstalledCache cache = install_cache(16, 2);
  GgmlEngineOptions options;
  options.graph_size = 1;
  auto host = GgmlEngineHost::create(options);
  auto context =
      make_context(*host, make_attention_and_wide_program(), cache.options);
  auto attention = context->compile("forward");
  const std::vector<float> q(kOffGraphHeads * 4 * kOffGraphDim, 0.5f);
  const std::vector<float> kv(kOffGraphKvHeads * 4 * kOffGraphDim, 0.25f);
  const std::vector<int64_t> positions = {0, 1, 2, 3};
  attention->set_input(0, q.data(), q.size(), ScalarType::Float);
  attention->set_input(1, kv.data(), kv.size(), ScalarType::Float);
  attention->set_input(2, kv.data(), kv.size(), ScalarType::Float);
  attention->set_input(3, positions.data(), 4, ScalarType::Long);
  std::shared_ptr<RowsBuffer> rows = host->create_rows_buffer(
      ScalarType::Float, kOffGraphHeads * 4, kOffGraphDim);
  attention->write_output_rows(0, rows, 0, 0);
  attention->execute();
  attention->write_output_rows(0, nullptr, 0, 0);
  rows.reset();
  auto wide = context->compile("wide");
  const std::vector<float> x(64 * 64, 1.0f);
  wide->set_input(0, x.data(), x.size(), ScalarType::Float);
  wide->execute();
  std::vector<float> out(64 * 64);
  wide->get_output(0, out.data(), out.size(), ScalarType::Float);
  EXPECT_EQ(out, std::vector<float>(64 * 64, std::ldexp(1.0f, 64)));
}

TEST(GgmlEngineTest, IdleDecoderReleasesKvBeforeSchedulerGrowth) {
  constexpr int kDim = 64;
  auto cache = install_cache(
      16,
      2,
      ScalarType::Float,
      kDim,
      {0},
      std::nullopt,
      kv::kind::kBatchedCell,
      {kv::KVStorage::Q4_1});
  auto host = GgmlEngineHost::create({
      .graph_size = 1,
      .flash_attention = GgmlFlashAttention::Off,
  });
  auto context = make_context(
      *host, make_attention_and_wide_program(true, kDim), cache.options);
  auto forward = context->compile("forward");
  auto decoder = context->compile("text_decoder");
  auto& pool = static_cast<GgmlCellCache&>(*cache.cache).pool();
  ASSERT_EQ(pool.storage()->rows, 2);
  ASSERT_EQ(pool.storage()->layers.at(0).k->type, GGML_TYPE_Q4_1);
  const std::weak_ptr<const GgmlKvPool::Storage> old_storage = pool.storage();

  auto& batch = cache.batch();
  const auto seq = batch.seq_new();
  ASSERT_TRUE(seq.has_value());
  CellReference reference({0}, kDim, kv::KVStorage::Q4_1);
  ASSERT_LT(reference.step(*forward, batch, {{*seq, 0}}), 1e-4f);
  ASSERT_LT(
      reference.step(
          *decoder, batch, {{*seq, 1}, {*seq, 2}, {*seq, 3}, {*seq, 4}}),
      1e-4f);
  ASSERT_GT(pool.storage()->rows, 2);
  EXPECT_TRUE(old_storage.expired());

  const size_t allocations = context->compute_buffer_allocations();
  auto wide = context->compile("wide");
  EXPECT_GT(context->compute_buffer_allocations(), allocations);
  EXPECT_LT(reference.step(*forward, batch, {{*seq, 5}}), 1e-4f);
}

// Each (method, variance key) runs a 1x1 convolution with weight `w`, then a
// batch norm with statistics `mean` and that variance, which the loader folds
// into `w`.
std::vector<uint8_t> make_conv_batch_norm_methods(
    const std::vector<std::pair<std::string, std::string>>& methods) {
  TestProgram program;
  for (const auto& [name, var] : methods) {
    program.input("x", fbs::ScalarType::FLOAT, {1, 2, 2, 2});
    program.float_constant("w", {2, 2, 1, 1});
    program.float_constant("mean", {2});
    program.float_constant(var, {2});
    program.call(
        "c",
        "torch.ops.aten.convolution.default",
        {{"input", std::string("x")},
         {"weight", std::string("w")},
         {"bias", std::monostate{}},
         {"stride", std::vector<int64_t>{1, 1}},
         {"padding", std::vector<int64_t>{0, 0}},
         {"dilation", std::vector<int64_t>{1, 1}},
         {"transposed", BoolValue{false}},
         {"output_padding", std::vector<int64_t>{0, 0}},
         {"groups", int64_t{1}}},
        fbs::ScalarType::FLOAT,
        {1, 2, 2, 2});
    program.call(
        "y",
        "torch.ops.aten._native_batch_norm_legit_no_training.default",
        {{"input", std::string("c")},
         {"weight", std::monostate{}},
         {"bias", std::monostate{}},
         {"running_mean", std::string("mean")},
         {"running_var", var},
         {"momentum", 0.1},
         {"eps", 0.0}},
        fbs::ScalarType::FLOAT,
        {1, 2, 2, 2});
    program.end_method(name, "y");
  }
  return program.finish_program();
}

// Methods whose batch norms scale the convolution weight alike share the
// scaled weight; one whose variance differs loads its own.
TEST(GgmlEngineTest, MethodsShareBatchNormScaledWeightsOnlyWhenScaledAlike) {
  const std::vector<FloatConstant> constants = {
      {"w", "2,2,1,1", {1.0f, 2.0f, 3.0f, 4.0f}},
      {"mean", "2", {0.5f, -0.5f}},
      {"var", "2", {4.0f, 0.25f}},
      {"unit_var", "2", {1.0f, 1.0f}},
  };
  const std::vector<uint8_t> program = make_conv_batch_norm_methods(
      {{"a", "var"}, {"b", "var"}, {"c", "unit_var"}});
  auto host = GgmlEngineHost::create();
  auto context = make_float_constant_context(*host, program, constants);
  auto a = context->compile("a");
  const size_t one = context->materialized_constant_bytes();
  auto b = context->compile("b");
  EXPECT_EQ(context->materialized_constant_bytes(), one);
  auto c = context->compile("c");
  // c adds its variance and its own scaled weight.
  EXPECT_EQ(
      context->materialized_constant_bytes(), one + (2 + 4) * sizeof(float));
  // y = (conv(x) - mean) / sqrt(var) at x0 = 1, x1 = 2: conv gives 5 and 11.
  std::vector<float> x(8);
  std::fill_n(x.begin(), 4, 1.0f);
  std::fill_n(x.begin() + 4, 4, 2.0f);
  const auto channels = [](float first, float second) {
    std::vector<float> y(4, first);
    y.insert(y.end(), 4, second);
    return y;
  };
  const std::vector<std::pair<EngineExecutable*, std::vector<float>>> runs = {
      {a.get(), channels(2.25f, 23.0f)},
      {b.get(), channels(2.25f, 23.0f)},
      {c.get(), channels(4.5f, 11.5f)},
  };
  for (const auto& [executable, expected] : runs) {
    executable->set_input(0, x.data(), x.size(), ScalarType::Float);
    executable->execute();
    std::vector<float> y(8);
    executable->get_output(0, y.data(), y.size(), ScalarType::Float);
    EXPECT_EQ(y, expected);
  }
}

// Methods over one conv weight w: "folded" scales it by a batch norm over
// mean and var, "plain" reads it as stored, "unsupported" ends in an op ggml
// lacks, and "folded_unsupported" does both.
std::vector<uint8_t> make_conv_weight_methods(
    const std::vector<std::string>& methods) {
  TestProgram program;
  for (const std::string& name : methods) {
    program.input("x", fbs::ScalarType::FLOAT, {1, 2, 2, 2});
    program.float_constant("w", {2, 2, 1, 1});
    program.call(
        "c",
        "torch.ops.aten.convolution.default",
        {{"input", std::string("x")},
         {"weight", std::string("w")},
         {"bias", std::monostate{}},
         {"stride", std::vector<int64_t>{1, 1}},
         {"padding", std::vector<int64_t>{0, 0}},
         {"dilation", std::vector<int64_t>{1, 1}},
         {"transposed", BoolValue{false}},
         {"output_padding", std::vector<int64_t>{0, 0}},
         {"groups", int64_t{1}}},
        fbs::ScalarType::FLOAT,
        {1, 2, 2, 2});
    if (name == "folded" || name == "folded_unsupported") {
      program.float_constant("mean", {2});
      program.float_constant("var", {2});
      program.call(
          "y",
          "torch.ops.aten._native_batch_norm_legit_no_training.default",
          {{"input", std::string("c")},
           {"weight", std::monostate{}},
           {"bias", std::monostate{}},
           {"running_mean", std::string("mean")},
           {"running_var", std::string("var")},
           {"momentum", 0.1},
           {"eps", 0.0}},
          fbs::ScalarType::FLOAT,
          {1, 2, 2, 2});
    } else if (name == "unsupported") {
      program.call(
          "y",
          "torch.ops.aten.unsupported.default",
          {{"self", std::string("c")}},
          fbs::ScalarType::FLOAT,
          {1, 2, 2, 2});
    }
    if (name == "folded_unsupported") {
      program.call(
          "z",
          "torch.ops.aten.unsupported.default",
          {{"self", std::string("y")}},
          fbs::ScalarType::FLOAT,
          {1, 2, 2, 2});
    }
    program.end_method(
        name,
        name == "plain"                    ? "c"
            : name == "folded_unsupported" ? "z"
                                           : "y");
  }
  return program.finish_program();
}

// A context lending w from a compiled "plain" method of its own.
struct ConvWeightSource {
  std::unique_ptr<GgmlEngineContext> context;
  std::unique_ptr<EngineExecutable> executable;
};

ConvWeightSource make_conv_weight_source(
    GgmlEngineHost& host,
    const FloatConstant& weight) {
  ConvWeightSource source;
  source.context = make_float_constant_context(
      host, make_conv_weight_methods({"plain"}), {weight});
  source.executable = source.context->compile("plain");
  return source;
}

std::vector<float> run_conv(EngineExecutable& executable) {
  const std::vector<float> x = {
      1.0f, -2.0f, 0.5f, 3.0f, 2.0f, 1.0f, -1.0f, 4.0f};
  executable.set_input(0, x.data(), x.size(), ScalarType::Float);
  executable.execute();
  std::vector<float> y(8);
  executable.get_output(0, y.data(), y.size(), ScalarType::Float);
  return y;
}

// A method that loads the lent w another way leaves it to a later method
// that reads it as lent, in either compile order; each computes what it
// computes in a context that shares nothing.
TEST(GgmlEngineTest, SharedConstantsServeLaterMethodsThatMatch) {
  const std::vector<FloatConstant> constants = {
      {"w", "2,2,1,1", {1.0f, 2.0f, 3.0f, 4.0f}},
      {"mean", "2", {0.5f, -0.5f}},
      {"var", "2", {4.0f, 0.25f}},
  };
  auto host = GgmlEngineHost::create();
  ConvWeightSource source = make_conv_weight_source(*host, constants.front());
  const std::vector<uint8_t> methods =
      make_conv_weight_methods({"folded", "plain"});
  for (const auto& [first, second] :
       {std::pair<std::string, std::string>{"folded", "plain"},
        std::pair<std::string, std::string>{"plain", "folded"}}) {
    SCOPED_TRACE(first);
    std::unique_ptr<EngineContext> context =
        host->create_context_sharing_constants(
            load_program(methods),
            make_float_constant_package(methods, constants),
            {},
            {.source = source.context->export_constants({"w"}),
             .keys = {{"w", "w"}},
             .policy = SharePolicy::kIfIdentical});
    auto a = context->compile(first);
    auto b = context->compile(second);
    EXPECT_EQ(context->shared_constant_keys(), std::vector<std::string>{"w"});
    EXPECT_EQ(
        dynamic_cast<GgmlEngineContext&>(*context).deduped_constant_bytes(),
        4 * sizeof(float));
    auto alone = make_float_constant_context(*host, methods, constants);
    EXPECT_EQ(run_conv(*a), run_conv(*alone->compile(first)));
    EXPECT_EQ(run_conv(*b), run_conv(*alone->compile(second)));
  }
}

// A buffer a method writes back through an output is state even where its
// binding is not marked mutated: required sharing refuses it by name, and
// optional sharing leaves it its own storage, so the lender keeps its value.
TEST(GgmlEngineTest, BuffersWrittenBackAreNeverShared) {
  const std::vector<FloatConstant> constants = {
      {"state", "4", {1.0f, 2.0f, 3.0f, 4.0f}}};
  TestProgram reader;
  reader.input("s", fbs::ScalarType::FLOAT, {4});
  reader.float_constant("state", {4});
  reader.call(
      "z",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("s")}, {"other", std::string("state")}},
      fbs::ScalarType::FLOAT,
      {4});
  const std::vector<uint8_t> reader_bytes = reader.finish("z");
  TestProgram writer;
  writer.input("x", fbs::ScalarType::FLOAT, {4});
  writer.persistent_buffer("state", {4}, /*mutated=*/false);
  writer.call(
      "sum",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("state")}, {"other", std::string("x")}},
      fbs::ScalarType::FLOAT,
      {4});
  writer.mutate("state", "sum");
  const std::vector<uint8_t> writer_bytes = writer.finish("sum");
  auto host = GgmlEngineHost::create();
  auto source = make_float_constant_context(*host, reader_bytes, constants);
  auto scale = source->compile("forward");
  const auto share = [&](SharePolicy policy) {
    return host->create_context_sharing_constants(
        load_program(writer_bytes),
        make_float_constant_package(writer_bytes, constants),
        {},
        {.source = source->export_constants({"state"}),
         .keys = {{"state", "state"}},
         .policy = policy});
  };
  try {
    share(SharePolicy::kRequired);
    ADD_FAILURE() << "required sharing of written state was accepted";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(
        std::string(error.what()).find("'state': it is mutable state"),
        std::string::npos)
        << error.what();
  }
  auto context = share(SharePolicy::kIfIdentical);
  auto add = context->compile("forward");
  EXPECT_TRUE(context->shared_constant_keys().empty());
  const std::vector<float> ones(4, 1.0f);
  std::vector<float> y(4);
  for (int run = 0; run < 2; ++run) {
    add->set_input(0, ones.data(), ones.size(), ScalarType::Float);
    add->execute();
  }
  add->get_output(0, y.data(), y.size(), ScalarType::Float);
  EXPECT_EQ(y, (std::vector<float>{3, 4, 5, 6}));
  scale->set_input(0, ones.data(), ones.size(), ScalarType::Float);
  scale->execute();
  scale->get_output(0, y.data(), y.size(), ScalarType::Float);
  EXPECT_EQ(y, (std::vector<float>{1, 2, 3, 4}));
}

// A compile that loads the lent w another way and then fails still leaves the
// context holding w, which a later matching method then uses although the
// source and what it lent are gone.
TEST(GgmlEngineTest, FailedCompilesKeepHoldingLentConstants) {
  const std::vector<FloatConstant> constants = {
      {"w", "2,2,1,1", {1.0f, 2.0f, 3.0f, 4.0f}},
      {"mean", "2", {0.5f, -0.5f}},
      {"var", "2", {4.0f, 0.25f}},
  };
  auto host = GgmlEngineHost::create();
  ConvWeightSource source = make_conv_weight_source(*host, constants.front());
  const std::vector<uint8_t> methods =
      make_conv_weight_methods({"folded_unsupported", "plain"});
  std::unique_ptr<EngineContext> context =
      host->create_context_sharing_constants(
          load_program(methods),
          make_float_constant_package(methods, constants),
          {},
          {.source = source.context->export_constants({"w"}),
           .keys = {{"w", "w"}},
           .policy = SharePolicy::kIfIdentical});
  EXPECT_THROW(context->compile("folded_unsupported"), std::runtime_error);
  source.executable.reset();
  source.context.reset();
  auto plain = context->compile("plain");
  EXPECT_EQ(context->shared_constant_keys(), std::vector<std::string>{"w"});
  EXPECT_EQ(
      dynamic_cast<GgmlEngineContext&>(*context).deduped_constant_bytes(),
      4 * sizeof(float));
}

// Once a method loads the lent w another way the context only watches it: if
// the source and what it lent go, a later matching method loads its own.
TEST(GgmlEngineTest, LentConstantsGoneBeforeACompileLoadAgain) {
  const std::vector<FloatConstant> constants = {
      {"w", "2,2,1,1", {1.0f, 2.0f, 3.0f, 4.0f}},
      {"mean", "2", {0.5f, -0.5f}},
      {"var", "2", {4.0f, 0.25f}},
  };
  auto host = GgmlEngineHost::create();
  ConvWeightSource source = make_conv_weight_source(*host, constants.front());
  const std::vector<uint8_t> methods =
      make_conv_weight_methods({"folded", "plain"});
  std::unique_ptr<EngineContext> context =
      host->create_context_sharing_constants(
          load_program(methods),
          make_float_constant_package(methods, constants),
          {},
          {.source = source.context->export_constants({"w"}),
           .keys = {{"w", "w"}},
           .policy = SharePolicy::kIfIdentical});
  auto folded = context->compile("folded");
  source.executable.reset();
  source.context.reset();
  auto plain = context->compile("plain");
  EXPECT_TRUE(context->shared_constant_keys().empty());
  auto alone = make_float_constant_context(*host, methods, constants);
  EXPECT_EQ(run_conv(*plain), run_conv(*alone->compile("plain")));
}

// A candidate identical in bytes and metadata that a method would load
// otherwise, here a weight its batch norm scales at load, loads its own
// copy when compiled, or fails to compile when sharing is required.
TEST(GgmlEngineTest, SharedConstantsLoadedAnotherWayLoadTheirOwn) {
  const std::vector<FloatConstant> constants = {
      {"w", "2,2,1,1", {1.0f, 2.0f, 3.0f, 4.0f}},
      {"mean", "2", {0.5f, -0.5f}},
      {"var", "2", {4.0f, 0.25f}},
  };
  TestProgram plain;
  plain.input("x", fbs::ScalarType::FLOAT, {1, 2, 2, 2});
  plain.float_constant("w", {2, 2, 1, 1});
  plain.call(
      "c",
      "torch.ops.aten.convolution.default",
      {{"input", std::string("x")},
       {"weight", std::string("w")},
       {"bias", std::monostate{}},
       {"stride", std::vector<int64_t>{1, 1}},
       {"padding", std::vector<int64_t>{0, 0}},
       {"dilation", std::vector<int64_t>{1, 1}},
       {"transposed", BoolValue{false}},
       {"output_padding", std::vector<int64_t>{0, 0}},
       {"groups", int64_t{1}}},
      fbs::ScalarType::FLOAT,
      {1, 2, 2, 2});
  const std::vector<uint8_t> source_program = plain.finish("c");
  auto host = GgmlEngineHost::create();
  auto source =
      make_float_constant_context(*host, source_program, {constants.front()});
  auto convolution = source->compile("forward");
  std::shared_ptr<const SharedConstants> shared =
      source->export_constants({"w"});
  const std::vector<uint8_t> folded =
      make_conv_batch_norm_methods({{"a", "var"}});
  const auto create = [&](SharePolicy policy) {
    return host->create_context_sharing_constants(
        load_program(folded),
        make_float_constant_package(folded, constants),
        {},
        {.source = shared, .keys = {{"w", "w"}}, .policy = policy});
  };
  std::unique_ptr<EngineContext> own = create(SharePolicy::kIfIdentical);
  auto a = own->compile("a");
  EXPECT_TRUE(own->shared_constant_keys().empty());
  EXPECT_EQ(dynamic_cast<GgmlEngineContext&>(*own).deduped_constant_bytes(), 0);
  std::unique_ptr<EngineContext> required = create(SharePolicy::kRequired);
  EXPECT_THROW(required->compile("a"), std::invalid_argument);
  // The refused candidate no longer holds the source's storage once the
  // source and what it lent are gone.
  const std::weak_ptr<ggml_tensor> lent =
      static_cast<const GgmlSharedConstants&>(*shared).constants.at("w").tensor;
  required.reset();
  shared.reset();
  convolution.reset();
  source.reset();
  EXPECT_TRUE(lent.expired());
}

// A constant loaded scaled by another, or loaded two ways, is not lent: its
// device values are not its package bytes.
TEST(GgmlEngineTest, ConstantsLoadedScaledOrTwoWaysAreNotExported) {
  const std::vector<FloatConstant> constants = {
      {"w", "2,2,1,1", {1.0f, 2.0f, 3.0f, 4.0f}},
      {"mean", "2", {0.5f, -0.5f}},
      {"var", "2", {4.0f, 0.25f}},
      {"unit_var", "2", {1.0f, 1.0f}},
  };
  auto host = GgmlEngineHost::create();
  auto context = make_float_constant_context(
      *host,
      make_conv_batch_norm_methods({{"a", "var"}, {"c", "unit_var"}}),
      constants);
  const auto expect_refused = [&](const std::string& message) {
    try {
      context->export_constants({"w"});
      FAIL() << "exported w";
    } catch (const std::invalid_argument& error) {
      EXPECT_NE(std::string(error.what()).find(message), std::string::npos)
          << error.what();
    }
  };
  auto a = context->compile("a");
  expect_refused("its device values depend on other constants");
  auto c = context->compile("c");
  expect_refused("it is loaded more than one way");
}

// kRequired refuses two candidates that lend one stored constant from two
// sources, saying why (the engine contract checks kIfIdentical).
TEST(GgmlEngineTest, SharedConstantsTakeOneSourcePerStoredConstant) {
  TestProgram twins;
  twins.input("x", fbs::ScalarType::FLOAT, {4});
  twins.float_constant("w", {4});
  twins.float_constant("v", {4});
  twins.call(
      "p",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("x")}, {"other", std::string("w")}},
      fbs::ScalarType::FLOAT,
      {4});
  twins.call(
      "y",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("p")}, {"other", std::string("v")}},
      fbs::ScalarType::FLOAT,
      {4});
  const std::vector<uint8_t> source_program = twins.finish("y");
  const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};
  auto host = GgmlEngineHost::create();
  auto source = make_float_constant_context(
      *host, source_program, {{"w", "4", values}, {"v", "4", values}});
  auto forward = source->compile("forward");
  std::shared_ptr<const SharedConstants> shared =
      source->export_constants({"w", "v"});
  TestProgram reader;
  reader.input("x", fbs::ScalarType::FLOAT, {4});
  reader.float_constant("w", {4});
  reader.call(
      "y",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("x")}, {"other", std::string("w")}},
      fbs::ScalarType::FLOAT,
      {4});
  const std::vector<uint8_t> reader_program = reader.finish("y");
  try {
    host->create_context_sharing_constants(
        load_program(reader_program),
        make_float_constant_package(reader_program, {{"w", "4", values}}),
        {},
        {.source = shared,
         .keys = {{"w", "w"}, {"w", "v"}},
         .policy = SharePolicy::kRequired});
    ADD_FAILURE() << "kRequired shared one constant from two sources";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(
        std::string(error.what()).find("is a candidate for another"),
        std::string::npos)
        << error.what();
  }
}

TEST(GgmlEngineTest, RejectsZeroWidthInt4Weights) {
  TestProgram program;
  program.affine_weight("weight", {2, 0});
  program.input("ids", fbs::ScalarType::LONG, {1});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("ids")}},
      fbs::ScalarType::FLOAT,
      {1, 0});
  auto host = GgmlEngineHost::create();
  auto context = make_int4_context(*host, program.finish("rows"), 2, {});
  expect_compile_error(*context, "affine weights must be int4 [N, K]");
}

TEST(GgmlEngineTest, RejectsPackedWeightOutsideLinearOrEmbedding) {
  TestProgram program;
  program.q4_k_weight("weight");
  program.input("x", fbs::ScalarType::FLOAT, {1, 1});
  program.call(
      "product",
      "torch.ops.aten.mm.default",
      {{"self", std::string("x")}, {"other", std::string("weight")}},
      fbs::ScalarType::FLOAT,
      {1, 256});
  expect_compile_error(program.finish("product"), "linear or embedding");
}

TEST(GgmlEngineTest, RejectsPackedWeightWithPartialBlocks) {
  TestProgram program;
  program.q4_k_weight("weight", {1, 100});
  program.input("x", fbs::ScalarType::FLOAT, {1, 100});
  program.call(
      "y",
      "torch.ops.aten.linear.default",
      {{"input", std::string("x")}, {"weight", std::string("weight")}},
      fbs::ScalarType::FLOAT,
      {1, 1});
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  expect_compile_error(
      *make_context(*host, program.finish("y")), "divisible by 256");
}

// A linear of make_context's packaged block, labeled with `codec`.
std::vector<uint8_t> make_packed_linear_program(const char* codec) {
  TestProgram program;
  program.q4_k_weight("weight", {1, 256}, codec);
  program.input("x", fbs::ScalarType::FLOAT, {1, 256});
  program.call(
      "y",
      "torch.ops.aten.linear.default",
      {{"input", std::string("x")}, {"weight", std::string("weight")}},
      fbs::ScalarType::FLOAT,
      {1, 1});
  return program.finish("y");
}

TEST(GgmlEngineTest, RejectsCodecsOfNoGgmlWeightType) {
  // q8_K only quantizes activations, f16 stores no blocks, and the others
  // are not "gguf:" and a lowercase ggml type name.
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  for (const char* codec :
       {"gguf:q8_k", "gguf:f16", "gguf:q4_2", "gguf:Q4_K", "gguf:", "q4_k"}) {
    SCOPED_TRACE(codec);
    expect_compile_error(
        *make_context(*host, make_packed_linear_program(codec)),
        "unsupported PackedQuant codec");
  }
}

TEST(GgmlEngineTest, RejectsGgufTypesNotYetValidated) {
  // tq1_0 is a ggml weight type that no op sample validates.
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  expect_compile_error(
      *make_context(*host, make_packed_linear_program("gguf:tq1_0")),
      "codec gguf:tq1_0 not yet validated");
}

TEST(GgmlEngineTest, SizesGgufWeightsWithGgmlBlockGeometry) {
  // make_context packages one 144-byte block_q4_K, while a [1, 256]
  // gguf:q6_k weight is one 210-byte block_q6_K.
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  expect_compile_error(
      *make_context(*host, make_packed_linear_program("gguf:q6_k")),
      "stored byte count disagrees");
}

// Values and bytes per block of each gguf:<type> codec the engine accepts,
// summed from the fields of its block struct in ggml-common.h (fp16 scales
// take 2 bytes). The exporter's tests check gguf-py against the same table.
struct GgufBlockLayout {
  std::string_view type;
  int64_t values;
  size_t bytes;
};

constexpr GgufBlockLayout kGgufBlockLayouts[] = {
    {"q4_0", 32, 2 + 32 / 2}, // d, qs
    {"q4_1", 32, 2 + 2 + 32 / 2}, // d, m, qs
    {"q5_0", 32, 2 + 4 + 32 / 2}, // d, qh, qs
    {"q5_1", 32, 2 + 2 + 4 + 32 / 2}, // d, m, qh, qs
    {"q8_0", 32, 2 + 32}, // d, qs
    {"q2_k", 256, 256 / 16 + 256 / 4 + 2 + 2}, // scales, qs, d, dmin
    {"q3_k", 256, 256 / 8 + 256 / 4 + 12 + 2}, // hmask, qs, scales, d
    {"q4_k", 256, 2 + 2 + 12 + 256 / 2}, // d, dmin, scales, qs
    {"q5_k", 256, 2 + 2 + 12 + 256 / 8 + 256 / 2}, // d, dmin, scales, qh, qs
    {"q6_k", 256, 256 / 2 + 256 / 4 + 256 / 16 + 2}, // ql, qh, scales, d
};

// Whether compiling a linear of a `codec` weight gets past the codec check.
bool accepts_codec(GgmlEngineHost& host, const std::string& codec) {
  try {
    make_context(host, make_packed_linear_program(codec.c_str()))
        ->compile("forward");
  } catch (const std::runtime_error& error) {
    const std::string_view message = error.what();
    return message.find("not yet validated") == std::string_view::npos &&
        message.find("unsupported PackedQuant codec") == std::string_view::npos;
  }
  return true;
}

TEST(GgmlEngineTest, AcceptsTheGgufTypesOfKnownBlockLayoutOnly) {
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  std::set<std::string> accepted;
  for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
    const auto type = static_cast<ggml_type>(i);
    const char* type_name = ggml_type_name(type);
    if (type_name == nullptr) {
      continue;
    }
    std::string name = type_name;
    std::ranges::transform(name, name.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    if (!accepts_codec(*host, "gguf:" + name)) {
      continue;
    }
    SCOPED_TRACE(name);
    accepted.insert(name);
    const auto* layout =
        std::ranges::find(kGgufBlockLayouts, name, &GgufBlockLayout::type);
    ASSERT_NE(layout, std::ranges::end(kGgufBlockLayouts))
        << "no expected block layout";
    EXPECT_EQ(ggml_blck_size(type), layout->values);
    EXPECT_EQ(ggml_type_size(type), layout->bytes);
  }
  std::set<std::string> expected;
  for (const GgufBlockLayout& layout : kGgufBlockLayouts) {
    expected.emplace(layout.type);
  }
  EXPECT_EQ(accepted, expected);
}

TEST(GgmlEngineTest, RejectsUnsupportedOpOnUnquantizedInput) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {1, 256});
  program.call(
      "y",
      "torch.ops.aten.unsupported.default",
      {{"self", std::string("x")}},
      fbs::ScalarType::FLOAT,
      {1, 256});
  expect_compile_error(program.finish("y"), "unsupported PTG op");
}

TEST(GgmlEngineTest, ChecksEmbeddingIndicesThroughAliasingViews) {
  TestProgram program;
  program.q4_k_weight("weight");
  program.input("ids", fbs::ScalarType::LONG, {2});
  program.call(
      "batched",
      "torch.ops.aten.unsqueeze.default",
      {{"self", std::string("ids")}, {"dim", int64_t{0}}},
      fbs::ScalarType::LONG,
      {1, 2});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("batched")}},
      fbs::ScalarType::FLOAT,
      {1, 2, 256});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("rows"));
  auto executable = context->compile("forward");
  std::vector<float> rows(512);
  const std::vector<int64_t> in_range = {0, 0};
  executable->set_input(0, in_range.data(), 2, ScalarType::Long);
  executable->execute();
  executable->get_output(0, rows.data(), rows.size(), ScalarType::Float);
  EXPECT_EQ(std::accumulate(rows.begin(), rows.end(), 0.0f), 768.0f);
  const std::vector<int64_t> out_of_range = {0, 1};
  executable->set_input(0, out_of_range.data(), 2, ScalarType::Long);
  EXPECT_THROW(executable->execute(), std::out_of_range);
}

TEST(GgmlEngineTest, RejectsEmbeddingIndicesNotFromAnInput) {
  TestProgram program;
  program.q4_k_weight("weight");
  program.input("ids", fbs::ScalarType::LONG, {1, 2});
  program.call(
      "shifted",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("ids")}, {"other", std::string("ids")}},
      fbs::ScalarType::LONG,
      {1, 2});
  program.call(
      "rows",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("weight")}, {"indices", std::string("shifted")}},
      fbs::ScalarType::FLOAT,
      {1, 2, 256});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("rows"));
  try {
    context->compile("forward");
    FAIL() << "compile accepted computed embedding indices";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("graph input"), std::string::npos)
        << error.what();
  }
}

TEST(GgmlEngineTest, ViewsQ4_0ScalesOfMappedPackage) {
  for (const bool misaligned : {false, true}) {
    SCOPED_TRACE(misaligned);
    // Every weight is q = 1, stored as the nibble q + 8. The eight groups of 32
    // alternate fp16 scales 0.5 and 1.0.
    constexpr size_t kScaleBytes = 16;
    constexpr size_t kWeightBytes = 128;
    std::string header = kQ4_0SafeTensorsHeader;
    // The safetensors member comes first, so its payload starts right after
    // the local header, name, size prefix and JSON header. read_constant views
    // the scales in place only at an even offset.
    const size_t payload_offset =
        30 + std::strlen(kSafeTensorsEntry) + sizeof(uint64_t) + header.size();
    header.append((payload_offset + misaligned) % 2, ' ');
    std::vector<uint8_t> safetensors =
        testing::make_safetensors(header, kScaleBytes + kWeightBytes);
    uint8_t* scales =
        safetensors.data() + safetensors.size() - kScaleBytes - kWeightBytes;
    for (size_t group = 0; group < 8; ++group) {
      scales[2 * group + 1] = group % 2 == 0 ? 0x38 : 0x3C;
    }
    std::fill_n(scales + kScaleBytes, kWeightBytes, uint8_t{0x99});
    const std::vector<uint8_t> program_bytes = make_linear_program(
        "torch.ops.aten.linear.default", /*with_cache=*/false, /*affine=*/true);
    const std::vector<uint8_t> zip = testing::make_zip({
        {kSafeTensorsEntry, std::move(safetensors)},
        {kProgramEntry, program_bytes},
    });

    struct TempFile {
      std::filesystem::path path;
      ~TempFile() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
      }
    } file{
        ::testing::TempDir() + "q4_0_linear_" + std::to_string(::getpid()) +
        (misaligned ? "_misaligned.ptn" : ".ptn")};
    std::ofstream(file.path, std::ios::binary)
        .write(
            reinterpret_cast<const char*>(zip.data()),
            static_cast<std::streamsize>(zip.size()));
    auto package =
        std::make_shared<const Package>(Package::load(file.path.string()));
    const std::optional<OwnedBytes> view =
        package->view_constant("weight_scale");
    ASSERT_TRUE(view.has_value());
    ASSERT_EQ(reinterpret_cast<uintptr_t>(view->span().data()) % 2, misaligned);

    auto host = GgmlEngineHost::create(kAllowActivationQuant);
    auto context = host->create_ggml_context(
        std::make_shared<const Program>(
            Program::load(program_bytes.data(), program_bytes.size())),
        std::move(package));
    auto executable = context->compile("forward");
    const std::vector<float> input(256, 1.0f);
    executable->set_input(0, input.data(), input.size(), ScalarType::Float);
    executable->execute();
    float output = 0.0f;
    executable->get_output(0, &output, 1, ScalarType::Float);
    // Q4_0 matmuls quantize the activations to Q8_0, whose scale is fp16.
    EXPECT_NEAR(output, 128.0f * 0.5f + 128.0f * 1.0f, 5e-2f);
    // Only misaligned fp16 scales are copied; byte-sized weights are aligned.
    EXPECT_EQ(
        context->heap_copied_constant_bytes(), misaligned ? kScaleBytes : 0);
  }
}

constexpr size_t kTableBytes = 20 * sizeof(float);

std::vector<float> run_prepared(
    EngineExecutable& executable,
    const std::vector<int64_t>& longs,
    const std::vector<float>& floats,
    const std::vector<float>& embeds) {
  if (!longs.empty()) {
    executable.set_input(0, longs.data(), longs.size(), ScalarType::Long);
  } else {
    executable.set_input(0, floats.data(), floats.size(), ScalarType::Float);
  }
  executable.set_input(1, embeds.data(), embeds.size(), ScalarType::Float);
  executable.execute();
  std::vector<float> out(embeds.size());
  executable.get_output(0, out.data(), out.size(), ScalarType::Float);
  return out;
}

std::vector<float> run_embedding(EngineExecutable& executable) {
  return run_prepared(executable, {4, 0, 2}, {}, iota_floats(12, -3.0f));
}

// A package loaded from heap-backed bytes has its constants copied at
// compile, even where they sit at an address its tensors could read in place.
TEST(GgmlEngineTest, CpuConstantsOfAPackageInMemoryAreCopied) {
  const std::vector<uint8_t> program = make_embedding_program();
  const std::vector<float> table = iota_floats(20, 0.5f);
  auto host = GgmlEngineHost::create();
  const auto zip = testing::make_zip({
      {kSafeTensorsEntry,
       testing::float_constants_safetensors({{"table", "5,4", table}})},
      {kProgramEntry, program},
  });
  const auto member = ZipReader::open(zip).member_bytes(kSafeTensorsEntry);
  ASSERT_TRUE(member.has_value());
  const size_t table_offset = member->last(kTableBytes).data() - zip.data();

  constexpr size_t kAlignment = 32;
  std::vector<uint8_t> storage(zip.size() + kAlignment - 1);
  const size_t misalignment =
      reinterpret_cast<uintptr_t>(storage.data() + table_offset) % kAlignment;
  const size_t padding = (kAlignment - misalignment) % kAlignment;
  std::ranges::copy(zip, storage.data() + padding);
  auto owner = std::make_shared<const OwnedBytes>(
      OwnedBytes::from_vector(std::move(storage)));
  auto package = std::make_shared<const Package>(Package::load(
      OwnedBytes::view(owner, owner->span().subspan(padding, zip.size()))));
  const auto constant = package->view_constant("table");
  ASSERT_TRUE(constant.has_value());
  ASSERT_FALSE(constant->is_mapped());
  ASSERT_EQ(
      reinterpret_cast<uintptr_t>(constant->span().data()) % kAlignment, 0);
  auto context =
      host->create_ggml_context(load_program(program), std::move(package));
  EXPECT_EQ(
      run_embedding(*context->compile("forward")),
      run_embedding(*make_float_constant_context(
                         *host, program, {{"table", "5,4", table}})
                         ->compile("forward")));
  EXPECT_EQ(context->in_place_constant_bytes(), 0);
  EXPECT_GT(context->materialized_constant_bytes(), 0);
}

// On the CPU, an unconverted constant of a mapped package at an address
// ggml's buffers can hold stays in the mapping: the context loads none of
// it, every executable reads it there, and they compute what a package in
// memory computes. Any other address loads it as before.
TEST(GgmlEngineTest, CpuConstantsStayInPlaceInAMappedPackage) {
  const std::vector<uint8_t> program = make_embedding_program();
  const std::vector<float> table = iota_floats(20, 0.5f);
  auto host = GgmlEngineHost::create();
  auto in_memory =
      make_float_constant_context(*host, program, {{"table", "5,4", table}});
  const std::vector<float> want = run_embedding(*in_memory->compile("forward"));
  EXPECT_EQ(in_memory->in_place_constant_bytes(), 0);
  for (const size_t misalignment : {size_t{0}, size_t{16}}) {
    SCOPED_TRACE(misalignment);
    const TempPath file{
        ::testing::TempDir() + "mapped_table_" + std::to_string(::getpid()) +
        "_" + std::to_string(misalignment) + ".ptn"};
    auto package = make_mapped_package(
        file.path,
        program,
        float_constants_header({{"table", "5,4", table}}),
        bytes_of(table),
        misalignment);
    ASSERT_EQ(
        reinterpret_cast<uintptr_t>(
            package->view_constant("table")->span().data()) %
            32,
        misalignment % 32);
    auto context =
        host->create_ggml_context(load_program(program), std::move(package));
    auto first = context->compile("forward");
    auto second = context->compile("forward");
    EXPECT_EQ(run_embedding(*first), want);
    EXPECT_EQ(run_embedding(*second), want);
    EXPECT_EQ(
        context->in_place_constant_bytes(),
        misalignment == 0 ? kTableBytes : 0);
    EXPECT_EQ(
        context->materialized_constant_bytes(),
        misalignment == 0 ? 0 : kTableBytes);
    EXPECT_EQ(context->heap_copied_constant_bytes(), 0);
  }
}

// On the CPU, an imported constant stays in place in its base's mapping, and
// the importing package's own constants in its mapping: the context loads
// neither and computes what one package storing both computes.
TEST(GgmlEngineTest, CpuImportsStayInPlaceInTheBasesMapping) {
  TestProgram builder;
  builder.input("tokens", fbs::ScalarType::LONG, {1, 3});
  builder.float_constant("table", {5, 4});
  builder.float_constant("bias", {1, 3, 4});
  builder.call(
      "embedded",
      "torch.ops.aten.embedding.default",
      {{"weight", std::string("table")}, {"indices", std::string("tokens")}},
      fbs::ScalarType::FLOAT,
      {1, 3, 4});
  builder.call(
      "out",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("embedded")}, {"other", std::string("bias")}},
      fbs::ScalarType::FLOAT,
      {1, 3, 4});
  const std::vector<uint8_t> program = builder.finish("out");
  const std::vector<float> table = iota_floats(20, 0.5f);
  const std::vector<float> bias = iota_floats(12, -3.0f);
  const std::vector<int64_t> tokens = {4, 0, 2};
  const auto run = [&tokens](EngineExecutable& executable) {
    executable.set_input(0, tokens.data(), tokens.size(), ScalarType::Long);
    executable.execute();
    std::vector<float> out(12);
    executable.get_output(0, out.data(), out.size(), ScalarType::Float);
    return out;
  };
  auto host = GgmlEngineHost::create();
  auto both = make_float_constant_context(
      *host, program, {{"table", "5,4", table}, {"bias", "1,3,4", bias}});
  const std::vector<float> want = run(*both->compile("forward"));

  const std::string stem =
      ::testing::TempDir() + "import_" + std::to_string(::getpid()) + "_";
  const TempPath base_file{stem + "base.ptn"};
  const TempPath draft_file{stem + "draft.ptn"};
  const auto base = make_mapped_package(
      base_file.path,
      program,
      float_constants_header({{"table", "5,4", table}}),
      bytes_of(table),
      0);
  Package draft = load_mapped_package(
      draft_file.path,
      program,
      float_constants_header({{"bias", "1,3,4", bias}}),
      bytes_of(bias),
      0,
      R"({"import.table":"token_embd.weight"})");
  draft.bind_import("table", base, "table");
  auto context = host->create_ggml_context(
      load_program(program), std::make_shared<const Package>(std::move(draft)));
  EXPECT_EQ(run(*context->compile("forward")), want);
  EXPECT_EQ(context->in_place_constant_bytes(), (20 + 12) * sizeof(float));
  EXPECT_EQ(context->materialized_constant_bytes(), 0);
  EXPECT_EQ(context->heap_copied_constant_bytes(), 0);
}

// A buffer a method writes back loads into the context's own memory even when
// its binding does not mark it mutated, rather than staying read-only in the
// mapping, and each call reads what the last one wrote.
TEST(GgmlEngineTest, WrittenBuffersOfAMappedPackageLoad) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {16});
  program.persistent_buffer("state", {16}, /*mutated=*/false);
  program.call(
      "sum",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("state")}, {"other", std::string("x")}},
      fbs::ScalarType::FLOAT,
      {16});
  program.mutate("state", "sum");
  const std::vector<uint8_t> bytes = program.finish("sum");
  const std::vector<float> initial = iota_floats(16, 1.0f);
  const TempPath file{
      ::testing::TempDir() + "mapped_state_" + std::to_string(::getpid()) +
      ".ptn"};
  auto host = GgmlEngineHost::create();
  auto context = host->create_ggml_context(
      load_program(bytes),
      make_mapped_package(
          file.path,
          bytes,
          float_constants_header({{"state", "16", initial}}),
          bytes_of(initial),
          0));
  auto forward = context->compile("forward");
  ASSERT_EQ(context->in_place_constant_bytes(), 0);
  const std::vector<float> x(16, 1.0f);
  for (const float calls : {1.0f, 2.0f}) {
    forward->set_input(0, x.data(), x.size(), ScalarType::Float);
    forward->execute();
    std::vector<float> got(16), want(16);
    forward->get_output(0, got.data(), got.size(), ScalarType::Float);
    std::ranges::transform(
        initial, want.begin(), [calls](float value) { return value + calls; });
    EXPECT_EQ(got, want);
  }
}

#if defined(__linux__)
// Pages of `bytes` the page cache does not hold.
size_t pages_out_of_memory(ByteSpan bytes) {
  const auto page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  const uintptr_t offset =
      reinterpret_cast<uintptr_t>(bytes.data()) & (page - 1);
  void* const first = const_cast<uint8_t*>(bytes.data() - offset);
  const size_t length = bytes.size() + offset;
  std::vector<unsigned char> resident((length + page - 1) / page);
  if (::mincore(first, length, resident.data()) != 0) {
    throw std::runtime_error("mincore failed");
  }
  return std::ranges::count_if(
      resident, [](unsigned char flags) { return (flags & 1) == 0; });
}

// Drops the clean pages of `path` no process maps from the page cache.
void evict(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  ::fdatasync(fd);
  ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  ::close(fd);
}

// Compile reads in the pages of a constant it binds in place, unless told
// not to, when calls fault them in instead. Results are the same either way.
TEST(GgmlEngineTest, CompilePrefaultsConstantsReadInPlace) {
  constexpr int64_t kCount = 64 * 1024;
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {kCount});
  program.float_constant("table", {kCount});
  program.call(
      "y",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("x")}, {"other", std::string("table")}},
      fbs::ScalarType::FLOAT,
      {kCount});
  program.end_method("forward", "y");
  const std::vector<uint8_t> bytes = program.finish_program();
  const std::vector<float> table = iota_floats(kCount, 0.5f);
  const std::vector<float> x = iota_floats(kCount, -1.0f);
  std::vector<float> want(kCount);
  std::ranges::transform(x, table, want.begin(), std::plus<>());
  for (const bool prefault : {true, false}) {
    SCOPED_TRACE(prefault);
    const TempPath file{
        ::testing::TempDir() + "prefault_" + std::to_string(::getpid()) + "_" +
        std::to_string(prefault) + ".ptn"};
    auto package = make_mapped_package(
        file.path,
        bytes,
        float_constants_header({{"table", std::to_string(kCount), table}}),
        bytes_of(table),
        0);
    const ByteSpan mapped = package->view_constant("table")->span();
    evict(file.path);
    // The page holding the safetensors header stays, as loading read it.
    if (pages_out_of_memory(mapped) == 0) {
      GTEST_SKIP() << "the page cache keeps this file system's pages";
    }
    auto host = GgmlEngineHost::create(
        GgmlEngineOptions{.prefault_mapped_constants = prefault});
    auto context =
        host->create_ggml_context(load_program(bytes), std::move(package));
    auto forward = context->compile("forward");
    ASSERT_EQ(context->in_place_constant_bytes(), mapped.size());
    EXPECT_EQ(pages_out_of_memory(mapped) == 0, prefault);
    forward->set_input(0, x.data(), x.size(), ScalarType::Float);
    forward->execute();
    std::vector<float> got(kCount);
    forward->get_output(0, got.data(), got.size(), ScalarType::Float);
    EXPECT_EQ(got, want);
  }
}
#endif

// A constant loading converted, such as an int64 narrowed to int32, loads as
// before however its mapped bytes are aligned.
TEST(GgmlEngineTest, ConvertedConstantsOfAMappedPackageLoad) {
  TestProgram program;
  program.input("x", fbs::ScalarType::LONG, {3});
  program.long_constant("offsets", {3});
  program.call(
      "y",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("x")}, {"other", std::string("offsets")}},
      fbs::ScalarType::LONG,
      {3});
  const std::vector<uint8_t> bytes = program.finish("y");
  const std::vector<int64_t> offsets = {10, 20, 30};
  const TempPath file{
      ::testing::TempDir() + "mapped_offsets_" + std::to_string(::getpid()) +
      ".ptn"};
  auto package = make_mapped_package(
      file.path,
      bytes,
      R"({"offsets":{"dtype":"I64","shape":[3],"data_offsets":[0,24]}})",
      bytes_of(offsets),
      0);
  ASSERT_EQ(
      reinterpret_cast<uintptr_t>(
          package->view_constant("offsets")->span().data()) %
          32,
      0);
  auto host = GgmlEngineHost::create();
  auto context =
      host->create_ggml_context(load_program(bytes), std::move(package));
  auto executable = context->compile("forward");
  const std::vector<int64_t> x = {1, 2, 3};
  executable->set_input(0, x.data(), x.size(), ScalarType::Long);
  executable->execute();
  std::vector<int64_t> y(3);
  executable->get_output(0, y.data(), y.size(), ScalarType::Long);
  EXPECT_EQ(y, (std::vector<int64_t>{11, 22, 33}));
  EXPECT_EQ(context->in_place_constant_bytes(), 0);
  EXPECT_EQ(context->materialized_constant_bytes(), 3 * sizeof(int32_t));
}

// A context sharing a constant another binds in place keeps the mapped bytes
// alive, and computes with them, after the source context, its executable,
// its package and the file are gone.
TEST(GgmlEngineTest, ConstantsSharedInPlaceOutliveTheirPackage) {
  const std::vector<uint8_t> program = make_embedding_program();
  const std::vector<float> table = iota_floats(20, 0.5f);
  auto host = GgmlEngineHost::create();
  const TempPath file{
      ::testing::TempDir() + "mapped_source_" + std::to_string(::getpid()) +
      ".ptn"};
  auto source = host->create_ggml_context(
      load_program(program),
      make_mapped_package(
          file.path,
          program,
          float_constants_header({{"table", "5,4", table}}),
          bytes_of(table),
          0));
  auto source_forward = source->compile("forward");
  ASSERT_EQ(source->in_place_constant_bytes(), kTableBytes);
  std::shared_ptr<const SharedConstants> shared =
      source->export_constants({"table"});
  std::unique_ptr<EngineContext> context =
      host->create_context_sharing_constants(
          load_program(program),
          make_float_constant_package(program, {{"table", "5,4", table}}),
          {},
          {.source = shared,
           .keys = {{"table", "table"}},
           .policy = SharePolicy::kRequired});
  auto& sharing = dynamic_cast<GgmlEngineContext&>(*context);
  auto forward = sharing.compile("forward");
  EXPECT_EQ(sharing.materialized_constant_bytes(), 0);
  EXPECT_EQ(sharing.deduped_constant_bytes(), kTableBytes);
  const std::vector<float> want = run_embedding(*source_forward);
  shared.reset();
  source_forward.reset();
  source.reset();
  std::filesystem::remove(file.path);
  EXPECT_EQ(run_embedding(*forward), want);
}

TEST(GgmlEngineTest, CastsInt64ToHalfAndBFloat16) {
  for (const fbs::ScalarType dtype :
       {fbs::ScalarType::HALF, fbs::ScalarType::BFLOAT16}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    TestProgram program;
    program.input("x", fbs::ScalarType::LONG, {2, 3});
    program.call(
        "y",
        "torch.ops.aten._to_copy.default",
        {{"self", std::string("x")}},
        dtype,
        {2, 3});
    auto host = GgmlEngineHost::create();
    auto context = make_context(*host, program.finish("y"));
    auto executable = context->compile("forward");
    const std::vector<int64_t> x = {0, 1, 2, 3, 4, 5};
    executable->set_input(0, x.data(), x.size(), ScalarType::Long);
    executable->execute();
    std::vector<float> y(6);
    executable->get_output(0, y.data(), y.size(), ScalarType::Float);
    EXPECT_EQ(y, (std::vector<float>{0, 1, 2, 3, 4, 5}));
  }
}

TEST(GgmlEngineTest, SumOverTrailingDims) {
  const std::vector<int64_t> shape = {2, 3, 4, 5};
  struct Case {
    std::vector<int64_t> dims;
    bool keepdim;
    size_t width;
    std::vector<int64_t> out_shape;
  };
  for (const Case& c :
       {Case{{3}, true, 5, {2, 3, 4, 1}},
        Case{{-1}, false, 5, {2, 3, 4}},
        Case{{2, 3}, true, 20, {2, 3, 1, 1}},
        Case{{3, -2}, false, 20, {2, 3}}}) {
    for (const size_t cached : {size_t{0}, size_t{1}}) {
      SCOPED_TRACE(std::to_string(c.width) + std::to_string(cached));
      TestProgram program;
      program.input("x", fbs::ScalarType::FLOAT, shape);
      program.call(
          "y",
          "torch.ops.aten.sum.dim_IntList",
          {{"self", std::string("x")},
           {"dim", c.dims},
           {"keepdim", BoolValue{c.keepdim}}},
          fbs::ScalarType::FLOAT,
          c.out_shape);
      auto host = GgmlEngineHost::create(
          GgmlEngineOptions{.max_cached_graphs = cached});
      auto context = make_context(*host, program.finish("y"));
      auto executable = context->compile("forward");
      for (const float scale : {1.0f, -3.0f}) {
        std::vector<float> x(120);
        for (size_t i = 0; i < x.size(); ++i) {
          x[i] = scale * std::cos(static_cast<float>(i) * 1.3f);
        }
        executable->set_input(0, x.data(), x.size(), ScalarType::Float);
        executable->execute();
        std::vector<float> y(120 / c.width);
        executable->get_output(0, y.data(), y.size(), ScalarType::Float);
        for (size_t row = 0; row < y.size(); ++row) {
          double expected = 0.0;
          for (size_t i = 0; i < c.width; ++i) {
            expected += x[row * c.width + i];
          }
          EXPECT_NEAR(y[row], expected, 1e-5) << row;
        }
      }
    }
  }
}

TEST(GgmlEngineTest, RejectsSumOverARepeatedDim) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {2, 3, 4});
  program.call(
      "y",
      "torch.ops.aten.sum.dim_IntList",
      {{"self", std::string("x")},
       {"dim", std::vector<int64_t>{1, -2}},
       {"keepdim", BoolValue{false}}},
      fbs::ScalarType::FLOAT,
      {2, 4});
  expect_compile_error(program.finish("y"), "sum repeats a dimension");
}

TEST(GgmlEngineTest, RejectsUnsupportedArgmaxBeforeExecution) {
  constexpr auto kFloat = fbs::ScalarType::FLOAT;
  constexpr auto kLong = fbs::ScalarType::LONG;
  expect_dim_op_rejections(
      "torch.ops.aten.argmax.default",
      kLong,
      {{{0, 3}, kFloat, 1, "empty"},
       {{2, 4}, kLong, std::nullopt, "floating-point"},
       {{2, 4}, kFloat, 2, "out of range"},
       {{}, kFloat, 1, "out of range"}});
}

TEST(GgmlEngineTest, AmaxOverTrailingDims) {
  const std::vector<int64_t> shape = {2, 3, 4, 5};
  struct Case {
    std::vector<int64_t> dims;
    bool keepdim;
    size_t width;
    std::vector<int64_t> out_shape;
  };
  constexpr float kInf = std::numeric_limits<float>::infinity();
  for (const Case& c :
       {Case{{-1}, true, 5, {2, 3, 4, 1}},
        Case{{2, 3}, false, 20, {2, 3}},
        Case{{0, 1, 2, 3}, false, 120, {}}}) {
    for (const size_t cached : {size_t{0}, size_t{1}}) {
      SCOPED_TRACE(std::to_string(c.width) + std::to_string(cached));
      TestProgram program;
      program.input("x", fbs::ScalarType::FLOAT, shape);
      program.call(
          "y",
          "torch.ops.aten.amax.default",
          {{"self", std::string("x")},
           {"dim", c.dims},
           {"keepdim", BoolValue{c.keepdim}}},
          fbs::ScalarType::FLOAT,
          c.out_shape);
      auto host = GgmlEngineHost::create(
          GgmlEngineOptions{.max_cached_graphs = cached});
      auto context = make_context(*host, program.finish("y"));
      auto executable = context->compile("forward");
      for (const float scale : {1.0f, -3.0f}) {
        std::vector<float> x(120);
        for (size_t i = 0; i < x.size(); ++i) {
          x[i] = scale * std::cos(static_cast<float>(i) * 1.3f);
        }
        // The first row is all -inf, and the last holds +inf.
        std::fill_n(x.begin(), c.width, -kInf);
        x.back() = kInf;
        executable->set_input(0, x.data(), x.size(), ScalarType::Float);
        executable->execute();
        std::vector<float> y(120 / c.width);
        executable->get_output(0, y.data(), y.size(), ScalarType::Float);
        std::vector<float> expected(y.size(), -kInf);
        for (size_t i = 0; i < x.size(); ++i) {
          expected[i / c.width] = std::max(expected[i / c.width], x[i]);
        }
        EXPECT_EQ(y, expected);
      }
    }
  }
}

// where(condition, self, other) over [4] F32 inputs self and other.
TestProgram where_program(fbs::ScalarType condition_dtype) {
  TestProgram program;
  program.input("condition", condition_dtype, {4});
  program.input("self", fbs::ScalarType::FLOAT, {4});
  program.input("other", fbs::ScalarType::FLOAT, {4});
  return program;
}

TEST(GgmlEngineTest, WhereRejectsAConditionThatIsNotBool) {
  TestProgram program = where_program(fbs::ScalarType::FLOAT);
  program.call(
      "y",
      "torch.ops.aten.where.self",
      {{"condition", std::string("condition")},
       {"self", std::string("self")},
       {"other", std::string("other")}},
      fbs::ScalarType::FLOAT,
      {4});
  expect_compile_error(program.finish("y"), "condition must be a bool");
}

// A package can declare a bool that holds other values: 2 * (x < 0) here.
TEST(GgmlEngineTest, WhereKeepsItsGatherInsideTheCandidates) {
  TestProgram program = where_program(fbs::ScalarType::FLOAT);
  program.call(
      "negative",
      "torch.ops.aten.lt.Scalar",
      {{"self", std::string("condition")}, {"other", 0.0}},
      fbs::ScalarType::BOOL,
      {4});
  program.call(
      "two",
      "torch.ops.aten.mul.Tensor",
      {{"self", std::string("negative")}, {"other", 2.0}},
      fbs::ScalarType::BOOL,
      {4});
  program.call(
      "y",
      "torch.ops.aten.where.self",
      {{"condition", std::string("two")},
       {"self", std::string("self")},
       {"other", std::string("other")}},
      fbs::ScalarType::FLOAT,
      {4});
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, program.finish("y"));
  auto executable = context->compile("forward");
  const std::vector<float> condition{1.0f, -1.0f, 3.0f, 0.0f};
  const std::vector<float> self{10.0f, 11.0f, 12.0f, 13.0f};
  const std::vector<float> other{20.0f, 21.0f, 22.0f, 23.0f};
  executable->set_input(0, condition.data(), 4, ScalarType::Float);
  executable->set_input(1, self.data(), 4, ScalarType::Float);
  executable->set_input(2, other.data(), 4, ScalarType::Float);
  executable->execute();
  std::vector<float> y(4);
  executable->get_output(0, y.data(), y.size(), ScalarType::Float);
  EXPECT_EQ(y, (std::vector<float>{20.0f, 11.0f, 22.0f, 23.0f}));
}

// full(size) declared as a [2, 3] F32 output.
std::vector<uint8_t> make_full_program(const std::vector<int64_t>& size) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {2, 3});
  program.call(
      "filled",
      "torch.ops.aten.full.default",
      {{"size", size}, {"fill_value", 0.5}},
      fbs::ScalarType::FLOAT,
      {2, 3});
  program.call(
      "y",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("x")}, {"other", std::string("filled")}},
      fbs::ScalarType::FLOAT,
      {2, 3});
  return program.finish("y");
}

TEST(GgmlEngineTest, FullRefusesASizeItsOutputDoesNotDeclare) {
  for (const std::vector<int64_t>& size :
       {std::vector<int64_t>{65536, 65536, 16},
        std::vector<int64_t>{
            int64_t{1} << 20, int64_t{1} << 20, 1 << 20, 1 << 20},
        std::vector<int64_t>{3, 2}}) {
    SCOPED_TRACE(size.size());
    expect_compile_error(make_full_program(size), "does not fit its output");
  }
  auto host = GgmlEngineHost::create();
  auto context = make_context(*host, make_full_program({2, 3}));
  auto executable = context->compile("forward");
  const std::vector<float> x{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  executable->execute();
  std::vector<float> y(6);
  executable->get_output(0, y.data(), y.size(), ScalarType::Float);
  EXPECT_EQ(y, (std::vector<float>{1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f}));
}

TEST(GgmlEngineTest, FullFillsF16OutputsDirectly) {
  // An F16 full is one F16 fill; it holds 0.3 rounded to F16.
  TestProgram program;
  program.call(
      "filled",
      "torch.ops.aten.full.default",
      {{"size", std::vector<int64_t>{2, 3}}, {"fill_value", 0.3}},
      fbs::ScalarType::HALF,
      {2, 3});
  auto host =
      GgmlEngineHost::create(GgmlEngineOptions{.print_graph_ops = true});
  auto context = make_context(*host, program.finish("filled"));
  auto executable = context->compile("forward");
  ::testing::internal::CaptureStderr();
  executable->execute();
  const std::string ops = ::testing::internal::GetCapturedStderr();
  EXPECT_NE(ops.find(" FILL=1"), std::string::npos) << ops;
  EXPECT_EQ(ops.find(" CPY="), std::string::npos) << ops;
  std::vector<float> y(6);
  executable->get_output(0, y.data(), y.size(), ScalarType::Float);
  EXPECT_EQ(y, std::vector<float>(6, 1229.0f / 4096));
}

// A split of an [extent] F32 input into `pieces` declared [1] outputs, with
// `args` after self and dim 0; returns the first piece.
std::vector<uint8_t> make_split_program(
    int64_t extent,
    const char* target,
    const std::pair<std::string, TestArg>& sizes,
    size_t pieces) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {extent});
  std::vector<std::string> names;
  for (size_t i = 0; i < pieces; ++i) {
    names.push_back("piece" + std::to_string(i));
  }
  program.call_list(
      "split",
      target,
      {{"self", std::string("x")}, sizes, {"dim", int64_t{0}}},
      names,
      {1});
  return program.finish(names.front());
}

TEST(GgmlEngineTest, SplitRefusesSizesThatOverflowOrOutnumberItsOutputs) {
  // The sizes wrap around to 4 in int64.
  constexpr int64_t kQuarter = int64_t{1} << 62;
  expect_compile_error(
      make_split_program(
          4,
          "torch.ops.aten.split_with_sizes_copy.default",
          {"split_sizes",
           std::vector<int64_t>{kQuarter, kQuarter, kQuarter, kQuarter + 4}},
          4),
      "add up");
  // 2^31 - 1 pieces of one element for two declared outputs, refused before
  // the pieces are listed.
  expect_compile_error(
      make_split_program(
          (int64_t{1} << 31) - 1,
          "torch.ops.aten.split_copy.Tensor",
          {"split_size", int64_t{1}},
          2),
      "one tensor per piece");
  auto host = GgmlEngineHost::create();
  auto context = make_context(
      *host,
      make_split_program(
          4,
          "torch.ops.aten.split_with_sizes_copy.default",
          {"split_sizes", std::vector<int64_t>{1, 1, 1, 1}},
          4));
  auto executable = context->compile("forward");
  const std::vector<float> x{1.0f, 2.0f, 3.0f, 4.0f};
  executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  executable->execute();
  float first = 0.0f;
  executable->get_output(0, &first, 1, ScalarType::Float);
  EXPECT_EQ(first, 1.0f);
}

// y = x + expand(z) + expand(z) + ..., `count` adds: each a REPEAT node, its
// shape leaf and an ADD node.
std::vector<uint8_t> make_expand_add_chain(int count) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {1, 64});
  program.input("z", fbs::ScalarType::FLOAT, {1, 1});
  std::string last = "x";
  for (int i = 0; i < count; ++i) {
    const std::string expanded = "e" + std::to_string(i);
    const std::string sum = "y" + std::to_string(i);
    program.call(
        expanded,
        "torch.ops.aten.expand_copy.default",
        {{"self", std::string("z")}, {"size", std::vector<int64_t>{1, 64}}},
        fbs::ScalarType::FLOAT,
        {1, 64});
    program.call(
        sum,
        "torch.ops.aten.add.Tensor",
        {{"self", last}, {"other", expanded}},
        fbs::ScalarType::FLOAT,
        {1, 64});
    last = sum;
  }
  return program.finish(last);
}

// GCC defines __SANITIZE_*__ but has __has_feature only from version 14.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define PTN_TEST_SANITIZED
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer)
#define PTN_TEST_SANITIZED
#endif
#endif

bool limit_address_space_to_4gib() {
  const rlimit limit{.rlim_cur = 4ULL << 30, .rlim_max = 4ULL << 30};
  rlimit applied{};
  return setrlimit(RLIMIT_AS, &limit) == 0 &&
      getrlimit(RLIMIT_AS, &applied) == 0 && applied.rlim_cur == limit.rlim_cur;
}

// macOS refuses any finite RLIMIT_AS. The probe child only makes system calls,
// so forking this threaded process is safe for it.
bool can_limit_address_space() {
  const pid_t pid = fork();
  if (pid == 0) {
    _exit(limit_address_space_to_4gib() ? 0 : 2);
  }
  int status = 0;
  return pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
      WEXITSTATUS(status) == 0;
}

// Runs make_expand_add_chain(count) once under a 4 GiB address-space limit and
// exits 0 if its result is right, 2 if the limit could not be set.
[[noreturn]] void run_chain_under_limit(
    const std::vector<uint8_t>& program,
    int count,
    size_t cached) {
  if (!limit_address_space_to_4gib()) {
    std::exit(2);
  }
  auto host = GgmlEngineHost::create(
      GgmlEngineOptions{.cpu_threads = 2, .max_cached_graphs = cached});
  auto context = make_context(*host, program);
  auto executable = context->compile("forward");
  const std::vector<float> x(64, 1.0f);
  const float z = 0.5f;
  executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  executable->set_input(1, &z, 1, ScalarType::Float);
  executable->execute();
  std::vector<float> y(64);
  executable->get_output(0, y.data(), y.size(), ScalarType::Float);
  std::exit(y[63] == 1.0f + 0.5f * static_cast<float>(count) ? 0 : 1);
}

// ggml mallocs a scheduler's split context in proportion to its size, about
// 20 KB per unit, so a scheduler sized from a method's metadata budget, 80
// tensors per node, takes gigabytes. An address-space limit refuses that even
// though the pages are never touched; each chain runs in a child under 4 GiB.
// Earlier tests leave the CPU backend's OpenMP threads running, and a forked
// child of a threaded process can deadlock in them, so each child re-executes
// the test binary and runs only this test ("threadsafe" death tests).
TEST(GgmlEngineTest, SizesTheSchedulerFromTheBuiltGraph) {
#ifdef PTN_TEST_SANITIZED
  GTEST_SKIP() << "sanitizers reserve more address space than the limit";
#endif
  if (!can_limit_address_space()) {
    GTEST_SKIP() << "this host refuses a 4 GiB address-space limit";
  }
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  // 2,000 and 10,000 method nodes; the second builds about 10,000 graph nodes
  // and 5,000 leafs.
  for (const int count : {1000, 5000}) {
    const std::vector<uint8_t> program = make_expand_add_chain(count);
    for (const size_t cached : {size_t{0}, size_t{1}}) {
      EXPECT_EXIT(
          run_chain_under_limit(program, count, cached),
          ::testing::ExitedWithCode(0),
          "")
          << count << " adds, " << cached << " cached graphs";
    }
  }
}

// A package constant: raw bytes, stored as `dtype` of `shape` (U8 bytes by
// default, as packed constants are).
struct PackagedConstant {
  std::string key;
  std::vector<uint8_t> bytes;
  std::string dtype = "U8";
  std::vector<int64_t> shape;
};

std::unique_ptr<GgmlEngineContext> make_constants_context(
    GgmlEngineHost& host,
    const std::vector<uint8_t>& program_bytes,
    const std::vector<PackagedConstant>& constants) {
  std::string header = "{";
  size_t offset = 0;
  for (const PackagedConstant& constant : constants) {
    std::string shape;
    for (const int64_t size : constant.shape.empty()
             ? std::vector<int64_t>{static_cast<int64_t>(constant.bytes.size())}
             : constant.shape) {
      shape += (shape.empty() ? "" : ",") + std::to_string(size);
    }
    header += (header.size() == 1 ? "\"" : ",\"") + constant.key +
        R"(":{"dtype":")" + constant.dtype + R"(","shape":[)" + shape +
        R"(],"data_offsets":[)" + std::to_string(offset) + "," +
        std::to_string(offset + constant.bytes.size()) + "]}";
    offset += constant.bytes.size();
  }
  header += "}";
  std::vector<uint8_t> safetensors = testing::make_safetensors(header, offset);
  uint8_t* payload = safetensors.data() + safetensors.size() - offset;
  for (const PackagedConstant& constant : constants) {
    payload = std::ranges::copy(constant.bytes, payload).out;
  }
  auto package = std::make_shared<const Package>(
      Package::load(OwnedBytes::from_vector(testing::make_zip({
          {kProgramEntry, program_bytes},
          {kSafeTensorsEntry, std::move(safetensors)},
      }))));
  auto program = std::make_shared<const Program>(
      Program::load(program_bytes.data(), program_bytes.size()));
  return host.create_ggml_context(std::move(program), std::move(package));
}

// The batched MoE expert form: y[s] = experts[ids[s]] @ x[s] for experts
// [E, O, I] and activations x [S, I], through an index on dim 0 and a bmm.
std::vector<uint8_t> make_expert_matmul_program(
    fbs::ScalarType dtype,
    const std::vector<int64_t>& experts,
    int64_t count,
    const char* codec = nullptr) {
  const int64_t out = experts[1];
  const int64_t in = experts[2];
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {count, in});
  program.input("ids", fbs::ScalarType::LONG, {count});
  program.constant("experts", dtype, experts, codec);
  program.call(
      "selected",
      "torch.ops.aten.index.Tensor",
      {{"self", std::string("experts")},
       {"indices", TestOptionalTensors{"ids"}}},
      fbs::ScalarType::FLOAT,
      {count, out, in});
  program.call(
      "column",
      "torch.ops.aten.unsqueeze_copy.default",
      {{"self", std::string("x")}, {"dim", int64_t{-1}}},
      fbs::ScalarType::FLOAT,
      {count, in, 1});
  program.call(
      "product",
      "torch.ops.aten.bmm.default",
      {{"self", std::string("selected")}, {"mat2", std::string("column")}},
      fbs::ScalarType::FLOAT,
      {count, out, 1});
  program.call(
      "y",
      "torch.ops.aten.squeeze_copy.dims",
      {{"self", std::string("product")}, {"dim", std::vector<int64_t>{-1}}},
      fbs::ScalarType::FLOAT,
      {count, out});
  return program.finish("y");
}

// `tokens` tokens routed to `k` distinct experts each, as batched MoE layers
// flatten them: token t's experts are ids[t * k .. t * k + k).
std::vector<int64_t> routed_expert_ids(
    int64_t tokens,
    int64_t k,
    int64_t experts,
    std::mt19937& rng) {
  std::vector<int64_t> all(static_cast<size_t>(experts));
  std::iota(all.begin(), all.end(), 0);
  std::vector<int64_t> ids;
  for (int64_t t = 0; t < tokens; ++t) {
    std::ranges::shuffle(all, rng);
    ids.insert(ids.end(), all.begin(), all.begin() + k);
  }
  return ids;
}

std::vector<float> run_expert_matmul(
    GgmlEngineContext& context,
    const std::vector<float>& x,
    const std::vector<int64_t>& ids,
    size_t outputs) {
  auto executable = context.compile("forward");
  executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  executable->set_input(1, ids.data(), ids.size(), ScalarType::Long);
  executable->execute();
  std::vector<float> y(outputs);
  executable->get_output(0, y.data(), y.size(), ScalarType::Float);
  return y;
}

// Weights and activations in quarters within [-0.5, 0.5] over 32 inputs keep
// every product and partial sum exact in F16, BF16, TF32 and F32, so ggml and
// the reference agree exactly whatever their conversions and summation order.
TEST(GgmlEngineTest, LowersFloatExpertGathersToMulMatId) {
  constexpr int64_t kOut = 8;
  constexpr int64_t kIn = 32;
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> quarter(-2, 2);
  auto host = GgmlEngineHost::create();
  for (const fbs::ScalarType dtype :
       {fbs::ScalarType::FLOAT,
        fbs::ScalarType::HALF,
        fbs::ScalarType::BFLOAT16}) {
    for (const int64_t experts : {4, 8}) {
      for (const int64_t k : {1, 2}) {
        for (const int64_t tokens : {1, 3, 5}) {
          SCOPED_TRACE(
              std::string(fbs::EnumNameScalarType(dtype)) +
              " E=" + std::to_string(experts) + " k=" + std::to_string(k) +
              " T=" + std::to_string(tokens));
          const int64_t count = tokens * k;
          std::vector<float> weights(static_cast<size_t>(experts * kOut * kIn));
          std::ranges::generate(
              weights, [&] { return static_cast<float>(quarter(rng)) / 4; });
          std::vector<uint8_t> bytes;
          for (const float w : weights) {
            if (dtype == fbs::ScalarType::FLOAT) {
              const auto* raw = reinterpret_cast<const uint8_t*>(&w);
              bytes.insert(bytes.end(), raw, raw + sizeof(float));
            } else {
              const uint16_t bits = to_16_bit(w, dtype);
              bytes.push_back(static_cast<uint8_t>(bits & 0xFF));
              bytes.push_back(static_cast<uint8_t>(bits >> 8));
            }
          }
          std::vector<float> x;
          for (int64_t t = 0; t < tokens; ++t) {
            std::vector<float> token(kIn);
            std::ranges::generate(
                token, [&] { return static_cast<float>(quarter(rng)) / 4; });
            for (int64_t j = 0; j < k; ++j) {
              x.insert(x.end(), token.begin(), token.end());
            }
          }
          const std::vector<int64_t> ids =
              routed_expert_ids(tokens, k, experts, rng);
          auto context = make_constants_context(
              *host,
              make_expert_matmul_program(dtype, {experts, kOut, kIn}, count),
              {{.key = "experts",
                .bytes = bytes,
                .dtype = dtype == fbs::ScalarType::FLOAT ? "F32"
                    : dtype == fbs::ScalarType::HALF     ? "F16"
                                                         : "BF16",
                .shape = {experts, kOut, kIn}}});
          const std::vector<float> y = run_expert_matmul(
              *context, x, ids, static_cast<size_t>(count * kOut));
          std::vector<float> expected(y.size());
          for (int64_t s = 0; s < count; ++s) {
            for (int64_t o = 0; o < kOut; ++o) {
              double sum = 0.0;
              for (int64_t i = 0; i < kIn; ++i) {
                sum += static_cast<double>(
                           weights[((ids[s] * kOut) + o) * kIn + i]) *
                    x[s * kIn + i];
              }
              expected[s * kOut + o] = static_cast<float>(sum);
            }
          }
          EXPECT_EQ(y, expected);
        }
      }
    }
  }
}

// Random blocks of a gguf:<type> weight, with each fp16 super-block scale set
// at its byte offset so that the weights are finite and of moderate size.
std::vector<uint8_t>
random_gguf_blocks(std::string_view type, size_t blocks, std::mt19937& rng) {
  static const std::map<std::string_view, std::vector<std::pair<size_t, float>>>
      kScales = {
          {"q4_k", {{0, 0x1p-8f}, {2, 0x1p-5f}}},
          {"q5_k", {{0, 0x1p-8f}, {2, 0x1p-4f}}},
          {"q6_k", {{208, 0x1p-14f}}},
          {"q8_0", {{0, 0x1p-8f}}},
          {"q5_1", {{0, 0x1p-5f}, {2, -15 * 0x1p-5f}}},
      };
  const auto* layout =
      std::ranges::find(kGgufBlockLayouts, type, &GgufBlockLayout::type);
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<uint8_t> bytes(blocks * layout->bytes);
  std::ranges::generate(bytes, [&] { return static_cast<uint8_t>(byte(rng)); });
  for (size_t b = 0; b < blocks; ++b) {
    for (const auto& [offset, scale] : kScales.at(type)) {
      const uint16_t bits = to_16_bit(scale, fbs::ScalarType::HALF);
      bytes[b * layout->bytes + offset] = static_cast<uint8_t>(bits & 0xFF);
      bytes[b * layout->bytes + offset + 1] = static_cast<uint8_t>(bits >> 8);
    }
  }
  return bytes;
}

// ggml quantizes the activations of a quantized matmul in its own blocks, so
// each expert's rows are compared against the same expert through the packed
// linear lowering. Activations of +-127/1024 survive that requantization
// exactly (see test_ggml_ops.py), so both paths multiply the same values and
// differ only in summation order.
TEST(GgmlEngineTest, LowersPackedExpertGathersLikePackedLinears) {
  constexpr int64_t kOut = 8;
  constexpr int64_t kIn = 512;
  std::mt19937 rng(11);
  std::bernoulli_distribution negative(0.5);
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  for (const std::string type : {"q4_k", "q5_k", "q6_k", "q8_0", "q5_1"}) {
    const std::string codec = "gguf:" + type;
    const auto* layout =
        std::ranges::find(kGgufBlockLayouts, type, &GgufBlockLayout::type);
    const size_t row_bytes =
        static_cast<size_t>(kIn / layout->values) * layout->bytes;
    for (const auto& [experts, k, tokens] : std::vector<std::array<int64_t, 3>>{
             {4, 1, 1}, {4, 2, 3}, {8, 2, 1}, {8, 1, 6}, {8, 2, 16}}) {
      SCOPED_TRACE(
          type + " E=" + std::to_string(experts) + " k=" + std::to_string(k) +
          " T=" + std::to_string(tokens));
      const int64_t count = tokens * k;
      const std::vector<uint8_t> blocks = random_gguf_blocks(
          type,
          static_cast<size_t>(experts * kOut) * row_bytes / layout->bytes,
          rng);
      std::vector<float> x;
      for (int64_t t = 0; t < tokens; ++t) {
        std::vector<float> token(kIn);
        std::ranges::generate(
            token, [&] { return (negative(rng) ? -127.0f : 127.0f) / 1024; });
        for (int64_t j = 0; j < k; ++j) {
          x.insert(x.end(), token.begin(), token.end());
        }
      }
      const std::vector<int64_t> ids =
          routed_expert_ids(tokens, k, experts, rng);
      auto context = make_constants_context(
          *host,
          make_expert_matmul_program(
              fbs::ScalarType::BYTE,
              {experts, kOut, kIn},
              count,
              codec.c_str()),
          {{.key = "experts", .bytes = blocks}});
      const std::vector<float> y = run_expert_matmul(
          *context, x, ids, static_cast<size_t>(count * kOut));
      ASSERT_TRUE(std::ranges::any_of(y, [](float v) { return v != 0.0f; }));
      for (int64_t e = 0; e < experts; ++e) {
        TestProgram linear;
        linear.input("x", fbs::ScalarType::FLOAT, {count, kIn});
        linear.constant("w", fbs::ScalarType::BYTE, {kOut, kIn}, codec.c_str());
        linear.call(
            "y",
            "torch.ops.aten.linear.default",
            {{"input", std::string("x")}, {"weight", std::string("w")}},
            fbs::ScalarType::FLOAT,
            {count, kOut});
        const auto begin =
            blocks.begin() + static_cast<std::ptrdiff_t>(e * kOut * row_bytes);
        auto reference = make_constants_context(
            *host,
            linear.finish("y"),
            {{.key = "w",
              .bytes = {
                  begin,
                  begin + kOut * static_cast<std::ptrdiff_t>(row_bytes)}}});
        auto executable = reference->compile("forward");
        executable->set_input(0, x.data(), x.size(), ScalarType::Float);
        executable->execute();
        std::vector<float> expected(static_cast<size_t>(count * kOut));
        executable->get_output(
            0, expected.data(), expected.size(), ScalarType::Float);
        for (int64_t s = 0; s < count; ++s) {
          if (ids[s] != e) {
            continue;
          }
          for (int64_t o = 0; o < kOut; ++o) {
            const float want = expected[s * kOut + o];
            EXPECT_NEAR(y[s * kOut + o], want, 1e-5f * (1 + std::abs(want)))
                << "row " << s << " output " << o;
          }
        }
      }
    }
  }
}

TEST(GgmlEngineTest, RejectsExpertIdsOutsideTheExpertsAtRunTime) {
  auto host = GgmlEngineHost::create();
  auto context = make_constants_context(
      *host,
      make_expert_matmul_program(fbs::ScalarType::FLOAT, {4, 2, 32}, 2),
      {{.key = "experts",
        .bytes = std::vector<uint8_t>(4 * 2 * 32 * sizeof(float)),
        .dtype = "F32",
        .shape = {4, 2, 32}}});
  auto executable = context->compile("forward");
  const std::vector<float> x(64, 1.0f);
  executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  for (const std::vector<int64_t>& ids :
       {std::vector<int64_t>{0, 4}, std::vector<int64_t>{-1, 0}}) {
    executable->set_input(1, ids.data(), ids.size(), ScalarType::Long);
    try {
      executable->execute();
      FAIL() << "execute accepted expert ids " << ids[0] << ", " << ids[1];
    } catch (const std::out_of_range& error) {
      EXPECT_NE(
          std::string(error.what()).find("row index is outside [0, 4)"),
          std::string::npos)
          << error.what();
    }
  }
}

// Without activation quantization, GGUF experts load dequantized to F32 and
// each expert gather's result is the exact product, where ggml's 8-bit
// activations are more than 10x further off.
TEST(GgmlEngineTest, PackedExpertsRunInF32WithoutActivationQuant) {
  constexpr int64_t kExperts = 4;
  constexpr int64_t kOut = 2;
  constexpr int64_t kIn = 256;
  // q8_0 blocks of 32 quants q = (n % 7) - 3 at scale 1/64 (F16 0x2400).
  std::vector<uint8_t> blocks;
  std::vector<float> weights;
  for (int64_t n = 0; n < kExperts * kOut * kIn; ++n) {
    if (n % 32 == 0) {
      blocks.insert(blocks.end(), {0x00, 0x24});
    }
    const int q = static_cast<int>(n % 7) - 3;
    blocks.push_back(static_cast<uint8_t>(static_cast<int8_t>(q)));
    weights.push_back(static_cast<float>(q) / 64);
  }
  const std::vector<int64_t> ids{3, 1};
  std::vector<float> x;
  for (int64_t s = 0; s < 2; ++s) {
    for (int64_t i = 0; i < kIn; ++i) {
      x.push_back(static_cast<float>((i + s) % 7) / 7 - 0.3f);
    }
  }
  std::vector<double> exact;
  for (int64_t s = 0; s < 2; ++s) {
    for (int64_t o = 0; o < kOut; ++o) {
      double sum = 0;
      for (int64_t i = 0; i < kIn; ++i) {
        sum += weights[(ids[s] * kOut + o) * kIn + i] * x[s * kIn + i];
      }
      exact.push_back(sum);
    }
  }
  std::vector<double> errors;
  for (const bool allow : {true, false}) {
    auto host = GgmlEngineHost::create(
        GgmlEngineOptions{.dequantize_weight_only_for_testing = !allow});
    auto context = make_constants_context(
        *host,
        make_expert_matmul_program(
            fbs::ScalarType::BYTE, {kExperts, kOut, kIn}, 2, "gguf:q8_0"),
        {{.key = "experts", .bytes = blocks}});
    const std::vector<float> y = run_expert_matmul(*context, x, ids, 4);
    double error = 0;
    for (size_t j = 0; j < y.size(); ++j) {
      error = std::max(error, std::abs(y[j] - exact[j]));
    }
    errors.push_back(error);
    EXPECT_EQ(
        context->materialized_constant_bytes(),
        allow ? blocks.size() : weights.size() * sizeof(float));
  }
  EXPECT_LT(errors[1], 1e-5);
  EXPECT_GT(errors[0], 10 * errors[1]);
}

// [E, O, I] packed experts read other than as an expert gather's weights.
TEST(GgmlEngineTest, RejectsPackedExpertsOutsideExpertGathers) {
  const auto gather = [](const TestOptionalTensors& indices, bool bmm) {
    TestProgram program;
    program.input("ids", fbs::ScalarType::LONG, {2});
    program.input("x", fbs::ScalarType::FLOAT, {2, 32, 1});
    program.constant("experts", fbs::ScalarType::BYTE, {4, 2, 32}, "gguf:q8_0");
    program.call(
        "selected",
        "torch.ops.aten.index.Tensor",
        {{"self", std::string("experts")}, {"indices", indices}},
        fbs::ScalarType::FLOAT,
        {2, 2, 32});
    program.call(
        "y",
        bmm ? "torch.ops.aten.bmm.default" : "torch.ops.aten.mul.Tensor",
        {{"self", std::string("selected")},
         {bmm ? "mat2" : "other",
          bmm ? TestArg(std::string("x")) : TestArg(2.0)}},
        fbs::ScalarType::FLOAT,
        {2, 2, bmm ? int64_t{1} : int64_t{32}});
    return program.finish("y");
  };
  auto host = GgmlEngineHost::create(kAllowActivationQuant);
  for (const auto& [indices, bmm] :
       std::vector<std::pair<TestOptionalTensors, bool>>{
           {TestOptionalTensors{"ids"}, false},
           {TestOptionalTensors{std::nullopt, "ids"}, true},
           {TestOptionalTensors{"ids", "ids"}, true}}) {
    expect_compile_error(
        *make_constants_context(
            *host,
            gather(indices, bmm),
            {{.key = "experts",
              .bytes = std::vector<uint8_t>(4 * 2 * kQ8_0BlockBytes)}}),
        "may only feed expert gathers");
  }
}

TEST(GgmlEngineTest, IndexRefusesInnerDimsAndSeveralIndexTensors) {
  const auto gather = [](const TestOptionalTensors& indices) {
    TestProgram program;
    program.input("ids", fbs::ScalarType::LONG, {2});
    program.constant("table", fbs::ScalarType::FLOAT, {4, 2, 32});
    program.call(
        "y",
        "torch.ops.aten.index.Tensor",
        {{"self", std::string("table")}, {"indices", indices}},
        fbs::ScalarType::FLOAT,
        {2, 2, 32});
    return program.finish("y");
  };
  auto host = GgmlEngineHost::create();
  for (const auto& [indices, message] :
       std::vector<std::pair<TestOptionalTensors, std::string>>{
           {TestOptionalTensors{std::nullopt, "ids"}, "indexing dim 0 only"},
           {TestOptionalTensors{"ids", "ids"}, "a single index tensor"}}) {
    expect_compile_error(
        *make_constants_context(
            *host,
            gather(indices),
            {{.key = "table",
              .bytes = std::vector<uint8_t>(4 * 2 * 32 * sizeof(float)),
              .dtype = "F32",
              .shape = {4, 2, 32}}}),
        message);
  }
}

// exp(bias) reads only a constant and is computed once; exp(state) reads a
// buffer each call writes, so it sees each call's state.
TEST(GgmlEngineTest, FoldsConstantsButNotWrittenBuffers) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {4});
  program.constant(
      "state", fbs::ScalarType::FLOAT, {4}, nullptr, /*mutated=*/true);
  program.constant("bias", fbs::ScalarType::FLOAT, {4});
  const auto exp = [&](const char* name, const char* source) {
    program.call(
        name,
        "torch.ops.aten.exp.default",
        {{"self", std::string(source)}},
        fbs::ScalarType::FLOAT,
        {4});
  };
  const auto add = [&](const char* name, const char* left, const char* right) {
    program.call(
        name,
        "torch.ops.aten.add.Tensor",
        {{"self", std::string(left)}, {"other", std::string(right)}},
        fbs::ScalarType::FLOAT,
        {4});
  };
  exp("decay", "state");
  exp("scale", "bias");
  add("sum", "decay", "scale");
  add("y", "sum", "x");
  add("next", "state", "x");
  program.mutate("state", "next");
  const std::vector<uint8_t> bytes = program.finish("y");
  const std::vector<PackagedConstant> constants = {
      {.key = "state",
       .bytes = std::vector<uint8_t>(4 * sizeof(float)),
       .dtype = "F32",
       .shape = {4}},
      {.key = "bias",
       .bytes = std::vector<uint8_t>(4 * sizeof(float)),
       .dtype = "F32",
       .shape = {4}}};
  for (const bool fold : {true, false}) {
    SCOPED_TRACE(fold);
    auto host =
        GgmlEngineHost::create(GgmlEngineOptions{.fold_constants = fold});
    auto context = make_constants_context(*host, bytes, constants);
    auto executable = context->compile("forward");
    // exp(bias) is held beside the two constants when folded.
    EXPECT_EQ(
        context->materialized_constant_bytes(),
        (fold ? 3 : 2) * 4 * sizeof(float));
    const std::vector<float> x(4, 1.0f);
    for (const float expected : {3.0f, (std::exp(1.0f) + 1.0f) + 1.0f}) {
      executable->set_input(0, x.data(), x.size(), ScalarType::Float);
      executable->execute();
      std::vector<float> y(4);
      executable->get_output(0, y.data(), y.size(), ScalarType::Float);
      EXPECT_EQ(y, std::vector<float>(4, expected));
    }
  }
}

// Methods a and b compute exp(bias) + x and c computes -bias + x, each over
// the package's one `bias`.
std::vector<uint8_t> make_folding_methods() {
  TestProgram program;
  for (const char* method : {"a", "b", "c"}) {
    const bool negate = std::string_view(method) == "c";
    program.input("x", fbs::ScalarType::FLOAT, {4});
    program.constant("bias", fbs::ScalarType::FLOAT, {4});
    program.call(
        "folded",
        negate ? "torch.ops.aten.neg.default" : "torch.ops.aten.exp.default",
        {{"self", std::string("bias")}},
        fbs::ScalarType::FLOAT,
        {4});
    program.call(
        "y",
        "torch.ops.aten.add.Tensor",
        {{"self", std::string("folded")}, {"other", std::string("x")}},
        fbs::ScalarType::FLOAT,
        {4});
    program.end_method(method, "y");
  }
  return program.finish_program();
}

std::vector<float> run_folding_method(EngineExecutable& executable) {
  const std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
  executable.set_input(0, x.data(), x.size(), ScalarType::Float);
  executable.execute();
  std::vector<float> y(4);
  executable.get_output(0, y.data(), y.size(), ScalarType::Float);
  return y;
}

// A result computed once from constants is held once per context: a and b
// share exp(bias), while c's -bias is a different op chain with its own.
TEST(GgmlEngineTest, MethodsShareResultsComputedFromConstants) {
  const std::vector<float> bias = {0.5f, -1.0f, 2.0f, 0.25f};
  const std::vector<uint8_t> bias_bytes(
      reinterpret_cast<const uint8_t*>(bias.data()),
      reinterpret_cast<const uint8_t*>(bias.data() + bias.size()));
  const std::vector<PackagedConstant> constants = {
      {.key = "bias", .bytes = bias_bytes, .dtype = "F32", .shape = {4}}};
  const std::vector<uint8_t> program = make_folding_methods();
  constexpr size_t kTensorBytes = 4 * sizeof(float);
  auto host = GgmlEngineHost::create();
  auto context = make_constants_context(*host, program, constants);
  std::vector<std::unique_ptr<EngineExecutable>> executables;
  for (const auto& [method, bytes] :
       std::vector<std::pair<std::string, size_t>>{
           {"a", 2 * kTensorBytes},
           {"b", 2 * kTensorBytes},
           {"c", 3 * kTensorBytes}}) {
    executables.push_back(context->compile(method));
    EXPECT_EQ(context->materialized_constant_bytes(), bytes) << method;
  }
  auto unfolded_host =
      GgmlEngineHost::create(GgmlEngineOptions{.fold_constants = false});
  auto unfolded = make_constants_context(*unfolded_host, program, constants);
  for (size_t i = 0; i < executables.size(); ++i) {
    const std::string method(1, static_cast<char>('a' + i));
    SCOPED_TRACE(method);
    auto reference = unfolded->compile(method);
    const std::vector<float> y = run_folding_method(*executables[i]);
    EXPECT_EQ(y, run_folding_method(*reference));
    EXPECT_EQ(y[1], (i == 2 ? 1.0f : std::exp(-1.0f)) + 2.0f);
  }
}

#ifdef GGML_BACKEND_DL
// The first GPU device of the backend modules a CPU host loads, or null.
ggml_backend_dev_t loaded_gpu_device() {
  GgmlEngineHost::create();
  for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
    ggml_backend_dev_t device = ggml_backend_dev_get(i);
    const enum ggml_backend_dev_type type = ggml_backend_dev_type(device);
    if (type == GGML_BACKEND_DEVICE_TYPE_GPU ||
        type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
      return device;
    }
  }
  return nullptr;
}

// A GPU module in the module directory gives this CPU build a GPU, which a GPU
// host then uses.
TEST(GgmlEngineTest, UsesAGpuModuleOnCpuVariant) {
  ggml_backend_dev_t device = loaded_gpu_device();
  if (device == nullptr) {
    GTEST_SKIP() << "no GPU module in the module directory";
  }
  const std::string name =
      GgmlEngineHost::create(GgmlEngineOptions{.device = GgmlDevice::Gpu})
          ->device_name();
  EXPECT_NE(name.find(ggml_backend_dev_name(device)), std::string::npos)
      << name;
}
#endif

TEST(GgmlEngineTest, GpuUnavailableOnCpuVariant) {
  GgmlEngineOptions options;
  options.device = GgmlDevice::Gpu;
#ifdef GGML_BACKEND_DL
  if (loaded_gpu_device() != nullptr) {
    GTEST_SKIP() << "a GPU module in the module directory gives this CPU "
                    "build a GPU; UsesAGpuModuleOnCpuVariant covers it";
  }
#endif
  EXPECT_THROW(GgmlEngineHost::create(options), std::runtime_error);
}

// One attention reading zero-initialized F32 key and value caches of `cache`
// sizes, [B, H, S, D] for aten SDPA and [B, S, H, D] for custom_sdpa, which
// nothing else uses.
std::vector<uint8_t> make_cache_attention_program(
    bool custom,
    const std::vector<int64_t>& query,
    const std::vector<int64_t>& cache,
    const std::vector<int64_t>& mask = {}) {
  TestProgram program;
  program.input("q", fbs::ScalarType::FLOAT, query);
  if (!mask.empty()) {
    program.input("mask", fbs::ScalarType::FLOAT, mask);
  }
  program.buffer("k_cache", cache);
  program.buffer("v_cache", cache);
  std::vector<std::pair<std::string, TestArg>> args = {
      {"query", std::string("q")},
      {"key", std::string("k_cache")},
      {"value", std::string("v_cache")}};
  if (!mask.empty()) {
    args.push_back({"attn_mask", std::string("mask")});
  }
  if (custom) {
    args.push_back({"start_pos", int64_t{0}});
  }
  program.call(
      "attended",
      custom ? "torch.ops.llama.custom_sdpa.default"
             : "torch.ops.aten.scaled_dot_product_attention.default",
      args,
      fbs::ScalarType::FLOAT,
      query);
  return program.finish("attended");
}

void run_with_zero_inputs(GgmlEngineContext& context) {
  auto executable = context.compile("forward");
  for (size_t i = 0; i < executable->num_inputs(); ++i) {
    const std::vector<int64_t> sizes = executable->input_sizes(i);
    const std::vector<float> input(std::accumulate(
        sizes.begin(), sizes.end(), int64_t{1}, std::multiplies<>()));
    executable->set_input(i, input.data(), input.size(), ScalarType::Float);
  }
  executable->execute();
}

// Calls of the GgmlEngineOptions::gpu_runs_f16_attention_for_testing answers
// below.
int gpu_attention_asked = 0;

bool gpu_runs_attention() {
  ++gpu_attention_asked;
  return true;
}

bool gpu_lacks_attention() {
  ++gpu_attention_asked;
  return false;
}

// The bytes of `program`'s caches stored in F16 when the CPU answers for
// the GPU whether it runs their attention, and how often it was asked.
std::pair<size_t, int> f16_kv_cache_bytes_on_cpu(
    const std::vector<uint8_t>& program,
    bool (*answer)(),
    bool f32_gpu_kv_cache_for_testing = false) {
  gpu_attention_asked = 0;
  auto host = GgmlEngineHost::create(GgmlEngineOptions{
      .gpu_runs_f16_attention_for_testing = answer,
      .f32_gpu_kv_cache_for_testing = f32_gpu_kv_cache_for_testing});
  auto context = make_context(*host, program);
  run_with_zero_inputs(*context);
  return {context->f16_kv_cache_bytes(), gpu_attention_asked};
}

// Caches that only attention reads are F16 where the GPU runs that
// attention over F16 keys and values, and F32 where it does not or where
// f32_gpu_kv_cache_for_testing keeps them.
TEST(GgmlEngineTest, AttentionOnlyKvCachesAreF16WhereTheGpuRunsAttention) {
  constexpr size_t kCachesF16Bytes = 2 * 8 * 2 * 64 * 2;
  const std::vector<uint8_t> custom =
      make_cache_attention_program(true, {1, 1, 2, 64}, {1, 8, 2, 64});
  const std::vector<uint8_t> aten =
      make_cache_attention_program(false, {1, 2, 1, 64}, {1, 2, 8, 64});
  using Result = std::pair<size_t, int>;
  for (const auto& program : {custom, aten}) {
    EXPECT_EQ(
        f16_kv_cache_bytes_on_cpu(program, gpu_runs_attention),
        Result(kCachesF16Bytes, 2));
    EXPECT_EQ(
        f16_kv_cache_bytes_on_cpu(program, gpu_lacks_attention), Result(0, 2));
    EXPECT_EQ(
        f16_kv_cache_bytes_on_cpu(program, gpu_runs_attention, true),
        Result(0, 0));
  }
}

// Two decoders attend the same [1, 8, 2, 64] K/V buffers through custom_sdpa.
std::vector<uint8_t> make_methods_sharing_kv_caches_program(
    bool with_embedding = false) {
  TestProgram program;
  for (const auto& [name, queries] :
       {std::pair{"forward", int64_t{4}},
        std::pair{"text_decoder", int64_t{1}}}) {
    program.input("q", fbs::ScalarType::FLOAT, {1, queries, 2, 64});
    program.buffer("state/k_cache", {1, 8, 2, 64});
    program.buffer("state/v_cache", {1, 8, 2, 64});
    program.call(
        "attended",
        "torch.ops.llama.custom_sdpa.default",
        {{"query", std::string("q")},
         {"key", std::string("state/k_cache")},
         {"value", std::string("state/v_cache")},
         {"start_pos", int64_t{0}}},
        fbs::ScalarType::FLOAT,
        {1, queries, 2, 64});
    program.end_method(name, "attended");
  }
  if (with_embedding) {
    program.input("input_ids", fbs::ScalarType::LONG, {1, 1});
    program.float_constant("embeddings", {2, 128});
    // An unused K binding and an absent V binding must not veto F16.
    program.buffer("state/k_cache", {1, 8, 2, 64});
    program.call(
        "rows",
        "torch.ops.aten.embedding.default",
        {{"weight", std::string("embeddings")},
         {"indices", std::string("input_ids")}},
        fbs::ScalarType::FLOAT,
        {1, 1, 128});
    program.end_method("token_embedding", "rows");
  }
  return program.finish_program();
}

bool gpu_runs_only_the_first_attention_asked_about() {
  return gpu_attention_asked++ == 0;
}

// Methods share their caches' storage, so where the GPU runs only one
// method's attention over F16 keys and values, both store the caches in F32,
// whichever compiles first.
TEST(GgmlEngineTest, MethodsSharingKvCachesStoreThemInOneType) {
  for (const auto& [first, second] :
       {std::pair{"forward", "text_decoder"},
        std::pair{"text_decoder", "forward"}}) {
    SCOPED_TRACE(first);
    gpu_attention_asked = 0;
    auto host = GgmlEngineHost::create(GgmlEngineOptions{
        .gpu_runs_f16_attention_for_testing =
            gpu_runs_only_the_first_attention_asked_about});
    auto context =
        make_context(*host, make_methods_sharing_kv_caches_program());
    auto compiled = context->compile(first);
    EXPECT_NO_THROW(context->compile(second));
    EXPECT_EQ(context->f16_kv_cache_bytes(), 0);
  }
  auto host = GgmlEngineHost::create(GgmlEngineOptions{
      .gpu_runs_f16_attention_for_testing = gpu_runs_attention});
  auto context = make_context(*host, make_methods_sharing_kv_caches_program());
  auto prefill = context->compile("forward");
  auto decode = context->compile("text_decoder");
  EXPECT_EQ(context->f16_kv_cache_bytes(), 2 * 8 * 2 * 64 * 2);
}

TEST(GgmlEngineTest, ThreeMethodsKeepOneInGraphF16KvCache) {
  constexpr size_t kWidth = 2 * 64;
  auto host = GgmlEngineHost::create(GgmlEngineOptions{
      .gpu_runs_f16_attention_for_testing = gpu_runs_attention});
  std::vector<float> weights(2 * kWidth, 0.5f);
  std::fill_n(weights.begin(), kWidth, -0.25f);
  auto context = make_float_constant_context(
      *host,
      make_methods_sharing_kv_caches_program(/*with_embedding=*/true),
      {{"embeddings", "2,128", weights}});
  auto embedding = context->compile("token_embedding");
  EXPECT_EQ(context->f16_kv_cache_bytes(), 0);
  auto forward = context->compile("forward");
  auto decoder = context->compile("text_decoder");
  EXPECT_EQ(context->f16_kv_cache_bytes(), 2 * 8 * kWidth * sizeof(uint16_t));

  const int64_t token = 1;
  embedding->set_input(0, &token, 1, ScalarType::Long);
  embedding->execute();
  std::vector<float> rows(kWidth);
  embedding->get_output(0, rows.data(), rows.size(), ScalarType::Float);
  EXPECT_EQ(rows, std::vector<float>(kWidth, 0.5f));
  const auto check_decode = [](EngineExecutable& executable,
                               const std::vector<float>& input) {
    executable.set_input(0, input.data(), input.size(), ScalarType::Float);
    executable.execute();
    std::vector<float> output(input.size());
    executable.get_output(0, output.data(), output.size(), ScalarType::Float);
    EXPECT_EQ(output, std::vector<float>(input.size(), 0.0f));
  };
  check_decode(*forward, std::vector<float>(4 * kWidth, 0.5f));
  check_decode(*decoder, rows);
}

// Attention over caches in shapes the SDPA lowerings refuse.
std::vector<std::vector<uint8_t>> refused_cache_attention_programs() {
  return {
      // Query batch 2 over batch-1 caches, which eager broadcasts.
      make_cache_attention_program(false, {2, 2, 1, 64}, {1, 2, 8, 64}),
      make_cache_attention_program(true, {2, 1, 2, 64}, {1, 8, 2, 64}),
      // 3 query heads over 2 key heads.
      make_cache_attention_program(true, {1, 1, 3, 64}, {1, 8, 2, 64}),
      // Head size 32 against 64.
      make_cache_attention_program(false, {1, 2, 1, 32}, {1, 2, 8, 64}),
      // No key heads.
      make_cache_attention_program(true, {1, 1, 2, 64}, {1, 8, 0, 64}),
  };
}

// Attention shapes the lowering refuses keep their caches F32 without asking
// the GPU, whose flash attention would assert on them, and fail to load.
TEST(GgmlEngineTest, KvCachesOfRefusedAttentionShapesKeepF32) {
  for (const auto& program : refused_cache_attention_programs()) {
    gpu_attention_asked = 0;
    auto host = GgmlEngineHost::create(GgmlEngineOptions{
        .gpu_runs_f16_attention_for_testing = gpu_runs_attention});
    EXPECT_THROW(
        make_context(*host, program)->compile("forward"), std::runtime_error);
    EXPECT_EQ(gpu_attention_asked, 0);
  }
}

#ifdef PTN_GGML_TEST_DEVICE_GPU
TEST(GgmlEngineGpuTest, KvGrowthPreservesBytesAndDecode) {
  kv_growth_preserves_bytes_and_decode({.device = GgmlDevice::Gpu});
}

// The two GPU KV modes a server offers: F16 on every layer, and Q4_1 blocks on
// the full-attention layers (full_attention_storage) with the windowed ones in
// F16. Flash attention reads the Q4_1 blocks as stored: a decode step converts
// no more K/V than over F16 storage, while attention without flash attention
// converts the blocks to F32 first.
TEST(GgmlEngineGpuTest, FullAttentionQ4_1StorageReachesFlashAttentionPacked) {
  constexpr int64_t kDim = 64;
  const std::vector<int> windows = {0, 4};
  kv::CacheGeometry geometry;
  for (const int window : windows) {
    geometry.layers.push_back(kv::LayerGeometry{
        .policy = window > 0
            ? kv::LayerPolicy{kv::LayerPolicy::Kind::Ring, window}
            : kv::LayerPolicy{},
        .n_kv_heads = static_cast<int>(kOffGraphKvHeads),
        .head_dim = static_cast<int>(kDim)});
  }
  const std::vector<kv::KVStorage> q4_1 =
      kv::full_attention_storage(geometry, kv::KVStorage::Q4_1);
  ASSERT_EQ(q4_1, (std::vector{kv::KVStorage::Q4_1, kv::KVStorage::FP32}));
  // The decode step's graph op counts and ggml's log, and the cache's K and V
  // types per layer. ggml's GPU flash attention takes its vector kernel, the
  // one the build compiles per K/V type pair, at multiples of 256 rows.
  const auto decode = [&](const std::vector<kv::KVStorage>& storage,
                          GgmlFlashAttention flash,
                          std::vector<ggml_type>& types) {
    InstalledCache cache = install_cache(
        256,
        256,
        ScalarType::Half,
        kDim,
        windows,
        1,
        kv::kind::kSingle,
        storage);
    GgmlEngineOptions options{.device = GgmlDevice::Gpu};
    options.print_graph_ops = true;
    options.flash_attention = flash;
    auto host = GgmlEngineHost::create(options);
    auto context = make_context(
        *host, make_layered_attention_program(1, 2, kDim), cache.options);
    auto executable = context->compile("forward");
    const std::vector<float> q(kOffGraphHeads * kDim, 0.25f);
    const std::vector<float> rows(kOffGraphKvHeads * kDim, 0.5f);
    const int64_t position = 0;
    executable->set_input(0, q.data(), q.size(), ScalarType::Float);
    executable->set_input(1, rows.data(), rows.size(), ScalarType::Float);
    executable->set_input(2, rows.data(), rows.size(), ScalarType::Float);
    executable->set_input(3, &position, 1, ScalarType::Long);
    ::testing::internal::CaptureStderr();
    executable->execute();
    const std::string ops = ::testing::internal::GetCapturedStderr();
    types.clear();
    for (const auto& layer : static_cast<GgmlSequenceCache&>(*cache.cache)
                                 .pool()
                                 .storage()
                                 ->layers) {
      types.push_back(layer.k->type);
      types.push_back(layer.v->type);
    }
    return ops;
  };
  const auto count = [](const std::string& ops, const std::string& op) {
    const size_t at = ops.find(" " + op + "=");
    return at == std::string::npos ? 0
                                   : std::stoi(ops.substr(at + op.size() + 2));
  };
  std::vector<ggml_type> types;
  const std::string f16 = decode({}, GgmlFlashAttention::On, types);
  EXPECT_EQ(types, std::vector<ggml_type>(4, GGML_TYPE_F16));
  const std::string packed = decode(q4_1, GgmlFlashAttention::On, types);
  EXPECT_EQ(
      types,
      (std::vector{
          GGML_TYPE_Q4_1, GGML_TYPE_Q4_1, GGML_TYPE_F16, GGML_TYPE_F16}));
  EXPECT_EQ(count(packed, "FLASH_ATTN_EXT"), 2) << packed;
  EXPECT_EQ(count(packed, "CPY"), count(f16, "CPY")) << packed << f16;
  EXPECT_EQ(packed.find("no FlashAttention vector kernel"), std::string::npos)
      << packed;
  const std::string unflashed = decode(q4_1, GgmlFlashAttention::Off, types);
  EXPECT_GE(count(unflashed, "CPY"), count(packed, "CPY") + 2) << unflashed;
}

TEST(GgmlEngineGpuTest, ArgmaxReturnsFirstMaximumOrNaNInWideRows) {
  constexpr int64_t kWidth = 1025;
  constexpr int64_t kRows = 9;
  constexpr float kInf = std::numeric_limits<float>::infinity();
  constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {kRows, kWidth});
  program.call(
      "y",
      "torch.ops.aten.argmax.default",
      {{"self", std::string("x")}, {"dim", int64_t{-1}}},
      fbs::ScalarType::LONG,
      {kRows});
  auto host =
      GgmlEngineHost::create(GgmlEngineOptions{.device = GgmlDevice::Gpu});
  auto context = make_context(*host, program.finish("y"));
  auto executable = context->compile("forward");

  std::vector<float> x(kRows * kWidth, -kInf);
  x[65] = x[1024] = kInf;
  x[kWidth] = kInf;
  x[kWidth + 63] = x[kWidth + 1024] = kNaN;
  x[2 * kWidth + 67] = std::numeric_limits<float>::lowest();
  x[3 * kWidth + 17] = -0.0f;
  x[3 * kWidth + 32] = 0.0f;
  x[5 * kWidth] = std::numeric_limits<float>::min();
  x[5 * kWidth + 1] = std::nextafter(x[5 * kWidth], kInf);
  constexpr float kTiny = std::numeric_limits<float>::denorm_min();
  x[6 * kWidth] = -2 * kTiny;
  x[6 * kWidth + 1] = -kTiny;
  x[7 * kWidth] = 0.0f;
  x[7 * kWidth + 1] = kTiny;
  x[8 * kWidth] = -kTiny;
  x[8 * kWidth + 1] = -0.0f;
  executable->set_input(0, x.data(), x.size(), ScalarType::Float);
  executable->execute();
  std::vector<int64_t> indices(kRows);
  executable->get_output(0, indices.data(), indices.size(), ScalarType::Long);
  EXPECT_EQ(indices, (std::vector<int64_t>{65, 63, 67, 17, 0, 1, 1, 1, 1}));
}

// CUDA and HIP store caches that only attention reads in F16 by default.
TEST(GgmlEngineGpuTest, AttentionOnlyKvCachesAreF16) {
  auto host =
      GgmlEngineHost::create(GgmlEngineOptions{.device = GgmlDevice::Gpu});
  auto context = make_context(
      *host, make_cache_attention_program(true, {1, 1, 2, 64}, {1, 8, 2, 64}));
  run_with_zero_inputs(*context);
  EXPECT_EQ(context->f16_kv_cache_bytes(), 2 * 8 * 2 * 64 * 2);
}

// On a GPU, flash attention reads packed Q4_1 blocks (ggml converts them to
// F16 itself unless a kernel for the pair is compiled in) and emulated rows
// cast to F16; both match the codec reference within F16 attention's error
// (measured about 2e-3) while the cache regrows around stored rows. Head 64:
// ggml-cuda has no flash-attention kernels for head 32.
TEST(GgmlEngineGpuTest, OffGraphQ4_1StorageMatchesTheCodecReference) {
  const GgmlEngineOptions gpu{.device = GgmlDevice::Gpu};
  for (const auto impl : {kv::KVQuantImpl::Auto, kv::KVQuantImpl::Emulated}) {
    for (const ScalarType kv_dtype : {ScalarType::Float, ScalarType::Half}) {
      for (const char* kind : {kv::kind::kSingle, kv::kind::kBatchedCell}) {
        SCOPED_TRACE(
            std::to_string(static_cast<int>(impl)) + ", " +
            std::to_string(static_cast<int>(kv_dtype)) + ", " + kind);
        EXPECT_LT(q4_1_cache_error(gpu, kv_dtype, impl, kind, 64), 5e-3f);
      }
    }
  }
}

// Attention shapes the lowering refuses fail to load with its error, rather
// than abort in the F16 KV cache probe.
TEST(GgmlEngineGpuTest, RefusedAttentionShapesFailToLoad) {
  auto host =
      GgmlEngineHost::create(GgmlEngineOptions{.device = GgmlDevice::Gpu});
  for (const auto& program : refused_cache_attention_programs()) {
    EXPECT_THROW(
        make_context(*host, program)->compile("forward"), std::runtime_error);
  }
}

// The device the report numbers 0 is the one a GPU host takes by default.
TEST(GgmlEngineGpuTest, BackendReportListsTheGpu) {
  const GgmlBackendReport report = ggml_backend_report("");
  const auto gpu = std::ranges::find(
      report.devices, GgmlDeviceType::Gpu, &GgmlDeviceInfo::type);
  ASSERT_NE(gpu, report.devices.end());
  EXPECT_EQ(gpu->gpu_index, 0);
  EXPECT_GT(gpu->memory_total, 0u);
  const std::string host_device =
      GgmlEngineHost::create(GgmlEngineOptions{.device = GgmlDevice::Gpu})
          ->device_name();
  EXPECT_NE(host_device.find("(" + gpu->name + ")"), std::string::npos)
      << host_device;
  EXPECT_NE(
      ggml_backend_report_json(report).find(R"("type":"gpu","gpu_index":0)"),
      std::string::npos);
}

// Each GPU's report id, and gpu:<gpu_index>, make a host on that GPU, on any
// mix of GPUs.
TEST(GgmlEngineGpuTest, EveryReportIdMakesAHostOnItsGpu) {
  const GgmlBackendReport report = ggml_backend_report("");
  for (const GgmlDeviceInfo& device : report.devices) {
    if (device.gpu_index < 0) {
      continue;
    }
    for (const std::string& name :
         {device.id, "gpu:" + std::to_string(device.gpu_index)}) {
      SCOPED_TRACE(name);
      GgmlEngineOptions options;
      set_ggml_device(options, name);
      const std::string host_device =
          GgmlEngineHost::create(options)->device_name();
      EXPECT_NE(host_device.find("(" + device.name + ")"), std::string::npos)
          << host_device;
    }
  }
}

// Exits 0 if, with a meta device grouping the first GPU registered beside it,
// the report lists what it listed before, and gpu:0 still makes a host on
// that GPU.
[[noreturn]] void report_beside_a_meta_device() {
  const GgmlBackendReport before = ggml_backend_report("");
  const auto gpu =
      std::ranges::find(before.devices, 0, &GgmlDeviceInfo::gpu_index);
  if (gpu == before.devices.end()) {
    std::exit(1);
  }
  ggml_backend_dev_t simple = ggml_backend_dev_get(0);
  for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
    if (gpu->name == ggml_backend_dev_name(ggml_backend_dev_get(i))) {
      simple = ggml_backend_dev_get(i);
    }
  }
  ggml_backend_device_register(
      ggml_backend_meta_device(&simple, 1, nullptr, nullptr));
  const GgmlBackendReport after = ggml_backend_report("");
  const auto ids = [](const GgmlBackendReport& report) {
    std::vector<std::string> out;
    out.reserve(report.devices.size());
    for (const GgmlDeviceInfo& device : report.devices) {
      out.push_back(device.id + " " + device.name);
    }
    return out;
  };
  GgmlEngineOptions options;
  set_ggml_device(options, "gpu:0");
  const std::string host_device =
      GgmlEngineHost::create(options)->device_name();
  std::exit(
      ids(after) == ids(before) &&
              host_device.find("(" + gpu->name + ")") != std::string::npos
          ? 0
          : 1);
}

// ggml's meta device has no backend registry, so naming its backend would
// abort; listing and GPU numbering skip it. The registration stays in a
// re-executed child.
TEST(GgmlEngineGpuTest, SkipsARegisteredMetaDevice) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  EXPECT_EXIT(report_beside_a_meta_device(), ::testing::ExitedWithCode(0), "");
}

// "0000:04:00.0", lowercase hex, optionally with "-v<n>" after it, as CUDA
// and HIP spell a PCI bus id.
bool is_pci_bus_id(std::string_view id) {
  constexpr std::string_view kShape = "xxxx:xx:xx.x";
  if (id.size() < kShape.size()) {
    return false;
  }
  for (size_t i = 0; i < kShape.size(); ++i) {
    const char c = id[i];
    const bool hex =
        std::isdigit(static_cast<unsigned char>(c)) || (c >= 'a' && c <= 'f');
    if (kShape[i] == 'x' ? !hex : c != kShape[i]) {
      return false;
    }
  }
  const std::string_view version = id.substr(kShape.size());
  return version.empty() ||
      (version.size() > 2 && version.starts_with("-v") &&
       std::ranges::all_of(version.substr(2), [](char c) {
         return std::isdigit(static_cast<unsigned char>(c)) != 0;
       }));
}

// A GPU's report id, or its backend's registry name in any case, makes a host
// on that GPU as gpu:0 does; another vendor's name and a missing index refuse.
// Runs where the GPUs are one backend's, the first of them discrete, as on CI.
TEST(GgmlEngineGpuTest, SelectsAGpuByItsBackendName) {
  const GgmlBackendReport report = ggml_backend_report("");
  std::vector<GgmlDeviceInfo> gpus;
  std::ranges::copy_if(
      report.devices,
      std::back_inserter(gpus),
      [](const GgmlDeviceInfo& device) { return device.gpu_index >= 0; });
  ASSERT_FALSE(gpus.empty());
  std::string ids;
  std::set<std::string> backends;
  for (const GgmlDeviceInfo& device : gpus) {
    ids += (ids.empty() ? "" : ", ") + device.id +
        (device.type == GgmlDeviceType::Gpu ? "" : " (integrated)");
    backends.insert(device.backend);
  }
  if (backends.size() != 1 || gpus[0].type != GgmlDeviceType::Gpu) {
    GTEST_SKIP() << "needs the GPUs of one backend with a discrete GPU first; "
                    "this host has "
                 << ids;
  }
  const GgmlDeviceInfo& gpu = gpus[0];
  const std::string lowered = ascii_lowercase(gpu.backend);
  EXPECT_EQ(gpu.id, lowered + ":0");
  // CUDA and HIP report the PCI bus id, lowercase, of every GPU, and no two
  // GPUs share one.
  std::set<std::string> device_ids;
  for (const GgmlDeviceInfo& device : gpus) {
    EXPECT_TRUE(is_pci_bus_id(device.device_id))
        << device.name << ": " << device.device_id;
    EXPECT_TRUE(device_ids.insert(device.device_id).second) << device.device_id;
  }
  for (const std::string& name :
       {gpu.id, gpu.backend + ":0", std::string("gpu:0")}) {
    SCOPED_TRACE(name);
    GgmlEngineOptions options;
    set_ggml_device(options, name);
    const std::string host_device =
        GgmlEngineHost::create(options)->device_name();
    EXPECT_NE(host_device.find("(" + gpu.name + ")"), std::string::npos)
        << host_device;
  }
  for (const std::string& name :
       {std::string(lowered == "cuda" ? "rocm:0" : "cuda:0"),
        lowered + ":1000"}) {
    SCOPED_TRACE(name);
    GgmlEngineOptions options;
    set_ggml_device(options, name);
    EXPECT_THROW(GgmlEngineHost::create(options), std::runtime_error);
  }
}

// CUDA and HIP flash attention support both shared and per-head masks.
TEST(GgmlEngineGpuTest, KvCachesOfMaskedAttentionAreF16) {
  for (const int64_t mask_heads : {1, 2}) {
    SCOPED_TRACE(mask_heads);
    auto host =
        GgmlEngineHost::create(GgmlEngineOptions{.device = GgmlDevice::Gpu});
    auto context = make_context(
        *host,
        make_cache_attention_program(
            false, {1, 2, 1, 64}, {1, 2, 8, 64}, {1, mask_heads, 1, 8}));
    run_with_zero_inputs(*context);
    EXPECT_EQ(context->f16_kv_cache_bytes(), 2 * 8 * 2 * 64 * 2);
  }
}

// A GPU context reuses another's identical packed weight in device storage.
TEST(GgmlEngineGpuTest, SharedConstantsReuseIdenticalStorage) {
  auto host = GgmlEngineHost::create(GgmlEngineOptions{
      .device = GgmlDevice::Gpu, .dequantize_weight_only_for_testing = false});
  const std::vector<uint8_t> program = make_linear_program();
  auto source = make_context(*host, program);
  auto source_linear = source->compile("forward");
  std::unique_ptr<EngineContext> context =
      host->create_context_sharing_constants(
          load_program(program),
          make_package(program),
          {},
          share_weight(
              source->export_constants({"weight"}), SharePolicy::kRequired));
  auto& sharing = dynamic_cast<GgmlEngineContext&>(*context);
  auto linear = sharing.compile("forward");
  EXPECT_EQ(sharing.materialized_constant_bytes(), 0);
  EXPECT_EQ(sharing.deduped_constant_bytes(), kQ4KBlockBytes);
  const std::vector<float> want = run_linear(*source_linear);
  source_linear.reset();
  source.reset();
  EXPECT_EQ(run_linear(*linear), want);
}

// A GPU context loads the constants of a mapped package into device memory:
// it binds none in place, however their bytes are aligned.
TEST(GgmlEngineGpuTest, MappedConstantsLoadOntoTheDevice) {
  const std::vector<uint8_t> program = make_embedding_program();
  const std::vector<float> table = iota_floats(20, 0.5f);
  auto host =
      GgmlEngineHost::create(GgmlEngineOptions{.device = GgmlDevice::Gpu});
  auto in_memory =
      make_float_constant_context(*host, program, {{"table", "5,4", table}});
  const std::vector<float> want = run_embedding(*in_memory->compile("forward"));
  const TempPath file{
      ::testing::TempDir() + "mapped_gpu_table_" + std::to_string(::getpid()) +
      ".ptn"};
  auto context = host->create_ggml_context(
      load_program(program),
      make_mapped_package(
          file.path,
          program,
          float_constants_header({{"table", "5,4", table}}),
          bytes_of(table),
          0));
  auto forward = context->compile("forward");
  EXPECT_EQ(context->in_place_constant_bytes(), 0);
  EXPECT_EQ(context->materialized_constant_bytes(), kTableBytes);
  EXPECT_EQ(run_embedding(*forward), want);
}

// A GPU executable refuses a CPU host's rows buffer (the engine contract
// passes rows between GPU executables).
TEST(GgmlEngineGpuTest, RowsBuffersPassRowsBetweenExecutables) {
  auto host =
      GgmlEngineHost::create(GgmlEngineOptions{.device = GgmlDevice::Gpu});
  auto context = make_context(*host, make_scale_program({1, 4, 8}, 2));
  auto executable = context->compile("forward");
  auto cpu_host = GgmlEngineHost::create();
  EXPECT_THROW(
      executable->write_output_rows(
          0, cpu_host->create_rows_buffer(ScalarType::Float, 8, 8), 0, 0),
      std::invalid_argument);
}

// DFlash blocks on the GPU attend their owner's context and whole block within
// a symmetric window, over both cell storage types. Flash attention reads K
// and V as F16 either way; without it, over F32 cells and with F32
// accumulation, the GPU matches the F32 reference.
TEST(GgmlEngineGpuTest, DFlashCellCacheAttendsContextAndBlocksNonCausally) {
  struct Setting {
    std::string name;
    ScalarType dtype;
    GgmlEngineOptions options;
    float tol;
  };
  const std::vector<Setting> settings = {
      {"flash F16", ScalarType::Half, {.device = GgmlDevice::Gpu}, 2e-2f},
      {"flash F32", ScalarType::Float, {.device = GgmlDevice::Gpu}, 2e-2f},
      {"no flash F32",
       ScalarType::Float,
       {.device = GgmlDevice::Gpu,
        .cuda_f32_accumulation_for_testing = true,
        .flash_attention = GgmlFlashAttention::Off},
       1e-4f},
  };
  for (const auto& [name, dtype, options, tol] : settings) {
    SCOPED_TRACE(name);
    InstalledCache cache = install_dflash_cache(4, 3, dtype);
    auto host = GgmlEngineHost::create(options);
    auto context = make_context(
        *host, make_dflash_attention_program(8, 16), cache.options);
    auto draft = context->compile("forward");
    const int32_t a = *cache.batch().seq_new();
    const int32_t b = *cache.batch().seq_new();
    DFlashReference reference(4, 3);
    for (int round = 0; round < 2; ++round) {
      SCOPED_TRACE(round);
      EXPECT_LT(
          reference.step(*draft, cache.batch(), {{b, 9}, {a, 7}}, round), tol);
      for (const int32_t seq : {a, b}) {
        const int kept = cache.batch().pos(seq) - 4;
        ASSERT_TRUE(cache.batch().rewind(seq, kept));
        reference.rewind(seq, kept);
      }
    }
  }
}
#endif

// Engine tests of testing options; the GPU targets run them on a GPU.
#ifdef PTN_GGML_TEST_DEVICE_GPU
constexpr GgmlDevice kOptionTestDevice = GgmlDevice::Gpu;
#else
constexpr GgmlDevice kOptionTestDevice = GgmlDevice::Cpu;
#endif

// One decode step of custom_sdpa over [1, cache_len, kv_heads, head] F32 key
// and value caches that update_cache writes at position 2, for a query of
// q_heads heads; with `masked`, an explicit [1, cache_len] mask input lets it
// attend the first 3 keys. With `read_cache`, the output is the key cache
// times 1 instead, a read outside attention.
struct CachedAttention {
  bool read_cache = false;
  int64_t head = 64;
  int64_t q_heads = 2;
  int64_t kv_heads = 2;
  int64_t cache_len = 8;
  bool masked = false;
};

std::vector<uint8_t> make_cached_attention_program(const CachedAttention& a) {
  TestProgram program;
  program.input("q", fbs::ScalarType::FLOAT, {1, 1, a.q_heads, a.head});
  program.input("k", fbs::ScalarType::FLOAT, {1, 1, a.kv_heads, a.head});
  program.input("v", fbs::ScalarType::FLOAT, {1, 1, a.kv_heads, a.head});
  if (a.masked) {
    program.input("mask", fbs::ScalarType::FLOAT, {1, a.cache_len});
  }
  program.buffer("k_cache", {1, a.cache_len, a.kv_heads, a.head});
  program.buffer("v_cache", {1, a.cache_len, a.kv_heads, a.head});
  for (const char* name : {"k", "v"}) {
    const std::string cache = std::string(name) + "_cache";
    program.call(
        std::string(name) + "_written",
        "torch.ops.llama.update_cache.default",
        {{"value", std::string(name)},
         {"cache", cache},
         {"start_pos", int64_t{2}}},
        fbs::ScalarType::FLOAT,
        {1, 1, a.kv_heads, a.head});
  }
  std::vector<std::pair<std::string, TestArg>> attention = {
      {"query", std::string("q")},
      {"key", std::string("k_cache")},
      {"value", std::string("v_cache")},
      {"start_pos", int64_t{2}}};
  if (a.masked) {
    attention.push_back({"attn_mask", std::string("mask")});
  }
  program.call(
      "attended",
      "torch.ops.llama.custom_sdpa.default",
      attention,
      fbs::ScalarType::FLOAT,
      {1, 1, a.q_heads, a.head});
  if (a.read_cache) {
    program.call(
        "read",
        "torch.ops.aten.mul.Tensor",
        {{"self", std::string("k_cache")}, {"other", 1.0}},
        fbs::ScalarType::FLOAT,
        {1, a.cache_len, a.kv_heads, a.head});
    return program.finish("read");
  }
  return program.finish("attended");
}

std::vector<float> run_cached_attention(
    GgmlEngineContext& context,
    const CachedAttention& a) {
  auto executable = context.compile("forward");
  std::vector<float> q(a.q_heads * a.head), k(a.kv_heads * a.head),
      v(a.kv_heads * a.head);
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = static_cast<float>(i % 5) / 3;
  }
  for (size_t i = 0; i < k.size(); ++i) {
    k[i] = static_cast<float>(i % 7) / 9;
    v[i] = static_cast<float>(i % 3) / 7 - 0.1f;
  }
  executable->set_input(0, q.data(), q.size(), ScalarType::Float);
  executable->set_input(1, k.data(), k.size(), ScalarType::Float);
  executable->set_input(2, v.data(), v.size(), ScalarType::Float);
  if (a.masked) {
    std::vector<float> mask(
        a.cache_len, -std::numeric_limits<float>::infinity());
    std::fill(mask.begin(), mask.begin() + 3, 0.0f);
    executable->set_input(3, mask.data(), mask.size(), ScalarType::Float);
  }
  executable->execute();
  const size_t output_size = a.read_cache
      ? static_cast<size_t>(a.cache_len * a.kv_heads * a.head)
      : static_cast<size_t>(a.q_heads * a.head);
  std::vector<float> output(output_size);
  executable->get_output(0, output.data(), output.size(), ScalarType::Float);
  return output;
}

// On CUDA and HIP, F32 caches that only update_cache writes and only attention
// reads are stored in F16, with results equal to F32 storage, which
// f32_gpu_kv_cache_for_testing keeps. The CPU keeps F32.
TEST(GgmlEngineOptionTest, AttentionOnlyKvCachesAreF16OnGpus) {
  constexpr size_t kCacheF16Bytes = 8 * 2 * 64 * 2;
  const size_t f16_bytes =
      kOptionTestDevice == GgmlDevice::Gpu ? 2 * kCacheF16Bytes : 0;
  std::vector<std::vector<float>> outputs;
  for (const bool f32 : {false, true}) {
    auto host = GgmlEngineHost::create(GgmlEngineOptions{
        .device = kOptionTestDevice, .f32_gpu_kv_cache_for_testing = f32});
    auto context = make_context(*host, make_cached_attention_program({}));
    outputs.push_back(run_cached_attention(*context, {}));
    EXPECT_EQ(context->f16_kv_cache_bytes(), f32 ? 0 : f16_bytes);
  }
  EXPECT_EQ(outputs[0], outputs[1]);
}

// Caches of a head size ggml-cuda's flash attention lacks, which ggml runs on
// the CPU, keep F32.
TEST(GgmlEngineOptionTest, KvCachesOfCpuAttentionKeepF32) {
  auto host =
      GgmlEngineHost::create(GgmlEngineOptions{.device = kOptionTestDevice});
  const CachedAttention attention{.head = 8};
  auto context = make_context(*host, make_cached_attention_program(attention));
  run_cached_attention(*context, attention);
  EXPECT_EQ(context->f16_kv_cache_bytes(), 0);
}

// A cache read outside attention keeps F32, whose values that read sees; the
// value cache, which only attention reads, is still F16 on a GPU.
TEST(GgmlEngineOptionTest, KvCacheReadOutsideAttentionKeepsF32) {
  auto host =
      GgmlEngineHost::create(GgmlEngineOptions{.device = kOptionTestDevice});
  const CachedAttention attention{.read_cache = true};
  auto context = make_context(*host, make_cached_attention_program(attention));
  const std::vector<float> cache = run_cached_attention(*context, attention);
  EXPECT_EQ(
      context->f16_kv_cache_bytes(),
      kOptionTestDevice == GgmlDevice::Gpu ? 8 * 2 * 64 * 2 : 0);
  // Row 2 holds k, whose values i % 7 / 9 F16 would round.
  EXPECT_EQ(cache[2 * 128 + 1], 1.0f / 9);
}

// ggml-cuda runs head size 512 only with a mask, a grouped query and a key
// count divisible by 256; a cache that a masked attention of that kind reads
// is F16 on a GPU, with results equal to F32 storage.
TEST(GgmlEngineOptionTest, MaskedHead512GroupedKvCachesAreF16OnGpus) {
  const CachedAttention attention{
      .head = 512,
      .q_heads = 2,
      .kv_heads = 1,
      .cache_len = 256,
      .masked = true};
  constexpr size_t kCacheF16Bytes = 256 * 1 * 512 * 2;
  std::vector<std::vector<float>> outputs;
  for (const bool f32 : {false, true}) {
    auto host = GgmlEngineHost::create(GgmlEngineOptions{
        .device = kOptionTestDevice, .f32_gpu_kv_cache_for_testing = f32});
    auto context =
        make_context(*host, make_cached_attention_program(attention));
    outputs.push_back(run_cached_attention(*context, attention));
    EXPECT_EQ(
        context->f16_kv_cache_bytes(),
        kOptionTestDevice == GgmlDevice::Gpu && !f32 ? 2 * kCacheF16Bytes : 0);
  }
  EXPECT_EQ(outputs[0], outputs[1]);
  // Keys 0 and 1 are the caches' zeros and key 2 is k: each head's output is
  // v weighted by key 2's softmax share.
  for (int64_t h = 0; h < attention.q_heads; ++h) {
    double score = 0;
    for (int64_t d = 0; d < attention.head; ++d) {
      score += static_cast<double>((h * attention.head + d) % 5) / 3 *
          (static_cast<double>(d % 7) / 9);
    }
    const double share = 1 / (1 + 2 * std::exp(-score / std::sqrt(512.0)));
    for (int64_t d = 0; d < attention.head; ++d) {
      const double v = static_cast<double>(d % 3) / 7 - 0.1;
      EXPECT_NEAR(outputs[0][h * attention.head + d], share * v, 1e-3);
    }
  }
}

} // namespace
} // namespace ptn
