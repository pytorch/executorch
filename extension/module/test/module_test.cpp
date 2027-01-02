/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/module/module.h>

#include <array>
#include <cstring>
#include <thread>
#include <variant>

#include <gtest/gtest.h>

#include <executorch/extension/data_loader/file_data_loader.h>
#include <executorch/extension/tensor/tensor.h>
#include <executorch/extension/testing_util/temp_file.h>
#include <executorch/runtime/backend/backend_options_map.h>
#include <executorch/runtime/backend/options.h>
#include <executorch/runtime/core/exec_aten/testing_util/tensor_util.h>

#ifdef __linux__
#include <dirent.h>
#include <unistd.h>

#include <climits>
#endif

using namespace ::executorch::extension;
using namespace ::executorch::extension::testing;
using namespace ::executorch::runtime;

// GCC defines __SANITIZE_*__ but has __has_feature only from version 14.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || \
    defined(__SANITIZE_HWADDRESS__)
#define MODULE_TEST_SANITIZED
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(memory_sanitizer) || __has_feature(leak_sanitizer) ||    \
    __has_feature(hwaddress_sanitizer)
#define MODULE_TEST_SANITIZED
#endif
#endif

// The scalar operator new below makes a chosen call throw, but not everywhere:
// - Some toolchains compile with -D_GLIBCXX_RESTRICT_EXCEPTIONS against a
//   libstdc++ patched to then declare std::allocator allocation noexcept.
//   There, a bad_alloc from it would call std::terminate.
// - The address, thread, memory, leak and hwaddress sanitizer runtimes define
//   these operators themselves. With Clang's static runtimes a second
//   definition does not link, so those builds do not use it.
// - The MSVC standard library allocates in the move constructor of
//   unordered_map, which the noexcept move of MergedDataMap runs, so a
//   bad_alloc there calls std::terminate.
#if ET_HAS_EXCEPTIONS && !defined(_GLIBCXX_RESTRICT_EXCEPTIONS) && \
    !defined(MODULE_TEST_SANITIZED) && !defined(_MSC_VER)
#define MODULE_TEST_FAILS_ALLOCATIONS
#endif

#ifdef MODULE_TEST_FAILS_ALLOCATIONS
namespace {
// When not negative, how many allocations succeed before one throws.
thread_local int allocations_before_failure = -1;
} // namespace

void* operator new(std::size_t size) {
  if (allocations_before_failure >= 0 && allocations_before_failure-- == 0) {
    throw std::bad_alloc();
  }
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
    return pointer;
  }
  throw std::bad_alloc();
}

void operator delete(void* pointer) noexcept {
  std::free(pointer);
}

void operator delete(void* pointer, std::size_t) noexcept {
  std::free(pointer);
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  try {
    return ::operator new(size);
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
}

void operator delete(void* pointer, const std::nothrow_t&) noexcept {
  std::free(pointer);
}

namespace {
// Fails each scalar operator new call of the first load() in turn, then checks
// that loading again works.
template <typename MakeModule>
void expect_load_survives_failed_allocations(MakeModule make_module) {
  for (int allocation = 0;; ++allocation) {
    auto module = make_module();
    allocations_before_failure = allocation;
    try {
      (void)module->load();
    } catch (const std::bad_alloc&) {
    }
    const bool failed = allocations_before_failure < 0;
    allocations_before_failure = -1;
    EXPECT_EQ(module->load(), Error::Ok) << "allocation " << allocation;
    EXPECT_EQ(module->load_method("forward"), Error::Ok)
        << "allocation " << allocation;
    if (!failed) {
      break;
    }
  }
}
} // namespace
#endif

class ModuleTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    model_path_ = std::getenv("ET_MODULE_ADD_PATH");
    add_mul_path_ = std::getenv("ET_MODULE_ADD_MUL_PROGRAM_PATH");
    add_mul_data_path_ = std::getenv("ET_MODULE_ADD_MUL_DATA_PATH");
    linear_path_ = std::getenv("ET_MODULE_LINEAR_PROGRAM_PATH");
    linear_data_path_ = std::getenv("ET_MODULE_LINEAR_DATA_PATH");
    shared_state_path_ = std::getenv("ET_MODULE_SHARED_STATE");
    add_with_device_path_ = std::getenv("ET_MODULE_ADD_WITH_DEVICE_PATH");
  }

  static inline std::string model_path_;
  static inline std::string add_mul_path_;
  static inline std::string add_mul_data_path_;
  static inline std::string linear_path_;
  static inline std::string linear_data_path_;
  static inline std::string shared_state_path_;
  static inline std::string add_with_device_path_;
};

TEST_F(ModuleTest, TestLoad) {
  Module module(model_path_);

  EXPECT_FALSE(module.is_loaded());
  const auto error = module.load();
  EXPECT_EQ(error, Error::Ok);
  EXPECT_TRUE(module.is_loaded());
}

TEST_F(ModuleTest, TestLoadMmapUseMadvise) {
  Module module(model_path_, Module::LoadMode::MmapUseMadvise);

  EXPECT_FALSE(module.is_loaded());
  const auto error = module.load();
  EXPECT_EQ(error, Error::Ok);
  EXPECT_TRUE(module.is_loaded());

  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  const auto result = module.execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);

  const auto expected = make_tensor_ptr({2, 2}, {2.f, 4.f, 6.f, 8.f});
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestLoadNonExistent) {
  Module module("/path/to/nonexistent/file.pte");
  const auto error = module.load();

  EXPECT_NE(error, Error::Ok);
  EXPECT_FALSE(module.is_loaded());
}

TEST_F(ModuleTest, TestLoadCorruptedFile) {
  Module module("/dev/null");
  const auto error = module.load();

  EXPECT_NE(error, Error::Ok);
  EXPECT_FALSE(module.is_loaded());
}

TEST_F(ModuleTest, TestMethodNames) {
  Module module(model_path_);

  const auto method_names = module.method_names();
  EXPECT_EQ(method_names.error(), Error::Ok);
  EXPECT_EQ(method_names.get(), std::unordered_set<std::string>{"forward"});
}

TEST_F(ModuleTest, TestNumMethods) {
  Module module(model_path_);

  const auto num_methods = module.num_methods();
  EXPECT_EQ(num_methods.error(), Error::Ok);
  EXPECT_EQ(num_methods.get(), 1);
}

TEST_F(ModuleTest, TestNonExistentMethodNames) {
  Module module("/path/to/nonexistent/file.pte");

  const auto method_names = module.method_names();
  EXPECT_NE(method_names.error(), Error::Ok);
}

TEST_F(ModuleTest, TestLoadMethod) {
  Module module(model_path_);

  EXPECT_FALSE(module.is_method_loaded("forward"));
  const auto error = module.load_method("forward");
  EXPECT_EQ(error, Error::Ok);
  EXPECT_TRUE(module.is_method_loaded("forward"));
  EXPECT_TRUE(module.is_loaded());
}

TEST_F(ModuleTest, TestUnloadMethod) {
  Module module(model_path_);

  EXPECT_FALSE(module.is_method_loaded("forward"));
  const auto errorLoad = module.load_method("forward");
  EXPECT_EQ(errorLoad, Error::Ok);
  EXPECT_TRUE(module.is_method_loaded("forward"));
  // Unload method
  EXPECT_TRUE(module.unload_method("forward"));
  EXPECT_FALSE(module.is_method_loaded("forward"));
  // Try unload method again
  EXPECT_FALSE(module.unload_method("forward"));
  // Load method again
  const auto errorReload = module.load_method("forward");
  EXPECT_EQ(errorReload, Error::Ok);
  EXPECT_TRUE(module.is_method_loaded("forward"));
  EXPECT_TRUE(module.is_loaded());
}

TEST_F(ModuleTest, TestLoadNonExistentMethod) {
  Module module(model_path_);

  const auto error = module.load_method("backward");
  EXPECT_NE(error, Error::Ok);
  EXPECT_FALSE(module.is_method_loaded("backward"));
  EXPECT_TRUE(module.is_loaded());
}

TEST_F(ModuleTest, TestMethodMeta) {
  Module module(model_path_);

  const auto meta = module.method_meta("forward");
  EXPECT_EQ(meta.error(), Error::Ok);
  EXPECT_STREQ(meta->name(), "forward");
  // tensor, tensor, alpha
  EXPECT_EQ(meta->num_inputs(), 3);
  EXPECT_EQ(*(meta->input_tag(0)), Tag::Tensor);
  EXPECT_EQ(meta->num_outputs(), 1);
  EXPECT_EQ(*(meta->output_tag(0)), Tag::Tensor);

  const auto input_meta = meta->input_tensor_meta(0);
  EXPECT_EQ(input_meta.error(), Error::Ok);
  EXPECT_EQ(input_meta->scalar_type(), executorch::aten::ScalarType::Float);
  EXPECT_EQ(input_meta->sizes().size(), 2);
  EXPECT_EQ(input_meta->sizes()[0], 2);

  const auto input_meta1 = meta->input_tensor_meta(1);
  EXPECT_EQ(input_meta1.error(), Error::Ok);
  EXPECT_EQ(input_meta1->scalar_type(), executorch::aten::ScalarType::Float);
  EXPECT_EQ(input_meta1->sizes().size(), 2);
  EXPECT_EQ(input_meta1->sizes()[0], 2);

  const auto output_meta = meta->output_tensor_meta(0);
  EXPECT_EQ(output_meta.error(), Error::Ok);
  EXPECT_EQ(output_meta->scalar_type(), executorch::aten::ScalarType::Float);
  EXPECT_EQ(output_meta->sizes().size(), 2);
  EXPECT_EQ(output_meta->sizes()[0], 2);
}

TEST_F(ModuleTest, TestNonExistentMethodMeta) {
  Module module("/path/to/nonexistent/file.pte");

  const auto meta = module.method_meta("forward");
  EXPECT_NE(meta.error(), Error::Ok);
}

TEST_F(ModuleTest, TestExecute) {
  Module module(model_path_);
  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  const auto result = module.execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);

  EXPECT_TRUE(module.is_loaded());
  EXPECT_TRUE(module.is_method_loaded("forward"));

  const auto expected = make_tensor_ptr({2, 2}, {2.f, 4.f, 6.f, 8.f});
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestExecutePreload) {
  Module module(model_path_);

  const auto error = module.load();
  EXPECT_EQ(error, Error::Ok);

  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  const auto result = module.execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);

  const auto expected = make_tensor_ptr({2, 2}, {2.f, 4.f, 6.f, 8.f});
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestExecutePreload_method) {
  Module module(model_path_);

  const auto error = module.load_method("forward");
  EXPECT_EQ(error, Error::Ok);

  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  const auto result = module.execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);

  const auto expected = make_tensor_ptr({2, 2}, {2.f, 4.f, 6.f, 8.f});
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestExecutePreloadProgramAndMethod) {
  Module module(model_path_);

  const auto load_error = module.load();
  EXPECT_EQ(load_error, Error::Ok);

  const auto load_method_error = module.load_method("forward");
  EXPECT_EQ(load_method_error, Error::Ok);

  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  const auto result = module.execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);

  const auto expected = make_tensor_ptr({2, 2}, {2.f, 4.f, 6.f, 8.f});
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestExecuteOnNonExistent) {
  Module module("/path/to/nonexistent/file.pte");

  const auto result = module.execute("forward");

  EXPECT_NE(result.error(), Error::Ok);
}

TEST_F(ModuleTest, TestExecuteOnCurrupted) {
  Module module("/dev/null");

  const auto result = module.execute("forward");

  EXPECT_NE(result.error(), Error::Ok);
}

TEST_F(ModuleTest, TestExecuteWithTooManyInputs) {
  Module module(model_path_);

  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  const auto result = module.execute("forward", {tensor, tensor, 1.0, 1.0});

  EXPECT_NE(result.error(), Error::Ok);
}

TEST_F(ModuleTest, TestGet) {
  Module module(model_path_);

  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  const auto result = module.get("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);
  const auto expected = make_tensor_ptr({2, 2}, {2.f, 4.f, 6.f, 8.f});
  EXPECT_TENSOR_CLOSE(result->toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestForward) {
  auto module = std::make_unique<Module>(model_path_);
  auto tensor = make_tensor_ptr({2, 2}, {21.f, 22.f, 23.f, 24.f});

  const auto result = module->forward({tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);

  const auto expected = make_tensor_ptr({2, 2}, {42.f, 44.f, 46.f, 48.f});
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), *expected.get());

  auto tensor2 = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 5.f});
  const auto result2 = module->forward({tensor2, tensor2, 1.0});
  EXPECT_EQ(result2.error(), Error::Ok);

  const auto expected2 = make_tensor_ptr({2, 2}, {4.f, 6.f, 8.f, 10.f});
  EXPECT_TENSOR_CLOSE(result2->at(0).toTensor(), *expected2.get());
}

TEST_F(ModuleTest, TestForwardRefusesTensorFromMistypedPointer) {
  Module module(model_path_);

  // A byte buffer used to become a Float tensor, so the runtime's own dtype
  // check agreed with the claim and the method ran on reinterpreted bytes,
  // returning a plausible wrong number with no error anywhere.
  std::vector<uint8_t> bytes(4, 1);
  auto mistyped = make_tensor_ptr({2, 2}, bytes.data());
  EXPECT_EQ(mistyped->scalar_type(), executorch::aten::ScalarType::Byte);

  const auto result = module.forward({mistyped, mistyped, 1.0});
  EXPECT_NE(result.error(), Error::Ok);

  // A correctly typed call still runs and still gives the right answer.
  auto correct = make_tensor_ptr({2, 2}, {1.f, 1.f, 1.f, 1.f});
  const auto ok = module.forward({correct, correct, 1.0});
  EXPECT_EQ(ok.error(), Error::Ok);

  const auto expected = make_tensor_ptr({2, 2}, {2.f, 2.f, 2.f, 2.f});
  EXPECT_TENSOR_CLOSE(ok->at(0).toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestForwardWithInvalidInputs) {
  Module module(model_path_);

  const auto result = module.forward(EValue());

  EXPECT_NE(result.error(), Error::Ok);
}

TEST_F(ModuleTest, TestProgramSharingBetweenModules) {
  Module module1(model_path_);
  EXPECT_FALSE(module1.is_loaded());

  auto load_error = module1.load();
  EXPECT_EQ(load_error, Error::Ok);
  EXPECT_TRUE(module1.is_loaded());

  Module module2(module1.program());
  EXPECT_TRUE(module2.is_loaded());

  auto method_names1 = module1.method_names();
  EXPECT_EQ(method_names1.error(), Error::Ok);

  auto method_names2 = module2.method_names();
  EXPECT_EQ(method_names2.error(), Error::Ok);
  EXPECT_EQ(method_names1.get(), method_names2.get());

  auto load_method_error = module1.load_method("forward");
  EXPECT_EQ(load_method_error, Error::Ok);
  EXPECT_TRUE(module1.is_method_loaded("forward"));
  EXPECT_FALSE(module2.is_method_loaded("forward"));

  auto load_method_error2 = module2.load_method("forward");
  EXPECT_EQ(load_method_error2, Error::Ok);
  EXPECT_TRUE(module2.is_method_loaded("forward"));
}

TEST_F(ModuleTest, TestProgramSharingAndDataLoaderManagement) {
  auto loader = FileDataLoader::from(model_path_.c_str());
  EXPECT_EQ(loader.error(), Error::Ok);
  auto data_loader = std::make_unique<FileDataLoader>(std::move(loader.get()));

  auto module1 = std::make_unique<Module>(std::move(data_loader));

  auto load_error = module1->load();
  EXPECT_EQ(load_error, Error::Ok);
  EXPECT_TRUE(module1->is_loaded());

  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  const auto result1 = module1->execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result1.error(), Error::Ok);

  auto module2 = std::make_unique<Module>(module1->program());

  const auto result2 = module2->execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result2.error(), Error::Ok);

  module1 = std::make_unique<Module>("/path/to/nonexistent/file.pte");
  EXPECT_FALSE(module1->is_loaded());

  const auto result3 = module2->execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result3.error(), Error::Ok);
}

TEST_F(ModuleTest, TestProgramPersistenceAndReuseAfterModuleDestruction) {
  std::shared_ptr<Program> shared_program;

  {
    auto loader = FileDataLoader::from(model_path_.c_str());
    EXPECT_EQ(loader.error(), Error::Ok);
    auto data_loader =
        std::make_unique<FileDataLoader>(std::move(loader.get()));
    auto* data_loader_ptr = data_loader.get();

    Module module(std::move(data_loader));

    auto load_error = module.load();
    EXPECT_EQ(load_error, Error::Ok);
    EXPECT_TRUE(module.is_loaded());

    shared_program = module.program();
    EXPECT_NE(shared_program, nullptr);

    EXPECT_NE(data_loader_ptr, nullptr);
  }

  EXPECT_NE(shared_program, nullptr);

  Module module(shared_program);

  EXPECT_EQ(module.program(), shared_program);

  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  const auto result = module.execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);

  const auto expected = make_tensor_ptr({2, 2}, {2.f, 4.f, 6.f, 8.f});
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), *expected.get());
}

namespace {
class TrackedLoader final : public DataLoader {
 public:
  TrackedLoader(
      std::unique_ptr<DataLoader> loader,
      bool& destroyed,
      bool& freed_after_destroyed)
      : loader_(std::move(loader)),
        destroyed_(destroyed),
        freed_after_destroyed_(freed_after_destroyed) {}
  ~TrackedLoader() override {
    destroyed_ = true;
  }
  Result<FreeableBuffer> load(
      size_t offset,
      size_t size,
      const SegmentInfo& segment_info) const override {
    auto buffer = loader_->load(offset, size, segment_info);
    if (!buffer.ok()) {
      return buffer.error();
    }
    // A loader may free its buffers through its own state, so the program
    // must free them before the loader is deleted.
    auto* held =
        new Held{std::move(*buffer), destroyed_, freed_after_destroyed_};
    return FreeableBuffer(
        held->buffer.data(),
        held->buffer.size(),
        [](void* context, void*, size_t) {
          auto* held = static_cast<Held*>(context);
          if (held->destroyed) {
            held->freed_after_destroyed = true;
          }
          delete held;
        },
        held);
  }
  Result<size_t> size() const override {
    return loader_->size();
  }

 private:
  struct Held {
    FreeableBuffer buffer;
    const bool& destroyed;
    bool& freed_after_destroyed;
  };
  std::unique_ptr<DataLoader> loader_;
  bool& destroyed_;
  bool& freed_after_destroyed_;
};
} // namespace

TEST_F(ModuleTest, TestProgramKeepsItsLoaderAlive) {
  auto file = FileDataLoader::from(model_path_.c_str());
  ASSERT_EQ(file.error(), Error::Ok);
  bool destroyed = false;
  bool freed_after_destroyed = false;
  std::shared_ptr<Program> program;
  {
    Module owner(std::make_unique<TrackedLoader>(
        std::make_unique<FileDataLoader>(std::move(*file)),
        destroyed,
        freed_after_destroyed));
    ASSERT_EQ(owner.load(), Error::Ok);
    program = owner.program();
  }
  // Programs load delegate and data segments through the loader on demand.
  EXPECT_FALSE(destroyed);
  // A weak pointer keeps the control block, but not the program or its loader.
  std::weak_ptr<Program> weak_program = program;
  program.reset();
  EXPECT_TRUE(weak_program.expired());
  EXPECT_TRUE(destroyed);
  EXPECT_FALSE(freed_after_destroyed);
}

TEST_F(ModuleTest, TestLoadRetriesAfterAFailedAllocation) {
#ifdef MODULE_TEST_FAILS_ALLOCATIONS
  expect_load_survives_failed_allocations([&] {
    auto file = FileDataLoader::from(model_path_.c_str());
    EXPECT_EQ(file.error(), Error::Ok);
    return std::make_unique<Module>(
        std::make_unique<FileDataLoader>(std::move(*file)));
  });
  expect_load_survives_failed_allocations(
      [&] { return std::make_unique<Module>(model_path_); });
  expect_load_survives_failed_allocations([&] {
    return std::make_unique<Module>(add_mul_path_, add_mul_data_path_);
  });
  expect_load_survives_failed_allocations([&] {
    return std::make_unique<Module>(
        add_mul_path_,
        std::vector<std::string>{add_mul_data_path_, linear_data_path_});
  });
#else
  GTEST_SKIP() << "Allocations cannot be failed in this build";
#endif
}

namespace {
class LateModule final : public Module {
 public:
  using Module::Module;
  bool is_loaded() const override {
    return false;
  }
};
} // namespace

TEST_F(ModuleTest, TestLoadAgainWhenASubclassIsNotReady) {
  auto file = FileDataLoader::from(model_path_.c_str());
  ASSERT_EQ(file.error(), Error::Ok);
  LateModule module(std::make_unique<FileDataLoader>(std::move(*file)));
  ASSERT_EQ(module.load(), Error::Ok);
  EXPECT_EQ(module.load(), Error::Ok);
}

TEST_F(ModuleTest, TestConcurrentExecutionWithSharedProgram) {
  std::shared_ptr<Program> program;
  {
    Module module(model_path_);
    EXPECT_FALSE(module.is_loaded());

    auto load_error = module.load();
    EXPECT_EQ(load_error, Error::Ok);
    EXPECT_TRUE(module.is_loaded());

    program = module.program();
  }
  EXPECT_TRUE(program != nullptr);

  auto thread = [](std::shared_ptr<Program> program,
                   const std::array<float, 4>& input) {
    Module module(program);
    auto tensor = from_blob((void*)input.data(), {2, 2});

    const auto result = module.forward({tensor, tensor, 1.0});
    EXPECT_EQ(result.error(), Error::Ok);

    const auto data = result->at(0).toTensor().const_data_ptr<float>();
    EXPECT_NEAR(data[0], (input[0] * 2), 1e-5);
  };

  std::thread t1(thread, program, std::array<float, 4>{1, 2, 3, 4});
  std::thread t2(thread, program, std::array<float, 4>{2, 3, 4, 5});
  std::thread t3(thread, program, std::array<float, 4>{3, 4, 5, 6});
  std::thread t4(thread, program, std::array<float, 4>{4, 5, 6, 7});
  std::thread t5(thread, program, std::array<float, 4>{5, 6, 7, 8});

  t1.join();
  t2.join();
  t3.join();
  t4.join();
  t5.join();
}

TEST_F(ModuleTest, TestSetInputsBeforeExecute) {
  Module module(model_path_);

  auto tensor1 = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});
  auto tensor2 = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 5.f});

  EXPECT_EQ(module.set_inputs({tensor1, tensor2, 1.0}), Error::Ok);

  const auto result = module.forward();
  EXPECT_EQ(result.error(), Error::Ok);

  const auto expected = make_tensor_ptr({2, 2}, {3.f, 5.f, 7.f, 9.f});
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestSetInputCombinedWithExecute) {
  Module module(model_path_);

  auto tensor1 = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});
  auto tensor2 = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 5.f});

  EXPECT_EQ(module.set_input(tensor2, 1), Error::Ok);
  EXPECT_EQ(module.set_input(1.0, 2), Error::Ok); // alpha

  const auto result = module.forward(tensor1);
  EXPECT_EQ(result.error(), Error::Ok);

  const auto expected = make_tensor_ptr({2, 2}, {3.f, 5.f, 7.f, 9.f});
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestPartiallySetInputs) {
  Module module(model_path_);

  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  EXPECT_EQ(module.set_input(tensor, 0), Error::Ok);

  const auto result = module.forward();
  EXPECT_NE(result.error(), Error::Ok);
}

TEST_F(ModuleTest, TestUnsetInputs) {
  Module module(model_path_);

  const auto result = module.forward();
  EXPECT_NE(result.error(), Error::Ok);
}

TEST_F(ModuleTest, TestSetOutputInvalidIndex) {
  Module module(model_path_);

  auto output_tensor = empty({1});

  EXPECT_NE(module.set_output(output_tensor, 1), Error::Ok);
}

TEST_F(ModuleTest, TestSetOutputInvalidType) {
  Module module(model_path_);

  EXPECT_NE(module.set_output(EValue()), Error::Ok);
}

TEST_F(ModuleTest, TestSetOutputsCountMismatch) {
  Module module(model_path_);

  EXPECT_NE(module.set_outputs(std::vector<EValue>{}), Error::Ok);
}

TEST_F(ModuleTest, TestSetOutputsInvalidType) {
  Module module(model_path_);

  EXPECT_NE(module.set_outputs({EValue()}), Error::Ok);
}

TEST_F(ModuleTest, TestSetOutputsMemoryPlanned) {
  Module module(model_path_);

  EXPECT_NE(module.set_outputs({empty({1})}), Error::Ok);
}

TEST_F(ModuleTest, TestGetOutputAndGetOutputs) {
  Module module(model_path_);

  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});

  ASSERT_EQ(module.forward({tensor, tensor, 1.0}).error(), Error::Ok);

  const auto single = module.get_output();
  EXPECT_EQ(single.error(), Error::Ok);
  const auto expected = make_tensor_ptr({2, 2}, {2.f, 4.f, 6.f, 8.f});
  EXPECT_TENSOR_CLOSE(single->toTensor(), *expected.get());

  const auto all = module.get_outputs();
  EXPECT_EQ(all.error(), Error::Ok);
  ASSERT_EQ(all->size(), 1);
  EXPECT_TENSOR_CLOSE(all->at(0).toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestGetOutputInvalidIndex) {
  Module module(model_path_);

  ASSERT_EQ(module.load_method("forward"), Error::Ok);

  const auto bad = module.get_output("forward", 99);
  EXPECT_NE(bad.error(), Error::Ok);
}

TEST_F(ModuleTest, TestPTD) {
  Module module(add_mul_path_, add_mul_data_path_);

  ASSERT_EQ(module.load_method("forward"), Error::Ok);

  auto tensor = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 2.f});
  ASSERT_EQ(module.forward(tensor).error(), Error::Ok);
}

TEST_F(ModuleTest, TestSharedProgramLoadsItsDataMap) {
  Module owner(add_mul_path_);
  ASSERT_EQ(owner.load(), Error::Ok);
  auto loader = FileDataLoader::from(add_mul_data_path_.c_str());
  ASSERT_EQ(loader.error(), Error::Ok);

  Module module(
      owner.program(),
      nullptr,
      nullptr,
      nullptr,
      std::make_unique<FileDataLoader>(std::move(*loader)));
  ASSERT_EQ(module.load_method("forward"), Error::Ok);
  auto tensor = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 2.f});
  EXPECT_EQ(module.forward(tensor).error(), Error::Ok);
}

TEST_F(ModuleTest, TestSharedProgramReportsABadDataMapFromLoad) {
  Module owner(add_mul_path_);
  ASSERT_EQ(owner.load(), Error::Ok);
  const TempFile bad_data_map(std::string(128, 'x'));
  auto loader = FileDataLoader::from(bad_data_map.path().c_str());
  ASSERT_EQ(loader.error(), Error::Ok);

  Module module(
      owner.program(),
      nullptr,
      nullptr,
      nullptr,
      std::make_unique<FileDataLoader>(std::move(*loader)));
  EXPECT_EQ(module.load(), Error::InvalidExternalData);
  EXPECT_TRUE(module.is_loaded());
  EXPECT_EQ(module.load_method("forward"), Error::InvalidExternalData);
}

TEST_F(ModuleTest, TestLoaderModuleRetriesAfterABadDataMap) {
  auto program_loader = FileDataLoader::from(add_mul_path_.c_str());
  ASSERT_EQ(program_loader.error(), Error::Ok);
  const TempFile bad_data_map(std::string(128, 'x'));
  auto data_loader = FileDataLoader::from(bad_data_map.path().c_str());
  ASSERT_EQ(data_loader.error(), Error::Ok);

  Module module(
      std::make_unique<FileDataLoader>(std::move(*program_loader)),
      nullptr,
      nullptr,
      nullptr,
      std::make_unique<FileDataLoader>(std::move(*data_loader)));
  EXPECT_EQ(module.load(), Error::InvalidExternalData);
  // A failed load() keeps the loaders the caller passed in.
  EXPECT_EQ(module.load(), Error::InvalidExternalData);
  EXPECT_FALSE(module.is_loaded());
}

namespace {
void copy_file(const std::string& from, const std::string& to) {
  std::ifstream source(from, std::ios::binary);
  ASSERT_TRUE(source) << "cannot open " << from;
  std::ofstream destination(to, std::ios::binary | std::ios::trunc);
  destination << source.rdbuf();
  destination.close();
  ASSERT_TRUE(destination) << "cannot write " << to;
}

void copy_broken_program(const std::string& from, const std::string& to) {
  copy_file(from, to);
  // Break the file identifier, which follows the 4-byte root offset.
  std::fstream program(to, std::ios::binary | std::ios::in | std::ios::out);
  program.seekp(4);
  program.write("XXXX", 4);
  ASSERT_TRUE(program);
}
#ifdef __linux__
// Windows cannot replace a file that is still open, so a failed load() must
// close it. Only Linux can check this, through /proc, so the checks are Linux
// only.
bool is_open(const std::string& path) {
  char real_path[PATH_MAX];
  DIR* descriptors = opendir("/proc/self/fd");
  if (realpath(path.c_str(), real_path) == nullptr || descriptors == nullptr) {
    if (descriptors != nullptr) {
      closedir(descriptors);
    }
    return false;
  }
  bool found = false;
  while (const dirent* entry = readdir(descriptors)) {
    const std::string link = std::string("/proc/self/fd/") + entry->d_name;
    char target[PATH_MAX];
    const ssize_t size = readlink(link.c_str(), target, sizeof(target) - 1);
    if (size > 0 && std::string(target, size) == real_path) {
      found = true;
    }
  }
  closedir(descriptors);
  return found;
}
#endif

} // namespace

TEST_F(ModuleTest, TestLoadRetriesAfterAFailedProgramLoad) {
  const TempFile program_file("");
  copy_broken_program(add_mul_path_, program_file.path());
  const TempFile data_file(std::string(128, 'x'));
  Module module(program_file.path(), data_file.path());
  // Both files are bad, and the program error wins.
  EXPECT_EQ(module.load(), Error::InvalidProgram);
#ifdef __linux__
  EXPECT_FALSE(is_open(program_file.path()));
#endif

  ASSERT_EQ(std::remove(program_file.path().c_str()), 0);
  copy_file(add_mul_path_, program_file.path());
  ASSERT_EQ(std::remove(data_file.path().c_str()), 0);
  copy_file(add_mul_data_path_, data_file.path());
  ASSERT_EQ(module.load(), Error::Ok);

  Module fresh(add_mul_path_, add_mul_data_path_);
  auto tensor = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 2.f});
  const auto expected = fresh.forward(tensor);
  ASSERT_EQ(expected.error(), Error::Ok);
  const auto result = module.forward(tensor);
  ASSERT_EQ(result.error(), Error::Ok);
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), expected->at(0).toTensor());
}

TEST_F(ModuleTest, TestLoadRetryDropsTheDataMapsOfAFailedProgramLoad) {
  const TempFile program_file("");
  copy_broken_program(add_mul_path_, program_file.path());
  // A valid .ptd, but not the one the repaired program needs.
  const TempFile data_file("");
  copy_file(linear_data_path_, data_file.path());
  Module module(program_file.path(), data_file.path());
  EXPECT_EQ(module.load(), Error::InvalidProgram);

  copy_file(add_mul_path_, program_file.path());
  ASSERT_EQ(std::remove(data_file.path().c_str()), 0);
  copy_file(add_mul_data_path_, data_file.path());
  ASSERT_EQ(module.load(), Error::Ok);
  auto tensor = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 2.f});
  EXPECT_EQ(module.forward(tensor).error(), Error::Ok);
}

TEST_F(ModuleTest, TestLoadRetriesAfterAMissingDataFile) {
  // Only the unique name is kept; the file appears after the first attempt.
  const TempFile late_file("");
  ASSERT_EQ(std::remove(late_file.path().c_str()), 0);
  Module module(
      add_mul_path_,
      std::vector<std::string>{add_mul_data_path_, late_file.path()});
  EXPECT_EQ(module.load(), Error::AccessFailed);
#ifdef __linux__
  EXPECT_FALSE(is_open(add_mul_path_));
  EXPECT_FALSE(is_open(add_mul_data_path_));
#endif

  copy_file(linear_data_path_, late_file.path());
  // The first file must not be added twice by the second attempt.
  EXPECT_EQ(module.load(), Error::Ok);
  auto tensor = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 2.f});
  EXPECT_EQ(module.forward(tensor).error(), Error::Ok);
}

TEST_F(ModuleTest, TestLoadRetriesAfterBothFilesAreReplaced) {
  const TempFile program_file("");
  copy_file(linear_path_, program_file.path());
  const TempFile data_file(std::string(128, 'x'));
  Module module(program_file.path(), data_file.path());
  EXPECT_EQ(module.load(), Error::InvalidExternalData);
  EXPECT_FALSE(module.is_loaded());
#ifdef __linux__
  EXPECT_FALSE(is_open(program_file.path()));
  EXPECT_FALSE(is_open(data_file.path()));
#endif

  // New files with new contents, the way a model update writes them.
  ASSERT_EQ(std::remove(program_file.path().c_str()), 0);
  copy_file(add_mul_path_, program_file.path());
  ASSERT_EQ(std::remove(data_file.path().c_str()), 0);
  copy_file(add_mul_data_path_, data_file.path());
  ASSERT_EQ(module.load(), Error::Ok);

  Module fresh(add_mul_path_, add_mul_data_path_);
  auto tensor = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 2.f});
  const auto expected = fresh.forward(tensor);
  ASSERT_EQ(expected.error(), Error::Ok);
  const auto result = module.forward(tensor);
  ASSERT_EQ(result.error(), Error::Ok);
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), expected->at(0).toTensor());
}

TEST_F(ModuleTest, TestLoadRetriesAfterTheSecondDataFileIsReplaced) {
  // Both files parse, but their keys clash, so only the merge fails.
  const TempFile second_file("");
  copy_file(add_mul_data_path_, second_file.path());
  Module module(
      add_mul_path_,
      std::vector<std::string>{add_mul_data_path_, second_file.path()});
  EXPECT_EQ(module.load(), Error::InvalidArgument);
#ifdef __linux__
  EXPECT_FALSE(is_open(add_mul_path_));
  EXPECT_FALSE(is_open(add_mul_data_path_));
  EXPECT_FALSE(is_open(second_file.path()));
#endif

  copy_file(linear_data_path_, second_file.path());
  EXPECT_EQ(module.load(), Error::Ok);
  auto tensor = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 2.f});
  EXPECT_EQ(module.forward(tensor).error(), Error::Ok);
}

TEST_F(ModuleTest, TestProgramKeepsItsFileOpen) {
#ifdef __linux__
  std::shared_ptr<Program> program;
  {
    Module owner(model_path_);
    ASSERT_EQ(owner.load(), Error::Ok);
    program = owner.program();
  }
  EXPECT_TRUE(is_open(model_path_));
  program.reset();
  EXPECT_FALSE(is_open(model_path_));
#else
  GTEST_SKIP() << "Open files can only be listed on Linux";
#endif
}

TEST_F(ModuleTest, TestPTD_Multiple) {
  std::vector<std::string> data_files = {add_mul_data_path_, linear_data_path_};

  // Create module with add mul.
  Module module_add_mul(add_mul_path_, data_files);
  ASSERT_EQ(module_add_mul.load_method("forward"), Error::Ok);
  auto tensor = make_tensor_ptr({2, 2}, {2.f, 3.f, 4.f, 2.f});
  ASSERT_EQ(module_add_mul.forward(tensor).error(), Error::Ok);

  // Confirm that the data_file is not std::move'd away.
  ASSERT_EQ(std::strcmp(data_files[0].c_str(), add_mul_data_path_.c_str()), 0);
  ASSERT_EQ(std::strcmp(data_files[1].c_str(), linear_data_path_.c_str()), 0);

  // Create module with linear.
  Module module_linear(linear_path_, data_files);
  ASSERT_EQ(module_linear.load_method("forward"), Error::Ok);
  auto tensor2 = make_tensor_ptr({3}, {2.f, 3.f, 4.f});
  ASSERT_EQ(module_linear.forward(tensor2).error(), Error::Ok);
}

// =============================================================================
// LoadBackendOptionsMap / RuntimeSpec Tests
// =============================================================================

TEST_F(ModuleTest, TestLoadWithLoadBackendOptionsMap) {
  Module module(model_path_);

  // Create a LoadBackendOptionsMap with some options for a hypothetical backend
  LoadBackendOptionsMap backend_options;
  BackendOptions<4> options;
  options.set_option("compute_unit", "cpu_only");
  options.set_option("debug_mode", true);
  ASSERT_EQ(
      backend_options.set_options("TestBackend", options.view()), Error::Ok);

  // Load with backend options - should succeed even though the model
  // doesn't use this backend (options are simply passed through)
  EXPECT_FALSE(module.is_loaded());
  const auto error = module.load(backend_options);
  EXPECT_EQ(error, Error::Ok);
  EXPECT_TRUE(module.is_loaded());
}

TEST_F(ModuleTest, TestLoadWithLoadBackendOptionsMapThenExecute) {
  Module module(model_path_);

  LoadBackendOptionsMap backend_options;
  BackendOptions<2> options;
  options.set_option("key1", "value1");
  ASSERT_EQ(
      backend_options.set_options("SomeBackend", options.view()), Error::Ok);

  const auto load_error = module.load(backend_options);
  EXPECT_EQ(load_error, Error::Ok);

  // Execute should work normally
  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});
  const auto result = module.execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);

  const auto expected = make_tensor_ptr({2, 2}, {2.f, 4.f, 6.f, 8.f});
  EXPECT_TENSOR_CLOSE(result->at(0).toTensor(), *expected.get());
}

TEST_F(ModuleTest, TestLoadMethodWithLoadBackendOptionsMap) {
  Module module(model_path_);

  LoadBackendOptionsMap backend_options;
  BackendOptions<2> options;
  options.set_option("option1", 42);
  ASSERT_EQ(
      backend_options.set_options("AnotherBackend", options.view()), Error::Ok);

  EXPECT_FALSE(module.is_method_loaded("forward"));
  const auto error =
      module.load_method("forward", nullptr, nullptr, &backend_options);
  EXPECT_EQ(error, Error::Ok);
  EXPECT_TRUE(module.is_method_loaded("forward"));
  EXPECT_TRUE(module.is_loaded());
}

TEST_F(ModuleTest, TestLoadForwardWithLoadBackendOptionsMap) {
  Module module(model_path_);

  LoadBackendOptionsMap backend_options;
  BackendOptions<2> options;
  options.set_option("setting", "enabled");
  ASSERT_EQ(
      backend_options.set_options("ForwardBackend", options.view()), Error::Ok);

  EXPECT_FALSE(module.is_method_loaded("forward"));
  const auto error = module.load_forward(nullptr, nullptr, &backend_options);
  EXPECT_EQ(error, Error::Ok);
  EXPECT_TRUE(module.is_method_loaded("forward"));
}

TEST_F(ModuleTest, TestLoadWithEmptyLoadBackendOptionsMap) {
  Module module(model_path_);

  // Empty LoadBackendOptionsMap should work fine
  LoadBackendOptionsMap backend_options;

  const auto error = module.load(backend_options);
  EXPECT_EQ(error, Error::Ok);
  EXPECT_TRUE(module.is_loaded());
}

TEST_F(ModuleTest, TestLoadWithBackendOptionsRollbackOnFailure) {
  // Module pointed at a non-existent file so `load_internal` will fail.
  Module module("/this/path/should/not/exist.pte");

  {
    // `bo1` lives only in this scope. The Module deep-copies the input,
    // so dropping `bo1` is always safe regardless of whether the load
    // succeeded, but on the failure path we additionally verify the
    // Module did NOT install the input options (transactional contract).
    LoadBackendOptionsMap bo1;
    BackendOptions<2> opts;
    opts.set_option("rollback_test", true);
    ASSERT_EQ(bo1.set_options("RollbackBackend", opts.view()), Error::Ok);

    const auto load_error = module.load(bo1);
    EXPECT_NE(load_error, Error::Ok);
    EXPECT_FALSE(module.is_loaded());
  }
  // `bo1` is destroyed. Module must remain in a usable state and a
  // subsequent `load_method` should fail with the same load-time error
  // (file not found) rather than crashing.
  EXPECT_FALSE(module.is_loaded());
  const auto method_error = module.load_method("forward");
  EXPECT_NE(method_error, Error::Ok);
  EXPECT_FALSE(module.is_method_loaded("forward"));
}

TEST_F(ModuleTest, TestLoadDeepCopiesBackendOptionsInputCanBeReleased) {
  // Pin the deep-copy contract: the caller may release the input
  // LoadBackendOptionsMap (and the BackendOption arrays its Spans
  // referenced) immediately after `load()` returns. A subsequent
  // `load_method` must use the Module-owned copy via the fallback path,
  // not dereference the released input.
  Module module(model_path_);

  {
    LoadBackendOptionsMap bo;
    BackendOptions<2> opts;
    opts.set_option("persist_test", true);
    ASSERT_EQ(bo.set_options("PersistBackend", opts.view()), Error::Ok);

    ASSERT_EQ(module.load(bo), Error::Ok);
    // `bo` and `opts` go out of scope here; their storage is freed.
  }

  // load_method without explicit backend_options falls back to the
  // Module's stored copy. With the old borrowed-pointer design this
  // would have been a use-after-free; with deep-copy it is safe.
  EXPECT_EQ(module.load_method("forward"), Error::Ok);
  EXPECT_TRUE(module.is_method_loaded("forward"));

  // Forward should still execute correctly using the Module-owned
  // backend options.
  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});
  const auto result = module.execute("forward", {tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);
}

TEST_F(ModuleTest, TestLoadStoresBackendOptionsForReadback) {
  // Verify that Module deep-copies the input LoadBackendOptionsMap into
  // its own storage so callers can both (a) release the input
  // immediately and (b) read back exactly what was stored via the
  // public `backend_options()` accessor.
  Module module(model_path_);

  // Default-constructed: no options stored yet.
  EXPECT_EQ(module.backend_options().size(), 0u);

  {
    LoadBackendOptionsMap bo;
    BackendOptions<2> opts;
    opts.set_option("num_threads", 8);
    opts.set_option("enable_profiling", true);
    ASSERT_EQ(bo.set_options("MyBackend", opts.view()), Error::Ok);

    ASSERT_EQ(module.load(bo), Error::Ok);
    // `bo` and `opts` go out of scope here; their backing storage is
    // freed. Anything we read back from `module.backend_options()` must
    // therefore live in Module-owned storage.
  }

  const auto& stored = module.backend_options();
  ASSERT_EQ(stored.size(), 1u);

  const auto entry = stored.entry_at(0);
  EXPECT_STREQ(entry.backend_id, "MyBackend");
  ASSERT_EQ(entry.options.size(), 2u);

  // Look up each option by key so the value assertions are direct and
  // independent of insertion order.
  const BackendOption* num_threads_opt = nullptr;
  const BackendOption* enable_profiling_opt = nullptr;
  for (const auto& opt : entry.options) {
    if (std::strcmp(opt.key, "num_threads") == 0) {
      num_threads_opt = &opt;
    } else if (std::strcmp(opt.key, "enable_profiling") == 0) {
      enable_profiling_opt = &opt;
    }
  }

  ASSERT_NE(num_threads_opt, nullptr);
  ASSERT_TRUE(std::holds_alternative<int>(num_threads_opt->value));
  EXPECT_EQ(std::get<int>(num_threads_opt->value), 8);

  ASSERT_NE(enable_profiling_opt, nullptr);
  ASSERT_TRUE(std::holds_alternative<bool>(enable_profiling_opt->value));
  EXPECT_TRUE(std::get<bool>(enable_profiling_opt->value));
}

TEST_F(ModuleTest, TestLoadBackendOptionsMapPersistedAcrossLoadMethod) {
  Module module(model_path_);

  // Set backend options via load()
  LoadBackendOptionsMap backend_options;
  BackendOptions<2> options;
  options.set_option("persist_test", true);
  ASSERT_EQ(
      backend_options.set_options("PersistBackend", options.view()), Error::Ok);

  const auto load_error = module.load(backend_options);
  EXPECT_EQ(load_error, Error::Ok);

  // load_method without explicit backend_options should use the stored ones
  const auto method_error = module.load_method("forward");
  EXPECT_EQ(method_error, Error::Ok);
  EXPECT_TRUE(module.is_method_loaded("forward"));
}

TEST_F(ModuleTest, TestLoadMethodOverridesStoredBackendOptions) {
  Module module(model_path_);

  // Set initial backend options via load()
  LoadBackendOptionsMap initial_options;
  BackendOptions<2> opts1;
  opts1.set_option("source", "load");
  ASSERT_EQ(
      initial_options.set_options("TestBackend", opts1.view()), Error::Ok);

  const auto load_error = module.load(initial_options);
  EXPECT_EQ(load_error, Error::Ok);

  // Unload and reload with different options passed to load_method
  module.unload_method("forward");

  LoadBackendOptionsMap override_options;
  BackendOptions<2> opts2;
  opts2.set_option("source", "load_method");
  ASSERT_EQ(
      override_options.set_options("TestBackend", opts2.view()), Error::Ok);

  // The override_options should take precedence
  const auto method_error =
      module.load_method("forward", nullptr, nullptr, &override_options);
  EXPECT_EQ(method_error, Error::Ok);
  EXPECT_TRUE(module.is_method_loaded("forward"));
}

TEST_F(ModuleTest, TestMultipleBackendsInOptionsMap) {
  Module module(model_path_);

  LoadBackendOptionsMap backend_options;

  // Add options for multiple backends
  BackendOptions<2> backend1_opts;
  backend1_opts.set_option("compute_unit", "gpu");
  ASSERT_EQ(
      backend_options.set_options("Backend1", backend1_opts.view()), Error::Ok);

  BackendOptions<3> backend2_opts;
  backend2_opts.set_option("optimization_level", 3);
  backend2_opts.set_option("debug", false);
  ASSERT_EQ(
      backend_options.set_options("Backend2", backend2_opts.view()), Error::Ok);

  const auto error = module.load(backend_options);
  EXPECT_EQ(error, Error::Ok);
  EXPECT_TRUE(module.is_loaded());

  // Should still execute normally
  auto tensor = make_tensor_ptr({2, 2}, {1.f, 2.f, 3.f, 4.f});
  const auto result = module.forward({tensor, tensor, 1.0});
  EXPECT_EQ(result.error(), Error::Ok);
}

TEST_F(ModuleTest, TestSharedMemoryBuffer) {
#ifdef USE_ATEN_LIB
  GTEST_SKIP()
      << "dim_order_ops::_to_dim_order_copy.out not available in ATen mode";
#endif
  Module module(
      shared_state_path_,
      Module::LoadMode::File,
      /*event_tracer=*/nullptr,
      /*memory_allocator=*/nullptr,
      /*temp_allocator=*/nullptr,
      /*share_memory_arenas=*/true);

  ASSERT_EQ(module.load_method("forward"), Error::Ok);
  ASSERT_EQ(module.load_method("get_state"), Error::Ok);
  ASSERT_EQ(module.load_method("set_state"), Error::Ok);

  auto get_state_initial = module.execute("get_state");
  ASSERT_EQ(get_state_initial.error(), Error::Ok);
  EXPECT_TENSOR_CLOSE(
      get_state_initial.get()[0].toTensor(),
      *make_tensor_ptr({1}, {0.f}).get());
  auto tensor = make_tensor_ptr({1}, {2.f});
  auto forward1 = module.forward(tensor);
  ASSERT_EQ(forward1.error(), Error::Ok);
  EXPECT_TENSOR_CLOSE(
      forward1.get()[0].toTensor(), *make_tensor_ptr({1}, {3.f}).get());
  auto forward2 = module.forward(tensor);
  ASSERT_EQ(forward2.error(), Error::Ok);
  EXPECT_TENSOR_CLOSE(
      forward2.get()[0].toTensor(), *make_tensor_ptr({1}, {4.f}).get());
  auto get_state_after_forwards = module.execute("get_state");
  ASSERT_EQ(get_state_after_forwards.error(), Error::Ok);
  EXPECT_TENSOR_CLOSE(
      get_state_after_forwards.get()[0].toTensor(),
      *make_tensor_ptr({1}, {2.f}).get());
  auto zero_tensor = make_tensor_ptr({1}, {0.f});
  ASSERT_EQ(module.execute("set_state", zero_tensor).error(), Error::Ok);
  auto get_state_after_reset = module.execute("get_state");
  ASSERT_EQ(get_state_after_reset.error(), Error::Ok);
  EXPECT_TENSOR_CLOSE(
      get_state_after_reset.get()[0].toTensor(),
      *make_tensor_ptr({1}, {0.f}).get());
  auto forward3 = module.forward(tensor);
  ASSERT_EQ(forward3.error(), Error::Ok);
  EXPECT_TENSOR_CLOSE(
      forward3.get()[0].toTensor(), *make_tensor_ptr({1}, {3.f}).get());
}

#ifndef MODULE_TEST_SANITIZED // Sanitizers abort on an allocation this large.
namespace {
void copy_with_too_large_buffer(
    const std::string& from,
    const std::string& to,
    size_t index) {
  copy_file(from, to);
  Module module(from);
  const auto meta = module.method_meta("forward");
  ASSERT_EQ(meta.error(), Error::Ok);
  // The program stores the sizes as int64 values after a reserved 0.
  std::vector<int64_t> sizes = {0};
  for (size_t i = 0; i < meta->num_memory_planned_buffers(); ++i) {
    sizes.push_back(meta->memory_planned_buffer_size(i).get());
  }
  const std::string_view size_bytes(
      reinterpret_cast<const char*>(sizes.data()),
      sizes.size() * sizeof(int64_t));
  std::fstream program(to, std::ios::binary | std::ios::in | std::ios::out);
  const std::string bytes(std::istreambuf_iterator<char>(program), {});
  const size_t offset = bytes.find(size_bytes);
  ASSERT_NE(offset, std::string::npos);
  ASSERT_EQ(offset, bytes.rfind(size_bytes));
  const int64_t too_large = std::numeric_limits<int64_t>::max();
  program.seekp(offset + (index + 1) * sizeof(too_large));
  program.write(reinterpret_cast<const char*>(&too_large), sizeof(too_large));
  ASSERT_TRUE(program.flush());
}
} // namespace

TEST_F(ModuleTest, TestTooLargePlannedBufferFails) {
  const TempFile program("");
  copy_with_too_large_buffer(model_path_, program.path(), 0);
  Module module(program.path());

  EXPECT_EQ(module.load_method("forward"), Error::MemoryAllocationFailed);
}

TEST_F(ModuleTest, TestTooLargeSharedArenaFails) {
  const TempFile program("");
  copy_with_too_large_buffer(shared_state_path_, program.path(), 1);
  Module module(
      program.path(),
      Module::LoadMode::File,
      /*event_tracer=*/nullptr,
      /*memory_allocator=*/nullptr,
      /*temp_allocator=*/nullptr,
      /*share_memory_arenas=*/true);

  EXPECT_EQ(module.load_method("get_state"), Error::MemoryAllocationFailed);
  // get_state itself fits, so it would load if the first arena were kept.
  EXPECT_EQ(module.load_method("get_state"), Error::MemoryAllocationFailed);
}

TEST_F(ModuleTest, TestTooLargeHostBufferOfDeviceProgramFails) {
  const TempFile program("");
  copy_with_too_large_buffer(add_with_device_path_, program.path(), 0);
  Module module(program.path());

  EXPECT_EQ(module.load_method("forward"), Error::MemoryAllocationFailed);
}
#endif
