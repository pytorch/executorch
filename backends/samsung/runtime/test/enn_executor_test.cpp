/*
 *  Copyright (c) 2026 Samsung Electronics Co. LTD
 *  All rights reserved
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 *
 */
#include <executorch/backends/samsung/runtime/enn_compile_options.h>
#include <executorch/backends/samsung/runtime/enn_executor.h>
#include <executorch/backends/samsung/runtime/enn_shared_memory_manager.h>
#include <executorch/runtime/platform/runtime.h>

#include <array>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace torch {
namespace executor {
namespace enn {
namespace {

struct FakeEnnState {
  bool initialized = true;
  bool generate_available = true;
  bool null_buffers = false;
  EnnReturn open_result = ENN_RET_SUCCESS;
  EnnReturn fd_result = ENN_RET_SUCCESS;
  EnnReturn allocate_result = ENN_RET_SUCCESS;
  EnnReturn generate_result = ENN_RET_SUCCESS;
  EnnReturn info_result = ENN_RET_SUCCESS;
  EnnModelId model_id = 43;
  EnnModelId fd_model_id = 0;
  EnnModelId closed_model = 0;
  uint32_t input_count = 1;
  uint32_t output_count = 1;
  int api_calls = 0;
  int memory_opens = 0;
  int fd_opens = 0;
  int allocations = 0;
  int generations = 0;
  int releases = 0;
  int shared_releases = 0;
  int closes = 0;
  int info_queries = 0;
  int executions = 0;
  int32_t released_count = 0;
  std::array<uint8_t, 4> input{};
  std::array<uint8_t, 4> output{};
  std::array<uint8_t, 4> shared{};
  std::array<EnnBuffer, 2> buffers{};
  std::array<EnnBufferPtr, 2> buffer_ptrs{};
  EnnBuffer shared_buffer{};
  std::vector<std::string> calls;
};

FakeEnnState& fakeEnn() {
  static FakeEnnState state;
  return state;
}

EnnReturn openMemory(const char*, uint32_t, EnnModelId* model) {
  auto& s = fakeEnn();
  ++s.memory_opens;
  s.calls.emplace_back("open");
  *model = s.model_id;
  return s.open_result;
}

EnnReturn openFd(int, EnnModelId* model) {
  auto& s = fakeEnn();
  ++s.fd_opens;
  *model = s.fd_model_id;
  return s.fd_result;
}

EnnReturn generateSpace(EnnModelId, int session_count) {
  auto& s = fakeEnn();
  EXPECT_EQ(session_count, 1);
  ++s.generations;
  s.calls.emplace_back("generate");
  return s.generate_result;
}

EnnReturn allocateBuffers(
    EnnModelId,
    EnnBufferPtr** buffers,
    NumberOfBuffersInfo* info,
    int session_id,
    bool commit) {
  auto& s = fakeEnn();
  EXPECT_EQ(session_id, 0);
  EXPECT_TRUE(commit);
  ++s.allocations;
  s.calls.emplace_back("allocate");
  s.buffers = {{{s.input.data(), 4, 0}, {s.output.data(), 4, 0}}};
  s.buffer_ptrs = {{&s.buffers[0], &s.buffers[1]}};
  *buffers = s.null_buffers ? nullptr : s.buffer_ptrs.data();
  *info = {s.input_count, s.output_count};
  return s.allocate_result;
}

EnnReturn releaseBuffers(EnnBufferPtr* buffers, int32_t count) {
  auto& s = fakeEnn();
  EXPECT_EQ(buffers, s.buffer_ptrs.data());
  ++s.releases;
  s.released_count = count;
  s.calls.emplace_back("release");
  return ENN_RET_SUCCESS;
}

EnnReturn closeModel(EnnModelId model) {
  auto& s = fakeEnn();
  ++s.closes;
  s.closed_model = model;
  s.calls.emplace_back("close");
  return ENN_RET_SUCCESS;
}

EnnReturn getBuffersInfo(EnnModelId, NumberOfBuffersInfo* info) {
  auto& s = fakeEnn();
  ++s.info_queries;
  *info = {s.input_count, s.output_count};
  return s.info_result;
}

EnnReturn executeModel(EnnModelId) {
  auto& s = fakeEnn();
  ++s.executions;
  s.output = s.input;
  return ENN_RET_SUCCESS;
}

EnnReturn createBuffer(uint32_t size, uint32_t, EnnBufferPtr* buffer) {
  auto& s = fakeEnn();
  EXPECT_LE(size, s.shared.size());
  s.shared_buffer = {s.shared.data(), size, 0};
  *buffer = &s.shared_buffer;
  return ENN_RET_SUCCESS;
}

EnnReturn releaseBuffer(EnnBufferPtr) {
  ++fakeEnn().shared_releases;
  return ENN_RET_SUCCESS;
}

EnnReturn getFd(EnnBufferPtr, int32_t* fd) {
  *fd = 17;
  return ENN_RET_SUCCESS;
}

class EnnExecutorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
    fakeEnn() = FakeEnnState{};
  }

  void TearDown() override {
    executorch::backends::enn::shared_memory_manager::SharedMemoryManager::
        getInstance()
            ->free(fakeEnn().shared.data());
  }
};

TEST_F(EnnExecutorTest, UninitializedDestructionDoesNotTouchTheApi) {
  { EnnExecutor executor; }
  EXPECT_EQ(fakeEnn().api_calls, 0);
}

TEST_F(EnnExecutorTest, UnavailableApiDoesNotOpenOrCloseAModel) {
  fakeEnn().initialized = false;
  {
    EnnExecutor executor;
    EXPECT_EQ(executor.initialize("model", 5), Error::Internal);
  }
  EXPECT_EQ(fakeEnn().memory_opens, 0);
  EXPECT_EQ(fakeEnn().releases, 0);
  EXPECT_EQ(fakeEnn().closes, 0);
}

TEST_F(EnnExecutorTest, FailedOpenDoesNotOwnTheWrittenModelId) {
  fakeEnn().open_result = ENN_RET_FAILED;
  {
    EnnExecutor executor;
    EXPECT_EQ(executor.initialize("model", 5), Error::Internal);
  }
  EXPECT_EQ(fakeEnn().allocations, 0);
  EXPECT_EQ(fakeEnn().closes, 0);
}

TEST_F(EnnExecutorTest, SuccessfulModelIdZeroIsClosed) {
  fakeEnn().model_id = 0;
  {
    EnnExecutor executor;
    ASSERT_EQ(executor.initialize("model", 5), Error::Ok);
  }
  EXPECT_EQ(fakeEnn().closes, 1);
  EXPECT_EQ(fakeEnn().closed_model, 0);
  EXPECT_EQ(fakeEnn().releases, 1);
}

TEST_F(EnnExecutorTest, FailedAllocationDoesNotOwnTheWrittenBufferPointer) {
  fakeEnn().allocate_result = ENN_RET_MEM_ERR;
  {
    EnnExecutor executor;
    EXPECT_EQ(executor.initialize("model", 5), Error::Internal);
    EXPECT_EQ(executor.eval({}, {}), Error::InvalidState);
  }
  EXPECT_EQ(fakeEnn().releases, 0);
  EXPECT_EQ(fakeEnn().info_queries, 0);
  EXPECT_EQ(fakeEnn().closes, 1);
  EXPECT_EQ(fakeEnn().executions, 0);
}

TEST_F(EnnExecutorTest, ModelWithNoBuffersIsClosed) {
  fakeEnn().null_buffers = true;
  fakeEnn().input_count = 0;
  fakeEnn().output_count = 0;
  {
    EnnExecutor executor;
    ASSERT_EQ(executor.initialize("model", 5), Error::Ok);
    EXPECT_EQ(executor.eval({}, {}), Error::Ok);
  }
  EXPECT_EQ(fakeEnn().releases, 0);
  EXPECT_EQ(fakeEnn().closes, 1);
}

TEST_F(EnnExecutorTest, MissingNonemptyBuffersFailInitialization) {
  fakeEnn().null_buffers = true;
  {
    EnnExecutor executor;
    EXPECT_EQ(executor.initialize("model", 5), Error::Internal);
  }
  EXPECT_EQ(fakeEnn().releases, 0);
  EXPECT_EQ(fakeEnn().closes, 1);
}

TEST_F(EnnExecutorTest, FdOpenThenInitFailureClearsOwnerBeforeAddressReuse) {
  fakeEnn().generate_result = ENN_RET_FAILED;
  auto* manager = executorch::backends::enn::shared_memory_manager::
      SharedMemoryManager::getInstance();
  auto* data = manager->alloc(4);
  ASSERT_NE(data, nullptr);
  executorch::runtime::FreeableBuffer processed(
      data, 4, [](void*, void* buffer, size_t) {
        executorch::backends::enn::shared_memory_manager::SharedMemoryManager::
            getInstance()
                ->free(buffer);
      });
  {
    EnnExecutor executor;
    EXPECT_EQ(executor.initialize(processed, 9945), Error::Internal);
  }
  EXPECT_EQ(fakeEnn().fd_opens, 1);
  EXPECT_EQ(fakeEnn().memory_opens, 0);
  EXPECT_EQ(processed.data(), nullptr);
  EXPECT_EQ(fakeEnn().shared_releases, 1);
  auto* reused = manager->alloc(4);
  ASSERT_EQ(reused, data);
  processed.Free();
  EnnBufferPtr buffer = nullptr;
  EXPECT_TRUE(manager->query(&buffer, reused, 4));
  EXPECT_EQ(fakeEnn().shared_releases, 1);
  manager->free(reused);
}

TEST_F(EnnExecutorTest, CleanupUsesSuccessfulAllocationCountsAndClosesLast) {
  {
    EnnExecutor executor;
    ASSERT_EQ(executor.initialize("model", 5), Error::Ok);
    fakeEnn().input_count = 9;
    fakeEnn().info_result = ENN_RET_FAILED;
  }
  EXPECT_EQ(fakeEnn().released_count, 2);
  EXPECT_EQ(fakeEnn().info_queries, 0);
  EXPECT_EQ(
      fakeEnn().calls,
      (std::vector<std::string>{"open", "allocate", "release", "close"}));
}

TEST_F(EnnExecutorTest, DisabledApiIsNotUsedDuringCleanup) {
  {
    EnnExecutor executor;
    ASSERT_EQ(executor.initialize("model", 5), Error::Ok);
    fakeEnn().initialized = false;
  }
  EXPECT_EQ(fakeEnn().releases, 0);
  EXPECT_EQ(fakeEnn().closes, 0);
}

TEST_F(EnnExecutorTest, E9945PreparesOneSessionBeforeAllocating) {
  {
    EnnExecutor executor;
    ASSERT_EQ(executor.initialize("model", 5, 9945), Error::Ok);
  }
  EXPECT_EQ(
      fakeEnn().calls,
      (std::vector<std::string>{
          "open", "generate", "allocate", "release", "close"}));
}

TEST_F(EnnExecutorTest, E9945CanUseALibraryWithoutTheOptionalSymbol) {
  fakeEnn().generate_available = false;
  {
    EnnExecutor executor;
    ASSERT_EQ(executor.initialize("model", 5, 9945), Error::Ok);
  }
  EXPECT_EQ(fakeEnn().generations, 0);
  EXPECT_EQ(fakeEnn().allocations, 1);
  EXPECT_EQ(fakeEnn().closes, 1);
}

TEST_F(EnnExecutorTest, FailedSessionPreparationStopsAllocationAndClosesModel) {
  fakeEnn().generate_result = ENN_RET_FAILED;
  {
    EnnExecutor executor;
    EXPECT_EQ(executor.initialize("model", 5, 9945), Error::Internal);
  }
  EXPECT_EQ(fakeEnn().allocations, 0);
  EXPECT_EQ(fakeEnn().releases, 0);
  EXPECT_EQ(fakeEnn().closes, 1);
}

TEST_F(EnnExecutorTest, ExistingAndUnspecifiedChipsetsNeverCallTheDevApi) {
  for (int32_t chipset : {0, 9955, 9965}) {
    EnnExecutor executor;
    ASSERT_EQ(executor.initialize("model", 5, chipset), Error::Ok);
  }
  EXPECT_EQ(fakeEnn().generations, 0);
  EXPECT_EQ(fakeEnn().allocations, 3);
  EXPECT_EQ(fakeEnn().closes, 3);
}

TEST_F(EnnExecutorTest, EvalRequiresInitializationAndCopiesModelOutput) {
  EnnExecutor executor;
  EXPECT_EQ(executor.eval({}, {}), Error::InvalidState);
  ASSERT_EQ(executor.initialize("model", 5), Error::Ok);
  std::array<uint8_t, 4> input{{1, 2, 3, 4}};
  std::array<uint8_t, 4> output{};
  EXPECT_EQ(
      executor.eval(
          {{input.data(), input.size()}}, {{output.data(), output.size()}}),
      Error::Ok);
  EXPECT_EQ(output, input);
  EXPECT_EQ(fakeEnn().executions, 1);
  EXPECT_EQ(executor.initialize("model", 5), Error::InvalidState);
  EXPECT_EQ(fakeEnn().memory_opens, 1);
}

TEST_F(EnnExecutorTest, SuccessfulFdModelIdZeroDoesNotReopenFromMemory) {
  auto* manager = executorch::backends::enn::shared_memory_manager::
      SharedMemoryManager::getInstance();
  auto* buffer = static_cast<const char*>(manager->alloc(4));
  ASSERT_NE(buffer, nullptr);
  {
    EnnExecutor executor;
    ASSERT_EQ(executor.initialize(buffer, 4), Error::Ok);
  }
  EXPECT_EQ(fakeEnn().fd_opens, 1);
  EXPECT_EQ(fakeEnn().memory_opens, 0);
  EXPECT_EQ(fakeEnn().closed_model, 0);
  EXPECT_EQ(fakeEnn().closes, 1);
}

TEST_F(EnnExecutorTest, FailedFdOpenWithAWrittenIdStillFallsBackToMemory) {
  fakeEnn().fd_result = ENN_RET_FAILED;
  fakeEnn().fd_model_id = 99;
  auto* manager = executorch::backends::enn::shared_memory_manager::
      SharedMemoryManager::getInstance();
  auto* buffer = static_cast<const char*>(manager->alloc(4));
  ASSERT_NE(buffer, nullptr);
  {
    EnnExecutor executor;
    ASSERT_EQ(executor.initialize(buffer, 4), Error::Ok);
  }
  EXPECT_EQ(fakeEnn().fd_opens, 1);
  EXPECT_EQ(fakeEnn().memory_opens, 1);
  EXPECT_EQ(fakeEnn().closed_model, 43);
}

std::vector<uint8_t> compileOptions(int32_t chipset) {
  flatbuffers::FlatBufferBuilder builder;
  auto options = enn_option::CreateEnnExecuTorchOptions(builder, chipset);
  enn_option::FinishEnnExecuTorchOptionsBuffer(builder, options);
  return {
      builder.GetBufferPointer(),
      builder.GetBufferPointer() + builder.GetSize()};
}

class EnnCompileOptionsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    executorch::runtime::runtime_init();
  }
};

TEST_F(EnnCompileOptionsTest, MissingOrUnrelatedOptionsDoNotOptIn) {
  EXPECT_EQ(getChipsetFromCompileSpecs({}).get(), 0);
  CompileSpec unrelated{"other", {nullptr, 0}};
  EXPECT_EQ(getChipsetFromCompileSpecs({&unrelated, 1}).get(), 0);
}

TEST_F(EnnCompileOptionsTest, ReadsTheSerializedChipsetValue) {
  for (int32_t chipset : {9945, 9955, 9965}) {
    auto buffer = compileOptions(chipset);
    CompileSpec spec{"enn_compile_options", {buffer.data(), buffer.size()}};
    auto result = getChipsetFromCompileSpecs({&spec, 1});
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.get(), chipset);
  }
}

TEST_F(EnnCompileOptionsTest, RejectsNullKeyAndValue) {
  CompileSpec spec{nullptr, {nullptr, 0}};
  EXPECT_EQ(
      getChipsetFromCompileSpecs({&spec, 1}).error(), Error::InvalidArgument);
  spec.key = "enn_compile_options";
  EXPECT_EQ(
      getChipsetFromCompileSpecs({&spec, 1}).error(), Error::InvalidArgument);
}

TEST_F(EnnCompileOptionsTest, RejectsTruncatedAndOversizedOptions) {
  auto buffer = compileOptions(9945);
  CompileSpec spec{"enn_compile_options", {buffer.data(), 4}};
  EXPECT_EQ(
      getChipsetFromCompileSpecs({&spec, 1}).error(), Error::InvalidArgument);
  spec.value.nbytes = std::numeric_limits<size_t>::max();
  EXPECT_EQ(
      getChipsetFromCompileSpecs({&spec, 1}).error(), Error::InvalidArgument);
}

TEST_F(EnnCompileOptionsTest, RejectsWrongIdentifierAndDuplicateOptions) {
  auto buffer = compileOptions(9945);
  buffer[4] = 'X';
  CompileSpec spec{"enn_compile_options", {buffer.data(), buffer.size()}};
  EXPECT_EQ(
      getChipsetFromCompileSpecs({&spec, 1}).error(), Error::InvalidArgument);
  buffer = compileOptions(9945);
  std::array<CompileSpec, 2> specs{{
      {"enn_compile_options", {buffer.data(), buffer.size()}},
      {"enn_compile_options", {buffer.data(), buffer.size()}},
  }};
  EXPECT_EQ(
      getChipsetFromCompileSpecs({specs.data(), specs.size()}).error(),
      Error::InvalidArgument);
}

} // namespace

// This test binary replaces the dynamic vendor API implementation at link time.
EnnApi::EnnApi() {
  EnnOpenModelFromMemory = openMemory;
  EnnOpenModelFromFd = openFd;
  EnnGenerateBufferSpaceDev = generateSpace;
  EnnAllocateAllBuffersWithSessionId = allocateBuffers;
  EnnReleaseBuffers = releaseBuffers;
  EnnCloseModel = closeModel;
  EnnGetBuffersInfo = getBuffersInfo;
  EnnExecuteModel = executeModel;
  EnnCreateBuffer = createBuffer;
  EnnReleaseBuffer = releaseBuffer;
  EnnGetFileDescriptorFromEnnBuffer = getFd;
}

EnnApi::~EnnApi() = default;

EnnApi* EnnApi::getEnnApiInstance() {
  static EnnApi api;
  ++fakeEnn().api_calls;
  api.EnnGenerateBufferSpaceDev =
      fakeEnn().generate_available ? generateSpace : nullptr;
  return &api;
}

bool EnnApi::isInitialized() const {
  return fakeEnn().initialized;
}

} // namespace enn
} // namespace executor
} // namespace torch
