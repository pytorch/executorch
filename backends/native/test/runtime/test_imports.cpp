// cppcheck-suppress-file syntaxError

// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/Imports.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <executorch/backends/native/runtime/Validation.h>
#include <executorch/backends/native/runtime/deserialize/OwnedBytes.h>
#include <executorch/backends/native/runtime/deserialize/test/PackageTestData.h>
#include <executorch/backends/native/test/runtime/TestProgram.h>
#include <gtest/gtest.h>

namespace ptn {
namespace {

namespace fbs = ::native_backend;

using testing::kQ4KBlockBytes;
using testing::load_program;
using testing::TestProgram;

constexpr const char* kAnnotations =
    R"({"llm":{"version":"0.1","methods":{"forward":{)"
    R"("token_embd.weight":"tok","output.weight":"head","hidden":"out"}}}})";

struct Stored {
  std::string key;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

const Stored kTok{"tok", "F32", {4, 2}, std::vector<uint8_t>(32, 7)};
const Stored kHead{
    "head",
    "U8",
    {static_cast<int64_t>(kQ4KBlockBytes)},
    std::vector<uint8_t>(kQ4KBlockBytes, 3)};

// metadata.json listing `imports`.
std::string imports_metadata(const std::vector<ConstantImport>& imports) {
  if (imports.empty()) {
    return "";
  }
  std::string out = "{";
  for (const auto& [key, name] : imports) {
    out += (out.size() > 1 ? ",\"import." : "\"import.") + key + "\":\"" +
        name + "\"";
  }
  return out + "}";
}

Package make_package(
    const std::vector<uint8_t>& program,
    const std::vector<Stored>& constants,
    const std::string& annotations = "",
    const std::string& aliases = "",
    const std::string& metadata = "") {
  std::vector<testing::StoredMember> members = {{kProgramEntry, program}};
  if (!constants.empty()) {
    std::string header = "{";
    std::vector<uint8_t> payload;
    for (const Stored& constant : constants) {
      std::string shape;
      for (const int64_t size : constant.shape) {
        shape += (shape.empty() ? "" : ",") + std::to_string(size);
      }
      header += (payload.empty() ? "\"" : ",\"") + constant.key +
          R"(":{"dtype":")" + constant.dtype + R"(","shape":[)" + shape +
          R"(],"data_offsets":[)" + std::to_string(payload.size()) + "," +
          std::to_string(payload.size() + constant.bytes.size()) + "]}";
      payload.insert(
          payload.end(), constant.bytes.begin(), constant.bytes.end());
    }
    std::vector<uint8_t> safetensors =
        testing::make_safetensors(header + "}", payload.size());
    std::memcpy(
        safetensors.data() + safetensors.size() - payload.size(),
        payload.data(),
        payload.size());
    members.push_back({kSafeTensorsEntry, std::move(safetensors)});
  }
  for (const auto& [name, text] :
       {std::pair{kAliasesEntry, aliases},
        std::pair{kMetadataEntry, metadata},
        std::pair{kAnnotationsEntry, annotations}}) {
    if (!text.empty()) {
      members.push_back({name, std::vector<uint8_t>(text.begin(), text.end())});
    }
  }
  return Package::load(OwnedBytes::from_vector(testing::make_zip(members)));
}

// out = x + tok over [4, 2], beside a GGUF block `head`: the base, whose
// annotations name tok token_embd.weight and head output.weight.
std::vector<uint8_t> base_program(
    const std::string& tok_key = "tok",
    fbs::ScalarType tok_dtype = fbs::ScalarType::FLOAT) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {4, 2});
  program.constant(tok_key, tok_dtype, {4, 2});
  program.constant("head", fbs::ScalarType::BYTE, {1, 256}, "gguf:q4_k");
  program.call(
      "out",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("x")}, {"other", tok_key}},
      fbs::ScalarType::FLOAT,
      {4, 2});
  return program.finish("out");
}

struct Base {
  std::shared_ptr<const Package> package;
  std::shared_ptr<const Program> program;

  ImportBase import_base() const {
    return {package, program, "forward"};
  }
};

Base make_base(
    std::vector<Stored> constants = {kTok, kHead},
    const std::string& annotations = kAnnotations) {
  const std::vector<uint8_t> program = base_program();
  return {
      std::make_shared<const Package>(
          make_package(program, constants, annotations)),
      load_program(program)};
}

// A draft binding `embed` of `shape` and `dtype` and `lm`, a GGUF block of
// `codec`, neither stored, plus a stored `own`.
struct DraftSpec {
  fbs::ScalarType dtype = fbs::ScalarType::FLOAT;
  std::vector<int64_t> shape = {4, 2};
  const char* codec = "gguf:q4_k";
  bool mutated = false;
};

std::vector<uint8_t> draft_program(const DraftSpec& spec = {}) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {4, 2});
  program.constant("embed", spec.dtype, spec.shape, nullptr, spec.mutated);
  program.constant("lm", fbs::ScalarType::BYTE, {1, 256}, spec.codec);
  program.constant("own", fbs::ScalarType::FLOAT, {4, 2});
  program.call(
      "out",
      "torch.ops.aten.add.Tensor",
      {{"self", std::string("x")}, {"other", std::string("own")}},
      fbs::ScalarType::FLOAT,
      {4, 2});
  return program.finish("out");
}

struct Draft {
  Package package;
  std::shared_ptr<const Program> program;
};

Draft make_draft(
    std::vector<ConstantImport> imports,
    const DraftSpec& spec = {}) {
  const std::vector<uint8_t> program = draft_program(spec);
  return {
      make_package(
          program,
          {{"own", "F32", {4, 2}, std::vector<uint8_t>(32)}},
          "",
          "",
          imports_metadata(imports)),
      load_program(program)};
}

ConstantImport embed_import() {
  return {"embed", "token_embd.weight"};
}

ConstantImport lm_import() {
  return {"lm", "output.weight"};
}

std::string bind_error(Draft& draft, const ImportBase& base) {
  try {
    bind_imports(draft.package, *draft.program, base);
  } catch (const std::runtime_error& error) {
    return error.what();
  }
  return "";
}

// Each import reads the base constant its base name annotates, and the draft
// then validates as a package storing it would.
TEST(ImportsTest, BindsEachImportToTheAnnotatedBaseConstant) {
  const Base base = make_base();
  Draft draft = make_draft({embed_import(), lm_import()});
  EXPECT_EQ(bind_error(draft, base.import_base()), "");
  EXPECT_TRUE(draft.package.import_bound("embed"));
  EXPECT_TRUE(draft.package.import_bound("lm"));
  EXPECT_EQ(
      draft.package.keys(), (std::vector<std::string>{"embed", "lm", "own"}));
  EXPECT_TRUE(std::ranges::equal(
      draft.package.acquire_constant("embed")->span(), kTok.bytes));
  EXPECT_TRUE(std::ranges::equal(
      draft.package.acquire_constant("lm")->span(), kHead.bytes));
  EXPECT_NO_THROW(validate_method_constants(
      draft.program->get_method("forward"), draft.package));
}

// A base name that annotates an alias binds the key owning its bytes.
TEST(ImportsTest, ResolvesTheBaseConstantThroughAliases) {
  const std::vector<uint8_t> program = base_program("tok_alias");
  const Base base{
      std::make_shared<const Package>(make_package(
          program,
          {kTok, kHead},
          R"({"llm":{"version":"0.1","methods":{"forward":{)"
          R"("token_embd.weight":"tok_alias"}}}})",
          R"({"tok_alias":"tok"})")),
      load_program(program)};
  Draft draft = make_draft({embed_import()});
  EXPECT_EQ(bind_error(draft, base.import_base()), "");
  EXPECT_TRUE(draft.package.import_bound("embed"));
}

// Without imports there is nothing to bind and no base is needed; with one,
// a missing base is named.
TEST(ImportsTest, RefusesImportsWithoutABase) {
  Draft plain = make_draft({});
  EXPECT_EQ(bind_error(plain, {}), "");
  Draft draft = make_draft({embed_import()});
  EXPECT_EQ(
      bind_error(draft, {}),
      "native package: constant 'embed' imported from base "
      "'token_embd.weight', no base supplied");
  EXPECT_FALSE(draft.package.import_bound("embed"));
}

// An import bound already is refused before any other binds.
TEST(ImportsTest, RefusesABoundImportBeforeBindingAny) {
  const Base base = make_base();
  Draft draft = make_draft({embed_import(), lm_import()});
  draft.package.bind_import("lm", base.package, "head");
  EXPECT_EQ(
      bind_error(draft, base.import_base()),
      "native package: constant 'lm' imported from base 'output.weight', it "
      "is already bound");
  EXPECT_FALSE(draft.package.import_bound("embed"));
}

struct Refusal {
  const char* name;
  std::vector<ConstantImport> imports;
  DraftSpec spec;
  Base base;
  std::string reason;
};

// Every refusal names the import and what disagrees, and binds nothing, not
// even the imports before it that would bind.
TEST(ImportsTest, RefusesImportsThatDoNotMatchTheirBase) {
  Package importing_base = make_package(
      base_program(),
      {kHead},
      kAnnotations,
      "",
      imports_metadata({{"tok", "token_embd.weight"}}));
  const Base chained{
      std::make_shared<const Package>(std::move(importing_base)),
      load_program(base_program())};
  const std::vector<Refusal> refusals = {
      {"no annotations",
       {embed_import()},
       {},
       make_base({kTok, kHead}, ""),
       "no annotations.json"},
      {"unannotated name",
       {lm_import(), {"embed", "missing.weight"}},
       {},
       make_base(),
       "is not annotated"},
      {"a value, not a weight",
       {{"embed", "hidden"}},
       {},
       make_base(),
       "name no weight"},
      {"dtype",
       {embed_import()},
       {.dtype = fbs::ScalarType::HALF},
       make_base(),
       "dtype, sizes or quantization differ"},
      {"sizes",
       {embed_import()},
       {.shape = {2, 4}},
       make_base(),
       "dtype, sizes or quantization differ"},
      {"quantization",
       {lm_import()},
       {.codec = "gguf:q8_0"},
       make_base(),
       "dtype, sizes or quantization differ"},
      {"stored bytes",
       {embed_import()},
       {},
       make_base({{"tok", "F32", {8}, std::vector<uint8_t>(32)}, kHead}),
       "disagrees with its PTG binding"},
      {"chained", {embed_import()}, {}, chained, "the base imports it too"},
      {"written",
       {embed_import()},
       {.mutated = true},
       make_base(),
       "without data or writes it"},
      {"unbound",
       {{"nothing", "token_embd.weight"}},
       {},
       make_base(),
       "no method binds it"},
  };
  for (const Refusal& refusal : refusals) {
    SCOPED_TRACE(refusal.name);
    Draft draft = make_draft(refusal.imports, refusal.spec);
    const std::string error = bind_error(draft, refusal.base.import_base());
    EXPECT_NE(error.find(refusal.reason), std::string::npos) << error;
    EXPECT_NE(
        error.find("constant '" + refusal.imports.back().data_key + "'"),
        std::string::npos)
        << error;
    for (const ConstantImport& import : refusal.imports) {
      EXPECT_FALSE(draft.package.import_bound(import.data_key));
    }
  }
}

// An AffineGroup weight's values depend on its scales, another constant: it
// is not importable on its own.
TEST(ImportsTest, RefusesAffineGroupImports) {
  TestProgram program;
  program.input("x", fbs::ScalarType::FLOAT, {1, 64});
  program.affine_weight("w", {2, 64});
  program.call(
      "out",
      "torch.ops.aten.linear.default",
      {{"input", std::string("x")}, {"weight", std::string("w")}},
      fbs::ScalarType::FLOAT,
      {1, 2});
  const std::vector<uint8_t> bytes = program.finish("out");
  Draft draft{
      make_package(
          bytes,
          {},
          "",
          "",
          imports_metadata({{"weight", "token_embd.weight"}})),
      load_program(bytes)};
  EXPECT_NE(
      bind_error(draft, make_base().import_base())
          .find("only plain or packed constants can be imported"),
      std::string::npos);
}

} // namespace
} // namespace ptn
