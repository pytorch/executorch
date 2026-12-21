// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/deserialize/DeserializeError.h>
#include <executorch/backends/native/runtime/deserialize/Limits.h>
#include <executorch/backends/native/runtime/deserialize/Package.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <zip.h>

namespace ptn {
namespace {

std::vector<uint8_t> make_safetensors(
    std::string_view header,
    std::string_view data) {
  const uint64_t header_size = header.size();
  std::vector<uint8_t> bytes(sizeof(header_size) + header.size() + data.size());
  std::memcpy(bytes.data(), &header_size, sizeof(header_size));
  std::memcpy(bytes.data() + sizeof(header_size), header.data(), header.size());
  std::memcpy(
      bytes.data() + sizeof(header_size) + header.size(),
      data.data(),
      data.size());
  return bytes;
}

ByteSpan as_bytes(std::string_view value) {
  return ByteSpan(reinterpret_cast<const uint8_t*>(value.data()), value.size());
}

struct ZipDiscard {
  void operator()(zip_t* archive) const noexcept {
    zip_discard(archive);
  }
};

class TempPackage {
 private:
  const std::string program_ = "program";
  std::string aliases_;
  std::filesystem::path path_;

 public:
  explicit TempPackage(
      std::vector<uint8_t> tensors = {},
      const std::vector<std::pair<std::string, std::string>>& extra = {},
      std::string aliases = R"({"tied_weight":"weight"})")
      : aliases_(std::move(aliases)) {
    path_ = std::filesystem::temp_directory_path() /
        ("ptn_package_" + std::to_string(reinterpret_cast<uintptr_t>(this)) +
         ".ptn");
    int error = 0;
    std::unique_ptr<zip_t, ZipDiscard> archive(
        zip_open(path_.string().c_str(), ZIP_CREATE | ZIP_TRUNCATE, &error));
    if (archive == nullptr) {
      throw std::runtime_error("failed to create test package");
    }
    if (tensors.empty()) {
      tensors = make_safetensors(
          R"({"weight":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"bias":{"dtype":"I16","shape":[1],"data_offsets":[4,6]}})",
          "dataxy");
    }
    add(archive.get(), kProgramEntry, as_bytes(program_));
    add(archive.get(), kSafeTensorsEntry, ByteSpan(tensors));
    add(archive.get(), kAliasesEntry, as_bytes(aliases_));
    for (const auto& [name, bytes] : extra) {
      add(archive.get(), name.c_str(), as_bytes(bytes));
    }
    if (zip_close(archive.get()) != 0) {
      throw std::runtime_error("failed to close test package");
    }
    archive.release();
  }

  ~TempPackage() {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  std::string path() const {
    return path_.string();
  }

 private:
  static void add(zip_t* archive, const char* name, ByteSpan bytes) {
    zip_source_t* source =
        zip_source_buffer(archive, bytes.data(), bytes.size(), 0);
    if (source == nullptr) {
      throw std::runtime_error("failed to create test package source");
    }
    const zip_int64_t index =
        zip_file_add(archive, name, source, ZIP_FL_ENC_UTF_8);
    if (index < 0) {
      zip_source_free(source);
      throw std::runtime_error("failed to add test package member");
    }
    if (zip_set_file_compression(archive, index, ZIP_CM_STORE, 0) != 0) {
      throw std::runtime_error("failed to store test package member");
    }
  }
};

// cppcheck-suppress-begin syntaxError
TEST(PackageTest, LoadsConstantsOnDemand) {
  const TempPackage file;
  const Package package = Package::load(file.path());

  EXPECT_EQ(package.owner_keys(), (std::vector<std::string>{"weight", "bias"}));
  EXPECT_EQ(package.constant_bytes(), 6);

  const std::optional<ConstantInfo> info = package.constant_info("tied_weight");
  ASSERT_TRUE(info);
  EXPECT_NE(info->package_id, 0);
  EXPECT_EQ(info->dtype, kByte);
  EXPECT_EQ(*info->sizes, (std::vector<int64_t>{4}));
  EXPECT_EQ(info->nbytes, 4);
  EXPECT_EQ(info->owner, "weight");

  std::array<uint8_t, 4> destination{};
  EXPECT_TRUE(package.load_constant_into("weight", destination));
  EXPECT_EQ(destination, (std::array<uint8_t, 4>{'d', 'a', 't', 'a'}));

  const std::optional<OwnedBytes> acquired =
      package.acquire_constant("tied_weight");
  ASSERT_TRUE(acquired);
  EXPECT_TRUE(std::ranges::equal(acquired->span(), destination));
  EXPECT_NO_THROW(package.verify());
}

TEST(PackageTest, LeavesPaddingOutOfItsConstants) {
  const TempPackage file(make_safetensors(
      R"({"weight":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"__padding__.0":{"dtype":"U8","shape":[4],"data_offsets":[4,8]},"bias":{"dtype":"I16","shape":[1],"data_offsets":[8,10]}})",
      std::string_view("data\0\0\0\0xy", 10)));
  const Package package = Package::load(file.path());

  EXPECT_EQ(
      package.keys(),
      (std::vector<std::string>{"bias", "tied_weight", "weight"}));
  EXPECT_EQ(package.owner_keys(), (std::vector<std::string>{"weight", "bias"}));
  EXPECT_EQ(package.constant_bytes(), 6);
  EXPECT_FALSE(package.constant_info("__padding__.0"));
}

TEST(PackageTest, RejectsStringMetadataInProgramWeights) {
  const TempPackage file(
      make_safetensors(R"({"__metadata__":{"format":"pt"}})", ""), {}, "{}");
  EXPECT_THROW(Package::load(file.path()), std::runtime_error);
}

TEST(PackageTest, RefusesAnAliasKeyNamingPadding) {
  const TempPackage file({}, {}, R"({"__padding__.0":"weight"})");
  EXPECT_THROW(Package::load(file.path()), std::runtime_error);
}

TEST(PackageTest, IgnoresSampleMembers) {
  const std::string index =
      R"({"version":"1.0","samples":[{"calls":[{"method":"forward","in":["samples[0].calls[0].in[0]"]}]}]})";
  const std::vector<uint8_t> data = make_safetensors(
      R"({"samples[0].calls[0].in[0]":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})",
      "in");
  const TempPackage file(
      {},
      {{"samples/golden/index.json", index},
       {"samples/golden/data.safetensors",
        std::string(data.begin(), data.end())}});
  const Package package = Package::load(file.path());

  EXPECT_EQ(package.owner_keys(), (std::vector<std::string>{"weight", "bias"}));
  EXPECT_FALSE(package.constant_info("samples[0].calls[0].in[0]"));
  EXPECT_NO_THROW(package.verify());
}

TEST(PackageTest, ReadsMetadataByName) {
  const TempPackage file(
      {},
      {{kMetadataEntry,
        R"({"get_n_caches":2,"get_windows":[0,4096],"arch":"llama","tied":true,"temperature":0.3})"}});
  const Package package = Package::load(file.path());

  EXPECT_EQ(package.metadata_int("get_n_caches"), 2);
  EXPECT_EQ(
      package.metadata_ints("get_windows"), (std::vector<int64_t>{0, 4096}));
  EXPECT_EQ(package.metadata_int("missing"), std::nullopt);
  EXPECT_EQ(package.metadata_ints("missing"), std::nullopt);
  EXPECT_THROW(package.metadata_int("get_windows"), std::runtime_error);
  EXPECT_THROW(package.metadata_ints("get_n_caches"), std::runtime_error);
  EXPECT_THROW(package.metadata_int("arch"), std::runtime_error);
  EXPECT_THROW(package.metadata_int("tied"), std::runtime_error);
  EXPECT_EQ(package.metadata_double("temperature"), 0.3);
  EXPECT_EQ(package.metadata_double("get_n_caches"), 2.0);
  EXPECT_EQ(package.metadata_double("missing"), std::nullopt);
  EXPECT_THROW(package.metadata_double("arch"), std::runtime_error);
  EXPECT_THROW(package.metadata_double("tied"), std::runtime_error);
  EXPECT_THROW(package.metadata_double("get_windows"), std::runtime_error);
  EXPECT_NO_THROW(package.verify());

  const TempPackage none;
  EXPECT_EQ(
      Package::load(none.path()).metadata_double("temperature"), std::nullopt);
  EXPECT_EQ(
      Package::load(none.path()).metadata_int("get_n_caches"), std::nullopt);
  EXPECT_EQ(Package::load(none.path()).metadata_string("arch"), std::nullopt);
  EXPECT_EQ(Package::load(none.path()).metadata_strings("taps"), std::nullopt);
}

// Strings and lists of strings read back as written, in order; empty ones
// are values too, and nothing converts to a string.
TEST(PackageTest, ReadsStringMetadata) {
  const TempPackage file(
      {},
      {{kMetadataEntry,
        R"({"arch":"llama","none":"","taps":["blk.2.inp","blk.14.inp"],)"
        R"("empty":[],"mixed":["a",1],"n":2,"tied":true})"}});
  const Package package = Package::load(file.path());

  EXPECT_EQ(package.metadata_string("arch"), "llama");
  EXPECT_EQ(package.metadata_string("none"), "");
  EXPECT_EQ(
      package.metadata_strings("taps"),
      (std::vector<std::string>{"blk.2.inp", "blk.14.inp"}));
  EXPECT_EQ(package.metadata_strings("empty"), std::vector<std::string>{});
  EXPECT_EQ(package.metadata_string("missing"), std::nullopt);
  EXPECT_EQ(package.metadata_strings("missing"), std::nullopt);
  EXPECT_THROW(package.metadata_string("n"), std::runtime_error);
  EXPECT_THROW(package.metadata_string("tied"), std::runtime_error);
  EXPECT_THROW(package.metadata_string("taps"), std::runtime_error);
  EXPECT_THROW(package.metadata_strings("arch"), std::runtime_error);
  EXPECT_THROW(package.metadata_strings("mixed"), std::runtime_error);
}

// Booleans read back as written; nothing else converts to one.
TEST(PackageTest, ReadsBooleanMetadata) {
  const TempPackage file(
      {},
      {{kMetadataEntry,
        R"({"vision.includes_projection":true,"off":false,"one":1,)"
        R"("text":"true","list":[true]})"}});
  const Package package = Package::load(file.path());

  EXPECT_EQ(package.metadata_bool("vision.includes_projection"), true);
  EXPECT_EQ(package.metadata_bool("off"), false);
  EXPECT_EQ(package.metadata_bool("missing"), std::nullopt);
  EXPECT_THROW(package.metadata_bool("one"), std::runtime_error);
  EXPECT_THROW(package.metadata_bool("text"), std::runtime_error);
  EXPECT_THROW(package.metadata_bool("list"), std::runtime_error);
  const TempPackage none;
  EXPECT_EQ(Package::load(none.path()).metadata_bool("off"), std::nullopt);
}

TEST(PackageTest, RejectsMalformedMetadata) {
  for (const std::string metadata :
       {R"([1])",
        R"({"nested":[[1]]})",
        R"({"object":{"a":1}})",
        R"({"":1})",
        R"({"null":null})",
        "{"}) {
    const TempPackage file({}, {{kMetadataEntry, metadata}});
    EXPECT_THROW(Package::load(file.path()), std::runtime_error) << metadata;
  }
  const TempPackage huge(
      {}, {{kMetadataEntry, R"({"n":18446744073709551615})"}});
  EXPECT_THROW(
      Package::load(huge.path()).metadata_int("n"), std::runtime_error);
}

TEST(PackageTest, ReportsMissingConstantsAndWrongDestinations) {
  const TempPackage file;
  const Package package = Package::load(file.path());

  EXPECT_EQ(package.constant_info("missing"), std::nullopt);
  EXPECT_EQ(package.acquire_constant("missing"), std::nullopt);
  std::array<uint8_t, 1> destination{};
  EXPECT_FALSE(package.load_constant_into("missing", destination));
  EXPECT_THROW(
      package.load_constant_into("weight", destination), std::runtime_error);
}

TEST(PackageTest, SupportsCallerOwnedArchiveBytes) {
  const TempPackage file;
  Package package = Package::load(file.path());
  package = Package::load(OwnedBytes::from_file(file.path(), false));

  const std::optional<OwnedBytes> weight = package.acquire_constant("weight");
  ASSERT_TRUE(weight);
  EXPECT_TRUE(std::ranges::equal(
      weight->span(), (std::array<uint8_t, 4>{'d', 'a', 't', 'a'})));
}

TEST(PackageTest, ViewsConstantsInPlace) {
  const TempPackage file;
  std::optional<OwnedBytes> view;
  {
    const Package package =
        Package::load(OwnedBytes::from_file(file.path(), false));
    EXPECT_EQ(package.view_constant("missing"), std::nullopt);
    view = package.view_constant("tied_weight");
  }
  ASSERT_TRUE(view);
  EXPECT_FALSE(view->is_mapped());
  EXPECT_TRUE(std::ranges::equal(
      view->span(), (std::array<uint8_t, 4>{'d', 'a', 't', 'a'})));

  const Package mapped = Package::load(file.path());
  const std::optional<OwnedBytes> bias = mapped.view_constant("bias");
#if defined(_WIN32)
  EXPECT_EQ(bias, std::nullopt);
#else
  ASSERT_TRUE(bias);
  EXPECT_TRUE(bias->is_mapped());
  EXPECT_TRUE(
      std::ranges::equal(bias->span(), (std::array<uint8_t, 2>{'x', 'y'})));
#endif
}

TEST(PackageTest, RejectsOversizedSafeTensorsHeaderBeforeReadingIt) {
  std::vector<uint8_t> tensors(sizeof(uint64_t));
  const uint64_t header_size = detail::kMaxJsonBytes + 1;
  std::memcpy(tensors.data(), &header_size, sizeof(header_size));
  const TempPackage file(std::move(tensors));

  EXPECT_THROW(Package::load(file.path()), ResourceLimitError);
}
// metadata.json importing each of `keys` from the base name beside it.
std::string imports_metadata(
    const std::vector<std::string>& keys,
    const std::vector<std::string>& names) {
  std::string out = "{";
  for (size_t i = 0; i < keys.size(); ++i) {
    out += (i == 0 ? "\"import." : ",\"import.") + keys[i] + "\":\"" +
        names[i] + "\"";
  }
  return out + "}";
}

// A package storing "own", aliased as "own2", whose `metadata` lists its
// imports, by default "embed" of its base's token_embd.weight.
class DraftPackage {
 public:
  explicit DraftPackage(
      const std::string& metadata =
          imports_metadata({"embed"}, {"token_embd.weight"}))
      : file_(
            make_safetensors(
                R"({"own":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})",
                "zz"),
            {{kMetadataEntry, metadata}},
            R"({"own2":"own"})") {}

  Package load() const {
    return Package::load(file_.path());
  }

 private:
  TempPackage file_;
};

TEST(PackageTest, ReadsBoundImportsFromTheirBase) {
  const TempPackage base_file;
  const DraftPackage draft_file;
  const auto base =
      std::make_shared<const Package>(Package::load(base_file.path()));
  Package draft = draft_file.load();
  ASSERT_EQ(draft.imports().size(), 1);
  ASSERT_NE(draft.find_import("embed"), nullptr);
  EXPECT_EQ(draft.find_import("embed")->base_name, "token_embd.weight");
  EXPECT_EQ(draft.find_import("own"), nullptr);
  EXPECT_FALSE(draft.import_bound("embed"));
  EXPECT_EQ(draft.import_source("embed"), std::nullopt);
  std::array<uint8_t, 4> destination{};
  EXPECT_EQ(draft.constant_info("embed"), std::nullopt);
  EXPECT_EQ(draft.acquire_constant("embed"), std::nullopt);
  EXPECT_EQ(draft.view_constant("embed"), std::nullopt);
  EXPECT_FALSE(draft.load_constant_into("embed", destination));

  draft.bind_import("embed", base, "tied_weight");

  EXPECT_TRUE(draft.import_bound("embed"));
  EXPECT_EQ(draft.import_source("embed")->base, base.get());
  EXPECT_EQ(draft.import_source("embed")->key, "tied_weight");
  EXPECT_EQ(draft.import_source("own"), std::nullopt);
  const std::optional<ConstantInfo> info = draft.constant_info("embed");
  ASSERT_TRUE(info);
  EXPECT_EQ(info->package_id, base->constant_info("weight")->package_id);
  EXPECT_EQ(info->dtype, kByte);
  EXPECT_EQ(*info->sizes, (std::vector<int64_t>{4}));
  EXPECT_EQ(info->nbytes, 4);
  EXPECT_EQ(info->owner, "embed");
  const std::array<uint8_t, 4> data{'d', 'a', 't', 'a'};
  EXPECT_TRUE(draft.load_constant_into("embed", destination));
  EXPECT_EQ(destination, data);
  EXPECT_TRUE(
      std::ranges::equal(draft.acquire_constant("embed")->span(), data));
#if !defined(_WIN32)
  const std::optional<OwnedBytes> view = draft.view_constant("embed");
  ASSERT_TRUE(view);
  EXPECT_TRUE(view->is_mapped());
  EXPECT_EQ(view->span().data(), base->view_constant("weight")->span().data());
#endif
  EXPECT_EQ(draft.owner_keys(), std::vector<std::string>{"own"});
  EXPECT_EQ(draft.constant_info("own2")->owner, "own");
}

// Two keys may import one base name, as a tied head does; a key is the
// whole name after the prefix, dots and slashes included.
TEST(PackageTest, ReadsImportsSharingABaseName) {
  const DraftPackage draft_file(imports_metadata(
      {"draft_forward/embed.weight", "head.weight"},
      {"token_embd.weight", "token_embd.weight"}));
  const Package draft = draft_file.load();
  ASSERT_EQ(draft.imports().size(), 2);
  EXPECT_EQ(draft.imports()[0].data_key, "draft_forward/embed.weight");
  EXPECT_EQ(draft.imports()[1].data_key, "head.weight");
  EXPECT_EQ(draft.imports()[1].base_name, "token_embd.weight");
}

TEST(PackageTest, RefusesMalformedImports) {
  for (const std::string& metadata : {
           std::string(R"({"import.":"token_embd.weight"})"),
           std::string(R"({"import.embed":""})"),
           std::string(R"({"import.embed":1})"),
           std::string(R"({"import.embed":true})"),
           std::string(R"({"import.embed":["token_embd.weight"]})"),
           std::string(R"({"import.embed":"a","import.embed":"b"})"),
           imports_metadata({"own"}, {"token_embd.weight"}),
           imports_metadata({"own2"}, {"token_embd.weight"}),
           imports_metadata({"__metadata__"}, {"token_embd.weight"}),
           imports_metadata({"__padding__.0"}, {"token_embd.weight"}),
       }) {
    SCOPED_TRACE(metadata);
    const DraftPackage draft_file(metadata);
    EXPECT_THROW(draft_file.load(), std::runtime_error);
  }
}

TEST(PackageTest, RefusesBindingAnythingButAnImportToAStoredBaseConstant) {
  const TempPackage base_file;
  const DraftPackage draft_file;
  const DraftPackage chained_file(
      imports_metadata({"own3"}, {"token_embd.weight"}));
  const auto base =
      std::make_shared<const Package>(Package::load(base_file.path()));
  const auto importing = std::make_shared<const Package>(chained_file.load());
  auto draft = std::make_shared<Package>(draft_file.load());

  EXPECT_THROW(
      draft->bind_import("own", base, "weight"), std::invalid_argument);
  EXPECT_THROW(
      draft->bind_import("embed", nullptr, "weight"), std::invalid_argument);
  EXPECT_THROW(
      draft->bind_import("embed", draft, "own"), std::invalid_argument);
  EXPECT_THROW(
      draft->bind_import("embed", base, "missing"), std::invalid_argument);
  EXPECT_THROW(
      draft->bind_import("embed", importing, "own3"), std::invalid_argument);
  EXPECT_FALSE(draft->import_bound("embed"));
  draft->bind_import("embed", base, "weight");
  EXPECT_THROW(
      draft->bind_import("embed", base, "weight"), std::invalid_argument);
}
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn
