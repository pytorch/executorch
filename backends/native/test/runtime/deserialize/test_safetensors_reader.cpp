// Copyright (c) Meta Platforms, Inc. and affiliates.
// All rights reserved.
//
// This source code is licensed under the BSD-style license found in the
// LICENSE file in the root directory of this source tree.

#include <executorch/backends/native/runtime/deserialize/SafeTensorsReader.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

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

// cppcheck-suppress-begin syntaxError
TEST(SafeTensorsReaderTest, ReadsIndexAndPayloadsInHeaderOrder) {
  const std::vector<uint8_t> bytes = make_safetensors(
      R"({"second":{"dtype":"U8","shape":[2],"data_offsets":[4,6]},"__metadata__":{},"first":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
      "abcdXY");

  const SafeTensorsReader reader = SafeTensorsReader::open(bytes);

  EXPECT_EQ(reader.names(), (std::vector<std::string>{"second", "first"}));
  ASSERT_NE(reader.find("first"), nullptr);
  EXPECT_EQ(reader.find("first")->dtype, kFloat);
  EXPECT_EQ(reader.find("first")->sizes, (std::vector<int64_t>{1}));
  EXPECT_EQ(reader.find("first")->offset, 0);
  EXPECT_EQ(reader.find("first")->nbytes, 4);
  EXPECT_EQ(reader.total_bytes(), 6);
  EXPECT_EQ(reader.find("missing"), nullptr);
}

TEST(SafeTensorsReaderTest, SkipsPaddingEntries) {
  const std::vector<uint8_t> bytes = make_safetensors(
      R"({"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]},"__padding__.0":{"dtype":"U8","shape":[5],"data_offsets":[3,8]}})",
      std::string_view("abc\0\0\0\0\0wxyz", 12));

  const SafeTensorsReader reader = SafeTensorsReader::open(bytes);

  EXPECT_EQ(reader.names(), (std::vector<std::string>{"a", "b"}));
  EXPECT_EQ(reader.find("__padding__.0"), nullptr);
  ASSERT_NE(reader.find("b"), nullptr);
  EXPECT_EQ(reader.find("b")->offset, 8);
  EXPECT_EQ(reader.total_bytes(), 7);
}

TEST(SafeTensorsReaderTest, RejectsPaddingThatIsNotAU8Vector) {
  for (
      const char* header :
      {R"({"__padding__.0":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})",
       R"({"__padding__.0":{"dtype":"U8","shape":[2,2],"data_offsets":[0,4]}})"}) {
    EXPECT_THROW(
        SafeTensorsReader::open(make_safetensors(header, "abcd")),
        std::runtime_error)
        << header;
  }
}

TEST(SafeTensorsReaderTest, RejectsPaddingOverlappingATensor) {
  EXPECT_THROW(
      SafeTensorsReader::open(make_safetensors(
          R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"__padding__.0":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}})",
          "abcd")),
      std::runtime_error);
}

TEST(SafeTensorsReaderTest, RejectsNonEmptyMetadata) {
  EXPECT_THROW(
      SafeTensorsReader::open(
          make_safetensors(R"({"__metadata__":{"source":"test"}})", "")),
      std::runtime_error);
}

TEST(SafeTensorsReaderTest, RejectsMalformedStandaloneMetadata) {
  for (const char* metadata : {R"([])", R"({"epoch":300})"}) {
    EXPECT_THROW(
        SafeTensorsReader::open(
            make_safetensors(
                std::string(R"({"__metadata__":)") + metadata + "}", ""),
            SafeTensorsReader::Format::Standalone),
        std::runtime_error)
        << metadata;
  }
}

TEST(SafeTensorsReaderTest, ReadsHeaderWithoutPayload) {
  const std::string header =
      R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})";
  const SafeTensorsReader reader = SafeTensorsReader::open_header(
      ByteSpan(reinterpret_cast<const uint8_t*>(header.data()), header.size()),
      2);

  ASSERT_NE(reader.find("x"), nullptr);
  EXPECT_EQ(reader.find("x")->nbytes, 2);
}

TEST(SafeTensorsReaderTest, RejectsDuplicateTensorName) {
  const auto bytes = make_safetensors(
      R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},)"
      R"("x":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})",
      "ab");

  try {
    SafeTensorsReader::open(bytes, SafeTensorsReader::Format::Standalone);
    FAIL() << "expected a duplicate tensor name error";
  } catch (const std::runtime_error& error) {
    EXPECT_STREQ(error.what(), "json: duplicate object key: x");
  }
}

TEST(SafeTensorsReaderTest, RejectsUnindexedStandalonePayloadBytes) {
  for (
      const char* header : {
          R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}})",
          R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"y":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}})",
          R"({"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}})",
      }) {
    EXPECT_THROW(
        SafeTensorsReader::open(
            make_safetensors(header, "abc"),
            SafeTensorsReader::Format::Standalone),
        std::runtime_error)
        << header;
  }
}

TEST(SafeTensorsReaderTest, ValidatesPackedStandaloneDtypes) {
  const auto bytes = make_safetensors(
      R"({"packed":{"dtype":"F6_E2M3","shape":[4],"data_offsets":[0,3]},"x":{"dtype":"F32","shape":[],"data_offsets":[3,7]}})",
      "abcdefg");
  const auto reader =
      SafeTensorsReader::open(bytes, SafeTensorsReader::Format::Standalone);
  EXPECT_EQ(reader.total_bytes(), 7);
  ASSERT_NE(reader.find("x"), nullptr);
  EXPECT_EQ(reader.find("x")->dtype, kFloat);
  EXPECT_THROW(reader.find("packed"), std::runtime_error);
  EXPECT_THROW(SafeTensorsReader::open(bytes), std::runtime_error);
}

TEST(SafeTensorsReaderTest, RejectsInvalidStandaloneSiblingDtypesAndSizes) {
  for (const char* sibling : {
           R"({"dtype":"UNKNOWN","shape":[1],"data_offsets":[1,2]})",
           R"({"dtype":"F8_E5M2","shape":[2],"data_offsets":[1,2]})",
           R"({"dtype":"F4","shape":[3],"data_offsets":[1,2]})",
       }) {
    const std::string header =
        std::string(
            R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"other":)") +
        sibling + "}";
    EXPECT_THROW(
        SafeTensorsReader::open(
            make_safetensors(header, "ab"),
            SafeTensorsReader::Format::Standalone),
        std::runtime_error)
        << sibling;
  }
}

TEST(SafeTensorsReaderTest, RejectsInvalidMetadata) {
  EXPECT_THROW(
      SafeTensorsReader::open(make_safetensors("[]", "")), std::runtime_error);
  EXPECT_THROW(
      SafeTensorsReader::open(make_safetensors(
          R"({"x":{"dtype":"U8","shape":[1.0],"data_offsets":[0,1]}})", "x")),
      std::runtime_error);
  EXPECT_THROW(
      SafeTensorsReader::open(make_safetensors(
          R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,2]}})", "x")),
      std::runtime_error);
}

TEST(SafeTensorsReaderTest, RejectsByteSizeOverflow) {
  EXPECT_THROW(
      SafeTensorsReader::open(make_safetensors(
          R"({"x":{"dtype":"F64","shape":[2305843009213693952],"data_offsets":[0,0]}})",
          "")),
      std::runtime_error);
}
// cppcheck-suppress-end syntaxError

} // namespace
} // namespace ptn
