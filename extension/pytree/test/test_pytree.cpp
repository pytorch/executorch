/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/pytree/pytree.h>

#include <gtest/gtest.h>
#include <limits>
#include <string>

using ::executorch::extension::pytree::arr;
using ::executorch::extension::pytree::ContainerHandle;
using ::executorch::extension::pytree::from_str;
using ::executorch::extension::pytree::Key;
using ::executorch::extension::pytree::Kind;
using ::executorch::extension::pytree::unflatten;

using Leaf = int32_t;

TEST(PyTreeTest, ArrBasic) {
  arr<int> x(5);
  ASSERT_EQ(x.size(), 5);
  EXPECT_THROW(x.at(5), std::out_of_range);
  for (int ii = 0; ii < x.size(); ++ii) {
    x[ii] = 2 * ii;
  }
  int idx = 0;
  for (const auto item : x) {
    EXPECT_EQ(item, 2 * idx);
    ++idx;
  }
}

TEST(PyTreeTest, List) {
  Leaf items[2] = {11, 12};
  std::string spec = "L2#1#1($,$)";
  auto c = unflatten(spec, items);
  ASSERT_TRUE(c.isList());
  ASSERT_EQ(c.size(), 2);

  const auto& child0 = c[0];
  const auto& child1 = c[1];

  ASSERT_TRUE(child0.isLeaf());
  ASSERT_TRUE(child1.isLeaf());
  ASSERT_EQ(child0, 11);
  ASSERT_EQ(child1, 12);
}

TEST(PyTreeTest, Tuple) {
  std::string spec = "T1#1($)";
  Leaf items[1] = {11};
  auto c = unflatten(spec, items);
  ASSERT_TRUE(c.isTuple());
  ASSERT_EQ(c.size(), 1);

  const auto& child0 = c[0];

  ASSERT_TRUE(child0.isLeaf());
  ASSERT_EQ(child0, 11);
}

TEST(PyTreeTest, Dict) {
  std::string spec = "D2#1#1('key0':$,'key1':$)";
  Leaf items[2] = {11, 12};
  auto c = unflatten(spec, items);
  ASSERT_TRUE(c.isDict());
  ASSERT_EQ(c.size(), 2);

  const auto& key0 = c.key(0);
  const auto& key1 = c.key(1);

  ASSERT_TRUE(key0 == Key("key0"));
  ASSERT_TRUE(key1 == Key("key1"));

  const auto& child0 = c[0];
  const auto& child1 = c[1];
  ASSERT_TRUE(child0.isLeaf());
  ASSERT_TRUE(child1.isLeaf());
  ASSERT_EQ(child0, 11);
  ASSERT_EQ(child1, 12);

  const auto& ckey0 = c.at("key0");
  ASSERT_EQ(child0, ckey0);

  ASSERT_EQ(c.at("key0"), 11);
  ASSERT_EQ(c.at("key1"), 12);
}

TEST(PyTreeTest, Leaf) {
  std::string spec = "$";
  Leaf items[2] = {11};
  auto c = unflatten(spec, items);
  ASSERT_TRUE(c.isLeaf());
  ASSERT_EQ(c, 11);
}

TEST(PyTreeTest, DictWithList) {
  std::string spec = "D2#2#1('key0':L2#1#1($,$),'key1':$)";
  Leaf items[3] = {11, 12, 13};
  auto c = unflatten(spec, items);
  ASSERT_TRUE(c.isDict());
  ASSERT_EQ(c.size(), 2);

  const auto& key0 = c.key(0);
  const auto& key1 = c.key(1);

  ASSERT_TRUE(key0 == Key("key0"));
  ASSERT_TRUE(key1 == Key("key1"));

  const auto& child1 = c[1];
  ASSERT_TRUE(child1.isLeaf());
  ASSERT_EQ(child1, 13);

  const auto& list = c[0];
  ASSERT_TRUE(list.isList());
  ASSERT_EQ(list.size(), 2);

  const auto& list_child0 = list[0];
  const auto& list_child1 = list[1];

  ASSERT_TRUE(list_child0.isLeaf());
  ASSERT_TRUE(list_child1.isLeaf());

  ASSERT_EQ(list_child0, 11);
  ASSERT_EQ(list_child1, 12);
}

TEST(PyTreeTest, DictKeysStrInt) {
  std::string spec = "D4#1#1#1#1('key0':$,1:$,23:$,123:$)";
  Leaf items[4] = {11, 12, 13, 14};
  auto c = unflatten(spec, items);
  ASSERT_TRUE(c.isDict());
  ASSERT_EQ(c.size(), 4);

  const auto& key0 = c.key(0);
  const auto& key1 = c.key(1);

  ASSERT_TRUE(key0 == Key("key0"));
  ASSERT_TRUE(key1 == Key(1));

  const auto& child0 = c[0];
  const auto& child1 = c[1];
  ASSERT_TRUE(child0.isLeaf());
  ASSERT_TRUE(child1.isLeaf());
  ASSERT_EQ(child0, 11);
  ASSERT_EQ(child1, 12);

  const auto& ckey0 = c.at("key0");
  ASSERT_EQ(child0, ckey0);

  ASSERT_EQ(c.at(1), 12);
  ASSERT_EQ(c.at(23), 13);
  ASSERT_EQ(c.at(123), 14);
}

TEST(pytree, FlattenDict) {
  Leaf items[3] = {11, 12, 13};
  auto c = ContainerHandle<Leaf>(Kind::Dict, 3);
  c[0] = &items[0];
  c[1] = &items[1];
  c[2] = &items[2];
  c.key(0) = 0;
  c.key(1) = Key("key_1");
  c.key(2) = Key("key_2");
  auto p = flatten(c);
  const auto& leaves = p.first;
  ASSERT_EQ(leaves.size(), 3);
  for (size_t i = 0; i < 3; ++i) {
    ASSERT_EQ(*leaves[i], items[i]);
  }
}

TEST(pytree, FlattenNestedDict) {
  Leaf items[5] = {11, 12, 13, 14, 15};
  auto c = ContainerHandle<Leaf>(Kind::Dict, 3);
  auto c2 = ContainerHandle<Leaf>(Kind::Dict, 3);
  c2[0] = &items[2];
  c2[1] = &items[3];
  c2[2] = &items[4];
  c2.key(0) = Key("c2_key_0");
  c2.key(1) = Key("c2_key_1");
  c2.key(2) = Key("c2_key_2");

  c[0] = &items[0];
  c[1] = &items[1];
  c[2] = std::move(c2);
  c.key(0) = 0;
  c.key(1) = Key("key_1");
  c.key(2) = Key("key_2");

  auto p = flatten(c);
  const auto& leaves = p.first;
  ASSERT_EQ(leaves.size(), 5);
  for (size_t i = 0; i < 5; ++i) {
    ASSERT_EQ(*leaves[i], items[i]);
  }
}

TEST(pytree, EmptySpec) {
  Leaf items[1] = {9};
  EXPECT_THROW(unflatten("", items), std::out_of_range);
}

TEST(pytree, BoundsCheckListLayout) {
  // Malformed: layout one child, have two
  std::string spec = "L1#1($,$)";
  Leaf items[2] = {11, 12};
  EXPECT_THROW(unflatten(spec, items), std::out_of_range);
}

TEST(pytree, BoundsCheckDictLayout) {
  // Malformed: layout one child, have two.
  std::string spec = "D1#1('key0':$,'key1':$)";
  Leaf items[2] = {11, 12};
  EXPECT_THROW(unflatten(spec, items), std::out_of_range);
}

static void expect_invalid_spec(const char* spec, const char* message) {
  try {
    from_str(spec);
    FAIL() << "Expected std::invalid_argument for " << spec;
  } catch (const std::invalid_argument& e) {
    EXPECT_STREQ(e.what(), message) << spec;
  }
}

TEST(pytree, RejectsInvalidStructure) {
  expect_invalid_spec("T1#-1($)", "expected a number at pytree offset 3");
  expect_invalid_spec("D1#1(-:$)", "expected a number at pytree offset 6");
  expect_invalid_spec("T1#1()", "expected a node at pytree offset 5");
  expect_invalid_spec("X0()", "expected a node at pytree offset 0");

  for (const auto* spec : {
           "T0()junk",
           "$$",
           "T1#0()",
           "T1($)",
           "T2#1#1($;$)",
           "L1#1#1($)",
           "T0($)",
           "D1#1('key'=$)",
       }) {
    EXPECT_THROW(from_str(spec), std::invalid_argument) << spec;
  }
  EXPECT_THROW(from_str("C(Point)1#1($)"), std::invalid_argument);
}

TEST(pytree, RejectsTruncatedInput) {
  for (const auto* spec :
       {"T", "T1#", "T2()", "D1#1('key':$", "D1#1('key:$)"}) {
    EXPECT_THROW(from_str(spec), std::out_of_range) << spec;
  }
}

TEST(pytree, ChecksEachChildLeafCount) {
  expect_invalid_spec(
      "T1#2($)",
      "incorrect pytree leaf count at offsets [5, 6), declared 2, actual 1");
  EXPECT_THROW(from_str("D2#0#2('a':$,'b':$)"), std::invalid_argument);
  // Trusting the inner list's count would make 'b' reuse the first leaf.
  expect_invalid_spec(
      "D2#1#1('a':L1#0($),'b':$)",
      "incorrect pytree leaf count at offsets [16, 17), declared 0, actual 1");
  expect_invalid_spec(
      "T1#1(L0())",
      "incorrect pytree leaf count at offsets [5, 9), declared 1, actual 0");
}

TEST(pytree, RejectsImpossibleLayoutBeforeAllocation) {
  const auto count = std::to_string(std::numeric_limits<size_t>::max());
  EXPECT_THROW(from_str("T" + count + "()"), std::out_of_range);
}

TEST(pytree, ChecksNumberBounds) {
  const std::string spec = "D2#1#1(-2147483648:$,2147483647:$)";
  EXPECT_EQ(to_str(from_str(spec)), spec);
  EXPECT_THROW(from_str("T18446744073709551616()"), std::out_of_range);
  EXPECT_THROW(from_str("D1#1(2147483648:$)"), std::out_of_range);
  EXPECT_THROW(from_str("D1#1(-2147483649:$)"), std::out_of_range);
}

TEST(pytree, NestedContainersPreserveLeafOffsets) {
  const std::string spec = "T3#0#2#1(L0(),D2#1#1('a,(b)':N1#1($),-1:$),$)";
  const auto tree = from_str(spec);
  EXPECT_EQ(tree.leaves_num(), 3);
  EXPECT_EQ(to_str(tree), spec);
  Leaf items[] = {11, 22, 33};
  const auto result = unflatten(tree, items);
  EXPECT_EQ(result[1].at("a,(b)")[0].leaf(), 11);
  EXPECT_EQ(result[1].at(-1).leaf(), 22);
  EXPECT_EQ(result[2].leaf(), 33);
}

TEST(pytree, DeepNesting) {
  std::string spec = "$";
  for (int i = 0; i < 64; ++i) {
    spec = "T1#1(" + spec + ")";
  }
  EXPECT_EQ(to_str(from_str(spec)), spec);
  EXPECT_THROW(from_str("T1#1(" + spec + ")"), std::invalid_argument);
}
