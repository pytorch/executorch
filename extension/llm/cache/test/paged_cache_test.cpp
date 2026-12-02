/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/extension/llm/cache/cache_registry.h>
#include <executorch/extension/llm/cache/paged_cache.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <vector>

using namespace ::executorch::extension::llm::cache;

namespace {

constexpr int P = kPageTokens;

CacheGeometry geometry_of(int flat_layers, int ring_layers, int window) {
  CacheGeometry geometry;
  for (int i = 0; i < flat_layers; ++i) {
    geometry.layers.push_back({{LayerPolicy::Kind::Flat, 0}, 2, 8});
  }
  for (int i = 0; i < ring_layers; ++i) {
    geometry.layers.push_back({{LayerPolicy::Kind::Ring, window}, 2, 8});
  }
  return geometry;
}

CacheConfig config_of(
    int capacity,
    int max_seqs,
    int max_write,
    std::optional<int> rollback = std::nullopt) {
  CacheConfig cfg{};
  cfg.capacity = capacity;
  cfg.kv_dtype = 15;
  cfg.max_seqs = max_seqs;
  cfg.max_write = max_write;
  cfg.rollback_margin = rollback;
  return cfg;
}

// A device the test owns: each group's storage as one value per slot, and the
// page tables as the byte layer would have uploaded them -- only through the
// dirty entries, so a missed dirty entry shows up as a stale read.
class Device {
 public:
  explicit Device(const PagedCache& cache) : cache_(cache) {
    for (const PageGroup group : {PageGroup::Global, PageGroup::Ring}) {
      const PagedShape& shape = cache.shape();
      if (!shape.has(group)) {
        continue;
      }
      const int g = static_cast<int>(group);
      slots_[g].assign(static_cast<size_t>(shape.max_pages(group)) * P, -1);
      tables_[g].assign(
          static_cast<size_t>(shape.table_rows()) * shape.table_width(group),
          0);
    }
  }

  // The single H2D the byte layer issues per step, plus a check that the
  // dirty entries alone reproduce the cache's table.
  void upload(PagedCache& cache) {
    for (const PageGroup group : {PageGroup::Global, PageGroup::Ring}) {
      if (!cache.shape().has(group)) {
        continue;
      }
      const int g = static_cast<int>(group);
      const int32_t* table = cache.table(group);
      for (const int32_t flat : cache.dirty(group)) {
        tables_[g][flat] = table[flat];
      }
      cache.clear_dirty(group);
      ASSERT_TRUE(std::equal(tables_[g].begin(), tables_[g].end(), table))
          << "dirty entries missed a table change in group " << g;
    }
  }

  void copy(const PagedCopy& copy) {
    auto& slots = slots_[static_cast<int>(copy.group)];
    ASSERT_GT(copy.src, 0);
    ASSERT_GT(copy.dst, 0);
    ASSERT_LE(copy.rows, P);
    std::copy(
        slots.begin() + int64_t{copy.src} * P,
        slots.begin() + int64_t{copy.src} * P + copy.rows,
        slots.begin() + int64_t{copy.dst} * P);
  }

  int32_t page(PageGroup group, int row, int position) const {
    const PagedShape& shape = cache_.shape();
    const int width = shape.table_width(group);
    const int l = position / P;
    const int column = group == PageGroup::Ring ? l % width : l;
    return tables_[static_cast<int>(group)]
                  [static_cast<size_t>(row) * width + column];
  }

  // What the graph does with a token: write its slot in every group.
  void write(int row, int position, int64_t value) {
    for (const PageGroup group : {PageGroup::Global, PageGroup::Ring}) {
      if (!cache_.shape().has(group)) {
        continue;
      }
      const int32_t page = this->page(group, row, position);
      slots_[static_cast<int>(group)]
            [static_cast<size_t>(page) * P + position % P] = value;
    }
  }

  int64_t read(PageGroup group, int row, int position) const {
    const int32_t page = this->page(group, row, position);
    return slots_[static_cast<int>(group)]
                 [static_cast<size_t>(page) * P + position % P];
  }

 private:
  const PagedCache& cache_;
  std::vector<int64_t> slots_[kPageGroups];
  std::vector<int32_t> tables_[kPageGroups];
};

// The dense reference: each live sequence as the values at its positions,
// and the ring retention the contract promises (pages wholly below the
// window plus rollback margin go once a step ends).
struct Reference {
  struct Seq {
    std::vector<int64_t> values;
    int ring_floor_page = 0;
  };
  std::map<int32_t, Seq> seqs;
  PagedShape shape;

  void release(Seq& seq) const {
    if (!shape.has_ring) {
      return;
    }
    const int floor =
        static_cast<int>(seq.values.size()) - shape.window + 1 - shape.rollback;
    if (floor > 0) {
      seq.ring_floor_page = std::max(seq.ring_floor_page, floor / P);
    }
  }
  bool retains(const Seq& seq, int position) const {
    return !shape.has_ring || position == 0 ||
        std::max(0, position - shape.window + 1) / P >= seq.ring_floor_page;
  }
};

void check_state(PagedCache& cache, Device& device, const Reference& ref) {
  device.upload(cache);
  const PagedShape& shape = cache.shape();
  ASSERT_EQ(cache.live_sequences(), static_cast<int>(ref.seqs.size()));
  std::map<int32_t, int> refs[kPageGroups];
  for (const auto& [id, seq] : ref.seqs) {
    const int len = static_cast<int>(seq.values.size());
    ASSERT_EQ(cache.pos(id), len) << "seq " << id;
    if (shape.has_global) {
      for (int p = 0; p < len; ++p) {
        ASSERT_GT(device.page(PageGroup::Global, id, p), 0);
        ASSERT_EQ(device.read(PageGroup::Global, id, p), seq.values[p])
            << "global seq " << id << " position " << p;
      }
    }
    if (shape.has_ring) {
      for (int p = std::max(0, len - shape.window + 1); p < len; ++p) {
        ASSERT_GT(device.page(PageGroup::Ring, id, p), 0);
        ASSERT_EQ(device.read(PageGroup::Ring, id, p), seq.values[p])
            << "ring seq " << id << " position " << p;
      }
      ASSERT_EQ(cache.retained_from(id) <= len, true);
    }
    for (const PageGroup group : {PageGroup::Global, PageGroup::Ring}) {
      if (!shape.has(group)) {
        continue;
      }
      for (const int32_t page : cache.pages_of(id, group)) {
        if (page > 0) {
          ++refs[static_cast<int>(group)][page];
        }
      }
    }
  }
  for (const PageGroup group : {PageGroup::Global, PageGroup::Ring}) {
    if (!shape.has(group)) {
      continue;
    }
    const int g = static_cast<int>(group);
    // Refcounts are exactly the holders, and every held page is handed out.
    for (int32_t page = 0; page < cache.extent(group); ++page) {
      const auto it = refs[g].find(page);
      ASSERT_EQ(
          cache.refcount(group, page), it == refs[g].end() ? 0 : it->second)
          << "group " << g << " page " << page;
    }
    ASSERT_EQ(cache.live_pages(group), static_cast<int>(refs[g].size()));
    ASSERT_LE(cache.extent(group), shape.max_pages(group));
    // The padding row stays on the scratch page.
    for (int column = 0; column < shape.table_width(group); ++column) {
      ASSERT_EQ(
          cache.table(group)
              [static_cast<size_t>(shape.max_seqs) * shape.table_width(group) +
               column],
          0);
    }
  }
}

struct FuzzParams {
  int flat_layers;
  int ring_layers;
  int window;
  int capacity;
  int max_seqs;
  int max_write;
  std::optional<int> rollback;
  bool limit_pages;
};

void fuzz(const FuzzParams& params, uint32_t seed, int ops) {
  SCOPED_TRACE(::testing::Message() << "seed " << seed);
  std::mt19937 rng(seed);
  const auto geometry =
      geometry_of(params.flat_layers, params.ring_layers, params.window);
  const auto cfg = config_of(
      params.capacity, params.max_seqs, params.max_write, params.rollback);
  ASSERT_TRUE(paged_shape(geometry, cfg).has_value());
  PagedCache cache(geometry, cfg);
  Device device(cache);
  Reference ref;
  ref.shape = cache.shape();
  const PagedShape& shape = cache.shape();
  int64_t next_value = 1;
  auto uniform = [&](int lo, int hi) {
    return std::uniform_int_distribution<int>(lo, hi)(rng);
  };
  // Well-formed step attempts (placed, refused for pages, or dropped), and
  // those placed.
  int steps = 0;
  int placed_steps = 0;
  // A clone of `parent` up to `keep` positions, as the reference sees it.
  auto add_clone = [&](const Reference::Seq& parent, int keep, int32_t id) {
    Reference::Seq child;
    child.values.assign(parent.values.begin(), parent.values.begin() + keep);
    child.ring_floor_page =
        std::min(parent.ring_floor_page, (keep + P - 1) / P);
    ref.release(child);
    ref.seqs[id] = child;
  };
  for (int op = 0; op < ops; ++op) {
    const int choice = uniform(0, 99);
    if (params.limit_pages && choice < 3) {
      // Pressure: cap the pools near what they hold, below their extent
      // (free ids past the cap must then wait), or lift the cap.
      for (const PageGroup group : {PageGroup::Global, PageGroup::Ring}) {
        if (shape.has(group)) {
          const int pick = uniform(0, 4);
          cache.set_page_limit(
              group,
              pick <= 1       ? shape.max_pages(group)
                  : pick <= 3 ? cache.extent(group) + uniform(0, 4)
                              : uniform(1, cache.extent(group)));
          // available() counts exactly the ids allocation may hand out.
          const int32_t limit = cache.page_limit(group);
          int free_below = 0;
          for (int32_t page = 1; page < std::min(cache.extent(group), limit);
               ++page) {
            free_below += cache.refcount(group, page) == 0 ? 1 : 0;
          }
          ASSERT_EQ(
              cache.available(group),
              free_below + std::max(0, limit - cache.extent(group)));
        }
      }
    } else if (choice < 6) {
      for (const PageGroup group : {PageGroup::Global, PageGroup::Ring}) {
        if (shape.has(group)) {
          const int32_t before = cache.extent(group);
          const int32_t after = cache.trim(group);
          ASSERT_LE(after, before);
          for (int32_t page = after; page < before; ++page) {
            ASSERT_EQ(cache.refcount(group, page), 0);
          }
        }
      }
    } else if (choice < 14) {
      const auto id = cache.seq_new();
      ASSERT_EQ(
          id.has_value(), static_cast<int>(ref.seqs.size()) < shape.max_seqs);
      if (id) {
        ASSERT_EQ(ref.seqs.count(*id), 0u);
        ref.seqs[*id] = {};
      }
    } else if (choice < 20 && !ref.seqs.empty()) {
      auto it = ref.seqs.begin();
      std::advance(it, uniform(0, static_cast<int>(ref.seqs.size()) - 1));
      const int32_t id = it->first;
      ASSERT_TRUE(cache.seq_rm(id));
      ref.seqs.erase(it);
      ASSERT_FALSE(cache.seq_rm(id));
    } else if (choice < 32 && !ref.seqs.empty()) {
      auto it = ref.seqs.begin();
      std::advance(it, uniform(0, static_cast<int>(ref.seqs.size()) - 1));
      const int len = static_cast<int>(it->second.values.size());
      std::optional<int> upto;
      if (uniform(0, 3) != 0) {
        upto = uniform(0, 2) == 0
            ? uniform(0, len + 2)
            : std::max(0, len - uniform(0, shape.rollback + P));
      }
      // upto 0 (or a negative one) makes an empty clone; a source of length
      // 0 is refused.
      const int keep = std::max(0, std::min(upto.value_or(len), len));
      const bool expected = len > 0 && ref.retains(it->second, keep) &&
          static_cast<int>(ref.seqs.size()) < shape.max_seqs;
      const auto clone = cache.seq_clone(it->first, upto);
      ASSERT_EQ(clone.has_value(), expected)
          << "clone of " << it->first << " len " << len << " upto " << keep;
      if (clone) {
        add_clone(it->second, keep, *clone);
      }
    } else if (choice < 42 && !ref.seqs.empty()) {
      auto it = ref.seqs.begin();
      std::advance(it, uniform(0, static_cast<int>(ref.seqs.size()) - 1));
      const int len = static_cast<int>(it->second.values.size());
      const int target = uniform(0, 3) == 0
          ? uniform(0, len + 1)
          : std::max(0, len - uniform(0, shape.rollback + 2));
      const bool expected = target <= len && ref.retains(it->second, target);
      ASSERT_EQ(cache.rewind(it->first, target), expected)
          << "rewind " << it->first << " len " << len << " to " << target;
      if (expected) {
        // Positions dropped by the rewind no longer need retaining, so a
        // rewind to the start forgets every release.
        it->second.values.resize(target);
        it->second.ring_floor_page =
            std::min(it->second.ring_floor_page, (target + P - 1) / P);
      }
    } else if (!ref.seqs.empty()) {
      // A step: some sequences, one maybe split into two separate runs.
      std::vector<int32_t> live;
      for (const auto& [id, seq] : ref.seqs) {
        live.push_back(id);
      }
      std::shuffle(live.begin(), live.end(), rng);
      live.resize(uniform(1, static_cast<int>(live.size())));
      int budget = uniform(1, shape.max_write);
      std::vector<std::pair<int32_t, int>> counts;
      for (const int32_t id : live) {
        if (budget == 0) {
          break;
        }
        const int count = uniform(0, 2) == 0 ? uniform(1, budget)
                                             : uniform(1, std::min(budget, 3));
        counts.emplace_back(id, count);
        budget -= count;
      }
      std::vector<int32_t> step;
      std::vector<int32_t> tail;
      for (const auto& [id, count] : counts) {
        if (count > 1 && counts.size() > 1 && tail.empty() &&
            uniform(0, 2) == 0) {
          const int first = uniform(1, count - 1);
          step.insert(step.end(), first, id);
          tail.insert(tail.end(), count - first, id);
        } else {
          step.insert(step.end(), count, id);
        }
      }
      step.insert(step.end(), tail.begin(), tail.end());
      bool over_capacity = false;
      std::map<int32_t, int> totals;
      for (const auto& [id, count] : counts) {
        totals[id] += count;
      }
      for (const auto& [id, count] : totals) {
        if (static_cast<int>(ref.seqs[id].values.size()) + count >
            shape.capacity) {
          over_capacity = true;
        }
      }
      int runs = 0;
      for (size_t i = 0; i < step.size(); ++i) {
        runs += (i == 0 || step[i] != step[i - 1]) ? 1 : 0;
      }
      const bool malformed = over_capacity || runs > 2 * shape.max_seqs;
      const bool declared = cache.declare_step(step);
      if (malformed) {
        ASSERT_FALSE(declared);
        continue;
      }
      if (!declared) {
        // Only a pool at its limit may refuse a well-formed step.
        const auto need = cache.need(step);
        ASSERT_TRUE(need.has_value());
        bool short_of_pages = false;
        for (const PageGroup group : {PageGroup::Global, PageGroup::Ring}) {
          if (shape.has(group) &&
              need->pages[static_cast<int>(group)] > cache.available(group)) {
            short_of_pages = true;
          }
        }
        ASSERT_TRUE(short_of_pages);
        ++steps;
        continue;
      }
      if (uniform(0, 9) == 0) {
        // A clone between the declaration and the placement, or a rewind or
        // removal of a sequence the step names, changes what the step would
        // share or write: it drops the declaration, and place_step() then
        // refuses rather than placing a step it never admitted. A rewind to
        // the current length, or a rewind or removal of another sequence,
        // only frees pages and keeps it.
        auto it = ref.seqs.begin();
        std::advance(it, uniform(0, static_cast<int>(ref.seqs.size()) - 1));
        const int32_t id = it->first;
        const int len = static_cast<int>(it->second.values.size());
        const bool named =
            std::find(step.begin(), step.end(), id) != step.end();
        bool dropped = false;
        switch (uniform(0, 2)) {
          case 0:
            if (len > 0 && static_cast<int>(ref.seqs.size()) < shape.max_seqs) {
              const auto clone = cache.seq_clone(id, std::nullopt);
              ASSERT_TRUE(clone.has_value());
              add_clone(it->second, len, *clone);
              dropped = true;
            }
            break;
          case 1: {
            const int target = std::max(0, len - uniform(0, 2));
            const bool expected = ref.retains(it->second, target);
            ASSERT_EQ(cache.rewind(id, target), expected);
            if (expected) {
              it->second.values.resize(target);
              it->second.ring_floor_page =
                  std::min(it->second.ring_floor_page, (target + P - 1) / P);
              dropped = named && target < len;
            }
            break;
          }
          default:
            ASSERT_TRUE(cache.seq_rm(id));
            ref.seqs.erase(it);
            dropped = named;
            break;
        }
        if (!dropped) {
          ASSERT_TRUE(cache.declared_need().has_value());
        } else {
          ASSERT_EQ(cache.place_step(), nullptr);
          ASSERT_FALSE(cache.declared_need().has_value());
          check_state(cache, device, ref);
          if (::testing::Test::HasFatalFailure()) {
            return;
          }
          ++steps;
          continue;
        }
      }
      // What placement will hand out: the lowest ids below each limit, free
      // ones first, and the extent extent_after() predicts.
      const auto need = cache.declared_need();
      ASSERT_TRUE(need.has_value());
      std::vector<int32_t> expected_new[kPageGroups];
      int32_t expected_extent[kPageGroups] = {};
      int32_t limits[kPageGroups] = {};
      std::set<int32_t> held_before[kPageGroups];
      for (const PageGroup group : {PageGroup::Global, PageGroup::Ring}) {
        if (!shape.has(group)) {
          continue;
        }
        const int g = static_cast<int>(group);
        limits[g] = cache.page_limit(group);
        expected_extent[g] = cache.extent_after(group, need->pages[g]);
        for (int32_t page = 1; page < limits[g] &&
             static_cast<int>(expected_new[g].size()) < need->pages[g];
             ++page) {
          if (page >= cache.extent(group) || cache.refcount(group, page) == 0) {
            expected_new[g].push_back(page);
          }
        }
        ASSERT_EQ(static_cast<int>(expected_new[g].size()), need->pages[g]);
        for (int32_t page = 1; page < cache.extent(group); ++page) {
          if (cache.refcount(group, page) > 0) {
            held_before[g].insert(page);
          }
        }
      }
      const PagedStep* placed = cache.place_step();
      ASSERT_NE(placed, nullptr);
      for (const PageGroup group : {PageGroup::Global, PageGroup::Ring}) {
        if (!shape.has(group)) {
          continue;
        }
        const int g = static_cast<int>(group);
        std::vector<int32_t> handed_out;
        for (int32_t page = 1; page < cache.extent(group); ++page) {
          if (cache.refcount(group, page) > 0 && !held_before[g].count(page)) {
            handed_out.push_back(page);
            ASSERT_LT(page, limits[g]) << "group " << g;
          }
        }
        ASSERT_EQ(handed_out, expected_new[g]) << "group " << g;
        ASSERT_EQ(cache.extent(group), expected_extent[g]) << "group " << g;
      }
      // Placed: a clone or rewind would share or drop tokens the forward has
      // not written, and a second declaration has no forward of its own.
      if (uniform(0, 3) == 0) {
        ASSERT_FALSE(cache.seq_clone(step[0], std::nullopt).has_value());
        ASSERT_FALSE(cache.rewind(step[0], 0));
        ASSERT_FALSE(cache.declare_step({step[0]}));
      }
      ASSERT_EQ(placed->length, static_cast<int>(step.size()));
      // Positions continue each sequence; segments are the runs.
      std::map<int32_t, int> next;
      for (const auto& [id, seq] : ref.seqs) {
        next[id] = static_cast<int>(seq.values.size());
      }
      for (size_t i = 0; i < step.size(); ++i) {
        ASSERT_EQ(placed->rows[i], step[i]);
        ASSERT_EQ(placed->positions[i], next[step[i]]++);
      }
      ASSERT_EQ(static_cast<int>(placed->segments.size()), runs);
      for (const PagedCopy& copy : placed->copies) {
        ASSERT_LT(copy.dst, limits[static_cast<int>(copy.group)]);
        device.copy(copy);
      }
      device.upload(cache);
      std::vector<int64_t> values(step.size());
      for (size_t i = 0; i < step.size(); ++i) {
        values[i] = next_value++;
        device.write(placed->rows[i], placed->positions[i], values[i]);
      }
      // Static-width padding writes the scratch page through the last row.
      for (int pad = uniform(0, 3); pad > 0; --pad) {
        device.write(shape.max_seqs, uniform(0, shape.capacity - 1), -7);
      }
      const bool fail = uniform(0, 19) == 0;
      if (fail) {
        cache.abandon_step();
      } else {
        // Every query sees its sequence's whole history (global) and its
        // window (ring), its own step's earlier tokens included.
        std::map<int32_t, std::vector<int64_t>> after;
        for (const auto& [id, seq] : ref.seqs) {
          after[id] = seq.values;
        }
        for (size_t i = 0; i < step.size(); ++i) {
          after[step[i]].push_back(values[i]);
        }
        for (const PagedSegment& segment : placed->segments) {
          const auto& history = after[segment.row];
          ASSERT_LE(segment.end, static_cast<int>(history.size()));
          const int first = segment.end - segment.q_len;
          if (shape.has_global) {
            for (int p = 0; p < segment.end; ++p) {
              ASSERT_EQ(
                  device.read(PageGroup::Global, segment.row, p), history[p])
                  << "step read global seq " << segment.row << " p " << p;
            }
          }
          if (shape.has_ring) {
            for (int p = std::max(0, first - shape.window + 1); p < segment.end;
                 ++p) {
              ASSERT_EQ(
                  device.read(PageGroup::Ring, segment.row, p), history[p])
                  << "step read ring seq " << segment.row << " p " << p;
            }
          }
        }
        cache.end_step();
        for (auto& [id, seq] : ref.seqs) {
          if (seq.values.size() != after[id].size()) {
            seq.values = after[id];
            ref.release(seq);
          }
        }
      }
      ++steps;
      ++placed_steps;
    }
    check_state(cache, device, ref);
    if (::testing::Test::HasFatalFailure()) {
      return;
    }
  }
  EXPECT_GT(steps, ops / 4);
  EXPECT_GT(placed_steps, ops / 8);
}

// Seeds per fuzz case; ET_PAGED_CACHE_FUZZ_SCALE multiplies them for a soak.
uint32_t seeds(uint32_t base) {
  const char* scale = std::getenv("ET_PAGED_CACHE_FUZZ_SCALE");
  const long factor = scale != nullptr ? std::strtol(scale, nullptr, 10) : 1;
  return base * static_cast<uint32_t>(factor > 0 ? factor : 1);
}

} // namespace

TEST(PagedCacheTest, ShapeFormulas) {
  const auto shape =
      paged_shape(geometry_of(2, 3, 2048), config_of(131072, 64, 4096));
  ASSERT_TRUE(shape.has_value());
  EXPECT_EQ(shape->table_width(PageGroup::Global), 2048);
  // ceil((2048 + 4096 - 1) / 64) + 1
  EXPECT_EQ(shape->table_width(PageGroup::Ring), 97);
  // The default margin is one page, so each ring sequence holds at most
  // Pr + 1 pages.
  EXPECT_EQ(shape->rollback, kDefaultRollbackMargin);
  EXPECT_EQ(shape->rollback, 64);
  EXPECT_EQ(paged_ring_pages_per_seq(97, 64), 98);
  EXPECT_EQ(shape->max_pages(PageGroup::Global), 64 * 2048 + 1);
  EXPECT_EQ(shape->max_pages(PageGroup::Ring), 64 * (97 + 1) + 1);
  EXPECT_EQ(shape->table_rows(), 65);
  // The program's own extents win; one below two pages is refused.
  auto declared = config_of(131072, 64, 4096);
  declared.max_pages_ring = 64 * (97 + 64) + 1;
  declared.max_pages_global = 1000;
  const auto sized = paged_shape(geometry_of(2, 3, 2048), declared);
  ASSERT_TRUE(sized.has_value());
  EXPECT_EQ(sized->max_pages(PageGroup::Ring), 64 * (97 + 64) + 1);
  EXPECT_EQ(sized->max_pages(PageGroup::Global), 1000);
  declared.max_pages_global = 1;
  EXPECT_FALSE(paged_shape(geometry_of(2, 3, 2048), declared));
  // A margin of max_write needs Pr + 64 ring pages per sequence: the
  // declared ring extent above holds it exactly, one page less does not.
  declared.max_pages_global = 1000;
  declared.rollback_margin = 4096;
  EXPECT_TRUE(paged_shape(geometry_of(2, 3, 2048), declared));
  declared.max_pages_ring = 64 * (97 + 64);
  EXPECT_FALSE(paged_shape(geometry_of(2, 3, 2048), declared));
  // A ring extent below every sequence's window and margin is refused even
  // at the default margin; the global pool may be overcommitted.
  declared.rollback_margin.reset();
  declared.max_pages_ring = 64 * 97 + 1;
  EXPECT_FALSE(paged_shape(geometry_of(2, 3, 2048), declared));
  declared.max_pages_ring = 64 * 98 + 1;
  EXPECT_TRUE(paged_shape(geometry_of(2, 3, 2048), declared));
  // Undeclared, the ring extent follows the margin, past max_write too; a
  // negative margin is refused.
  const auto wide =
      paged_shape(geometry_of(1, 1, 128), config_of(1024, 4, 64, 65));
  ASSERT_TRUE(wide.has_value());
  // Pr = ceil((128 + 64 - 1) / 64) + 1 = 4; ceil(65 / 64) = 2.
  EXPECT_EQ(wide->max_pages(PageGroup::Ring), 4 * (4 + 2) + 1);
  EXPECT_TRUE(paged_shape(geometry_of(1, 1, 128), config_of(1024, 4, 64, 0)));
  EXPECT_FALSE(paged_shape(geometry_of(1, 1, 128), config_of(1024, 4, 64, -1)));
  // One ring group serves one window.
  auto mixed = geometry_of(1, 1, 128);
  mixed.layers.push_back({{LayerPolicy::Kind::Ring, 256}, 2, 8});
  EXPECT_FALSE(paged_shape(mixed, config_of(1024, 4, 64)));
  // The table rows come from max_seqs, the widest step from max_write.
  auto no_seqs = config_of(1024, 4, 64);
  no_seqs.max_seqs.reset();
  EXPECT_FALSE(paged_shape(geometry_of(1, 0, 0), no_seqs));
  // A DFlash draft's block lies in [1, max_write], and with a ring group the
  // rollback margin must hold it (the block is dropped by a rewind).
  auto dflash = geometry_of(1, 0, 0);
  dflash.dflash_block_size = 4;
  const auto flat_draft = paged_shape(dflash, config_of(1024, 4, 64, 0));
  ASSERT_TRUE(flat_draft);
  EXPECT_EQ(flat_draft->dflash_block, 4);
  EXPECT_EQ(
      paged_shape(geometry_of(1, 0, 0), config_of(1024, 4, 64))->dflash_block,
      0);
  for (const int block : {0, 65}) {
    dflash.dflash_block_size = block;
    EXPECT_FALSE(paged_shape(dflash, config_of(1024, 4, 64)));
  }
  auto ring_draft = geometry_of(1, 1, 128);
  ring_draft.dflash_block_size = 16;
  EXPECT_TRUE(paged_shape(ring_draft, config_of(1024, 4, 64, 16)));
  EXPECT_FALSE(paged_shape(ring_draft, config_of(1024, 4, 64, 15)));
  EXPECT_TRUE(paged_shape(ring_draft, config_of(1024, 4, 64)));
}

// A DFlash draft step writes each owner's new context then its block, and the
// byte layer drops the block with a rewind once the forward ran. With a margin
// of one block the rewind always lands above the boundary the step raised,
// the block's pages go back, and the next block finds its window.
TEST(PagedCacheTest, DFlashBlocksAreDroppedByARewind) {
  constexpr int kWindow = 128;
  constexpr int kBlock = 16;
  for (const int margin : {kBlock, 64}) {
    auto geometry = geometry_of(1, 1, kWindow);
    geometry.dflash_block_size = kBlock;
    PagedCache cache(geometry, config_of(4096, 3, 96, margin));
    const auto a = cache.seq_new();
    const auto b = cache.seq_new();
    std::map<int32_t, int> length{{*a, 0}, {*b, 0}};
    std::mt19937 rng(margin);
    for (int round = 0; round < 40; ++round) {
      // Fresh context of 0..40 rows for a, 0..24 for b, then each block: at
      // most max_write tokens.
      const int ca = static_cast<int>(rng() % 41);
      const int cb = static_cast<int>(rng() % 25);
      std::vector<int32_t> ids(ca + kBlock, *a);
      ids.insert(ids.end(), cb + kBlock, *b);
      ASSERT_TRUE(cache.declare_step(ids));
      const PagedStep* step = cache.place_step();
      ASSERT_NE(step, nullptr);
      ASSERT_EQ(step->segments.size(), 2u);
      EXPECT_EQ(step->segments[0].end, length[*a] + ca + kBlock);
      EXPECT_EQ(step->segments[1].end, length[*b] + cb + kBlock);
      cache.end_step();
      length[*a] += ca;
      length[*b] += cb;
      for (const auto& [id, len] : length) {
        ASSERT_GE(len, cache.retained_from(id));
        ASSERT_TRUE(cache.rewind(id, len)) << "round " << round;
        ASSERT_EQ(cache.pos(id), len);
        // No global page past the context survives the block.
        EXPECT_EQ(
            cache.pages_of(id, PageGroup::Global).size(),
            static_cast<size_t>((len + P - 1) / P));
      }
    }
    // A prefix snapshot shares the context; drafting on both copies the
    // shared page only where a block lands inside its filled part.
    const auto snapshot = cache.seq_clone(*a, length[*a]);
    ASSERT_TRUE(snapshot);
    const int64_t copies = cache.cow_copies();
    std::vector<int32_t> ids(kBlock, *a);
    ids.insert(ids.end(), kBlock, *snapshot);
    ASSERT_TRUE(cache.declare_step(ids));
    ASSERT_NE(cache.place_step(), nullptr);
    cache.end_step();
    EXPECT_LE(cache.cow_copies() - copies, 2);
    EXPECT_TRUE(cache.rewind(*a, length[*a]));
    EXPECT_TRUE(cache.rewind(*snapshot, length[*a]));
  }
}

TEST(PagedCacheTest, FacesAndPaddingRow) {
  PagedCache cache(geometry_of(1, 1, 128), config_of(1024, 3, 64));
  Cache& base = cache;
  EXPECT_NE(base.as<BatchControl>(), nullptr);
  EXPECT_NE(base.as<PagedStepper>(), nullptr);
  EXPECT_EQ(cache.max_seqs(), 3);
  EXPECT_EQ(cache.capacity(), 3 * 1024);
  EXPECT_EQ(cache.place_step(), nullptr); // nothing declared
}

TEST(PagedCacheTest, CloneSharesPagesWithoutCopying) {
  PagedCache cache(geometry_of(1, 1, 128), config_of(1024, 4, 64));
  const auto a = cache.seq_new();
  ASSERT_TRUE(a);
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(30, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  const auto b = cache.seq_clone(*a, std::nullopt);
  ASSERT_TRUE(b);
  EXPECT_EQ(cache.pos(*b), 30);
  const int32_t page = cache.pages_of(*a, PageGroup::Global)[0];
  EXPECT_EQ(cache.pages_of(*b, PageGroup::Global)[0], page);
  EXPECT_EQ(cache.refcount(PageGroup::Global, page), 2);
  EXPECT_EQ(cache.live_pages(PageGroup::Global), 1);

  // The first writer past the fill writes in place.
  ASSERT_TRUE(cache.declare_step({*a}));
  const PagedStep* step = cache.place_step();
  ASSERT_NE(step, nullptr);
  EXPECT_TRUE(step->copies.empty());
  cache.end_step();
  EXPECT_EQ(cache.pages_of(*a, PageGroup::Global)[0], page);
  EXPECT_EQ(cache.fill(PageGroup::Global, page), 31);
  EXPECT_EQ(cache.cow_copies(), 0);

  // The second writer lands inside the fill and copies only its own rows.
  ASSERT_TRUE(cache.declare_step({*b}));
  step = cache.place_step();
  ASSERT_NE(step, nullptr);
  ASSERT_EQ(step->copies.size(), 2u); // one per group
  for (const PagedCopy& copy : step->copies) {
    EXPECT_EQ(copy.rows, 30);
  }
  EXPECT_EQ(step->copies[0].src, page);
  cache.end_step();
  EXPECT_NE(cache.pages_of(*b, PageGroup::Global)[0], page);
  EXPECT_EQ(cache.refcount(PageGroup::Global, page), 1);
  EXPECT_EQ(cache.cow_copies(), 2);

  // Once alone, a page is written in place even inside its fill.
  ASSERT_TRUE(cache.rewind(*a, 10));
  ASSERT_TRUE(cache.declare_step({*a}));
  step = cache.place_step();
  ASSERT_NE(step, nullptr);
  EXPECT_TRUE(step->copies.empty());
  cache.end_step();
}

TEST(PagedCacheTest, BothSharersWritingInOneStepCopyOnce) {
  PagedCache cache(geometry_of(1, 0, 0), config_of(1024, 4, 64));
  const auto a = cache.seq_new();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(20, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  const auto b = cache.seq_clone(*a, 12);
  ASSERT_TRUE(b);
  ASSERT_TRUE(cache.declare_step({*a, *a, *b}));
  const PagedStep* step = cache.place_step();
  ASSERT_NE(step, nullptr);
  ASSERT_EQ(step->copies.size(), 1u);
  EXPECT_EQ(step->copies[0].rows, 12);
  ASSERT_EQ(step->segments.size(), 2u);
  EXPECT_EQ(step->segments[0].end, 22);
  EXPECT_EQ(step->segments[1].end, 13);
}

TEST(PagedCacheTest, RingReleasesBelowWindowAndRollbackMargin) {
  constexpr int kWindow = 128;
  constexpr int kWrite = 64;
  PagedCache cache(
      geometry_of(1, 1, kWindow), config_of(4096, 2, kWrite, kWrite));
  const auto a = cache.seq_new();
  for (int i = 0; i < 16; ++i) {
    ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(kWrite, *a)));
    ASSERT_NE(cache.place_step(), nullptr);
    cache.end_step();
  }
  const int len = 16 * kWrite;
  EXPECT_EQ(cache.pos(*a), len);
  // Global keeps everything; ring keeps window + margin, in whole pages.
  EXPECT_EQ(cache.live_pages(PageGroup::Global), len / P);
  const int floor = len - kWindow + 1 - kWrite;
  EXPECT_EQ(cache.live_pages(PageGroup::Ring), len / P - floor / P);
  EXPECT_LE(
      cache.live_pages(PageGroup::Ring),
      cache.shape().table_width(PageGroup::Ring) + kWrite / P);
  // Within the margin a rewind and a clone succeed; beyond it they refuse.
  EXPECT_TRUE(cache.seq_clone(*a, len - kWrite).has_value());
  EXPECT_FALSE(cache.seq_clone(*a, len - kWrite - 2 * P).has_value());
  EXPECT_FALSE(cache.rewind(*a, len - kWrite - 2 * P));
  EXPECT_TRUE(cache.rewind(*a, len - kWrite));
  EXPECT_EQ(cache.pos(*a), len - kWrite);
}

TEST(PagedCacheTest, DefaultMarginIsOnePageAndRefusalsChangeNothing) {
  // Decode-shaped: a prompt, then one token per step. With the default
  // one-page margin a ring sequence keeps its window plus one page, not
  // window + max_write.
  constexpr int kWindow = 256;
  constexpr int kWrite = 512;
  PagedCache cache(geometry_of(1, 1, kWindow), config_of(8192, 2, kWrite));
  EXPECT_EQ(cache.shape().rollback, P);
  const auto a = cache.seq_new();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(kWrite, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  for (int i = 0; i < 300; ++i) {
    ASSERT_TRUE(cache.declare_step({*a}));
    ASSERT_NE(cache.place_step(), nullptr);
    cache.end_step();
    // Window + margin + the newest token's page boundary.
    ASSERT_LE(cache.live_pages(PageGroup::Ring), (kWindow - 1 + P) / P + 1 + 1);
  }
  const int len = kWrite + 300;
  ASSERT_EQ(cache.pos(*a), len);
  // A rewind or clone within the margin succeeds.
  const auto inside = cache.seq_clone(*a, len - P);
  ASSERT_TRUE(inside.has_value());
  EXPECT_TRUE(cache.seq_rm(*inside));
  // Beyond what the ring retains both are refused, and nothing changes: no
  // sequence is handed out, no page moves, the source keeps its length.
  const int oldest = cache.retained_from(*a);
  ASSERT_GT(oldest, 0);
  ASSERT_LE(oldest, len - P);
  const auto ring_pages = cache.pages_of(*a, PageGroup::Ring);
  const int live_ring = cache.live_pages(PageGroup::Ring);
  const int live_global = cache.live_pages(PageGroup::Global);
  EXPECT_FALSE(cache.seq_clone(*a, oldest - P).has_value());
  EXPECT_FALSE(cache.rewind(*a, oldest - P));
  EXPECT_FALSE(cache.seq_clone(*a, len - kWrite).has_value());
  EXPECT_FALSE(cache.rewind(*a, len - kWrite));
  EXPECT_EQ(cache.pos(*a), len);
  EXPECT_EQ(cache.live_sequences(), 1);
  EXPECT_EQ(cache.pages_of(*a, PageGroup::Ring), ring_pages);
  EXPECT_EQ(cache.live_pages(PageGroup::Ring), live_ring);
  EXPECT_EQ(cache.live_pages(PageGroup::Global), live_global);
  // The sequence still steps, and the oldest retained position rewinds.
  EXPECT_TRUE(cache.rewind(*a, oldest));
  EXPECT_EQ(cache.pos(*a), oldest);
  ASSERT_TRUE(cache.declare_step({*a}));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
}

TEST(PagedCacheTest, RetainedFromIsTheRollbackBoundary) {
  // Window 128, margin 64: after a step ends at length L, ring pages wholly
  // below L - 128 + 1 - 64 go, and every position from L - 64 on is retained.
  constexpr int kWindow = 128;
  PagedCache cache(geometry_of(1, 1, kWindow), config_of(4096, 3, 64, 64));
  const auto a = cache.seq_new();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  EXPECT_EQ(cache.retained_from(*a), 0); // nothing released yet
  for (int i = 1; i < 16; ++i) {
    ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *a)));
    ASSERT_NE(cache.place_step(), nullptr);
    cache.end_step();
  }
  ASSERT_EQ(cache.pos(*a), 1024);
  // floor = 1024 - 128 + 1 - 64 = 833: pages below 833 / 64 = 13 are gone,
  // so the oldest target is 13 * 64 + 128 - 1 = 959 (<= 1024 - 64).
  EXPECT_EQ(cache.retained_from(*a), 959);
  EXPECT_FALSE(cache.seq_clone(*a, 958).has_value());
  EXPECT_FALSE(cache.rewind(*a, 958));
  const auto at = cache.seq_clone(*a, 959);
  ASSERT_TRUE(at.has_value());
  EXPECT_EQ(cache.pos(*at), 959);
  // A clone keeps its source's boundary.
  EXPECT_EQ(cache.retained_from(*at), 959);
  ASSERT_TRUE(cache.seq_rm(*at));
  // An empty clone makes a sequence of length 0, as CellCache does; a rewind
  // to 0 succeeds and keeps the sequence, which then retains everything
  // again.
  const auto empty = cache.seq_clone(*a, 0);
  ASSERT_TRUE(empty.has_value());
  EXPECT_EQ(cache.pos(*empty), 0);
  EXPECT_EQ(cache.retained_from(*empty), 0);
  EXPECT_TRUE(cache.pages_of(*empty, PageGroup::Global).empty());
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(3, *empty)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  EXPECT_EQ(cache.pos(*empty), 3);
  ASSERT_TRUE(cache.seq_rm(*empty));
  EXPECT_TRUE(cache.rewind(*a, 959));
  EXPECT_TRUE(cache.rewind(*a, 0));
  EXPECT_EQ(cache.pos(*a), 0);
  EXPECT_EQ(cache.retained_from(*a), 0);
  EXPECT_EQ(cache.live_sequences(), 1);
  // A source of length 0 is refused, as in CellCache.
  EXPECT_FALSE(cache.seq_clone(*a, std::nullopt).has_value());
  EXPECT_FALSE(cache.seq_clone(*a, 0).has_value());
  // Without a ring group every position is retained.
  PagedCache flat(geometry_of(1, 0, 0), config_of(4096, 2, 64));
  const auto f = flat.seq_new();
  for (int i = 0; i < 8; ++i) {
    ASSERT_TRUE(flat.declare_step(std::vector<int32_t>(64, *f)));
    ASSERT_NE(flat.place_step(), nullptr);
    flat.end_step();
  }
  EXPECT_EQ(flat.retained_from(*f), 0);
  EXPECT_TRUE(flat.seq_clone(*f, 1).has_value());
}

TEST(PagedCacheTest, RewindKeepsTheRetainedBoundary) {
  // The boundary only rises. A rewind does not bring released ring pages
  // back, so after it a step must carry the length `rollback` past the
  // boundary before it moves again; a clone starts from its source's.
  constexpr int kWindow = 128;
  constexpr int kMargin = 64;
  PagedCache cache(geometry_of(1, 1, kWindow), config_of(4096, 3, 64, kMargin));
  const auto a = cache.seq_new();
  auto step = [&](int32_t id, int n) {
    ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(n, id)));
    ASSERT_NE(cache.place_step(), nullptr);
    cache.end_step();
  };
  for (int i = 0; i < 16; ++i) {
    step(*a, 64);
  }
  ASSERT_EQ(cache.retained_from(*a), 959);
  ASSERT_TRUE(cache.rewind(*a, 960));
  EXPECT_EQ(cache.retained_from(*a), 959);
  step(*a, 1);
  ASSERT_EQ(cache.pos(*a), 961);
  // 961 - 64 = 897 is not retained: the step cannot lower the boundary.
  EXPECT_EQ(cache.retained_from(*a), 959);
  EXPECT_FALSE(cache.rewind(*a, 897));
  EXPECT_FALSE(cache.rewind(*a, 958));
  EXPECT_EQ(cache.pos(*a), 961);
  // A clone at the boundary inherits it rather than retaining `upto - 64`.
  const auto b = cache.seq_clone(*a, 959);
  ASSERT_TRUE(b.has_value());
  EXPECT_EQ(cache.retained_from(*b), 959);
  EXPECT_FALSE(cache.rewind(*b, 959 - kMargin));
  EXPECT_FALSE(cache.seq_clone(*b, 958).has_value());
  ASSERT_TRUE(cache.seq_rm(*b));
  // Every step keeps max(boundary before it, length - rollback) on.
  for (int n : {1, 63, 64, 5, 64, 64}) {
    const int before = cache.retained_from(*a);
    step(*a, n);
    const int len = cache.pos(*a);
    const int floor = std::max(before, len - kMargin);
    EXPECT_GE(cache.retained_from(*a), before);
    EXPECT_LE(cache.retained_from(*a), floor) << "len " << len;
    // Probing with a clone leaves the sequence as it was.
    const auto probe = cache.seq_clone(*a, floor);
    ASSERT_TRUE(probe.has_value()) << "len " << len;
    ASSERT_TRUE(cache.seq_rm(*probe));
  }
  EXPECT_GT(cache.retained_from(*a), 959);
}

TEST(PagedCacheTest, RemoveWhilePlacedLeavesTheStepToTheRest) {
  // seq_rm is allowed while a step is placed. The step then neither ends nor
  // abandons the removed id, nor a sequence that takes the id over.
  PagedCache cache(geometry_of(1, 1, 128), config_of(1024, 3, 64));
  const auto a = cache.seq_new();
  const auto b = cache.seq_new();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(10, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(10, *b)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  const int live_before = cache.live_pages(PageGroup::Global);
  // Abandoned: a drops back, the new holder of b's id keeps its own state.
  ASSERT_TRUE(cache.declare_step({*a, *b}));
  ASSERT_NE(cache.place_step(), nullptr);
  ASSERT_TRUE(cache.seq_rm(*b));
  const auto b2 = cache.seq_new();
  ASSERT_EQ(*b2, *b);
  EXPECT_FALSE(cache.declare_step({*b2})); // still placed
  cache.abandon_step();
  EXPECT_EQ(cache.pos(*a), 10);
  EXPECT_EQ(cache.pos(*b2), 0);
  EXPECT_TRUE(cache.pages_of(*b2, PageGroup::Global).empty());
  EXPECT_EQ(cache.live_pages(PageGroup::Global), live_before - 1);
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(5, *b2)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  EXPECT_EQ(cache.pos(*b2), 5);
  // Ended: a keeps its token; the removed id's pages are gone.
  ASSERT_TRUE(cache.declare_step({*a, *b2}));
  ASSERT_NE(cache.place_step(), nullptr);
  ASSERT_TRUE(cache.seq_rm(*b2));
  cache.end_step();
  EXPECT_EQ(cache.pos(*a), 11);
  EXPECT_EQ(cache.live_sequences(), 1);
  EXPECT_EQ(cache.live_pages(PageGroup::Global), 1);
  EXPECT_EQ(cache.live_pages(PageGroup::Ring), 1);
}

TEST(PagedCacheTest, VerbsDropTheDeclarationAndWaitForThePlacedStep) {
  PagedCache cache(geometry_of(1, 1, 128), config_of(1024, 4, 64));
  const auto a = cache.seq_new();
  const auto b = cache.seq_new();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(40, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  // A clone after the declaration would make the declared write a copy it
  // never admitted: the declaration goes, and place_step() refuses.
  ASSERT_TRUE(cache.declare_step({*a}));
  const auto c = cache.seq_clone(*a, 20);
  ASSERT_TRUE(c.has_value());
  EXPECT_FALSE(cache.declared_need().has_value());
  EXPECT_EQ(cache.place_step(), nullptr);
  EXPECT_EQ(cache.pos(*a), 40);
  // So does a rewind of a sequence it names, or removing one.
  ASSERT_TRUE(cache.declare_step({*a}));
  ASSERT_TRUE(cache.rewind(*a, 39));
  EXPECT_EQ(cache.place_step(), nullptr);
  const auto e = cache.seq_clone(*a, 10);
  ASSERT_TRUE(e.has_value());
  ASSERT_TRUE(cache.declare_step({*a, *e}));
  ASSERT_TRUE(cache.seq_rm(*e));
  EXPECT_FALSE(cache.declared_need().has_value());
  EXPECT_EQ(cache.place_step(), nullptr);
  // A rewind to the current length changes nothing, and removing or
  // rewinding a sequence the step does not name only frees pages: the
  // declaration stays.
  ASSERT_TRUE(cache.declare_step({*a}));
  ASSERT_TRUE(cache.rewind(*a, 39));
  ASSERT_TRUE(cache.rewind(*c, 20));
  ASSERT_TRUE(cache.rewind(*b, 0));
  ASSERT_TRUE(cache.seq_rm(*b));
  EXPECT_TRUE(cache.declared_need().has_value());
  // A refused verb changes nothing, the declaration included.
  EXPECT_FALSE(cache.rewind(*a, 1000));
  EXPECT_FALSE(cache.seq_clone(*b, 0).has_value()); // b is gone
  const PagedStep* step = cache.place_step();
  ASSERT_NE(step, nullptr);
  // While a step is placed, a clone or a rewind would share or drop tokens
  // its forward has not written: refused, and abandoning the step leaves no
  // sequence holding them.
  EXPECT_FALSE(cache.seq_clone(*a, std::nullopt).has_value());
  EXPECT_FALSE(cache.seq_clone(*c, std::nullopt).has_value());
  EXPECT_FALSE(cache.rewind(*a, 0));
  EXPECT_FALSE(cache.declare_step({*c}));
  EXPECT_EQ(cache.live_sequences(), 2);
  cache.abandon_step();
  EXPECT_EQ(cache.pos(*a), 39);
  EXPECT_EQ(cache.pos(*c), 20);
  // Once it ends, the verbs work again.
  const auto d = cache.seq_clone(*a, std::nullopt);
  ASSERT_TRUE(d.has_value());
  EXPECT_EQ(cache.pos(*d), 39);
}

TEST(PagedCacheTest, PageLimitBelowTheExtentHandsOutOnlyLowerIds) {
  PagedCache cache(geometry_of(1, 0, 0), config_of(4096, 3, 256));
  const auto a = cache.seq_new();
  const auto b = cache.seq_new();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(256, *a))); // pages 1-4
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(128, *b))); // pages 5-6
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  ASSERT_EQ(cache.extent(PageGroup::Global), 7);
  ASSERT_TRUE(cache.rewind(*a, 64)); // frees pages 2, 3 and 4
  ASSERT_TRUE(cache.rewind(*b, 0)); // frees pages 5 and 6
  ASSERT_EQ(cache.extent(PageGroup::Global), 7);
  // Limit 4: only free ids 2 and 3 may go out, not 4, 5 or 6.
  cache.set_page_limit(PageGroup::Global, 4);
  EXPECT_EQ(cache.available(PageGroup::Global), 2);
  EXPECT_EQ(cache.extent_after(PageGroup::Global, 2), 7);
  EXPECT_FALSE(cache.declare_step(std::vector<int32_t>(192, *b)));
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(128, *b)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  EXPECT_EQ(
      cache.pages_of(*b, PageGroup::Global), (std::vector<int32_t>{2, 3}));
  EXPECT_EQ(cache.available(PageGroup::Global), 0);
  EXPECT_FALSE(cache.declare_step({*b, *b, *b, *b, *b, *b, *b, *b, *a}));
  // Raising it again reaches the free ids above.
  cache.set_page_limit(PageGroup::Global, 7);
  EXPECT_EQ(cache.available(PageGroup::Global), 3);
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *b)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  EXPECT_EQ(cache.pages_of(*b, PageGroup::Global).back(), 4);
  // extent_after() clamps a request past available() to the limit.
  cache.set_page_limit(PageGroup::Global, 9);
  ASSERT_EQ(cache.available(PageGroup::Global), 4); // free 5 and 6, then 7, 8
  EXPECT_EQ(cache.extent_after(PageGroup::Global, 2), 7);
  EXPECT_EQ(cache.extent_after(PageGroup::Global, 4), 9);
  EXPECT_EQ(cache.extent_after(PageGroup::Global, 10), 9);
  cache.set_page_limit(PageGroup::Global, 4);
  EXPECT_EQ(cache.extent_after(PageGroup::Global, 10), 7);
}

TEST(PagedCacheTest, SnapshotKeepsRingPagesAlive) {
  constexpr int kWindow = 128;
  PagedCache cache(geometry_of(0, 1, kWindow), config_of(4096, 2, 64, 0));
  const auto a = cache.seq_new();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  const auto snapshot = cache.seq_clone(*a, std::nullopt);
  ASSERT_TRUE(snapshot);
  const int32_t first = cache.pages_of(*a, PageGroup::Ring)[0];
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *a)));
    ASSERT_NE(cache.place_step(), nullptr);
    cache.end_step();
  }
  // The writer let go of its first page; the snapshot still holds it.
  EXPECT_EQ(cache.pages_of(*a, PageGroup::Ring)[0], 0);
  EXPECT_EQ(cache.refcount(PageGroup::Ring, first), 1);
  EXPECT_TRUE(cache.seq_rm(*snapshot));
  EXPECT_EQ(cache.refcount(PageGroup::Ring, first), 0);
}

TEST(PagedCacheTest, AbandonGivesBackTheStepsPages) {
  PagedCache cache(geometry_of(1, 1, 128), config_of(1024, 2, 128));
  const auto a = cache.seq_new();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(70, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  const int global = cache.live_pages(PageGroup::Global);
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(100, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  EXPECT_EQ(cache.pos(*a), 170);
  cache.abandon_step();
  EXPECT_EQ(cache.pos(*a), 70);
  EXPECT_EQ(cache.live_pages(PageGroup::Global), global);
  // It continues from where it stood.
  ASSERT_TRUE(cache.declare_step({*a}));
  const PagedStep* step = cache.place_step();
  ASSERT_NE(step, nullptr);
  EXPECT_EQ(step->positions[0], 70);
}

TEST(PagedCacheTest, PageLimitRefusesWithoutChangingAnything) {
  PagedCache cache(geometry_of(1, 0, 0), config_of(1024, 2, 128));
  const auto a = cache.seq_new();
  cache.set_page_limit(PageGroup::Global, 3); // scratch + two pages
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(128, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  EXPECT_FALSE(cache.declare_step({*a}));
  EXPECT_EQ(cache.pos(*a), 128);
  EXPECT_EQ(cache.available(PageGroup::Global), 0);
  // extent_after() counts only what the limit lets out, so a byte layer
  // raises the limit before asking how far to map.
  EXPECT_EQ(cache.extent_after(PageGroup::Global, 2), 3);
  cache.set_page_limit(PageGroup::Global, 5);
  EXPECT_EQ(cache.extent_after(PageGroup::Global, 2), 5);
  cache.set_page_limit(PageGroup::Global, 4);
  EXPECT_TRUE(cache.declare_step({*a}));
  ASSERT_TRUE(cache.rewind(*a, 0));
  EXPECT_EQ(cache.trim(PageGroup::Global), 1);
}

TEST(PagedCacheTest, ClearResetsTablesThroughDirtyEntries) {
  PagedCache cache(geometry_of(1, 1, 128), config_of(1024, 2, 64));
  Device device(cache);
  const auto a = cache.seq_new();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  device.upload(cache);
  cache.clear();
  device.upload(cache);
  EXPECT_EQ(cache.live_pages(PageGroup::Global), 0);
  EXPECT_EQ(cache.extent(PageGroup::Global), 1);
  EXPECT_FALSE(cache.declare_step({*a}));
}

TEST(PagedCacheTest, FuzzGlobalAndRing) {
  for (uint32_t seed = 1; seed <= seeds(24); ++seed) {
    fuzz({2, 3, 100, 640, 6, 80, std::nullopt, false}, seed, 1500);
    if (HasFatalFailure()) {
      return;
    }
  }
}

TEST(PagedCacheTest, FuzzRollbackMargins) {
  // Margins past max_write (80) are as valid as those below it.
  for (const int rollback : {0, 1, 37, 64, 80, 150}) {
    for (uint32_t seed = 100; seed < 100 + seeds(8); ++seed) {
      fuzz({1, 1, 70, 500, 5, 80, rollback, false}, seed, 1200);
      if (HasFatalFailure()) {
        return;
      }
    }
  }
}

TEST(PagedCacheTest, FuzzUnderPagePressure) {
  for (uint32_t seed = 200; seed < 200 + seeds(16); ++seed) {
    fuzz({1, 2, 130, 700, 6, 96, 40, true}, seed, 1500);
    if (HasFatalFailure()) {
      return;
    }
  }
}

TEST(PagedCacheTest, FuzzSingleGroup) {
  for (uint32_t seed = 300; seed < 300 + seeds(10); ++seed) {
    fuzz({2, 0, 0, 400, 4, 64, std::nullopt, true}, seed, 1000);
    fuzz({0, 2, 64, 400, 4, 64, std::nullopt, true}, seed, 1000);
    if (HasFatalFailure()) {
      return;
    }
  }
}

// Prefix capture: a retaining prompt keeps max_write - 1 positions below its
// window, so its snapshot can be cloned at a match that far back (as the
// column layout's ring reaches); without it the same clone is refused.
TEST(PagedCacheTest, RetainedPromptSnapshotServesShorterMatches) {
  constexpr int kWindow = 128;
  constexpr int kWrite = 256;
  constexpr int kMargin = 64;
  PagedCache cache(
      geometry_of(1, 1, kWindow), config_of(4096, 4, kWrite, kMargin));
  const auto retained = cache.seq_new();
  const auto plain = cache.seq_new();
  cache.retain_history(*retained, true);
  for (int i = 0; i < 16; ++i) {
    for (const auto seq : {*retained, *plain}) {
      ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, seq)));
      ASSERT_NE(cache.place_step(), nullptr);
      cache.end_step();
    }
  }
  const int len = 16 * 64;
  const int keep = kWrite - 1;
  EXPECT_EQ(
      cache.retained_from(*retained),
      (len - kWindow + 1 - keep) / P * P + kWindow - 1);
  EXPECT_EQ(
      cache.retained_from(*plain),
      (len - kWindow + 1 - kMargin) / P * P + kWindow - 1);
  const auto snapshot = cache.seq_clone(*retained, std::nullopt);
  ASSERT_TRUE(snapshot);
  EXPECT_EQ(cache.retained_from(*snapshot), cache.retained_from(*retained));
  // A match max_write - 1 back is served from the snapshot; the same match
  // on the source that never retained is refused, as is one further back.
  const int match = len - keep;
  auto hit = cache.seq_clone(*snapshot, match);
  ASSERT_TRUE(hit);
  EXPECT_EQ(cache.pos(*hit), match);
  EXPECT_FALSE(cache.seq_clone(*plain, match).has_value());
  EXPECT_FALSE(cache.seq_clone(*snapshot, match - 2 * P).has_value());
  EXPECT_TRUE(cache.seq_rm(*hit));
  EXPECT_TRUE(cache.seq_rm(*snapshot));
}

// Clearing retention gives back at once the ring pages only it kept; a
// snapshot taken while it was set still holds them.
TEST(PagedCacheTest, ClearingRetentionReleasesWhatOnlyItKept) {
  constexpr int kWindow = 128;
  PagedCache cache(geometry_of(0, 1, kWindow), config_of(4096, 2, 256, 64));
  const auto a = cache.seq_new();
  cache.retain_history(*a, true);
  for (int i = 0; i < 16; ++i) {
    ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *a)));
    ASSERT_NE(cache.place_step(), nullptr);
    cache.end_step();
  }
  const int len = 16 * 64;
  const int retained_lo = (len - kWindow + 1 - 255) / P;
  const int normal_lo = (len - kWindow + 1 - 64) / P;
  ASSERT_LT(retained_lo, normal_lo);
  const int live = cache.live_pages(PageGroup::Ring);
  const auto snapshot = cache.seq_clone(*a, std::nullopt);
  ASSERT_TRUE(snapshot);
  const int32_t kept = cache.pages_of(*a, PageGroup::Ring)[retained_lo];
  cache.retain_history(*a, false);
  for (int l = 0; l < normal_lo; ++l) {
    EXPECT_EQ(cache.pages_of(*a, PageGroup::Ring)[l], 0) << l;
  }
  EXPECT_EQ(cache.refcount(PageGroup::Ring, kept), 1);
  EXPECT_EQ(cache.live_pages(PageGroup::Ring), live);
  // Without the snapshot the source's own pages drop to the margin.
  EXPECT_TRUE(cache.seq_rm(*snapshot));
  EXPECT_EQ(cache.refcount(PageGroup::Ring, kept), 0);
  EXPECT_EQ(
      cache.live_pages(PageGroup::Ring), live - (normal_lo - retained_lo));
  // Cleared during a placed step, it releases when the step ends.
  cache.retain_history(*a, true);
  ASSERT_TRUE(cache.declare_step({*a}));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.retain_history(*a, false);
  cache.end_step();
  EXPECT_EQ(
      cache.retained_from(*a),
      (len + 1 - kWindow + 1 - 64) / P * P + kWindow - 1);
}

// A hit cloned from a retained snapshot does not keep the extra history: its
// first step releases down to the margin, copies the shared partial page it
// writes into, and leaves the snapshot's pages as they were; removing every
// sequence returns every page.
TEST(PagedCacheTest, HitFromRetainedSnapshotDecodesWithTheMargin) {
  constexpr int kWindow = 128;
  PagedCache cache(geometry_of(1, 1, kWindow), config_of(4096, 3, 256, 64));
  const auto a = cache.seq_new();
  cache.retain_history(*a, true);
  for (int i = 0; i < 16; ++i) {
    ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *a)));
    ASSERT_NE(cache.place_step(), nullptr);
    cache.end_step();
  }
  const auto snapshot = cache.seq_clone(*a, std::nullopt);
  ASSERT_TRUE(snapshot);
  cache.retain_history(*a, false);
  ASSERT_TRUE(cache.seq_rm(*a));
  const int match = 16 * 64 - 255; // inside page 12, which the snapshot filled
  const int page = match / P;
  const int32_t shared = cache.pages_of(*snapshot, PageGroup::Ring)[page];
  const auto snapshot_lo = cache.retained_from(*snapshot);
  auto hit = cache.seq_clone(*snapshot, match);
  ASSERT_TRUE(hit);
  const auto copies = cache.cow_copies();
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *hit)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  EXPECT_GT(cache.cow_copies(), copies);
  EXPECT_NE(cache.pages_of(*hit, PageGroup::Ring)[page], shared);
  EXPECT_EQ(cache.pages_of(*snapshot, PageGroup::Ring)[page], shared);
  EXPECT_EQ(
      cache.retained_from(*hit),
      (match + 64 - kWindow + 1 - 64) / P * P + kWindow - 1);
  EXPECT_EQ(cache.retained_from(*snapshot), snapshot_lo);
  EXPECT_TRUE(cache.seq_rm(*hit));
  EXPECT_TRUE(cache.seq_rm(*snapshot));
  EXPECT_EQ(cache.live_pages(PageGroup::Ring), 0);
  EXPECT_EQ(cache.live_pages(PageGroup::Global), 0);
}

// Retention gives way to admission: with one sequence the ring pool holds
// just the per-sequence bound, so a full-width step on top of the retained
// history does not fit; it is admitted after retention is dropped, and the
// boundary then follows the margin.
TEST(PagedCacheTest, RetentionGivesWayBeforeAStepIsRefused) {
  constexpr int kWindow = 128;
  PagedCache cache(geometry_of(0, 1, kWindow), config_of(4096, 1, 256, 64));
  const auto a = cache.seq_new();
  cache.retain_history(*a, true);
  for (int i = 0; i < 16; ++i) {
    ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(64, *a)));
    ASSERT_NE(cache.place_step(), nullptr);
    cache.end_step();
  }
  const int pool = cache.shape().max_pages(PageGroup::Ring) - 1;
  ASSERT_GT(cache.live_pages(PageGroup::Ring) + 256 / P, pool);
  ASSERT_TRUE(cache.declare_step(std::vector<int32_t>(256, *a)));
  ASSERT_NE(cache.place_step(), nullptr);
  cache.end_step();
  EXPECT_EQ(
      cache.retained_from(*a),
      (16 * 64 + 256 - kWindow + 1 - 64) / P * P + kWindow - 1);
}
