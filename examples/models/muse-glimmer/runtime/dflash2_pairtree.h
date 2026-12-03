/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once

// PairTree DFlash2: a bounded proposal tree over one owner's DFlash2 candidate
// table, verified by the target in a single forward. Follows the PairTree
// reference builder (github.com/Eliran-Turgeman/pairtree, dflash2_pairwise_k16)
// node for node: best-first expansion of prefixes scored by the retained unary
// mass plus the selector's pairwise log-softmax. Its float32 reductions are
// emulated with double accumulation, so near-ties within a fraction of an ulp
// may order differently.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <queue>
#include <vector>

namespace executorch::extension::llm::pairtree {

// The most verify rows one PairTree DFlash2 round sends to the target.
inline constexpr int kMaxRows = 256;

// One owner's node budget when `owners` trees, each rooted at its owner's
// anchor, share a target forward of `rows` tokens, and its context has `room`
// positions past the anchor.
inline int round_budget(int budget, int rows, int owners, int room) {
  return std::min({budget, rows / owners - 1, room});
}

struct Node {
  std::int64_t token;
  int parent; // node index; -1 = the anchor
  int depth; // 1 = the first proposal
  double score; // cumulative log score
};

// One owner's table, for `steps` proposals with `top_k` candidates each.
struct Candidates {
  const std::int64_t* ids; // [steps, top_k]
  // [steps, top_k, top_k] selector logits; row p conditions on the previous
  // proposal's candidate p. Step 0 reads row 0.
  const float* scores;
  // [steps, top_k + 1]: the candidates' unary draft logits, then the
  // full-vocabulary logsumexp.
  const float* extras;
  int steps;
  int top_k;
};

namespace detail {

// torch's float32 logsumexp and log_softmax, accumulated in double.
inline float logsumexp(const float* x, int n) {
  float max = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n; ++i) {
    max = std::max(max, x[i]);
  }
  const float shift = std::isinf(max) ? 0.0f : max;
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    sum += std::exp(static_cast<double>(x[i] - shift));
  }
  return static_cast<float>(static_cast<float>(std::log(sum)) + max);
}

inline void log_softmax(const float* x, int n, float* out) {
  const float max = *std::max_element(x, x + n);
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    sum += std::exp(static_cast<double>(x[i] - max));
  }
  const float log_sum = static_cast<float>(std::log(sum));
  for (int i = 0; i < n; ++i) {
    out[i] = (x[i] - max) - log_sum;
  }
}

struct Entry {
  double score;
  // Candidate index per depth; the reference breaks score ties on it.
  std::vector<int> path;
  int parent;
};

struct Later {
  bool operator()(const Entry& a, const Entry& b) const {
    if (a.score != b.score) {
      return a.score < b.score;
    }
    return std::lexicographical_compare(
        b.path.begin(), b.path.end(), a.path.begin(), a.path.end());
  }
};

} // namespace detail

// The `budget` best nodes, parents before children, at most `steps` deep.
// nullopt where the reference refuses the table: retained candidate mass above
// one, a positive extension log score, or a node with two children of one
// token. Unlike the reference, a table with a non-finite value is refused too,
// so no NaN or infinity reaches a tree.
inline std::optional<std::vector<Node>> build(
    const Candidates& in,
    int budget) {
  const int k = in.top_k;
  const int steps = in.steps;
  if (k <= 0 || steps <= 0 || budget < 0) {
    return std::nullopt;
  }
  const auto row_count = static_cast<std::size_t>(steps) * k;
  if (!std::all_of(
          in.scores,
          in.scores + row_count * k,
          [](float v) { return std::isfinite(v); }) ||
      !std::all_of(in.extras, in.extras + row_count + steps, [](float v) {
        return std::isfinite(v);
      })) {
    return std::nullopt;
  }
  // Extension log scores: the step's retained unary mass plus the pairwise
  // conditional, [steps, k (predecessor), k].
  std::vector<float> extension(row_count * k);
  for (int t = 0; t < steps; ++t) {
    const float* extras = in.extras + static_cast<std::size_t>(t) * (k + 1);
    if (detail::logsumexp(extras, k) - extras[k] > 1e-5f) {
      return std::nullopt;
    }
  }
  for (int t = 0; t < steps; ++t) {
    const float* extras = in.extras + static_cast<std::size_t>(t) * (k + 1);
    const float retained = detail::logsumexp(extras, k) - extras[k];
    for (int p = 0; p < (t == 0 ? 1 : k); ++p) {
      float* out = extension.data() + (static_cast<std::size_t>(t) * k + p) * k;
      detail::log_softmax(
          in.scores + (static_cast<std::size_t>(t) * k + p) * k, k, out);
      for (int c = 0; c < k; ++c) {
        out[c] += retained;
      }
      if (*std::max_element(out, out + k) > 1e-5f) {
        return std::nullopt;
      }
    }
  }
  std::vector<Node> nodes;
  std::priority_queue<detail::Entry, std::vector<detail::Entry>, detail::Later>
      frontier;
  for (int c = 0; c < k; ++c) {
    frontier.push(
        {std::min<double>(extension[c], 0.0), std::vector<int>{c}, -1});
  }
  while (!frontier.empty() && static_cast<int>(nodes.size()) < budget) {
    const detail::Entry entry = frontier.top();
    frontier.pop();
    const int depth = static_cast<int>(entry.path.size());
    const int candidate = entry.path.back();
    nodes.push_back(
        {in.ids[static_cast<std::size_t>(depth - 1) * k + candidate],
         entry.parent,
         depth,
         entry.score});
    if (depth >= steps) {
      continue;
    }
    const int node = static_cast<int>(nodes.size()) - 1;
    const float* row = extension.data() +
        (static_cast<std::size_t>(depth) * k + candidate) * k;
    for (int c = 0; c < k; ++c) {
      std::vector<int> path = entry.path;
      path.push_back(c);
      frontier.push(
          {std::min<double>(entry.score + row[c], entry.score),
           std::move(path),
           node});
    }
  }
  // As the reference verifier, a parent may not have two children with one
  // token. Each node has at most k children.
  std::vector<std::vector<std::int64_t>> children(nodes.size() + 1);
  for (const auto& node : nodes) {
    auto& siblings = children[node.parent + 1];
    if (std::find(siblings.begin(), siblings.end(), node.token) !=
        siblings.end()) {
      return std::nullopt;
    }
    siblings.push_back(node.token);
  }
  return nodes;
}

struct Walk {
  std::vector<int> path; // accepted node indices, root to leaf
  std::int64_t token = -1; // the target's token after the path
};

// Greedy verification: predictions[0] is the target's argmax after the
// anchor, predictions[1 + i] after node i. Follows the child the target
// predicts until none matches. Children of a node carry distinct tokens.
inline Walk walk(
    const std::vector<Node>& nodes,
    const std::vector<std::int64_t>& predictions) {
  Walk result;
  int current = -1;
  while (true) {
    const std::int64_t want = predictions[current + 1];
    int next = -1;
    for (int i = current + 1; i < static_cast<int>(nodes.size()); ++i) {
      if (nodes[i].parent == current && nodes[i].token == want) {
        next = i;
        break;
      }
    }
    if (next < 0) {
      result.token = want;
      return result;
    }
    result.path.push_back(next);
    current = next;
  }
}

} // namespace executorch::extension::llm::pairtree
