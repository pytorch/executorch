/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once
#include <map>
#include <string>
#include <vector>

namespace executorch::extension::llm::muse_glimmer::atem {
namespace body_grammar_detail {
// A rule X recognizes the prefix consumed *on arrival* in state X. For an
// edge A --token--> B we emit B: A token, not A: token B. Thus a completed
// transition reduces immediately: the parser does not have to retain a pending
// return for each chunk of raw value or each parameter in a call.
using Rules = std::map<std::string, std::vector<std::string>>;
inline void edge(
    Rules& rules,
    const std::string& from,
    const std::string& symbol,
    const std::string& to) {
  rules[to].push_back(from + " " + symbol);
}

// We have consumed '<'. Follow the trie of possible literals. A new '<'
// starts an overlapping candidate; any other mismatch goes back to raw text.
inline void add_candidates(
    Rules& rules,
    const std::string& root,
    const std::map<std::string, std::string>& literals,
    const std::string& restart,
    bool unicode_mismatch) {
  struct Node {
    std::string state;
    std::map<char, size_t> next;
  };
  std::vector<Node> nodes{{root, {}}};
  for (const auto& [literal, destination] : literals) {
    size_t n = 0;
    for (char ch : literal) {
      auto [it, fresh] = nodes[n].next.emplace(ch, nodes.size());
      n = it->second;
      if (fresh)
        nodes.push_back({root + std::to_string(n), {}});
    }
    nodes[n].state = destination;
  }
  for (const auto& n : nodes) {
    if (n.next.empty())
      continue; // A leaf already names its destination.
    std::string excluded = "<";
    for (auto [ch, i] : n.next) {
      edge(rules, n.state, std::string("\"") + ch + '"', nodes[i].state);
      if (ch == '/')
        excluded += '\\';
      excluded += ch;
    }
    auto other = unicode_mismatch ? "/(?u:[^" + excluded + "])"
                                  : "/[^" + excluded + "\\xFF]";
    edge(rules, n.state, other + R"G([^<\xFF]*/)G", "raw");
    edge(rules, n.state, unicode_mismatch ? "sp" : "rawsp", "raw");
    edge(rules, n.state, "\"<\"", restart);
  }
}

inline std::string build() {
  std::string grammar =
      R"GRAMMAR(%llguidance {"no_forcing":true,"allow_invalid_utf8":true}
start: call
call: ws "<atem:function_calls>" ws "<atem:invoke name=\"@RECIPIENT@\">" ws close_invoke ws "</atem:function_calls>"
ws: /(?u:[ \t\r\n])/*
attribute: /(?u: name="[^"<>\r\n]*">)/
rawsp: <[12,200000,200002-200007,200009-202047]>
sp: <[200000,200002-200007,200009-202047]>
)GRAMMAR";
  Rules rules;
  rules["param"] = {"\"<atem:parameter\""};
  rules["close_invoke"] = {"\"</atem:invoke>\""}; // no arguments
  edge(rules, "param", "attribute", "raw");
  edge(rules, "raw", R"G(/[^<\xFF]+/)G", "raw");
  edge(rules, "raw", "rawsp", "raw"); // ID 12: the ordinary 0xff byte
  edge(rules, "raw", "\"<\"", "raw_lt");
  const std::map<std::string, std::string> close_param{
      {"/atem:parameter>", "after_close"}};
  add_candidates(rules, "raw_lt", close_param, "raw_lt", false);

  // Python str.isspace() in the terminal detector (not just ASCII XML ws).
  // After a candidate close, whitespace alone does not disambiguate it.
  const std::string space =
      R"(\x09-\x0d\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000)";
  edge(rules, "after_close", "/(?u:[" + space + "])/", "after_close");
  edge(rules, "after_close", "/(?u:[^<" + space + R"G(])[^<\xFF]*/)G", "raw");
  edge(rules, "after_close", "sp", "raw");
  edge(rules, "after_close", "\"<\"", "follower_lt");
  auto followers = close_param;
  followers.emplace("/atem:invoke>", "close_invoke");
  followers.emplace(
      "atem:parameter", "param"); // must be followed by a valid attribute
  add_candidates(rules, "follower_lt", followers, "retry_lt", true);
  add_candidates(rules, "retry_lt", close_param, "retry_lt", true);
  for (const auto& [state, alternatives] : rules) {
    grammar += state + ": ";
    for (size_t i = 0; i < alternatives.size(); ++i) {
      if (i)
        grammar += " | ";
      grammar += alternatives[i];
    }
    grammar += '\n';
  }
  return grammar;
}
} // namespace body_grammar_detail

inline const std::string& body_grammar_template() {
  static const std::string grammar = body_grammar_detail::build();
  return grammar;
}

inline std::vector<std::string> body_tokenizer_slices() {
  return {
      R"([^<\xFF/:>aeikmnoprtv][^<\xFF]*)",
      R"(/[^<\xFF]*)",
      R"(:[^<\xFF]*)",
      R"(>[^<\xFF]*)",
      R"(a[^<\xFF]*)",
      R"(e[^<\xFF]*)",
      R"(i[^<\xFF]*)",
      R"(k[^<\xFF]*)",
      R"(m[^<\xFF]*)",
      R"(n[^<\xFF]*)",
      R"(o[^<\xFF]*)",
      R"(p[^<\xFF]*)",
      R"(r[^<\xFF]*)",
      R"(t[^<\xFF]*)",
      R"(v[^<\xFF]*)",
      R"([\t\r\n ]+)",
      R"( [^<\xFF]*)",
      R"([^<\xFF]+)",
  };
}
} // namespace executorch::extension::llm::muse_glimmer::atem
