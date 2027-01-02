/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#include <executorch/examples/models/muse-glimmer/runtime/atem/atem_provider.h>
#include <executorch/extension/llm/serving/detail/text_output.h>
#include <pytorch/tokenizers/hf_tokenizer.h>
#include <iostream>
#include <stdexcept>

namespace {
namespace llm = executorch::extension::llm;
using Json = nlohmann::json;
using Token = llm::batching::Token;
constexpr int kVocab = 202048;
const std::vector<uint64_t> kStops{200001, 200008};

Json replay(
    const executorch::examples::llm_server::GenerationConstraintProvider&
        provider,
    tokenizers::HFTokenizer& tokenizer,
    const Json& request) {
  auto prepared = provider.compile(request.at("descriptor").dump());
  auto cursor = prepared.constraint->fork(); // the generation, not a draft
  if (!cursor || !prepared.proof)
    throw std::runtime_error("missing generation reader");
  size_t fills = 0, free_rows = 0, accepts = 0, rejects = 0;
  Json decisions = Json::array(), probes = Json::array(), terminal;
  bool can_publish = true;
  llm::serving::detail::TextOutput output(
      tokenizer, 1, kStops, {}, [&](const std::string& text) {
        Json frame;
        if (can_publish && !prepared.proof->annotate(text, frame))
          throw std::runtime_error("unannotated retained output");
      });
  std::vector<int32_t> mask((kVocab + 31) / 32);
  auto probe = [&](Token token) {
    if (token >= kVocab || cursor->terminated())
      throw std::runtime_error("invalid fixture token or token after terminal");
    bool allowed = true;
    if (cursor->unrestricted_next()) {
      ++free_rows;
    } else {
      ++fills;
      if (!cursor->fill_mask(mask.data(), mask.size()))
        throw std::runtime_error("required mask unavailable");
      allowed = (static_cast<uint32_t>(mask[token / 32]) >> (token % 32)) & 1U;
    }
    auto draft = cursor->fork();
    if (!draft || draft->accept(token) != allowed)
      throw std::runtime_error("draft acceptance disagrees with mask");
    return allowed;
  };
  for (const auto token : request.at("ids").get<std::vector<Token>>()) {
    const bool allowed = probe(token);
    decisions.push_back(allowed);
    if (!allowed) {
      ++rejects;
      break;
    }
    if (!cursor->accept(token))
      throw std::runtime_error("owner and draft disagree");
    ++accepts;
    if (can_publish) {
      can_publish = cursor->on_retained({token}, false);
      if (can_publish &&
          output.append({token}) != executorch::runtime::Error::Ok)
        throw std::runtime_error("retained token did not decode");
    }
  }
  if (rejects == 0) {
    for (const auto token : request.at("probes").get<std::vector<Token>>()) {
      bool allowed = probe(token);
      probes.push_back(allowed);
      rejects += !allowed;
    }
    if (can_publish && cursor->on_retained({}, true)) {
      output.finish();
      auto ids = output.generated_token_ids();
      if (ids && !prepared.proof->finish(*ids, terminal))
        throw std::runtime_error("invalid terminal receipt");
    }
  }
  return {
      {"token_accepts", accepts},
      {"mask_rejections", rejects},
      {"mask_fills", fills},
      {"free_rows", free_rows},
      {"terminated", cursor->terminated()},
      {"decision", std::move(decisions)},
      {"probes", std::move(probes)},
      {"terminal", std::move(terminal)}};
}
} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: atem_reference_gate LOCAL_GLIMMER_TOKENIZER_DIR\n";
    return 2;
  }
  try {
    tokenizers::HFTokenizer tokenizer;
    if (tokenizer.load(argv[1]) != tokenizers::Error::Ok)
      throw std::runtime_error("could not load test tokenizer");
    auto provider =
        llm::muse_glimmer::atem::make_provider(argv[1], kVocab, kStops);
    for (std::string line; std::getline(std::cin, line);) {
      std::cout << replay(provider, tokenizer, Json::parse(line)).dump()
                << std::endl;
    }
  } catch (const std::exception& error) {
    std::cerr << "ATEM reference test failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
