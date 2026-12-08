/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
#pragma once
// constants for LLM runtime
namespace executorch::extension::llm {

// Runtime metadata key constants
inline constexpr auto kEnableDynamicShape = "enable_dynamic_shape";
inline constexpr auto kBosId = "get_bos_id";
inline constexpr auto kEosIds = "get_eos_ids";
inline constexpr auto kMaxSeqLen = "get_max_seq_len";
// Names the I/O contract of the program's methods,
// which selects the IOManager that drives them.
inline constexpr auto kIoContract = "get_io_contract";
inline constexpr auto kMaxContextLen = "get_max_context_len";
inline constexpr auto kIsRingOnly = "get_is_ring_only";
inline constexpr auto kVocabSize = "get_vocab_size";
inline constexpr auto kActivationDtype = "get_activation_dtype";
inline constexpr auto kLogitsToKeepMode = "get_logits_to_keep_mode";
inline constexpr auto kNumCaches = "get_n_caches";
inline constexpr auto kKVHeads = "get_kv_heads";
inline constexpr auto kHeadDims = "get_head_dims";
inline constexpr auto kWindows = "get_windows";
inline constexpr auto kOffGraphKVFormats = "get_offgraph_kv_formats";
inline constexpr auto kUseKVCache = "use_kv_cache";
inline constexpr auto kUseSDPAWithKVCache = "use_sdpa_with_kv_cache";

// Multimodal method name conventions
inline constexpr auto kVisionEncoderMethod = "vision_encoder";
inline constexpr auto kAudioEncoderMethod = "audio_encoder";
inline constexpr auto kTokenEmbeddingMethod = "token_embedding";
inline constexpr auto kTextModelMethod = "text_decoder";

// Text method name conventions. A single-method PTE exports kForwardMethod; a
// two-method PTE exports kPrefillMethod and kDecodeMethod instead, and is run
// with a dedicated decoder runner per stage.
inline constexpr auto kForwardMethod = "forward";
inline constexpr auto kPrefillMethod = "prefill";
inline constexpr auto kDecodeMethod = "decode";

} // namespace executorch::extension::llm
