# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json

import pytest

pytest.importorskip("pydantic", reason="requires llm_server serving dependencies")
pytest.importorskip("jsonschema", reason="requires llm_server serving dependencies")
pytest.importorskip("regex", reason="requires llm_server serving dependencies")
transformers = pytest.importorskip("transformers")

from executorch.examples.models.muse_glimmer.serving import chat_template  # noqa: E402


def _tokenizer_dir(tmp_path, tokenizer_class):
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": tokenizer_class})
    )
    return tmp_path


def test_refuses_transformers_4_for_tokenizers_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(transformers, "__version__", "4.57.1")
    with pytest.raises(RuntimeError, match="needs transformers 5 or newer"):
        chat_template.MuseGlimmerChatTemplate(
            str(_tokenizer_dir(tmp_path, "TokenizersBackend"))
        )


def test_accepts_transformers_5_for_tokenizers_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(transformers, "__version__", "5.20.0")
    chat_template.require_tokenizer_class(_tokenizer_dir(tmp_path, "TokenizersBackend"))


def test_leaves_other_classes_to_the_loader(tmp_path, monkeypatch):
    # Transformers 5 loads a stale class name as TokenizersBackend, and reports
    # an unknown one itself.
    monkeypatch.setattr(transformers, "__version__", "5.20.0")
    chat_template.require_tokenizer_class(_tokenizer_dir(tmp_path, "NoSuchTokenizer"))
    monkeypatch.setattr(transformers, "__version__", "4.57.1")
    chat_template.require_tokenizer_class(
        _tokenizer_dir(tmp_path, "PreTrainedTokenizerFast")
    )


def test_skips_a_config_without_a_tokenizer_class(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text("{}")
    chat_template.require_tokenizer_class(tmp_path)
    chat_template.require_tokenizer_class(tmp_path / "missing")


def test_a_stale_class_loads_on_transformers_5(tmp_path):
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("needs transformers 5")
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {"<unk>": 0, "<|begin_of_text|>": 1, "hello": 2}
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "NoSuchTokenizer",
                "bos_token": "<|begin_of_text|>",
                "unk_token": "<unk>",
            }
        )
    )
    template = chat_template.MuseGlimmerChatTemplate(str(tmp_path))
    assert template.count_tokens("hello") == 1
