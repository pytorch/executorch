# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
from typing import Dict, List, Optional, Tuple, Type, Union

import torch
from executorch.examples.qualcomm.oss_scripts.llama import LLMModelConfig
from executorch.examples.qualcomm.oss_scripts.llama.dataset.collators import (
    GroupedModalityEncoderCollator,
    LLMCalibCollator,
    LLMTrainingCollator,
)
from executorch.examples.qualcomm.oss_scripts.llama.dataset.config import DataConfig
from executorch.examples.qualcomm.oss_scripts.llama.dataset.datasets import (
    LLMDataset,
    ModalityEncoderDataset,
)
from executorch.examples.qualcomm.oss_scripts.llama.dataset.loaders import (
    collect_lm_eval_tokens,
    load_audio_file,
    load_conversation_samples,
    load_hf_chat_dataset,
)
from executorch.examples.qualcomm.oss_scripts.llama.dataset.preprocessors import (
    ModalityPreprocessor,
)
from executorch.examples.qualcomm.oss_scripts.llama.dataset.schema import MessageSample
from executorch.examples.qualcomm.oss_scripts.llama.decoder_constants import (
    AUDIO_ENCODER,
    TEXT_DECODER,
    TEXT_ENCODER,
    TOK_EMBEDDING,
    VISION_ENCODER,
)
from executorch.examples.qualcomm.oss_scripts.llama.encoder.encoder_config import (
    AudioModalityConfig,
    MultiModalityConfig,
    VisionModalityConfig,
)
from executorch.examples.qualcomm.oss_scripts.llama.masking_utils import AttentionMask
from executorch.examples.qualcomm.oss_scripts.llama.tokenizer import TokenizerWrapper
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from transformers.image_utils import load_image

logger = logging.getLogger(__name__)

_ALL_MODALITY_KEYS = (
    AUDIO_ENCODER,
    TEXT_ENCODER,
    VISION_ENCODER,
    TOK_EMBEDDING,
    TEXT_DECODER,
)


class DecoderDatasetBuilder:
    """Builds LLMDataset instances. Each from_* method corresponds to one data source.

    Datasets contain raw (unpadded) token sequences. Padding, masking, and label
    generation are handled by the collators owned by DatasetBuilder.
    """

    def __init__(
        self,
        tokenizer_wrapper: TokenizerWrapper,
        max_context_len: int,
        is_multimodal: bool = False,
    ):
        self._tokenizer_wrapper = tokenizer_wrapper
        self._max_context_len = max_context_len
        self._is_multimodal = is_multimodal

    def from_conversation(
        self,
        samples: List[MessageSample],
        audio_token_counts: Optional[List[List[int]]] = None,
    ) -> LLMDataset:
        max_context_len = self._max_context_len
        sequences = []
        for i, sample in enumerate(samples):
            prompt = self._tokenizer_wrapper.apply_chat_template(sample.messages)
            if self._is_multimodal:
                prompt = self._tokenizer_wrapper.prepare_multimodal_prompt(
                    prompt,
                    None if audio_token_counts is None else audio_token_counts[i],
                )
            tokens = self._tokenizer_wrapper.tokenizer.encode(
                prompt, bos=True, eos=False
            )
            if self._is_multimodal and len(tokens) > max_context_len:
                raise ValueError(
                    f"Sample: {prompt}\n"
                    f"has {len(tokens)} tokens which exceeds "
                    f"max_context_len={max_context_len}."
                )
            sequences.extend(
                tokens[i : i + max_context_len]
                for i in range(0, len(tokens), max_context_len)
            )
        return LLMDataset(sequences)

    def from_lm_eval(
        self,
        tasks: Union[str, List[str]],
        limit: int,
        num_fewshot: Optional[int] = None,
    ) -> LLMDataset:
        sequences = collect_lm_eval_tokens(
            tokenizer=self._tokenizer_wrapper.tokenizer,
            max_context_length=self._max_context_len,
            vocab_size=self._tokenizer_wrapper.vocab_size,
            tasks=tasks,
            tasks_limit=limit,
            num_fewshot=num_fewshot,
        )
        return LLMDataset(sequences)

    def from_hf_source(
        self,
        dataset_name: str,
        num_samples: int,
    ) -> LLMDataset:
        """Build an LLMDataset from a HuggingFace dataset.

        Populates assistant_masks so training computes loss only on assistant-response
        tokens (assistant-only loss), ignoring user and system turns. Plain-text corpora
        with no assistant turns yield all-zero masks, which fall back to full causal
        next-token labels at collation time.
        """
        sequences, assistant_masks = load_hf_chat_dataset(
            dataset_name,
            self._tokenizer_wrapper,
            self._max_context_len,
            num_samples=num_samples,
        )
        return LLMDataset(sequences, assistant_masks=assistant_masks)

    def from_tokens(self, token_ids: List[int]) -> LLMDataset:
        """Wrap a single pre-tokenized sequence in an LLMDataset."""
        return LLMDataset([token_ids])


class EncoderDatasetBuilder:
    """Builds modality-encoder Datasets."""

    def __init__(
        self,
        llm_config: LLMModelConfig,
        tokenizer_wrapper: TokenizerWrapper,
    ):
        self.llm_config = llm_config
        self._preprocessor = ModalityPreprocessor(llm_config.repo_id)
        self._tokenizer_wrapper = tokenizer_wrapper

    def load_multimodal_inputs(
        self,
        config: Type[MultiModalityConfig],
        prompt: str,
        paths: List[str],
    ) -> List[Tuple[torch.Tensor, ...]]:
        if issubclass(config, AudioModalityConfig) and hasattr(
            config, "preprocess_audio"
        ):
            return [(config.preprocess_audio(p),) for p in paths]
        if issubclass(config, AudioModalityConfig):
            return [
                self._preprocessor.preprocess_audio(
                    config, prompt, load_audio_file(p, self.llm_config.repo_id)
                )
                for p in paths
            ]
        elif issubclass(config, VisionModalityConfig):
            return self._preprocessor.preprocess_images(
                config, prompt, [load_image(p) for p in paths]
            )
        raise NotImplementedError(f"Unsupported config type: {config}")

    def from_message_samples(
        self,
        samples: List[MessageSample],
        modality: str,
        *,
        group_by_sample: bool = False,
    ) -> Optional[ModalityEncoderDataset]:
        """Build calibration datasets for each encoder modality."""
        config = self.llm_config.modality_encoders.get(modality)
        if config is None or not samples:
            return None

        keys = {AUDIO_ENCODER: "audio", VISION_ENCODER: "image"}
        supported_keys = {keys[m] for m in self.llm_config.modality_encoders}
        modality_data = []
        for sample in samples:
            if isinstance(sample.files, dict):
                if unsupported := sample.files.keys() - supported_keys:
                    raise ValueError(
                        f"Unsupported calibration media: {sorted(unsupported)}"
                    )
                paths = sample.files.get(keys[modality], [])
            elif len(supported_keys) == 1:
                paths = sample.files
            elif sample.files:
                raise ValueError(
                    'Use a files mapping with "image" and/or "audio" keys.'
                )
            else:
                paths = []

            if paths:
                prompt = self._tokenizer_wrapper.apply_chat_template(sample.messages)
                inputs = self.load_multimodal_inputs(config, prompt, paths)
            else:
                inputs = []
            if group_by_sample:
                modality_data.append(inputs)
            else:
                modality_data.extend(inputs)
        return ModalityEncoderDataset(modality_data)


class DatasetBuilder:
    """Orchestrates DecoderDatasetBuilder and EncoderDatasetBuilder for calibration or training."""

    def __init__(
        self,
        data_config: DataConfig,
        llm_config: LLMModelConfig,
        tokenizer_wrapper: TokenizerWrapper,
        attn_mask: AttentionMask,
    ):
        self._data_config = data_config
        self._llm_config = llm_config
        self._tokenizer_wrapper = tokenizer_wrapper
        self._attn_mask = attn_mask
        self._is_multimodal = bool(llm_config.modality_encoders)
        self._text_decoder_dataset_builder = DecoderDatasetBuilder(
            tokenizer_wrapper=tokenizer_wrapper,
            max_context_len=data_config.max_context_len,
            is_multimodal=self._is_multimodal,
        )
        self._modality_encoder_dataset_builder: Optional[EncoderDatasetBuilder] = (
            EncoderDatasetBuilder(
                llm_config=llm_config, tokenizer_wrapper=tokenizer_wrapper
            )
            if self._is_multimodal
            else None
        )

        # Collator for multimodal encoders
        self._encoder_collator = GroupedModalityEncoderCollator()
        # Collator for PTQ calibration: pads tokens and builds attention masks.
        self._calib_collator = LLMCalibCollator(
            self._attn_mask,
            self._data_config.max_context_len,
            self._data_config.token_dtype,
        )
        # Collator for QAT training: pads tokens, builds masks, and labels.
        self._train_collator = LLMTrainingCollator(
            self._attn_mask,
            self._data_config.max_context_len,
            self._data_config.token_dtype,
        )

    def build_calib_dataloaders(self) -> Dict[str, Optional[DataLoader]]:
        """Calibration DataLoaders for all modalities; all modality keys always present."""
        cfg = self._data_config
        datasets: Dict[str, Dataset] = {}

        samples: List[MessageSample] = load_conversation_samples(cfg.calib_samples)

        datasets.update(self._build_encoder_datasets(samples))
        audio_token_counts = self._audio_token_counts(datasets.get(AUDIO_ENCODER))

        # build decoder datasets
        decoder_datasets: List[Dataset] = list(
            filter(
                None,
                [
                    # build from samples
                    (
                        self._text_decoder_dataset_builder.from_conversation(
                            samples, audio_token_counts
                        )
                        if samples
                        else None
                    ),
                    # build from lm tasks
                    (
                        self._text_decoder_dataset_builder.from_lm_eval(
                            cfg.calib_tasks, cfg.calib_limit, cfg.calib_num_fewshot
                        )
                        if cfg.calib_tasks is not None
                        else None
                    ),
                    # build from huggingface source
                    (
                        self._text_decoder_dataset_builder.from_hf_source(
                            cfg.calib_hf_dataset, cfg.calib_hf_limit
                        )
                        if cfg.calib_hf_dataset is not None
                        else None
                    ),
                ],
            )
        )
        if not decoder_datasets:
            raise ValueError(
                "No calibration data specified. Provide at least one of: "
                "--calib_tasks, --calib_samples, --calib_hf_dataset."
            )

        datasets[TEXT_DECODER] = (
            ConcatDataset(decoder_datasets)
            if len(decoder_datasets) > 1
            else decoder_datasets[0]
        )
        self._log_dataset_stats(datasets, cfg.batch_size, phase="calibration")

        return dict.fromkeys(_ALL_MODALITY_KEYS) | {
            modality: DataLoader(
                dataset,
                # Encoders are forced to batch_size=1: multi-batch quantization is not yet supported.
                batch_size=cfg.batch_size if modality == TEXT_DECODER else 1,
                shuffle=False,
                drop_last=cfg.batch_size > 1 if modality == TEXT_DECODER else False,
                collate_fn=(
                    self._calib_collator
                    if modality == TEXT_DECODER
                    else self._encoder_collator
                ),
            )
            for modality, dataset in datasets.items()
        }

    def build_qat_dataloaders(
        self,
    ) -> Tuple[
        Dict[str, Optional[DataLoader]],
        Dict[str, Optional[DataLoader]],
        Dict[str, Optional[DataLoader]],
    ]:
        """Build calib/train/val DataLoaders for QAT.

        --calib_tasks provides the calibration set and --train_tasks /
        --train_hf_dataset provide the training set. An optional val split is
        cut from the training pool via --train_val_ratio.

        Returns three modality-keyed dicts: (calib_loaders, train_loaders, val_loaders).
        Only TEXT_DECODER carries non-None loaders.
        """
        if self._is_multimodal:
            raise NotImplementedError(
                "QAT is not supported for multimodal models yet. "
                "build_qat_dataloaders operates on the text decoder only."
            )

        cfg = self._data_config

        # Explicit split calibration dataset and training dataset
        calib_datasets: List[Dataset] = list(
            filter(
                None,
                [
                    # build from samples
                    (
                        self._text_decoder_dataset_builder.from_conversation(
                            load_conversation_samples(cfg.calib_samples)
                        )
                        if cfg.calib_samples
                        else None
                    ),
                    # build from lm tasks
                    (
                        self._text_decoder_dataset_builder.from_lm_eval(
                            cfg.calib_tasks, cfg.calib_limit
                        )
                        if cfg.calib_tasks is not None
                        else None
                    ),
                    # build from huggingface source
                    (
                        self._text_decoder_dataset_builder.from_hf_source(
                            cfg.calib_hf_dataset, cfg.calib_hf_limit
                        )
                        if cfg.calib_hf_dataset is not None
                        else None
                    ),
                ],
            )
        )
        train_datasets: List[Dataset] = list(
            filter(
                None,
                [
                    # build from lm tasks
                    (
                        self._text_decoder_dataset_builder.from_lm_eval(
                            cfg.train_tasks, cfg.train_limit
                        )
                        if cfg.train_tasks is not None
                        else None
                    ),
                    # build from huggingface source
                    (
                        self._text_decoder_dataset_builder.from_hf_source(
                            cfg.train_hf_dataset,
                            cfg.train_hf_limit,
                        )
                        if cfg.train_hf_dataset is not None
                        else None
                    ),
                ],
            )
        )
        calib_full = (
            ConcatDataset(calib_datasets)
            if len(calib_datasets) > 1
            else calib_datasets[0]
        )
        train_full = (
            ConcatDataset(train_datasets)
            if len(train_datasets) > 1
            else train_datasets[0]
        )
        self._log_dataset_stats(
            {TEXT_DECODER: calib_full}, cfg.batch_size, phase="qat-calibration"
        )
        self._log_dataset_stats(
            {TEXT_DECODER: train_full}, cfg.batch_size, phase="qat-training"
        )
        calib_loader = DataLoader(
            calib_full,
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=cfg.batch_size > 1,
            collate_fn=self._calib_collator,
        )
        train_loader, val_loader = self._split_train_val(
            train_full,
            train_val_ratio=cfg.train_val_ratio,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
            train_collator=self._train_collator,
        )

        return (
            dict.fromkeys(_ALL_MODALITY_KEYS) | {TEXT_DECODER: calib_loader},
            dict.fromkeys(_ALL_MODALITY_KEYS) | {TEXT_DECODER: train_loader},
            dict.fromkeys(_ALL_MODALITY_KEYS) | {TEXT_DECODER: val_loader},
        )

    def _build_encoder_datasets(
        self, samples: List[MessageSample]
    ) -> Dict[str, ModalityEncoderDataset]:
        if self._modality_encoder_dataset_builder is None:
            return {}
        datasets = {}
        for modality in self._llm_config.modality_encoders:
            dataset = self._modality_encoder_dataset_builder.from_message_samples(
                samples, modality, group_by_sample=True
            )
            if dataset is not None:
                datasets[modality] = dataset
        return datasets

    def _audio_token_counts(
        self, dataset: Optional[ModalityEncoderDataset]
    ) -> Optional[List[List[int]]]:
        if len(self._llm_config.modality_encoders) < 2 or dataset is None:
            return None
        return [
            [
                self._llm_config.audio_encoder.output_token_count(inputs[0])
                for inputs in group
            ]
            for group in dataset.data
        ]

    def build_runtime_dataloader(
        self,
        message: MessageSample,
    ) -> Dict[str, Optional[DataLoader]]:
        datasets = self._build_encoder_datasets([message])
        datasets[TEXT_DECODER] = self._text_decoder_dataset_builder.from_conversation(
            [message], self._audio_token_counts(datasets.get(AUDIO_ENCODER))
        )

        return dict.fromkeys(_ALL_MODALITY_KEYS) | {
            modality: DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                collate_fn=(
                    self._calib_collator
                    if modality == TEXT_DECODER
                    else self._encoder_collator
                ),
            )
            for modality, dataset in datasets.items()
        }

    @staticmethod
    def _split_train_val(
        dataset: Dataset,
        train_val_ratio: float,
        batch_size: int,
        seed: int,
        train_collator,
    ) -> Tuple[DataLoader, Optional[DataLoader]]:
        n_total = len(dataset)
        n_train = max(1, int(n_total * train_val_ratio))
        n_val = n_total - n_train

        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(n_total, generator=generator).tolist()

        train_loader = DataLoader(
            Subset(dataset, indices[:n_train]),
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=train_collator,
        )
        val_loader: Optional[DataLoader] = (
            DataLoader(
                Subset(dataset, indices[n_train:]),
                batch_size=batch_size,
                shuffle=False,
                drop_last=True,
                collate_fn=train_collator,
            )
            if n_val > 0
            else None
        )
        logging.info(
            "QAT train/val split (seed=%d): total=%d  train=%d  val=%d",
            seed,
            n_total,
            n_train,
            n_val,
        )
        # With drop_last=True a train subset smaller than batch_size yields zero
        # batches.
        if len(train_loader) == 0:
            raise ValueError(
                f"QAT train split has {n_train} samples but batch_size={batch_size} "
                f"with drop_last=True yields 0 batches. Increase the training data "
                f"(e.g. --train_limit) or reduce --batch_size."
            )
        return train_loader, val_loader

    @staticmethod
    def _log_dataset_stats(
        datasets: Dict[str, Dataset],
        batch_size: int,
        phase: str = "calibration",
    ) -> None:
        """Log sample/batch counts per modality; raises if any dataset < batch_size."""
        for modality, ds in datasets.items():
            n = len(ds)
            n_batches = n // batch_size
            dropped = n - n_batches * batch_size
            drop_str = f" ({dropped} dropped)" if batch_size > 1 and dropped else ""
            logging.info(
                "%s '%s': %d samples, batch_size=%d, %d batches%s",
                phase,
                modality,
                n,
                batch_size,
                n_batches,
                drop_str,
            )
            if batch_size > 1 and n < batch_size:
                raise ValueError(
                    f"{phase} '{modality}' has {n} samples but "
                    f"batch_size={batch_size}. "
                    "Increase the data limit or reduce the batch size."
                )
