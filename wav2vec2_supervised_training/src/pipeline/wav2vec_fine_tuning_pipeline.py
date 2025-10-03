from typing import Dict

import os

from transformers import (
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
    Wav2Vec2ForCTC,
    TrainingArguments,
    Trainer
)

from ..data_preprocessing import load_and_prepare_dataset, LabeledWaveDataCollator
from ..file_utils import PathToExist, load_yaml
from ..logger import CsvLoggerCallback
from ..metrics import AsrMetricsCalculator
from .base import Pipeline


class Wav2Vec2CTCTrainer(Pipeline):
    config: Dict
    output_dir: str
    log_csv_path: str

    def __init__(self, config_path: str):
        super().__init__(config_path)
        self._extract_configs(self.config)

        self._processor = self._make_processor()
        self._model = self._make_model()

        self._train_dataset, self._val_dataset = self._make_datasets()
        self._data_collator = self._make_data_collector()
        self._metrics_calculator = self._make_metrics_calculator()
        self._training_args = self._build_training_args()
        self._logger_callback = self._build_logger_callback()

        self.trainer = self._make_trainer()

    def _extract_configs(self, config):
        self.raw_config = config
        self.tokenizer_config = config['processor']['tokenizer']
        self.feature_extractor_config = config["processor"]['feature_extractor']
        self.dataset_config = config["dataset"]
        self.base_model_config = config["base_model"]
        self.train_config = config["train"]
        self.logging_and_saving_config = config["logging_and_saving"]

    def _make_processor(self):
        tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(
            self.tokenizer_config["checkpoint"])
        feature_extractor = Wav2Vec2FeatureExtractor(
            **self.feature_extractor_config)

        return Wav2Vec2Processor(
            tokenizer=tokenizer,
            feature_extractor=feature_extractor
        )

    def _make_datasets(self):
        train_dataset = load_and_prepare_dataset(
            processor=self._processor, **self.dataset_config["train"])
        val_dataset = load_and_prepare_dataset(
            processor=self._processor, **self.dataset_config["val"])

        return train_dataset, val_dataset

    def _make_data_collector(self):
        return LabeledWaveDataCollator(
            processor=self._processor,
            padding=True
        )

    def _make_metrics_calculator(self):
        return AsrMetricsCalculator(
            self._processor
        )

    def _make_model(self):
        model = Wav2Vec2ForCTC.from_pretrained(
            self.base_model_config["checkpoint"],
            pad_token_id=self._processor.tokenizer.pad_token_id,
            vocab_size=len(self._processor.tokenizer),
            **self.base_model_config["override"],
        )

        if self.train_config.get("freeze_learnable_feature_extractor", False):
            model.freeze_feature_extractor()

        return model

    def _calculate_log_steps(self):
        eval_ratio = self.logging_and_saving_config["ratio_in_each_epoch"]
        per_device_train_batch_size = self.train_config['training_arguments']["per_device_train_batch_size"]
        gradient_accumulation_steps = self.train_config['training_arguments']["gradient_accumulation_steps"]
        effective_batch_size = per_device_train_batch_size * gradient_accumulation_steps
        steps_per_epoch = max(
            1, int(len(self._train_dataset) / effective_batch_size))
        log_steps = max(1, int(steps_per_epoch * eval_ratio))
        return log_steps

    def _build_training_args(self) -> TrainingArguments:
        log_steps = self._calculate_log_steps()

        return TrainingArguments(
            save_strategy="steps",
            logging_strategy="steps",
            evaluation_strategy="steps",
            save_steps=log_steps,
            logging_steps=log_steps,
            eval_steps=log_steps,
            output_dir=self.output_dir,
            **self.train_config['training_arguments'],
        )

    def _build_logger_callback(self):
        return CsvLoggerCallback(
            self.log_csv_path
        )

    def _make_trainer(self):
        return Trainer(
            model=self._model,
            args=self._training_args,
            train_dataset=self._train_dataset,
            eval_dataset=self._val_dataset,
            tokenizer=self._processor.feature_extractor,
            data_collator=self._data_collator,
            compute_metrics=self._metrics_calculator,
            callbacks=[self._logger_callback],
        )
