from typing import Dict

from transformers import Wav2Vec2ForPreTraining, TrainingArguments, Wav2Vec2FeatureExtractor

from ..data_preprocessing import load_unlabeled_dataset, UnlabeledWaveDataCollator
from ..logger import CsvLoggerCallback
from ..pipeline.base import Pipeline
from ..trainer import Wav2Vec2PreTrainer


class Wav2Vec2PretrainingPipeline(Pipeline):
    config: Dict
    output_dir: str
    log_csv_path: str

    def __init__(self, config_path: str):
        super().__init__(config_path)
        self._extract_configs(self.config)

        self._feature_extractor = self._make_feature_extractor()
        self._model = self._make_model()

        self._train_dataset, _ = self._make_datasets()
        self._data_collator = self._make_data_collator()
        self._training_args = self._build_training_args()
        self._logger_callback = self._build_logger_callback()

        self.trainer = self._make_trainer()

    def _extract_configs(self, config: Dict):
        self._dataset_config = config.get("dataset")

        self._feature_extractor_config = config.get("processor", {}).get("feature_extractor")
        self._base_model_config = config.get("base_model")

        self._masking_config = config.get("pre_training", {}).get("masking")
        self._training_loop_config = config.get("pre_training", {}).get("training_loop")
        self._logging_and_saving_config = config.get("logging_and_saving")

    def _make_feature_extractor(self):
        return Wav2Vec2FeatureExtractor.from_pretrained(
            self._feature_extractor_config["checkpoint"],
            **self._feature_extractor_config.get("override", {})
        )

    def _make_model(self):
        return Wav2Vec2ForPreTraining.from_pretrained(
            self._base_model_config["checkpoint"],
            **self._base_model_config.get("override", {})
        )

    def _make_datasets(self):
        sample_rate = self._feature_extractor.sampling_rate

        train_dataset = load_unlabeled_dataset(sampling_rate=sample_rate, **self._dataset_config['train'])

        return train_dataset, None  # We don't have val_dataset in unsupervised training

    def _make_data_collator(self):
        return UnlabeledWaveDataCollator(
            feature_extractor=self._feature_extractor,
            padding=True
        )

    def _calculate_log_steps(self):
        eval_ratio = self._logging_and_saving_config["ratio_in_each_epoch"]
        per_device_train_batch_size = self._training_loop_config["per_device_train_batch_size"]
        gradient_accumulation_steps = self._training_loop_config["gradient_accumulation_steps"]
        effective_batch_size = per_device_train_batch_size * gradient_accumulation_steps
        steps_per_epoch = max(1, int(len(self._train_dataset) / effective_batch_size))
        log_steps = max(1, int(steps_per_epoch * eval_ratio))
        return log_steps

    def _build_training_args(self) -> TrainingArguments:
        log_steps = self._calculate_log_steps()
        return TrainingArguments(
            evaluation_strategy="steps",
            save_strategy="steps",
            logging_strategy="steps",
            eval_steps=log_steps,
            save_steps=log_steps,
            logging_steps=log_steps,
            output_dir=self.output_dir,
            **self._training_loop_config,
        )

    def _make_trainer(self):
        return Wav2Vec2PreTrainer(
            model=self._model,
            args=self._training_args,
            train_dataset=self._train_dataset,
            data_collator=self._data_collator,
            callbacks=[self._logger_callback],
            **self._masking_config,
        )

    def _build_logger_callback(self):
        return CsvLoggerCallback(
            self.log_csv_path
        )
