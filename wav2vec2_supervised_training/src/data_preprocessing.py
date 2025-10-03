import torch
import torchaudio
import pandas as pd
from datasets import Dataset
from dataclasses import dataclass
from torchaudio.functional import resample
from typing import Union
from transformers import Wav2Vec2Processor


def load_and_prepare_dataset(jsonl_path, processor, does_cache, cache_path):
    sample_rate = processor.feature_extractor.sampling_rate

    def preprocess_item(item):
        waveform, orig_sr = torchaudio.load(item['audio_filepath'])
        waveform = waveform[:1, :]  # Mono

        if orig_sr != sample_rate:
            waveform = resample(waveform, orig_freq=orig_sr,
                                new_freq=sample_rate)

        silence = torch.zeros((1, int(0.1 * sample_rate)))
        waveform = torch.cat([silence, waveform, silence], dim=1)

        input_values = processor(
            waveform.squeeze(), sampling_rate=sample_rate
        ).input_values[0]

        labels = processor(
            text=item['text']).input_ids if 'text' in item and item['text'] else []

        return {
            "input_values": input_values,
            "input_length": len(input_values),
            "labels": labels,
        }

    dataset_df = pd.read_json(jsonl_path, lines=True)
    dataset = Dataset.from_pandas(dataset_df)

    map_args = {
        'keep_in_memory': not does_cache,
        'cache_file_name': cache_path if does_cache else None
    }

    dataset = dataset.map(
        preprocess_item,
        remove_columns=dataset.column_names,
        **map_args
    )

    return dataset


@dataclass
class LabeledWaveDataCollator:
    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True

    def __call__(self, items: list[dict]) -> dict[str, torch.Tensor]:
        input_features = [{"input_values": item["input_values"]}
                          for item in items]
        batch = self.processor.feature_extractor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt",
        )

        if "labels" in items[0]:
            label_features = [{"input_ids": item["labels"]} for item in items]
            labels_batch = self.processor.tokenizer.pad(
                label_features,
                padding=self.padding,
                return_tensors="pt",
            )

            # Replace paddings with -100
            mask = labels_batch.attention_mask.ne(1)
            batch["labels"] = labels_batch["input_ids"].masked_fill(mask, -100)

        return batch
