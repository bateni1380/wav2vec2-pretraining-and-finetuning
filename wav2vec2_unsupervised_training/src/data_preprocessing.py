from dataclasses import dataclass
from typing import Dict

import soundfile as sf
import torch
import torchaudio
from datasets import Dataset
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2FeatureExtractor

from .file_utils import load_jsonl


def load_unlabeled_dataset(jsonl_path, sampling_rate=16000, num_proc=1, does_cache=False, cache_path=None):
    def __prepare_batch(batch: Dict[str, list]) -> Dict[str, list]:
        input_values = []
        for path in batch["audio_filepath"]:
            speech, sr = sf.read(path, dtype="float32")

            if speech.ndim > 1:
                speech = speech[:, 0]
            if sr != sampling_rate:
                waveform = torch.from_numpy(speech).unsqueeze(0)
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=sampling_rate)
                speech = resampler(waveform).squeeze(0).numpy()

            input_values.append(speech)

        return {"input_values": input_values}

    dataset = load_jsonl(jsonl_path)
    dataset = Dataset.from_list(dataset)

    dataset = dataset.map(
        lambda batch: __prepare_batch(batch),
        batched=True,
        num_proc=num_proc,
        remove_columns=dataset.column_names,
        keep_in_memory=(not does_cache),
        cache_file_name=(cache_path if does_cache else None)
    )

    return dataset


@dataclass
class UnlabeledWaveDataCollator:
    feature_extractor: Wav2Vec2FeatureExtractor
    padding: bool = True

    def __call__(self, items: list[dict]):
        input_values_list = [f["input_values"] for f in items]

        batch = self.feature_extractor(
            input_values_list,
            sampling_rate=self.feature_extractor.sampling_rate,
            padding=self.padding,
            return_tensors="pt"
        )

        return batch
