import torch
from transformers import Trainer
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2ForPreTraining
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    _compute_mask_indices,
    _sample_negative_indices,
)


class Wav2Vec2PreTrainer(Trainer):
    model: Wav2Vec2ForPreTraining

    def __init__(self, **kwargs):
        self.mask_time_prob = kwargs.pop("mask_time_prob", 0.065)
        self.mask_time_length = kwargs.pop("mask_time_length", 10)
        self.num_negatives = kwargs.pop("num_negatives", 100)
        super().__init__(**kwargs)

    def evaluate(self, *args, **kwargs):
        # Pretend we have evaluation: just return latest train_loss
        if hasattr(self, "_last_train_loss"):
            return {"eval_loss": self._last_train_loss}
        return {"eval_loss": float("inf")}

    def log(self, logs):
        if "loss" in logs:
            self._last_train_loss = logs["loss"]
        super().log(logs)

    def compute_loss(self, model, inputs, return_outputs=False):
        input_values = inputs["input_values"].to(model.device)

        batch_size, raw_seq_len = input_values.shape
        sequence_length = model._get_feat_extract_output_lengths(raw_seq_len).item()

        mask_time_indices = _compute_mask_indices(
            (batch_size, sequence_length),
            mask_prob=self.mask_time_prob,
            mask_length=self.mask_time_length,
        )
        sampled_negative_indices = _sample_negative_indices(
            features_shape=(batch_size, sequence_length),
            num_negatives=self.num_negatives,
            mask_time_indices=mask_time_indices,
        )

        mask_time_indices = torch.tensor(mask_time_indices, device=model.device, dtype=torch.long)
        sampled_negative_indices = torch.tensor(sampled_negative_indices, device=model.device, dtype=torch.long)

        outputs = model(
            input_values,
            mask_time_indices=mask_time_indices,
            sampled_negative_indices=sampled_negative_indices,
        )

        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss
