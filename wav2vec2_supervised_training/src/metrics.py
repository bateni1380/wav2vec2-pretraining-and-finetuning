import numpy as np
from dataclasses import dataclass
from evaluate import load as load_metric
from transformers import Wav2Vec2Processor

wer_metric = load_metric("wer")
cer_metric = load_metric("cer")


@dataclass
class AsrMetricsCalculator:
    """Metric Calculator for Wav2Vec2"""

    processor: Wav2Vec2Processor

    def __call__(self, pred):
        """Compute evaluation metrics"""
        pred_logits = pred.predictions
        pred_ids = np.argmax(pred_logits, axis=-1)
        pred.label_ids[pred.label_ids == -100] = self.processor.tokenizer.pad_token_id

        pred_str = self.processor.batch_decode(pred_ids)
        label_str = self.processor.batch_decode(pred.label_ids, group_tokens=False)

        wer = wer_metric.compute(predictions=pred_str, references=label_str)
        cer = cer_metric.compute(predictions=pred_str, references=label_str)

        return {"wer": wer, "cer": cer}
