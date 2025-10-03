import os

import pandas as pd
from transformers import TrainerCallback


class CsvLoggerCallback(TrainerCallback):
    def __init__(self, csv_path):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

        headers = [
            "epoch", "step", "learning_rate", "train_loss",
            "eval_loss", "eval_wer", "eval_cer"
        ]
        df = pd.DataFrame(columns=headers)
        df.to_csv(csv_path, index=False)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        train_log = next(
            (log for log in reversed(state.log_history) if "loss" in log and "eval_loss" not in log), {}
        )

        row = {
            "epoch": state.epoch,
            "step": state.global_step,
            "learning_rate": train_log.get("learning_rate"),
            "train_loss": train_log.get("loss"),
            "eval_loss": metrics.get("eval_loss") if metrics else None,
            "eval_wer": metrics.get("eval_wer") if metrics else None,
            "eval_cer": metrics.get("eval_cer") if metrics else None,
        }

        df = pd.DataFrame([row])
        df.to_csv(self.csv_path, mode="a", header=False, index=False)
