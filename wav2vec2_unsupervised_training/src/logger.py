import os
import time
import pandas as pd
from transformers import TrainerCallback


class CsvLoggerCallback(TrainerCallback):
    def __init__(self, csv_path):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        self._last_log_time = None

    def on_log(self, args, state, control, metrics=None, **kwargs):
        train_log = next(
            (log for log in reversed(state.log_history) if "loss" in log and "eval_loss" not in log), {}
        )
        if not train_log:
            return

        now = time.time()
        if self._last_log_time is None:
            elapsed = 0.0
        else:
            elapsed = now - self._last_log_time
        self._last_log_time = now

        row = {
            "epoch": state.epoch if state.epoch is not None else 0,
            "step": state.global_step,
            "learning_rate": train_log.get("learning_rate"),
            "train_loss": train_log.get("loss"),
            "grad_norm": train_log.get("grad_norm"),
            "time_since_last_log": round(elapsed, 2),
        }

        file_exists = os.path.exists(self.csv_path)
        df = pd.DataFrame([row])
        df.to_csv(
            self.csv_path,
            mode="a",
            header=not file_exists,
            index=False
        )
