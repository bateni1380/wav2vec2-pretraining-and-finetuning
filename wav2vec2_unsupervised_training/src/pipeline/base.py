import os
import shutil
from abc import ABC

from ..file_utils import load_yaml, PathToExist


class Pipeline(ABC):
    def __init__(self, config_path):
        self.trainer = None # Must be define in child

        self.config_path = config_path
        self.config = load_yaml(PathToExist(self.config_path))

        self.output_dir = self.config['logging_and_saving']['temp_output_dir']
        self.final_checkpoint_dir = self.config['logging_and_saving']['final_checkpoint_dir']
        self.log_csv_path = os.path.join(self.output_dir, 'logs.csv')

    @staticmethod
    def _resolve_checkpoint(output_dir: str, delete_output_and_final_dir_if_exist):
        if not os.path.exists(output_dir):
            return None

        checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
        if not checkpoints:
            return None

        if not delete_output_and_final_dir_if_exist:
            choice = input(
                f"⚠️ Existing checkpoints detected in {output_dir}.\n"
                "🗑️ Type 'd' to delete all checkpoints and start fresh\n"
                "🔄 Type 'r' to resume from the latest checkpoint with previous state\n"
                "Your choice (d/r): "
            ).strip().lower()
        else:
            print(f"ℹ️ Existing files in {output_dir} deleted!")
            choice = "d"

        if choice == "d":
            shutil.rmtree(output_dir)
            os.makedirs(output_dir, exist_ok=True)
            return None

        checkpoints.sort(key=lambda x: int(x.split("-")[1]))
        return os.path.join(output_dir, checkpoints[-1])

    def _check_final_dir(self, delete_output_and_final_dir_if_exist) -> bool:
        if not os.path.exists(self.final_checkpoint_dir):
            return True

        if not os.listdir(self.final_checkpoint_dir):
            return True

        if not delete_output_and_final_dir_if_exist:
            choice = input(
                f"⚠️ Found existing files in {self.final_checkpoint_dir}. "
                "Delete and start training? (y/n): "
            ).strip().lower()
        else:
            choice = "y"

        if choice == "y":
            if not delete_output_and_final_dir_if_exist:
                confirm = input("🚨 Are you sure you want to delete the existing files? (y/n): ").strip().lower()
            else:
                print(f"ℹ️ Existing files in {self.final_checkpoint_dir} deleted!")
                confirm = "y"

            if confirm == "y":
                shutil.rmtree(self.final_checkpoint_dir)
                return True
            else:
                print("⏩ Deletion canceled. Skipping training.")
                return False
        else:
            print("⏩ Skipping training because final checkpoint directory is occupied.")
            return False

    def _save_best_checkpoint(self):
        best_checkpoint = self.trainer.state.best_model_checkpoint
        if not best_checkpoint or not os.path.exists(best_checkpoint):
            print("❌ Best checkpoint not found after training.")
            return

        if os.path.exists(self.final_checkpoint_dir):
            shutil.rmtree(self.final_checkpoint_dir)

        shutil.copytree(best_checkpoint, self.final_checkpoint_dir)

        dest_logs_path = os.path.join(self.final_checkpoint_dir, 'logs.csv')
        shutil.copy2(self.log_csv_path, dest_logs_path)

        if os.path.exists(self.output_dir):
            shutil.rmtree(self.output_dir)

        print(f"✅ Saved best checkpoint and logs at: {self.final_checkpoint_dir}")

    def train(self, delete_output_and_final_dir_if_exist=False):
        print(f"⚙️ Using config: {self.config_path}")

        if not self._check_final_dir(delete_output_and_final_dir_if_exist):
            return

        resume_from = self._resolve_checkpoint(self.output_dir, delete_output_and_final_dir_if_exist)

        if resume_from is None:
            print(f"🚀 Training started from: {self.config.get('base_model', {}).get('checkpoint')}")
        else:
            print(f"🚀 Training started from: {resume_from}")

        self.trainer.train(resume_from_checkpoint=resume_from)

        self._save_best_checkpoint()
