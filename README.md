# Wav2Vec2 Training Pipeline (Pretraining + Fine-tuning)

This repository provides a modular and configurable pipeline for both **unsupervised pretraining** (self-supervised representation learning) and **supervised fine-tuning** of Wav2Vec2 models using 🤗 Hugging Face Transformers.

The pipeline is fully config-driven and supports end-to-end automation:
- Dataset preparation
- Feature extraction
- Model setup (pretraining or supervised)
- Training with Hugging Face Trainer extensions
- Logging, checkpointing, and resuming

---

## 🚀 Features

- **Config-driven design**: All hyperparameters, dataset paths, and training arguments are defined in YAML configs.
- **Modular training loop**: A reusable `train()` function from the base trainer class.
- **Checkpoint management**: Supports resuming from checkpoints or restarting fresh.
- **Evaluation + Metrics**: Automatic evaluation and logging (e.g., WER, CER, loss for fine-tuning and loss for pre-training).

---

## 📂 Project Structure (Inside wav2vec2_supervised_training/wav2vec2_unsupervised_training)

```
├── manifests/
│ ├── example_manifest.yaml # Example YAML for unsupervised pretraining
│ └── ...
│
├── src/
│ ├── pipeline/             # Logic to load datasets, preprocess, and construct Trainer
│ ├── data_preprocessing.py # Utilities for data loading, feature extraction, epoch-level preprocessing
│ ├── file_utils.py         # Utilities for I/O operations
│ ├── logger.py             # Logs training/eval metrics into a CSV file
│ └── ...
│
├── run_training.py         # Entry point for pre-training/fine-tuning
└── README.md
```

## ⚙️ Configuration

All hyperparameters and paths are defined in YAML configs.

### Example (Pretraining)

```yaml
processor:
  feature_extractor:
    checkpoint: "..." # base model name or path to load feature extractor from
    override:
      ... # parameters to override in the feature extractor (e.g. sampling rate, padding)

base_model:
  checkpoint: "..." # base wav2vec2 checkpoint
  override:
    ... # model hyperparameters you want to change (e.g. hidden size, dropouts)

dataset:
  train:
    jsonl_path: "..." # path to JSONL file with training data (Each line must have a audio_filepath key)
    num_proc: ...     # number of processes to use for preprocessing
    does_cache: ...   # whether to cache the processed dataset
    cache_path: "..." # directory for cached dataset

pre_training:
  masking:
    ... # masking parameters (time mask prob, mask length, etc.)

  training_loop:
    ... # training arguments (batch size, learning rate, epochs, warmup, etc.)

logging_and_saving:
  ratio_in_each_epoch: ...     # how often to log within each epoch
  temp_output_dir: "..."       # directory for intermediate checkpoints/logs
  final_checkpoint_dir: "..."  # directory to save the final/best checkpoint

```

### Example (Fine-tuning)

```yaml
processor:
  feature_extractor:
    ... # parameters in the feature extractor (e.g. sampling rate, padding)
  tokenizer:
    checkpoint: # tokenizer name or path to load tokens from

checkpoint: "..." # base wav2vec2 checkpoint
  override:
    ... # model hyperparameters you want to change (e.g. hidden size, dropouts)

dataset:
  train:
    jsonl_path: "..." # path to JSONL file with training data (Each line must have audio_filepath and text keys)
    does_cache: ...   # whether to cache the processed dataset
    cache_path: "..." # directory for cached dataset

  val:
    jsonl_path: "..." # path to JSONL file with validation data (Each line must have audio_filepath and text keys)
    does_cache: ...   # whether to cache the processed dataset
    cache_path: "..." # directory for cached dataset

train:
  freeze_learnable_feature_extractor: ... # whetter to freeze the CNN layer

  training_arguments:
    ... # training arguments (batch size, learning rate, epochs, warmup, etc.)

logging_and_saving:
  ratio_in_each_epoch: ...     # how often to log within each epoch
  temp_output_dir: "..."       # directory for intermediate checkpoints/logs
  final_checkpoint_dir: "..."  # directory to save the final/best checkpoint
```

---

## 🏃 Usage

1. **Activate Environment**  
   Install requirements using `requirements.txt`.

2. **Prepare Config**  
   Edit or make `manifests/{manifest_name}}.yaml`.

3. **Run Training**  
   Change the manifest path (in the `run_*.ipynb` or `run_*.py` file) and run it.

---

## ⏹️ Stopping and 🔄 Resuming

- Training can be safely stopped at any time (Ctrl + C).
- Intermediate checkpoints and logs are saved to `{temp_output_dir}`.
- To resume training, rerun with the same config (ensure `delete_output_and_final_dir_if_exist = false` in the pipeline init) and select resume option.

---

## 📊 Monitoring

- Training losses and evaluation metrics are logged into `{temp_output_dir}/logs.csv` during training.
- Final/best checkpoint is saved into `{final_checkpoint_dir}/`.
- Training losses and evaluation metrics are logged into  `{final_checkpoint_dir}/logs.csv` after training.

---

## 🔑 Key Differences: Pretraining vs Fine-tuning

- **Pretraining**:
- Self-supervised (no labels)
- Learns general speech representations
- Uses masking and negative sampling
- **Fine-tuning**:
- Supervised (requires labels / transcripts)
- Adapts pretrained representations to downstream tasks (ASR, classification, etc.)
- Computes evaluation metrics (WER, CER)

---

## 📌 Notes

- You can plug in any Hugging Face Wav2Vec2 checkpoint as a starting point.
- Pretraining is resource-intensive and typically requires multi-GPU or TPU setup.
- Fine-tuning can be run on a single GPU with smaller datasets.

---

## ✅ Summary

This repository unifies **unsupervised pretraining** and **supervised fine-tuning** into a single consistent pipeline with modular configs, reusable trainers, checkpointing, and metric logging.

Use pretraining to build representations, then fine-tune for specific downstream tasks.
