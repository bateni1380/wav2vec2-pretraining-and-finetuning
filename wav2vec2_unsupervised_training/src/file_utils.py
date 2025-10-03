import json
import os
from pathlib import PosixPath

import yaml


def list_audio_files(directory, suffixes=(".wav", ".flac")):
    out = []
    for root, dirs, files in os.walk(directory):
        for f in files:
            if any(f.lower().endswith(s) for s in suffixes):
                out.append({"File": os.path.join(root, f)})
    return out


def save_jsonl(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")


def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


class PathToMake(PosixPath):
    def __new__(cls, path_str):
        self = super().__new__(cls, path_str).expanduser()

        dir_to_make = self.parent if self.suffix else self

        if dir_to_make.exists():
            pass
        else:
            dir_to_make.mkdir(parents=True, exist_ok=True)
            print(f"📁 Created directory: {dir_to_make}")

        return self


class PathToExist(PosixPath):
    def __new__(cls, path_str):
        self = super().__new__(cls, path_str).expanduser()

        if self.exists():
            pass
        else:
            raise Exception(f"❌ Directory doesn't exist: {self}")

        return self
