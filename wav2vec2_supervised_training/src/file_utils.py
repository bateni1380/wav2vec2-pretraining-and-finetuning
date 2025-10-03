"""Data Processing Utils for Wav2Vec2."""
from typing import Union
import torch
import yaml
from dataclasses import dataclass
from pathlib import PosixPath
from transformers import Wav2Vec2Processor


def load_yaml(yaml_path):
    with open(yaml_path, "r") as file:
        config = yaml.safe_load(file)
    return config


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
