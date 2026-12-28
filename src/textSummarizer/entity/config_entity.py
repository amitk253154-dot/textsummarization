from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    dataset_path: Path
    dataset_name: str
@dataclass(frozen=True)
class DataValidationConfig:
    root_dir: Path
    dataset_path: Path
    STATUS_FILE: Path
    ALL_REQUIRED_FILES: list

@dataclass(frozen=True)
class DataTransformationConfig:
    root_dir: Path
    data_path: Path
    tokenizer_name: str
    max_input_length: int
    max_target_length: int
    batch_size: int