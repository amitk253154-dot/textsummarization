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