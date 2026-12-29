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



@dataclass(frozen=True)
class ModelTrainerConfig:

    root_dir: Path
    data_path: Path
    model_ckpt: str

    num_train_epochs: int
    learning_rate: float
    weight_decay: float

    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int

    fp16: bool
    gradient_checkpointing: bool

    evaluation_strategy: str
    save_strategy: str
    save_total_limit: int

    logging_steps: int
    warmup_steps: int
    max_grad_norm: float

    lora_r: int
    lora_alpha: int
    lora_dropout: float

    smoke_test: bool
    train_subset_size: int = 2000
