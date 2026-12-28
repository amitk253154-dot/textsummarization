from pathlib import Path

from textSummarizer.constants import *
from textSummarizer.utils.common import read_yaml, create_directories
from textSummarizer.entity.config_entity import DataIngestionConfig
from textSummarizer.entity.config_entity import DataValidationConfig
from textSummarizer.entity.config_entity import DataTransformationConfig


class ConfigurationManager:

    def __init__(
        self,
        config_filepath=CONFIG_FILE_PATH,
        params_filepath=PARAMS_FILE_PATH
    ):

        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)

        create_directories([self.config.artifacts_root])

    def get_data_ingestion_config(self) -> DataIngestionConfig:

        config = self.config.data_ingestion

        create_directories([config.root_dir])

        data_ingestion_config = DataIngestionConfig(
            root_dir=Path(config.root_dir),
            dataset_path=Path(config.dataset_path),
            dataset_name=config.dataset_name
        )

        return data_ingestion_config
    def get_data_validation_config(self) -> DataValidationConfig:

     config = self.config.data_validation

     create_directories([config.root_dir])

     data_validation_config = DataValidationConfig(
        root_dir=Path(config.root_dir),
        dataset_path=Path(config.dataset_path),
        STATUS_FILE=Path(config.STATUS_FILE),
        ALL_REQUIRED_FILES=config.ALL_REQUIRED_FILES
     )

     return data_validation_config
    def get_data_transformation_config(self) -> DataTransformationConfig:

     config = self.config.data_transformation

     create_directories([config.root_dir])

     data_transformation_config = DataTransformationConfig(
        root_dir=Path(config.root_dir),
        data_path=Path(config.data_path),
        tokenizer_name=config.tokenizer_name,
        max_input_length=self.params.max_input_length,
        max_target_length=self.params.max_target_length,
        batch_size=self.params.batch_size
     )

     return data_transformation_config