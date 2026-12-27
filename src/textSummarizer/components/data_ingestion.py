from pathlib import Path
from datasets import load_from_disk, DatasetDict

from textSummarizer.logging import logger
from textSummarizer.entity.config_entity import DataIngestionConfig


class DataIngestion:

    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def load_dataset(self) -> DatasetDict:

        try:
            dataset_path = Path(self.config.dataset_path)

            if not dataset_path.exists():
                raise FileNotFoundError(
                    f"Dataset not found at: {dataset_path}"
                )

            logger.info("Loading SAMSum dataset")

            dataset = load_from_disk(str(dataset_path))

            logger.info("SAMSum dataset loaded successfully")

            return dataset

        except Exception as e:
            logger.exception(f"Error during data ingestion: {e}")
            raise

    def validate_dataset(self, dataset: DatasetDict):

        required_splits = ["train", "validation", "test"]
        required_columns = ["dialogue", "summary"]

        for split in required_splits:

            if split not in dataset:
                raise ValueError(f"{split} split is missing")

            for column in required_columns:

                if column not in dataset[split].column_names:
                    raise ValueError(
                        f"{column} missing in {split} split"
                    )

            if len(dataset[split]) == 0:
                raise ValueError(f"{split} split is empty")

            logger.info(
                f"{split} validated: {len(dataset[split])} records"
            )

        logger.info("Dataset validation completed successfully")