from datasets import load_from_disk

from textSummarizer.entity.config_entity import DataValidationConfig
from textSummarizer.logging import logger


class DataValidation:

    def __init__(self, config: DataValidationConfig):
        self.config = config

    def validate_all_files_exist(self) -> bool:

        try:
            # Load saved dataset
            dataset = load_from_disk(
                str(self.config.dataset_path)
            )

            validation_status = True

            required_columns = ["dialogue", "summary"]

            # Validate required splits
            for split in self.config.ALL_REQUIRED_FILES:

                if split not in dataset:
                    raise ValueError(
                        f"Required split missing: {split}"
                    )

                split_data = dataset[split]

                # Check empty split
                if len(split_data) == 0:
                    raise ValueError(
                        f"{split} dataset is empty"
                    )

                # Check required columns
                for column in required_columns:

                    if column not in split_data.column_names:
                        raise ValueError(
                            f"{column} missing in {split}"
                        )

                    # Check missing and blank values
                    missing_count = sum(
                        value is None or not str(value).strip()
                        for value in split_data[column]
                    )

                    if missing_count > 0:
                        raise ValueError(
                            f"{missing_count} missing values "
                            f"in {split}.{column}"
                        )

                logger.info(
                    f"{split} validated successfully: "
                    f"{len(split_data)} records"
                )

            # Save validation status
            self.config.STATUS_FILE.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with open(self.config.STATUS_FILE, "w") as file:
                file.write("Validation status: True")

            logger.info(
                "Data validation completed successfully"
            )

            return validation_status

        except Exception as e:

            self.config.STATUS_FILE.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with open(self.config.STATUS_FILE, "w") as file:
                file.write(
                    f"Validation status: False\nError: {e}"
                )

            logger.exception(
                f"Data validation failed: {e}"
            )

            raise