from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer

from textSummarizer.entity.config_entity import DataTransformationConfig
from textSummarizer.logging import logger


class DataTransformation:

    def __init__(self, config: DataTransformationConfig):
        self.config = config

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.tokenizer_name
        )

    def convert_examples_to_features(self, example_batch):

        # Tokenize dialogue
        input_encodings = self.tokenizer(
            example_batch["dialogue"],
            max_length=self.config.max_input_length,
            truncation=True
        )

        # Tokenize summary
        target_encodings = self.tokenizer(
            text_target=example_batch["summary"],
            max_length=self.config.max_target_length,
            truncation=True
        )

        return {
            "input_ids": input_encodings["input_ids"],
            "attention_mask": input_encodings["attention_mask"],
            "labels": target_encodings["input_ids"]
        }

    def convert(self):

        try:
            data_path = Path(self.config.data_path)
            root_dir = Path(self.config.root_dir)

            if not data_path.exists():
                raise FileNotFoundError(
                    f"SAMSum dataset not found: {data_path}"
                )

            logger.info("Loading SAMSum dataset")

            dataset = load_from_disk(str(data_path))

            required_columns = ["dialogue", "summary"]
            required_splits = ["train", "validation", "test"]

            for split in required_splits:
                if split not in dataset:
                    raise ValueError(
                        f"Missing dataset split: {split}"
                    )

                for column in required_columns:
                    if column not in dataset[split].column_names:
                        raise ValueError(
                            f"Missing column {column} in {split}"
                        )

            logger.info("SAMSum dataset loaded successfully")

            logger.info("Starting tokenization")

            tokenized_dataset = dataset.map(
                self.convert_examples_to_features,
                batched=True,
                batch_size=self.config.batch_size,
                remove_columns=dataset["train"].column_names,
                desc="Tokenizing SAMSum dataset"
            )

            # Validate transformed features
            required_features = [
                "input_ids",
                "attention_mask",
                "labels"
            ]

            for split in required_splits:

                if len(tokenized_dataset[split]) == 0:
                    raise ValueError(
                        f"Tokenized {split} split is empty"
                    )

                for feature in required_features:
                    if feature not in tokenized_dataset[split].column_names:
                        raise ValueError(
                            f"Missing feature {feature} in {split}"
                        )

                sample = tokenized_dataset[split][0]

                if len(sample["input_ids"]) != len(sample["attention_mask"]):
                    raise ValueError(
                        f"Input and attention mask lengths differ in {split}"
                    )

                if len(sample["input_ids"]) > self.config.max_input_length:
                    raise ValueError(
                        f"Input length exceeded in {split}"
                    )

                if len(sample["labels"]) > self.config.max_target_length:
                    raise ValueError(
                        f"Target length exceeded in {split}"
                    )

                logger.info(
                    f"{split} transformed successfully: "
                    f"{len(tokenized_dataset[split])} records"
                )

            # Save transformed dataset
            output_path = root_dir / "samsum_dataset"

            if output_path.exists():
                raise FileExistsError(
                    f"Output already exists: {output_path}. "
                    "Remove the old output directory before rerunning."
                )

            tokenized_dataset.save_to_disk(str(output_path))

            logger.info(
                f"Transformed dataset saved at: {output_path}"
            )

            return tokenized_dataset

        except Exception as e:
            logger.exception(
                f"Error during data transformation: {e}"
            )
            raise