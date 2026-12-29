"""from textSummarizer.pipeline.stage_01_data_ingestion import (
    DataIngestionTrainingPipeline
)
from textSummarizer.pipeline.stage_02_data_validation import (
    DataValidationTrainingPipeline
)"""
from textSummarizer.pipeline.stage_04_model_trainer import (
    ModelTrainerTrainingPipeline
)

from textSummarizer.logging import logger
import os

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "600"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"


""""STAGE_NAME = "Data Ingestion Stage"

try:
    logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")

    data_ingestion = DataIngestionTrainingPipeline()
    data_ingestion.main()

    logger.info(
        f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\n"
        "x==========x"
    )

except Exception as e:
    logger.exception(e)
    raise
STAGE_NAME = "Data Validation Stage"

try:
    logger.info(f">>>>>> {STAGE_NAME} started <<<<<<")

    data_validation = DataValidationTrainingPipeline()
    data_validation.main()

    logger.info(f">>>>>> {STAGE_NAME} completed <<<<<<")

except Exception as e:
    logger.exception(e)
    raise
from textSummarizer.pipeline.stage_03_data_transformation import (
    DataTransformationTrainingPipeline
)

STAGE_NAME = "Data Transformation Stage"

try:
    logger.info(f">>>>>> {STAGE_NAME} started <<<<<<")

    data_transformation = DataTransformationTrainingPipeline()
    data_transformation.main()

    logger.info(f">>>>>> {STAGE_NAME} completed <<<<<<")

except Exception as e:
    logger.exception(e)
    raise
"""
STAGE_NAME = "Model Training Stage"

try:

    print(f">>>>>> Stage {STAGE_NAME} started <<<<<<")

    model_trainer = ModelTrainerTrainingPipeline()
    model_trainer.main()

    print(f">>>>>> Stage {STAGE_NAME} completed <<<<<<")

except Exception as e:

    print(e)
    raise e