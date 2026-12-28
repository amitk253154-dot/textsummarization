from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.components.data_transformation import DataTransformation
from textSummarizer.logging import logger


class DataTransformationTrainingPipeline:

    def __init__(self):
        pass

    def main(self):

        try:
            config = ConfigurationManager()

            data_transformation_config = (
                config.get_data_transformation_config()
            )

            data_transformation = DataTransformation(
                config=data_transformation_config
            )

            tokenized_dataset = data_transformation.convert()

            logger.info(
                "Data Transformation Pipeline completed successfully"
            )

            return tokenized_dataset

        except Exception as e:
            logger.exception(e)
            raise