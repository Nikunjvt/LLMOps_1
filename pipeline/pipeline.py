from config.config import MODEL_NAME, OPENAI_API_KEY
from src.recommender import AnimeRecommender
from src.vector_store import VectorStoreBuilder
from utils.custom_exception import CustomException
from utils.logger import get_logger


logger = get_logger(__name__)


class AnimeRecommendationPipeline:
    def __init__(self, persist_dir="chroma_db"):
        try:
            logger.info("Initializing recommendation pipeline")

            if not OPENAI_API_KEY:
                raise ValueError(
                    "OPENAI_API_KEY was not found. "
                    "Please add it to the .env file."
                )

            vector_builder = VectorStoreBuilder(
                csv_path="",
                persist_dir=persist_dir,
            )

            retriever = (
                vector_builder
                .load_vector_store()
                .as_retriever()
            )

            self.recommender = AnimeRecommender(
                retriever=retriever,
                api_key=OPENAI_API_KEY,
                model_name=MODEL_NAME,
            )

            logger.info(
                "Recommendation pipeline initialized successfully"
            )

        except Exception as error:
            logger.error(
                f"Failed to initialize pipeline: {str(error)}"
            )

            raise CustomException(
                "Error during pipeline initialization",
                error,
            )

    def recommend(self, query: str) -> str:
        try:
            logger.info(f"Received query: {query}")

            recommendation = (
                self.recommender.get_recommendation(query)
            )

            logger.info(
                "Recommendation generated successfully"
            )

            return recommendation

        except Exception as error:
            logger.error(
                f"Failed to get recommendation: {str(error)}"
            )

            raise CustomException(
                "Error while generating recommendation",
                error,
            )