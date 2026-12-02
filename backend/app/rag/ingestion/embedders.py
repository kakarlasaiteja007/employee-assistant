from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from openai import OpenAIError
from pydantic import SecretStr

from ...utils.config import get_openai_api_key, load_config
from ...utils.logging import get_logger


logger = get_logger(__name__)


def get_embedding_model() -> OpenAIEmbeddings:
    """Create the configured OpenAI embedding client."""
    config = load_config()
    model = config.get("embedding_model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Set a non-empty 'embedding_model' in config/config.json")
    return OpenAIEmbeddings(model=model, api_key=SecretStr(get_openai_api_key()))


def embed_documents(documents: Sequence[Document]) -> list[list[float]]:
    """Create an embedding vector for each document's page content."""
    if not documents:
        logger.info("embedding.skipped_empty_documents")
        return []
    model = get_embedding_model()
    try:
        embeddings = model.embed_documents([document.page_content for document in documents])
    except OpenAIError as error:
        logger.error("embedding.request_failed", error_type=type(error).__name__)
        raise
    logger.info("embedding.documents_embedded", document_count=len(documents))
    return embeddings