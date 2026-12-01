from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from ...utils.config import get_openai_api_key, load_config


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
        return []
    model = get_embedding_model()
    return model.embed_documents([document.page_content for document in documents])