from pathlib import Path
from collections.abc import Callable
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from openai import OpenAIError

from ...utils.config import BACKEND_DIR, get_retrieval_config, load_config
from ...utils.logging import get_logger
from ..ingestion.embedders import get_embedding_model


logger = get_logger(__name__)


def load_faiss_index(
    embedding_model: Embeddings | None = None,
) -> FAISS:
    """Load the configured local FAISS index.

    The LangChain FAISS store includes a pickle docstore. Only load an index
    created by this application or otherwise obtained from a trusted source.
    """
    config = load_config()
    vector_store_config = config.get("vector_store")
    if not isinstance(vector_store_config, dict):
        raise ValueError("The 'vector_store' configuration must be a JSON object")
    if vector_store_config.get("type") != "faiss":
        raise ValueError("The configured vector store type must be 'faiss'")

    configured_path = vector_store_config.get("faiss_path")
    if not isinstance(configured_path, str) or not configured_path.strip():
        raise ValueError("Set a non-empty 'vector_store.faiss_path' in config/config.json")

    index_path = Path(configured_path).expanduser()
    if not index_path.is_absolute():
        index_path = BACKEND_DIR / index_path
    if not (index_path / "index.faiss").is_file() or not (index_path / "index.pkl").is_file():
        logger.error("faiss.index_missing")
        raise FileNotFoundError(
            f"FAISS index files were not found in {index_path}. "
            "Create and persist the index before searching."
        )

    model = embedding_model if embedding_model is not None else get_embedding_model()
    try:
        store = FAISS.load_local(
            str(index_path),
            model,
            allow_dangerous_deserialization=True,
        )
    except (OSError, RuntimeError) as error:
        logger.error("faiss.load_failed", error_type=type(error).__name__)
        raise
    logger.info("faiss.index_loaded", vector_count=store.index.ntotal)
    return store


def vector_search(
    query: str,
    k: int | None = None,
    *,
    vector_store: FAISS | None = None,
    embedding_model: Embeddings | None = None,
    metadata_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> list[tuple[Document, float]]:
    """Return the k nearest documents and their FAISS distance scores.

    FAISS's default L2 score is a distance, so lower scores indicate closer
    matches.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must not be empty")
    retrieval_config = get_retrieval_config()
    result_limit = retrieval_config.get("top_k", 5) if k is None else k
    if (
        not isinstance(result_limit, int)
        or isinstance(result_limit, bool)
        or result_limit <= 0
    ):
        raise ValueError("k must be a positive integer")

    store = (
        vector_store
        if vector_store is not None
        else load_faiss_index(embedding_model=embedding_model)
    )
    try:
        if metadata_filter is None:
            results = store.similarity_search_with_score(query, k=result_limit)
        else:
            results = store.similarity_search_with_score(
                query,
                k=result_limit,
                filter=metadata_filter,
                fetch_k=store.index.ntotal,
            )
    except OpenAIError as error:
        logger.error("retrieval.vector_query_failed", error_type=type(error).__name__)
        raise
    logger.info("retrieval.vector_completed", result_count=len(results))
    return [(document, float(score)) for document, score in results]