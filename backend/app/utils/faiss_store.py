import math
from collections.abc import Sequence
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .config import BACKEND_DIR, load_config
from .logging import get_logger


logger = get_logger(__name__)


def store_embeddings(
    documents: Sequence[Document],
    embeddings: Sequence[Sequence[float]],
    embedding_model: Embeddings | None = None,
) -> Path:
    """Persist precomputed document embeddings in the configured local FAISS index."""
    if not documents:
        raise ValueError("At least one document is required to store embeddings")
    if len(documents) != len(embeddings):
        raise ValueError("The number of embeddings must match the number of documents")

    vectors: list[list[float]] = []
    dimensions: int | None = None
    for index, embedding in enumerate(embeddings):
        try:
            vector = [float(value) for value in embedding]
        except (TypeError, ValueError) as error:
            raise ValueError(f"Embedding {index} must contain numeric values") from error

        if not vector:
            raise ValueError(f"Embedding {index} must not be empty")
        if dimensions is None:
            dimensions = len(vector)
        elif len(vector) != dimensions:
            raise ValueError("All embeddings must have the same number of dimensions")
        if not all(math.isfinite(value) for value in vector):
            raise ValueError(f"Embedding {index} contains a non-finite value")
        vectors.append(vector)

    if embedding_model is None:
        from ..rag.ingestion.embedders import get_embedding_model

        embedding_model = get_embedding_model()

    config = load_config()
    vector_store_config = config.get("vector_store")
    if not isinstance(vector_store_config, dict):
        raise ValueError("The 'vector_store' configuration must be a JSON object")
    if vector_store_config.get("type") != "faiss":
        raise ValueError("The configured vector store type must be 'faiss'")

    configured_path = vector_store_config.get("faiss_path")
    if not isinstance(configured_path, str) or not configured_path.strip():
        raise ValueError("Set a non-empty 'vector_store.faiss_path' in config/config.json")
    store_path = Path(configured_path).expanduser()
    if not store_path.is_absolute():
        store_path = BACKEND_DIR / store_path

    text_embeddings = [
        (document.page_content, vector)
        for document, vector in zip(documents, vectors)
    ]
    vector_store = FAISS.from_embeddings(
        text_embeddings,
        embedding=embedding_model,
        metadatas=[document.metadata for document in documents],
    )
    try:
        vector_store.save_local(str(store_path))
    except OSError as error:
        logger.error("faiss.save_failed", error_type=type(error).__name__)
        raise
    logger.info("faiss.index_saved", document_count=len(documents), dimensions=dimensions)
    return store_path
