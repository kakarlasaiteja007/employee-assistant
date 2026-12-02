from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ...utils.config import load_config
from ...utils.logging import get_logger


logger = get_logger(__name__)


def chunk_documents(
    documents: Sequence[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split loaded documents using the configured chunk size and overlap."""
    chunking_config = load_config().get("chunking", {})
    if not isinstance(chunking_config, dict):
        raise ValueError("The 'chunking' configuration must be a JSON object")

    size = chunk_size if chunk_size is not None else chunking_config.get("chunk_size", 500)
    overlap = (
        chunk_overlap
        if chunk_overlap is not None
        else chunking_config.get("chunk_overlap", 100)
    )
    if not isinstance(size, int) or not isinstance(overlap, int):
        raise ValueError("chunk_size and chunk_overlap must be integers")
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("chunk_size must be positive and chunk_overlap must be in [0, chunk_size)")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(list(documents))
    logger.info(
        "ingestion.documents_chunked",
        document_count=len(documents),
        chunk_count=len(chunks),
        chunk_size=size,
        chunk_overlap=overlap,
    )
    return chunks