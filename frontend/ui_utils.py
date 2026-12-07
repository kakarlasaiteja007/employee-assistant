import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import RLock
from typing import Sequence

from backend.app.rag.ingestion.chunking import chunk_documents
from backend.app.rag.ingestion.embedders import embed_documents
from backend.app.rag.ingestion.loaders import SUPPORTED_EXTENSIONS, load_documents
from backend.app.utils.config import load_config
from backend.app.utils.faiss_store import store_embeddings
from backend.app.utils.logging import get_logger


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
DOCUMENTS_DIR = BACKEND_DIR / "resources"
INDEX_LOCK = RLock()
logger = get_logger(__name__)


@dataclass(frozen=True)
class DocumentFile:
    """A supported document and its filesystem metadata."""

    path: Path
    size: int
    modified: datetime


def list_documents(directory: Path) -> list[DocumentFile]:
    """List supported documents recursively, excluding Office lock files."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {directory}")
    result = []
    for path in sorted(directory.rglob("*")):
        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
            and not path.name.startswith("~$")
        ):
            stat = path.stat()
            result.append(
                DocumentFile(
                    path=path,
                    size=stat.st_size,
                    modified=datetime.fromtimestamp(stat.st_mtime),
                )
            )
    return result


def get_index_path() -> Path:
    """Resolve the same configured FAISS directory used by the backend."""
    config = load_config().get("vector_store")
    if not isinstance(config, dict) or config.get("type") != "faiss":
        raise ValueError("Configure a FAISS vector store in backend/config/config.json")
    path = config.get("faiss_path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Configure a non-empty vector_store.faiss_path")
    index_path = Path(path).expanduser()
    return index_path if index_path.is_absolute() else BACKEND_DIR / index_path


def index_fingerprint(index_path: Path) -> tuple[tuple[int, int], ...] | None:
    """Return file metadata for a complete FAISS index, or None if absent."""
    files = (index_path / "index.faiss", index_path / "index.pkl")
    try:
        return tuple((stat.st_mtime_ns, stat.st_size) for stat in (p.stat() for p in files))
    except FileNotFoundError:
        return None


def open_documents_folder(directory: Path) -> None:
    """Open the documents directory on the machine running Streamlit."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {directory}")
    if sys.platform == "win32":
        os.startfile(str(directory))
    else:
        command = "open" if sys.platform == "darwin" else "xdg-open"
        try:
            subprocess.run([command, str(directory)], check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"{command} failed with exit code {error.returncode}") from error


def rebuild_index(documents: Sequence[DocumentFile]) -> tuple[int, int]:
    """Rebuild the configured FAISS index using the existing ingestion pipeline."""
    if not documents:
        raise ValueError("No supported documents were found to index")
    loaded = load_documents([document.path for document in documents])
    chunks = chunk_documents(loaded)
    if not chunks:
        raise ValueError("The documents did not produce any indexable chunks")
    embeddings = embed_documents(chunks)
    store_embeddings(chunks, embeddings)
    indexed_documents = {chunk.metadata["source"] for chunk in chunks}
    logger.info(
        "ui.index_rebuilt",
        document_count=len(indexed_documents),
        chunk_count=len(chunks),
    )
    return len(indexed_documents), len(chunks)
