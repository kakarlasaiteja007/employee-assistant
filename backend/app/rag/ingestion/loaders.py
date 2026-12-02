from pathlib import Path
from typing import Iterable

from docx import Document as WordDocument
from docx.opc.exceptions import PackageNotFoundError
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from ...utils.logging import get_logger

SUPPORTED_EXTENSIONS = {".docx", ".pdf"}
logger = get_logger(__name__)


def load_pdf(file_path: str | Path) -> list[Document]:
    """Load a PDF into one LangChain document per page."""
    path = Path(file_path)
    try:
        reader = PdfReader(str(path))
        source = str(path.resolve())
        documents = [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": source, "page": page_number},
            )
            for page_number, page in enumerate(reader.pages)
        ]
    except (OSError, PdfReadError) as error:
        logger.error("ingestion.pdf_load_failed", error_type=type(error).__name__)
        raise
    logger.info("ingestion.pdf_loaded", page_count=len(documents))
    return documents


def load_docx(file_path: str | Path) -> list[Document]:
    """Load DOCX paragraphs and table contents into a LangChain document."""
    path = Path(file_path)
    try:
        word_document = WordDocument(str(path))
    except (OSError, PackageNotFoundError) as error:
        logger.error("ingestion.docx_load_failed", error_type=type(error).__name__)
        raise
    content = [paragraph.text for paragraph in word_document.paragraphs if paragraph.text.strip()]
    content.extend(
        "\t".join(cell.text.strip() for cell in row.cells)
        for table in word_document.tables
        for row in table.rows
        if any(cell.text.strip() for cell in row.cells)
    )
    text = "\n".join(content)
    if not text.strip():
        logger.warning("ingestion.empty_document", document_type="docx")
        return []
    logger.info("ingestion.docx_loaded")
    return [Document(page_content=text, metadata={"source": str(path.resolve())})]


def load_documents(source: str | Path | Iterable[str | Path]) -> list[Document]:
    """Load supported PDF/DOCX files from a path or iterable of paths."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        paths = (
            sorted(
                item
                for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            if path.is_dir()
            else [path]
        )
    else:
        paths = [Path(item) for item in source]

    documents: list[Document] = []
    for path in paths:
        extension = path.suffix.lower()
        if extension == ".pdf":
            documents.extend(load_pdf(path))
        elif extension == ".docx":
            documents.extend(load_docx(path))
        else:
            logger.warning("ingestion.unsupported_document_type")
            raise ValueError(f"Unsupported document type {extension!r} for {path}")
    logger.info(
        "ingestion.documents_loaded",
        file_count=len(paths),
        document_count=len(documents),
    )
    return documents