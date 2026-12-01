from pathlib import Path
from typing import Iterable

from docx import Document as WordDocument
from langchain_core.documents import Document
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".docx", ".pdf"}


def load_pdf(file_path: str | Path) -> list[Document]:
    """Load a PDF into one LangChain document per page."""
    path = Path(file_path)
    reader = PdfReader(str(path))
    source = str(path.resolve())
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": source, "page": page_number},
        )
        for page_number, page in enumerate(reader.pages)
    ]


def load_docx(file_path: str | Path) -> list[Document]:
    """Load DOCX paragraphs and table contents into a LangChain document."""
    path = Path(file_path)
    word_document = WordDocument(str(path))
    content = [paragraph.text for paragraph in word_document.paragraphs if paragraph.text.strip()]
    content.extend(
        "\t".join(cell.text.strip() for cell in row.cells)
        for table in word_document.tables
        for row in table.rows
        if any(cell.text.strip() for cell in row.cells)
    )
    text = "\n".join(content)
    if not text.strip():
        return []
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
            raise ValueError(f"Unsupported document type {extension!r} for {path}")
    return documents