from pathlib import Path
from typing import Any


def source_filename(source: Any) -> str:
    """Return a display-safe filename from a Windows or POSIX source path."""
    if not isinstance(source, str) or not source.strip():
        return "Unknown source"
    return Path(source.replace("\\", "/")).name or "Unknown source"


def format_source_label(source: dict[str, Any]) -> str:
    """Format a source using a 1-based page label when page metadata exists."""
    filename = source_filename(source.get("source"))
    page = source.get("page")
    if isinstance(page, int) and not isinstance(page, bool):
        return f"{filename} (page {page + 1})"
    return filename
