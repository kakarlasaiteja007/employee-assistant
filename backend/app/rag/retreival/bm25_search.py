import math
import re
from collections.abc import Sequence

from langchain_core.documents import Document
from rank_bm25 import BM25Plus

from ...utils.config import get_retrieval_config
from ...utils.logging import get_logger


logger = get_logger(__name__)


def tokenize_text(text: str) -> list[str]:
    """Normalize text into case-folded Unicode word tokens."""
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def _get_bm25_parameters(retrieval_config: dict) -> tuple[float, float, int]:
    bm25_config = retrieval_config.get("bm25", {})
    if not isinstance(bm25_config, dict):
        raise ValueError("The 'retrieval.bm25' configuration must be a JSON object")

    k1 = bm25_config.get("k1", 1.5)
    b = bm25_config.get("b", 0.75)
    delta = bm25_config.get("delta", 1)
    numeric_parameters = (k1, b)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in numeric_parameters
    ):
        raise ValueError("BM25 k1 and b must be finite numbers")
    if not isinstance(delta, int) or isinstance(delta, bool):
        raise ValueError("BM25 delta must be an integer")
    k1, b = float(k1), float(b)
    if k1 <= 0 or not 0 <= b <= 1 or delta < 0:
        raise ValueError("BM25 requires k1 > 0, b in [0, 1], and integer delta >= 0")
    return k1, b, delta


def bm25_search(
    query: str,
    documents: Sequence[Document],
    k: int | None = None,
) -> list[tuple[Document, float]]:
    """Rank documents by BM25 relevance, returning (document, score) pairs."""
    if not isinstance(query, str) or not tokenize_text(query):
        raise ValueError("query must contain at least one searchable word")

    retrieval_config = get_retrieval_config()
    result_limit = retrieval_config.get("top_k", 5) if k is None else k
    if (
        not isinstance(result_limit, int)
        or isinstance(result_limit, bool)
        or result_limit <= 0
    ):
        raise ValueError("k must be a positive integer")
    if not documents:
        return []

    tokenized_documents = [
        (index, tokenize_text(document.page_content))
        for index, document in enumerate(documents)
    ]
    tokenized_documents = [
        (index, tokens) for index, tokens in tokenized_documents if tokens
    ]
    if not tokenized_documents:
        return []

    k1, b, delta = _get_bm25_parameters(retrieval_config)
    index = BM25Plus(
        [tokens for _, tokens in tokenized_documents], k1=k1, b=b, delta=delta
    )
    scores = index.get_scores(tokenize_text(query))
    ranked = sorted(
        zip(tokenized_documents, scores),
        key=lambda item: (-float(item[1]), item[0][0]),
    )
    results = [
        (documents[document_index], float(score))
        for ((document_index, _), score) in ranked[:result_limit]
    ]
    logger.info(
        "retrieval.bm25_completed",
        document_count=len(documents),
        result_count=len(results),
    )
    return results