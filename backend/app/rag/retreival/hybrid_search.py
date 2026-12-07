import hashlib
import json
import math
from collections.abc import Callable, Sequence
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ...utils.config import get_retrieval_config
from ...utils.logging import get_logger
from .bm25_search import bm25_search
from .vector_search import vector_search


logger = get_logger(__name__)


def _document_key(document: Document) -> str:
    metadata = json.dumps(document.metadata, sort_keys=True, default=str, separators=(",", ":"))
    identity = f"{metadata}\0{document.page_content}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _validate_weight(name: str, weight: float) -> None:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(f"{name} must be a non-negative finite number")


def hybrid_search(
    query: str,
    documents: Sequence[Document],
    k: int | None = None,
    *,
    candidate_k: int | None = None,
    bm25_weight: float | None = None,
    vector_weight: float | None = None,
    rrf_constant: int | None = None,
    vector_store: FAISS | None = None,
    embedding_model: Embeddings | None = None,
    metadata_filter: Callable[[dict[str, Any]], bool] | None = None,
) -> list[tuple[Document, float]]:
    """Combine BM25 and FAISS rankings with weighted reciprocal rank fusion."""
    retrieval_config = get_retrieval_config()
    result_limit = retrieval_config.get("top_k", 5) if k is None else k
    candidate_limit = (
        retrieval_config.get("candidate_k", 20)
        if candidate_k is None
        else candidate_k
    )
    lexical_weight = (
        retrieval_config.get("bm25_weight", 1.0)
        if bm25_weight is None
        else bm25_weight
    )
    dense_weight = (
        retrieval_config.get("vector_weight", 1.0)
        if vector_weight is None
        else vector_weight
    )
    rank_constant = (
        retrieval_config.get("rrf_constant", 60)
        if rrf_constant is None
        else rrf_constant
    )

    if (
        not isinstance(result_limit, int)
        or isinstance(result_limit, bool)
        or result_limit <= 0
    ):
        raise ValueError("k must be a positive integer")
    if (
        not isinstance(candidate_limit, int)
        or isinstance(candidate_limit, bool)
        or candidate_limit <= 0
    ):
        raise ValueError("candidate_k must be a positive integer")
    if candidate_limit < result_limit:
        raise ValueError("candidate_k must be greater than or equal to k")
    if (
        not isinstance(rank_constant, int)
        or isinstance(rank_constant, bool)
        or rank_constant < 0
    ):
        raise ValueError("rrf_constant must be a non-negative integer")
    _validate_weight("bm25_weight", lexical_weight)
    _validate_weight("vector_weight", dense_weight)
    if lexical_weight + dense_weight == 0:
        raise ValueError("At least one search weight must be greater than zero")
    if not math.isfinite(lexical_weight + dense_weight):
        raise ValueError("The sum of search weights must be finite")

    scoped_documents = (
        [document for document in documents if metadata_filter(document.metadata)]
        if metadata_filter is not None
        else documents
    )
    lexical_results = bm25_search(query, scoped_documents, k=candidate_limit)
    filter_options = {"metadata_filter": metadata_filter} if metadata_filter is not None else {}
    vector_results = vector_search(
        query,
        k=candidate_limit,
        vector_store=vector_store,
        embedding_model=embedding_model,
        **filter_options,
    )

    fused_scores: dict[str, float] = {}
    ranked_documents: dict[str, Document] = {}
    for weight, results in (
        (lexical_weight, lexical_results),
        (dense_weight, vector_results),
    ):
        seen_documents: set[str] = set()
        for rank, (document, _) in enumerate(results, start=1):
            key = _document_key(document)
            if key in seen_documents:
                continue
            seen_documents.add(key)
            ranked_documents.setdefault(key, document)
            fused_scores[key] = fused_scores.get(key, 0.0) + weight / (
                rank_constant + rank
            )

    ranked_keys = sorted(
        fused_scores,
        key=lambda key: -fused_scores[key],
    )
    results = [
        (ranked_documents[key], fused_scores[key])
        for key in ranked_keys[:result_limit]
    ]
    logger.info(
        "retrieval.hybrid_completed",
        lexical_count=len(lexical_results),
        vector_count=len(vector_results),
        result_count=len(results),
    )
    return results