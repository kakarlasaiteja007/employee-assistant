from collections.abc import Sequence

from langchain_core.documents import Document
from rank_bm25 import BM25Plus

from ...utils.config import get_retrieval_config
from ...utils.logging import get_logger
from .bm25_search import _get_bm25_parameters, tokenize_text


logger = get_logger(__name__)
DocumentCandidate = Document | tuple[Document, float]


def rerank_documents(
    query: str,
    candidates: Sequence[DocumentCandidate],
    top_k: int | None = None,
) -> list[tuple[Document, float]]:
    """Rerank search candidates by BM25 relevance to the query.

    Candidates may be documents or (document, previous_score) pairs. The
    returned score is the BM25 reranking score; ties preserve input order.
    """
    query_tokens = tokenize_text(query) if isinstance(query, str) else []
    if not query_tokens:
        raise ValueError("query must contain at least one searchable word")

    retrieval_config = get_retrieval_config()
    reranker_config = retrieval_config.get("reranker", {})
    if not isinstance(reranker_config, dict):
        raise ValueError("The 'retrieval.reranker' configuration must be a JSON object")
    result_limit = reranker_config.get("top_k", 5) if top_k is None else top_k
    if result_limit is not None and (
        not isinstance(result_limit, int)
        or isinstance(result_limit, bool)
        or result_limit <= 0
    ):
        raise ValueError("top_k must be a positive integer or None")

    documents: list[Document] = []
    for candidate in candidates:
        document = candidate[0] if isinstance(candidate, tuple) else candidate
        if not isinstance(document, Document):
            raise TypeError("Each candidate must be a Document or a (Document, score) pair")
        documents.append(document)
    if not documents:
        return []

    indexed_tokens = [
        (index, tokenize_text(document.page_content))
        for index, document in enumerate(documents)
    ]
    nonempty_tokens = [
        (index, tokens) for index, tokens in indexed_tokens if tokens
    ]
    if not nonempty_tokens:
        return []

    k1, b, delta = _get_bm25_parameters(retrieval_config)
    bm25 = BM25Plus(
        [tokens for _, tokens in nonempty_tokens],
        k1=k1,
        b=b,
        delta=delta,
    )
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(
        zip(nonempty_tokens, scores),
        key=lambda item: (-float(item[1]), item[0][0]),
    )
    if result_limit is not None:
        ranked = ranked[:result_limit]
    results = [
        (documents[document_index], float(score))
        for ((document_index, _), score) in ranked
    ]
    logger.info(
        "retrieval.reranking_completed",
        candidate_count=len(candidates),
        result_count=len(results),
    )
    return results