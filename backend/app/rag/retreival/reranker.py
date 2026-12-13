import math
from collections.abc import Sequence
from functools import lru_cache
from numbers import Real
from typing import TYPE_CHECKING

from langchain_core.documents import Document

from ...utils.config import get_retrieval_config
from ...utils.logging import get_logger
from .bm25_search import tokenize_text

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


logger = get_logger(__name__)
DocumentCandidate = Document | tuple[Document, float]


def get_reranker_config() -> dict[str, object]:
    """Load and validate settings shared by reranking and answer gating."""
    reranker_config = get_retrieval_config().get("reranker")
    if not isinstance(reranker_config, dict):
        raise ValueError("The 'retrieval.reranker' configuration must be a JSON object")
    enabled = reranker_config.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError("retrieval.reranker.enabled must be a boolean")
    model_name = reranker_config.get("model")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("retrieval.reranker.model must be a non-empty string")
    top_k = reranker_config.get("top_k")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("retrieval.reranker.top_k must be a positive integer")
    min_score = reranker_config.get("min_score")
    if (
        isinstance(min_score, bool)
        or not isinstance(min_score, Real)
        or not math.isfinite(min_score)
    ):
        raise ValueError("retrieval.reranker.min_score must be a finite number")
    return {
        "enabled": enabled,
        "model": model_name,
        "top_k": top_k,
        "min_score": float(min_score),
    }


@lru_cache(maxsize=4)
def _load_model(model_name: str) -> "CrossEncoder":
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(model_name)
    except Exception as error:
        logger.error(
            "retrieval.reranker_load_failed",
            model=model_name,
            error_type=type(error).__name__,
        )
        raise RuntimeError(
            "Unable to load the reranker model. Install sentence-transformers "
            "and ensure the model is downloaded or network access is available."
        ) from error


def rerank_documents(
    query: str,
    candidates: Sequence[DocumentCandidate],
    top_k: int | None = None,
) -> list[tuple[Document, float]]:
    """Rerank candidates with a local cross-encoder, preserving ties."""
    try:
        return _rerank_documents(query, candidates, top_k)
    except Exception as error:
        logger.error(
            "retrieval.reranking_failed",
            candidate_count=len(candidates),
            error_type=type(error).__name__,
        )
        raise


def _rerank_documents(
    query: str,
    candidates: Sequence[DocumentCandidate],
    top_k: int | None,
) -> list[tuple[Document, float]]:
    if not isinstance(query, str) or not tokenize_text(query):
        raise ValueError("query must contain at least one searchable word")

    reranker_config = get_reranker_config()
    enabled = reranker_config["enabled"]
    model_name = reranker_config["model"]
    configured_limit = reranker_config["top_k"]
    assert isinstance(enabled, bool)
    assert isinstance(model_name, str)
    assert isinstance(configured_limit, int)
    for limit in (configured_limit,) if top_k is None else (configured_limit, top_k):
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("top_k must be a positive integer")
    result_limit = configured_limit if top_k is None else top_k

    pairs: list[tuple[Document, float]] = []
    for candidate in candidates:
        if isinstance(candidate, Document):
            pairs.append((candidate, 0.0))
        elif (
            isinstance(candidate, tuple)
            and len(candidate) == 2
            and isinstance(candidate[0], Document)
            and isinstance(candidate[1], Real)
            and not isinstance(candidate[1], bool)
            and math.isfinite(candidate[1])
        ):
            pairs.append((candidate[0], float(candidate[1])))
        else:
            raise TypeError("Each candidate must be a Document or a (Document, score) pair")

    if not enabled or not pairs:
        results = pairs[:result_limit]
    else:
        model = _load_model(model_name)
        scores = model.predict([(query, document.page_content) for document, _ in pairs])
        if len(scores) != len(pairs):
            raise ValueError("Reranker returned an unexpected number of scores")
        scored = [(document, float(score)) for (document, _), score in zip(pairs, scores)]
        if any(not math.isfinite(score) for _, score in scored):
            raise ValueError("Reranker returned a non-finite score")
        results = sorted(scored, key=lambda item: -item[1])[:result_limit]

    logger.info(
        "retrieval.reranking_completed" if enabled else "retrieval.reranking_skipped",
        candidate_count=len(pairs),
        result_count=len(results),
        model=model_name,
    )
    return results
