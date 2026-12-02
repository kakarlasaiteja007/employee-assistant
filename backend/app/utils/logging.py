import logging
import sys

import structlog
from structlog.typing import FilteringBoundLogger


def configure_logging() -> None:
    """Configure structured application logs without replacing host logging handlers."""
    if structlog.is_configured():
        return

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=False,
    )


def get_logger(component: str) -> FilteringBoundLogger:
    """Return a structured logger bound to an application component."""
    configure_logging()
    return structlog.get_logger(component=component)
