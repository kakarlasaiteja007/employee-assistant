# Project instructions

- Logging is mandatory at appropriate business-logic boundaries, including significant
  operations and actionable failures. Use the shared structlog logger from
  `backend/app/utils/logging.py`; do not use `print` for application logging.
- Log useful operational context such as counts and operation names, but never log
  credentials, document or query text, embeddings, or other sensitive data.
- Propagate errors after logging; do not turn failures into successful results.
