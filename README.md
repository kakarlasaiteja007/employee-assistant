# employee-assistant
An interactive chat assistant designed to help employees know about various policies in the company they are working in. 

## Logging

The backend uses `structlog` for structured JSON application logs on stderr.
Import `get_logger(__name__)` from `app.utils.logging` in application modules;
the first call configures logging at INFO level unless the host has already
configured structlog. Logs contain operational metadata, not document text,
queries, embeddings, or API keys. Errors remain visible to callers.

Future FastAPI entry points can configure structlog before importing application
modules to integrate with their standard-library or Uvicorn logging setup.
Existing Uvicorn handlers are not modified by the default configuration.

## Local SQLite database

SQLite is included with Python; no additional package is required. The database
path is configured by `database.sqlite_path` in `backend/config/config.json`.
Relative paths are resolved from `backend/`. The default database directory is
gitignored.

From `backend/`, create the `policy_faq` table without inserting data:

```powershell
.\myenv\Scripts\python.exe -m app.utils.sqlite_db
```

Add the optional sample office and HR FAQs by using `--seed-sample-faqs`.
These are fictional examples, not your company's policies. Repeating this
command does not duplicate sample questions or overwrite existing answers.

The utilities can also be called from application code:

```python
from app.utils.sqlite_db import create_table, fetch_rows, initialize_database, insert_rows

initialize_database()
insert_rows("policy_faq", [{"question": "Example?", "answer": "Example answer."}])
faqs = fetch_rows("policy_faq", columns=("id", "question", "answer"), order_by="id", limit=25)

create_table(
    "policy_categories",
    {"id": "INTEGER", "name": "TEXT"},
    primary_key="id",
    required_columns=("name",),
)
insert_rows("policy_categories", [{"name": "Benefits"}])
categories = fetch_rows("policy_categories", filters={"name": "Benefits"})
```

`fetch_rows` opens the database read-only, supports `order_by`, `limit`, and
`offset`, and returns dictionaries. Specify a unique `order_by` column for
stable pagination. Identifiers are validated and values are parameterized.
`create_table` only creates missing tables; it does not migrate existing schemas.
For paths outside the default gitignored directory, ensure the database files
and their SQLite sidecar files are excluded from version control.
