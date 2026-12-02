import argparse
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TypeAlias

from .config import BACKEND_DIR, load_config
from .logging import get_logger


SQLiteValue: TypeAlias = None | int | float | str | bytes
logger = get_logger(__name__)
_COLUMN_TYPES = frozenset({"INTEGER", "REAL", "TEXT", "BLOB", "NUMERIC"})
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")

SAMPLE_FAQS: tuple[tuple[str, str], ...] = (
    (
        "How do I request planned vacation?",
        "Submit your request through the time-off system at least five business days in advance.",
    ),
    (
        "What should I do if I need unexpected leave?",
        "Notify your manager as soon as practical and record the absence when you return.",
    ),
    (
        "What are the standard office hours?",
        "Standard office hours are 9:00 a.m. to 5:00 p.m., Monday through Friday. "
        "Discuss flexible schedules with your manager.",
    ),
    (
        "Who can I contact about benefits or payroll?",
        "Contact the People Operations team with questions about benefits or payroll.",
    ),
    (
        "How do I submit a business expense?",
        "Submit the expense within 30 days with an itemized receipt, business purpose, and project code.",
    ),
    (
        "How do I report a suspicious email?",
        "Report suspicious messages to the IT help desk and do not share confidential information.",
    ),
)


def _identifier(name: str) -> str:
    if not isinstance(name, str) or not _IDENTIFIER.fullmatch(name):
        raise ValueError("SQL identifiers must contain only letters, digits, or underscores")
    return f'"{name}"'


def get_database_path(db_path: str | Path | None = None) -> Path:
    """Resolve the configured database path relative to the backend directory."""
    if db_path is None:
        config = load_config().get("database")
        if not isinstance(config, dict):
            raise ValueError("The 'database' configuration must be a JSON object")
        db_path = config.get("sqlite_path")
    if not isinstance(db_path, (str, Path)) or not str(db_path).strip():
        raise ValueError("Set a non-empty database.sqlite_path in config.json")

    path = Path(db_path).expanduser()
    if not path.is_absolute():
        path = BACKEND_DIR / path
    return path.resolve()


@contextmanager
def _connect(
    db_path: str | Path | None,
    *,
    read_only: bool,
    operation: str,
) -> Iterator[sqlite3.Connection]:
    path = get_database_path(db_path)
    try:
        if read_only:
            connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(path)
        with closing(connection):
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
    except (OSError, sqlite3.Error) as error:
        logger.error(
            "sqlite.operation_failed",
            operation=operation,
            error_type=type(error).__name__,
        )
        raise


def create_table(
    table: str,
    columns: Mapping[str, str],
    *,
    primary_key: str | None = None,
    required_columns: Sequence[str] = (),
    db_path: str | Path | None = None,
) -> None:
    """Create a table with basic SQLite column types if it does not exist."""
    table_name = _identifier(table)
    if not columns:
        raise ValueError("At least one column is required")
    if primary_key is not None and primary_key not in columns:
        raise ValueError("The primary key must name a column")
    if any(column not in columns for column in required_columns):
        raise ValueError("Required columns must exist in the column definitions")

    definitions = []
    for name, column_type in columns.items():
        column_name = _identifier(name)
        if not isinstance(column_type, str) or column_type.upper() not in _COLUMN_TYPES:
            raise ValueError("Column type must be INTEGER, REAL, TEXT, BLOB, or NUMERIC")
        definition = f"{column_name} {column_type.upper()}"
        if name == primary_key:
            definition += " PRIMARY KEY"
        if name in required_columns:
            definition += " NOT NULL"
        definitions.append(definition)

    with _connect(db_path, read_only=False, operation="create_table") as connection:
        connection.execute(f"CREATE TABLE IF NOT EXISTS {table_name} ({', '.join(definitions)})")
    logger.info("sqlite.table_ready", column_count=len(columns))


def insert_rows(
    table: str,
    rows: Sequence[Mapping[str, SQLiteValue]],
    *,
    db_path: str | Path | None = None,
) -> int:
    """Insert rows atomically; each row must contain the same named columns."""
    table_name = _identifier(table)
    if not rows:
        logger.info("sqlite.insert_skipped", row_count=0)
        return 0
    columns = list(rows[0])
    if not columns:
        raise ValueError("Rows must contain at least one column")
    quoted_columns = [_identifier(column) for column in columns]
    if any(set(row) != set(columns) for row in rows):
        raise ValueError("All rows must contain the same columns")
    values = [tuple(row[column] for column in columns) for row in rows]
    placeholders = ", ".join("?" for _ in columns)
    statement = (
        f"INSERT INTO {table_name} ({', '.join(quoted_columns)}) "
        f"VALUES ({placeholders})"
    )
    with _connect(db_path, read_only=False, operation="insert_rows") as connection:
        connection.executemany(statement, values)
    logger.info("sqlite.rows_inserted", row_count=len(rows))
    return len(rows)


def fetch_rows(
    table: str,
    *,
    columns: Sequence[str] | None = None,
    filters: Mapping[str, SQLiteValue] | None = None,
    order_by: str | None = None,
    limit: int = 100,
    offset: int = 0,
    db_path: str | Path | None = None,
) -> list[dict[str, SQLiteValue]]:
    """Read a page of rows, optionally selecting columns and exact-match filters."""
    table_name = _identifier(table)
    if columns is not None and not columns:
        raise ValueError("columns must contain at least one column when specified")
    selected = "*" if columns is None else ", ".join(_identifier(column) for column in columns)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError("offset must be a non-negative integer")

    conditions = filters or {}
    where_clause = ""
    if conditions:
        where_clause = " WHERE " + " AND ".join(
            f"{_identifier(column)} IS ?" for column in conditions
        )
    order_clause = "" if order_by is None else f" ORDER BY {_identifier(order_by)}"
    statement = f"SELECT {selected} FROM {table_name}{where_clause}{order_clause} LIMIT ? OFFSET ?"
    parameters = (*conditions.values(), limit, offset)
    with _connect(db_path, read_only=True, operation="fetch_rows") as connection:
        rows = [dict(row) for row in connection.execute(statement, parameters).fetchall()]
    logger.info("sqlite.rows_fetched", row_count=len(rows))
    return rows


def initialize_database(*, db_path: str | Path | None = None) -> None:
    """Create the database and the FAQ table without inserting sample data."""
    create_table(
        "policy_faq",
        {"id": "INTEGER", "question": "TEXT", "answer": "TEXT"},
        primary_key="id",
        required_columns=("question", "answer"),
        db_path=db_path,
    )


def seed_sample_faqs(*, db_path: str | Path | None = None) -> int:
    """Add missing sample FAQs without changing existing answers."""
    statement = (
        'INSERT INTO "policy_faq" ("question", "answer") '
        'SELECT ?, ? WHERE NOT EXISTS '
        '(SELECT 1 FROM "policy_faq" WHERE "question" = ?)'
    )
    values = [(question, answer, question) for question, answer in SAMPLE_FAQS]
    with _connect(db_path, read_only=False, operation="seed_sample_faqs") as connection:
        cursor = connection.executemany(statement, values)
        inserted = cursor.rowcount
    logger.info("sqlite.sample_faqs_seeded", row_count=inserted)
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize the local policy SQLite database")
    parser.add_argument("--seed-sample-faqs", action="store_true", help="Insert sample FAQs")
    args = parser.parse_args()
    initialize_database()
    if args.seed_sample_faqs:
        seed_sample_faqs()


if __name__ == "__main__":
    main()
