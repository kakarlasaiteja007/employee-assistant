import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from structlog.testing import capture_logs

from app.utils import sqlite_db


class SQLiteDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.db_path = Path(self.temporary_directory.name) / "data with spaces" / "policy.db"

    def test_initialization_and_optional_idempotent_seed(self):
        sqlite_db.initialize_database(db_path=self.db_path)
        sqlite_db.initialize_database(db_path=self.db_path)
        self.assertEqual(sqlite_db.fetch_rows("policy_faq", db_path=self.db_path), [])
        self.assertEqual(sqlite_db.seed_sample_faqs(db_path=self.db_path), 6)
        with closing(sqlite3.connect(self.db_path)) as connection:
            with connection:
                connection.execute(
                    "UPDATE policy_faq SET answer = ? WHERE question = ?",
                    ("custom answer", sqlite_db.SAMPLE_FAQS[0][0]),
                )
        self.assertEqual(sqlite_db.seed_sample_faqs(db_path=self.db_path), 0)
        rows = sqlite_db.fetch_rows(
            "policy_faq", filters={"question": sqlite_db.SAMPLE_FAQS[0][0]}, db_path=self.db_path
        )
        self.assertEqual(rows[0]["answer"], "custom answer")
        self.assertEqual(len(sqlite_db.fetch_rows("policy_faq", db_path=self.db_path)), 6)

    def test_custom_table_insert_and_filtered_pagination(self):
        sqlite_db.create_table(
            "categories",
            {"id": "INTEGER", "name": "TEXT", "description": "TEXT"},
            primary_key="id",
            required_columns=("name",),
            db_path=self.db_path,
        )
        self.assertEqual(
            sqlite_db.insert_rows(
                "categories",
                [
                    {"name": "Benefits", "description": None},
                    {"name": "Leave", "description": "Time off"},
                ],
                db_path=self.db_path,
            ),
            2,
        )
        self.assertEqual(
            sqlite_db.fetch_rows(
                "categories",
                columns=("name",),
                filters={"description": None},
                db_path=self.db_path,
            ),
            [{"name": "Benefits"}],
        )
        self.assertEqual(
            sqlite_db.fetch_rows(
                "categories", columns=("name",), order_by="id", limit=1, db_path=self.db_path
            ),
            [{"name": "Benefits"}],
        )
        self.assertEqual(
            sqlite_db.fetch_rows(
                "categories", columns=("name",), order_by="id",
                limit=1, offset=1, db_path=self.db_path,
            ),
            [{"name": "Leave"}],
        )
        injection = "Benefits' OR 1=1 --"
        self.assertEqual(
            sqlite_db.fetch_rows("categories", filters={"name": injection}, db_path=self.db_path),
            [],
        )
        with self.assertRaises(ValueError):
            sqlite_db.fetch_rows('categories"; DROP TABLE categories; --', db_path=self.db_path)
        self.assertEqual(len(sqlite_db.fetch_rows("categories", db_path=self.db_path)), 2)

    def test_failed_batch_rolls_back_and_does_not_log_values(self):
        sqlite_db.initialize_database(db_path=self.db_path)
        with capture_logs() as events:
            with self.assertRaises(sqlite3.IntegrityError):
                sqlite_db.insert_rows(
                    "policy_faq",
                    [
                        {"question": "private question", "answer": "private answer"},
                        {"question": "other", "answer": None},
                    ],
                    db_path=self.db_path,
                )
        self.assertEqual(sqlite_db.fetch_rows("policy_faq", db_path=self.db_path), [])
        self.assertEqual(events[0]["event"], "sqlite.operation_failed")
        self.assertNotIn("private question", str(events))
        self.assertNotIn("private answer", str(events))

    def test_read_only_missing_db_does_not_create_file(self):
        with self.assertRaises(sqlite3.OperationalError):
            sqlite_db.fetch_rows("policy_faq", db_path=self.db_path)
        self.assertFalse(self.db_path.exists())
        self.assertFalse(self.db_path.parent.exists())

    def test_relative_path_uses_backend_directory(self):
        with patch.object(
            sqlite_db, "load_config", return_value={"database": {"sqlite_path": "data/example.db"}}
        ):
            self.assertEqual(
                sqlite_db.get_database_path(),
                (sqlite_db.BACKEND_DIR / "data" / "example.db").resolve(),
            )

    def test_cli_initializes_and_seeds_configured_database(self):
        config = {"database": {"sqlite_path": str(self.db_path)}}
        with patch.object(sqlite_db, "load_config", return_value=config):
            with patch("sys.argv", ["sqlite_db", "--seed-sample-faqs"]):
                sqlite_db.main()
            self.assertEqual(len(sqlite_db.fetch_rows("policy_faq")), len(sqlite_db.SAMPLE_FAQS))


if __name__ == "__main__":
    unittest.main()
