import unittest
from unittest.mock import patch

from structlog.testing import capture_logs

from app.utils import config


class EmployeeConfigTests(unittest.TestCase):
    def test_reads_employee_details_and_individual_fields(self):
        employee = {"name": "Private Name", "skills": ["Example skill"], "salary": "private"}
        with patch.object(config, "load_config", return_value={"employee": employee}):
            with capture_logs() as events:
                self.assertEqual(config.get_employee_config(), employee)
                self.assertEqual(config.get_employee_detail("skills"), ["Example skill"])
                self.assertEqual(config.get_employee_detail("salary"), "private")
        self.assertNotIn("Private Name", str(events))
        self.assertNotIn("Example skill", str(events))
        self.assertNotIn("private", str(events))

    def test_rejects_missing_or_invalid_employee_configuration(self):
        for value in (None, [], "invalid"):
            with self.subTest(value=value):
                with patch.object(config, "load_config", return_value={"employee": value}):
                    with capture_logs() as events:
                        with self.assertRaises(ValueError):
                            config.get_employee_config()
                    self.assertEqual(events[0]["event"], "config.employee_invalid")

    def test_rejects_missing_or_invalid_field(self):
        with patch.object(config, "load_config", return_value={"employee": {"name": "value"}}):
            with capture_logs() as events:
                with self.assertRaises(KeyError):
                    config.get_employee_detail("missing")
                with self.assertRaises(ValueError):
                    config.get_employee_detail(" ")
            self.assertEqual(events[1]["event"], "config.employee_field_missing")
            self.assertEqual(events[2]["event"], "config.employee_field_invalid")


if __name__ == "__main__":
    unittest.main()
