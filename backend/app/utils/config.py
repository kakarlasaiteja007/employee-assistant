import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .logging import get_logger

BACKEND_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = BACKEND_DIR / "config" / "config.json"
ENV_PATH = BACKEND_DIR / ".env"
logger = get_logger(__name__)


def load_config() -> dict[str, Any]:
    """Load the backend JSON configuration."""
    try:
        with CONFIG_PATH.open(encoding="utf-8") as config_file:
            config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as error:
        logger.error("config.load_failed", error_type=type(error).__name__)
        raise RuntimeError(f"Unable to load configuration from {CONFIG_PATH}") from error

    if not isinstance(config, dict):
        logger.error("config.invalid_format")
        raise ValueError(f"Configuration in {CONFIG_PATH} must be a JSON object")
    return config


def get_retrieval_config() -> dict[str, Any]:
    """Return retrieval settings from the backend configuration."""
    retrieval_config = load_config().get("retrieval", {})
    if not isinstance(retrieval_config, dict):
        raise ValueError("The 'retrieval' configuration must be a JSON object")
    return retrieval_config


def get_employee_config() -> dict[str, Any]:
    """Return the employee details from the backend configuration."""
    employee = load_config().get("employee")
    if not isinstance(employee, dict):
        logger.error("config.employee_invalid")
        raise ValueError("The 'employee' configuration must be a JSON object")
    logger.info("config.employee_loaded", field_count=len(employee))
    return employee


def get_employee_detail(field: str) -> Any:
    """Return one employee detail, raising if the field is invalid or absent."""
    if not isinstance(field, str) or not field.strip():
        logger.error("config.employee_field_invalid")
        raise ValueError("Employee field must be a non-empty string")
    employee = get_employee_config()
    if field not in employee:
        logger.error("config.employee_field_missing")
        raise KeyError(field)
    return employee[field]


def get_openai_api_key() -> str:
    """Load and return the OpenAI API key from the environment or backend .env."""
    load_dotenv(ENV_PATH, override=False)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        logger.warning("config.openai_api_key_missing")
        raise RuntimeError(
            f"OPENAI_API_KEY is not set. Add it to {ENV_PATH} or the process environment."
        )
    return api_key
