"""Cargador central de configuración multi-deporte para Sports AI Lab."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "sports_config.yaml"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DB_DIR = DATA_DIR / "db"


def load_env() -> None:
    """Carga variables locales desde .env si existe."""
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file)


@lru_cache(maxsize=1)
def get_sports_config() -> dict[str, Any]:
    """Lee config/sports_config.yaml una sola vez."""
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def get_database_url() -> str:
    """Retorna la URL de SQLAlchemy resolviendo rutas SQLite relativas a la raíz."""
    load_env()
    cfg = get_sports_config()
    raw_url = os.getenv("DATABASE_URL") or cfg["project"]["database_url"]
    if raw_url.startswith("sqlite:///") and not raw_url.startswith("sqlite:////"):
        rel_path = raw_url.removeprefix("sqlite:///")
        abs_path = (PROJECT_ROOT / rel_path).resolve()
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{abs_path.as_posix()}"
    return raw_url
