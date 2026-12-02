"""Inicializa la base de datos SQLite y siembra deportes/ligas desde config."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import func, select

from src.core.config import get_database_url
from src.core.db import League, Sport, init_db, seed_catalog_from_config, session_scope


def main() -> None:
    db_url = get_database_url()
    engine = init_db(db_url)
    with session_scope(engine) as session:
        counts = seed_catalog_from_config(session)
        n_sports = session.scalar(select(func.count(Sport.id)))
        n_leagues = session.scalar(select(func.count(League.id)))

    print(f"Base inicializada en: {db_url}")
    print(
        f"Catálogo sembrado -> deportes nuevos: {counts['sports_created']} "
        f"(total: {n_sports}), ligas nuevas: {counts['leagues_created']} (total: {n_leagues})"
    )


if __name__ == "__main__":
    main()
