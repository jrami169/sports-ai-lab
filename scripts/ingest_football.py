"""CLI de ingesta histórica y diaria para Fútbol MVP (4 ligas europeas)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.db import init_db, seed_catalog_from_config, session_scope
from src.sports.football.ingest import (
    audit_football_database,
    get_default_season_bounds,
    ingest_clubelo,
    ingest_football_data_co_uk,
    ingest_understat,
    ingest_upcoming_fixtures_espn,
)


def parse_args() -> argparse.Namespace:
    default_start, default_end = get_default_season_bounds()
    parser = argparse.ArgumentParser(description="Ingesta histórica y diaria de Fútbol -> SQLite")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["all"],
        choices=["all", "football_data", "understat", "clubelo", "fixtures"],
        help="Fuentes a ejecutar (por defecto: all)",
    )
    parser.add_argument("--start-season", type=int, default=default_start)
    parser.add_argument("--end-season", type=int, default=default_end)
    parser.add_argument("--days-ahead", type=int, default=7, help="Días hacia adelante para fixtures ESPN")
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        help="No refrescar caché de la temporada actual si ya existe en disco",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Solo imprime el reporte de integridad actual de SQLite",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    engine = init_db()
    with session_scope(engine) as session:
        seed_catalog_from_config(session)

    sources = (
        ["football_data", "understat", "clubelo", "fixtures"]
        if "all" in args.sources
        else args.sources
    )

    if not args.audit_only:
        with session_scope(engine) as session:
            if "football_data" in sources:
                res = ingest_football_data_co_uk(
                    session,
                    start_season=args.start_season,
                    end_season=args.end_season,
                    refresh_current=not args.no_refresh,
                )
                print("\n[1/4 DataHub / Open-Matchday]", json.dumps(res, indent=2, ensure_ascii=False))

            if "understat" in sources:
                res = ingest_understat(
                    session,
                    start_season=args.start_season,
                    end_season=args.end_season,
                    refresh_current=not args.no_refresh,
                )
                print("\n[2/4 Understat]", json.dumps(res, indent=2, ensure_ascii=False))

            if "clubelo" in sources:
                res = ingest_clubelo(session, force_refresh=False)
                print("\n[3/4 Elo pre-partido]", json.dumps(res, indent=2, ensure_ascii=False))

            if "fixtures" in sources:
                res = ingest_upcoming_fixtures_espn(session, days_ahead=args.days_ahead)
                print("\n[4/4 Fixtures Próximos (ESPN)]", json.dumps(res, indent=2, ensure_ascii=False))

    with session_scope(engine) as session:
        audit = audit_football_database(session)
        print("\n=== AUDITORÍA DE INTEGRIDAD EN SQLITE ===")
        print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
