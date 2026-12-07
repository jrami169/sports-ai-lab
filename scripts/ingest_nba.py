"""CLI de ingesta histórica, sincronización diaria ESPN y Elo pre-partido para NBA."""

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
from src.sports.nba.ingest import (
    audit_nba_database,
    compute_and_store_nba_elo,
    get_default_nba_year_bounds,
    ingest_nba_historical_sportsdataverse,
    ingest_upcoming_fixtures_nba_espn,
    sync_recent_finished_nba_espn,
)


def parse_args() -> argparse.Namespace:
    default_start, default_end = get_default_nba_year_bounds()
    parser = argparse.ArgumentParser(description="Ingesta histórica y diaria de NBA -> SQLite")
    parser.add_argument("--start-year", type=int, default=default_start)
    parser.add_argument("--end-year", type=int, default=default_end)
    parser.add_argument(
        "--skip-historical",
        action="store_true",
        help="Omitir carga histórica de SportsDataverse (modo incremental diario)",
    )
    parser.add_argument("--days-back", type=int, default=3, help="Días atrás a sincronizar vía ESPN")
    parser.add_argument("--days-ahead", type=int, default=7, help="Días futuros de fixtures ESPN")
    parser.add_argument(
        "--skip-fixtures",
        action="store_true",
        help="Omitir sincronización diaria de partidos recientes/próximos ESPN",
    )
    parser.add_argument(
        "--skip-elo",
        action="store_true",
        help="Omitir cálculo de Elo NBA pre-partido",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Solo imprime el resumen de cobertura NBA en SQLite",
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

    if not args.audit_only:
        with session_scope(engine) as session:
            if not args.skip_historical:
                res = ingest_nba_historical_sportsdataverse(
                    session,
                    start_year=args.start_year,
                    end_year=args.end_year,
                )
                print("\n[1/4 Histórico SportsDataverse NBA]", json.dumps(res, indent=2, ensure_ascii=False))

            if not args.skip_fixtures:
                res_recent = sync_recent_finished_nba_espn(session, days_back=args.days_back)
                print("\n[2/4 Resultados Recientes ESPN NBA]", json.dumps(res_recent, indent=2, ensure_ascii=False))

                res_up = ingest_upcoming_fixtures_nba_espn(session, days_ahead=args.days_ahead)
                print("\n[3/4 Fixtures Próximos ESPN NBA]", json.dumps(res_up, indent=2, ensure_ascii=False))

            if not args.skip_elo:
                res_elo = compute_and_store_nba_elo(session)
                print("\n[4/4 Elo NBA Pre-Partido]", json.dumps(res_elo, indent=2, ensure_ascii=False))

    with session_scope(engine) as session:
        audit = audit_nba_database(session)
        print("\n=== AUDITORÍA DE INTEGRIDAD NBA EN SQLITE ===")
        print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
