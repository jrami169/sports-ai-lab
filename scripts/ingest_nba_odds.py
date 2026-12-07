"""CLI de ingesta de cuotas NBA ($0: OddsPapi v4 Pinnacle/Bet365 + ESPN Pickcenter)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.db.session import build_engine, session_scope
from src.sports.nba.odds import ingest_all_nba_odds


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta de cuotas NBA ($0).")
    parser.add_argument("--days-ahead", type=int, default=7, help="Horizonte en días.")
    parser.add_argument("--no-oddspapi", action="store_true", help="Omitir OddsPapi v4.")
    parser.add_argument("--no-espn", action="store_true", help="Omitir ESPN Pickcenter.")
    parser.add_argument("--force", action="store_true", help="Forzar petición OddsPapi incluso sin juegos hoy.")
    parser.add_argument(
        "--bookmakers",
        type=str,
        default="pinnacle,bet365",
        help="Casas OddsPapi separadas por coma.",
    )
    args = parser.parse_args()

    bks = [b.strip().lower() for b in args.bookmakers.split(",") if b.strip()]
    engine = build_engine()
    with session_scope(engine) as session:
        res = ingest_all_nba_odds(
            session,
            days_ahead=args.days_ahead,
            use_oddspapi=not args.no_oddspapi,
            use_espn=not args.no_espn,
            bookmakers=bks,
            force_oddspapi=args.force,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
