"""CLI multi-deporte de captura de cuotas de cierre pre-kickoff para CLV real ($0 FinOps-safe).

Flujo por deporte (`football`, `nba`, o `all`):
1. Verifica en SQLite si existen `paper_picks` en estado `pending` cuyos partidos
   arrancan en los próximos `--window-minutes` (default: 240 min).
2. Guarda FinOps independiente por deporte: si no hay partidos inminentes para ese deporte
   (y no se pasa `--force`), consume 0 peticiones HTTP a OddsPapi/ESPN.
3. Si sí hay picks inminentes:
   - Consulta OddsPapi v4 solo para `pinnacle` (1 petición HTTP cubre las 4 ligas de Fútbol
     o toda la NBA), cuidando el presupuesto gratuito de 250 req/mes.
   - Consulta ESPN DraftKings (gratis ilimitado) como respaldo de cierre.
   - Ejecuta `refresh_closing_odds_for_pending_picks` (actualiza `closing_odds`,
     `closing_fair_prob` y `closing_odds_source` solo pre-kickoff, con proyección Gaussiana
     cuando una línea NBA se mueve en puntos, sin crear picks nuevos).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy.orm import Session

from src.core.db.session import init_db, session_scope
from src.core.evals.picks import (
    find_imminent_pending_pick_events,
    refresh_closing_odds_for_pending_picks,
)
from src.sports.football.odds import ingest_espn_odds, ingest_oddspapi
from src.sports.nba.odds import ingest_espn_nba_odds, ingest_oddspapi_nba


def capture_sport_closing_odds(
    session: Session,
    *,
    sport_code: str,
    window_minutes: int,
    bookmakers: list[str],
    skip_oddspapi: bool = False,
    skip_espn: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Ejecuta la guarda FinOps y captura de cierre para un deporte concreto (`football` o `nba`)."""
    imminent = find_imminent_pending_pick_events(
        session,
        sport_code=sport_code,
        window_minutes=window_minutes,
    )
    if not imminent and not force:
        return {
            "sport": sport_code,
            "status": "skipped_no_imminent_picks",
            "window_minutes": window_minutes,
            "imminent_events": 0,
            "oddspapi_requests": 0,
            "odds_written": 0,
            "picks_checked": 0,
            "closing_updated": 0,
            "db_changed": False,
        }

    if sport_code == "football":
        op_res = (
            {"status": "skipped_flag", "requests_made": 0, "odds_written": 0}
            if skip_oddspapi
            else ingest_oddspapi(
                session,
                days_ahead=1,
                bookmakers=bookmakers,
                force=True,
            )
        )
        espn_res = (
            {"status": "skipped_flag", "odds_written": 0}
            if skip_espn
            else ingest_espn_odds(session, days_ahead=1)
        )
    elif sport_code == "nba":
        op_res = (
            {"status": "skipped_flag", "requests_made": 0, "odds_written": 0}
            if skip_oddspapi
            else ingest_oddspapi_nba(
                session,
                days_ahead=1,
                bookmakers=bookmakers,
                force=True,
                smart_fallback=False,
            )
        )
        espn_res = (
            {"status": "skipped_flag", "odds_written": 0}
            if skip_espn
            else ingest_espn_nba_odds(session, days_ahead=1)
        )
    else:
        raise ValueError(f"Deporte no soportado para captura CLV: {sport_code}")

    clv_res = refresh_closing_odds_for_pending_picks(
        session,
        sport_code=sport_code,
        window_minutes=None if force else window_minutes,
    )
    odds_written = int(op_res.get("odds_written", 0)) + int(espn_res.get("odds_written", 0))
    closing_updated = int(clv_res.get("closing_updated", 0))
    return {
        "sport": sport_code,
        "status": "ok",
        "window_minutes": window_minutes,
        "imminent_events": len(imminent),
        "oddspapi_status": op_res.get("status"),
        "oddspapi_requests": int(op_res.get("requests_made", 0)),
        "odds_written": odds_written,
        "picks_checked": int(clv_res.get("picks_checked", 0)),
        "closing_updated": closing_updated,
        "db_changed": (odds_written > 0 or closing_updated > 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Captura cuotas de cierre pre-kickoff (Pinnacle + ESPN) para medición real de CLV."
    )
    parser.add_argument(
        "--sport",
        choices=["football", "nba", "all"],
        default="all",
        help="Deporte a auditar (default: all = football + nba con guarda FinOps independiente).",
    )
    parser.add_argument(
        "--window-minutes",
        type=int,
        default=240,
        help="Ventana máxima antes del kickoff en minutos para disparar la captura (default: 240).",
    )
    parser.add_argument(
        "--include-bet365",
        action="store_true",
        help="Además de Pinnacle, consultar Bet365 en OddsPapi (+1 req por deporte activo).",
    )
    parser.add_argument(
        "--skip-oddspapi",
        action="store_true",
        help="Omitir llamada a OddsPapi (útil para pruebas locales sin consumir cuota).",
    )
    parser.add_argument(
        "--skip-espn",
        action="store_true",
        help="Omitir llamada a ESPN DraftKings.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Forzar consulta de cuotas incluso si no hay picks pendientes dentro de la ventana.",
    )
    parser.add_argument(
        "--github-output",
        type=str,
        default=None,
        help="Ruta opcional ($GITHUB_OUTPUT) para escribir db_changed=true|false.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    init_db()

    bookmakers = ["pinnacle", "bet365"] if args.include_bet365 else ["pinnacle"]
    sports_to_run = ["football", "nba"] if args.sport == "all" else [args.sport]
    by_sport: dict[str, dict[str, Any]] = {}

    with session_scope() as session:
        for sp_code in sports_to_run:
            by_sport[sp_code] = capture_sport_closing_odds(
                session,
                sport_code=sp_code,
                window_minutes=args.window_minutes,
                bookmakers=bookmakers,
                skip_oddspapi=args.skip_oddspapi,
                skip_espn=args.skip_espn,
                force=args.force,
            )

    db_changed = any(bool(res.get("db_changed")) for res in by_sport.values())
    summary: dict[str, Any] = {
        "sport": args.sport,
        "window_minutes": args.window_minutes,
        "oddspapi_requests": sum(int(res.get("oddspapi_requests", 0)) for res in by_sport.values()),
        "odds_written": sum(int(res.get("odds_written", 0)) for res in by_sport.values()),
        "closing_updated": sum(int(res.get("closing_updated", 0)) for res in by_sport.values()),
        "db_changed": db_changed,
        "by_sport": by_sport,
    }

    if args.github_output:
        out_path = Path(args.github_output)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(f"db_changed={'true' if db_changed else 'false'}\n")

    print("\n=== CAPTURA DE CUOTAS DE CIERRE (CLV) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
