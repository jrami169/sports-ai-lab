"""CLI de ingesta de cuotas de mercado ($0 sostenible: OddsPapi v4 + ESPN + The Odds API reserva)."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import get_sports_config
from src.core.db.session import init_db, session_scope
from src.sports.football.odds import ingest_espn_odds, ingest_oddspapi, ingest_the_odds_api


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Descarga cuotas pre-partido en 3 niveles ($0): "
            "Tier 1 OddsPapi v4 (4 ligas en 1 req/casa), "
            "Tier 2 ESPN (gratis ilimitado), "
            "Tier 3 The Odds API (reserva opcional)."
        )
    )
    parser.add_argument("--days-ahead", type=int, default=7, help="Días futuros a cubrir (default: 7).")
    parser.add_argument(
        "--the-odds-days-ahead",
        type=int,
        default=0,
        help="Días futuros para The Odds API si se activa con --enable-the-odds (default: 0).",
    )
    parser.add_argument(
        "--max-the-odds-events",
        type=int,
        default=None,
        help="Máximo de partidos a consultar en The Odds API si se activa.",
    )
    parser.add_argument("--event-date", type=str, default=None, help="Fecha exacta YYYY-MM-DD opcional.")
    parser.add_argument("--force-oddspapi", action="store_true", help="Forzar llamada a OddsPapi aunque no haya partidos hoy.")
    parser.add_argument("--skip-oddspapi", action="store_true", help="Omitir Tier 1 OddsPapi v4.")
    parser.add_argument("--skip-espn", action="store_true", help="Omitir Tier 2 ESPN DraftKings.")
    parser.add_argument(
        "--enable-the-odds",
        action="store_true",
        help="Activar Tier 3 The Odds API (desactivado por defecto para preservar créditos de reserva).",
    )
    parser.add_argument("--skip-the-odds", action="store_true", help="Compatibilidad: omite The Odds API.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    init_db()
    target_date = date.fromisoformat(args.event_date) if args.event_date else None
    odds_cfg = get_sports_config().get("odds", {})
    run_the_odds = (args.enable_the_odds or bool(odds_cfg.get("enable_the_odds_api_fallback", False))) and not args.skip_the_odds

    with session_scope() as session:
        op_res = (
            {"source": "oddspapi", "status": "skipped_flag", "requests_made": 0, "events_matched": 0, "odds_written": 0, "per_bookmaker": {}}
            if args.skip_oddspapi
            else ingest_oddspapi(
                session,
                days_ahead=args.days_ahead,
                target_date=target_date,
                force=args.force_oddspapi,
            )
        )
        espn_res = (
            {"source": "espn_draftkings", "events_checked": 0, "events_with_odds": 0, "odds_written": 0}
            if args.skip_espn
            else ingest_espn_odds(session, days_ahead=args.days_ahead, target_date=target_date)
        )
        toa_res = (
            ingest_the_odds_api(
                session,
                days_ahead=args.the_odds_days_ahead,
                target_date=target_date,
                max_events_per_run=args.max_the_odds_events,
            )
            if run_the_odds
            else {"source": "the_odds_api", "status": "disabled_reserve", "events_enriched": 0, "odds_written": 0}
        )

    print("\n=== INGESTA DE CUOTAS DE MERCADO ($0 SOSTENIBLE) ===")
    print(
        f"Tier 1 OddsPapi v4 : estado={op_res['status']} | peticiones={op_res.get('requests_made', 0)} | "
        f"partidos={op_res.get('events_matched', 0)} | filas_guardadas={op_res.get('odds_written', 0)} | "
        f"casas={op_res.get('per_bookmaker', {})}"
    )
    print(
        f"Tier 2 ESPN (DK)   : revisados={espn_res['events_checked']} | "
        f"con_cuotas={espn_res['events_with_odds']} | filas_guardadas={espn_res['odds_written']}"
    )
    print(
        f"Tier 3 The Odds API: estado={toa_res['status']} | "
        f"enriquecidos={toa_res['events_enriched']} | filas_guardadas={toa_res['odds_written']} "
        f"| créditos_restantes={toa_res.get('credits_remaining', 'N/A')}"
    )


if __name__ == "__main__":
    main()
