"""CLI ligero de captura de cuotas de cierre pre-kickoff para CLV real ($0 FinOps-safe).

Flujo:
1. Verifica en SQLite si existen `paper_picks` en estado `pending` cuyos partidos
   arrancan en los próximos `--window-minutes` (default: 180 min).
2. Guarda FinOps: si no hay partidos inminentes (y no se pasa `--force`), termina
   inmediatamente con 0 peticiones HTTP a OddsPapi/ESPN y `db_changed=false`.
3. Si sí hay picks inminentes:
   - Consulta OddsPapi v4 solo para `pinnacle` (1 petición HTTP cubre las 4 ligas),
     cuidando el presupuesto gratuito de 250 req/mes (~25-35 req/mes extra en total).
   - Consulta ESPN DraftKings (gratis ilimitado) como respaldo de cierre 1X2/Totales.
   - Ejecuta `refresh_closing_odds_for_pending_picks` (actualiza `closing_odds`,
     `closing_fair_prob` y `closing_odds_source` solo pre-kickoff, sin crear picks nuevos).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.db.session import init_db, session_scope
from src.core.evals.picks import (
    find_imminent_pending_pick_events,
    refresh_closing_odds_for_pending_picks,
)
from src.sports.football.odds import ingest_espn_odds, ingest_oddspapi


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Captura cuotas de cierre pre-kickoff (Pinnacle + ESPN) para medición real de CLV."
    )
    parser.add_argument(
        "--window-minutes",
        type=int,
        default=180,
        help="Ventana máxima antes del kickoff en minutos para disparar la captura (default: 180).",
    )
    parser.add_argument(
        "--include-bet365",
        action="store_true",
        help="Además de Pinnacle, consultar Bet365 en OddsPapi (+1 req por corrida).",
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
    summary: dict[str, object] = {}

    with session_scope() as session:
        imminent = find_imminent_pending_pick_events(
            session,
            sport_code="football",
            window_minutes=args.window_minutes,
        )
        if not imminent and not args.force:
            summary = {
                "status": "skipped_no_imminent_picks",
                "window_minutes": args.window_minutes,
                "imminent_events": 0,
                "oddspapi_requests": 0,
                "odds_written": 0,
                "closing_updated": 0,
                "db_changed": False,
            }
        else:
            op_res = (
                {"status": "skipped_flag", "requests_made": 0, "odds_written": 0}
                if args.skip_oddspapi
                else ingest_oddspapi(
                    session,
                    days_ahead=1,
                    bookmakers=bookmakers,
                    force=True,
                )
            )
            espn_res = (
                {"status": "skipped_flag", "odds_written": 0}
                if args.skip_espn
                else ingest_espn_odds(session, days_ahead=1)
            )
            clv_res = refresh_closing_odds_for_pending_picks(
                session,
                sport_code="football",
                window_minutes=None if args.force else args.window_minutes,
            )
            odds_written = int(op_res.get("odds_written", 0)) + int(espn_res.get("odds_written", 0))
            closing_updated = int(clv_res.get("closing_updated", 0))
            summary = {
                "status": "ok",
                "window_minutes": args.window_minutes,
                "imminent_events": len(imminent),
                "oddspapi_status": op_res.get("status"),
                "oddspapi_requests": int(op_res.get("requests_made", 0)),
                "odds_written": odds_written,
                "picks_checked": int(clv_res.get("picks_checked", 0)),
                "closing_updated": closing_updated,
                "db_changed": (odds_written > 0 or closing_updated > 0),
            }

    if args.github_output:
        out_path = Path(args.github_output)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(f"db_changed={'true' if summary.get('db_changed') else 'false'}\n")

    print("\n=== CAPTURA DE CUOTAS DE CIERRE (CLV) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
