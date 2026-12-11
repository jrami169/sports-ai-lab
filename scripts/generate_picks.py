"""CLI de generación y sellado pre-partido de Paper Picks (Kelly 0.25x máx 5% + Flat 1u)."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.db.session import init_db, session_scope
from src.core.evals.picks import (
    generate_and_seal_paper_picks,
    get_staking_config,
    prune_redundant_pending_picks,
    recalibrate_pending_picks_v2,
    summarize_paper_trading,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera y sella picks pre-partido con filtro anti-longshot y gestión de stake."
    )
    parser.add_argument("--sport", type=str, default="football", help="Deporte (default: football).")
    parser.add_argument("--days-ahead", type=int, default=7, help="Horizonte en días (default: 7).")
    parser.add_argument("--date", type=str, default=None, help="Fecha base YYYY-MM-DD opcional.")
    parser.add_argument(
        "--include-started",
        action="store_true",
        help="Generar picks también para partidos de hoy ya iniciados o terminados usando sus predicciones/cuotas pre-partido guardadas.",
    )
    parser.add_argument(
        "--prune-overlaps",
        action="store_true",
        help="Limpia picks pendientes sobrepuestos o excedentes en partidos aún no iniciados antes de generar nuevos.",
    )
    parser.add_argument(
        "--recalibrate-v2",
        action="store_true",
        help="Recalibra picks y combinadas pendientes estrictamente futuros al Motor v2 (Bayesiano + tope por partido).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    init_db()
    ref_today = date.fromisoformat(args.date) if args.date else None

    with session_scope() as session:
        if args.recalibrate_v2:
            rec_res = recalibrate_pending_picks_v2(session, sport_code=args.sport)
            print(
                f"Recalibración v2 pre-partido: eventos={rec_res.get('events_checked', 0)} | "
                f"ajustados={rec_res.get('events_adjusted', 0)} | "
                f"picks_eliminados={rec_res.get('picks_removed', 0)} | "
                f"picks_actualizados={rec_res.get('picks_updated', 0)} | "
                f"combos_elim={rec_res.get('combos_removed', 0)} | "
                f"combos_act={rec_res.get('combos_updated', 0)} | "
                f"exposición={rec_res.get('stake_before', 0.0):.1f}u -> {rec_res.get('stake_after', 0.0):.1f}u"
            )
        elif args.prune_overlaps:
            prune_res = prune_redundant_pending_picks(session, sport_code=args.sport)
            print(
                f"Limpieza pre-partido: eventos_revisados={prune_res.get('events_checked', 0)} | "
                f"eventos_ajustados={prune_res.get('events_pruned', 0)} | "
                f"picks_sobrepuestos_eliminados={prune_res.get('picks_removed', 0)}"
            )
        res = generate_and_seal_paper_picks(
            session,
            sport_code=args.sport,
            days_ahead=args.days_ahead,
            today=ref_today,
            include_started=args.include_started,
        )
        summary = summarize_paper_trading(session, sport_code=args.sport)

    print("\n=== MOTOR DE PICKS Y GESTIÓN DE STAKE (PAPER TRADING) ===")
    print(
        f"Estado={res['status']} | partidos_revisados={res.get('events_checked', 0)} | "
        f"con_picks={res.get('events_with_picks', 0)} | picks_nuevos={res.get('picks_created', 0)} | "
        f"closing_actualizados={res.get('closing_updated', 0)} | "
        f"ajustados_contexto={res.get('context_adjusted', 0)}"
    )
    cfg = get_staking_config(args.sport)
    print(
        f"Bankroll virtual : Kelly v2 (Bayes w={cfg['bayesian_model_weight']:.2f}, "
        f"máx {cfg['max_stake_pct']*100:.1f}u/pick, {cfg['max_event_stake_units']:.1f}u/part.)="
        f"{summary.get('bankroll_kelly', 100.0):.2f} u | "
        f"Flat 1u={summary.get('bankroll_flat', 100.0):.2f} u | "
        f"Total picks={summary.get('total_picks', 0)} (pendientes={summary.get('pending_picks', 0)}, "
        f"liquidados={summary.get('settled_picks', 0)})"
    )


if __name__ == "__main__":
    main()
