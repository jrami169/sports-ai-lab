"""CLI de auditoría diaria (Pilar 3): sincroniza marcadores finales, califica predicciones y purga TTL."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.db.session import init_db, session_scope
from src.core.evals.audit import (
    audit_sealed_production_predictions,
    purge_expired_context_signals,
)
from src.core.evals.picks import settle_paper_picks
from src.core.rag.store import LocalRagStore
from src.sports.football.ingest import sync_finished_scores_espn
from src.sports.nba.ingest import sync_recent_finished_nba_espn


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sincroniza resultados terminados recientes, audita predicciones selladas y purga contexto antiguo."
    )
    parser.add_argument("--sport", choices=["football", "nba"], default="football", help="Deporte a auditar.")
    parser.add_argument("--days-back", type=int, default=5, help="Días hacia atrás para verificar marcadores ESPN.")
    parser.add_argument(
        "--skip-sync",
        action="store_true",
        help="Omitir consulta a ESPN y solo recalcular métricas sobre partidos ya finalizados en SQLite.",
    )
    parser.add_argument(
        "--retention-days",
        type=int,
        default=30,
        help="Días de retención de context_signals tras su expiración TTL (default: 30).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    init_db()

    with session_scope() as session:
        if args.skip_sync:
            sync_res = {"checked_events": 0, "updated_to_finished": 0, "by_league": {}}
        elif args.sport == "nba":
            nba_sync = sync_recent_finished_nba_espn(session, days_back=args.days_back)
            sync_res = {
                "checked_events": nba_sync.get("events_scanned", 0),
                "updated_to_finished": nba_sync.get("events_upserted", 0),
                "by_league": {"NBA": nba_sync.get("events_upserted", 0)},
            }
        else:
            sync_res = sync_finished_scores_espn(session, days_back=args.days_back)
        audit_res = audit_sealed_production_predictions(session, sport_code=args.sport)
        picks_res = settle_paper_picks(session, sport_code=args.sport)
        purged = purge_expired_context_signals(session, retention_days=args.retention_days)

    rag_purged = 0
    try:
        rag_store = LocalRagStore()
        if rag_store.load() > 0:
            rag_purged = rag_store.purge_expired()
            if rag_purged > 0:
                rag_store.save()
    except Exception as exc:  # noqa: BLE001
        logging.warning("No se pudo purgar RAG store expirado: %s", exc)

    print("\n=== AUDITORÍA DIARIA (PILAR 3) ===")
    print(
        f"Marcadores ESPN sincronizados : revisados={sync_res['checked_events']} | "
        f"finalizados_nuevos={sync_res['updated_to_finished']}"
    )
    print(
        f"Predicciones selladas medidas : corridas={audit_res['runs_audited']} | "
        f"partidos_liquidados={audit_res['settled_events']} | métricas_guardadas={audit_res['metrics_written']}"
    )
    print(
        f"Paper Picks liquidados        : liquidados={picks_res['settled']} "
        f"(ganados={picks_res['won']}, perdidos={picks_res['lost']}, nulos={picks_res['void']}, "
        f"leakage={picks_res['rejected_leakage']})"
    )
    print(f"Contexto vencido purgado      : {purged} registros (> {args.retention_days} días post-TTL) | RAG purgado={rag_purged}")
    for r in audit_res.get("runs", []):
        print(f"  - Run #{r['model_run_id']} ({r['model_name']}): liquidados={r['settled_events']} | leakage_rechazados={r['rejected_leakage']}")


if __name__ == "__main__":
    main()
