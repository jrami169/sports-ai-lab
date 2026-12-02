"""CLI diario: descarga próximos fixtures (ESPN) y genera/sella predicciones Ensemble en SQLite."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.db import init_db, seed_catalog_from_config, session_scope
from src.sports.football.ingest import ingest_upcoming_fixtures_espn
from src.sports.football.predict import generate_upcoming_predictions


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Predicciones diarias de Fútbol MVP (Ensemble Híbrido)")
    parser.add_argument("--days-ahead", type=int, default=7, help="Ventana de días futuros (default: 7)")
    parser.add_argument(
        "--skip-fixtures",
        action="store_true",
        help="No refrescar fixtures desde ESPN (usa los scheduled ya guardados en SQLite)",
    )
    args = parser.parse_args()

    t0 = time.time()
    engine = init_db()
    with session_scope(engine) as session:
        seed_catalog_from_config(session)
        if not args.skip_fixtures:
            fx_res = ingest_upcoming_fixtures_espn(session, days_ahead=args.days_ahead)
            print("=== FIXTURES PROXIMOS (ESPN) ===", flush=True)
            print(json.dumps(fx_res, indent=2, ensure_ascii=False), flush=True)

        df_preds, run_id = generate_upcoming_predictions(session, days_ahead=args.days_ahead)

    if df_preds.empty:
        print("No se encontraron partidos programados en la ventana solicitada.")
        return

    print(
        f"\n=== PREDICCIONES SELLADAS EN SQLITE (model_run_id={run_id} | {len(df_preds)} partidos | {time.time()-t0:.1f}s) ==="
    )
    for lg, grp in df_preds.groupby("league"):
        print(f"\n[{lg} — {len(grp)} partidos]")
        print(
            grp[
                ["date", "home", "away", "P(1)%", "P(X)%", "P(2)%", "DNB_1%", "BTTS%", "O2.5%", "E[Tot]", "E[H-A]"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
