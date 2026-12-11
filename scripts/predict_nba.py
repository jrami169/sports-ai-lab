"""CLI de producción para sellar predicciones NBA de los próximos días."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.db.session import build_engine, session_scope
from src.sports.nba.predict import predict_upcoming_nba_matches


def main() -> None:
    parser = argparse.ArgumentParser(description="Predictor NBA de producción ($0).")
    parser.add_argument("--days-ahead", type=int, default=7, help="Horizonte en días.")
    parser.add_argument("--model-version", type=str, default="ensemble_nba_v3_players", help="Versión del modelo.")
    args = parser.parse_args()

    engine = build_engine()
    with session_scope(engine) as session:
        summary_df, run_id = predict_upcoming_nba_matches(
            session=session,
            days_ahead=args.days_ahead,
            model_version=args.model_version,
        )

    if summary_df.empty:
        print(f"Sin partidos NBA programados en los próximos {args.days_ahead} días.")
        return

    print(f"Predicciones NBA selladas (ModelRun id={run_id}, partidos={len(summary_df)}):")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
