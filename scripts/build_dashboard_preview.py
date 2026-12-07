"""CLI independiente para generar el Dashboard Preview Benchmark (100 % aislado y solo-lectura)."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import DB_DIR
from src.core.dashboard.preview_benchmark import (
    DEFAULT_PREVIEW_PATH,
    render_preview_benchmark_html,
)


def _create_readonly_session(db_path: Path) -> Session:
    if not db_path.exists():
        raise FileNotFoundError(f"Base de datos SQLite no encontrada: {db_path}")
    ro_uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    engine = create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(ro_uri, uri=True, check_same_thread=False),
        future=True,
    )
    return Session(bind=engine, autoflush=False, autocommit=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera output/dashboard/preview_benchmark.html en modo solo-lectura."
    )
    parser.add_argument("--days-ahead", type=int, default=7, help="Días futuros a incluir (default: 7).")
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_PREVIEW_PATH),
        help="Ruta del archivo HTML de prueba.",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=str(DB_DIR / "sports_ai_lab.db"),
        help="Ruta a la BD SQLite a leer en modo solo-lectura.",
    )
    args = parser.parse_args()

    session = _create_readonly_session(Path(args.db_path))
    try:
        out_path, data = render_preview_benchmark_html(
            session,
            output_path=Path(args.output),
            days_ahead=args.days_ahead,
        )
    finally:
        session.close()

    dh = data["data_health"]
    dk = dh["kpis"]
    print("\n=== PREVIEW BENCHMARK HTML GENERADO (AISLADO) ===")
    print(f"Archivo            : {out_path}")
    print(f"Partidos incluidos : {len(data['preview_matches'])}")
    print(f"Picks en Screener  : {len(data['screener_picks'])}")
    print(f"Cobertura cuotas   : {dk['with_odds']}/{dk['scheduled_total']} partidos")
    print(f"Cobertura contexto : {dk['with_context']}/{dk['scheduled_total']} partidos")
    print(
        f"Brechas 2026-27    : {dk['cur_season_missing_ht']} sin HT | "
        f"{dk['cur_season_missing_shots']} sin tiros/córners | "
        f"xG real {dk['cur_season_xg']}/{dk['cur_season_total']}"
    )
    print("\nCasas de cuotas por liga:")
    for u in dh["upcoming_coverage"]:
        print(
            f"  - {u['league_code']}: {u['scheduled']} prog | "
            f"Pin={u['has_pinnacle']}, B365={u['has_bet365']}, DK={u['has_draftkings']}, Ctx={u['has_context']}"
        )


if __name__ == "__main__":
    main()
