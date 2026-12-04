"""CLI opcional para generar tarjetas editoriales de análisis de picks (Pilares 2 y 6 — $0)."""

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
from src.core.evals.pick_narrative import enrich_today_picks_with_llm_analysis


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera análisis editoriales opcionales (Pydantic + Fact-Sheet SQLite) para los picks principales."
    )
    parser.add_argument("--days-ahead", type=int, default=0, help="Horizonte de días futuros (default: 0 = solo hoy).")
    parser.add_argument("--max-picks", type=int, default=8, help="Tope máximo de picks principales a redactar.")
    parser.add_argument("--no-llm", action="store_true", help="Usar solo redacción determinista $0 (sin llamadas LLM).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    init_db()

    with session_scope() as session:
        res = enrich_today_picks_with_llm_analysis(
            session,
            sport_code="football",
            days_ahead=args.days_ahead,
            max_picks=args.max_picks,
            no_llm=args.no_llm,
        )

    print("\n=== ANÁLISIS EDITORIAL DE PICKS (OPCIONAL) ===")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
