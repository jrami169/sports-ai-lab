"""CLI de contexto médico y noticias RAG para NBA (Hito 2.4 — $0)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.db.session import build_engine, session_scope
from src.sports.nba.context import enrich_upcoming_nba_context


def main() -> None:
    parser = argparse.ArgumentParser(description="Enriquecimiento contextual NBA ($0).")
    parser.add_argument("--days-ahead", type=int, default=3, help="Horizonte en días para Escalón A.")
    parser.add_argument("--llm-days-ahead", type=int, default=1, help="Horizonte en días para Escalón B/C.")
    parser.add_argument("--use-llm", action="store_true", help="Activar extracción y briefs LLM/RAG.")
    parser.add_argument("--max-llm-matches", type=int, default=6, help="Máximo partidos con LLM.")
    args = parser.parse_args()

    engine = build_engine()
    with session_scope(engine) as session:
        res = enrich_upcoming_nba_context(
            session,
            days_ahead=args.days_ahead,
            llm_days_ahead=args.llm_days_ahead,
            use_llm=args.use_llm,
            max_llm_matches=args.max_llm_matches,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
