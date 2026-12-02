"""CLI diario de contexto deportivo (Hito 1.3 — Pilares 2, 4, 5 y 6).

Ejemplo de uso:
    .venv\\Scripts\\python.exe scripts/enrich_football_context.py --days-ahead 7 --max-llm-matches 10
    .venv\\Scripts\\python.exe scripts/enrich_football_context.py --event-date 2026-12-02 --max-llm-matches 10
    .venv\\Scripts\\python.exe scripts/enrich_football_context.py --no-llm
"""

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
from src.sports.football.context import enrich_upcoming_football_context


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enriquece partidos próximos de fútbol con FPL, noticias, RAG local (FAISS+TTL) y LLM FinOps."
    )
    parser.add_argument(
        "--days-ahead",
        type=int,
        default=0,
        help="Días futuros a enriquecer en Escalón A médico/noticias (default: 0).",
    )
    parser.add_argument(
        "--llm-days-ahead",
        type=int,
        default=None,
        help="Horizonte en días para invocar LLM/RAG (default: igual a --days-ahead).",
    )
    parser.add_argument(
        "--event-date",
        type=str,
        default=None,
        help="Fecha exacta YYYY-MM-DD para filtrar solo una jornada.",
    )
    parser.add_argument(
        "--max-llm-matches",
        type=int,
        default=12,
        help="Máximo de partidos a procesar con LLM/RAG por corrida (default: 12).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Ejecuta solo Escalón A (FPL + noticias + índice FAISS) sin invocar LLMs.",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "groq", "google_ai_studio", "openrouter", "ollama"],
        default="auto",
        help="Forzar proveedor LLM o usar cascada FinOps automática (Groq -> Gemini -> OpenRouter -> Ollama).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    init_db()
    target_date = date.fromisoformat(args.event_date) if args.event_date else None
    force_provider = None if args.provider == "auto" else args.provider

    with session_scope() as session:
        summary = enrich_upcoming_football_context(
            session,
            days_ahead=args.days_ahead,
            llm_days_ahead=args.llm_days_ahead,
            target_date=target_date,
            max_llm_matches=args.max_llm_matches,
            use_llm=not args.no_llm,
            force_provider=force_provider,
        )

    print("\n=== RESUMEN HITO 1.3 — CONTEXTO & RAG ===")
    print(f"Partidos próximos detectados : {summary['events_found']}")
    if "sources" in summary:
        s = summary["sources"]
        r = summary["rag_store"]
        sig = summary["signals"]
        b = summary["briefs"]
        print(
            f"Fuentes descargadas          : FPL={s['fpl_docs']} | MedEU={s.get('medical_eu_docs', 0)} "
            f"| ESPN={s['espn_docs']} | RSS={s['rss_docs']}"
        )
        print(
            f"Índice RAG local             : total={r['total_indexed']} | añadidos={r['added']} "
            f"| purgados_TTL={r['purged_expired']} | cuarentena={r['quarantined']}"
        )
        print(
            f"Señales guardadas en SQLite  : FPL(A)={sig['fpl_deterministic_saved']} | LLM(B)={sig['llm_extracted_saved']}"
        )
        print(
            f"Briefs RAG (C)               : procesados={b['processed']} | OK={b['ok']} "
            f"| ABSTAINED={b['abstained']} | UNAVAILABLE={b['unavailable']}"
        )

        if summary["matches"]:
            print("\nDetalle por partido procesado:")
            for m in summary["matches"]:
                print(
                    f"  [{m['date']}] {m['league']:14s} | {m['match']:36s} | "
                    f"hits={m['rag_hits']} | sigs={m['llm_signals']} | "
                    f"brief={m['brief_status']:21s} | citas={m['citations']} | prov={m['provider']}"
                )
                print(f"      -> {m['headline']}")


if __name__ == "__main__":
    main()
