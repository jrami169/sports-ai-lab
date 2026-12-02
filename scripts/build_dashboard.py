"""CLI para generar el Dashboard HTML interactivo local desde SQLite (Pilar 7)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.dashboard.generator import DEFAULT_DASHBOARD_PATH, render_dashboard_html
from src.core.db.session import init_db, session_scope


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera output/dashboard/index.html de forma determinista desde SQLite."
    )
    parser.add_argument("--sport", default="football", help="Código del deporte (default: football).")
    parser.add_argument("--days-ahead", type=int, default=7, help="Días futuros a incluir en el dashboard.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_DASHBOARD_PATH),
        help="Ruta del archivo HTML generado.",
    )
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="Guardar además una copia fechada dashboard_YYYY-MM-DD.html.",
    )
    args = parser.parse_args()
    init_db()

    with session_scope() as session:
        out_path, data = render_dashboard_html(
            session,
            output_path=args.output,
            sport_code=args.sport,
            days_ahead=args.days_ahead,
            write_dated_snapshot=args.snapshot,
        )

    k = data["kpis"]
    print("\n=== DASHBOARD HTML GENERADO ===")
    print(f"Archivo            : {out_path}")
    print(f"Partidos incluidos : {k['upcoming_matches']} (hoy: {k['today_matches']})")
    print(f"Briefs RAG OK      : {k['briefs_ok']} | Docs RAG: {k['rag_docs']}")
    print(f"FinOps LLM         : {k['llm_calls_ok']}/{k['llm_calls_total']} OK ({k['llm_tokens_total']:,} tokens)")


if __name__ == "__main__":
    main()
