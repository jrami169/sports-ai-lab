"""CLI para generar los Dashboards HTML interactivos locales desde SQLite (Pilar 7)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.dashboard.generator import DEFAULT_DASHBOARD_PATH, render_dashboard_html
from src.core.dashboard.nba_generator import DEFAULT_NBA_DASHBOARD_PATH
from src.core.db.session import init_db, session_scope


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera output/dashboard/index.html y/o nba.html de forma determinista desde SQLite."
    )
    parser.add_argument(
        "--sport",
        choices=["football", "nba", "all"],
        default="football",
        help="Deporte a renderizar: football, nba o all (default: football).",
    )
    parser.add_argument("--days-ahead", type=int, default=7, help="Días futuros a incluir en el dashboard.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Ruta personalizada del archivo HTML (solo cuando --sport no es 'all').",
    )
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="Guardar además una copia fechada.",
    )
    args = parser.parse_args()
    init_db()

    sports_to_build = ["football", "nba"] if args.sport == "all" else [args.sport]

    with session_scope() as session:
        for sp in sports_to_build:
            if args.output and args.sport != "all":
                target = Path(args.output)
            else:
                target = DEFAULT_NBA_DASHBOARD_PATH if sp == "nba" else DEFAULT_DASHBOARD_PATH

            out_path, data = render_dashboard_html(
                session,
                output_path=target,
                sport_code=sp,
                days_ahead=args.days_ahead,
                write_dated_snapshot=args.snapshot,
            )
            k = data["kpis"]
            print(f"\n=== DASHBOARD HTML GENERADO ({sp.upper()}) ===")
            print(f"Archivo            : {out_path}")
            print(f"Partidos incluidos : {k['upcoming_matches']} (hoy: {k['today_matches']})")
            if sp == "football":
                print(f"Briefs RAG OK      : {k['briefs_ok']} | Docs RAG: {k['rag_docs']}")
                print(
                    f"FinOps LLM         : {k['llm_calls_ok']}/{k['llm_calls_total']} OK "
                    f"({k['llm_tokens_total']:,} tokens)"
                )


if __name__ == "__main__":
    main()
