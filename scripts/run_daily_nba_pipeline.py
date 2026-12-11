"""Orquestador diario unificado para NBA (Hito 2.5 — $0 Cloud).

Ejecuta en orden estricto las 7 etapas diarias de NBA:
1. Sync diario NBA (`ingest_nba.py --skip-historical` — resultados recientes + box scores equipo/jugadores + calendario + Elo pre-partido)
2. Auditoría día siguiente (`audit_daily.py --sport nba --skip-sync` — liquidación picks/métricas)
3. Cuotas $0 NBA (`ingest_nba_odds.py` — OddsPapi v4 Pinnacle/Bet365 + ESPN Pickcenter)
4. Contexto médico y RAG (`enrich_nba_context.py` — ESPN NBA `/injuries` ponderado por VORP + noticias/RSS; corre ANTES de predict)
5. Predicciones selladas (`predict_nba.py` — Ensemble v3 con ratings causales de jugadores y bajas pre-partido + BivariatePointsDist)
6. Motor de Picks NBA (`generate_picks.py --sport nba --days-ahead 1` — bankroll independiente 100 u)
7. Reconstrucción de ambos Dashboards HTML (`build_dashboard.py --sport all` — `index.html` + `nba.html`)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_stage(name: str, cmd: list[str], *, critical: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n>>> [NBA ETAPA: {name}] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = round(time.perf_counter() - t0, 2)
    ok = proc.returncode == 0
    result = {
        "stage": name,
        "status": "ok" if ok else ("failed_critical" if critical else "degraded_non_critical"),
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
    }
    if not ok and critical:
        print(f"!!! Etapa crítica NBA '{name}' falló con código {proc.returncode}.", flush=True)
    elif not ok:
        print(
            f"WARN: Etapa no crítica NBA '{name}' falló ({proc.returncode}); continuando con degradación controlada.",
            flush=True,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta el pipeline diario completo de NBA ($0).")
    parser.add_argument("--days-ahead", type=int, default=7, help="Horizonte de calendario/predicciones (default: 7).")
    parser.add_argument(
        "--picks-days-ahead",
        type=int,
        default=1,
        help="Horizonte estricto para sellado de picks NBA (default: 1 día; evita líneas tempranas sin Injury Report).",
    )
    parser.add_argument("--days-back", type=int, default=3, help="Días atrás para sync de marcadores ESPN.")
    parser.add_argument("--context-days-ahead", type=int, default=2, help="Horizonte para parte médico/RAG NBA.")
    parser.add_argument("--use-llm", action="store_true", help="Activar extracción/briefs LLM en contexto NBA.")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--skip-odds", action="store_true")
    parser.add_argument("--skip-predict", action="store_true")
    parser.add_argument("--skip-context", action="store_true")
    parser.add_argument("--skip-dashboard", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    stages: list[tuple[str, list[str], bool]] = []

    if not args.skip_ingest:
        stages.append(
            (
                "ingest_nba_daily",
                [
                    py,
                    "scripts/ingest_nba.py",
                    "--skip-historical",
                    "--days-back",
                    str(args.days_back),
                    "--days-ahead",
                    str(args.days_ahead),
                ],
                True,
            )
        )
    if not args.skip_audit:
        audit_cmd = [py, "scripts/audit_daily.py", "--sport", "nba", "--days-back", str(args.days_back)]
        if not args.skip_ingest:
            audit_cmd.append("--skip-sync")
        stages.append(("audit_nba", audit_cmd, True))
    if not args.skip_odds:
        stages.append(
            ("ingest_nba_odds", [py, "scripts/ingest_nba_odds.py", "--days-ahead", str(args.days_ahead)], False)
        )
    if not args.skip_context:
        ctx_cmd = [
            py,
            "scripts/enrich_nba_context.py",
            "--days-ahead",
            str(args.context_days_ahead),
        ]
        if args.use_llm:
            ctx_cmd.append("--use-llm")
        stages.append(("enrich_nba_context", ctx_cmd, False))
    if not args.skip_predict:
        stages.append(
            ("predict_nba", [py, "scripts/predict_nba.py", "--days-ahead", str(args.days_ahead)], True)
        )
    if not args.skip_predict:
        stages.append(
            (
                "generate_nba_picks",
                [
                    py,
                    "scripts/generate_picks.py",
                    "--sport",
                    "nba",
                    "--days-ahead",
                    str(args.picks_days_ahead),
                    "--prune-overlaps",
                ],
                True,
            )
        )
    if not args.skip_dashboard:
        stages.append(
            (
                "build_dashboards_all",
                [py, "scripts/build_dashboard.py", "--sport", "all", "--days-ahead", str(args.days_ahead)],
                True,
            )
        )

    summary: list[dict[str, Any]] = []
    failed_critical = False
    for name, cmd, critical in stages:
        res = _run_stage(name, cmd, critical=critical)
        summary.append(res)
        if res["status"] == "failed_critical":
            failed_critical = True
            break

    print("\n=== RESUMEN PIPELINE DIARIO NBA (JSON) ===")
    print(json.dumps({"ok": not failed_critical, "stages": summary}, ensure_ascii=False, indent=2))
    sys.exit(1 if failed_critical else 0)


if __name__ == "__main__":
    main()
