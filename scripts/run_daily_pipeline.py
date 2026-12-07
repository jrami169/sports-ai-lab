"""Orquestador diario unificado (Pilar 7) — invocado por n8n, GitHub Actions o consola.

Ejecuta en orden estricto las 5 etapas del pipeline diario ($0):
1. Auditoría día siguiente (marcadores ESPN + liquidación de predicciones selladas + purga TTL)
2. Ingesta de próximos partidos (ESPN Public API)
3. Pronósticos sellados con Ensemble Híbrido (solo Escalón A ML/Estadística)
4. Enriquecimiento contextual + RAG solo para los partidos de HOY (Escalones A/B/C)
5. Generación determinista del Dashboard HTML interactivo

Si la etapa 4 (LLM/contexto) falla por red o cuota, el pipeline degrada con control
y reconstruye igual el Dashboard HTML con las probabilidades ML vigentes (Pilar 2).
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
    print(f"\n>>> [ETAPA: {name}] {' '.join(cmd)}", flush=True)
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
        print(f"!!! Etapa crítica '{name}' falló con código {proc.returncode}.", flush=True)
    elif not ok:
        print(
            f"WARN: Etapa no crítica '{name}' falló ({proc.returncode}); continuando con degradación controlada.",
            flush=True,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta el flujo diario completo de Sports AI Lab.")
    parser.add_argument("--days-ahead", type=int, default=7, help="Horizonte de calendario/predicciones (default: 7).")
    parser.add_argument(
        "--context-days-ahead",
        type=int,
        default=0,
        help="Horizonte para contexto LLM/RAG (default: 0 = solo hoy para cuidar cuotas y frescura).",
    )
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--skip-fixtures", action="store_true")
    parser.add_argument("--skip-odds", action="store_true")
    parser.add_argument("--skip-predict", action="store_true")
    parser.add_argument("--skip-context", action="store_true")
    parser.add_argument("--skip-dashboard", action="store_true")
    parser.add_argument("--no-llm", action="store_true", help="Pasa --no-llm a la etapa de contexto.")
    args = parser.parse_args()

    py = sys.executable
    stages: list[tuple[str, list[str], bool]] = []

    if not args.skip_audit:
        stages.append(("audit_daily", [py, "scripts/audit_daily.py"], True))
    if not args.skip_fixtures:
        stages.append(
            (
                "ingest_fixtures",
                [py, "scripts/ingest_football.py", "--sources", "fixtures", "--days-ahead", str(args.days_ahead)],
                True,
            )
        )
    if not args.skip_odds:
        stages.append(
            (
                "ingest_odds",
                [py, "scripts/ingest_football_odds.py", "--days-ahead", str(args.days_ahead), "--the-odds-days-ahead", str(args.context_days_ahead)],
                True,
            )
        )
    if not args.skip_predict:
        pred_cmd = [py, "scripts/predict_football.py", "--days-ahead", str(args.days_ahead)]
        if not args.skip_fixtures:
            pred_cmd.append("--skip-fixtures")
        stages.append(("predict_football", pred_cmd, True))
    if not args.skip_context:
        ctx_cmd = [
            py,
            "scripts/enrich_football_context.py",
            "--days-ahead",
            str(args.days_ahead),
            "--llm-days-ahead",
            str(args.context_days_ahead),
        ]
        if args.no_llm:
            ctx_cmd.append("--no-llm")
        stages.append(("enrich_context", ctx_cmd, False))
    if not args.skip_predict:
        stages.append(
            (
                "generate_picks",
                [py, "scripts/generate_picks.py", "--days-ahead", str(args.days_ahead), "--prune-overlaps"],
                True,
            )
        )
        if not args.skip_context:
            ana_cmd = [
                py,
                "scripts/generate_pick_analyses.py",
                "--days-ahead",
                str(args.context_days_ahead),
            ]
            if args.no_llm:
                ana_cmd.append("--no-llm")
            stages.append(("pick_analyses", ana_cmd, False))
    if not args.skip_dashboard:
        stages.append(
            (
                "build_dashboard",
                [py, "scripts/build_dashboard.py", "--sport", "all", "--days-ahead", str(args.days_ahead), "--snapshot"],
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

    print("\n=== RESUMEN PIPELINE DIARIO (JSON) ===")
    print(json.dumps({"ok": not failed_critical, "stages": summary}, ensure_ascii=False, indent=2))
    sys.exit(1 if failed_critical else 0)


if __name__ == "__main__":
    main()
