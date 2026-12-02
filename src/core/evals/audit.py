"""Motor de auditoría diaria (liquidación de predicciones selladas y retención TTL) — Pilar 3.

Regla de arquitectura:
- src/core/ nunca importa lógica específica de un deporte.
- Solo califica predicciones selladas ANTES del partido (Zero Data Leakage).
- Purga señales contextuales vencidas antiguas conservando `predictions` y `eval_metrics`
  de forma permanente para auditoría histórica.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from src.core.db.models import ContextSignal, EvalMetric, Event, ModelRun, Prediction, Sport
from src.core.evals.metrics import evaluate_all_football_markets


def _is_sealed_before_event(pred: Prediction, event: Event) -> bool:
    """Verifica que la predicción fue creada antes del inicio del evento."""
    created = pred.created_at_utc
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    if event.event_datetime_utc is not None:
        kickoff = event.event_datetime_utc
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        return created <= kickoff
    return created.date() <= event.event_date


def _score_event_bundle(bundle: list[tuple[Event, dict[str, dict[str, Any]]]]) -> dict[str, dict[str, float]]:
    """Convierte un lote de eventos terminados + predicciones selladas a métricas evaluadas."""
    if not bundle:
        return {}
    y_home = np.array([int(ev.home_score) for ev, _ in bundle], dtype=int)
    y_away = np.array([int(ev.away_score) for ev, _ in bundle], dtype=int)

    preds: dict[str, Any] = {}

    if all("1x2" in m for _, m in bundle):
        preds["p_1x2"] = np.array(
            [[m["1x2"]["home"], m["1x2"]["draw"], m["1x2"]["away"]] for _, m in bundle],
            dtype=float,
        )
    if all("dnb" in m for _, m in bundle):
        preds["p_dnb_h"] = np.array([m["dnb"]["home"] for _, m in bundle], dtype=float)
    if all("btts" in m for _, m in bundle):
        preds["p_btts"] = np.array([m["btts"]["yes"] for _, m in bundle], dtype=float)
    if all("total_goals" in m for _, m in bundle):
        preds["exp_total_goals"] = np.array([m["total_goals"]["expected"] for _, m in bundle], dtype=float)
        for key, dst in (("over_15", "p_over_15"), ("over_25", "p_over_25"), ("over_35", "p_over_35")):
            if all(key in m["total_goals"] for _, m in bundle):
                preds[dst] = np.array([m["total_goals"][key] for _, m in bundle], dtype=float)
    if all("home_goals" in m for _, m in bundle):
        preds["exp_home_goals"] = np.array([m["home_goals"]["expected"] for _, m in bundle], dtype=float)
        for key, dst in (("over_05", "p_home_over_05"), ("over_15", "p_home_over_15"), ("over_25", "p_home_over_25")):
            if all(key in m["home_goals"] for _, m in bundle):
                preds[dst] = np.array([m["home_goals"][key] for _, m in bundle], dtype=float)
    if all("away_goals" in m for _, m in bundle):
        preds["exp_away_goals"] = np.array([m["away_goals"]["expected"] for _, m in bundle], dtype=float)
        for key, dst in (("over_05", "p_away_over_05"), ("over_15", "p_away_over_15"), ("over_25", "p_away_over_25")):
            if all(key in m["away_goals"] for _, m in bundle):
                preds[dst] = np.array([m["away_goals"][key] for _, m in bundle], dtype=float)

    return evaluate_all_football_markets(y_home, y_away, preds)


def audit_sealed_production_predictions(
    session: Session,
    *,
    sport_code: str = "football",
) -> dict[str, Any]:
    """Califica todas las corridas de producción que ya tienen partidos finalizados en SQLite."""
    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return {"runs_audited": 0, "settled_events": 0, "metrics_written": 0}

    prod_runs = list(
        session.scalars(
            select(ModelRun)
            .where(ModelRun.sport_id == sport.id, ModelRun.run_type == "production")
            .order_by(ModelRun.id)
        )
    )

    runs_audited = 0
    total_settled_events = 0
    metrics_written = 0
    run_summaries: list[dict[str, Any]] = []

    for run in prod_runs:
        rows = session.execute(
            select(Prediction, Event)
            .join(Event, Event.id == Prediction.event_id)
            .where(
                Prediction.model_run_id == run.id,
                Event.status == "finished",
                Event.home_score.is_not(None),
                Event.away_score.is_not(None),
            )
        ).all()

        by_event: dict[int, tuple[Event, dict[str, dict[str, Any]]]] = {}
        rejected_leakage = 0
        for pred, ev in rows:
            if not _is_sealed_before_event(pred, ev):
                rejected_leakage += 1
                continue
            if ev.id not in by_event:
                by_event[ev.id] = (ev, {})
            by_event[ev.id][1][pred.market] = dict(pred.prediction_json)

        bundle = list(by_event.values())
        if not bundle:
            run_summaries.append(
                {
                    "model_run_id": run.id,
                    "model_name": run.model_name,
                    "settled_events": 0,
                    "rejected_leakage": rejected_leakage,
                }
            )
            continue

        # Reemplazar métricas previas de este model_run_id para mantener idempotencia
        session.execute(delete(EvalMetric).where(EvalMetric.model_run_id == run.id))
        session.flush()

        # Global + por liga
        groups: dict[int | None, list[tuple[Event, dict[str, dict[str, Any]]]]] = {None: bundle}
        for item in bundle:
            lg_id = item[0].league_id
            groups.setdefault(lg_id, []).append(item)

        run_metric_count = 0
        global_metrics: dict[str, dict[str, float]] = {}
        for lg_id, sub_bundle in groups.items():
            metrics_map = _score_event_bundle(sub_bundle)
            if lg_id is None:
                global_metrics = metrics_map
            for market, mdict in metrics_map.items():
                n_samples = int(mdict.get("n", 0))
                for m_name, m_val in mdict.items():
                    if m_name == "n" or np.isnan(m_val):
                        continue
                    session.add(
                        EvalMetric(
                            model_run_id=run.id,
                            league_id=lg_id,
                            market=market,
                            metric_name=m_name,
                            metric_value=float(m_val),
                            n_samples=n_samples,
                        )
                    )
                    run_metric_count += 1

        runs_audited += 1
        total_settled_events += len(bundle)
        metrics_written += run_metric_count
        run_summaries.append(
            {
                "model_run_id": run.id,
                "model_name": run.model_name,
                "settled_events": len(bundle),
                "rejected_leakage": rejected_leakage,
                "rps_1x2": round(global_metrics.get("1x2", {}).get("rps", float("nan")), 5),
                "acc_1x2": round(global_metrics.get("1x2", {}).get("accuracy", float("nan")), 4),
            }
        )

    session.commit()
    return {
        "runs_audited": runs_audited,
        "settled_events": total_settled_events,
        "metrics_written": metrics_written,
        "runs": run_summaries,
    }


def purge_expired_context_signals(
    session: Session,
    *,
    retention_days: int = 30,
    now_utc: datetime | None = None,
) -> int:
    """Elimina señales contextuales vencidas más antiguas que `retention_days` (sostenibilidad SQLite)."""
    ref = now_utc or datetime.now(timezone.utc)
    cutoff = ref - timedelta(days=retention_days)
    res = session.execute(
        delete(ContextSignal).where(
            ContextSignal.expires_at_utc.is_not(None),
            ContextSignal.expires_at_utc < cutoff,
        )
    )
    session.commit()
    return int(res.rowcount or 0)
