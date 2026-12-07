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
from src.core.evals.points_dist import evaluate_all_nba_markets


def _is_sealed_before_event(pred: Prediction, event: Event) -> bool:
    """Verifica que la predicción fue creada estrictamente antes del inicio del evento."""
    created = pred.created_at_utc
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    if event.event_datetime_utc is not None:
        kickoff = event.event_datetime_utc
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        return created < kickoff
    return created.date() < event.event_date


def _score_event_bundle(bundle: list[tuple[Event, dict[str, dict[str, Any]]]]) -> dict[str, dict[str, float]]:
    """Convierte un lote de eventos terminados + predicciones selladas a métricas evaluadas.

    Evalúa cada mercado por separado sobre los eventos donde dicho mercado fue sellado,
    para no descartar toda la métrica del lote si faltara un mercado en un partido.
    """
    if not bundle:
        return {}

    out: dict[str, dict[str, float]] = {}

    b_1x2 = [(ev, m) for ev, m in bundle if "1x2" in m]
    if b_1x2:
        yh = np.array([int(ev.home_score) for ev, _ in b_1x2], dtype=int)
        ya = np.array([int(ev.away_score) for ev, _ in b_1x2], dtype=int)
        res = evaluate_all_football_markets(
            yh,
            ya,
            {"p_1x2": np.array([[m["1x2"]["home"], m["1x2"]["draw"], m["1x2"]["away"]] for _, m in b_1x2], dtype=float)},
        )
        if "1x2" in res:
            out["1x2"] = res["1x2"]

    b_dc = [(ev, m) for ev, m in bundle if "double_chance" in m]
    if b_dc:
        from src.core.evals.metrics import binary_metrics

        yh = np.array([int(ev.home_score) for ev, _ in b_dc], dtype=int)
        ya = np.array([int(ev.away_score) for ev, _ in b_dc], dtype=int)
        dc_block: dict[str, float] = {"n": float(len(b_dc))}
        for key, y_bin in (
            ("1x", (yh >= ya).astype(int)),
            ("12", (yh != ya).astype(int)),
            ("2x", (ya >= yh).astype(int)),
        ):
            if all(key in m["double_chance"] for _, m in b_dc):
                bm = binary_metrics(
                    np.array([m["double_chance"][key] for _, m in b_dc], dtype=float),
                    y_bin,
                )
                dc_block[f"{key}_log_loss"] = bm["log_loss"]
                dc_block[f"{key}_brier"] = bm["brier"]
                dc_block[f"{key}_accuracy"] = bm["accuracy"]
        out["double_chance"] = dc_block

    b_dnb = [(ev, m) for ev, m in bundle if "dnb" in m]
    if b_dnb:
        yh = np.array([int(ev.home_score) for ev, _ in b_dnb], dtype=int)
        ya = np.array([int(ev.away_score) for ev, _ in b_dnb], dtype=int)
        res = evaluate_all_football_markets(
            yh,
            ya,
            {"p_dnb_h": np.array([m["dnb"]["home"] for _, m in b_dnb], dtype=float)},
        )
        if "dnb" in res:
            out["dnb"] = res["dnb"]

    b_btts = [(ev, m) for ev, m in bundle if "btts" in m]
    if b_btts:
        yh = np.array([int(ev.home_score) for ev, _ in b_btts], dtype=int)
        ya = np.array([int(ev.away_score) for ev, _ in b_btts], dtype=int)
        res = evaluate_all_football_markets(
            yh,
            ya,
            {"p_btts": np.array([m["btts"]["yes"] for _, m in b_btts], dtype=float)},
        )
        if "btts" in res:
            out["btts"] = res["btts"]

    for mkt_name, exp_dst, keys_map in (
        (
            "total_goals",
            "exp_total_goals",
            (("over_15", "p_over_15"), ("over_25", "p_over_25"), ("over_35", "p_over_35")),
        ),
        (
            "home_goals",
            "exp_home_goals",
            (("over_05", "p_home_over_05"), ("over_15", "p_home_over_15"), ("over_25", "p_home_over_25")),
        ),
        (
            "away_goals",
            "exp_away_goals",
            (("over_05", "p_away_over_05"), ("over_15", "p_away_over_15"), ("over_25", "p_away_over_25")),
        ),
    ):
        sub_b = [(ev, m) for ev, m in bundle if mkt_name in m and "expected" in m[mkt_name]]
        if sub_b:
            yh = np.array([int(ev.home_score) for ev, _ in sub_b], dtype=int)
            ya = np.array([int(ev.away_score) for ev, _ in sub_b], dtype=int)
            preds_sub: dict[str, Any] = {
                exp_dst: np.array([m[mkt_name]["expected"] for _, m in sub_b], dtype=float)
            }
            for src_k, dst_k in keys_map:
                if all(src_k in m[mkt_name] for _, m in sub_b):
                    preds_sub[dst_k] = np.array([m[mkt_name][src_k] for _, m in sub_b], dtype=float)
            res = evaluate_all_football_markets(yh, ya, preds_sub)
            if mkt_name in res:
                out[mkt_name] = res[mkt_name]

    return out


def _score_nba_event_bundle(
    bundle: list[tuple[Event, dict[str, dict[str, Any]]]],
) -> dict[str, dict[str, float]]:
    """Evalúa predicciones selladas de NBA contra los marcadores reales usando BivariatePointsDist."""
    if not bundle:
        return {}

    valid = [(ev, m) for ev, m in bundle if "points_dist" in m]
    if not valid:
        return {}

    yh = np.array([float(ev.home_score) for ev, _ in valid], dtype=float)
    ya = np.array([float(ev.away_score) for ev, _ in valid], dtype=float)
    mu_h = np.array([float(m["points_dist"]["mu_home"]) for _, m in valid], dtype=float)
    mu_a = np.array([float(m["points_dist"]["mu_away"]) for _, m in valid], dtype=float)
    sig_h = float(np.mean([float(m["points_dist"]["sigma_home"]) for _, m in valid]))
    sig_a = float(np.mean([float(m["points_dist"]["sigma_away"]) for _, m in valid]))
    rho = float(np.mean([float(m["points_dist"].get("rho", 0.25)) for _, m in valid]))

    p_win_list = [
        float(m["winner"]["home"])
        if "winner" in m and "home" in m["winner"]
        else float(m["points_dist"]["p_home_win"])
        for _, m in valid
    ]
    return evaluate_all_nba_markets(
        yh,
        ya,
        mu_h,
        mu_a,
        sigma_home=sig_h,
        sigma_away=sig_a,
        rho=rho,
        p_home_win=np.array(p_win_list, dtype=float),
    )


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
    distinct_settled_ids: set[int] = set()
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
            metrics_map = (
                _score_nba_event_bundle(sub_bundle)
                if sport_code == "nba"
                else _score_event_bundle(sub_bundle)
            )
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
        distinct_settled_ids.update(ev.id for ev, _ in bundle)
        metrics_written += run_metric_count
        summary_entry: dict[str, Any] = {
            "model_run_id": run.id,
            "model_name": run.model_name,
            "settled_events": len(bundle),
            "rejected_leakage": rejected_leakage,
        }
        if sport_code == "nba":
            summary_entry["winner_log_loss"] = round(
                global_metrics.get("winner", {}).get("log_loss", float("nan")), 5
            )
            summary_entry["winner_acc"] = round(
                global_metrics.get("winner", {}).get("accuracy", float("nan")), 4
            )
            summary_entry["spread_rmse"] = round(
                global_metrics.get("spread", {}).get("rmse", float("nan")), 3
            )
            summary_entry["total_rmse"] = round(
                global_metrics.get("total_points", {}).get("rmse", float("nan")), 3
            )
        else:
            summary_entry["rps_1x2"] = round(global_metrics.get("1x2", {}).get("rps", float("nan")), 5)
            summary_entry["acc_1x2"] = round(global_metrics.get("1x2", {}).get("accuracy", float("nan")), 4)
        run_summaries.append(summary_entry)

    session.commit()
    return {
        "runs_audited": runs_audited,
        "settled_events": len(distinct_settled_ids),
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
