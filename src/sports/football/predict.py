"""Motor de producción del Ensemble Híbrido (Fútbol MVP — 4 Ligas × 5 Mercados).

Entrena sobre el historial completo finalizado (ventana expansiva desde 2015-16) y genera
predicciones coherentes para los partidos `scheduled` próximos, sellándolas en la tabla
`predictions` de SQLite con timestamp UTC anterior al inicio del evento (RF-06).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import penaltyblog as pb
from scipy.special import expit, logit
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from src.core.db import ModelRun, Prediction, Sport
from src.core.evals import clip_probs, derive_dnb_from_1x2
from src.core.evals.score_matrix import calibrate_score_matrix_ipf, top_scores_from_matrix
from src.sports.football.features import build_feature_matrix, load_football_matches
from src.sports.football.models import (
    STAT_MODEL_CLASSES,
    _fallback_poisson_pred,
    _grid_to_single_pred,
    _stack_single_preds,
    predict_ml_suite,
)

# Pesos óptimos validados:
# - 1X2: validado en Hito 1.2 y confirmado en walk-forward 2025-26..2026-27 + Pinnacle.
# - BTTS: re-optimizado en Meta-Val 2024-25 (N=1446) y verificado OOS en 2025-26..2026-27 (N=1981)
#   + ventana en vivo Pinnacle/Bet365: reemplaza `stat_dixon_coles` crudo (-3.4 pp sesgo hacia No)
#   por versión calibrada vía Platt (`STAT_DC_BTTS_PLATT`) e incorpora `lightgbm` con recencia
#   (`half_life_days=730`), `catboost_global` y `xgboost_global` combinados en espacio logit.
# - Goles (over_under, total_goals, home_goals, away_goals): re-optimizados en 2023-24..2024-25 (N=2892)
#   y verificados out-of-sample en 2025-26..2026-27 (N=1944) + cuotas fair Pinnacle/Bet365 (N=45),
#   reduciendo el sobre-peso estadístico de 41-52% a 16-31%.
STAT_DC_BTTS_PLATT: tuple[float, float] = (0.6137, 0.1742)

PRODUCTION_ENSEMBLE_WEIGHTS: dict[str, dict[str, float]] = {
    "1x2": {
        "stat_bivariate_poisson": 0.047,
        "lightgbm_global": 0.095,
        "catboost_global": 0.323,
        "xgboost_global": 0.157,
        "catboost_blend": 0.378,
    },
    "btts": {
        "stat_dixon_coles_cal": 0.500,
        "lightgbm_recent_btts": 0.250,
        "catboost_global": 0.130,
        "xgboost_global": 0.120,
    },
    "over_under": {
        "stat_bivariate_poisson": 0.162,
        "stat_dixon_coles": 0.153,
        "lightgbm_global": 0.209,
        "lightgbm_blend": 0.082,
        "xgboost_global": 0.216,
        "catboost_global": 0.178,
    },
    "total_goals": {
        "stat_bivariate_poisson": 0.177,
        "stat_dixon_coles": 0.107,
        "lightgbm_global": 0.187,
        "lightgbm_blend": 0.058,
        "xgboost_global": 0.195,
        "catboost_global": 0.276,
    },
    "home_goals": {
        "stat_bivariate_poisson": 0.127,
        "stat_dixon_coles": 0.076,
        "lightgbm_global": 0.105,
        "lightgbm_blend": 0.147,
        "xgboost_global": 0.088,
        "catboost_global": 0.274,
        "catboost_blend": 0.183,
    },
    "away_goals": {
        "stat_bivariate_poisson": 0.119,
        "stat_dixon_coles": 0.046,
        "lightgbm_global": 0.397,
        "catboost_global": 0.108,
        "catboost_blend": 0.330,
    },
}


def _fit_predict_stat_production(
    finished_meta: pd.DataFrame,
    upcoming_meta: pd.DataFrame,
    model_key: str,
    xi: float = 0.0010,
    max_history_days: int = 1460,
    min_team_matches: int = 24,
    recent_window_days: int = 730,
) -> dict[str, np.ndarray]:
    """Ajusta un modelo estadístico por liga sobre los últimos 4 años (xi=0.0010, validado OOS).

    Aplica shrinkage lineal hacia un prior de liga (últimos 120 partidos) cuando alguno de
    los equipos tiene menos de `min_team_matches` en los últimos 2 años (`recent_window_days`),
    evitando extremos MLE de penaltyblog en recién ascendidos o clubes que regresan tras años fuera.
    """
    cls = STAT_MODEL_CLASSES[model_key]
    ref_date = pd.Timestamp(datetime.now(timezone.utc).date())
    min_hist = ref_date - pd.Timedelta(days=max_history_days)
    min_recent = ref_date - pd.Timedelta(days=recent_window_days)
    preds_by_idx: dict[int, dict[str, Any]] = {}

    for league_name, lg_up in upcoming_meta.groupby("league"):
        hist = finished_meta[
            (finished_meta["league"] == league_name) & (finished_meta["event_date"] >= min_hist)
        ].sort_values("event_date")
        recent_lg = hist.tail(120)
        avg_h = float(recent_lg["home_score"].mean()) if len(recent_lg) else 1.5
        avg_a = float(recent_lg["away_score"].mean()) if len(recent_lg) else 1.2
        known = set(pd.concat([hist["home_team"], hist["away_team"]]).unique())
        hist_recent = hist[hist["event_date"] >= min_recent]
        recent_team_counts = (
            pd.concat([hist_recent["home_team"], hist_recent["away_team"]]).value_counts().to_dict()
        )

        fitted = None
        try:
            w = pb.models.dixon_coles_weights(hist["event_date"], xi=xi, base_date=ref_date)
            m = cls(
                hist["home_score"].values,
                hist["away_score"].values,
                hist["home_team"].values,
                hist["away_team"].values,
                weights=w,
            )
            m.fit()
            fitted = m
        except Exception:
            fitted = None

        for idx, row in lg_up.iterrows():
            ht, at = str(row["home_team"]), str(row["away_team"])
            nh, na = int(recent_team_counts.get(ht, 0)), int(recent_team_counts.get(at, 0))
            if fitted is not None and ht in known and at in known:
                try:
                    raw_pred = _grid_to_single_pred(fitted.predict(ht, at))
                    alpha = 1.0 if min_team_matches <= 0 else min(1.0, min(nh, na) / float(min_team_matches))
                    if alpha < 1.0:
                        # Prior asimétrico suave si solo uno de los clubes es recién ascendido/historial corto
                        h_short = nh < min_team_matches
                        a_short = na < min_team_matches
                        if h_short and not a_short:
                            prior_h, prior_a = avg_h * 0.90, avg_a * 1.10
                        elif a_short and not h_short:
                            prior_h, prior_a = avg_h * 1.10, avg_a * 0.90
                        else:
                            prior_h, prior_a = avg_h, avg_a
                        prior_pred = _fallback_poisson_pred(prior_h, prior_a)
                        preds_by_idx[idx] = {
                            k: alpha * raw_pred[k] + (1.0 - alpha) * prior_pred[k]
                            for k in raw_pred
                        }
                    else:
                        preds_by_idx[idx] = raw_pred
                    continue
                except Exception:
                    pass
            mu_h = avg_h * (0.85 if ht not in known else 1.10 if at not in known else 1.0)
            mu_a = avg_a * (0.85 if at not in known else 1.10 if ht not in known else 1.0)
            preds_by_idx[idx] = _fallback_poisson_pred(mu_h, mu_a)

    return _stack_single_preds([preds_by_idx[i] for i in upcoming_meta.index])


def calibrate_btts_platt(
    probs: np.ndarray,
    platt: tuple[float, float] = STAT_DC_BTTS_PLATT,
) -> np.ndarray:
    """Calibra probabilidades BTTS en espacio logit para corregir sobreconfianza y sesgo MLE."""
    slope, intercept = platt
    z = logit(clip_probs(np.asarray(probs, dtype=float)))
    return clip_probs(expit(slope * z + intercept))


def _combine_with_weights(
    member_preds: dict[str, dict[str, np.ndarray]],
    weight_map: dict[str, float],
    key: str,
    *,
    logit_pool: bool = False,
) -> np.ndarray:
    total_w = sum(weight_map.values())
    if logit_pool:
        acc_z = sum((w / total_w) * logit(clip_probs(member_preds[m][key])) for m, w in weight_map.items())
        return clip_probs(expit(acc_z))
    acc = sum((w / total_w) * member_preds[m][key] for m, w in weight_map.items())
    if key.startswith("p_"):
        return clip_probs(acc)
    return acc


def generate_upcoming_predictions(
    session: Session,
    days_ahead: int = 7,
    model_version: str = "ensemble_hybrid_v1",
) -> tuple[pd.DataFrame, int]:
    """Entrena el Ensemble Híbrido y sella en SQLite las predicciones de los próximos `days_ahead` días."""
    engine = session.get_bind()
    raw_df = load_football_matches(engine=engine, include_scheduled=True)
    meta_df, feat_df = build_feature_matrix(raw_df, use_proxy_xg=True)

    now_utc = datetime.now(timezone.utc)
    today = pd.Timestamp(now_utc.date())
    max_day = today + pd.Timedelta(days=days_ahead)

    finished_mask = (
        meta_df["home_score"].notna()
        & meta_df["away_score"].notna()
        & (meta_df["season"] >= "2015-16")
    )
    if "event_datetime_utc" in meta_df.columns:
        ko_series = pd.to_datetime(meta_df["event_datetime_utc"], utc=True, errors="coerce")
        pre_kickoff_mask = ko_series.isna() | (ko_series > now_utc)
    else:
        pre_kickoff_mask = pd.Series(True, index=meta_df.index)

    upcoming_mask = (
        (meta_df["status"] == "scheduled")
        & (meta_df["event_date"] >= today)
        & (meta_df["event_date"] <= max_day)
        & pre_kickoff_mask
    )

    upcoming_meta = meta_df.loc[upcoming_mask].sort_values(["event_date", "league", "home_team"])
    if upcoming_meta.empty:
        return pd.DataFrame(), 0

    # Alinear máscara al orden de upcoming_meta
    upcoming_idx = upcoming_meta.index
    up_mask_ordered = pd.Series(False, index=meta_df.index)
    up_mask_ordered.loc[upcoming_idx] = True
    pos_in_mask = {idx: pos for pos, idx in enumerate(meta_df.loc[up_mask_ordered].index)}
    reorder = [pos_in_mask[idx] for idx in upcoming_idx]

    def _align(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: v[reorder] for k, v in d.items()}

    # 1. Bloque A: Modelos estadísticos por liga
    finished_all = meta_df[meta_df["home_score"].notna() & meta_df["away_score"].notna()]
    if finished_all.empty:
        raise RuntimeError("No hay partidos finalizados históricos para entrenar los modelos de producción.")
    member_preds: dict[str, dict[str, np.ndarray]] = {
        "stat_bivariate_poisson": _fit_predict_stat_production(finished_all, upcoming_meta, "bivariate_poisson"),
        "stat_dixon_coles": _fit_predict_stat_production(finished_all, upcoming_meta, "dixon_coles"),
    }
    member_preds["stat_dixon_coles_cal"] = {
        "p_btts": calibrate_btts_platt(member_preds["stat_dixon_coles"]["p_btts"]),
    }

    # 2. Bloque B: Entrenar SOLO los pares (algo, scope, mercado) con peso > 0 y reutilizar global en blend
    raw_global_cache: dict[str, dict[str, np.ndarray]] = {}
    ml_jobs: tuple[tuple[str, str, str, set[str], float | None], ...] = (
        ("lightgbm_global", "lightgbm", "global", {"1x2", "over_under", "total_goals", "home_goals", "away_goals"}, None),
        ("lightgbm_blend", "lightgbm", "blend", {"over_under", "total_goals", "home_goals"}, None),
        ("lightgbm_recent_btts", "lightgbm", "global", {"btts"}, 730.0),
        ("catboost_global", "catboost", "global", {"1x2", "btts", "over_under", "total_goals", "home_goals", "away_goals"}, None),
        ("catboost_blend", "catboost", "blend", {"1x2", "home_goals", "away_goals"}, None),
        ("xgboost_global", "xgboost", "global", {"1x2", "btts", "over_under", "total_goals", "home_goals"}, None),
    )
    for key, algo, scope, m_filter, hl_days in ml_jobs:
        raw_p = predict_ml_suite(
            meta_df,
            feat_df,
            finished_mask,
            up_mask_ordered,
            algo=algo,
            scope=scope,
            half_life_days=hl_days,
            markets_filter=m_filter,
            precomputed_global=raw_global_cache.get(algo) if scope == "blend" else None,
        )
        if key == f"{algo}_global":
            raw_global_cache[algo] = raw_p
        member_preds[key] = _align(raw_p)

    # 3. Bloque C: Combinación Ensemble Híbrido con coherencia y monotonía entre líneas
    p_1x2 = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["1x2"], "p_1x2")
    p_dnb_h = derive_dnb_from_1x2(p_1x2)
    p_btts = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["btts"], "p_btts", logit_pool=True)
    p_o15 = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["over_under"], "p_over_15")
    p_o25 = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["over_under"], "p_over_25")
    p_o35 = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["over_under"], "p_over_35")
    p_o15 = clip_probs(np.maximum(p_o15, p_o25))
    p_o35 = clip_probs(np.minimum(p_o35, p_o25))

    exp_tg_raw = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["total_goals"], "exp_total_goals")
    exp_hg_raw = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["home_goals"], "exp_home_goals")
    exp_ag_raw = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["away_goals"], "exp_away_goals")
    # Reconciliación suave entre E[Tot] y E[H] + E[A]
    sum_ha = np.maximum(exp_hg_raw + exp_ag_raw, 1e-6)
    exp_tg = np.maximum(0.5 * exp_tg_raw + 0.5 * sum_ha, 0.2)
    scale = exp_tg / sum_ha
    exp_hg = exp_hg_raw * scale
    exp_ag = exp_ag_raw * scale

    p_h_o05 = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["home_goals"], "p_home_over_05")
    p_h_o15 = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["home_goals"], "p_home_over_15")
    p_h_o25 = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["home_goals"], "p_home_over_25")
    p_h_o05 = clip_probs(np.maximum(p_h_o05, p_h_o15))
    p_h_o25 = clip_probs(np.minimum(p_h_o25, p_h_o15))

    p_a_o05 = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["away_goals"], "p_away_over_05")
    p_a_o15 = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["away_goals"], "p_away_over_15")
    p_a_o25 = _combine_with_weights(member_preds, PRODUCTION_ENSEMBLE_WEIGHTS["away_goals"], "p_away_over_25")
    p_a_o05 = clip_probs(np.maximum(p_a_o05, p_a_o15))
    p_a_o25 = clip_probs(np.minimum(p_a_o25, p_a_o15))

    # 4. Sellar predicciones en SQLite (reutilizando ModelRun de producción vigente para consolidar auditoría de temporada)
    sport = session.scalar(select(Sport).where(Sport.code == "football"))
    if sport is None:
        raise RuntimeError("Sport 'football' no encontrado en SQLite.")
    win_desc = f"expanding_2015-16..{finished_all['event_date'].max().date()}"
    run = session.scalar(
        select(ModelRun)
        .where(
            ModelRun.sport_id == sport.id,
            ModelRun.model_name == "ensemble_hybrid_prod",
            ModelRun.model_version == model_version,
            ModelRun.run_type == "production",
        )
        .order_by(ModelRun.id.desc())
    )
    if run is None:
        run = ModelRun(
            sport_id=sport.id,
            model_name="ensemble_hybrid_prod",
            model_version=model_version,
            run_type="production",
            train_window_desc=win_desc,
            params_json={"weights": PRODUCTION_ENSEMBLE_WEIGHTS, "btts_dc_platt": STAT_DC_BTTS_PLATT, "days_ahead": days_ahead},
        )
        session.add(run)
        session.flush()
    else:
        run.train_window_desc = win_desc
        run.params_json = {"weights": PRODUCTION_ENSEMBLE_WEIGHTS, "btts_dc_platt": STAT_DC_BTTS_PLATT, "days_ahead": days_ahead}

    seal_now = datetime.now(timezone.utc)
    pred_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for i, (_, row) in enumerate(upcoming_meta.iterrows()):
        ev_id = int(row["event_id"])
        h_r = round(float(p_1x2[i, 0]), 4)
        d_r = round(float(p_1x2[i, 1]), 4)
        a_r = round(max(1.0 - h_r - d_r, 0.0001), 4)
        sm_arr = calibrate_score_matrix_ipf(
            exp_home=float(exp_hg[i]),
            exp_away=float(exp_ag[i]),
            p_1x2=(h_r, d_r, a_r),
            p_btts=float(p_btts[i]),
            p_over_15=float(p_o15[i]),
            p_over_25=float(p_o25[i]),
            p_over_35=float(p_o35[i]),
        )
        markets_payload = {
            "1x2": {
                "home": h_r,
                "draw": d_r,
                "away": a_r,
            },
            "double_chance": {
                "1x": round(min(h_r + d_r, 0.9999), 4),
                "12": round(min(h_r + a_r, 0.9999), 4),
                "2x": round(min(d_r + a_r, 0.9999), 4),
            },
            "dnb": {
                "home": round(float(p_dnb_h[i]), 4),
                "away": round(float(1.0 - p_dnb_h[i]), 4),
            },
            "btts": {
                "yes": round(float(p_btts[i]), 4),
                "no": round(float(1.0 - p_btts[i]), 4),
            },
            "total_goals": {
                "expected": round(float(exp_tg[i]), 3),
                "over_15": round(float(p_o15[i]), 4),
                "over_25": round(float(p_o25[i]), 4),
                "over_35": round(float(p_o35[i]), 4),
            },
            "home_goals": {
                "expected": round(float(exp_hg[i]), 3),
                "over_05": round(float(p_h_o05[i]), 4),
                "over_15": round(float(p_h_o15[i]), 4),
                "over_25": round(float(p_h_o25[i]), 4),
            },
            "away_goals": {
                "expected": round(float(exp_ag[i]), 3),
                "over_05": round(float(p_a_o05[i]), 4),
                "over_15": round(float(p_a_o15[i]), 4),
                "over_25": round(float(p_a_o25[i]), 4),
            },
            "score_matrix": {
                "max_goals": int(sm_arr.shape[0] - 1),
                "matrix": [[round(float(x), 5) for x in r_row] for r_row in sm_arr],
                "top_scores": top_scores_from_matrix(sm_arr, top_k=5),
            },
        }
        for m_name, payload in markets_payload.items():
            pred_rows.append(
                {
                    "event_id": ev_id,
                    "model_run_id": run.id,
                    "market": m_name,
                    "prediction_json": payload,
                    "created_at_utc": seal_now,
                }
            )

        summary_rows.append(
            {
                "event_id": ev_id,
                "date": str(row["event_date"])[:10],
                "league": row["league"],
                "home": row["home_team"],
                "away": row["away_team"],
                "P(1)%": round(100.0 * p_1x2[i, 0], 1),
                "P(X)%": round(100.0 * p_1x2[i, 1], 1),
                "P(2)%": round(100.0 * p_1x2[i, 2], 1),
                "DNB_1%": round(100.0 * p_dnb_h[i], 1),
                "BTTS%": round(100.0 * p_btts[i], 1),
                "O2.5%": round(100.0 * p_o25[i], 1),
                "E[Tot]": round(float(exp_tg[i]), 2),
                "E[H-A]": f"{exp_hg[i]:.2f}-{exp_ag[i]:.2f}",
            }
        )

    stmt = sqlite_insert(Prediction).values(pred_rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=["event_id", "model_run_id", "market"],
        set_={
            "prediction_json": stmt.excluded.prediction_json,
            "created_at_utc": stmt.excluded.created_at_utc,
        },
    )
    session.execute(stmt)
    session.commit()

    return pd.DataFrame(summary_rows), run.id
