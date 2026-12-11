"""Predictor diario de producción para NBA (Hito 2.3 — Optuna TPE v2).

Entrena únicamente los pares (familia, mercado) con peso > 0 usando los
hiperparámetros Optuna TPE validados en el Holdout intocable (2025-26..2026-27),
reconcilia proyecciones con pesos calibrados y sella en SQLite las
predicciones pre-partido junto con la distribución bivariada ``points_dist``.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from src.core.db.models import ModelRun, Prediction, Sport
from src.core.evals.points_dist import BivariatePointsDist
from src.sports.nba.features import build_nba_feature_matrix, load_nba_matches
from src.sports.nba.models import (
    blend_nba_market_predictions,
    extract_nba_targets,
    fit_predict_tuned_nba_model,
)
from src.sports.nba.player_impact import (
    load_nba_player_appearances,
    load_nba_prematch_injury_probs,
)

logger = logging.getLogger(__name__)

# Pesos por mercado calibrados en Meta-Val (2024-25) y verificados en Holdout Intocable (2025-26..2026-27)
# Ver scripts/tune_nba_models.py -> output/tuning/nba_tuning_results.json
NBA_PRODUCTION_MARKET_WEIGHTS: dict[str, dict[str, float]] = {
    "winner": {
        "linear": 0.618434,
        "catboost": 0.222343,
        "lightgbm": 0.105442,
        "xgboost": 0.053781,
    },
    "spread": {
        "linear": 0.737704,
        "lightgbm": 0.172315,
        "xgboost": 0.089981,
    },
    "total_points": {
        "linear": 0.802845,
        "lightgbm": 0.197155,
    },
    "home_points": {
        "linear": 0.757633,
        "xgboost": 0.242367,
    },
    "away_points": {
        "linear": 0.520301,
        "lightgbm": 0.273883,
        "xgboost": 0.205816,
    },
}

NBA_RECONCILE_MARGIN_WEIGHT: float = 0.3130
NBA_RECONCILE_TOTAL_WEIGHT: float = 0.9971
NBA_ALPHA_WIN_BLEND: float = 0.5000

# Covarianza residual OOS verificada sobre Holdout 2025-26..2026-27 (n=1,671) con Bloque 3 (Jugadores + Bajas):
NBA_DEFAULT_SIGMA_HOME: float = 11.9479
NBA_DEFAULT_SIGMA_AWAY: float = 11.6587
NBA_DEFAULT_RHO: float = 0.2656
NBA_DEFAULT_SIGMA_MARGIN: float = math.sqrt(
    NBA_DEFAULT_SIGMA_HOME**2
    + NBA_DEFAULT_SIGMA_AWAY**2
    - 2.0 * NBA_DEFAULT_RHO * NBA_DEFAULT_SIGMA_HOME * NBA_DEFAULT_SIGMA_AWAY
)


def _active_markets_by_family(
    weights_by_market: dict[str, dict[str, float]],
) -> dict[str, set[str]]:
    by_fam: dict[str, set[str]] = {}
    for market, wmap in weights_by_market.items():
        for fam, w in wmap.items():
            if float(w) > 0.0:
                by_fam.setdefault(fam, set()).add(market)
    return by_fam


def predict_upcoming_nba_matches(
    session: Session,
    days_ahead: int = 7,
    model_version: str = "ensemble_nba_v3_players",
) -> tuple[pd.DataFrame, int]:
    """Entrena el Ensemble NBA v3 (Equipo + Impacto Jugadores/Lesiones) y sella predicciones en SQLite."""
    engine = session.get_bind()
    raw_df = load_nba_matches(engine=engine, include_scheduled=True)
    if raw_df.empty:
        return pd.DataFrame(), 0

    player_apps_df = load_nba_player_appearances(engine)
    sched_ids = raw_df.loc[raw_df["status"] == "scheduled", "event_id"].astype(int).tolist()
    live_inj_probs = (
        load_nba_prematch_injury_probs(engine, event_ids=sched_ids)
        if sched_ids and not player_apps_df.empty
        else None
    )
    meta_df, feat_df = build_nba_feature_matrix(
        raw_df,
        player_appearances_df=player_apps_df,
        live_injuries_by_event=live_inj_probs,
    )

    now_utc = datetime.now(timezone.utc)
    today_date = now_utc.date()
    # Permitir today - 1 día para juegos NBA nocturnos (event_date US/COT vs UTC madrugada siguiente);
    # pre_kickoff_mask garantiza corte estricto por event_datetime_utc > now_utc.
    min_day = pd.Timestamp(today_date - timedelta(days=1))
    max_day = pd.Timestamp(today_date + timedelta(days=days_ahead))

    has_scores = meta_df["home_score"].notna() & meta_df["away_score"].notna()
    post_warmup = has_scores & (meta_df["season"] >= "2016-17")
    finished_mask = post_warmup if int(post_warmup.sum()) >= 200 else has_scores

    if "event_datetime_utc" in meta_df.columns:
        ko_series = pd.to_datetime(meta_df["event_datetime_utc"], utc=True, errors="coerce")
        pre_kickoff_mask = ko_series.isna() | (ko_series > now_utc)
    else:
        pre_kickoff_mask = pd.Series(True, index=meta_df.index)

    upcoming_mask = (
        (meta_df["status"] == "scheduled")
        & (meta_df["event_date"] >= min_day)
        & (meta_df["event_date"] <= max_day)
        & pre_kickoff_mask
    )

    upcoming_meta = meta_df.loc[upcoming_mask].sort_values(
        ["event_date", "home_team", "away_team"]
    )
    if upcoming_meta.empty:
        return pd.DataFrame(), 0

    finished_meta = meta_df.loc[finished_mask].reset_index(drop=True)
    if finished_meta.empty:
        raise RuntimeError("No hay partidos NBA finalizados para entrenar el predictor de producción.")

    X_train = feat_df.loc[finished_mask].reset_index(drop=True)
    y_train = extract_nba_targets(finished_meta)
    X_test = feat_df.loc[upcoming_meta.index].reset_index(drop=True)

    # Entrenar exclusivamente los (familia, mercado) con peso activo > 0
    member_preds: dict[str, dict[str, np.ndarray]] = {}
    for fam, markets in _active_markets_by_family(NBA_PRODUCTION_MARKET_WEIGHTS).items():
        member_preds[fam] = fit_predict_tuned_nba_model(
            family=fam,
            event_dates_train=finished_meta["event_date"],
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            markets=markets,
        )

    blended = blend_nba_market_predictions(
        member_preds,
        weights_by_market=NBA_PRODUCTION_MARKET_WEIGHTS,
        margin_weight=NBA_RECONCILE_MARGIN_WEIGHT,
        total_weight=NBA_RECONCILE_TOTAL_WEIGHT,
        alpha_win_blend=NBA_ALPHA_WIN_BLEND,
        sigma_margin=NBA_DEFAULT_SIGMA_MARGIN,
    )

    sport = session.scalar(select(Sport).where(Sport.code == "nba"))
    if sport is None:
        raise RuntimeError("Sport 'nba' no encontrado en SQLite.")

    min_season = str(finished_meta["season"].min())
    max_date = str(finished_meta["event_date"].max().date())
    win_desc = f"expanding_{min_season}..{max_date}"
    params_payload = {
        "weights_by_market": NBA_PRODUCTION_MARKET_WEIGHTS,
        "margin_weight": NBA_RECONCILE_MARGIN_WEIGHT,
        "total_weight": NBA_RECONCILE_TOTAL_WEIGHT,
        "alpha_win_blend": NBA_ALPHA_WIN_BLEND,
        "sigma_home": NBA_DEFAULT_SIGMA_HOME,
        "sigma_away": NBA_DEFAULT_SIGMA_AWAY,
        "rho": NBA_DEFAULT_RHO,
        "days_ahead": days_ahead,
    }

    run = session.scalar(
        select(ModelRun)
        .where(
            ModelRun.sport_id == sport.id,
            ModelRun.model_name == "ensemble_nba_prod",
            ModelRun.model_version == model_version,
            ModelRun.run_type == "production",
        )
        .order_by(ModelRun.id.desc())
    )
    if run is None:
        run = ModelRun(
            sport_id=sport.id,
            model_name="ensemble_nba_prod",
            model_version=model_version,
            run_type="production",
            train_window_desc=win_desc,
            params_json=params_payload,
        )
        session.add(run)
        session.flush()
    else:
        run.train_window_desc = win_desc
        run.params_json = params_payload

    seal_now = datetime.now(timezone.utc)
    pred_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    p_win_arr = blended["p_home_win"]
    mu_h_arr = blended["mu_home"]
    mu_a_arr = blended["mu_away"]

    for i, (_, row) in enumerate(upcoming_meta.iterrows()):
        ev_id = int(row["event_id"])
        dist = BivariatePointsDist(
            mu_home=float(mu_h_arr[i]),
            mu_away=float(mu_a_arr[i]),
            sigma_home=NBA_DEFAULT_SIGMA_HOME,
            sigma_away=NBA_DEFAULT_SIGMA_AWAY,
            rho=NBA_DEFAULT_RHO,
            p_home_win_override=float(p_win_arr[i]),
        )
        p_h, p_a = dist.prob_winner()

        markets_payload: dict[str, dict[str, Any]] = {
            "winner": {
                "home": round(p_h, 4),
                "away": round(p_a, 4),
            },
            "spread": {
                "expected_margin": round(dist.mu_margin, 3),
                "sigma_margin": round(dist.sigma_margin, 3),
                "fair_home_line": round(-dist.mu_margin, 2),
            },
            "total_points": {
                "expected": round(dist.mu_total, 3),
                "sigma": round(dist.sigma_total, 3),
            },
            "home_points": {
                "expected": round(dist.mu_home, 3),
                "sigma": round(dist.sigma_home, 3),
            },
            "away_points": {
                "expected": round(dist.mu_away, 3),
                "sigma": round(dist.sigma_away, 3),
            },
            "points_dist": dist.to_dict(),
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
                "home": row["home_team"],
                "away": row["away_team"],
                "P(H)%": round(100.0 * p_h, 1),
                "P(A)%": round(100.0 * p_a, 1),
                "E[Margin]": round(dist.mu_margin, 2),
                "FairLine": round(-dist.mu_margin, 1),
                "E[Total]": round(dist.mu_total, 1),
                "E[H-A]": f"{dist.mu_home:.1f}-{dist.mu_away:.1f}",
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
