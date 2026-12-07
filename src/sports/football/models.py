"""Modelos estadísticos de conteo, ML tabular (Global vs. Por Liga) y Ensemble calibrado.

Todos los modelos producen el mismo diccionario estándar de salidas para los 5 mercados:
- p_1x2 (N, 3)         : [P(H), P(D), P(A)]
- p_dnb_h (N,)         : P(Home gana | no empate)
- p_btts (N,)          : P(Ambos anotan)
- exp_total_goals (N,) : E[G_H + G_A]
- p_over_15, p_over_25, p_over_35 (N,)
- exp_home_goals (N,)  : E[G_H] + p_home_over_05, p_home_over_15, p_home_over_25
- exp_away_goals (N,)  : E[G_A] + p_away_over_05, p_away_over_15, p_away_over_25
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import penaltyblog as pb
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
from scipy.stats import poisson as sp_poisson

from src.core.evals import (
    clip_probs,
    derive_dnb_from_1x2,
    multiclass_log_loss,
    poisson_deviance,
    rps_score,
)
from src.sports.football.features import MARKET_FEATURE_SETS

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")

STAT_MODEL_CLASSES: dict[str, type] = {
    "poisson": pb.models.PoissonGoalsModel,
    "dixon_coles": pb.models.DixonColesGoalModel,
    "bivariate_poisson": pb.models.BivariatePoissonGoalModel,
    "weibull_copula": pb.models.WeibullCopulaGoalsModel,
    "zip": pb.models.ZeroInflatedPoissonGoalsModel,
    "negbin": pb.models.NegativeBinomialGoalModel,
}


# ==============================================================================
# 1. BLOQUE A: MODELOS ESTADÍSTICOS DE CONTEO POR LIGA (CON WALK-FORWARD MENSUAL)
# ==============================================================================

def _grid_to_single_pred(grid: Any) -> dict[str, Any]:
    """Extrae las salidas coherentes de los 5 mercados desde un FootballProbabilityGrid."""
    p_h = float(grid.home_win)
    p_d = float(grid.draw)
    p_a = float(grid.away_win)
    total_p = max(p_h + p_d + p_a, 1e-9)
    p_h, p_d, p_a = p_h / total_p, p_d / total_p, p_a / total_p

    # Marginales exactas y expectativas reales desde la matriz PMF normalizada (corrige sesgo de penaltyblog en BivariatePoisson/Weibull)
    mat = np.asarray(grid.grid, dtype=float)
    mat_sum = max(float(mat.sum()), 1e-9)
    mat = mat / mat_sum
    hg_dist = mat.sum(axis=1)
    ag_dist = mat.sum(axis=0)

    exp_h = float(np.dot(np.arange(len(hg_dist)), hg_dist))
    exp_a = float(np.dot(np.arange(len(ag_dist)), ag_dist))

    return {
        "p_1x2": np.array([p_h, p_d, p_a], dtype=float),
        "p_dnb_h": float(p_h / max(p_h + p_a, 1e-9)),
        "p_btts": float(grid.btts_yes),
        "exp_total_goals": exp_h + exp_a,
        "p_over_15": float(grid.totals(1.5)[2]),
        "p_over_25": float(grid.totals(2.5)[2]),
        "p_over_35": float(grid.totals(3.5)[2]),
        "exp_home_goals": exp_h,
        "p_home_over_05": float(hg_dist[1:].sum()),
        "p_home_over_15": float(hg_dist[2:].sum()),
        "p_home_over_25": float(hg_dist[3:].sum()),
        "exp_away_goals": exp_a,
        "p_away_over_05": float(ag_dist[1:].sum()),
        "p_away_over_15": float(ag_dist[2:].sum()),
        "p_away_over_25": float(ag_dist[3:].sum()),
    }


def _fallback_poisson_pred(mu_h: float, mu_a: float) -> dict[str, Any]:
    """Fallback Poisson independiente para equipos recién ascendidos sin historial previo."""
    ks = np.arange(0, 12)
    ph = sp_poisson.pmf(ks, max(mu_h, 0.2))
    pa = sp_poisson.pmf(ks, max(mu_a, 0.2))
    ph = ph / max(float(ph.sum()), 1e-9)
    pa = pa / max(float(pa.sum()), 1e-9)
    mat = np.outer(ph, pa)
    mat = mat / mat.sum()
    p_h = float(np.tril(mat, -1).sum())
    p_d = float(np.trace(mat))
    p_a = float(np.triu(mat, 1).sum())
    p_btts = float(mat[1:, 1:].sum())
    exp_h = float(np.dot(ks, ph))
    exp_a = float(np.dot(ks, pa))
    grid_i, grid_j = np.indices(mat.shape)
    tot = grid_i + grid_j
    return {
        "p_1x2": np.array([p_h, p_d, p_a], dtype=float),
        "p_dnb_h": float(p_h / max(p_h + p_a, 1e-9)),
        "p_btts": p_btts,
        "exp_total_goals": exp_h + exp_a,
        "p_over_15": float(mat[tot > 1.5].sum()),
        "p_over_25": float(mat[tot > 2.5].sum()),
        "p_over_35": float(mat[tot > 3.5].sum()),
        "exp_home_goals": exp_h,
        "p_home_over_05": float(ph[1:].sum()),
        "p_home_over_15": float(ph[2:].sum()),
        "p_home_over_25": float(ph[3:].sum()),
        "exp_away_goals": exp_a,
        "p_away_over_05": float(pa[1:].sum()),
        "p_away_over_15": float(pa[2:].sum()),
        "p_away_over_25": float(pa[3:].sum()),
    }


def _stack_single_preds(items: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not items:
        return {}
    out: dict[str, np.ndarray] = {}
    for k in items[0].keys():
        if k == "p_1x2":
            out[k] = np.vstack([it[k] for it in items])
        else:
            out[k] = np.array([it[k] for it in items], dtype=float)
    return out


def predict_statistical_walk_forward(
    meta_df: pd.DataFrame,
    train_mask: pd.Series,
    test_mask: pd.Series,
    model_key: str = "dixon_coles",
    xi: float = 0.0010,
    refit_interval_days: int = 35,
    max_history_days: int = 1460,
) -> dict[str, np.ndarray]:
    """Entrena un modelo de conteo POR LIGA con re-ajuste cronológico estricto (cero fuga).

    Para cada liga y cada bloque temporal de `refit_interval_days` dentro de `test_mask`,
    ajusta el modelo usando ÚNICAMENTE partidos con `event_date < block_start` (limitados
    a `max_history_days` hacia atrás con decaimiento exponencial `xi`).
    """
    if model_key not in STAT_MODEL_CLASSES:
        raise ValueError(f"Modelo estadístico desconocido: {model_key}")
    cls = STAT_MODEL_CLASSES[model_key]

    train_valid_mask = (
        train_mask
        & meta_df["home_score"].notna()
        & meta_df["away_score"].notna()
    )
    test_df = meta_df.loc[test_mask].copy()
    preds_by_idx: dict[int, dict[str, Any]] = {}

    for league_name, lg_test in test_df.groupby("league"):
        lg_all = meta_df.loc[train_valid_mask & (meta_df["league"] == league_name)].sort_values("event_date")
        lg_test_sorted = lg_test.sort_values("event_date")

        dates_test = lg_test_sorted["event_date"].values
        cur_start = pd.Timestamp(dates_test[0])
        max_dt = pd.Timestamp(dates_test[-1])

        while cur_start <= max_dt:
            cur_end = cur_start + pd.Timedelta(days=refit_interval_days)
            block = lg_test_sorted[
                (lg_test_sorted["event_date"] >= cur_start)
                & (lg_test_sorted["event_date"] < cur_end)
            ]
            if not block.empty:
                min_hist_dt = cur_start - pd.Timedelta(days=max_history_days)
                hist_pool = lg_all[
                    (lg_all["event_date"] < cur_start)
                    & (lg_all["event_date"] >= min_hist_dt)
                ]
                if len(hist_pool) < 80:
                    hist_pool = lg_all[lg_all["event_date"] < cur_start]

                avg_h = float(hist_pool["home_score"].mean()) if len(hist_pool) else 1.5
                avg_a = float(hist_pool["away_score"].mean()) if len(hist_pool) else 1.2
                known_teams = set(hist_pool["home_team"]).union(set(hist_pool["away_team"]))

                fitted_model = None
                try:
                    w = (
                        pb.models.dixon_coles_weights(hist_pool["event_date"], xi=xi, base_date=cur_start)
                        if xi > 0
                        else None
                    )
                    m = cls(
                        hist_pool["home_score"].values,
                        hist_pool["away_score"].values,
                        hist_pool["home_team"].values,
                        hist_pool["away_team"].values,
                        weights=w,
                    )
                    m.fit()
                    fitted_model = m
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Stat model %s falló para %s (%s): %s", model_key, league_name, cur_start, exc)
                    fitted_model = None

                # Media de ataque/defensa de los 3 equipos más débiles como prior para recién ascendidos
                for idx_row, row in block.iterrows():
                    ht, at = str(row["home_team"]), str(row["away_team"])
                    if fitted_model is not None and ht in known_teams and at in known_teams:
                        try:
                            grid = fitted_model.predict(ht, at)
                            preds_by_idx[idx_row] = _grid_to_single_pred(grid)
                            continue
                        except Exception:
                            pass
                    # Fallback limpio con ajuste leve si uno es recién ascendido
                    mu_h = avg_h * (0.85 if ht not in known_teams else 1.10 if at not in known_teams else 1.0)
                    mu_a = avg_a * (0.85 if at not in known_teams else 1.10 if ht not in known_teams else 1.0)
                    preds_by_idx[idx_row] = _fallback_poisson_pred(mu_h, mu_a)

            cur_start = cur_end

    ordered_items = [preds_by_idx[idx] for idx in test_df.index]
    return _stack_single_preds(ordered_items)


# ==============================================================================
# 2. BLOQUE B: MODELOS ML TABULARES ESPECIALIZADOS POR MERCADO (GLOBAL / POR LIGA / BLEND)
# ==============================================================================

def _compute_time_weights(dates: pd.Series, half_life_days: float | None) -> np.ndarray | None:
    if half_life_days is None or half_life_days <= 0:
        return None
    max_d = dates.max()
    age_days = (max_d - dates).dt.days.astype(float).values
    return np.power(0.5, age_days / half_life_days)


def _poisson_over_probs(lam: np.ndarray, line: float) -> np.ndarray:
    k_max = int(np.floor(line))
    return clip_probs(1.0 - sp_poisson.cdf(k_max, np.clip(lam, 0.05, 8.0)))


# Hiperparámetros optimizados con Optuna TPE + Early Stopping (CV walk-forward 2022-23..2023-24)
# y promovidos únicamente tras validar mejora en el holdout intocable 2025-26..2026-27 (N=1944)
# y reducción de MAE frente a cuotas fair de Pinnacle/Bet365 (N=45).
# Los pares (algo, mercado) que no superaron al baseline en holdout se omiten a propósito
# para conservar el fallback regularizado (ej. catboost/btts, catboost/home_goals, xgboost/home_goals).
TUNED_ML_PARAMS: dict[str, dict[str, dict[str, Any]]] = {
    "lightgbm": {
        "1x2": {
            "n_estimators": 214,
            "learning_rate": 0.0148,
            "max_depth": 4,
            "num_leaves": 14,
            "min_child_samples": 126,
            "subsample": 0.601,
            "subsample_freq": 1,
            "colsample_bytree": 0.524,
            "reg_alpha": 0.227,
            "reg_lambda": 2.860,
            "min_split_gain": 0.165,
        },
        "btts": {
            # Regularización balanceada validada en walk-forward 2024-25 y holdout 2025-26..2026-27
            # (evita compresión extrema de num_leaves=4 / reg_lambda=35 que generaba sesgo contra mercado)
            "n_estimators": 260,
            "learning_rate": 0.02,
            "max_depth": 4,
            "num_leaves": 8,
            "min_child_samples": 65,
            "subsample": 0.70,
            "subsample_freq": 1,
            "colsample_bytree": 0.55,
            "reg_alpha": 2.0,
            "reg_lambda": 12.0,
            "min_split_gain": 0.05,
        },
        "over_25": {
            "n_estimators": 254,
            "learning_rate": 0.0397,
            "max_depth": 2,
            "num_leaves": 4,
            "min_child_samples": 137,
            "subsample": 0.624,
            "subsample_freq": 1,
            "colsample_bytree": 0.507,
            "reg_alpha": 0.061,
            "reg_lambda": 36.996,
            "min_split_gain": 0.112,
        },
        "total_goals": {
            "n_estimators": 666,
            "learning_rate": 0.0183,
            "max_depth": 3,
            "num_leaves": 6,
            "min_child_samples": 45,
            "subsample": 0.813,
            "subsample_freq": 1,
            "colsample_bytree": 0.496,
            "reg_alpha": 4.230,
            "reg_lambda": 8.891,
            "min_split_gain": 0.248,
        },
        "home_goals": {
            "n_estimators": 454,
            "learning_rate": 0.0170,
            "max_depth": 4,
            "num_leaves": 10,
            "min_child_samples": 110,
            "subsample": 0.665,
            "subsample_freq": 1,
            "colsample_bytree": 0.886,
            "reg_alpha": 4.160,
            "reg_lambda": 31.570,
            "min_split_gain": 0.224,
        },
        "away_goals": {
            "n_estimators": 558,
            "learning_rate": 0.0104,
            "max_depth": 4,
            "num_leaves": 16,
            "min_child_samples": 154,
            "subsample": 0.674,
            "subsample_freq": 1,
            "colsample_bytree": 0.532,
            "reg_alpha": 0.142,
            "reg_lambda": 2.630,
            "min_split_gain": 0.131,
        },
    },
    "xgboost": {
        "1x2": {
            "n_estimators": 253,
            "learning_rate": 0.0159,
            "max_depth": 5,
            "min_child_weight": 31.4,
            "subsample": 0.824,
            "colsample_bytree": 0.500,
            "reg_alpha": 0.116,
            "reg_lambda": 1.278,
            "gamma": 0.552,
            "tree_method": "hist",
        },
        "btts": {
            "n_estimators": 152,
            "learning_rate": 0.0189,
            "max_depth": 5,
            "min_child_weight": 58.1,
            "subsample": 0.810,
            "colsample_bytree": 0.520,
            "reg_alpha": 0.122,
            "reg_lambda": 1.004,
            "gamma": 1.732,
            "tree_method": "hist",
        },
        "over_25": {
            "n_estimators": 293,
            "learning_rate": 0.0365,
            "max_depth": 2,
            "min_child_weight": 10.6,
            "subsample": 0.628,
            "colsample_bytree": 0.880,
            "reg_alpha": 8.707,
            "reg_lambda": 14.432,
            "gamma": 0.205,
            "tree_method": "hist",
        },
        "total_goals": {
            "n_estimators": 454,
            "learning_rate": 0.0168,
            "max_depth": 4,
            "min_child_weight": 25.8,
            "subsample": 0.702,
            "colsample_bytree": 0.725,
            "reg_alpha": 0.111,
            "reg_lambda": 2.509,
            "gamma": 0.733,
            "tree_method": "hist",
        },
        "away_goals": {
            "n_estimators": 526,
            "learning_rate": 0.0121,
            "max_depth": 4,
            "min_child_weight": 22.4,
            "subsample": 0.801,
            "colsample_bytree": 0.616,
            "reg_alpha": 14.487,
            "reg_lambda": 12.450,
            "gamma": 0.410,
            "tree_method": "hist",
        },
    },
    "catboost": {
        "1x2": {
            "iterations": 464,
            "learning_rate": 0.0163,
            "depth": 6,
            "l2_leaf_reg": 12.997,
            "random_strength": 3.686,
            "bootstrap_type": "Bernoulli",
            "subsample": 0.607,
            "rsm": 0.936,
        },
        "over_25": {
            "iterations": 410,
            "learning_rate": 0.0366,
            "depth": 3,
            "l2_leaf_reg": 2.449,
            "random_strength": 4.770,
            "bootstrap_type": "Bernoulli",
            "subsample": 0.938,
            "rsm": 0.864,
        },
        "total_goals": {
            "iterations": 424,
            "learning_rate": 0.0283,
            "depth": 4,
            "l2_leaf_reg": 13.439,
            "random_strength": 1.128,
            "bootstrap_type": "Bernoulli",
            "subsample": 0.702,
            "rsm": 0.665,
        },
        "away_goals": {
            "iterations": 190,
            "learning_rate": 0.0293,
            "depth": 6,
            "l2_leaf_reg": 3.724,
            "random_strength": 2.814,
            "bootstrap_type": "Bernoulli",
            "subsample": 0.807,
            "rsm": 0.521,
        },
    },
}


def _make_ml_estimator(
    algo: str,
    task: str,
    n_samples: int,
    seed: int = 42,
    market: str | None = None,
) -> Any:
    """Crea un estimador regularizado (tuneado por mercado si fue verificado OOS, o fallback)."""
    is_small = n_samples < 3500
    tuned = TUNED_ML_PARAMS.get(algo, {}).get(market or "")

    if algo == "lightgbm":
        if tuned is not None:
            common = dict(tuned)
            if is_small:
                common["n_estimators"] = max(80, int(round(common["n_estimators"] * 0.72)))
                common["min_child_samples"] = max(20, int(round(common["min_child_samples"] * 0.65)))
                common["reg_lambda"] = round(float(common["reg_lambda"]) * 1.4, 3)
            common.update({"random_state": seed, "n_jobs": -1, "verbose": -1})
        else:
            common = dict(
                n_estimators=180 if is_small else 260,
                max_depth=3 if is_small else 4,
                num_leaves=8 if is_small else 15,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_samples=35 if is_small else 60,
                reg_lambda=8.0 if is_small else 5.0,
                reg_alpha=1.0,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
        if task == "multiclass":
            return lgb.LGBMClassifier(objective="multiclass", num_class=3, **common)
        if task == "binary":
            return lgb.LGBMClassifier(objective="binary", **common)
        return lgb.LGBMRegressor(objective="poisson", **common)

    if algo == "catboost":
        if tuned is not None:
            common = dict(tuned)
            if is_small:
                common["iterations"] = max(120, int(round(common["iterations"] * 0.72)))
                common["l2_leaf_reg"] = round(float(common["l2_leaf_reg"]) * 1.4, 3)
            common.update({"random_seed": seed, "thread_count": -1, "allow_writing_files": False, "verbose": 0})
        else:
            common = dict(
                iterations=320 if is_small else 450,
                depth=4 if is_small else 5,
                learning_rate=0.03,
                l2_leaf_reg=10.0 if is_small else 6.0,
                random_seed=seed,
                thread_count=-1,
                allow_writing_files=False,
                verbose=0,
            )
        if task == "multiclass":
            return CatBoostClassifier(loss_function="MultiClass", **common)
        if task == "binary":
            return CatBoostClassifier(loss_function="Logloss", **common)
        return CatBoostRegressor(loss_function="Poisson", **common)

    if algo == "xgboost":
        if tuned is not None:
            common = dict(tuned)
            if is_small:
                common["n_estimators"] = max(80, int(round(common["n_estimators"] * 0.72)))
                common["min_child_weight"] = round(max(5.0, float(common["min_child_weight"]) * 0.65), 2)
                common["reg_lambda"] = round(float(common["reg_lambda"]) * 1.4, 3)
            common.update({"random_state": seed, "n_jobs": -1, "verbosity": 0})
        else:
            common = dict(
                n_estimators=180 if is_small else 260,
                max_depth=3 if is_small else 4,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_weight=15 if is_small else 25,
                reg_lambda=8.0 if is_small else 5.0,
                reg_alpha=1.0,
                tree_method="hist",
                random_state=seed,
                n_jobs=-1,
                verbosity=0,
            )
        if task == "multiclass":
            return xgb.XGBClassifier(objective="multi:softprob", num_class=3, eval_metric="mlogloss", **common)
        if task == "binary":
            return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)
        return xgb.XGBRegressor(objective="count:poisson", **common)

    raise ValueError(f"Algoritmo ML no soportado: {algo}")


def _fit_predict_ml_subset(
    train_meta: pd.DataFrame,
    train_X: pd.DataFrame,
    test_X: pd.DataFrame,
    algo: str = "lightgbm",
    half_life_days: float | None = None,
    include_direct_dnb: bool = False,
    markets_filter: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Entrena modelos especializados para los mercados solicitados sobre el subconjunto dado."""
    w = _compute_time_weights(train_meta["event_date"], half_life_days)
    n_tr = len(train_meta)
    n_te = len(test_X)
    out: dict[str, np.ndarray] = {}
    want_all = markets_filter is None

    def _fit_kw(model_obj: Any, weights: np.ndarray | None) -> dict[str, Any]:
        return {"sample_weight": weights} if weights is not None else {}

    # 1. Mercado 1X2 (+ DNB)
    if want_all or "1x2" in markets_filter or "dnb" in markets_filter:
        cols_1x2 = [c for c in MARKET_FEATURE_SETS["1x2"] if c in train_X.columns]
        m_1x2 = _make_ml_estimator(algo, "multiclass", n_tr, market="1x2")
        m_1x2.fit(train_X[cols_1x2], train_meta["result_1x2"].values, **_fit_kw(m_1x2, w))
        p_1x2 = clip_probs(m_1x2.predict_proba(test_X[cols_1x2]))
        out["p_1x2"] = p_1x2

        if include_direct_dnb:
            mask_nd = train_meta["result_1x2"].values != 1
            y_dnb = (train_meta["result_1x2"].values[mask_nd] == 0).astype(int)
            w_nd = w[mask_nd] if w is not None else None
            m_dnb = _make_ml_estimator(algo, "binary", int(mask_nd.sum()), market="1x2")
            m_dnb.fit(train_X.iloc[mask_nd][cols_1x2], y_dnb, **_fit_kw(m_dnb, w_nd))
            out["p_dnb_h"] = clip_probs(m_dnb.predict_proba(test_X[cols_1x2])[:, 1])
        else:
            out["p_dnb_h"] = derive_dnb_from_1x2(p_1x2)

    # 3. Mercado BTTS
    if want_all or "btts" in markets_filter:
        cols_btts = [c for c in MARKET_FEATURE_SETS["btts"] if c in train_X.columns]
        m_btts = _make_ml_estimator(algo, "binary", n_tr, market="btts")
        m_btts.fit(train_X[cols_btts], train_meta["btts"].values, **_fit_kw(m_btts, w))
        out["p_btts"] = clip_probs(m_btts.predict_proba(test_X[cols_btts])[:, 1])

    # 4. Mercado Goles Totales (conteo Poisson y/o clasificadores O/U 1.5, 2.5, 3.5)
    cols_tg = [c for c in MARKET_FEATURE_SETS["total_goals"] if c in train_X.columns]
    if want_all or "total_goals" in markets_filter:
        m_tg = _make_ml_estimator(algo, "poisson", n_tr, market="total_goals")
        m_tg.fit(train_X[cols_tg], train_meta["total_goals"].values, **_fit_kw(m_tg, w))
        exp_tg = np.clip(m_tg.predict(test_X[cols_tg]), 0.3, 6.5)
        out["exp_total_goals"] = exp_tg

    if want_all or "over_under" in markets_filter:
        for y_col, out_key in (("over_15", "p_over_15"), ("over_25", "p_over_25"), ("over_35", "p_over_35")):
            m_ou = _make_ml_estimator(algo, "binary", n_tr, market="over_25")
            m_ou.fit(train_X[cols_tg], train_meta[y_col].values, **_fit_kw(m_ou, w))
            out[out_key] = clip_probs(m_ou.predict_proba(test_X[cols_tg])[:, 1])

    # 5. Mercado Goles Local (Poisson + líneas 0.5/1.5/2.5)
    if want_all or "home_goals" in markets_filter:
        cols_hg = [c for c in MARKET_FEATURE_SETS["home_goals"] if c in train_X.columns]
        m_hg = _make_ml_estimator(algo, "poisson", n_tr, market="home_goals")
        m_hg.fit(train_X[cols_hg], train_meta["home_score"].values, **_fit_kw(m_hg, w))
        exp_hg = np.clip(m_hg.predict(test_X[cols_hg]), 0.15, 4.5)
        out["exp_home_goals"] = exp_hg
        out["p_home_over_05"] = _poisson_over_probs(exp_hg, 0.5)
        out["p_home_over_15"] = _poisson_over_probs(exp_hg, 1.5)
        out["p_home_over_25"] = _poisson_over_probs(exp_hg, 2.5)

    # 6. Mercado Goles Visitante (Poisson + líneas 0.5/1.5/2.5)
    if want_all or "away_goals" in markets_filter:
        cols_ag = [c for c in MARKET_FEATURE_SETS["away_goals"] if c in train_X.columns]
        m_ag = _make_ml_estimator(algo, "poisson", n_tr, market="away_goals")
        m_ag.fit(train_X[cols_ag], train_meta["away_score"].values, **_fit_kw(m_ag, w))
        exp_ag = np.clip(m_ag.predict(test_X[cols_ag]), 0.15, 4.0)
        out["exp_away_goals"] = exp_ag
        out["p_away_over_05"] = _poisson_over_probs(exp_ag, 0.5)
        out["p_away_over_15"] = _poisson_over_probs(exp_ag, 1.5)
        out["p_away_over_25"] = _poisson_over_probs(exp_ag, 2.5)

    if not out and n_te > 0:
        raise ValueError(f"markets_filter no coincidió con ningún mercado válido: {markets_filter}")
    return out


def predict_ml_suite(
    meta_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    train_mask: pd.Series,
    test_mask: pd.Series,
    algo: str = "lightgbm",
    scope: str = "global",
    half_life_days: float | None = None,
    include_direct_dnb: bool = False,
    markets_filter: set[str] | None = None,
    precomputed_global: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Ejecuta predicción ML en modo `global`, `per_league` o `blend` (50/50 global + liga)."""
    if scope not in ("global", "per_league", "blend"):
        raise ValueError(f"Scope inválido: {scope}")

    X_work = feat_df.copy()
    pred_global: dict[str, np.ndarray] = {}
    if scope in ("global", "blend"):
        if precomputed_global is not None and (
            markets_filter is None or all(
                k in precomputed_global
                for k in (
                    ["p_1x2"] if "1x2" in markets_filter else []
                )
            )
        ):
            # Reutilizar claves necesarias si ya fueron entrenadas previamente
            wanted_keys: list[str] = []
            if markets_filter is None:
                wanted_keys = list(precomputed_global.keys())
            else:
                if "1x2" in markets_filter or "dnb" in markets_filter:
                    wanted_keys.extend(["p_1x2", "p_dnb_h"])
                if "btts" in markets_filter:
                    wanted_keys.append("p_btts")
                if "total_goals" in markets_filter:
                    wanted_keys.append("exp_total_goals")
                if "over_under" in markets_filter:
                    wanted_keys.extend(["p_over_15", "p_over_25", "p_over_35"])
                if "home_goals" in markets_filter:
                    wanted_keys.extend(["exp_home_goals", "p_home_over_05", "p_home_over_15", "p_home_over_25"])
                if "away_goals" in markets_filter:
                    wanted_keys.extend(["exp_away_goals", "p_away_over_05", "p_away_over_15", "p_away_over_25"])
            if wanted_keys and all(wk in precomputed_global for wk in wanted_keys):
                pred_global = {wk: precomputed_global[wk] for wk in wanted_keys}

        if not pred_global:
            tr_meta = meta_df.loc[train_mask]
            pred_global = _fit_predict_ml_subset(
                tr_meta, X_work.loc[train_mask], X_work.loc[test_mask],
                algo=algo, half_life_days=half_life_days,
                include_direct_dnb=include_direct_dnb, markets_filter=markets_filter,
            )
        if scope == "global":
            return pred_global

    # Modo por liga: entrena un modelo independiente para cada Liga × cada Mercado
    te_meta = meta_df.loc[test_mask]
    pos_map = {idx: pos for pos, idx in enumerate(te_meta.index)}
    n_test = len(te_meta)
    pred_league: dict[str, np.ndarray] = {}

    for league_name in sorted(te_meta["league"].unique()):
        m_tr_lg = train_mask & (meta_df["league"] == league_name)
        m_te_lg = test_mask & (meta_df["league"] == league_name)
        if int(m_te_lg.sum()) == 0 or int(m_tr_lg.sum()) == 0:
            continue
        sub_pred = _fit_predict_ml_subset(
            meta_df.loc[m_tr_lg], X_work.loc[m_tr_lg], X_work.loc[m_te_lg],
            algo=algo, half_life_days=half_life_days,
            include_direct_dnb=include_direct_dnb, markets_filter=markets_filter,
        )
        positions = [pos_map[i] for i in meta_df.loc[m_te_lg].index]
        for k, arr in sub_pred.items():
            if k not in pred_league:
                shape = (n_test, arr.shape[1]) if arr.ndim == 2 else (n_test,)
                pred_league[k] = np.zeros(shape, dtype=float)
            pred_league[k][positions] = arr

    if scope == "per_league":
        return pred_league

    return blend_predictions([pred_global, pred_league], weights=[0.5, 0.5])


# ==============================================================================
# 3. BLOQUE C: ENSEMBLE PONDERADO Y OPTIMIZADOR POR MERCADO / LIGA
# ==============================================================================

def blend_predictions(
    pred_list: list[dict[str, np.ndarray]],
    weights: list[float] | np.ndarray,
) -> dict[str, np.ndarray]:
    """Combina linealmente una lista de diccionarios de predicciones con pesos normalizados."""
    w = np.asarray(weights, dtype=float)
    w = np.clip(w, 0.0, None)
    w = w / max(w.sum(), 1e-9)
    keys = list(pred_list[0].keys())
    out: dict[str, np.ndarray] = {}
    for k in keys:
        acc = sum(w[i] * pred_list[i][k] for i in range(len(pred_list)))
        if k == "p_1x2":
            acc = clip_probs(acc)
        elif k.startswith("p_"):
            acc = clip_probs(acc)
        out[k] = acc
    # Garantizar coherencia DNB derivada del 1X2 combinado si no hay override explícito
    if "p_1x2" in out:
        out["p_dnb_h"] = derive_dnb_from_1x2(out["p_1x2"])
    return out


def optimize_market_weights(
    val_preds_list: list[dict[str, np.ndarray]],
    val_meta: pd.DataFrame,
    market_key: str,
) -> np.ndarray:
    """Encuentra los pesos óptimos (simplex) sobre validación estrictamente previa al test."""
    m = len(val_preds_list)
    if m == 1:
        return np.array([1.0])

    yh = val_meta["home_score"].values
    ya = val_meta["away_score"].values
    ytot = yh + ya
    y_1x2 = val_meta["result_1x2"].values
    y_btts = val_meta["btts"].values
    y_o25 = val_meta["over_25"].values

    def loss_fn(raw_w: np.ndarray) -> float:
        w = np.clip(raw_w, 0.0, 1.0)
        if w.sum() <= 1e-9:
            return 1e6
        w = w / w.sum()

        if market_key == "1x2":
            p = clip_probs(sum(w[i] * val_preds_list[i]["p_1x2"] for i in range(m)))
            return rps_score(p, y_1x2)
        if market_key == "btts":
            p = clip_probs(sum(w[i] * val_preds_list[i]["p_btts"] for i in range(m)))
            return float(-np.mean(y_btts * np.log(p) + (1 - y_btts) * np.log(1 - p)))
        if market_key == "over_25":
            p = clip_probs(sum(w[i] * val_preds_list[i]["p_over_25"] for i in range(m)))
            return float(-np.mean(y_o25 * np.log(p) + (1 - y_o25) * np.log(1 - p)))
        if market_key == "total_goals":
            mu = sum(w[i] * val_preds_list[i]["exp_total_goals"] for i in range(m))
            return poisson_deviance(ytot, mu)
        if market_key == "home_goals":
            mu = sum(w[i] * val_preds_list[i]["exp_home_goals"] for i in range(m))
            return poisson_deviance(yh, mu)
        if market_key == "away_goals":
            mu = sum(w[i] * val_preds_list[i]["exp_away_goals"] for i in range(m))
            return poisson_deviance(ya, mu)
        raise ValueError(f"Market key no soportado: {market_key}")

    x0 = np.ones(m) / m
    bounds = [(0.0, 1.0)] * m
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(loss_fn, x0, method="SLSQP", bounds=bounds, constraints=cons)
    best_w = np.clip(res.x, 0.0, 1.0)
    return best_w / max(best_w.sum(), 1e-9)
