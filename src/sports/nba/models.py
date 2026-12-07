"""Modelos estadísticos y de Machine Learning para NBA (Fase 2 — Pilar 1).

Todos los modelos producen un contrato de salida uniforme para cada partido:
- ``p_home_win``: probabilidad calibrada P(Local gana)
- ``mu_margin``: margen esperado (Home - Away)
- ``mu_total``: puntos totales esperados (Home + Away)
- ``mu_home``: puntos esperados del local
- ``mu_away``: puntos esperados del visitante

Incluye reconciliación algebraica coherente entre predicciones directas de
margen/total y predicciones por equipo, además de optimización en Simplex.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.core.evals.metrics import binary_metrics, clip_probs
from src.sports.nba.features import ALL_NBA_FEATURE_COLS, NBA_MARKET_FEATURE_SETS

logger = logging.getLogger(__name__)

NBA_TARGETS: dict[str, str] = {
    "winner": "home_win",
    "spread": "point_margin",
    "total_points": "total_points",
    "home_points": "home_points",
    "away_points": "away_points",
}


def extract_nba_targets(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Extrae los arreglos target de un DataFrame devuelto por ``load_nba_matches``."""
    return {
        "home_win": df["home_win"].to_numpy(dtype=np.int64),
        "point_margin": df["point_margin"].to_numpy(dtype=np.float64),
        "total_points": df["total_points"].to_numpy(dtype=np.float64),
        "home_points": df["home_points"].to_numpy(dtype=np.float64),
        "away_points": df["away_points"].to_numpy(dtype=np.float64),
    }


def reconcile_nba_point_predictions(
    mu_home: np.ndarray,
    mu_away: np.ndarray,
    mu_margin: np.ndarray,
    mu_total: np.ndarray,
    margin_weight: float = 0.5,
    total_weight: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconcilia predicciones directas (margin, total) y por equipo (home, away).

    Garantiza coherencia exacta:
        rec_home - rec_away == rec_margin
        rec_home + rec_away == rec_total
    """
    mh = np.asarray(mu_home, dtype=np.float64)
    ma = np.asarray(mu_away, dtype=np.float64)
    mm = np.asarray(mu_margin, dtype=np.float64)
    mt = np.asarray(mu_total, dtype=np.float64)

    rec_margin = margin_weight * mm + (1.0 - margin_weight) * (mh - ma)
    rec_total = total_weight * mt + (1.0 - total_weight) * (mh + ma)

    rec_home = 0.5 * (rec_total + rec_margin)
    rec_away = 0.5 * (rec_total - rec_margin)
    return rec_home, rec_away, rec_margin, rec_total


def fit_predict_elo_only(
    df_train: pd.DataFrame,
    X_train: pd.DataFrame,
    df_test: pd.DataFrame,
    X_test: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Baseline puro Elo + promedio histórico de anotación en el conjunto de entrenamiento."""
    elo_tr = X_train[["elo_diff"]].fillna(0.0).to_numpy(dtype=np.float64)
    elo_te = X_test[["elo_diff"]].fillna(0.0).to_numpy(dtype=np.float64)
    y_margin_tr = df_train["point_margin"].to_numpy(dtype=np.float64)

    margin_reg = Ridge(alpha=10.0)
    margin_reg.fit(elo_tr, y_margin_tr)
    mu_margin = margin_reg.predict(elo_te)

    avg_total = float(df_train["total_points"].mean())
    mu_total = np.full(len(df_test), avg_total, dtype=np.float64)
    mu_home = 0.5 * (mu_total + mu_margin)
    mu_away = 0.5 * (mu_total - mu_margin)

    p_home_win = clip_probs(X_test["elo_prob_h"].fillna(0.57).to_numpy(dtype=np.float64))

    return {
        "p_home_win": p_home_win,
        "mu_margin": mu_margin,
        "mu_total": mu_total,
        "mu_home": mu_home,
        "mu_away": mu_away,
    }


def _resolve_market_cols(X: pd.DataFrame, market: str, feature_sets: dict[str, list[str]] | None) -> list[str]:
    fsets = feature_sets or NBA_MARKET_FEATURE_SETS
    cols = fsets.get(market, ALL_NBA_FEATURE_COLS)
    resolved = [c for c in cols if c in X.columns]
    if not resolved:
        raise ValueError(
            f"Ninguna feature esperada del mercado '{market}' está presente en X.columns ({list(X.columns)[:8]})."
        )
    return resolved


def fit_predict_ridge_suite(
    X_train: pd.DataFrame,
    y_train: dict[str, np.ndarray],
    X_test: pd.DataFrame,
    feature_sets: dict[str, list[str]] | None = None,
    c_winner: float = 0.03,
    ridge_alphas: tuple[float, ...] = (50.0, 150.0, 400.0, 1000.0, 2000.0),
    reconcile: bool = True,
) -> dict[str, np.ndarray]:
    """Suite lineal regularizada: LogisticRegression(L2) + RidgeCV por mercado."""
    cols_win = _resolve_market_cols(X_train, "winner", feature_sets)
    clf = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c_winner, max_iter=1000, random_state=42)),
        ]
    )
    clf.fit(X_train[cols_win], y_train["home_win"])
    p_home_win = clip_probs(clf.predict_proba(X_test[cols_win])[:, 1])

    preds_cont: dict[str, np.ndarray] = {}
    for market, target_key in (
        ("spread", "point_margin"),
        ("total_points", "total_points"),
        ("home_points", "home_points"),
        ("away_points", "away_points"),
    ):
        cols = _resolve_market_cols(X_train, market, feature_sets)
        reg = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("reg", RidgeCV(alphas=ridge_alphas)),
            ]
        )
        reg.fit(X_train[cols], y_train[target_key])
        preds_cont[market] = reg.predict(X_test[cols]).astype(np.float64)

    mu_home = preds_cont["home_points"]
    mu_away = preds_cont["away_points"]
    mu_margin = preds_cont["spread"]
    mu_total = preds_cont["total_points"]

    if reconcile:
        mu_home, mu_away, mu_margin, mu_total = reconcile_nba_point_predictions(
            mu_home, mu_away, mu_margin, mu_total
        )

    return {
        "p_home_win": p_home_win,
        "mu_margin": mu_margin,
        "mu_total": mu_total,
        "mu_home": mu_home,
        "mu_away": mu_away,
    }


def _build_gbdt_estimators(
    family: str,
    task: str,
    params_override: dict[str, Any] | None = None,
    random_state: int = 42,
):
    fam = family.lower()
    extra = dict(params_override or {})

    if fam == "lightgbm":
        import lightgbm as lgb

        base = {
            "n_estimators": 280,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 60,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        base.update(extra)
        if task == "classification":
            return lgb.LGBMClassifier(**base)
        return lgb.LGBMRegressor(**base)

    if fam == "xgboost":
        import xgboost as xgb

        base = {
            "n_estimators": 280,
            "learning_rate": 0.03,
            "max_depth": 3,
            "min_child_weight": 30.0,
            "subsample": 0.8,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "random_state": random_state,
            "n_jobs": -1,
            "tree_method": "hist",
            "verbosity": 0,
        }
        base.update(extra)
        if task == "classification":
            base.setdefault("eval_metric", "logloss")
            return xgb.XGBClassifier(**base)
        base.setdefault("eval_metric", "rmse")
        return xgb.XGBRegressor(**base)

    if fam == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        base = {
            "iterations": 350,
            "learning_rate": 0.03,
            "depth": 4,
            "l2_leaf_reg": 12.0,
            "random_seed": random_state,
            "thread_count": -1,
            "verbose": 0,
            "allow_writing_files": False,
        }
        base.update(extra)
        if task == "classification":
            return CatBoostClassifier(**base)
        return CatBoostRegressor(**base)

    raise ValueError(f"Familia GBDT no soportada: {family}")


def fit_predict_gbdt_suite(
    family: str,
    X_train: pd.DataFrame,
    y_train: dict[str, np.ndarray],
    X_test: pd.DataFrame,
    feature_sets: dict[str, list[str]] | None = None,
    params_override: dict[str, Any] | None = None,
    reconcile: bool = True,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Entrena y predice los 5 targets NBA con LightGBM, XGBoost o CatBoost."""
    cols_win = _resolve_market_cols(X_train, "winner", feature_sets)
    clf = _build_gbdt_estimators(family, "classification", params_override=params_override, random_state=random_state)
    clf.fit(X_train[cols_win], y_train["home_win"])
    p_home_win = clip_probs(clf.predict_proba(X_test[cols_win])[:, 1])

    preds_cont: dict[str, np.ndarray] = {}
    for market, target_key in (
        ("spread", "point_margin"),
        ("total_points", "total_points"),
        ("home_points", "home_points"),
        ("away_points", "away_points"),
    ):
        cols = _resolve_market_cols(X_train, market, feature_sets)
        reg = _build_gbdt_estimators(
            family, "regression", params_override=params_override, random_state=random_state
        )
        reg.fit(X_train[cols], y_train[target_key])
        preds_cont[market] = reg.predict(X_test[cols]).astype(np.float64)

    mu_home = preds_cont["home_points"]
    mu_away = preds_cont["away_points"]
    mu_margin = preds_cont["spread"]
    mu_total = preds_cont["total_points"]

    if reconcile:
        mu_home, mu_away, mu_margin, mu_total = reconcile_nba_point_predictions(
            mu_home, mu_away, mu_margin, mu_total
        )

    return {
        "p_home_win": p_home_win,
        "mu_margin": mu_margin,
        "mu_total": mu_total,
        "mu_home": mu_home,
        "mu_away": mu_away,
    }


def blend_nba_predictions(
    preds_by_model: dict[str, dict[str, np.ndarray]],
    weights: dict[str, float],
    alpha_win_blend: float = 0.5,
    sigma_margin: float = 13.5,
    reconcile: bool = True,
) -> dict[str, np.ndarray]:
    """Combina múltiples modelos mediante pesos en el Simplex y mezcla CDF del margen."""
    active = {m: float(w) for m, w in weights.items() if float(w) > 0.0 and m in preds_by_model}
    if not active:
        raise ValueError("blend_nba_predictions requiere al menos un modelo activo con peso > 0.")

    total_w = sum(active.values())
    norm_w = {m: w / total_w for m, w in active.items()}

    n = len(next(iter(preds_by_model.values()))["p_home_win"])
    p_clf = np.zeros(n, dtype=np.float64)
    mu_margin = np.zeros(n, dtype=np.float64)
    mu_total = np.zeros(n, dtype=np.float64)
    mu_home = np.zeros(n, dtype=np.float64)
    mu_away = np.zeros(n, dtype=np.float64)

    for m, w in norm_w.items():
        p = preds_by_model[m]
        p_clf += w * np.asarray(p["p_home_win"], dtype=np.float64)
        mu_margin += w * np.asarray(p["mu_margin"], dtype=np.float64)
        mu_total += w * np.asarray(p["mu_total"], dtype=np.float64)
        mu_home += w * np.asarray(p["mu_home"], dtype=np.float64)
        mu_away += w * np.asarray(p["mu_away"], dtype=np.float64)

    if reconcile:
        mu_home, mu_away, mu_margin, mu_total = reconcile_nba_point_predictions(
            mu_home, mu_away, mu_margin, mu_total
        )

    p_margin_cdf = clip_probs(norm.cdf(mu_margin / max(float(sigma_margin), 1.0)))
    alpha = float(np.clip(alpha_win_blend, 0.0, 1.0))
    p_home_win = clip_probs(alpha * p_clf + (1.0 - alpha) * p_margin_cdf)

    return {
        "p_home_win": p_home_win,
        "mu_margin": mu_margin,
        "mu_total": mu_total,
        "mu_home": mu_home,
        "mu_away": mu_away,
    }


def optimize_nba_ensemble_weights(
    y_true: dict[str, np.ndarray],
    preds_by_model: dict[str, dict[str, np.ndarray]],
    sigma_margin: float = 13.5,
) -> dict[str, Any]:
    """Optimiza pesos en el Simplex + alpha_win_blend minimizando pérdida multi-mercado OOS."""
    model_names = sorted(preds_by_model.keys())
    k = len(model_names)
    if k == 0:
        raise ValueError("Se requiere al menos un modelo para optimizar pesos.")

    y_win = np.asarray(y_true["home_win"], dtype=np.int64)
    y_margin = np.asarray(y_true["point_margin"], dtype=np.float64)
    y_total = np.asarray(y_true["total_points"], dtype=np.float64)
    y_home = np.asarray(y_true["home_points"], dtype=np.float64)
    y_away = np.asarray(y_true["away_points"], dtype=np.float64)

    def _loss(vec: np.ndarray) -> float:
        raw_w = np.maximum(vec[:k], 0.0)
        s = float(np.sum(raw_w))
        if s <= 1e-12:
            raw_w = np.ones(k, dtype=np.float64) / k
        else:
            raw_w = raw_w / s
        alpha = float(np.clip(vec[k], 0.0, 1.0))
        weights = {name: float(raw_w[i]) for i, name in enumerate(model_names)}

        blended = blend_nba_predictions(
            preds_by_model,
            weights=weights,
            alpha_win_blend=alpha,
            sigma_margin=sigma_margin,
            reconcile=True,
        )
        ll = binary_metrics(blended["p_home_win"], y_win)["log_loss"]
        rmse_margin = float(np.sqrt(np.mean((y_margin - blended["mu_margin"]) ** 2)))
        rmse_total = float(np.sqrt(np.mean((y_total - blended["mu_total"]) ** 2)))
        rmse_home = float(np.sqrt(np.mean((y_home - blended["mu_home"]) ** 2)))
        rmse_away = float(np.sqrt(np.mean((y_away - blended["mu_away"]) ** 2)))
        return ll + 0.04 * rmse_margin + 0.02 * rmse_total + 0.02 * 0.5 * (rmse_home + rmse_away)

    bounds = [(0.0, 1.0)] * k + [(0.0, 1.0)]
    constraints = ({"type": "eq", "fun": lambda x: float(np.sum(x[:k]) - 1.0)},)

    starts: list[np.ndarray] = [
        np.array([1.0 / k] * k + [0.5], dtype=np.float64),
        np.array([1.0 / k] * k + [0.0], dtype=np.float64),
        np.array([1.0 / k] * k + [1.0], dtype=np.float64),
    ]
    for i in range(k):
        v = np.zeros(k + 1, dtype=np.float64)
        v[i] = 1.0
        v[k] = 0.5
        starts.append(v)

    best_vec = starts[0]
    best_loss = _loss(best_vec)

    for x0 in starts:
        res = minimize(
            _loss,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 300, "ftol": 1e-8},
        )
        if res.fun < best_loss and np.isfinite(res.fun):
            best_loss = float(res.fun)
            best_vec = np.array(res.x, dtype=np.float64)

    raw_w = np.maximum(best_vec[:k], 0.0)
    raw_w = raw_w / max(float(np.sum(raw_w)), 1e-12)
    weights_out = {name: round(float(raw_w[i]), 6) for i, name in enumerate(model_names)}
    alpha_out = round(float(np.clip(best_vec[k], 0.0, 1.0)), 6)

    return {
        "weights": weights_out,
        "alpha_win_blend": alpha_out,
        "objective": float(best_loss),
    }


# ---------------------------------------------------------------------------
# Hiperparámetros Optuna TPE verificados en Holdout Intocable (2025-26..2026-27)
# Fuente reproducible: scripts/tune_nba_models.py -> output/tuning/nba_tuning_results.json
# ---------------------------------------------------------------------------
NBA_TUNED_PARAMS: dict[str, dict[str, dict[str, Any]]] = {
    "linear": {
        "winner": {
            "use_all_features": False,
            "half_life_days": None,
            "C": 0.003548,
        },
        "spread": {
            "use_all_features": False,
            "half_life_days": None,
            "est_type": "huber",
            "epsilon": 2.0099,
            "alpha": 135.2493,
        },
        "total_points": {
            "use_all_features": False,
            "half_life_days": 1460,
            "est_type": "ridge",
            "alpha": 2174.7755,
        },
        "home_points": {
            "use_all_features": False,
            "half_life_days": 2190,
            "est_type": "ridge",
            "alpha": 620.2142,
        },
        "away_points": {
            "use_all_features": True,
            "half_life_days": 900,
            "est_type": "ridge",
            "alpha": 1979.5191,
        },
    },
    "lightgbm": {
        "winner": {
            "learning_rate": 0.047507,
            "num_leaves": 29,
            "max_depth": 2,
            "min_child_samples": 96,
            "subsample": 0.704438,
            "colsample_bytree": 0.487943,
            "reg_alpha": 1.05954,
            "reg_lambda": 3.289243,
            "half_life_days": None,
            "use_all_features": False,
            "best_n_estimators": 137,
        },
        "spread": {
            "learning_rate": 0.026842,
            "num_leaves": 12,
            "max_depth": 2,
            "min_child_samples": 34,
            "subsample": 0.92363,
            "colsample_bytree": 0.813154,
            "reg_alpha": 12.184169,
            "reg_lambda": 1.61597,
            "half_life_days": None,
            "use_all_features": True,
            "best_n_estimators": 368,
        },
        "total_points": {
            "learning_rate": 0.015561,
            "num_leaves": 10,
            "max_depth": 4,
            "min_child_samples": 175,
            "subsample": 0.677011,
            "colsample_bytree": 0.424597,
            "reg_alpha": 1.158206,
            "reg_lambda": 11.297425,
            "half_life_days": None,
            "use_all_features": False,
            "best_n_estimators": 458,
        },
        "home_points": {
            "learning_rate": 0.011051,
            "num_leaves": 13,
            "max_depth": 5,
            "min_child_samples": 171,
            "subsample": 0.799738,
            "colsample_bytree": 0.605188,
            "reg_alpha": 11.948737,
            "reg_lambda": 47.09946,
            "half_life_days": None,
            "use_all_features": True,
            "best_n_estimators": 539,
        },
        "away_points": {
            "learning_rate": 0.015889,
            "num_leaves": 7,
            "max_depth": 3,
            "min_child_samples": 126,
            "subsample": 0.847081,
            "colsample_bytree": 0.65661,
            "reg_alpha": 0.136125,
            "reg_lambda": 1.052876,
            "half_life_days": 1460,
            "use_all_features": True,
            "best_n_estimators": 461,
        },
    },
    "xgboost": {
        "winner": {
            "learning_rate": 0.054225,
            "max_depth": 2,
            "min_child_weight": 83.810366,
            "subsample": 0.780578,
            "colsample_bytree": 0.458322,
            "reg_alpha": 0.209701,
            "reg_lambda": 11.795049,
            "gamma": 1.685665,
            "half_life_days": 1460,
            "use_all_features": False,
            "best_n_estimators": 111,
        },
        "spread": {
            "learning_rate": 0.051277,
            "max_depth": 2,
            "min_child_weight": 68.932334,
            "subsample": 0.865863,
            "colsample_bytree": 0.838464,
            "reg_alpha": 23.992931,
            "reg_lambda": 23.304447,
            "gamma": 1.349617,
            "half_life_days": None,
            "use_all_features": True,
            "best_n_estimators": 203,
        },
        "total_points": {
            "learning_rate": 0.018067,
            "max_depth": 5,
            "min_child_weight": 108.747579,
            "subsample": 0.772409,
            "colsample_bytree": 0.692789,
            "reg_alpha": 1.883232,
            "reg_lambda": 2.603234,
            "gamma": 2.539413,
            "half_life_days": 730,
            "use_all_features": True,
            "best_n_estimators": 239,
        },
        "home_points": {
            "learning_rate": 0.013367,
            "max_depth": 4,
            "min_child_weight": 137.58147,
            "subsample": 0.636294,
            "colsample_bytree": 0.547016,
            "reg_alpha": 0.196179,
            "reg_lambda": 31.234511,
            "gamma": 4.683805,
            "half_life_days": None,
            "use_all_features": True,
            "best_n_estimators": 399,
        },
        "away_points": {
            "learning_rate": 0.008061,
            "max_depth": 3,
            "min_child_weight": 99.708442,
            "subsample": 0.837998,
            "colsample_bytree": 0.438139,
            "reg_alpha": 13.46317,
            "reg_lambda": 1.130745,
            "gamma": 5.203575,
            "half_life_days": 1460,
            "use_all_features": True,
            "best_n_estimators": 869,
        },
    },
    "catboost": {
        "winner": {
            "learning_rate": 0.013591,
            "depth": 5,
            "l2_leaf_reg": 37.173496,
            "random_strength": 1.64208,
            "bagging_temperature": 0.061251,
            "rsm": 0.589351,
            "half_life_days": None,
            "use_all_features": False,
            "best_n_estimators": 472,
        },
        "spread": {
            "learning_rate": 0.031555,
            "depth": 4,
            "l2_leaf_reg": 16.666578,
            "random_strength": 2.474273,
            "bagging_temperature": 0.39957,
            "rsm": 0.702468,
            "half_life_days": None,
            "use_all_features": True,
            "best_n_estimators": 380,
        },
        "total_points": {
            "learning_rate": 0.031392,
            "depth": 5,
            "l2_leaf_reg": 4.978028,
            "random_strength": 2.289979,
            "bagging_temperature": 0.439088,
            "rsm": 0.475602,
            "half_life_days": 730,
            "use_all_features": False,
            "best_n_estimators": 284,
        },
        "home_points": {
            "learning_rate": 0.031235,
            "depth": 4,
            "l2_leaf_reg": 13.755231,
            "random_strength": 4.674345,
            "bagging_temperature": 1.272518,
            "rsm": 0.896727,
            "half_life_days": None,
            "use_all_features": True,
            "best_n_estimators": 374,
        },
        "away_points": {
            "learning_rate": 0.017922,
            "depth": 5,
            "l2_leaf_reg": 3.079844,
            "random_strength": 4.280694,
            "bagging_temperature": 1.625938,
            "rsm": 0.716052,
            "half_life_days": 1460,
            "use_all_features": True,
            "best_n_estimators": 746,
        },
    },
}

_MARKET_TO_PRED_KEY: dict[str, str] = {
    "winner": "p_home_win",
    "spread": "mu_margin",
    "total_points": "mu_total",
    "home_points": "mu_home",
    "away_points": "mu_away",
}


def compute_time_decay_weights(dates: pd.Series, half_life_days: float | None) -> np.ndarray | None:
    """Pesos exponenciales de decaimiento temporal normalizados a media 1.0."""
    if half_life_days is None:
        return None
    dt = pd.to_datetime(dates)
    age_days = (dt.max() - dt).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    w = np.power(0.5, np.maximum(age_days, 0.0) / float(half_life_days))
    return w / np.mean(w)


def fit_predict_tuned_nba_model(
    family: str,
    event_dates_train: pd.Series,
    X_train: pd.DataFrame,
    y_train: dict[str, np.ndarray],
    X_test: pd.DataFrame,
    markets: set[str] | None = None,
    tuned_params: dict[str, dict[str, Any]] | None = None,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Entrena únicamente los mercados activos de una familia con sus parámetros Optuna TPE."""
    fam = family.lower()
    cfg = tuned_params if tuned_params is not None else NBA_TUNED_PARAMS[fam]
    active_markets = markets if markets is not None else set(NBA_TARGETS.keys())
    small_sample = len(X_train) < 300

    out: dict[str, np.ndarray] = {}
    for market, target_key in NBA_TARGETS.items():
        if market not in active_markets:
            continue
        p = dict(cfg[market])
        use_all = bool(p.get("use_all_features", False))
        cols = (
            [c for c in ALL_NBA_FEATURE_COLS if c in X_train.columns]
            if use_all
            else _resolve_market_cols(X_train, market, None)
        )
        w_tr = compute_time_decay_weights(event_dates_train, p.get("half_life_days"))
        task = "classification" if market == "winner" else "regression"

        if fam == "linear":
            if task == "classification":
                est = LogisticRegression(C=float(p["C"]), max_iter=1000, random_state=random_state)
            elif p.get("est_type", "ridge") == "huber":
                est = HuberRegressor(
                    alpha=float(p["alpha"]),
                    epsilon=float(p.get("epsilon", 2.0)),
                    max_iter=500,
                )
            else:
                est = Ridge(alpha=float(p["alpha"]))

            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("est", est),
                ]
            )
            fit_kw = {"est__sample_weight": w_tr} if w_tr is not None else {}
            pipe.fit(X_train[cols], y_train[target_key], **fit_kw)
            pred = (
                clip_probs(pipe.predict_proba(X_test[cols])[:, 1])
                if task == "classification"
                else pipe.predict(X_test[cols]).astype(np.float64)
            )
        else:
            est_params: dict[str, Any] = {}
            if fam == "lightgbm":
                est_params = {
                    "n_estimators": min(120, int(p["best_n_estimators"])) if small_sample else int(p["best_n_estimators"]),
                    "learning_rate": float(p["learning_rate"]),
                    "num_leaves": int(p["num_leaves"]),
                    "max_depth": int(p["max_depth"]),
                    "min_child_samples": max(5, min(int(p["min_child_samples"]), len(X_train) // 5)) if small_sample else int(p["min_child_samples"]),
                    "subsample": float(p["subsample"]),
                    "colsample_bytree": float(p["colsample_bytree"]),
                    "reg_alpha": float(p["reg_alpha"]),
                    "reg_lambda": float(p["reg_lambda"]),
                }
            elif fam == "xgboost":
                est_params = {
                    "n_estimators": min(120, int(p["best_n_estimators"])) if small_sample else int(p["best_n_estimators"]),
                    "learning_rate": float(p["learning_rate"]),
                    "max_depth": int(p["max_depth"]),
                    "min_child_weight": min(5.0, float(p["min_child_weight"])) if small_sample else float(p["min_child_weight"]),
                    "subsample": float(p["subsample"]),
                    "colsample_bytree": float(p["colsample_bytree"]),
                    "reg_alpha": float(p["reg_alpha"]),
                    "reg_lambda": float(p["reg_lambda"]),
                    "gamma": float(p["gamma"]),
                }
            elif fam == "catboost":
                est_params = {
                    "iterations": min(120, int(p["best_n_estimators"])) if small_sample else int(p["best_n_estimators"]),
                    "learning_rate": float(p["learning_rate"]),
                    "depth": int(p["depth"]),
                    "l2_leaf_reg": float(p["l2_leaf_reg"]),
                    "random_strength": float(p["random_strength"]),
                    "bagging_temperature": float(p["bagging_temperature"]),
                    "rsm": float(p["rsm"]),
                }

            est = _build_gbdt_estimators(fam, task, params_override=est_params, random_state=random_state)
            est.fit(X_train[cols], y_train[target_key], sample_weight=w_tr)
            pred = (
                clip_probs(est.predict_proba(X_test[cols])[:, 1])
                if task == "classification"
                else est.predict(X_test[cols]).astype(np.float64)
            )

        out[_MARKET_TO_PRED_KEY[market]] = pred

    return out


def blend_nba_market_predictions(
    preds_by_model: dict[str, dict[str, np.ndarray]],
    weights_by_market: dict[str, dict[str, float]],
    margin_weight: float = 0.5,
    total_weight: float = 0.5,
    alpha_win_blend: float = 0.5,
    sigma_margin: float = 14.5,
) -> dict[str, np.ndarray]:
    """Combina modelos con pesos especializados por mercado + reconciliación calibrada."""
    def _combine_market(market: str) -> np.ndarray:
        pred_key = _MARKET_TO_PRED_KEY[market]
        wmap = {m: float(w) for m, w in weights_by_market[market].items() if float(w) > 0.0 and m in preds_by_model}
        if not wmap:
            raise ValueError(f"Sin modelos activos para mercado '{market}'.")
        tot_w = sum(wmap.values())
        acc = sum((w / tot_w) * np.asarray(preds_by_model[m][pred_key], dtype=np.float64) for m, w in wmap.items())
        return acc

    p_clf = clip_probs(_combine_market("winner"))
    mu_margin_raw = _combine_market("spread")
    mu_total_raw = _combine_market("total_points")
    mu_home_raw = _combine_market("home_points")
    mu_away_raw = _combine_market("away_points")

    mu_home, mu_away, mu_margin, mu_total = reconcile_nba_point_predictions(
        mu_home_raw,
        mu_away_raw,
        mu_margin_raw,
        mu_total_raw,
        margin_weight=margin_weight,
        total_weight=total_weight,
    )
    p_cdf = clip_probs(norm.cdf(mu_margin / max(float(sigma_margin), 1.0)))
    alpha = float(np.clip(alpha_win_blend, 0.0, 1.0))
    p_home_win = clip_probs(alpha * p_clf + (1.0 - alpha) * p_cdf)

    return {
        "p_home_win": p_home_win,
        "mu_margin": mu_margin,
        "mu_total": mu_total,
        "mu_home": mu_home,
        "mu_away": mu_away,
    }
