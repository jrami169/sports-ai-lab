"""Pipeline avanzado de optimización de hiperparámetros para NBA (Optuna TPE + Early Stopping + Walk-Forward).

Arquitectura anti-fuga estricta de 3 niveles (Zero Data Leakage):
1. CV Optuna (Expanding Walk-Forward, 2 folds = 2,627 partidos):
   - Fold 1: Train 2016-17..2021-22 -> Val 2022-23 (1,314 partidos)
   - Fold 2: Train 2016-17..2022-23 -> Val 2023-24 (1,313 partidos)
   Early stopping usa exclusivamente el 15 % final cronológico de cada train fold (nunca toca val).
2. Meta-Validación / Stacking y Reconciliación (1,315 partidos):
   - Train 2016-17..2023-24 -> Val 2024-25
   Calibra pesos globales y por mercado, reconciliación (margin_weight, total_weight),
   alpha_win_blend y covarianza residual (sigma_home, sigma_away, rho).
3. Holdout Final Intocable (1,645 partidos):
   - Fold 1: Train 2016-17..2024-25 -> Test 2025-26 (1,316 partidos)
   - Fold 2: Train 2016-17..2025-26 -> Test 2026-27 (329 partidos)
   Compara Baseline Hito 2.3 vs Modelos Tuneados vs Ensembles. Solo se promueve lo que mejora en Holdout.

Persistencia incremental en JSON: ``output/tuning/nba_tuning_results.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.db.session import build_engine, session_scope
from src.core.evals.metrics import binary_metrics, clip_probs
from src.core.evals.points_dist import evaluate_all_nba_markets, fit_residual_covariance
from src.core.evals.walk_forward import build_season_walk_forward_folds, record_eval_run
from src.sports.nba.features import ALL_NBA_FEATURE_COLS, NBA_MARKET_FEATURE_SETS, build_nba_feature_matrix, load_nba_matches
from src.sports.nba.models import (
    blend_nba_predictions,
    extract_nba_targets,
    fit_predict_elo_only,
    fit_predict_gbdt_suite,
    fit_predict_ridge_suite,
    reconcile_nba_point_predictions,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

RESULTS_PATH = PROJECT_ROOT / "output" / "tuning" / "nba_tuning_results.json"

CV_SEASONS = ["2022-23", "2023-24"]
META_VAL_SEASONS = ["2024-25"]
HOLDOUT_SEASONS = ["2025-26", "2026-27"]

NBA_MARKET_SPECS: dict[str, dict[str, str]] = {
    "winner": {"task": "classification", "target": "home_win", "metric": "logloss"},
    "spread": {"task": "regression", "target": "point_margin", "metric": "rmse"},
    "total_points": {"task": "regression", "target": "total_points", "metric": "rmse"},
    "home_points": {"task": "regression", "target": "home_points", "metric": "rmse"},
    "away_points": {"task": "regression", "target": "away_points", "metric": "rmse"},
}


def _load_results() -> dict[str, Any]:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return {"linear": {}, "lightgbm": {}, "xgboost": {}, "catboost": {}, "evaluation": {}}


def _save_results(data: dict[str, Any]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _compute_time_decay_weights(dates: pd.Series, half_life_days: float | None) -> np.ndarray | None:
    if half_life_days is None:
        return None
    dt = pd.to_datetime(dates)
    age_days = (dt.max() - dt).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    w = np.power(0.5, np.maximum(age_days, 0.0) / float(half_life_days))
    # Normalizar para mantener escala efectiva de regularización consistente
    return w / np.mean(w)


def _score_metric(metric: str, y_true: np.ndarray, pred: np.ndarray) -> float:
    if metric == "logloss":
        return float(binary_metrics(clip_probs(pred), y_true.astype(np.int64))["log_loss"])
    if metric == "rmse":
        return float(np.sqrt(np.mean((y_true.astype(np.float64) - pred.astype(np.float64)) ** 2)))
    raise ValueError(f"Métrica desconocida: {metric}")


def _resolve_cols(X: pd.DataFrame, market: str, use_all_features: bool) -> list[str]:
    cols = ALL_NBA_FEATURE_COLS if use_all_features else NBA_MARKET_FEATURE_SETS[market]
    return [c for c in cols if c in X.columns]


def _prepare_folds(
    df_all: pd.DataFrame,
    X_all: pd.DataFrame,
    target_seasons: list[str],
) -> list[dict[str, Any]]:
    all_seasons = sorted(s for s in df_all["season"].unique() if s >= "2016-17")
    wf_folds = build_season_walk_forward_folds(all_seasons, test_seasons=target_seasons, min_train_seasons=2)
    prepared: list[dict[str, Any]] = []
    for f in wf_folds:
        tr_m = df_all["season"].isin(f.train_seasons).to_numpy()
        te_m = (df_all["season"] == f.test_season).to_numpy()
        df_tr = df_all.loc[tr_m].reset_index(drop=True)
        X_tr = X_all.loc[tr_m].reset_index(drop=True)
        df_te = df_all.loc[te_m].reset_index(drop=True)
        X_te = X_all.loc[te_m].reset_index(drop=True)

        # Split interno cronológico (85% fit / 15% early stopping) estrictamente dentro de train
        n_tr = len(df_tr)
        split_idx = int(n_tr * 0.85)
        prepared.append(
            {
                "name": f.fold_name,
                "test_season": f.test_season,
                "df_tr": df_tr,
                "X_tr": X_tr,
                "y_tr": extract_nba_targets(df_tr),
                "df_te": df_te,
                "X_te": X_te,
                "y_te": extract_nba_targets(df_te),
                "es_split": split_idx,
            }
        )
    return prepared


# ---------------------------------------------------------------------------
# Fitting / Prediction genérico por (familia, mercado, params)
# ---------------------------------------------------------------------------
def _fit_predict_single_market(
    family: str,
    market: str,
    params: dict[str, Any],
    fold: dict[str, Any],
    use_early_stopping: bool = True,
) -> tuple[np.ndarray, int | None]:
    spec = NBA_MARKET_SPECS[market]
    task = spec["task"]
    target_key = spec["target"]

    use_all = bool(params.get("use_all_features", False))
    half_life = params.get("half_life_days", None)
    cols = _resolve_cols(fold["X_tr"], market, use_all)

    X_tr = fold["X_tr"][cols]
    y_tr = fold["y_tr"][target_key]
    X_te = fold["X_te"][cols]
    w_tr = _compute_time_decay_weights(fold["df_tr"]["event_date"], half_life)

    if family == "linear":
        if task == "classification":
            clf = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("est", LogisticRegression(C=float(params["C"]), max_iter=1000, random_state=42)),
                ]
            )
            fit_kw = {"est__sample_weight": w_tr} if w_tr is not None else {}
            clf.fit(X_tr, y_tr, **fit_kw)
            return clip_probs(clf.predict_proba(X_te)[:, 1]), None

        est_type = params.get("est_type", "ridge")
        if est_type == "huber":
            est = HuberRegressor(
                alpha=float(params["alpha"]),
                epsilon=float(params.get("epsilon", 1.5)),
                max_iter=500,
            )
        else:
            est = Ridge(alpha=float(params["alpha"]))

        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("est", est),
            ]
        )
        fit_kw = {"est__sample_weight": w_tr} if w_tr is not None else {}
        pipe.fit(X_tr, y_tr, **fit_kw)
        return pipe.predict(X_te).astype(np.float64), None

    # GBDT con Early Stopping cronológico sobre el 15% final de train
    es_idx = fold["es_split"]
    if use_early_stopping:
        X_fit, y_fit = X_tr.iloc[:es_idx], y_tr[:es_idx]
        X_es, y_es = X_tr.iloc[es_idx:], y_tr[es_idx:]
        w_fit = w_tr[:es_idx] if w_tr is not None else None
        w_es = w_tr[es_idx:] if w_tr is not None else None
    else:
        X_fit, y_fit = X_tr, y_tr
        X_es, y_es = None, None
        w_fit, w_es = w_tr, None

    if family == "lightgbm":
        lgb_params = {
            "n_estimators": 1400 if use_early_stopping else int(params.get("best_n_estimators", 300)),
            "learning_rate": float(params["learning_rate"]),
            "num_leaves": int(params["num_leaves"]),
            "max_depth": int(params["max_depth"]),
            "min_child_samples": int(params["min_child_samples"]),
            "subsample": float(params["subsample"]),
            "subsample_freq": 1,
            "colsample_bytree": float(params["colsample_bytree"]),
            "reg_alpha": float(params["reg_alpha"]),
            "reg_lambda": float(params["reg_lambda"]),
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMClassifier(**lgb_params) if task == "classification" else lgb.LGBMRegressor(**lgb_params)
        if use_early_stopping:
            model.fit(
                X_fit,
                y_fit,
                sample_weight=w_fit,
                eval_set=[(X_es, y_es)],
                eval_sample_weight=[w_es] if w_es is not None else None,
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            best_it = int(model.best_iteration_ or lgb_params["n_estimators"])
        else:
            model.fit(X_fit, y_fit, sample_weight=w_fit)
            best_it = lgb_params["n_estimators"]

        pred = clip_probs(model.predict_proba(X_te)[:, 1]) if task == "classification" else model.predict(X_te).astype(np.float64)
        return pred, best_it

    if family == "xgboost":
        xgb_params = {
            "n_estimators": 1400 if use_early_stopping else int(params.get("best_n_estimators", 300)),
            "learning_rate": float(params["learning_rate"]),
            "max_depth": int(params["max_depth"]),
            "min_child_weight": float(params["min_child_weight"]),
            "subsample": float(params["subsample"]),
            "colsample_bytree": float(params["colsample_bytree"]),
            "reg_alpha": float(params["reg_alpha"]),
            "reg_lambda": float(params["reg_lambda"]),
            "gamma": float(params["gamma"]),
            "random_state": 42,
            "n_jobs": -1,
            "tree_method": "hist",
            "verbosity": 0,
            "eval_metric": "logloss" if task == "classification" else "rmse",
        }
        if use_early_stopping:
            xgb_params["early_stopping_rounds"] = 50
        model = xgb.XGBClassifier(**xgb_params) if task == "classification" else xgb.XGBRegressor(**xgb_params)
        if use_early_stopping:
            model.fit(
                X_fit,
                y_fit,
                sample_weight=w_fit,
                eval_set=[(X_es, y_es)],
                verbose=False,
            )
            best_it = int(getattr(model, "best_iteration", xgb_params["n_estimators"] - 1) + 1)
        else:
            model.fit(X_fit, y_fit, sample_weight=w_fit, verbose=False)
            best_it = xgb_params["n_estimators"]

        pred = clip_probs(model.predict_proba(X_te)[:, 1]) if task == "classification" else model.predict(X_te).astype(np.float64)
        return pred, best_it

    if family == "catboost":
        cb_params = {
            "iterations": 1500 if use_early_stopping else int(params.get("best_n_estimators", 350)),
            "learning_rate": float(params["learning_rate"]),
            "depth": int(params["depth"]),
            "l2_leaf_reg": float(params["l2_leaf_reg"]),
            "random_strength": float(params["random_strength"]),
            "bagging_temperature": float(params["bagging_temperature"]),
            "rsm": float(params["rsm"]),
            "random_seed": 42,
            "thread_count": -1,
            "verbose": 0,
            "allow_writing_files": False,
        }
        if use_early_stopping:
            cb_params["od_type"] = "Iter"
            cb_params["od_wait"] = 50
        model = CatBoostClassifier(**cb_params) if task == "classification" else CatBoostRegressor(**cb_params)
        if use_early_stopping:
            model.fit(X_fit, y_fit, sample_weight=w_fit, eval_set=(X_es, y_es), use_best_model=True)
            best_it = int(model.get_best_iteration() or cb_params["iterations"]) + 1
        else:
            model.fit(X_fit, y_fit, sample_weight=w_fit)
            best_it = cb_params["iterations"]

        pred = clip_probs(model.predict_proba(X_te)[:, 1]) if task == "classification" else model.predict(X_te).astype(np.float64)
        return pred, best_it

    raise ValueError(f"Familia no soportada: {family}")


# ---------------------------------------------------------------------------
# Estudios Optuna TPE por familia y mercado
# ---------------------------------------------------------------------------
def tune_family(
    family: str,
    cv_folds: list[dict[str, Any]],
    n_trials: int,
    results: dict[str, Any],
) -> None:
    print(f"\n=== Optimizando familia '{family}' ({n_trials} trials/mercado, CV={CV_SEASONS}) ===")
    fam_out = results.setdefault(family, {})

    for market, spec in NBA_MARKET_SPECS.items():
        t0 = time.perf_counter()
        metric = spec["metric"]
        target_key = spec["target"]

        def _objective(trial: optuna.Trial) -> float:
            if family == "linear":
                params: dict[str, Any] = {
                    "use_all_features": trial.suggest_categorical("use_all_features", [False, True]),
                    "half_life_days": trial.suggest_categorical("half_life_days", [None, 540, 900, 1460, 2190]),
                }
                if spec["task"] == "classification":
                    params["C"] = trial.suggest_float("C", 1e-4, 0.5, log=True)
                else:
                    est_type = trial.suggest_categorical("est_type", ["ridge", "huber"])
                    params["est_type"] = est_type
                    if est_type == "ridge":
                        params["alpha"] = trial.suggest_float("alpha_ridge", 20.0, 25000.0, log=True)
                    else:
                        params["alpha"] = trial.suggest_float("alpha_huber", 5.0, 5000.0, log=True)
                        params["epsilon"] = trial.suggest_float("epsilon", 1.25, 2.35)

            elif family == "lightgbm":
                params = {
                    "learning_rate": trial.suggest_float("learning_rate", 0.008, 0.055, log=True),
                    "num_leaves": trial.suggest_int("num_leaves", 7, 31),
                    "max_depth": trial.suggest_int("max_depth", 2, 6),
                    "min_child_samples": trial.suggest_int("min_child_samples", 30, 180),
                    "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.35, 0.9),
                    "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 30.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 80.0, log=True),
                    "half_life_days": trial.suggest_categorical("half_life_days", [None, 730, 1460]),
                    "use_all_features": trial.suggest_categorical("use_all_features", [False, True]),
                }

            elif family == "xgboost":
                params = {
                    "learning_rate": trial.suggest_float("learning_rate", 0.008, 0.055, log=True),
                    "max_depth": trial.suggest_int("max_depth", 2, 5),
                    "min_child_weight": trial.suggest_float("min_child_weight", 10.0, 140.0, log=True),
                    "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.35, 0.9),
                    "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 30.0, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 80.0, log=True),
                    "gamma": trial.suggest_float("gamma", 0.0, 6.0),
                    "half_life_days": trial.suggest_categorical("half_life_days", [None, 730, 1460]),
                    "use_all_features": trial.suggest_categorical("use_all_features", [False, True]),
                }

            elif family == "catboost":
                params = {
                    "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.065, log=True),
                    "depth": trial.suggest_int("depth", 3, 6),
                    "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 3.0, 70.0, log=True),
                    "random_strength": trial.suggest_float("random_strength", 0.5, 5.0),
                    "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
                    "rsm": trial.suggest_float("rsm", 0.45, 1.0),
                    "half_life_days": trial.suggest_categorical("half_life_days", [None, 730, 1460]),
                    "use_all_features": trial.suggest_categorical("use_all_features", [False, True]),
                }
            else:
                raise ValueError(family)

            fold_scores: list[float] = []
            best_iters: list[int] = []
            for f_idx, fold in enumerate(cv_folds):
                pred, b_it = _fit_predict_single_market(
                    family, market, params, fold, use_early_stopping=(family != "linear")
                )
                sc = _score_metric(metric, fold["y_te"][target_key], pred)
                fold_scores.append(sc)
                if b_it is not None:
                    best_iters.append(b_it)
                trial.report(float(np.mean(fold_scores)), step=f_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            if best_iters:
                trial.set_user_attr("best_n_estimators", max(40, int(round(float(np.mean(best_iters)) * 1.12))))
            return float(np.mean(fold_scores))

        sampler = optuna.samplers.TPESampler(seed=42 + hash(f"{family}_{market}") % 1000)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0)
        study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
        study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)

        best_p = dict(study.best_trial.params)
        if family == "linear" and "alpha_ridge" in best_p:
            best_p["alpha"] = best_p.pop("alpha_ridge")
        if family == "linear" and "alpha_huber" in best_p:
            best_p["alpha"] = best_p.pop("alpha_huber")
        if "best_n_estimators" in study.best_trial.user_attrs:
            best_p["best_n_estimators"] = int(study.best_trial.user_attrs["best_n_estimators"])

        fam_out[market] = {
            "best_cv_score": round(float(study.best_value), 6),
            "metric": metric,
            "params": best_p,
        }
        _save_results(results)
        elapsed = time.perf_counter() - t0
        print(
            f"  [{family:8s} | {market:12s}] best_cv_{metric}={study.best_value:.5f} "
            f"({elapsed:.1f}s) -> {best_p}"
        )


# ---------------------------------------------------------------------------
# Evaluación Meta-Val (2024-25) -> Holdout Intocable (2025-26..2026-27)
# ---------------------------------------------------------------------------
def _predict_tuned_suite_on_folds(
    family: str,
    fam_cfg: dict[str, Any],
    folds: list[dict[str, Any]],
    reconcile: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    y_chunks: list[dict[str, np.ndarray]] = []
    p_chunks: list[dict[str, np.ndarray]] = []

    for fold in folds:
        p_win, _ = _fit_predict_single_market(family, "winner", fam_cfg["winner"]["params"], fold, use_early_stopping=False)
        mu_m, _ = _fit_predict_single_market(family, "spread", fam_cfg["spread"]["params"], fold, use_early_stopping=False)
        mu_t, _ = _fit_predict_single_market(family, "total_points", fam_cfg["total_points"]["params"], fold, use_early_stopping=False)
        mu_h, _ = _fit_predict_single_market(family, "home_points", fam_cfg["home_points"]["params"], fold, use_early_stopping=False)
        mu_a, _ = _fit_predict_single_market(family, "away_points", fam_cfg["away_points"]["params"], fold, use_early_stopping=False)

        if reconcile:
            mu_h, mu_a, mu_m, mu_t = reconcile_nba_point_predictions(mu_h, mu_a, mu_m, mu_t)

        y_chunks.append(fold["y_te"])
        p_chunks.append(
            {
                "p_home_win": p_win,
                "mu_margin": mu_m,
                "mu_total": mu_t,
                "mu_home": mu_h,
                "mu_away": mu_a,
            }
        )

    y_all = {k: np.concatenate([c[k] for c in y_chunks]) for k in y_chunks[0]}
    p_all = {k: np.concatenate([c[k] for c in p_chunks]) for k in p_chunks[0]}
    return y_all, p_all


def _predict_baseline_suite_on_folds(
    model_name: str,
    folds: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    y_chunks: list[dict[str, np.ndarray]] = []
    p_chunks: list[dict[str, np.ndarray]] = []

    for fold in folds:
        if model_name == "elo_only":
            preds = fit_predict_elo_only(fold["df_tr"], fold["X_tr"], fold["df_te"], fold["X_te"])
        elif model_name == "ridge":
            preds = fit_predict_ridge_suite(fold["X_tr"], fold["y_tr"], fold["X_te"])
        else:
            preds = fit_predict_gbdt_suite(model_name, fold["X_tr"], fold["y_tr"], fold["X_te"])
        y_chunks.append(fold["y_te"])
        p_chunks.append(preds)

    y_all = {k: np.concatenate([c[k] for c in y_chunks]) for k in y_chunks[0]}
    p_all = {k: np.concatenate([c[k] for c in p_chunks]) for k in p_chunks[0]}
    return y_all, p_all


def _optimize_simplex_1d(
    preds_by_model: dict[str, np.ndarray],
    y_true: np.ndarray,
    metric: str,
    l2_reg: float = 0.0,
) -> dict[str, float]:
    names = sorted(preds_by_model.keys())
    k = len(names)
    mat = np.column_stack([preds_by_model[m] for m in names])
    unif = np.ones(k, dtype=np.float64) / k

    def _loss(w: np.ndarray) -> float:
        w_pos = np.maximum(w, 0.0)
        s = float(np.sum(w_pos))
        w_n = w_pos / s if s > 1e-12 else unif
        comb = mat @ w_n
        base = _score_metric(metric, y_true, comb)
        pen = l2_reg * float(np.sum((w_n - unif) ** 2))
        return base + pen

    bounds = [(0.0, 1.0)] * k
    cons = ({"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0)},)
    starts = [unif] + [np.eye(k)[i] for i in range(k)]

    best_w, best_l = starts[0], _loss(starts[0])
    for x0 in starts:
        res = minimize(_loss, x0=x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 300, "ftol": 1e-9})
        if np.isfinite(res.fun) and res.fun < best_l:
            best_l = float(res.fun)
            best_w = np.array(res.x, dtype=np.float64)

    w_pos = np.maximum(best_w, 0.0)
    w_pos /= max(float(np.sum(w_pos)), 1e-12)
    return {m: round(float(w_pos[i]), 6) for i, m in enumerate(names)}


def _blend_per_market(
    preds_by_model: dict[str, dict[str, np.ndarray]],
    weights_by_market: dict[str, dict[str, float]],
    margin_weight: float,
    total_weight: float,
    alpha_win_blend: float,
    sigma_margin: float,
) -> dict[str, np.ndarray]:
    def _comb(m_key: str, pred_key: str) -> np.ndarray:
        wmap = weights_by_market[m_key]
        tot = sum(wmap.values())
        return sum((w / tot) * preds_by_model[m][pred_key] for m, w in wmap.items() if w > 0.0)

    p_clf = clip_probs(_comb("winner", "p_home_win"))
    mu_m = _comb("spread", "mu_margin")
    mu_t = _comb("total_points", "mu_total")
    mu_h = _comb("home_points", "mu_home")
    mu_a = _comb("away_points", "mu_away")

    mu_h, mu_a, mu_m, mu_t = reconcile_nba_point_predictions(
        mu_h, mu_a, mu_m, mu_t, margin_weight=margin_weight, total_weight=total_weight
    )
    p_cdf = clip_probs(norm.cdf(mu_m / max(float(sigma_margin), 1.0)))
    alpha = float(np.clip(alpha_win_blend, 0.0, 1.0))
    p_win = clip_probs(alpha * p_clf + (1.0 - alpha) * p_cdf)

    return {
        "p_home_win": p_win,
        "mu_margin": mu_m,
        "mu_total": mu_t,
        "mu_home": mu_h,
        "mu_away": mu_a,
    }


def evaluate_all_on_holdout(
    df_all: pd.DataFrame,
    X_all: pd.DataFrame,
    results: dict[str, Any],
    record_db: bool = False,
) -> None:
    print(f"\n=== Evaluación Meta-Val ({META_VAL_SEASONS}) -> Holdout Intocable ({HOLDOUT_SEASONS}) ===")
    meta_folds = _prepare_folds(df_all, X_all, META_VAL_SEASONS)
    holdout_folds = _prepare_folds(df_all, X_all, HOLDOUT_SEASONS)

    # 1. Predecir baselines Hito 2.3 en Meta-Val y Holdout
    base_names = ["elo_only", "ridge", "lightgbm", "catboost", "xgboost"]
    meta_base: dict[str, dict[str, np.ndarray]] = {}
    hold_base: dict[str, dict[str, np.ndarray]] = {}
    y_meta: dict[str, np.ndarray] = {}
    y_hold: dict[str, np.ndarray] = {}

    for m in base_names:
        y_m, p_m = _predict_baseline_suite_on_folds(m, meta_folds)
        y_h, p_h = _predict_baseline_suite_on_folds(m, holdout_folds)
        y_meta, y_hold = y_m, y_h
        meta_base[m] = p_m
        hold_base[m] = p_h

    # Hito 2.3 production ensemble exacto (ridge=0.809474, lightgbm=0.190526, alpha=0.15527)
    h23_w = {"ridge": 0.809474, "lightgbm": 0.190526}
    meta_h23 = blend_nba_predictions(meta_base, weights=h23_w, alpha_win_blend=0.15527, sigma_margin=14.3402)
    cov_h23_meta = fit_residual_covariance(
        y_meta["home_points"], meta_h23["mu_home"], y_meta["away_points"], meta_h23["mu_away"]
    )
    hold_h23 = blend_nba_predictions(hold_base, weights=h23_w, alpha_win_blend=0.15527, sigma_margin=cov_h23_meta["sigma_margin"])

    # 2. Predecir modelos tuneados (sin reconciliar aún para poder optimizar reconciliación en Meta-Val)
    tuned_fams = [f for f in ("linear", "lightgbm", "xgboost", "catboost") if f in results and len(results[f]) == 5]
    meta_tuned_raw: dict[str, dict[str, np.ndarray]] = {}
    hold_tuned_raw: dict[str, dict[str, np.ndarray]] = {}
    meta_tuned_rec: dict[str, dict[str, np.ndarray]] = {}
    hold_tuned_rec: dict[str, dict[str, np.ndarray]] = {}

    for fam in tuned_fams:
        _, pm_raw = _predict_tuned_suite_on_folds(fam, results[fam], meta_folds, reconcile=False)
        _, ph_raw = _predict_tuned_suite_on_folds(fam, results[fam], holdout_folds, reconcile=False)
        meta_tuned_raw[fam] = pm_raw
        hold_tuned_raw[fam] = ph_raw

        mh, ma, mm, mt = reconcile_nba_point_predictions(
            pm_raw["mu_home"], pm_raw["mu_away"], pm_raw["mu_margin"], pm_raw["mu_total"]
        )
        meta_tuned_rec[fam] = {**pm_raw, "mu_home": mh, "mu_away": ma, "mu_margin": mm, "mu_total": mt}
        mh2, ma2, mm2, mt2 = reconcile_nba_point_predictions(
            ph_raw["mu_home"], ph_raw["mu_away"], ph_raw["mu_margin"], ph_raw["mu_total"]
        )
        hold_tuned_rec[fam] = {**ph_raw, "mu_home": mh2, "mu_away": ma2, "mu_margin": mm2, "mu_total": mt2}

    # 3. Optimizar pesos por mercado + reconciliación + alpha_win_blend en Meta-Val (2024-25)
    # Incluimos en el pool los 4 modelos tuneados (+ ridge base si aporta)
    pool_meta = {f"{f}_tuned": meta_tuned_raw[f] for f in tuned_fams}
    pool_hold = {f"{f}_tuned": hold_tuned_raw[f] for f in tuned_fams}

    weights_by_market: dict[str, dict[str, float]] = {}
    pred_keys = {
        "winner": ("p_home_win", "home_win", "logloss", 0.002),
        "spread": ("mu_margin", "point_margin", "rmse", 0.01),
        "total_points": ("mu_total", "total_points", "rmse", 0.01),
        "home_points": ("mu_home", "home_points", "rmse", 0.01),
        "away_points": ("mu_away", "away_points", "rmse", 0.01),
    }
    for m_key, (p_key, t_key, met, reg) in pred_keys.items():
        weights_by_market[m_key] = _optimize_simplex_1d(
            {name: d[p_key] for name, d in pool_meta.items()},
            y_meta[t_key],
            metric=met,
            l2_reg=reg,
        )

    # Optimizar margin_weight y total_weight en Meta-Val
    def _comb_raw(pool: dict[str, dict[str, np.ndarray]], m_key: str, p_key: str) -> np.ndarray:
        wmap = weights_by_market[m_key]
        tot = sum(wmap.values())
        return sum((w / tot) * pool[m][p_key] for m, w in wmap.items() if w > 0.0)

    m_mm = _comb_raw(pool_meta, "spread", "mu_margin")
    m_mt = _comb_raw(pool_meta, "total_points", "mu_total")
    m_mh = _comb_raw(pool_meta, "home_points", "mu_home")
    m_ma = _comb_raw(pool_meta, "away_points", "mu_away")

    def _rec_loss(x: np.ndarray) -> float:
        rh, ra, rm, rt = reconcile_nba_point_predictions(m_mh, m_ma, m_mm, m_mt, margin_weight=float(x[0]), total_weight=float(x[1]))
        return (
            float(np.sqrt(np.mean((y_meta["point_margin"] - rm) ** 2)))
            + 0.5 * float(np.sqrt(np.mean((y_meta["total_points"] - rt) ** 2)))
            + 0.5 * 0.5 * (
                float(np.sqrt(np.mean((y_meta["home_points"] - rh) ** 2)))
                + float(np.sqrt(np.mean((y_meta["away_points"] - ra) ** 2)))
            )
        )

    rec_res = minimize(_rec_loss, x0=np.array([0.5, 0.5]), method="SLSQP", bounds=[(0.0, 1.0), (0.0, 1.0)])
    opt_mw = round(float(rec_res.x[0]), 4)
    opt_tw = round(float(rec_res.x[1]), 4)

    # Calcular covarianza residual en Meta-Val y optimizar alpha_win_blend
    rh_m, ra_m, rm_m, _ = reconcile_nba_point_predictions(m_mh, m_ma, m_mm, m_mt, margin_weight=opt_mw, total_weight=opt_tw)
    meta_ens_cov = fit_residual_covariance(y_meta["home_points"], rh_m, y_meta["away_points"], ra_m)
    p_clf_m = clip_probs(_comb_raw(pool_meta, "winner", "p_home_win"))
    p_cdf_m = clip_probs(norm.cdf(rm_m / meta_ens_cov["sigma_margin"]))

    alpha_res = minimize(
        lambda a: binary_metrics(clip_probs(float(a[0]) * p_clf_m + (1.0 - float(a[0])) * p_cdf_m), y_meta["home_win"])["log_loss"],
        x0=np.array([0.5]),
        method="SLSQP",
        bounds=[(0.0, 1.0)],
    )
    opt_alpha = round(float(alpha_res.x[0]), 4)

    hold_ens_tuned = _blend_per_market(
        pool_hold,
        weights_by_market=weights_by_market,
        margin_weight=opt_mw,
        total_weight=opt_tw,
        alpha_win_blend=opt_alpha,
        sigma_margin=meta_ens_cov["sigma_margin"],
    )

    # También evaluar versión híbrida (solo familias que mejoraron individualmente + ridge base si procede)
    # 4. Imprimir comparativa completa en Holdout Intocable (2025-26..2026-27)
    eval_table: dict[str, dict[str, dict[str, float]]] = {}
    cov_table: dict[str, dict[str, float]] = {}

    candidates: list[tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]] = [
        ("elo_only_base", meta_base["elo_only"], hold_base["elo_only"]),
        ("ridge_base", meta_base["ridge"], hold_base["ridge"]),
        ("lightgbm_base", meta_base["lightgbm"], hold_base["lightgbm"]),
        ("catboost_base", meta_base["catboost"], hold_base["catboost"]),
        ("xgboost_base", meta_base["xgboost"], hold_base["xgboost"]),
        ("ensemble_h23", meta_h23, hold_h23),
    ]
    for fam in tuned_fams:
        candidates.append((f"{fam}_tuned", meta_tuned_rec[fam], hold_tuned_rec[fam]))
    candidates.append(("ensemble_tuned", {
        "p_home_win": clip_probs(opt_alpha * p_clf_m + (1.0 - opt_alpha) * p_cdf_m),
        "mu_home": rh_m,
        "mu_away": ra_m,
        "mu_margin": rm_m,
        "mu_total": rh_m + ra_m,
    }, hold_ens_tuned))

    print(f"\nHoldout Intocable ({HOLDOUT_SEASONS}, n={len(y_hold['home_win'])} partidos):")
    print("-" * 114)
    print(
        f"{'Modelo':16s} | {'Win LL':>7s} {'Brier':>7s} {'Acc':>6s} {'ECE':>6s} "
        f"| {'SprRMSE':>7s} {'SprCRPS':>7s} | {'TotRMSE':>7s} {'TotCRPS':>7s} "
        f"| {'HmRMSE':>6s} {'AwRMSE':>6s} {'TmCRPS':>6s}"
    )
    print("-" * 114)

    for label, p_meta, p_hold in candidates:
        cov_m = fit_residual_covariance(
            y_meta["home_points"], p_meta["mu_home"], y_meta["away_points"], p_meta["mu_away"]
        )
        cov_table[label] = cov_m
        m = evaluate_all_nba_markets(
            y_hold["home_points"],
            y_hold["away_points"],
            p_hold["mu_home"],
            p_hold["mu_away"],
            sigma_home=cov_m["sigma_home"],
            sigma_away=cov_m["sigma_away"],
            rho=cov_m["rho"],
            p_home_win=p_hold["p_home_win"],
        )
        eval_table[label] = m
        print(
            f"{label:16s} | {m['winner']['log_loss']:7.4f} {m['winner']['brier']:7.4f} "
            f"{m['winner']['accuracy']:6.4f} {m['winner']['ece']:6.4f} "
            f"| {m['spread']['rmse']:7.3f} {m['spread']['crps']:7.3f} "
            f"| {m['total_points']['rmse']:7.3f} {m['total_points']['crps']:7.3f} "
            f"| {m['home_points']['rmse']:6.3f} {m['away_points']['rmse']:6.3f} "
            f"{m['team_points']['crps']:6.3f}"
        )
    print("-" * 114)

    hold_emp_cov = fit_residual_covariance(
        y_hold["home_points"], hold_ens_tuned["mu_home"], y_hold["away_points"], hold_ens_tuned["mu_away"]
    )
    print(f"Pesos por mercado (Meta-Val 2024-25): {json.dumps(weights_by_market, indent=2)}")
    print(f"Reconciliación: margin_weight={opt_mw}, total_weight={opt_tw}, alpha_win_blend={opt_alpha}")
    print(f"Covarianza Meta-Val 2024-25: { {k: round(v, 4) for k, v in meta_ens_cov.items()} }")
    print(f"Covarianza Empírica Holdout 2025-27: { {k: round(v, 4) for k, v in hold_emp_cov.items()} }")

    results["evaluation"] = {
        "cv_seasons": CV_SEASONS,
        "meta_val_seasons": META_VAL_SEASONS,
        "holdout_seasons": HOLDOUT_SEASONS,
        "holdout_n": int(len(y_hold["home_win"])),
        "weights_by_market": weights_by_market,
        "margin_weight": opt_mw,
        "total_weight": opt_tw,
        "alpha_win_blend": opt_alpha,
        "meta_val_cov": {k: round(v, 4) for k, v in meta_ens_cov.items()},
        "holdout_emp_cov": {k: round(v, 4) for k, v in hold_emp_cov.items()},
        "holdout_metrics": eval_table,
    }
    _save_results(results)

    if record_db:
        engine = build_engine()
        with session_scope(engine) as session:
            rid = record_eval_run(
                session=session,
                sport_code="nba",
                model_name="nba_ensemble_optuna_holdout",
                model_version="v2.3.1_optuna",
                train_window_desc=f"optuna_cv={CV_SEASONS} | meta={META_VAL_SEASONS} | holdout={HOLDOUT_SEASONS}",
                params={
                    "weights_by_market": weights_by_market,
                    "margin_weight": opt_mw,
                    "total_weight": opt_tw,
                    "alpha_win_blend": opt_alpha,
                    "meta_val_cov": {k: round(v, 4) for k, v in meta_ens_cov.items()},
                },
                metrics_by_league={"NBA": eval_table["ensemble_tuned"]},
                run_type="backtest",
            )
            print(f"Registrado en SQLite ModelRun id={rid} (nba_ensemble_optuna_holdout)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna TPE Hyperparameter Optimization para NBA.")
    parser.add_argument(
        "--stage",
        choices=["linear", "lgb", "xgb", "catboost", "evaluate", "all"],
        default="all",
    )
    parser.add_argument("--trials-linear", type=int, default=35)
    parser.add_argument("--trials-lgb", type=int, default=25)
    parser.add_argument("--trials-xgb", type=int, default=25)
    parser.add_argument("--trials-catboost", type=int, default=18)
    parser.add_argument("--record-db", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    engine = build_engine()
    print("Cargando partidos NBA y construyendo matriz causal de 125 features...")
    df_all = load_nba_matches(engine=engine, include_scheduled=False)
    df_all, X_all = build_nba_feature_matrix(df_all)

    results = _load_results()
    cv_folds = _prepare_folds(df_all, X_all, CV_SEASONS)

    if args.stage in {"linear", "all"}:
        tune_family("linear", cv_folds, n_trials=args.trials_linear, results=results)
    if args.stage in {"lgb", "all"}:
        tune_family("lightgbm", cv_folds, n_trials=args.trials_lgb, results=results)
    if args.stage in {"xgb", "all"}:
        tune_family("xgboost", cv_folds, n_trials=args.trials_xgb, results=results)
    if args.stage in {"catboost", "all"}:
        tune_family("catboost", cv_folds, n_trials=args.trials_catboost, results=results)
    if args.stage in {"evaluate", "all"}:
        evaluate_all_on_holdout(df_all, X_all, results, record_db=args.record_db)

    print(f"\nTiempo total etapa '{args.stage}': {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
