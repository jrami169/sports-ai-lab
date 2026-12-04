"""Pipeline reproducible de optimización de hiperparámetros (Optuna TPE + Early Stopping + Walk-Forward).

Arquitectura anti-fuga de 3 niveles (Zero Data Leakage):
1. CV Optuna (Expanding Walk-Forward):
   - Fold 1: Train 2015-16..2021-22 -> Val 2022-23 (1,446 partidos)
   - Fold 2: Train 2015-16..2022-23 -> Val 2023-24 (1,446 partidos)
2. Stacking / Calibración (Meta-Val):
   - Train 2015-16..2023-24 -> Val 2024-25 (1,446 partidos)
3. Holdout Final Intocable (Out-of-Sample Test):
   - 2025-26 + 2026-27 (1,944 partidos) + contraste contra cuotas fair Pinnacle/Bet365.

Etapas ejecutables por separado con persistencia en JSON (`output/tuning/football_tuning_results.json`):
- `--stage fast`     : Modelos estadísticos (xi, max_history_days) + LightGBM + XGBoost (hist)
- `--stage catboost` : CatBoost por mercado (TPE + early stopping)
- `--stage evaluate` : Comparación limpia Baseline vs Tuneados + Ensemble + Calibración en Holdout y Pinnacle
"""

from __future__ import annotations

import argparse
import json
import sqlite3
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
from scipy.special import expit, logit
from scipy.stats import poisson as sp_poisson

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.db import build_engine
from src.core.evals import (
    build_season_walk_forward_folds,
    clip_probs,
    derive_dnb_from_1x2,
    evaluate_all_football_markets,
    multiclass_log_loss,
    poisson_deviance,
    rps_score,
)
from src.sports.football.features import MARKET_FEATURE_SETS, build_feature_matrix, load_football_matches
from src.sports.football.models import (
    _make_ml_estimator,
    _poisson_over_probs,
    blend_predictions,
    optimize_market_weights,
    predict_ml_suite,
    predict_statistical_walk_forward,
)
from src.sports.football.predict import (
    PRODUCTION_ENSEMBLE_WEIGHTS,
    _combine_with_weights,
    _fit_predict_stat_production,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

RESULTS_PATH = PROJECT_ROOT / "output" / "tuning" / "football_tuning_results.json"

CV_SEASONS = ["2022-23", "2023-24"]
META_VAL_SEASONS = ["2024-25"]
HOLDOUT_SEASONS = ["2025-26", "2026-27"]

MARKET_SPECS: dict[str, dict[str, str]] = {
    "1x2": {"task": "multiclass", "target": "result_1x2", "feat_key": "1x2", "metric": "rps"},
    "btts": {"task": "binary", "target": "btts", "feat_key": "btts", "metric": "logloss"},
    "over_25": {"task": "binary", "target": "over_25", "feat_key": "total_goals", "metric": "logloss"},
    "total_goals": {"task": "poisson", "target": "total_goals", "feat_key": "total_goals", "metric": "pdev"},
    "home_goals": {"task": "poisson", "target": "home_score", "feat_key": "home_goals", "metric": "pdev"},
    "away_goals": {"task": "poisson", "target": "away_score", "feat_key": "away_goals", "metric": "pdev"},
}


def _load_results() -> dict[str, Any]:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return {"stat": {}, "lightgbm": {}, "xgboost": {}, "catboost": {}}


def _save_results(data: dict[str, Any]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _score_pred(metric: str, y_true: np.ndarray, pred: np.ndarray) -> float:
    if metric == "rps":
        return float(rps_score(clip_probs(pred), y_true.astype(int)))
    if metric == "logloss":
        p = clip_probs(pred)
        y = y_true.astype(float)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    if metric == "pdev":
        return float(poisson_deviance(y_true.astype(float), np.clip(pred, 0.05, 8.0)))
    raise ValueError(f"Métrica desconocida: {metric}")


def _prepare_cv_folds(
    meta_fin: pd.DataFrame,
    feat_fin: pd.DataFrame,
    seasons: list[str],
) -> list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    all_s = sorted(s for s in meta_fin["season"].unique() if s >= "2015-16")
    raw_folds = build_season_walk_forward_folds(all_s, test_seasons=seasons)
    out = []
    for f in raw_folds:
        tr_m = meta_fin["season"].isin(f.train_seasons)
        va_m = meta_fin["season"] == f.test_season
        out.append(
            (
                meta_fin.loc[tr_m],
                feat_fin.loc[tr_m],
                meta_fin.loc[va_m],
                feat_fin.loc[va_m],
            )
        )
    return out


# ==============================================================================
# 1. TUNING ESTADÍSTICO (Dixon-Coles y Bivariate Poisson)
# ==============================================================================

def tune_statistical_models(meta_fin: pd.DataFrame, results: dict[str, Any]) -> None:
    print("\n" + "=" * 78, flush=True)
    print("BLOQUE 1 — TUNING ESTADÍSTICO (xi & max_history_days en CV 2022-23..2023-24)", flush=True)
    print("=" * 78, flush=True)

    all_s = sorted(s for s in meta_fin["season"].unique() if s >= "2015-16")
    raw_folds = build_season_walk_forward_folds(all_s, test_seasons=CV_SEASONS)
    cv_meta = pd.concat([meta_fin.loc[meta_fin["season"] == f.test_season] for f in raw_folds], ignore_index=True)

    grid_xi = [0.0010, 0.0018, 0.0028, 0.0040]
    grid_days = [730, 1095, 1460]

    for sk in ("dixon_coles", "bivariate_poisson"):
        t0 = time.time()
        best_score = float("inf")
        best_cfg: dict[str, Any] = {}
        trials_log: list[dict[str, Any]] = []

        for xi in grid_xi:
            for max_d in grid_days:
                parts = []
                for f in raw_folds:
                    tr_m = meta_fin["season"].isin(f.train_seasons)
                    va_m = meta_fin["season"] == f.test_season
                    p = predict_statistical_walk_forward(
                        meta_fin, tr_m, va_m,
                        model_key=sk, xi=xi, refit_interval_days=35, max_history_days=max_d,
                    )
                    parts.append(p)
                pred = {k: np.concatenate([pt[k] for pt in parts], axis=0) for k in parts[0]}
                ev = evaluate_all_football_markets(cv_meta["home_score"].values, cv_meta["away_score"].values, pred)
                # Score compuesto normalizado: RPS(1X2) + 0.35*O25_LL + 0.25*Tot_PDev + 0.25*BTTS_LL
                comp = (
                    ev["1x2"]["rps"]
                    + 0.35 * ev["total_goals"]["o25_log_loss"]
                    + 0.25 * ev["total_goals"]["poisson_deviance"]
                    + 0.25 * ev["btts"]["log_loss"]
                )
                row = {
                    "xi": xi,
                    "max_history_days": max_d,
                    "composite": round(float(comp), 5),
                    "rps": round(float(ev["1x2"]["rps"]), 5),
                    "o25_ll": round(float(ev["total_goals"]["o25_log_loss"]), 5),
                    "tot_pdev": round(float(ev["total_goals"]["poisson_deviance"]), 5),
                    "btts_ll": round(float(ev["btts"]["log_loss"]), 5),
                }
                trials_log.append(row)
                if comp < best_score:
                    best_score = comp
                    best_cfg = row

        results["stat"][sk] = {"best": best_cfg, "trials": trials_log}
        _save_results(results)
        print(f"  [stat_{sk}] ({time.time()-t0:.1f}s) MEJOR: {best_cfg}", flush=True)


# ==============================================================================
# 2. TUNING GBDT POR MERCADO (LightGBM, XGBoost, CatBoost) CON OPTUNA TPE
# ==============================================================================

def _eval_baseline_gbdt(
    algo: str,
    market: str,
    cv_folds: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
) -> float:
    spec = MARKET_SPECS[market]
    task, target, fkey, metric = spec["task"], spec["target"], spec["feat_key"], spec["metric"]
    scores = []
    for tr_m, tr_X, va_m, va_X in cv_folds:
        cols = [c for c in MARKET_FEATURE_SETS[fkey] if c in tr_X.columns]
        est = _make_ml_estimator(algo, task, len(tr_m))
        est.fit(tr_X[cols], tr_m[target].values)
        if task == "multiclass":
            p = est.predict_proba(va_X[cols])
        elif task == "binary":
            p = est.predict_proba(va_X[cols])[:, 1]
        else:
            p = est.predict(va_X[cols])
        scores.append(_score_pred(metric, va_m[target].values, p))
    return float(np.mean(scores))


def tune_lgbm(
    cv_folds: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    results: dict[str, Any],
    n_trials: int = 40,
) -> None:
    print("\n" + "=" * 78, flush=True)
    print(f"BLOQUE 2 — OPTUNA TPE + EARLY STOPPING: LightGBM ({n_trials} trials × 6 mercados)", flush=True)
    print("=" * 78, flush=True)

    for market, spec in MARKET_SPECS.items():
        t0 = time.time()
        task, target, fkey, metric = spec["task"], spec["target"], spec["feat_key"], spec["metric"]
        base_score = _eval_baseline_gbdt("lightgbm", market, cv_folds)

        def objective(trial: optuna.Trial) -> float:
            max_depth = trial.suggest_int("max_depth", 2, 5)
            max_leaves = min(24, 2 ** max_depth)
            params: dict[str, Any] = {
                "n_estimators": 900,
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.055, log=True),
                "max_depth": max_depth,
                "num_leaves": trial.suggest_int("num_leaves", 4, max_leaves),
                "min_child_samples": trial.suggest_int("min_child_samples", 25, 180),
                "subsample": trial.suggest_float("subsample", 0.60, 0.95),
                "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.90),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 15.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.8, 40.0, log=True),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.25),
                "random_state": 42,
                "n_jobs": -1,
                "verbose": -1,
            }
            fold_scores = []
            best_iters = []
            for fi, (tr_m, tr_X, va_m, va_X) in enumerate(cv_folds):
                cols = [c for c in MARKET_FEATURE_SETS[fkey] if c in tr_X.columns]
                X_tr, y_tr = tr_X[cols], tr_m[target].values
                X_va, y_va = va_X[cols], va_m[target].values
                if task == "multiclass":
                    est = lgb.LGBMClassifier(objective="multiclass", num_class=3, **params)
                elif task == "binary":
                    est = lgb.LGBMClassifier(objective="binary", **params)
                else:
                    est = lgb.LGBMRegressor(objective="poisson", **params)
                est.fit(
                    X_tr, y_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(45, verbose=False)],
                )
                bi = int(getattr(est, "best_iteration_", 0) or 200)
                best_iters.append(bi)
                if task == "multiclass":
                    p = est.predict_proba(X_va)
                elif task == "binary":
                    p = est.predict_proba(X_va)[:, 1]
                else:
                    p = est.predict(X_va)
                sc = _score_pred(metric, y_va, p)
                fold_scores.append(sc)
                trial.report(sc, step=fi)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr("best_n_estimators", int(round(np.mean(best_iters))))
            return float(np.mean(fold_scores))

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=0),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best = study.best_trial
        best_p = dict(best.params)
        best_p["n_estimators"] = int(best.user_attrs.get("best_n_estimators", 260))
        best_p["subsample_freq"] = 1
        delta = best.value - base_score
        results["lightgbm"][market] = {
            "metric": metric,
            "baseline_cv": round(base_score, 6),
            "tuned_cv": round(float(best.value), 6),
            "delta_cv": round(float(delta), 6),
            "params": best_p,
        }
        _save_results(results)
        print(
            f"  [lgbm/{market:11s}] ({time.time()-t0:5.1f}s) base={base_score:.5f} -> tuned={best.value:.5f} "
            f"(delta={delta:+.5f}) | n_est={best_p['n_estimators']} depth={best_p['max_depth']} leaves={best_p['num_leaves']} lr={best_p['learning_rate']:.3f}",
            flush=True,
        )


def tune_xgboost(
    cv_folds: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    results: dict[str, Any],
    n_trials: int = 35,
) -> None:
    print("\n" + "=" * 78, flush=True)
    print(f"BLOQUE 3 — OPTUNA TPE + EARLY STOPPING: XGBoost hist ({n_trials} trials × 6 mercados)", flush=True)
    print("=" * 78, flush=True)

    for market, spec in MARKET_SPECS.items():
        t0 = time.time()
        task, target, fkey, metric = spec["task"], spec["target"], spec["feat_key"], spec["metric"]
        base_score = _eval_baseline_gbdt("xgboost", market, cv_folds)

        def objective(trial: optuna.Trial) -> float:
            params: dict[str, Any] = {
                "n_estimators": 900,
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.055, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 5),
                "min_child_weight": trial.suggest_float("min_child_weight", 8.0, 120.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.60, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.90),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 15.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.8, 40.0, log=True),
                "gamma": trial.suggest_float("gamma", 0.0, 2.0),
                "tree_method": "hist",
                "early_stopping_rounds": 45,
                "random_state": 42,
                "n_jobs": -1,
                "verbosity": 0,
            }
            fold_scores = []
            best_iters = []
            for fi, (tr_m, tr_X, va_m, va_X) in enumerate(cv_folds):
                cols = [c for c in MARKET_FEATURE_SETS[fkey] if c in tr_X.columns]
                X_tr, y_tr = tr_X[cols], tr_m[target].values
                X_va, y_va = va_X[cols], va_m[target].values
                if task == "multiclass":
                    est = xgb.XGBClassifier(objective="multi:softprob", num_class=3, eval_metric="mlogloss", **params)
                elif task == "binary":
                    est = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **params)
                else:
                    est = xgb.XGBRegressor(objective="count:poisson", eval_metric="poisson-nloglik", **params)
                est.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
                bi = int(getattr(est, "best_iteration", 200) or 200) + 1
                best_iters.append(bi)
                if task == "multiclass":
                    p = est.predict_proba(X_va)
                elif task == "binary":
                    p = est.predict_proba(X_va)[:, 1]
                else:
                    p = est.predict(X_va)
                sc = _score_pred(metric, y_va, p)
                fold_scores.append(sc)
                trial.report(sc, step=fi)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr("best_n_estimators", int(round(np.mean(best_iters))))
            return float(np.mean(fold_scores))

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=0),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best = study.best_trial
        best_p = dict(best.params)
        best_p["n_estimators"] = int(best.user_attrs.get("best_n_estimators", 260))
        best_p["tree_method"] = "hist"
        delta = best.value - base_score
        results["xgboost"][market] = {
            "metric": metric,
            "baseline_cv": round(base_score, 6),
            "tuned_cv": round(float(best.value), 6),
            "delta_cv": round(float(delta), 6),
            "params": best_p,
        }
        _save_results(results)
        print(
            f"  [xgb/{market:11s}] ({time.time()-t0:5.1f}s) base={base_score:.5f} -> tuned={best.value:.5f} "
            f"(delta={delta:+.5f}) | n_est={best_p['n_estimators']} depth={best_p['max_depth']} mcw={best_p['min_child_weight']:.1f} lr={best_p['learning_rate']:.3f}",
            flush=True,
        )


def tune_catboost(
    cv_folds: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
    results: dict[str, Any],
    n_trials: int = 20,
) -> None:
    print("\n" + "=" * 78, flush=True)
    print(f"BLOQUE 4 — OPTUNA TPE + EARLY STOPPING: CatBoost ({n_trials} trials × 6 mercados)", flush=True)
    print("=" * 78, flush=True)

    for market, spec in MARKET_SPECS.items():
        t0 = time.time()
        task, target, fkey, metric = spec["task"], spec["target"], spec["feat_key"], spec["metric"]
        base_score = _eval_baseline_gbdt("catboost", market, cv_folds)

        def objective(trial: optuna.Trial) -> float:
            params: dict[str, Any] = {
                "iterations": 1200,
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.065, log=True),
                "depth": trial.suggest_int("depth", 3, 6),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 45.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.5, 5.0),
                "bootstrap_type": "Bernoulli",
                "subsample": trial.suggest_float("subsample", 0.60, 0.95),
                "rsm": trial.suggest_float("rsm", 0.50, 0.95),
                "random_seed": 42,
                "thread_count": -1,
                "allow_writing_files": False,
                "verbose": 0,
            }
            fold_scores = []
            best_iters = []
            for fi, (tr_m, tr_X, va_m, va_X) in enumerate(cv_folds):
                cols = [c for c in MARKET_FEATURE_SETS[fkey] if c in tr_X.columns]
                X_tr, y_tr = tr_X[cols], tr_m[target].values
                X_va, y_va = va_X[cols], va_m[target].values
                if task == "multiclass":
                    est = CatBoostClassifier(loss_function="MultiClass", **params)
                elif task == "binary":
                    est = CatBoostClassifier(loss_function="Logloss", **params)
                else:
                    est = CatBoostRegressor(loss_function="Poisson", **params)
                est.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=45, verbose=False)
                bi = int(est.get_best_iteration() or 350) + 1
                best_iters.append(bi)
                if task == "multiclass":
                    p = est.predict_proba(X_va)
                elif task == "binary":
                    p = est.predict_proba(X_va)[:, 1]
                else:
                    p = est.predict(X_va)
                sc = _score_pred(metric, y_va, p)
                fold_scores.append(sc)
                trial.report(sc, step=fi)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            trial.set_user_attr("best_iterations", int(round(np.mean(best_iters))))
            return float(np.mean(fold_scores))

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best = study.best_trial
        best_p = dict(best.params)
        best_p["iterations"] = int(best.user_attrs.get("best_iterations", 400))
        best_p["bootstrap_type"] = "Bernoulli"
        delta = best.value - base_score
        results["catboost"][market] = {
            "metric": metric,
            "baseline_cv": round(base_score, 6),
            "tuned_cv": round(float(best.value), 6),
            "delta_cv": round(float(delta), 6),
            "params": best_p,
        }
        _save_results(results)
        print(
            f"  [cat/{market:11s}] ({time.time()-t0:5.1f}s) base={base_score:.5f} -> tuned={best.value:.5f} "
            f"(delta={delta:+.5f}) | iter={best_p['iterations']} depth={best_p['depth']} l2={best_p['l2_leaf_reg']:.1f} lr={best_p['learning_rate']:.3f}",
            flush=True,
        )


# ==============================================================================
# 3. EVALUACIÓN LIMPIA EN HOLDOUT INTOCABLE (2025-26..2026-27) + PINNACLE
# ==============================================================================

def _make_tuned_estimator(algo: str, market: str, tuned_cfg: dict[str, Any], is_small: bool) -> Any:
    spec = MARKET_SPECS[market]
    task = spec["task"]
    p = dict(tuned_cfg[algo][market]["params"])

    if algo == "lightgbm":
        if is_small:
            p["n_estimators"] = max(80, int(round(p["n_estimators"] * 0.72)))
            p["min_child_samples"] = max(20, int(round(p["min_child_samples"] * 0.65)))
            p["reg_lambda"] = float(p["reg_lambda"]) * 1.4
        p.update({"random_state": 42, "n_jobs": -1, "verbose": -1})
        if task == "multiclass":
            return lgb.LGBMClassifier(objective="multiclass", num_class=3, **p)
        if task == "binary":
            return lgb.LGBMClassifier(objective="binary", **p)
        return lgb.LGBMRegressor(objective="poisson", **p)

    if algo == "xgboost":
        if is_small:
            p["n_estimators"] = max(80, int(round(p["n_estimators"] * 0.72)))
            p["min_child_weight"] = max(5.0, float(p["min_child_weight"]) * 0.65)
            p["reg_lambda"] = float(p["reg_lambda"]) * 1.4
        p.update({"random_state": 42, "n_jobs": -1, "verbosity": 0})
        if task == "multiclass":
            return xgb.XGBClassifier(objective="multi:softprob", num_class=3, eval_metric="mlogloss", **p)
        if task == "binary":
            return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **p)
        return xgb.XGBRegressor(objective="count:poisson", **p)

    if algo == "catboost":
        if is_small:
            p["iterations"] = max(120, int(round(p["iterations"] * 0.72)))
            p["l2_leaf_reg"] = float(p["l2_leaf_reg"]) * 1.4
        p.update({"random_seed": 42, "thread_count": -1, "allow_writing_files": False, "verbose": 0})
        if task == "multiclass":
            return CatBoostClassifier(loss_function="MultiClass", **p)
        if task == "binary":
            return CatBoostClassifier(loss_function="Logloss", **p)
        return CatBoostRegressor(loss_function="Poisson", **p)

    raise ValueError(algo)


def _fit_predict_tuned_subset(
    tr_m: pd.DataFrame,
    tr_X: pd.DataFrame,
    te_X: pd.DataFrame,
    algo: str,
    tuned_cfg: dict[str, Any],
) -> dict[str, np.ndarray]:
    is_small = len(tr_m) < 3500
    out: dict[str, np.ndarray] = {}

    # 1X2
    cols = [c for c in MARKET_FEATURE_SETS["1x2"] if c in tr_X.columns]
    m1 = _make_tuned_estimator(algo, "1x2", tuned_cfg, is_small)
    m1.fit(tr_X[cols], tr_m["result_1x2"].values)
    out["p_1x2"] = clip_probs(m1.predict_proba(te_X[cols]))
    out["p_dnb_h"] = derive_dnb_from_1x2(out["p_1x2"])

    # BTTS
    cols = [c for c in MARKET_FEATURE_SETS["btts"] if c in tr_X.columns]
    mb = _make_tuned_estimator(algo, "btts", tuned_cfg, is_small)
    mb.fit(tr_X[cols], tr_m["btts"].values)
    out["p_btts"] = clip_probs(mb.predict_proba(te_X[cols])[:, 1])

    # Total goals + O/U (O1.5, O2.5, O3.5 usan params de over_25)
    cols = [c for c in MARKET_FEATURE_SETS["total_goals"] if c in tr_X.columns]
    mtg = _make_tuned_estimator(algo, "total_goals", tuned_cfg, is_small)
    mtg.fit(tr_X[cols], tr_m["total_goals"].values)
    out["exp_total_goals"] = np.clip(mtg.predict(te_X[cols]), 0.3, 6.5)

    for y_col, out_k in (("over_15", "p_over_15"), ("over_25", "p_over_25"), ("over_35", "p_over_35")):
        mou = _make_tuned_estimator(algo, "over_25", tuned_cfg, is_small)
        mou.fit(tr_X[cols], tr_m[y_col].values)
        out[out_k] = clip_probs(mou.predict_proba(te_X[cols])[:, 1])

    # Home goals
    cols = [c for c in MARKET_FEATURE_SETS["home_goals"] if c in tr_X.columns]
    mhg = _make_tuned_estimator(algo, "home_goals", tuned_cfg, is_small)
    mhg.fit(tr_X[cols], tr_m["home_score"].values)
    ehg = np.clip(mhg.predict(te_X[cols]), 0.15, 4.5)
    out["exp_home_goals"] = ehg
    out["p_home_over_05"] = _poisson_over_probs(ehg, 0.5)
    out["p_home_over_15"] = _poisson_over_probs(ehg, 1.5)
    out["p_home_over_25"] = _poisson_over_probs(ehg, 2.5)

    # Away goals
    cols = [c for c in MARKET_FEATURE_SETS["away_goals"] if c in tr_X.columns]
    mag = _make_tuned_estimator(algo, "away_goals", tuned_cfg, is_small)
    mag.fit(tr_X[cols], tr_m["away_score"].values)
    eag = np.clip(mag.predict(te_X[cols]), 0.15, 4.0)
    out["exp_away_goals"] = eag
    out["p_away_over_05"] = _poisson_over_probs(eag, 0.5)
    out["p_away_over_15"] = _poisson_over_probs(eag, 1.5)
    out["p_away_over_25"] = _poisson_over_probs(eag, 2.5)
    return out


def _predict_tuned_suite(
    meta_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    tr_mask: pd.Series,
    te_mask: pd.Series,
    algo: str,
    scope: str,
    tuned_cfg: dict[str, Any],
    precomputed_global: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    pred_global = (
        precomputed_global
        if precomputed_global is not None
        else _fit_predict_tuned_subset(
            meta_df.loc[tr_mask], feat_df.loc[tr_mask], feat_df.loc[te_mask], algo, tuned_cfg
        )
    )
    if scope == "global":
        return pred_global

    te_meta = meta_df.loc[te_mask]
    pos_map = {idx: pos for pos, idx in enumerate(te_meta.index)}
    n_test = len(te_meta)
    pred_lg: dict[str, np.ndarray] = {}
    for lg_name in sorted(te_meta["league"].unique()):
        m_tr = tr_mask & (meta_df["league"] == lg_name)
        m_te = te_mask & (meta_df["league"] == lg_name)
        if int(m_te.sum()) == 0 or int(m_tr.sum()) == 0:
            continue
        sub = _fit_predict_tuned_subset(meta_df.loc[m_tr], feat_df.loc[m_tr], feat_df.loc[m_te], algo, tuned_cfg)
        pos = [pos_map[i] for i in meta_df.loc[m_te].index]
        for k, arr in sub.items():
            if k not in pred_lg:
                shape = (n_test, arr.shape[1]) if arr.ndim == 2 else (n_test,)
                pred_lg[k] = np.zeros(shape, dtype=float)
            pred_lg[k][pos] = arr
    return blend_predictions([pred_global, pred_lg], weights=[0.5, 0.5])


def _combine_full(member_preds: dict[str, dict[str, np.ndarray]], w_dict: dict[str, dict[str, float]]) -> dict[str, np.ndarray]:
    p_1x2 = _combine_with_weights(member_preds, w_dict["1x2"], "p_1x2")
    p_o15 = _combine_with_weights(member_preds, w_dict["over_under"], "p_over_15")
    p_o25 = _combine_with_weights(member_preds, w_dict["over_under"], "p_over_25")
    p_o35 = _combine_with_weights(member_preds, w_dict["over_under"], "p_over_35")
    return {
        "p_1x2": p_1x2,
        "p_dnb_h": derive_dnb_from_1x2(p_1x2),
        "p_btts": _combine_with_weights(member_preds, w_dict["btts"], "p_btts"),
        "p_over_15": clip_probs(np.maximum(p_o15, p_o25)),
        "p_over_25": p_o25,
        "p_over_35": clip_probs(np.minimum(p_o35, p_o25)),
        "exp_total_goals": _combine_with_weights(member_preds, w_dict["total_goals"], "exp_total_goals"),
        "exp_home_goals": _combine_with_weights(member_preds, w_dict["home_goals"], "exp_home_goals"),
        "exp_away_goals": _combine_with_weights(member_preds, w_dict["away_goals"], "exp_away_goals"),
        "p_home_over_05": _combine_with_weights(member_preds, w_dict["home_goals"], "p_home_over_05"),
        "p_home_over_15": _combine_with_weights(member_preds, w_dict["home_goals"], "p_home_over_15"),
        "p_home_over_25": _combine_with_weights(member_preds, w_dict["home_goals"], "p_home_over_25"),
        "p_away_over_05": _combine_with_weights(member_preds, w_dict["away_goals"], "p_away_over_05"),
        "p_away_over_15": _combine_with_weights(member_preds, w_dict["away_goals"], "p_away_over_15"),
        "p_away_over_25": _combine_with_weights(member_preds, w_dict["away_goals"], "p_away_over_25"),
    }


def _fit_temperature_1x2(p_val: np.ndarray, y_val: np.ndarray) -> float:
    log_p = np.log(clip_probs(p_val))

    def obj(t_arr: np.ndarray) -> float:
        t = float(t_arr[0])
        scaled = log_p / t
        scaled -= scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs /= probs.sum(axis=1, keepdims=True)
        return float(rps_score(probs, y_val.astype(int)))

    res = minimize(obj, [1.0], bounds=[(0.5, 2.0)], method="L-BFGS-B")
    return float(res.x[0])


def _apply_temperature_1x2(p: np.ndarray, temp: float) -> np.ndarray:
    scaled = np.log(clip_probs(p)) / temp
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    return clip_probs(probs / probs.sum(axis=1, keepdims=True))


def _fit_platt_binary(p_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    z = logit(clip_probs(p_val))
    y = y_val.astype(float)

    def obj(ab: np.ndarray) -> float:
        p = clip_probs(expit(ab[0] * z + ab[1]))
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(obj, [1.0, 0.0], bounds=[(0.5, 1.8), (-0.4, 0.4)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def _summarize(label: str, meta: pd.DataFrame, pred: dict[str, np.ndarray]) -> dict[str, Any]:
    ev = evaluate_all_football_markets(meta["home_score"].values, meta["away_score"].values, pred)
    return {
        "Modelo": label,
        "1X2_RPS": round(ev["1x2"]["rps"], 5),
        "1X2_LL": round(ev["1x2"]["log_loss"], 5),
        "BTTS_LL": round(ev["btts"]["log_loss"], 5),
        "O25_LL": round(ev["total_goals"]["o25_log_loss"], 5),
        "O35_LL": round(ev["total_goals"]["o35_log_loss"], 5),
        "Tot_PDev": round(ev["total_goals"]["poisson_deviance"], 5),
        "HG_PDev": round(ev["home_goals"]["poisson_deviance"], 5),
        "AG_PDev": round(ev["away_goals"]["poisson_deviance"], 5),
    }


def _load_market_fair(db_path: Path) -> pd.DataFrame:
    con = sqlite3.connect(str(db_path))
    odds = pd.read_sql_query(
        "SELECT event_id, source, metric_name, metric_value FROM event_stats "
        "WHERE category='odds' AND source IN ('oddspapi_pinnacle','oddspapi_bet365')",
        con,
    )
    con.close()
    pin = odds[odds["source"] == "oddspapi_pinnacle"].pivot_table(
        index="event_id", columns="metric_name", values="metric_value", aggfunc="last"
    )
    b365 = odds[odds["source"] == "oddspapi_bet365"].pivot_table(
        index="event_id", columns="metric_name", values="metric_value", aggfunc="last"
    )
    mkt = pin.combine_first(b365)

    def f3(o1, o2, o3):
        q1, q2, q3 = 1 / o1, 1 / o2, 1 / o3
        s = q1 + q2 + q3
        return q1 / s, q2 / s, q3 / s

    def f2(o1, o2):
        q1, q2 = 1 / o1, 1 / o2
        return q1 / (q1 + q2)

    out = pd.DataFrame(index=mkt.index)
    out["mkt_h"], out["mkt_d"], out["mkt_a"] = f3(mkt["odds_1x2_home"], mkt["odds_1x2_draw"], mkt["odds_1x2_away"])
    out["mkt_btts"] = f2(mkt["odds_btts_yes"], mkt["odds_btts_no"])
    out["mkt_o25"] = f2(mkt["odds_total_over_25"], mkt["odds_total_under_25"])
    out["mkt_o35"] = f2(mkt["odds_total_over_35"], mkt["odds_total_under_35"])
    out["mkt_ho15"] = f2(mkt["odds_home_over_15"], mkt["odds_home_under_15"])
    out["mkt_ao15"] = f2(mkt["odds_away_over_15"], mkt["odds_away_under_15"])
    return out


def _eval_pinnacle(label: str, pred: dict[str, np.ndarray], mkt_al: pd.DataFrame) -> dict[str, Any]:
    row: dict[str, Any] = {"Modelo": label}
    for name, arr, col in [
        ("1X2_H", pred["p_1x2"][:, 0], "mkt_h"),
        ("1X2_D", pred["p_1x2"][:, 1], "mkt_d"),
        ("BTTS", pred["p_btts"], "mkt_btts"),
        ("O2.5", pred["p_over_25"], "mkt_o25"),
        ("O3.5", pred["p_over_35"], "mkt_o35"),
        ("HO1.5", pred["p_home_over_15"], "mkt_ho15"),
        ("AO1.5", pred["p_away_over_15"], "mkt_ao15"),
    ]:
        v = mkt_al[col].notna().values
        d = arr[v] - mkt_al[col].values[v]
        row[f"{name}_b"] = round(float(np.mean(d)) * 100, 2)
        row[f"{name}_mae"] = round(float(np.mean(np.abs(d))) * 100, 2)
    return row


def evaluate_holdout_and_pinnacle(
    meta_all: pd.DataFrame,
    feat_all: pd.DataFrame,
    meta_fin: pd.DataFrame,
    feat_fin: pd.DataFrame,
    results: dict[str, Any],
) -> None:
    print("\n" + "=" * 78, flush=True)
    print("BLOQUE 5 — EVALUACIÓN FINAL EN HOLDOUT INTOCABLE (2025-26 + 2026-27, N=1944)", flush=True)
    print("=" * 78, flush=True)

    eval_seasons = META_VAL_SEASONS + HOLDOUT_SEASONS  # 2024-25 (meta-val) + 2025-26..2026-27 (holdout)
    all_s = sorted(s for s in meta_fin["season"].unique() if s >= "2015-16")
    raw_folds = build_season_walk_forward_folds(all_s, test_seasons=eval_seasons)
    eval_meta = pd.concat([meta_fin.loc[meta_fin["season"] == f.test_season] for f in raw_folds], ignore_index=True)

    def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        return {k: np.concatenate([pt[k] for pt in parts], axis=0) for k in parts[0]}

    # 1. Baseline members (Paso 1) vs Tuned members
    base_m: dict[str, dict[str, np.ndarray]] = {}
    tuned_m: dict[str, dict[str, np.ndarray]] = {}

    for sk in ("bivariate_poisson", "dixon_coles"):
        parts_b, parts_t = [], []
        best_s = results.get("stat", {}).get(sk, {}).get("best", {})
        xi_t = float(best_s.get("xi", 0.0018))
        days_t = int(best_s.get("max_history_days", 1095))
        for f in raw_folds:
            tr_m = meta_fin["season"].isin(f.train_seasons)
            te_m = meta_fin["season"] == f.test_season
            pb_s = predict_statistical_walk_forward(meta_fin, tr_m, te_m, model_key=sk, xi=0.0018, max_history_days=1095)
            parts_b.append(pb_s)
            if xi_t == 0.0018 and days_t == 1095:
                parts_t.append(pb_s)
            else:
                parts_t.append(
                    predict_statistical_walk_forward(meta_fin, tr_m, te_m, model_key=sk, xi=xi_t, max_history_days=days_t)
                )
        base_m[f"stat_{sk}"] = _concat(parts_b)
        tuned_m[f"stat_{sk}"] = _concat(parts_t)
        print(f"  ok stat_{sk} (tuned xi={xi_t}, days={days_t})", flush=True)

    ml_specs = [
        ("lightgbm", "global"),
        ("lightgbm", "blend"),
        ("xgboost", "global"),
        ("catboost", "global"),
        ("catboost", "blend"),
    ]
    b_cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    t_cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for algo, scope in ml_specs:
        ts = time.time()
        parts_b, parts_t = [], []
        for fi, f in enumerate(raw_folds):
            tr_m = meta_fin["season"].isin(f.train_seasons)
            te_m = meta_fin["season"] == f.test_season
            pb_ml = predict_ml_suite(
                meta_fin, feat_fin, tr_m, te_m, algo=algo, scope=scope,
                precomputed_global=b_cache.get((algo, fi)) if scope == "blend" else None,
            )
            pt_ml = _predict_tuned_suite(
                meta_fin, feat_fin, tr_m, te_m, algo=algo, scope=scope, tuned_cfg=results,
                precomputed_global=t_cache.get((algo, fi)) if scope == "blend" else None,
            )
            if scope == "global":
                b_cache[(algo, fi)] = pb_ml
                t_cache[(algo, fi)] = pt_ml
            parts_b.append(pb_ml)
            parts_t.append(pt_ml)
        base_m[f"{algo}_{scope}"] = _concat(parts_b)
        tuned_m[f"{algo}_{scope}"] = _concat(parts_t)
        print(f"  ok {algo}_{scope} base+tuned ({time.time()-ts:.1f}s)", flush=True)

    mv_mask = eval_meta["season"].isin(META_VAL_SEASONS).values
    ho_mask = eval_meta["season"].isin(HOLDOUT_SEASONS).values
    mv_meta = eval_meta.loc[mv_mask].reset_index(drop=True)
    ho_meta = eval_meta.loc[ho_mask].reset_index(drop=True)

    # Re-optimizar pesos sobre Meta-Val (2024-25) para los modelos tuneados
    members_order = list(tuned_m.keys())
    mv_list = [{k: v[mv_mask] for k, v in tuned_m[m].items()} for m in members_order]
    tuned_weights: dict[str, dict[str, float]] = {}
    for mk_opt, mk_key in [
        ("1x2", "1x2"), ("btts", "btts"), ("over_25", "over_under"),
        ("total_goals", "total_goals"), ("home_goals", "home_goals"), ("away_goals", "away_goals"),
    ]:
        w = optimize_market_weights(mv_list, mv_meta, mk_opt)
        cleaned = {m: round(float(wi), 4) for m, wi in zip(members_order, w) if wi >= 0.01}
        s_w = sum(cleaned.values())
        tuned_weights[mk_key] = {m: round(v / s_w, 4) for m, v in cleaned.items()}

    ens_base = _combine_full(base_m, PRODUCTION_ENSEMBLE_WEIGHTS)
    ens_tuned_same_w = _combine_full(tuned_m, PRODUCTION_ENSEMBLE_WEIGHTS)
    ens_tuned_new_w = _combine_full(tuned_m, tuned_weights)

    # Calibración post-hoc aprendida SOLO en 2024-25 sobre ens_tuned_same_w
    temp_1x2 = _fit_temperature_1x2(ens_tuned_same_w["p_1x2"][mv_mask], mv_meta["result_1x2"].values)
    ab_btts = _fit_platt_binary(ens_tuned_same_w["p_btts"][mv_mask], mv_meta["btts"].values)
    ab_o25 = _fit_platt_binary(ens_tuned_same_w["p_over_25"][mv_mask], mv_meta["over_25"].values)
    ens_tuned_cal = dict(ens_tuned_same_w)
    ens_tuned_cal["p_1x2"] = _apply_temperature_1x2(ens_tuned_same_w["p_1x2"], temp_1x2)
    ens_tuned_cal["p_dnb_h"] = derive_dnb_from_1x2(ens_tuned_cal["p_1x2"])
    ens_tuned_cal["p_btts"] = clip_probs(expit(ab_btts[0] * logit(clip_probs(ens_tuned_same_w["p_btts"])) + ab_btts[1]))
    ens_tuned_cal["p_over_25"] = clip_probs(expit(ab_o25[0] * logit(clip_probs(ens_tuned_same_w["p_over_25"])) + ab_o25[1]))

    print(
        f"\nCalibración aprendida en 2024-25: temp_1x2={temp_1x2:.3f} | platt_btts={tuple(round(x,3) for x in ab_btts)} | platt_o25={tuple(round(x,3) for x in ab_o25)}",
        flush=True,
    )
    print("\n=== COMPARACIÓN INDIVIDUAL BASE vs TUNEADO EN HOLDOUT (2025-26..2026-27, N=1944) ===", flush=True)
    rows_ho = []
    for m in ("stat_bivariate_poisson", "stat_dixon_coles", "lightgbm_global", "xgboost_global", "catboost_global"):
        rows_ho.append(_summarize(f"{m} [BASE]", ho_meta, {k: v[ho_mask] for k, v in base_m[m].items()}))
        rows_ho.append(_summarize(f"{m} [TUNE]", ho_meta, {k: v[ho_mask] for k, v in tuned_m[m].items()}))
    print(pd.DataFrame(rows_ho).to_string(index=False), flush=True)

    print("\n=== COMPARACIÓN ENSEMBLE EN HOLDOUT (2025-26..2026-27, N=1944) ===", flush=True)
    ens_rows = [
        _summarize("ENS_BASE (Paso 1)", ho_meta, {k: v[ho_mask] for k, v in ens_base.items()}),
        _summarize("ENS_TUNED (mismos pesos Paso 1)", ho_meta, {k: v[ho_mask] for k, v in ens_tuned_same_w.items()}),
        _summarize("ENS_TUNED + pesos 24-25", ho_meta, {k: v[ho_mask] for k, v in ens_tuned_new_w.items()}),
        _summarize("ENS_TUNED + Calibración 24-25", ho_meta, {k: v[ho_mask] for k, v in ens_tuned_cal.items()}),
    ]
    print(pd.DataFrame(ens_rows).to_string(index=False), flush=True)

    # Contraste contra Pinnacle/Bet365 (N=45)
    print("\n=== CONTRASTE CONTRA PINNACLE/BET365 (N=45 partidos reales) ===", flush=True)
    db_path = PROJECT_ROOT / "data" / "db" / "sports_ai_lab.db"
    mkt = _load_market_fair(db_path)
    target_mask = meta_all["event_id"].isin(set(mkt.index))
    min_dt = meta_all.loc[target_mask, "event_date"].min()
    tr_prod = meta_all["home_score"].notna() & meta_all["away_score"].notna() & (meta_all["season"] >= "2015-16") & (meta_all["event_date"] < min_dt)
    fin_prod = meta_all[meta_all["home_score"].notna() & meta_all["away_score"].notna() & (meta_all["event_date"] < min_dt)]
    target_meta = meta_all.loc[target_mask]
    mkt_al = mkt.reindex(target_meta["event_id"].values)

    bp_best = results.get("stat", {}).get("bivariate_poisson", {}).get("best", {})
    dc_best = results.get("stat", {}).get("dixon_coles", {}).get("best", {})

    p_base: dict[str, dict[str, np.ndarray]] = {
        "stat_bivariate_poisson": _fit_predict_stat_production(fin_prod, target_meta, "bivariate_poisson", xi=0.0018, max_history_days=1095, min_team_matches=20),
        "stat_dixon_coles": _fit_predict_stat_production(fin_prod, target_meta, "dixon_coles", xi=0.0018, max_history_days=1095, min_team_matches=20),
    }
    p_tuned: dict[str, dict[str, np.ndarray]] = {
        "stat_bivariate_poisson": _fit_predict_stat_production(fin_prod, target_meta, "bivariate_poisson", xi=float(bp_best.get("xi", 0.0018)), max_history_days=int(bp_best.get("max_history_days", 1095)), min_team_matches=20),
        "stat_dixon_coles": _fit_predict_stat_production(fin_prod, target_meta, "dixon_coles", xi=float(dc_best.get("xi", 0.0018)), max_history_days=int(dc_best.get("max_history_days", 1095)), min_team_matches=20),
    }
    pb_c, pt_c = {}, {}
    for algo, scope in ml_specs:
        p1 = predict_ml_suite(meta_all, feat_all, tr_prod, target_mask, algo=algo, scope=scope, precomputed_global=pb_c.get(algo) if scope == "blend" else None)
        p2 = _predict_tuned_suite(meta_all, feat_all, tr_prod, target_mask, algo=algo, scope=scope, tuned_cfg=results, precomputed_global=pt_c.get(algo) if scope == "blend" else None)
        if scope == "global":
            pb_c[algo] = p1
            pt_c[algo] = p2
        p_base[f"{algo}_{scope}"] = p1
        p_tuned[f"{algo}_{scope}"] = p2

    pin_rows = [
        _eval_pinnacle("ENS_BASE (Paso 1)", _combine_full(p_base, PRODUCTION_ENSEMBLE_WEIGHTS), mkt_al),
        _eval_pinnacle("ENS_TUNED (mismos pesos Paso 1)", _combine_full(p_tuned, PRODUCTION_ENSEMBLE_WEIGHTS), mkt_al),
        _eval_pinnacle("ENS_TUNED + pesos 24-25", _combine_full(p_tuned, tuned_weights), mkt_al),
    ]
    print(pd.DataFrame(pin_rows).to_string(index=False), flush=True)

    results["evaluation"] = {
        "holdout_individual": rows_ho,
        "holdout_ensemble": ens_rows,
        "pinnacle": pin_rows,
        "tuned_weights_2425": tuned_weights,
        "calibration_2425": {"temp_1x2": temp_1x2, "platt_btts": list(ab_btts), "platt_o25": list(ab_o25)},
    }
    _save_results(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tuning profesional con Optuna TPE + Walk-Forward.")
    parser.add_argument("--stage", choices=["fast", "catboost", "evaluate", "all"], default="fast")
    parser.add_argument("--lgbm-trials", type=int, default=40)
    parser.add_argument("--xgb-trials", type=int, default=35)
    parser.add_argument("--cat-trials", type=int, default=20)
    args = parser.parse_args()

    t0 = time.time()
    engine = build_engine()
    raw_df = load_football_matches(engine=engine, include_scheduled=True)
    meta_all, feat_all = build_feature_matrix(raw_df, use_proxy_xg=True)
    fin_mask = meta_all["home_score"].notna() & meta_all["away_score"].notna()
    meta_fin = meta_all.loc[fin_mask].reset_index(drop=True)
    feat_fin = feat_all.loc[fin_mask].reset_index(drop=True)
    print(f"[{time.time()-t0:.1f}s] Dataset cargado: {len(meta_fin)} finalizados | {feat_fin.shape[1]} features", flush=True)

    results = _load_results()
    cv_folds = _prepare_cv_folds(meta_fin, feat_fin, CV_SEASONS)

    if args.stage in ("fast", "all"):
        tune_statistical_models(meta_fin, results)
        tune_lgbm(cv_folds, results, n_trials=args.lgbm_trials)
        tune_xgboost(cv_folds, results, n_trials=args.xgb_trials)
    if args.stage in ("catboost", "all"):
        tune_catboost(cv_folds, results, n_trials=args.cat_trials)
    if args.stage in ("evaluate", "all"):
        evaluate_holdout_and_pinnacle(meta_all, feat_all, meta_fin, feat_fin, results)

    print(f"\n[{time.time()-t0:.1f}s] Stage '{args.stage}' finalizado. Guardado en {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
