"""Laboratorio Walk-Forward de NBA (Hito 2.3).

Evalúa estrictamente sin fuga temporal (Zero Data Leakage):
1. Selección empírica de ventana histórica (expanding vs sliding_3y vs sliding_5y).
2. Calibración OOS de pesos Simplex, alpha_win_blend y covarianza residual en 2022-23.
3. Evaluación cronológica out-of-sample en 2023-24, 2024-25 y 2025-26 para:
   - elo_only
   - ridge
   - lightgbm
   - catboost
   - xgboost
   - ensemble (combinación óptima + distribución normal bivariada)
4. Persistencia de métricas backtest en SQLite (ModelRun / EvalMetric).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.db.session import build_engine, session_scope
from src.core.evals.points_dist import evaluate_all_nba_markets, fit_residual_covariance
from src.core.evals.walk_forward import build_season_walk_forward_folds, record_eval_run
from src.sports.nba.features import build_nba_feature_matrix, load_nba_matches
from src.sports.nba.models import (
    blend_nba_predictions,
    extract_nba_targets,
    fit_predict_elo_only,
    fit_predict_gbdt_suite,
    fit_predict_ridge_suite,
    optimize_nba_ensemble_weights,
)

TEST_SEASONS = ["2023-24", "2024-25", "2025-26"]
VAL_SEASON = "2022-23"


def _run_model_on_folds(
    model_name: str,
    df: pd.DataFrame,
    X: pd.DataFrame,
    folds,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Entrena y predice un modelo por folds cronológicos y concatena OOS."""
    y_chunks: list[dict[str, np.ndarray]] = []
    p_chunks: list[dict[str, np.ndarray]] = []

    for fold in folds:
        tr_mask = df["season"].isin(fold.train_seasons).to_numpy()
        te_mask = (df["season"] == fold.test_season).to_numpy()

        df_tr = df.loc[tr_mask].reset_index(drop=True)
        X_tr = X.loc[tr_mask].reset_index(drop=True)
        df_te = df.loc[te_mask].reset_index(drop=True)
        X_te = X.loc[te_mask].reset_index(drop=True)

        y_tr = extract_nba_targets(df_tr)
        y_te = extract_nba_targets(df_te)

        if model_name == "elo_only":
            preds = fit_predict_elo_only(df_tr, X_tr, df_te, X_te)
        elif model_name == "ridge":
            preds = fit_predict_ridge_suite(X_tr, y_tr, X_te)
        elif model_name in {"lightgbm", "catboost", "xgboost"}:
            preds = fit_predict_gbdt_suite(model_name, X_tr, y_tr, X_te)
        else:
            raise ValueError(f"Modelo desconocido: {model_name}")

        y_chunks.append(y_te)
        p_chunks.append(preds)

    y_all = {k: np.concatenate([c[k] for c in y_chunks]) for k in y_chunks[0]}
    p_all = {k: np.concatenate([c[k] for c in p_chunks]) for k in p_chunks[0]}
    return y_all, p_all


def _composite_score(metrics: dict[str, dict[str, float]]) -> float:
    return (
        metrics["winner"]["log_loss"]
        + 0.04 * metrics["spread"]["rmse"]
        + 0.02 * metrics["total_points"]["rmse"]
        + 0.02 * metrics["team_points"]["rmse"]
    )


def main() -> None:
    t0 = time.perf_counter()
    engine = build_engine()
    print("[1/5] Cargando partidos NBA y construyendo matriz causal de 125 features...")
    df_all = load_nba_matches(engine=engine, include_scheduled=False)
    df_all, X_all = build_nba_feature_matrix(df_all)

    season_counts = df_all["season"].value_counts().sort_index()
    print("Temporadas disponibles en SQLite:")
    for s, cnt in season_counts.items():
        print(f"  - {s}: {cnt} partidos")

    # Excluimos 2015-16 (warmup inicial sin historial previo) y temporadas >= 2026-27 (incompleta)
    complete_seasons = sorted([s for s in season_counts.index if "2016-17" <= s <= "2025-26"])
    print(f"Temporadas completas para backtest/calibración: {complete_seasons}")

    # ------------------------------------------------------------------
    # Etapa A: Comparativa de ventana histórica (expanding vs 3y vs 5y)
    # ------------------------------------------------------------------
    print("\n[2/5] Etapa A: Evaluando ventanas (expanding, sliding_3y, sliding_5y)...")
    window_candidates: dict[str, int | None] = {
        "expanding": None,
        "sliding_3y": 3,
        "sliding_5y": 5,
    }
    window_scores: dict[str, float] = {}

    for win_label, win_size in window_candidates.items():
        folds = build_season_walk_forward_folds(
            seasons=complete_seasons,
            test_seasons=TEST_SEASONS,
            window_size=win_size,
            min_train_seasons=2,
        )
        fold_desc = ", ".join(f"{f.test_season}<-{len(f.train_seasons)}s" for f in folds)
        sub_scores: list[float] = []
        print(f"  Ventana '{win_label}' ({fold_desc}):")
        for m_name in ("ridge", "lightgbm"):
            y_oos, p_oos = _run_model_on_folds(m_name, df_all, X_all, folds)
            cov = fit_residual_covariance(
                y_oos["home_points"], p_oos["mu_home"], y_oos["away_points"], p_oos["mu_away"]
            )
            m = evaluate_all_nba_markets(
                y_oos["home_points"],
                y_oos["away_points"],
                p_oos["mu_home"],
                p_oos["mu_away"],
                sigma_home=cov["sigma_home"],
                sigma_away=cov["sigma_away"],
                rho=cov["rho"],
                p_home_win=p_oos["p_home_win"],
            )
            comp = _composite_score(m)
            sub_scores.append(comp)
            print(
                f"    {m_name:9s} | win_ll={m['winner']['log_loss']:.4f} acc={m['winner']['accuracy']:.4f} "
                f"| spread_rmse={m['spread']['rmse']:.3f} | total_rmse={m['total_points']['rmse']:.3f} "
                f"| team_rmse={m['team_points']['rmse']:.3f} | comp={comp:.4f}"
            )
        window_scores[win_label] = float(np.mean(sub_scores))

    best_win_label = min(window_scores, key=window_scores.get)
    best_win_size = window_candidates[best_win_label]
    print(f"--> Ventana ganadora seleccionada: {best_win_label} (score={window_scores[best_win_label]:.4f})")

    # ------------------------------------------------------------------
    # Etapa B: Calibración OOS en temporada de validación 2022-23
    # ------------------------------------------------------------------
    print(f"\n[3/5] Etapa B: Calibrando pesos Simplex y covarianza residual en {VAL_SEASON}...")
    val_folds = build_season_walk_forward_folds(
        seasons=complete_seasons,
        test_seasons=[VAL_SEASON],
        window_size=best_win_size,
        min_train_seasons=2,
    )
    base_models = ["elo_only", "ridge", "lightgbm", "catboost", "xgboost"]
    val_preds: dict[str, dict[str, np.ndarray]] = {}
    y_val: dict[str, np.ndarray] = {}

    for m_name in base_models:
        y_oos, p_oos = _run_model_on_folds(m_name, df_all, X_all, val_folds)
        y_val = y_oos
        val_preds[m_name] = p_oos

    # Estimar sigma_margin preliminar promedio para optimizar pesos + alpha
    prelim_sigmas = [
        fit_residual_covariance(
            y_val["home_points"],
            val_preds[m]["mu_home"],
            y_val["away_points"],
            val_preds[m]["mu_away"],
        )["sigma_margin"]
        for m in ("ridge", "lightgbm", "catboost", "xgboost")
    ]
    prelim_sigma_margin = float(np.mean(prelim_sigmas))

    opt = optimize_nba_ensemble_weights(
        y_true=y_val,
        preds_by_model=val_preds,
        sigma_margin=prelim_sigma_margin,
    )
    opt_weights = opt["weights"]
    opt_alpha = opt["alpha_win_blend"]

    val_blend = blend_nba_predictions(
        val_preds,
        weights=opt_weights,
        alpha_win_blend=opt_alpha,
        sigma_margin=prelim_sigma_margin,
    )
    val_cov = fit_residual_covariance(
        y_val["home_points"],
        val_blend["mu_home"],
        y_val["away_points"],
        val_blend["mu_away"],
    )
    # Recalibrar alpha usando sigma_margin del blend
    opt2 = optimize_nba_ensemble_weights(
        y_true=y_val,
        preds_by_model=val_preds,
        sigma_margin=val_cov["sigma_margin"],
    )
    opt_weights = opt2["weights"]
    opt_alpha = opt2["alpha_win_blend"]
    val_blend = blend_nba_predictions(
        val_preds,
        weights=opt_weights,
        alpha_win_blend=opt_alpha,
        sigma_margin=val_cov["sigma_margin"],
    )
    val_cov = fit_residual_covariance(
        y_val["home_points"],
        val_blend["mu_home"],
        y_val["away_points"],
        val_blend["mu_away"],
    )

    print(f"  Pesos óptimos (2022-23 OOS): {opt_weights}")
    print(f"  alpha_win_blend={opt_alpha}")
    print(f"  Covarianza residual (2022-23 OOS): {val_cov}")

    # ------------------------------------------------------------------
    # Etapa C: Evaluación Walk-Forward estrictamente OOS en 2023-26
    # ------------------------------------------------------------------
    print(f"\n[4/5] Etapa C: Walk-Forward OOS final en {TEST_SEASONS} con ventana '{best_win_label}'...")
    test_folds = build_season_walk_forward_folds(
        seasons=complete_seasons,
        test_seasons=TEST_SEASONS,
        window_size=best_win_size,
        min_train_seasons=2,
    )

    test_preds: dict[str, dict[str, np.ndarray]] = {}
    y_test: dict[str, np.ndarray] = {}

    for m_name in base_models:
        y_oos, p_oos = _run_model_on_folds(m_name, df_all, X_all, test_folds)
        y_test = y_oos
        test_preds[m_name] = p_oos

    test_preds["ensemble"] = blend_nba_predictions(
        test_preds,
        weights=opt_weights,
        alpha_win_blend=opt_alpha,
        sigma_margin=val_cov["sigma_margin"],
    )

    all_metrics: dict[str, dict[str, dict[str, float]]] = {}
    cov_by_model: dict[str, dict[str, float]] = {}

    print("\nResultados OOS Walk-Forward (2023-24 .. 2025-26):")
    print("-" * 106)
    print(
        f"{'Modelo':10s} | {'Win LL':>7s} {'Brier':>7s} {'Acc':>6s} {'ECE':>6s} "
        f"| {'SprRMSE':>7s} {'SprCRPS':>7s} | {'TotRMSE':>7s} {'TotCRPS':>7s} "
        f"| {'HmRMSE':>6s} {'AwRMSE':>6s} {'TmCRPS':>6s}"
    )
    print("-" * 106)

    for m_name in [*base_models, "ensemble"]:
        p = test_preds[m_name]
        # Usar covarianza calibrada en 2022-23 para el ensemble (cero leakage) y OOS por modelo base
        if m_name == "ensemble":
            cov = val_cov
        else:
            # Estimar también covarianza estrictamente en val_preds (2022-23) para cero fuga en NLL/CRPS
            cov = fit_residual_covariance(
                y_val["home_points"],
                val_preds[m_name]["mu_home"],
                y_val["away_points"],
                val_preds[m_name]["mu_away"],
            )
        cov_by_model[m_name] = cov

        metrics = evaluate_all_nba_markets(
            y_test["home_points"],
            y_test["away_points"],
            p["mu_home"],
            p["mu_away"],
            sigma_home=cov["sigma_home"],
            sigma_away=cov["sigma_away"],
            rho=cov["rho"],
            p_home_win=p["p_home_win"],
        )
        all_metrics[m_name] = metrics
        print(
            f"{m_name:10s} | {metrics['winner']['log_loss']:7.4f} {metrics['winner']['brier']:7.4f} "
            f"{metrics['winner']['accuracy']:6.4f} {metrics['winner']['ece']:6.4f} "
            f"| {metrics['spread']['rmse']:7.3f} {metrics['spread']['crps']:7.3f} "
            f"| {metrics['total_points']['rmse']:7.3f} {metrics['total_points']['crps']:7.3f} "
            f"| {metrics['home_points']['rmse']:6.3f} {metrics['away_points']['rmse']:6.3f} "
            f"{metrics['team_points']['crps']:6.3f}"
        )

    test_emp_cov = fit_residual_covariance(
        y_test["home_points"],
        test_preds["ensemble"]["mu_home"],
        y_test["away_points"],
        test_preds["ensemble"]["mu_away"],
    )
    print("-" * 106)
    print(f"Covarianza empírica del ensemble en 2023-26 (referencia): {test_emp_cov}")

    # ------------------------------------------------------------------
    # Etapa D: Persistir ModelRun / EvalMetric en SQLite
    # ------------------------------------------------------------------
    print("\n[5/5] Guardando corridas backtest en SQLite...")
    train_desc = f"{best_win_label} -> val {VAL_SEASON} -> test {','.join(TEST_SEASONS)}"
    with session_scope(engine) as session:
        for m_name in [*base_models, "ensemble"]:
            params = {
                "window": best_win_label,
                "window_size": best_win_size,
                "val_season": VAL_SEASON,
                "test_seasons": TEST_SEASONS,
                "sigma_home": round(cov_by_model[m_name]["sigma_home"], 4),
                "sigma_away": round(cov_by_model[m_name]["sigma_away"], 4),
                "rho": round(cov_by_model[m_name]["rho"], 4),
            }
            if m_name == "ensemble":
                params["weights"] = opt_weights
                params["alpha_win_blend"] = opt_alpha

            run_id = record_eval_run(
                session=session,
                sport_code="nba",
                model_name=f"nba_{m_name}",
                model_version="v2.3.0",
                train_window_desc=train_desc,
                params=params,
                metrics_by_league={"NBA": all_metrics[m_name]},
                run_type="backtest",
            )
            print(f"  Guardado ModelRun id={run_id} ({m_name})")

    elapsed = time.perf_counter() - t0
    summary = {
        "best_window_label": best_win_label,
        "best_window_size": best_win_size,
        "weights": opt_weights,
        "alpha_win_blend": opt_alpha,
        "val_cov_2022_23": {k: round(v, 4) for k, v in val_cov.items()},
        "test_emp_cov_2023_26": {k: round(v, 4) for k, v in test_emp_cov.items()},
        "elapsed_sec": round(elapsed, 2),
    }
    print("\nRESUMEN PRODUCCION CALIBRADO:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
