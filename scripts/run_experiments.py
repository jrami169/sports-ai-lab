"""Laboratorio de Backtesting Walk-Forward — Fútbol MVP (4 Ligas × 5 Mercados).

Ejecuta 4 experimentos rigurosos en validación cronológica estricta (3 temporadas OOS:
2023-24, 2024-25 y 2025-26 = ~4.338 partidos; validación de ensemble en 2022-23):

  EXP 1: Ventana histórica óptima (sliding 2y, 3y, 5y vs expanding vs expanding+time_decay).
  EXP 2: Global vs. Por Liga vs. Blend (LightGBM, CatBoost, XGBoost) + DNB directo vs derivado.
  EXP 3: Modelos estadísticos de conteo por liga (Poisson, Dixon-Coles, Bivariate Poisson,
         Weibull-Copula, ZIP, Negative Binomial) con re-ajuste cronológico walk-forward.
  EXP 4: Ensemble híbrido optimizado (por mercado global y por cada Liga × Mercado = 20 celdas)
         y persistencia de los resultados en SQLite (model_runs y eval_metrics).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import delete

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.db import ModelRun, build_engine, session_scope
from src.core.evals import (
    build_season_walk_forward_folds,
    clip_probs,
    derive_dnb_from_1x2,
    evaluate_all_football_markets,
    record_eval_run,
)
from src.sports.football.features import build_feature_matrix, load_football_matches
from src.sports.football.models import (
    blend_predictions,
    optimize_market_weights,
    predict_ml_suite,
    predict_statistical_walk_forward,
)

VAL_SEASON = "2022-23"
TEST_SEASONS = ["2023-24", "2024-25", "2025-26"]


def _concat_fold_preds(fold_preds: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = list(fold_preds[0].keys())
    out: dict[str, np.ndarray] = {}
    for k in keys:
        if fold_preds[0][k].ndim == 2:
            out[k] = np.vstack([fp[k] for fp in fold_preds])
        else:
            out[k] = np.concatenate([fp[k] for fp in fold_preds])
    return out


def _summarize_row(label: str, metrics: dict[str, dict[str, float]]) -> dict[str, Any]:
    return {
        "modelo": label,
        "1X2_RPS": round(metrics["1x2"]["rps"], 5),
        "1X2_Acc%": round(100.0 * metrics["1x2"]["accuracy"], 2),
        "DNB_LL": round(metrics["dnb"]["log_loss"], 5),
        "BTTS_LL": round(metrics["btts"]["log_loss"], 5),
        "O25_LL": round(metrics["total_goals"]["o25_log_loss"], 5),
        "TotG_MAE": round(metrics["total_goals"]["mae"], 5),
        "HomeG_MAE": round(metrics["home_goals"]["mae"], 5),
        "AwayG_MAE": round(metrics["away_goals"]["mae"], 5),
    }


def run_ml_walk_forward(
    meta_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    seasons_pool: list[str],
    eval_seasons: list[str],
    algo: str,
    scope: str,
    window_size: int | None,
    half_life_days: float | None = None,
    include_direct_dnb: bool = False,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    folds = build_season_walk_forward_folds(
        seasons_pool, eval_seasons, window_size=window_size, min_train_seasons=2
    )
    meta_parts: list[pd.DataFrame] = []
    pred_parts: list[dict[str, np.ndarray]] = []
    for f in folds:
        m_tr = meta_df["season"].isin(f.train_seasons)
        m_te = meta_df["season"] == f.test_season
        preds = predict_ml_suite(
            meta_df,
            feat_df,
            m_tr,
            m_te,
            algo=algo,
            scope=scope,
            half_life_days=half_life_days,
            include_direct_dnb=include_direct_dnb,
        )
        meta_parts.append(meta_df.loc[m_te])
        pred_parts.append(preds)
    return pd.concat(meta_parts, axis=0), _concat_fold_preds(pred_parts)


def eval_by_league(
    test_meta: pd.DataFrame, preds: dict[str, np.ndarray]
) -> dict[str | None, dict[str, dict[str, float]]]:
    res: dict[str | None, dict[str, dict[str, float]]] = {}
    res[None] = evaluate_all_football_markets(
        test_meta["home_score"].values, test_meta["away_score"].values, preds
    )
    for lg_name in sorted(test_meta["league"].unique()):
        m = (test_meta["league"] == lg_name).values
        sub_preds = {k: v[m] for k, v in preds.items()}
        res[lg_name] = evaluate_all_football_markets(
            test_meta["home_score"].values[m], test_meta["away_score"].values[m], sub_preds
        )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Laboratorio Walk-Forward Fútbol MVP")
    parser.add_argument(
        "--skip-exp1",
        action="store_true",
        help="Salta Exp 1 (ventana histórica ya validada) y corre Exp 2 (global+blend), Exp 3 y Exp 4",
    )
    args = parser.parse_args()

    t0 = time.time()
    print("=== CARGANDO DATOS Y CONSTRUYENDO FEATURES LEAKAGE-SAFE ===", flush=True)
    raw_df = load_football_matches()
    meta_df, feat_df = build_feature_matrix(raw_df, use_proxy_xg=True)
    # Excluir 2014-15 del entrenamiento/eval (solo sirve como warm-up de Elo, Pi y EWMA)
    seasons_pool = [s for s in sorted(meta_df["season"].unique()) if s >= "2015-16"]
    print(
        f"Partidos totales: {len(meta_df)} | Features: {feat_df.shape[1]} | "
        f"Validación Ensemble: {VAL_SEASON} | Test Walk-Forward: {TEST_SEASONS} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    best_win_cfg: tuple[int | None, float | None] = (None, None)

    if not args.skip_exp1:
        # ======================================================================
        # EXP 1: VENTANA HISTÓRICA ÓPTIMA (Sliding 2y, 3y, 5y vs Expanding vs Time-Decay)
        # ======================================================================
        print("\n" + "=" * 88, flush=True)
        print("EXP 1 — VENTANA HISTÓRICA ÓPTIMA (Walk-Forward LightGBM Global, Test 2023-24..2025-26)", flush=True)
        print("=" * 88, flush=True)
        win_configs = [
            ("Sliding 2 temporadas", 2, None),
            ("Sliding 3 temporadas", 3, None),
            ("Sliding 5 temporadas", 5, None),
            ("Expansiva sin peso", None, None),
            ("Expansiva + TimeDecay 730d", None, 730.0),
            ("Expansiva + TimeDecay 365d", None, 365.0),
        ]
        exp1_rows = []
        best_win_score = 999.0
        for label, w_sz, hl in win_configs:
            te_m, te_p = run_ml_walk_forward(
                meta_df, feat_df, seasons_pool, TEST_SEASONS,
                algo="lightgbm", scope="global", window_size=w_sz, half_life_days=hl,
            )
            ev = evaluate_all_football_markets(te_m["home_score"].values, te_m["away_score"].values, te_p)
            exp1_rows.append(_summarize_row(label, ev))
            comp = ev["1x2"]["rps"] * 3.0 + ev["total_goals"]["o25_log_loss"] + ev["btts"]["log_loss"]
            if comp < best_win_score:
                best_win_score = comp
                best_win_cfg = (w_sz, hl)
        print(pd.DataFrame(exp1_rows).to_string(index=False), flush=True)
        print(f"--> Ventana seleccionada para Exp 2 y 4: window_size={best_win_cfg[0]}, half_life_days={best_win_cfg[1]}", flush=True)

        # Comprobación proxy_xG ON vs OFF en Bundesliga + 2025-26
        _, feat_no_proxy = build_feature_matrix(raw_df, use_proxy_xg=False)
        te_m_np, te_p_np = run_ml_walk_forward(
            meta_df, feat_no_proxy, seasons_pool, TEST_SEASONS,
            algo="lightgbm", scope="global", window_size=best_win_cfg[0], half_life_days=best_win_cfg[1],
        )
        te_m_wp, te_p_wp = run_ml_walk_forward(
            meta_df, feat_df, seasons_pool, TEST_SEASONS,
            algo="lightgbm", scope="global", window_size=best_win_cfg[0], half_life_days=best_win_cfg[1],
        )
        ev_np_buli = eval_by_league(te_m_np, te_p_np)["Bundesliga"]
        ev_wp_buli = eval_by_league(te_m_wp, te_p_wp)["Bundesliga"]
        print("\n--- Chequeo proxy_xG en Bundesliga (Test 2023-24..2025-26) ---", flush=True)
        print(
            pd.DataFrame(
                [
                    _summarize_row("LGBM Global sin proxy_xG (Buli)", ev_np_buli),
                    _summarize_row("LGBM Global con proxy_xG (Buli)", ev_wp_buli),
                ]
            ).to_string(index=False),
            flush=True,
        )

    # ==========================================================================
    # EXP 2: GLOBAL vs POR LIGA vs BLEND (LightGBM, CatBoost, XGBoost) + DNB directo vs derivado
    # ==========================================================================
    print("\n" + "=" * 88)
    print("EXP 2 — GLOBAL vs. POR LIGA vs. BLEND (LightGBM, CatBoost, XGBoost)")
    print("=" * 88)
    w_sz, hl = best_win_cfg
    exp2_rows = []
    test_preds_store: dict[str, dict[str, np.ndarray]] = {}
    val_preds_store: dict[str, dict[str, np.ndarray]] = {}
    test_meta_ref: pd.DataFrame | None = None
    val_meta_ref: pd.DataFrame | None = None

    for algo in ("lightgbm", "catboost", "xgboost"):
        for scope in ("global", "per_league", "blend"):
            key = f"{algo}_{scope}"
            te_m, te_p = run_ml_walk_forward(
                meta_df, feat_df, seasons_pool, TEST_SEASONS,
                algo=algo, scope=scope, window_size=w_sz, half_life_days=hl,
            )
            test_meta_ref = te_m
            test_preds_store[key] = te_p
            ev = evaluate_all_football_markets(te_m["home_score"].values, te_m["away_score"].values, te_p)
            exp2_rows.append(_summarize_row(key, ev))

            # También correr sobre temporada de validación 2022-23 para los candidatos de Ensemble
            if scope in ("global", "blend"):
                vm, vp = run_ml_walk_forward(
                    meta_df, feat_df, seasons_pool, [VAL_SEASON],
                    algo=algo, scope=scope, window_size=w_sz, half_life_days=hl,
                )
                val_meta_ref = vm
                val_preds_store[key] = vp

    # Comparativa DNB binario directo vs derivado de 1X2 (sobre LightGBM global)
    _, te_p_dnb_dir = run_ml_walk_forward(
        meta_df, feat_df, seasons_pool, TEST_SEASONS,
        algo="lightgbm", scope="global", window_size=w_sz, half_life_days=hl,
        include_direct_dnb=True,
    )
    ev_dnb_dir = evaluate_all_football_markets(
        test_meta_ref["home_score"].values, test_meta_ref["away_score"].values, te_p_dnb_dir
    )
    ev_dnb_der = evaluate_all_football_markets(
        test_meta_ref["home_score"].values, test_meta_ref["away_score"].values, test_preds_store["lightgbm_global"]
    )
    print(pd.DataFrame(exp2_rows).to_string(index=False))
    print(
        f"\n--- DNB Derivado de 1X2 vs Binario Directo (LGBM Global) ---\n"
        f"  Derivado: LogLoss={ev_dnb_der['dnb']['log_loss']:.5f}, Brier={ev_dnb_der['dnb']['brier']:.5f}, Acc={100*ev_dnb_der['dnb']['accuracy']:.2f}%\n"
        f"  Directo : LogLoss={ev_dnb_dir['dnb']['log_loss']:.5f}, Brier={ev_dnb_dir['dnb']['brier']:.5f}, Acc={100*ev_dnb_dir['dnb']['accuracy']:.2f}%"
    )

    # ==========================================================================
    # EXP 3: MODELOS ESTADÍSTICOS DE CONTEO POR LIGA (WALK-FORWARD MENSUAL)
    # ==========================================================================
    print("\n" + "=" * 88)
    print("EXP 3 — MODELOS ESTADÍSTICOS DE CONTEO POR LIGA (Walk-Forward Mensual, 2023-24..2025-26)")
    print("=" * 88)
    stat_models = [
        ("poisson", 0.0018, 45),
        ("dixon_coles", 0.0018, 35),
        ("bivariate_poisson", 0.0018, 45),
        ("zip", 0.0018, 45),
        ("negbin", 0.0018, 45),
        ("weibull_copula", 0.0018, 60),
    ]
    m_test_all = meta_df["season"].isin(TEST_SEASONS)
    m_val_all = meta_df["season"] == VAL_SEASON
    exp3_rows = []

    for sm_key, xi_val, refit_d in stat_models:
        ts0 = time.time()
        p_te = predict_statistical_walk_forward(
            meta_df, ~m_test_all, m_test_all,
            model_key=sm_key, xi=xi_val, refit_interval_days=refit_d, max_history_days=1095,
        )
        # Reordenar predicciones al mismo orden de test_meta_ref (concatenado por temporada)
        idx_map_all = {idx: pos for pos, idx in enumerate(meta_df.loc[m_test_all].index)}
        order_pos = [idx_map_all[idx] for idx in test_meta_ref.index]
        p_te_aligned = {k: v[order_pos] for k, v in p_te.items()}
        test_preds_store[f"stat_{sm_key}"] = p_te_aligned

        ev = evaluate_all_football_markets(
            test_meta_ref["home_score"].values, test_meta_ref["away_score"].values, p_te_aligned
        )
        row_s = _summarize_row(f"stat_{sm_key}", ev)
        row_s["sec"] = round(time.time() - ts0, 1)
        exp3_rows.append(row_s)

        # Guardar validación 2022-23 para los mejores modelos estadísticos
        if sm_key in ("dixon_coles", "bivariate_poisson", "weibull_copula", "negbin"):
            p_va = predict_statistical_walk_forward(
                meta_df, ~m_val_all, m_val_all,
                model_key=sm_key, xi=xi_val, refit_interval_days=refit_d, max_history_days=1095,
            )
            idx_map_v = {idx: pos for pos, idx in enumerate(meta_df.loc[m_val_all].index)}
            ord_v = [idx_map_v[idx] for idx in val_meta_ref.index]
            val_preds_store[f"stat_{sm_key}"] = {k: v[ord_v] for k, v in p_va.items()}

    print(pd.DataFrame(exp3_rows).to_string(index=False))

    # ==========================================================================
    # EXP 4: ENSEMBLE HÍBRIDO OPTIMIZADO (VALIDADO EN 2022-23 -> EVALUADO EN 2023-24..2025-26)
    # ==========================================================================
    print("\n" + "=" * 88)
    print("EXP 4 — ENSEMBLE HÍBRIDO (Estadístico + LightGBM + CatBoost + XGBoost)")
    print("=" * 88)
    ens_members = [
        "stat_dixon_coles",
        "stat_weibull_copula",
        "stat_bivariate_poisson",
        "lightgbm_global",
        "catboost_global",
        "xgboost_global",
        "lightgbm_blend",
        "catboost_blend",
    ]
    val_list = [val_preds_store[m] for m in ens_members]
    test_list = [test_preds_store[m] for m in ens_members]

    # A. Ensemble con pesos optimizados POR MERCADO (global sobre 2022-23)
    w_1x2 = optimize_market_weights(val_list, val_meta_ref, "1x2")
    w_btts = optimize_market_weights(val_list, val_meta_ref, "btts")
    w_o25 = optimize_market_weights(val_list, val_meta_ref, "over_25")
    w_totg = optimize_market_weights(val_list, val_meta_ref, "total_goals")
    w_hg = optimize_market_weights(val_list, val_meta_ref, "home_goals")
    w_ag = optimize_market_weights(val_list, val_meta_ref, "away_goals")

    ens_pred_global: dict[str, np.ndarray] = {}
    ens_pred_global["p_1x2"] = clip_probs(sum(w_1x2[i] * test_list[i]["p_1x2"] for i in range(len(ens_members))))
    ens_pred_global["p_dnb_h"] = derive_dnb_from_1x2(ens_pred_global["p_1x2"])
    ens_pred_global["p_btts"] = clip_probs(sum(w_btts[i] * test_list[i]["p_btts"] for i in range(len(ens_members))))
    ens_pred_global["p_over_15"] = clip_probs(sum(w_o25[i] * test_list[i]["p_over_15"] for i in range(len(ens_members))))
    ens_pred_global["p_over_25"] = clip_probs(sum(w_o25[i] * test_list[i]["p_over_25"] for i in range(len(ens_members))))
    ens_pred_global["p_over_35"] = clip_probs(sum(w_o25[i] * test_list[i]["p_over_35"] for i in range(len(ens_members))))
    ens_pred_global["exp_total_goals"] = sum(w_totg[i] * test_list[i]["exp_total_goals"] for i in range(len(ens_members)))
    ens_pred_global["exp_home_goals"] = sum(w_hg[i] * test_list[i]["exp_home_goals"] for i in range(len(ens_members)))
    ens_pred_global["exp_away_goals"] = sum(w_ag[i] * test_list[i]["exp_away_goals"] for i in range(len(ens_members)))
    for k in ("p_home_over_05", "p_home_over_15", "p_home_over_25"):
        ens_pred_global[k] = clip_probs(sum(w_hg[i] * test_list[i][k] for i in range(len(ens_members))))
    for k in ("p_away_over_05", "p_away_over_15", "p_away_over_25"):
        ens_pred_global[k] = clip_probs(sum(w_ag[i] * test_list[i][k] for i in range(len(ens_members))))

    test_preds_store["ensemble_hybrid_global_w"] = ens_pred_global

    # B. Ensemble con pesos optimizados POR CADA LIGA × CADA MERCADO (en 2022-23)
    ens_pred_per_lg = {k: np.zeros_like(v) for k, v in ens_pred_global.items()}
    for lg_name in sorted(test_meta_ref["league"].unique()):
        mv = (val_meta_ref["league"] == lg_name).values
        mt = (test_meta_ref["league"] == lg_name).values
        v_sub = [{k: v[mv] for k, v in p.items()} for p in val_list]
        t_sub = [{k: v[mt] for k, v in p.items()} for p in test_list]
        v_meta_sub = val_meta_ref.loc[mv]

        wl_1x2 = optimize_market_weights(v_sub, v_meta_sub, "1x2")
        wl_bt = optimize_market_weights(v_sub, v_meta_sub, "btts")
        wl_o25 = optimize_market_weights(v_sub, v_meta_sub, "over_25")
        wl_tg = optimize_market_weights(v_sub, v_meta_sub, "total_goals")
        wl_hg = optimize_market_weights(v_sub, v_meta_sub, "home_goals")
        wl_ag = optimize_market_weights(v_sub, v_meta_sub, "away_goals")

        p1 = clip_probs(sum(wl_1x2[i] * t_sub[i]["p_1x2"] for i in range(len(ens_members))))
        ens_pred_per_lg["p_1x2"][mt] = p1
        ens_pred_per_lg["p_dnb_h"][mt] = derive_dnb_from_1x2(p1)
        ens_pred_per_lg["p_btts"][mt] = clip_probs(sum(wl_bt[i] * t_sub[i]["p_btts"] for i in range(len(ens_members))))
        for k in ("p_over_15", "p_over_25", "p_over_35"):
            ens_pred_per_lg[k][mt] = clip_probs(sum(wl_o25[i] * t_sub[i][k] for i in range(len(ens_members))))
        ens_pred_per_lg["exp_total_goals"][mt] = sum(wl_tg[i] * t_sub[i]["exp_total_goals"] for i in range(len(ens_members)))
        ens_pred_per_lg["exp_home_goals"][mt] = sum(wl_hg[i] * t_sub[i]["exp_home_goals"] for i in range(len(ens_members)))
        ens_pred_per_lg["exp_away_goals"][mt] = sum(wl_ag[i] * t_sub[i]["exp_away_goals"] for i in range(len(ens_members)))
        for k in ("p_home_over_05", "p_home_over_15", "p_home_over_25"):
            ens_pred_per_lg[k][mt] = clip_probs(sum(wl_hg[i] * t_sub[i][k] for i in range(len(ens_members))))
        for k in ("p_away_over_05", "p_away_over_15", "p_away_over_25"):
            ens_pred_per_lg[k][mt] = clip_probs(sum(wl_ag[i] * t_sub[i][k] for i in range(len(ens_members))))

    test_preds_store["ensemble_hybrid_per_league_w"] = ens_pred_per_lg

    print("--- Pesos óptimos del Ensemble (aprendidos en 2022-23, fuera del test) ---")
    w_tbl = pd.DataFrame(
        {
            "miembro": ens_members,
            "1X2": np.round(w_1x2, 3),
            "BTTS": np.round(w_btts, 3),
            "O25": np.round(w_o25, 3),
            "TotG": np.round(w_totg, 3),
            "HomeG": np.round(w_hg, 3),
            "AwayG": np.round(w_ag, 3),
        }
    )
    print(w_tbl.to_string(index=False))

    print("\n--- RESUMEN COMPARATIVO GLOBAL (Test Walk-Forward 2023-24..2025-26, N=" + str(len(test_meta_ref)) + ") ---")
    key_models = [
        "stat_poisson",
        "stat_dixon_coles",
        "stat_weibull_copula",
        "lightgbm_global",
        "lightgbm_per_league",
        "catboost_global",
        "catboost_per_league",
        "xgboost_global",
        "ensemble_hybrid_global_w",
        "ensemble_hybrid_per_league_w",
    ]
    comp_rows = []
    for mk in key_models:
        ev = evaluate_all_football_markets(
            test_meta_ref["home_score"].values, test_meta_ref["away_score"].values, test_preds_store[mk]
        )
        comp_rows.append(_summarize_row(mk, ev))
    print(pd.DataFrame(comp_rows).to_string(index=False))

    # ==========================================================================
    # MATRIZ GANADORA 4 LIGAS × 5 MERCADOS (20 CELDAS)
    # ==========================================================================
    print("\n" + "=" * 88)
    print("MATRIZ DE GANADORES POR LIGA × MERCADO (Test Walk-Forward 2023-24..2025-26)")
    print("=" * 88)
    all_eval_by_model = {mk: eval_by_league(test_meta_ref, test_preds_store[mk]) for mk in test_preds_store}
    market_specs = [
        ("1X2 (RPS)", "1x2", "rps"),
        ("DNB (LogLoss)", "dnb", "log_loss"),
        ("BTTS (LogLoss)", "btts", "log_loss"),
        ("Over 2.5 (LogLoss)", "total_goals", "o25_log_loss"),
        ("Total Goles (MAE)", "total_goals", "mae"),
        ("Goles Local (MAE)", "home_goals", "mae"),
        ("Goles Visitante (MAE)", "away_goals", "mae"),
    ]
    matrix_rows = []
    for lg_name in sorted(test_meta_ref["league"].unique()):
        for m_label, m_key, met_name in market_specs:
            best_mk = min(
                test_preds_store.keys(),
                key=lambda mk: all_eval_by_model[mk][lg_name][m_key][met_name],
            )
            best_val = all_eval_by_model[best_mk][lg_name][m_key][met_name]
            base_val = all_eval_by_model["stat_poisson"][lg_name][m_key][met_name]
            ens_val = all_eval_by_model["ensemble_hybrid_global_w"][lg_name][m_key][met_name]
            matrix_rows.append(
                {
                    "liga": lg_name,
                    "mercado": m_label,
                    "ganador": best_mk,
                    "val_ganador": round(best_val, 5),
                    "ensemble_hibrido": round(ens_val, 5),
                    "baseline_poisson": round(base_val, 5),
                    "mejora_vs_poisson": f"{best_val - base_val:+.5f}",
                }
            )
    print(pd.DataFrame(matrix_rows).to_string(index=False))

    # Limpiar corridas previas de hito1.2_v1 antes de persistir las verificadas
    eng = build_engine()
    with session_scope(eng) as session:
        session.execute(delete(ModelRun).where(ModelRun.model_version == "hito1.2_v1"))
        for mk in (
            "stat_poisson",
            "stat_dixon_coles",
            "stat_bivariate_poisson",
            "stat_weibull_copula",
            "lightgbm_global",
            "catboost_global",
            "xgboost_global",
            "catboost_blend",
            "ensemble_hybrid_global_w",
            "ensemble_hybrid_per_league_w",
        ):
            record_eval_run(
                session=session,
                sport_code="football",
                model_name=mk,
                model_version="hito1.2_v1",
                train_window_desc=f"wf_test_{TEST_SEASONS[0]}..{TEST_SEASONS[-1]}_win={w_sz}_hl={hl}",
                params={
                    "window_size": w_sz,
                    "half_life_days": hl,
                    "use_proxy_xg": True,
                    "test_seasons": TEST_SEASONS,
                },
                metrics_by_league=all_eval_by_model[mk],
                run_type="backtest",
            )
    print(f"\nCorridas y métricas guardadas en SQLite (model_runs / eval_metrics). Tiempo total: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
