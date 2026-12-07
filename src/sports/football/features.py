"""Ingeniería de features estrictamente pre-partido (Zero Data Leakage) para Fútbol MVP.

Construye 9 familias de variables (160 features):
- F1_Ratings        : Elo, brechas, probabilidad Elo, Elo momentum (5/10) y Pi-Ratings por liga.
- F2_Goals_EWMA     : Goles EWMA (5/10), separados Local/Visitante y 1.er/2.º tiempo.
- F3_Volatility_Std : Desviaciones estándar móviles (volatilidad goleadora y de tiros).
- F4_Shots_Eff      : Tiros, tiros al arco, córners, disciplina y ratios de eficiencia/portero.
- F5_Momentum       : Tendencias (EWMA5-EWMA15), pendientes OLS (6p), residuo ajustado por Elo y rachas.
- F6_Market_Clash   : Tasas de gol marcado / portería a cero / O2.5 / BTTS e interacciones de cruce.
- F7_Context_League : Días de descanso, congestión 14d, progreso temporada, ascendidos y perfil de liga.
- F8_H2H            : Historial directo (últimos 5 enfrentamientos previos).
- F9_Understat_xG   : xG, npxG, std/tendencia npxG, suerte finalización/defensiva, PPDA, deep, xPTS.

Incluye además:
- Imputación causal opcional `proxy_xG` (entrenada solo con historial previo etiquetado) para
  cubrir Bundesliga y temporadas recientes mientras Understat esté en mantenimiento.
- Perfiles de features seleccionados por mercado (`MARKET_FEATURE_SETS`) basados en EDA OOS.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd
import penaltyblog as pb
from sklearn.linear_model import Ridge
from sqlalchemy import Engine, text

from src.core.db import build_engine


# ==============================================================================
# CARGA DESDE SQLITE
# ==============================================================================

def load_football_matches(
    engine: Engine | None = None,
    include_scheduled: bool = False,
) -> pd.DataFrame:
    """Carga partidos de Fútbol con sus estadísticas crudas.

    Si `include_scheduled=True`, incluye también partidos futuros (`status='scheduled'`)
    para generar features pre-partido y predicciones en producción.
    """
    eng = engine or build_engine()
    where_clause = (
        "WHERE sp.code = 'football' AND ((e.home_score IS NOT NULL AND e.away_score IS NOT NULL) OR e.status = 'scheduled')"
        if include_scheduled
        else "WHERE sp.code = 'football' AND e.home_score IS NOT NULL AND e.away_score IS NOT NULL"
    )
    query = text(
        f"""
        SELECT
            e.id AS event_id,
            e.league_id,
            l.name AS league,
            e.season,
            e.event_date,
            e.event_datetime_utc,
            e.status,
            e.home_id,
            e.away_id,
            ph.canonical_name AS home_team,
            pa.canonical_name AS away_team,
            e.home_score,
            e.away_score,
            e.ht_home_score,
            e.ht_away_score,
            MAX(CASE WHEN s.metric_name='elo_pre' AND s.side='home' THEN s.metric_value END) AS elo_home,
            MAX(CASE WHEN s.metric_name='elo_pre' AND s.side='away' THEN s.metric_value END) AS elo_away,
            MAX(CASE WHEN s.metric_name='shots' AND s.side='home' THEN s.metric_value END) AS shots_home,
            MAX(CASE WHEN s.metric_name='shots' AND s.side='away' THEN s.metric_value END) AS shots_away,
            MAX(CASE WHEN s.metric_name='shots_on_target' AND s.side='home' THEN s.metric_value END) AS sot_home,
            MAX(CASE WHEN s.metric_name='shots_on_target' AND s.side='away' THEN s.metric_value END) AS sot_away,
            MAX(CASE WHEN s.metric_name='corners' AND s.side='home' THEN s.metric_value END) AS corners_home,
            MAX(CASE WHEN s.metric_name='corners' AND s.side='away' THEN s.metric_value END) AS corners_away,
            MAX(CASE WHEN s.metric_name='fouls' AND s.side='home' THEN s.metric_value END) AS fouls_home,
            MAX(CASE WHEN s.metric_name='fouls' AND s.side='away' THEN s.metric_value END) AS fouls_away,
            MAX(CASE WHEN s.metric_name='yellow_cards' AND s.side='home' THEN s.metric_value END) AS yellow_home,
            MAX(CASE WHEN s.metric_name='yellow_cards' AND s.side='away' THEN s.metric_value END) AS yellow_away,
            MAX(CASE WHEN s.metric_name='red_cards' AND s.side='home' THEN s.metric_value END) AS red_home,
            MAX(CASE WHEN s.metric_name='red_cards' AND s.side='away' THEN s.metric_value END) AS red_away,
            MAX(CASE WHEN s.metric_name='xg' AND s.side='home' THEN s.metric_value END) AS xg_home,
            MAX(CASE WHEN s.metric_name='xg' AND s.side='away' THEN s.metric_value END) AS xg_away,
            MAX(CASE WHEN s.metric_name='npxg' AND s.side='home' THEN s.metric_value END) AS npxg_home,
            MAX(CASE WHEN s.metric_name='npxg' AND s.side='away' THEN s.metric_value END) AS npxg_away,
            MAX(CASE WHEN s.metric_name='ppda' AND s.side='home' THEN s.metric_value END) AS ppda_home,
            MAX(CASE WHEN s.metric_name='ppda' AND s.side='away' THEN s.metric_value END) AS ppda_away,
            MAX(CASE WHEN s.metric_name='deep' AND s.side='home' THEN s.metric_value END) AS deep_home,
            MAX(CASE WHEN s.metric_name='deep' AND s.side='away' THEN s.metric_value END) AS deep_away,
            MAX(CASE WHEN s.metric_name='xpts' AND s.side='home' THEN s.metric_value END) AS xpts_home,
            MAX(CASE WHEN s.metric_name='xpts' AND s.side='away' THEN s.metric_value END) AS xpts_away
        FROM events e
        JOIN sports sp ON sp.id = e.sport_id
        JOIN leagues l ON l.id = e.league_id
        JOIN participants ph ON ph.id = e.home_id
        JOIN participants pa ON pa.id = e.away_id
        LEFT JOIN event_stats s ON s.event_id = e.id
        {where_clause}
        GROUP BY e.id
        ORDER BY e.event_date, e.id
        """
    )
    with eng.connect() as conn:
        df = pd.read_sql(query, conn)

    df["event_date"] = pd.to_datetime(df["event_date"])
    is_fin = df["home_score"].notna() & df["away_score"].notna()
    has_ht = is_fin & df["ht_home_score"].notna() & df["ht_away_score"].notna()
    df["ht_home_score"] = np.where(has_ht, df["ht_home_score"], np.nan)
    df["ht_away_score"] = np.where(has_ht, df["ht_away_score"], np.nan)
    df["h2_home_score"] = np.where(has_ht, df["home_score"] - df["ht_home_score"], np.nan)
    df["h2_away_score"] = np.where(has_ht, df["away_score"] - df["ht_away_score"], np.nan)
    df["total_goals"] = np.where(is_fin, df["home_score"] + df["away_score"], np.nan)
    df["goal_diff"] = np.where(is_fin, df["home_score"] - df["away_score"], np.nan)
    df["over_15"] = np.where(is_fin, (df["total_goals"] > 1.5).astype(float), np.nan)
    df["over_25"] = np.where(is_fin, (df["total_goals"] > 2.5).astype(float), np.nan)
    df["over_35"] = np.where(is_fin, (df["total_goals"] > 3.5).astype(float), np.nan)
    df["btts"] = np.where(is_fin, ((df["home_score"] > 0) & (df["away_score"] > 0)).astype(float), np.nan)
    df["result_1x2"] = np.where(
        ~is_fin,
        np.nan,
        np.where(
            df["home_score"] > df["away_score"],
            0.0,
            np.where(df["home_score"] == df["away_score"], 1.0, 2.0),
        ),
    )
    df["has_real_xg"] = df["npxg_home"].notna().astype(int)
    return df


# ==============================================================================
# IMPUTADOR CAUSAL DE PROXY XG / DEEP / PPDA / XPTS (POST-PARTIDO -> SOLO HISTORICO)
# ==============================================================================

def enrich_with_causal_proxy_xg(df: pd.DataFrame) -> pd.DataFrame:
    """Estima métricas proxy de partido (xg, npxg, deep, ppda, xpts) donde falte Understat.

    IMPORTANTE (cero fuga temporal):
    - Estas estimaciones describen el partido YA JUGADO a partir de sus estadísticas reales
      (tiros, tiros al arco, córners, goles, Elo), y luego en `build_feature_matrix` SOLO
      se consumen como historial de partidos ANTERIORES (`shift(1)`).
    - Además, para no filtrar relaciones futuras, el modelo proxy para cada temporada `S` se
      entrena únicamente con partidos etiquetados de temporadas `<= S` (o todas las previas
      disponibles si `S` no tiene etiquetas propias, como `2025-26` y `2026-27`).
    """
    out = df.copy()
    seasons = sorted(out["season"].unique())

    # Construir tabla a nivel equipo-partido para entrenar un único estimador simétrico
    def _side_frame(sub: pd.DataFrame, side: str) -> pd.DataFrame:
        opp = "away" if side == "home" else "home"
        is_home = 1.0 if side == "home" else 0.0
        return pd.DataFrame(
            {
                "is_home": is_home,
                "goals_f": sub[f"{side}_score"].astype(float),
                "goals_a": sub[f"{opp}_score"].astype(float),
                "shots_f": sub[f"shots_{side}"].fillna(11.0).astype(float),
                "shots_a": sub[f"shots_{opp}"].fillna(11.0).astype(float),
                "sot_f": sub[f"sot_{side}"].fillna(4.0).astype(float),
                "sot_a": sub[f"sot_{opp}"].fillna(4.0).astype(float),
                "cor_f": sub[f"corners_{side}"].fillna(5.0).astype(float),
                "cor_a": sub[f"corners_{opp}"].fillna(5.0).astype(float),
                "elo_diff": (sub[f"elo_{side}"] - sub[f"elo_{opp}"]).fillna(0.0).astype(float),
            },
            index=sub.index,
        )

    targets = ["xg", "npxg", "deep", "ppda", "xpts"]
    real_mask_col = out["has_real_xg"] == 1 if "has_real_xg" in out.columns else out["npxg_home"].notna()
    has_boxscore = out["shots_home"].notna() & out["shots_away"].notna()
    for seas in seasons:
        mask_seas = out["season"] == seas
        # Solo estimar proxy_xG en partidos YA JUGADOS con tiros reales (no inventar desde constantes 11/4/5)
        mask_missing = (
            mask_seas
            & out["npxg_home"].isna()
            & out["home_score"].notna()
            & out["away_score"].notna()
            & has_boxscore
        )
        if not mask_missing.any():
            continue

        # Entrenar estrictamente con partidos con Understat REAL (no auto-entrenar con proxy sintético previo)
        train_pool = out[(out["season"] < seas) & real_mask_col & out["home_score"].notna()]
        if len(train_pool) < 500:
            # Solo en la temporada inicial 2014-15 (warm-up) se omite proxy si no hay historial previo
            continue
        if train_pool.empty:
            continue

        X_tr = pd.concat([_side_frame(train_pool, "home"), _side_frame(train_pool, "away")], ignore_index=True)
        miss_df = out.loc[mask_missing]
        X_h = _side_frame(miss_df, "home")
        X_a = _side_frame(miss_df, "away")

        for t in targets:
            y_tr = pd.concat(
                [train_pool[f"{t}_home"].astype(float), train_pool[f"{t}_away"].astype(float)],
                ignore_index=True,
            )
            valid = y_tr.notna()
            reg = Ridge(alpha=10.0)
            reg.fit(X_tr.loc[valid], y_tr.loc[valid])
            pred_h = np.clip(reg.predict(X_h), 0.05 if t != "xpts" else 0.0, 3.0 if t == "xpts" else 50.0)
            pred_a = np.clip(reg.predict(X_a), 0.05 if t != "xpts" else 0.0, 3.0 if t == "xpts" else 50.0)
            out.loc[mask_missing, f"{t}_home"] = pred_h
            out.loc[mask_missing, f"{t}_away"] = pred_a

    return out


# ==============================================================================
# HELPERS DE SERIES TEMPORALES
# ==============================================================================

def _ewma(vals: Any, span: int) -> float:
    if not vals:
        return np.nan
    seq = list(vals)
    alpha = 2.0 / (span + 1.0)
    res = seq[0]
    for v in seq[1:]:
        res = alpha * v + (1.0 - alpha) * res
    return float(res)


def _mean_last(vals: Any, n: int) -> float:
    if not vals:
        return np.nan
    return float(np.mean(list(vals)[-n:]))


def _std_last(vals: Any, n: int) -> float:
    if len(vals) < 3:
        return np.nan
    return float(np.std(list(vals)[-n:], ddof=1))


def _slope_last(vals: Any, n: int = 6) -> float:
    if len(vals) < 3:
        return 0.0
    sub = np.asarray(list(vals)[-n:], dtype=float)
    x = np.arange(len(sub), dtype=float)
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    return float(np.dot(xc, sub - sub.mean()) / denom) if denom > 0 else 0.0


def _streak(flags: list[int]) -> int:
    c = 0
    for f in reversed(flags):
        if f:
            c += 1
        else:
            break
    return c


# ==============================================================================
# CONSTRUCCIÓN DE FEATURES (ZERO DATA LEAKAGE)
# ==============================================================================

FEATURE_GROUPS: dict[str, list[str]] = {
    "F1_Ratings": [
        "elo_home", "elo_away", "elo_diff", "elo_sum", "elo_prob_h",
        "elo_delta5_h", "elo_delta5_a", "elo_delta10_h", "elo_delta10_a",
        "pi_h_home", "pi_h_away", "pi_a_home", "pi_a_away", "pi_diff_venue", "pi_diff_overall",
    ],
    "F2_Goals_EWMA": [
        "h_gf_e5", "h_gf_e10", "h_ga_e5", "h_ga_e10",
        "a_gf_e5", "a_gf_e10", "a_ga_e5", "a_ga_e10",
        "h_gf_home_e10", "h_ga_home_e10", "a_gf_away_e10", "a_ga_away_e10",
        "h_ht_gf_e10", "h_ht_ga_e10", "a_ht_gf_e10", "a_ht_ga_e10",
        "h_h2_gf_e10", "a_h2_gf_e10", "h_totg_e10", "a_totg_e10",
    ],
    "F3_Volatility_Std": [
        "h_gf_std10", "h_ga_std10", "a_gf_std10", "a_ga_std10",
        "h_totg_std10", "a_totg_std10", "h_sot_std10", "a_sot_std10", "match_vol_sum",
    ],
    "F4_Shots_Eff": [
        "h_sh_f_e10", "h_sh_a_e10", "a_sh_f_e10", "a_sh_a_e10",
        "h_sot_f_e5", "h_sot_f_e10", "h_sot_a_e10", "a_sot_f_e5", "a_sot_f_e10", "a_sot_a_e10",
        "h_cor_f_e10", "h_cor_a_e10", "a_cor_f_e10", "a_cor_a_e10",
        "h_fouls_e10", "a_fouls_e10", "h_yel_e10", "a_yel_e10", "h_red_r10", "a_red_r10",
        "h_shot_acc", "a_shot_acc", "h_conv_r", "a_conv_r", "h_gk_save", "a_gk_save",
        "h_sot_dom", "a_sot_dom", "sot_dom_diff", "sh_diff_e10", "sot_diff_e10",
    ],
    "F5_Momentum": [
        "h_gf_trend", "a_gf_trend", "h_ga_trend", "a_ga_trend",
        "h_sot_trend", "a_sot_trend", "h_pts_e5", "a_pts_e5",
        "h_pts_trend", "a_pts_trend", "h_gd_slope6", "a_gd_slope6",
        "h_sot_slope6", "a_sot_slope6", "h_opp_adj_mom", "a_opp_adj_mom",
        "h_win_streak", "a_win_streak", "h_score_streak", "a_score_streak",
    ],
    "F6_Market_Clash": [
        "h_score_r10", "a_score_r10", "h_cs_r10", "a_cs_r10",
        "h_score_home_r8", "a_score_away_r8", "h_cs_home_r8", "a_cs_away_r8",
        "h_o25_r10", "a_o25_r10", "h_btts_r10", "a_btts_r10",
        "atk_def_home", "atk_def_away", "atk_def_venue_h", "atk_def_venue_a",
        "expected_tot_proxy", "sot_clash_h", "sot_clash_a", "btts_clash_proxy",
    ],
    "F7_Context_League": [
        "rest_h", "rest_a", "rest_diff", "g14_h", "g14_a", "seas_prog",
        "is_prom_h", "is_prom_a", "lg_avg_g", "lg_o25", "lg_btts_r", "lg_hw_r",
    ],
    "F8_H2H": ["h2h_n", "h2h_gd", "h2h_tg", "h2h_bt"],
    "F9_Understat_xG": [
        "h_npxg_f_e5", "h_npxg_f_e10", "h_npxg_a_e5", "h_npxg_a_e10",
        "a_npxg_f_e5", "a_npxg_f_e10", "a_npxg_a_e5", "a_npxg_a_e10",
        "h_npxg_std10", "a_npxg_std10", "h_npxg_trend", "a_npxg_trend",
        "h_fin_luck", "a_fin_luck", "h_def_luck", "a_def_luck",
        "h_ppda_e10", "a_ppda_e10", "ppda_clash",
        "h_deep_e10", "a_deep_e10", "deep_sum",
        "h_xpts_e10", "a_xpts_e10", "xpts_diff",
        "npxg_clash_h", "npxg_clash_a", "npxg_clash_tot", "npxg_net_diff",
    ],
}

# Subconjuntos de features especializados por mercado (respaldados por EDA OOS)
MARKET_FEATURE_SETS: dict[str, list[str]] = {
    # 1X2 & DNB: set compacto de fuerza, dominio territorial y calidad de ocasiones (evita ruido)
    "1x2": (
        FEATURE_GROUPS["F1_Ratings"]
        + [
            "sot_dom_diff", "sh_diff_e10", "sot_diff_e10",
            "h_sot_f_e10", "h_sot_a_e10", "a_sot_f_e10", "a_sot_a_e10",
            "h_cor_f_e10", "h_cor_a_e10", "a_cor_f_e10", "a_cor_a_e10",
            "h_gf_home_e10", "h_ga_home_e10", "a_gf_away_e10", "a_ga_away_e10",
            "h_opp_adj_mom", "a_opp_adj_mom",
            "rest_diff", "is_prom_h", "is_prom_a", "lg_hw_r",
        ]
        + [
            "h_npxg_f_e10", "h_npxg_a_e10", "a_npxg_f_e10", "a_npxg_a_e10",
            "h_deep_e10", "a_deep_e10", "h_fin_luck", "a_fin_luck",
            "h_def_luck", "a_def_luck", "xpts_diff", "npxg_clash_h", "npxg_clash_a", "npxg_net_diff",
        ]
    ),
    # Total Goles / O/U: ritmo, deep_sum, npxg_clash_tot, tiros, córners, momentum, H2H y perfil liga
    "total_goals": (
        FEATURE_GROUPS["F1_Ratings"]
        + FEATURE_GROUPS["F2_Goals_EWMA"]
        + [
            "h_sh_f_e10", "h_sh_a_e10", "a_sh_f_e10", "a_sh_a_e10",
            "h_sot_f_e10", "h_sot_a_e10", "a_sot_f_e10", "a_sot_a_e10",
            "h_cor_f_e10", "h_cor_a_e10", "a_cor_f_e10", "a_cor_a_e10",
            "h_shot_acc", "a_shot_acc", "h_gk_save", "a_gk_save",
        ]
        + FEATURE_GROUPS["F5_Momentum"]
        + FEATURE_GROUPS["F6_Market_Clash"]
        + FEATURE_GROUPS["F7_Context_League"]
        + FEATURE_GROUPS["F8_H2H"]
        + FEATURE_GROUPS["F9_Understat_xG"]
    ),
    # BTTS: córners, precisión de tiro, tasas scoring/CS, deep, npxG (media/std/tendencia), H2H y liga
    "btts": (
        ["elo_home", "elo_away", "elo_diff", "elo_sum", "elo_prob_h", "pi_diff_venue", "pi_diff_overall"]
        + [
            "h_gf_e10", "h_ga_e10", "a_gf_e10", "a_ga_e10",
            "h_gf_home_e10", "h_ga_home_e10", "a_gf_away_e10", "a_ga_away_e10",
            "h_ht_gf_e10", "h_ht_ga_e10", "a_ht_gf_e10", "a_ht_ga_e10",
        ]
        + [
            "h_cor_f_e10", "h_cor_a_e10", "a_cor_f_e10", "a_cor_a_e10",
            "h_sot_f_e10", "h_sot_a_e10", "a_sot_f_e10", "a_sot_a_e10",
            "h_shot_acc", "a_shot_acc", "h_gk_save", "a_gk_save",
        ]
        + ["h_gf_trend", "a_gf_trend", "h_ga_trend", "a_ga_trend", "h_sot_trend", "a_sot_trend"]
        + FEATURE_GROUPS["F6_Market_Clash"]
        + ["lg_avg_g", "lg_btts_r", "lg_o25", "seas_prog", "rest_diff"]
        + FEATURE_GROUPS["F8_H2H"]
        + FEATURE_GROUPS["F9_Understat_xG"]
    ),
    # Goles Local: fuerza relativa + presión ofensiva local + vulnerabilidad visitante + suerte defensiva
    "home_goals": (
        FEATURE_GROUPS["F1_Ratings"]
        + [
            "h_gf_e5", "h_gf_e10", "h_gf_home_e10", "h_ht_gf_e10", "h_h2_gf_e10",
            "a_ga_e5", "a_ga_e10", "a_ga_away_e10", "a_ht_ga_e10",
        ]
        + [
            "h_sh_f_e10", "a_sh_a_e10", "h_sot_f_e5", "h_sot_f_e10", "a_sot_a_e10",
            "h_cor_f_e10", "a_cor_a_e10", "sh_diff_e10", "sot_diff_e10", "sot_dom_diff",
            "h_shot_acc", "h_conv_r", "a_gk_save",
        ]
        + ["h_gf_trend", "a_ga_trend", "h_sot_trend", "h_gd_slope6", "h_opp_adj_mom", "h_score_streak"]
        + ["h_score_r10", "h_score_home_r8", "a_cs_r10", "a_cs_away_r8", "atk_def_home", "atk_def_venue_h", "sot_clash_h"]
        + ["lg_avg_g", "rest_diff", "is_prom_h", "is_prom_a"]
        + [
            "h_npxg_f_e5", "h_npxg_f_e10", "a_npxg_a_e5", "a_npxg_a_e10",
            "h_npxg_trend", "h_fin_luck", "a_def_luck", "h_deep_e10", "deep_sum",
            "a_ppda_e10", "ppda_clash", "npxg_clash_h", "npxg_clash_tot", "npxg_net_diff",
        ]
    ),
    # Goles Visitante: incluye F3_Volatility_Std (top 5 en EDA OOS!) + ataque visitante + defensa local
    "away_goals": (
        FEATURE_GROUPS["F1_Ratings"]
        + [
            "a_gf_e5", "a_gf_e10", "a_gf_away_e10", "a_ht_gf_e10", "a_h2_gf_e10",
            "h_ga_e5", "h_ga_e10", "h_ga_home_e10", "h_ht_ga_e10", "h_gf_home_e10",
        ]
        + FEATURE_GROUPS["F3_Volatility_Std"]
        + [
            "a_sh_f_e10", "h_sh_a_e10", "a_sot_f_e5", "a_sot_f_e10", "h_sot_a_e10",
            "a_cor_f_e10", "h_cor_a_e10", "sh_diff_e10", "sot_diff_e10", "sot_dom_diff",
            "a_shot_acc", "a_conv_r", "h_gk_save",
        ]
        + ["a_gf_trend", "h_ga_trend", "a_sot_trend", "a_gd_slope6", "a_opp_adj_mom", "a_score_streak"]
        + ["a_score_r10", "a_score_away_r8", "h_cs_r10", "h_cs_home_r8", "atk_def_away", "atk_def_venue_a", "sot_clash_a"]
        + ["lg_avg_g", "rest_diff", "is_prom_h", "is_prom_a", "h2h_tg"]
        + [
            "a_npxg_f_e5", "a_npxg_f_e10", "h_npxg_a_e5", "h_npxg_a_e10",
            "a_npxg_trend", "a_fin_luck", "h_def_luck", "a_deep_e10", "deep_sum",
            "h_ppda_e10", "ppda_clash", "npxg_clash_a", "npxg_clash_tot", "npxg_net_diff",
        ]
    ),
}
MARKET_FEATURE_SETS["dnb"] = list(MARKET_FEATURE_SETS["1x2"])


def build_feature_matrix(
    raw_df: pd.DataFrame,
    use_proxy_xg: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye la matriz de features 100 % pre-partido alineada índice a índice con `raw_df`.

    Retorna `(meta_and_targets_df, features_df)`.
    """
    sort_cols = ["event_date", "event_datetime_utc", "event_id"] if "event_datetime_utc" in raw_df.columns else ["event_date", "event_id"]
    df = raw_df.sort_values(sort_cols, na_position="last").reset_index(drop=True)
    if use_proxy_xg:
        df = enrich_with_causal_proxy_xg(df)

    pi_systems: dict[int, pb.ratings.PiRatingSystem] = {}
    hist: dict[int, dict[str, deque]] = defaultdict(lambda: defaultdict(lambda: deque(maxlen=40)))
    hist_home: dict[int, dict[str, deque]] = defaultdict(lambda: defaultdict(lambda: deque(maxlen=30)))
    hist_away: dict[int, dict[str, deque]] = defaultdict(lambda: defaultdict(lambda: deque(maxlen=30)))
    dates_played: dict[int, list[pd.Timestamp]] = defaultdict(list)
    season_games: dict[tuple[int, str], int] = defaultdict(int)
    prev_season_teams: dict[tuple[int, str], set[int]] = defaultdict(set)

    seasons_order = sorted(df["season"].unique())
    prev_season_map = {seasons_order[i]: seasons_order[i - 1] for i in range(1, len(seasons_order))}
    for (lg_id, seas), grp in df.groupby(["league_id", "season"]):
        prev_season_teams[(int(lg_id), str(seas))] = set(grp["home_id"]).union(set(grp["away_id"]))

    lg_goals: dict[int, deque] = defaultdict(lambda: deque(maxlen=120))
    lg_over25: dict[int, deque] = defaultdict(lambda: deque(maxlen=120))
    lg_btts: dict[int, deque] = defaultdict(lambda: deque(maxlen=120))
    lg_homewin: dict[int, deque] = defaultdict(lambda: deque(maxlen=120))
    h2h_hist: dict[tuple[int, int], deque] = defaultdict(lambda: deque(maxlen=5))

    # Buffer diario para actualizar promedios de liga solo al cambiar de día (cero fuga intra-día)
    pending_lg_date: Any = None
    pending_lg_updates: list[tuple[int, float, float, float, float]] = []

    def _flush_lg_updates() -> None:
        for lg_u, tg_u, o25_u, bt_u, hw_u in pending_lg_updates:
            lg_goals[lg_u].append(tg_u)
            lg_over25[lg_u].append(o25_u)
            lg_btts[lg_u].append(bt_u)
            lg_homewin[lg_u].append(hw_u)
        pending_lg_updates.clear()

    rows_out: list[dict[str, float]] = []

    for r in df.itertuples(index=False):
        dt = r.event_date
        if pending_lg_date is not None and dt != pending_lg_date:
            _flush_lg_updates()
        pending_lg_date = dt

        lg = int(r.league_id)
        h = int(r.home_id)
        a = int(r.away_id)
        seas = str(r.season)

        if lg not in pi_systems:
            pi_systems[lg] = pb.ratings.PiRatingSystem()
        pi_sys = pi_systems[lg]

        # Limpiar memoria zombi SOLO cuando un equipo regresa tras ausentarse >=1 temporada completa
        prev_s_chk = prev_season_map.get(seas)
        if prev_s_chk is not None:
            for pid_chk in (h, a):
                if (
                    season_games[(pid_chk, seas)] == 0
                    and pid_chk not in prev_season_teams[(lg, prev_s_chk)]
                    and dates_played[pid_chk]
                    and (dt - dates_played[pid_chk][-1]).days > 270
                ):
                    hist[pid_chk].clear()
                    hist_home[pid_chk].clear()
                    hist_away[pid_chk].clear()
                    pi_sys.team_ratings.pop(pid_chk, None)

        # ---- F1: Ratings dinámicos ----
        elo_h = float(r.elo_home) if not pd.isna(r.elo_home) else 1500.0
        elo_a = float(r.elo_away) if not pd.isna(r.elo_away) else 1500.0
        elo_diff = elo_h - elo_a
        elo_sum = elo_h + elo_a
        elo_prob_h = 1.0 / (1.0 + 10.0 ** ((elo_a - (elo_h + 65.0)) / 400.0))

        elo_hist_h = hist[h]["elo"]
        elo_hist_a = hist[a]["elo"]
        elo_delta5_h = (elo_h - elo_hist_h[-5]) if len(elo_hist_h) >= 5 else (elo_h - elo_hist_h[0] if elo_hist_h else 0.0)
        elo_delta5_a = (elo_a - elo_hist_a[-5]) if len(elo_hist_a) >= 5 else (elo_a - elo_hist_a[0] if elo_hist_a else 0.0)
        elo_delta10_h = (elo_h - elo_hist_h[-10]) if len(elo_hist_h) >= 10 else elo_delta5_h
        elo_delta10_a = (elo_a - elo_hist_a[-10]) if len(elo_hist_a) >= 10 else elo_delta5_a

        pi_h_r = pi_sys.team_ratings.get(h, {"home": 0.0, "away": 0.0})
        pi_a_r = pi_sys.team_ratings.get(a, {"home": 0.0, "away": 0.0})
        pi_h_home, pi_h_away = float(pi_h_r["home"]), float(pi_h_r["away"])
        pi_a_home, pi_a_away = float(pi_a_r["home"]), float(pi_a_r["away"])
        pi_diff_venue = pi_h_home - pi_a_away
        pi_diff_overall = 0.5 * (pi_h_home + pi_h_away) - 0.5 * (pi_a_home + pi_a_away)

        hh, ha_d = hist[h], hist[a]
        hh_v, ha_v = hist_home[h], hist_away[a]

        # ---- F2: Goles EWMA ----
        h_gf_e5, h_gf_e10 = _ewma(list(hh["gf"])[-15:], 5), _ewma(list(hh["gf"])[-25:], 10)
        h_ga_e5, h_ga_e10 = _ewma(list(hh["ga"])[-15:], 5), _ewma(list(hh["ga"])[-25:], 10)
        a_gf_e5, a_gf_e10 = _ewma(list(ha_d["gf"])[-15:], 5), _ewma(list(ha_d["gf"])[-25:], 10)
        a_ga_e5, a_ga_e10 = _ewma(list(ha_d["ga"])[-15:], 5), _ewma(list(ha_d["ga"])[-25:], 10)
        h_gf_home_e10, h_ga_home_e10 = _ewma(list(hh_v["gf"])[-20:], 8), _ewma(list(hh_v["ga"])[-20:], 8)
        a_gf_away_e10, a_ga_away_e10 = _ewma(list(ha_v["gf"])[-20:], 8), _ewma(list(ha_v["ga"])[-20:], 8)
        h_ht_gf_e10, h_ht_ga_e10 = _ewma(list(hh["ht_gf"])[-20:], 10), _ewma(list(hh["ht_ga"])[-20:], 10)
        a_ht_gf_e10, a_ht_ga_e10 = _ewma(list(ha_d["ht_gf"])[-20:], 10), _ewma(list(ha_d["ht_ga"])[-20:], 10)
        h_h2_gf_e10, a_h2_gf_e10 = _ewma(list(hh["h2_gf"])[-20:], 10), _ewma(list(ha_d["h2_gf"])[-20:], 10)
        h_totg_e10, a_totg_e10 = _ewma(list(hh["totg"])[-20:], 10), _ewma(list(ha_d["totg"])[-20:], 10)

        # ---- F3: Volatilidad ----
        h_gf_std10, h_ga_std10 = _std_last(hh["gf"], 10), _std_last(hh["ga"], 10)
        a_gf_std10, a_ga_std10 = _std_last(ha_d["gf"], 10), _std_last(ha_d["ga"], 10)
        h_totg_std10, a_totg_std10 = _std_last(hh["totg"], 10), _std_last(ha_d["totg"], 10)
        h_sot_std10, a_sot_std10 = _std_last(hh["sot_f"], 10), _std_last(ha_d["sot_f"], 10)
        match_vol_sum = (
            h_totg_std10 + a_totg_std10
            if (not np.isnan(h_totg_std10) and not np.isnan(a_totg_std10))
            else np.nan
        )

        # ---- F4: Tiros / Córners / Disciplina / Eficiencia ----
        h_sh_f_e10, h_sh_a_e10 = _ewma(list(hh["sh_f"])[-25:], 10), _ewma(list(hh["sh_a"])[-25:], 10)
        a_sh_f_e10, a_sh_a_e10 = _ewma(list(ha_d["sh_f"])[-25:], 10), _ewma(list(ha_d["sh_a"])[-25:], 10)
        h_sot_f_e5, h_sot_f_e10, h_sot_a_e10 = _ewma(list(hh["sot_f"])[-15:], 5), _ewma(list(hh["sot_f"])[-25:], 10), _ewma(list(hh["sot_a"])[-25:], 10)
        a_sot_f_e5, a_sot_f_e10, a_sot_a_e10 = _ewma(list(ha_d["sot_f"])[-15:], 5), _ewma(list(ha_d["sot_f"])[-25:], 10), _ewma(list(ha_d["sot_a"])[-25:], 10)
        h_cor_f_e10, h_cor_a_e10 = _ewma(list(hh["cor_f"])[-25:], 10), _ewma(list(hh["cor_a"])[-25:], 10)
        a_cor_f_e10, a_cor_a_e10 = _ewma(list(ha_d["cor_f"])[-25:], 10), _ewma(list(ha_d["cor_a"])[-25:], 10)
        h_fouls_e10, a_fouls_e10 = _ewma(list(hh["fouls"])[-20:], 10), _ewma(list(ha_d["fouls"])[-20:], 10)
        h_yel_e10, a_yel_e10 = _ewma(list(hh["yel"])[-20:], 10), _ewma(list(ha_d["yel"])[-20:], 10)
        h_red_r10, a_red_r10 = _mean_last(hh["red"], 10), _mean_last(ha_d["red"], 10)

        h_shot_acc = (h_sot_f_e10 / h_sh_f_e10) if (not np.isnan(h_sh_f_e10) and h_sh_f_e10 > 0) else np.nan
        a_shot_acc = (a_sot_f_e10 / a_sh_f_e10) if (not np.isnan(a_sh_f_e10) and a_sh_f_e10 > 0) else np.nan
        h_conv_r = (h_gf_e10 / h_sot_f_e10) if (not np.isnan(h_sot_f_e10) and h_sot_f_e10 > 0) else np.nan
        a_conv_r = (a_gf_e10 / a_sot_f_e10) if (not np.isnan(a_sot_f_e10) and a_sot_f_e10 > 0) else np.nan
        h_gk_save = (1.0 - h_ga_e10 / h_sot_a_e10) if (not np.isnan(h_sot_a_e10) and h_sot_a_e10 > 0) else np.nan
        a_gk_save = (1.0 - a_ga_e10 / a_sot_a_e10) if (not np.isnan(a_sot_a_e10) and a_sot_a_e10 > 0) else np.nan
        h_sot_dom = (h_sot_f_e10 / (h_sot_f_e10 + h_sot_a_e10)) if (not np.isnan(h_sot_f_e10) and not np.isnan(h_sot_a_e10) and (h_sot_f_e10 + h_sot_a_e10) > 0) else np.nan
        a_sot_dom = (a_sot_f_e10 / (a_sot_f_e10 + a_sot_a_e10)) if (not np.isnan(a_sot_f_e10) and not np.isnan(a_sot_a_e10) and (a_sot_f_e10 + a_sot_a_e10) > 0) else np.nan
        sot_dom_diff = (h_sot_dom - a_sot_dom) if (not np.isnan(h_sot_dom) and not np.isnan(a_sot_dom)) else np.nan
        sh_diff_e10 = (h_sh_f_e10 - h_sh_a_e10) - (a_sh_f_e10 - a_sh_a_e10) if (not np.isnan(h_sh_f_e10) and not np.isnan(a_sh_f_e10)) else np.nan
        sot_diff_e10 = (h_sot_f_e10 - h_sot_a_e10) - (a_sot_f_e10 - a_sot_a_e10) if (not np.isnan(h_sot_f_e10) and not np.isnan(a_sot_f_e10)) else np.nan

        # ---- F5: Series de tiempo y Momentum ----
        h_gf_trend = h_gf_e5 - _ewma(list(hh["gf"])[-30:], 15) if len(hh["gf"]) >= 5 else 0.0
        a_gf_trend = a_gf_e5 - _ewma(list(ha_d["gf"])[-30:], 15) if len(ha_d["gf"]) >= 5 else 0.0
        h_ga_trend = h_ga_e5 - _ewma(list(hh["ga"])[-30:], 15) if len(hh["ga"]) >= 5 else 0.0
        a_ga_trend = a_ga_e5 - _ewma(list(ha_d["ga"])[-30:], 15) if len(ha_d["ga"]) >= 5 else 0.0
        h_sot_trend = h_sot_f_e5 - _ewma(list(hh["sot_f"])[-30:], 15) if len(hh["sot_f"]) >= 5 else 0.0
        a_sot_trend = a_sot_f_e5 - _ewma(list(ha_d["sot_f"])[-30:], 15) if len(ha_d["sot_f"]) >= 5 else 0.0
        h_pts_e5, a_pts_e5 = _ewma(list(hh["pts"])[-15:], 5), _ewma(list(ha_d["pts"])[-15:], 5)
        h_pts_trend = h_pts_e5 - _ewma(list(hh["pts"])[-30:], 15) if len(hh["pts"]) >= 5 else 0.0
        a_pts_trend = a_pts_e5 - _ewma(list(ha_d["pts"])[-30:], 15) if len(ha_d["pts"]) >= 5 else 0.0
        h_gd_slope6, a_gd_slope6 = _slope_last(hh["gd"], 6), _slope_last(ha_d["gd"], 6)
        h_sot_slope6, a_sot_slope6 = _slope_last(hh["sot_diff"], 6), _slope_last(ha_d["sot_diff"], 6)
        h_opp_adj_mom, a_opp_adj_mom = _ewma(list(hh["elo_resid"])[-15:], 5), _ewma(list(ha_d["elo_resid"])[-15:], 5)
        h_win_streak, a_win_streak = float(_streak(hh["won"])), float(_streak(ha_d["won"]))
        h_score_streak, a_score_streak = float(_streak(hh["scored"])), float(_streak(ha_d["scored"]))

        # ---- F6: Tasas de Mercado e Interacciones ----
        h_score_r10, a_score_r10 = _mean_last(hh["scored"], 10), _mean_last(ha_d["scored"], 10)
        h_cs_r10, a_cs_r10 = _mean_last(hh["cs"], 10), _mean_last(ha_d["cs"], 10)
        h_score_home_r8, a_score_away_r8 = _mean_last(hh_v["scored"], 8), _mean_last(ha_v["scored"], 8)
        h_cs_home_r8, a_cs_away_r8 = _mean_last(hh_v["cs"], 8), _mean_last(ha_v["cs"], 8)
        h_o25_r10, a_o25_r10 = _mean_last(hh["o25"], 10), _mean_last(ha_d["o25"], 10)
        h_btts_r10, a_btts_r10 = _mean_last(hh["btts"], 10), _mean_last(ha_d["btts"], 10)

        atk_def_home = (h_gf_e10 * a_ga_e10) if (not np.isnan(h_gf_e10) and not np.isnan(a_ga_e10)) else np.nan
        atk_def_away = (a_gf_e10 * h_ga_e10) if (not np.isnan(a_gf_e10) and not np.isnan(h_ga_e10)) else np.nan
        atk_def_venue_h = (h_gf_home_e10 * a_ga_away_e10) if (not np.isnan(h_gf_home_e10) and not np.isnan(a_ga_away_e10)) else np.nan
        atk_def_venue_a = (a_gf_away_e10 * h_ga_home_e10) if (not np.isnan(a_gf_away_e10) and not np.isnan(h_ga_home_e10)) else np.nan
        expected_tot_proxy = (atk_def_home + atk_def_away) if (not np.isnan(atk_def_home) and not np.isnan(atk_def_away)) else np.nan
        sot_clash_h = (h_sot_f_e10 * a_sot_a_e10) if (not np.isnan(h_sot_f_e10) and not np.isnan(a_sot_a_e10)) else np.nan
        sot_clash_a = (a_sot_f_e10 * h_sot_a_e10) if (not np.isnan(a_sot_f_e10) and not np.isnan(h_sot_a_e10)) else np.nan
        btts_clash_proxy = (
            (h_score_r10 * (1.0 - a_cs_r10)) * (a_score_r10 * (1.0 - h_cs_r10))
            if not any(np.isnan([h_score_r10, a_score_r10, h_cs_r10, a_cs_r10]))
            else np.nan
        )

        # ---- F7: Calendario / Liga ----
        rest_h = float(min((dt - dates_played[h][-1]).days, 21)) if dates_played[h] else 10.0
        rest_a = float(min((dt - dates_played[a][-1]).days, 21)) if dates_played[a] else 10.0
        rest_diff = rest_h - rest_a
        g14_h = float(sum(1 for d0 in dates_played[h][-6:] if (dt - d0).days <= 14))
        g14_a = float(sum(1 for d0 in dates_played[a][-6:] if (dt - d0).days <= 14))
        seas_games_tot = 34.0 if "Bundesliga" in str(r.league) else 38.0
        seas_prog = (season_games[(h, seas)] + season_games[(a, seas)]) / (2.0 * seas_games_tot)
        prev_s = prev_season_map.get(seas)
        is_prom_h = 1.0 if (prev_s is not None and h not in prev_season_teams[(lg, prev_s)]) else 0.0
        is_prom_a = 1.0 if (prev_s is not None and a not in prev_season_teams[(lg, prev_s)]) else 0.0
        lg_avg_g = float(np.mean(lg_goals[lg])) if lg_goals[lg] else 2.75
        lg_o25 = float(np.mean(lg_over25[lg])) if lg_over25[lg] else 0.52
        lg_btts_r = float(np.mean(lg_btts[lg])) if lg_btts[lg] else 0.53
        lg_hw_r = float(np.mean(lg_homewin[lg])) if lg_homewin[lg] else 0.44

        # ---- F8: H2H ----
        pair_key = (min(h, a), max(h, a))
        h2h_list = list(h2h_hist[pair_key])
        h2h_n = float(len(h2h_list))
        if h2h_list:
            h2h_gd = float(np.mean([gd if hi == h else -gd for hi, gd, _tg, _bt in h2h_list]))
            h2h_tg = float(np.mean([tg for _hi, _gd, tg, _bt in h2h_list]))
            h2h_bt = float(np.mean([bt for _hi, _gd, _tg, bt in h2h_list]))
        else:
            h2h_gd, h2h_tg, h2h_bt = 0.0, lg_avg_g, lg_btts_r

        # ---- F9: Understat xG / npxG / PPDA / deep / xPTS ----
        h_npxg_f_e5, h_npxg_f_e10 = _ewma(list(hh["npxg_f"])[-15:], 5), _ewma(list(hh["npxg_f"])[-25:], 10)
        h_npxg_a_e5, h_npxg_a_e10 = _ewma(list(hh["npxg_a"])[-15:], 5), _ewma(list(hh["npxg_a"])[-25:], 10)
        a_npxg_f_e5, a_npxg_f_e10 = _ewma(list(ha_d["npxg_f"])[-15:], 5), _ewma(list(ha_d["npxg_f"])[-25:], 10)
        a_npxg_a_e5, a_npxg_a_e10 = _ewma(list(ha_d["npxg_a"])[-15:], 5), _ewma(list(ha_d["npxg_a"])[-25:], 10)
        h_npxg_std10, a_npxg_std10 = _std_last(hh["npxg_f"], 10), _std_last(ha_d["npxg_f"], 10)
        h_npxg_trend = h_npxg_f_e5 - _ewma(list(hh["npxg_f"])[-30:], 15) if len(hh["npxg_f"]) >= 5 else np.nan
        a_npxg_trend = a_npxg_f_e5 - _ewma(list(ha_d["npxg_f"])[-30:], 15) if len(ha_d["npxg_f"]) >= 5 else np.nan
        h_xg_f_e10, a_xg_f_e10 = _ewma(list(hh["xg_f"])[-25:], 10), _ewma(list(ha_d["xg_f"])[-25:], 10)
        h_xg_a_e10, a_xg_a_e10 = _ewma(list(hh["xg_a"])[-25:], 10), _ewma(list(ha_d["xg_a"])[-25:], 10)
        h_fin_luck = (h_gf_e10 - h_xg_f_e10) if (not np.isnan(h_gf_e10) and not np.isnan(h_xg_f_e10)) else np.nan
        a_fin_luck = (a_gf_e10 - a_xg_f_e10) if (not np.isnan(a_gf_e10) and not np.isnan(a_xg_f_e10)) else np.nan
        h_def_luck = (h_xg_a_e10 - h_ga_e10) if (not np.isnan(h_ga_e10) and not np.isnan(h_xg_a_e10)) else np.nan
        a_def_luck = (a_xg_a_e10 - a_ga_e10) if (not np.isnan(a_ga_e10) and not np.isnan(a_xg_a_e10)) else np.nan
        h_ppda_e10, a_ppda_e10 = _ewma(list(hh["ppda"])[-25:], 10), _ewma(list(ha_d["ppda"])[-25:], 10)
        ppda_clash = (h_ppda_e10 * a_ppda_e10) if (not np.isnan(h_ppda_e10) and not np.isnan(a_ppda_e10)) else np.nan
        h_deep_e10, a_deep_e10 = _ewma(list(hh["deep"])[-25:], 10), _ewma(list(ha_d["deep"])[-25:], 10)
        deep_sum = (h_deep_e10 + a_deep_e10) if (not np.isnan(h_deep_e10) and not np.isnan(a_deep_e10)) else np.nan
        h_xpts_e10, a_xpts_e10 = _ewma(list(hh["xpts"])[-25:], 10), _ewma(list(ha_d["xpts"])[-25:], 10)
        xpts_diff = (h_xpts_e10 - a_xpts_e10) if (not np.isnan(h_xpts_e10) and not np.isnan(a_xpts_e10)) else np.nan
        npxg_clash_h = (h_npxg_f_e10 * a_npxg_a_e10) if (not np.isnan(h_npxg_f_e10) and not np.isnan(a_npxg_a_e10)) else np.nan
        npxg_clash_a = (a_npxg_f_e10 * h_npxg_a_e10) if (not np.isnan(a_npxg_f_e10) and not np.isnan(h_npxg_a_e10)) else np.nan
        npxg_clash_tot = (npxg_clash_h + npxg_clash_a) if (not np.isnan(npxg_clash_h) and not np.isnan(npxg_clash_a)) else np.nan
        npxg_net_diff = (
            (h_npxg_f_e10 - h_npxg_a_e10) - (a_npxg_f_e10 - a_npxg_a_e10)
            if not any(np.isnan([h_npxg_f_e10, h_npxg_a_e10, a_npxg_f_e10, a_npxg_a_e10]))
            else np.nan
        )

        rows_out.append(
            {
                "elo_home": elo_h, "elo_away": elo_a, "elo_diff": elo_diff, "elo_sum": elo_sum,
                "elo_prob_h": elo_prob_h, "elo_delta5_h": elo_delta5_h, "elo_delta5_a": elo_delta5_a,
                "elo_delta10_h": elo_delta10_h, "elo_delta10_a": elo_delta10_a,
                "pi_h_home": pi_h_home, "pi_h_away": pi_h_away, "pi_a_home": pi_a_home, "pi_a_away": pi_a_away,
                "pi_diff_venue": pi_diff_venue, "pi_diff_overall": pi_diff_overall,
                "h_gf_e5": h_gf_e5, "h_gf_e10": h_gf_e10, "h_ga_e5": h_ga_e5, "h_ga_e10": h_ga_e10,
                "a_gf_e5": a_gf_e5, "a_gf_e10": a_gf_e10, "a_ga_e5": a_ga_e5, "a_ga_e10": a_ga_e10,
                "h_gf_home_e10": h_gf_home_e10, "h_ga_home_e10": h_ga_home_e10,
                "a_gf_away_e10": a_gf_away_e10, "a_ga_away_e10": a_ga_away_e10,
                "h_ht_gf_e10": h_ht_gf_e10, "h_ht_ga_e10": h_ht_ga_e10,
                "a_ht_gf_e10": a_ht_gf_e10, "a_ht_ga_e10": a_ht_ga_e10,
                "h_h2_gf_e10": h_h2_gf_e10, "a_h2_gf_e10": a_h2_gf_e10,
                "h_totg_e10": h_totg_e10, "a_totg_e10": a_totg_e10,
                "h_gf_std10": h_gf_std10, "h_ga_std10": h_ga_std10,
                "a_gf_std10": a_gf_std10, "a_ga_std10": a_ga_std10,
                "h_totg_std10": h_totg_std10, "a_totg_std10": a_totg_std10,
                "h_sot_std10": h_sot_std10, "a_sot_std10": a_sot_std10, "match_vol_sum": match_vol_sum,
                "h_sh_f_e10": h_sh_f_e10, "h_sh_a_e10": h_sh_a_e10,
                "a_sh_f_e10": a_sh_f_e10, "a_sh_a_e10": a_sh_a_e10,
                "h_sot_f_e5": h_sot_f_e5, "h_sot_f_e10": h_sot_f_e10, "h_sot_a_e10": h_sot_a_e10,
                "a_sot_f_e5": a_sot_f_e5, "a_sot_f_e10": a_sot_f_e10, "a_sot_a_e10": a_sot_a_e10,
                "h_cor_f_e10": h_cor_f_e10, "h_cor_a_e10": h_cor_a_e10,
                "a_cor_f_e10": a_cor_f_e10, "a_cor_a_e10": a_cor_a_e10,
                "h_fouls_e10": h_fouls_e10, "a_fouls_e10": a_fouls_e10,
                "h_yel_e10": h_yel_e10, "a_yel_e10": a_yel_e10,
                "h_red_r10": h_red_r10, "a_red_r10": a_red_r10,
                "h_shot_acc": h_shot_acc, "a_shot_acc": a_shot_acc,
                "h_conv_r": h_conv_r, "a_conv_r": a_conv_r,
                "h_gk_save": h_gk_save, "a_gk_save": a_gk_save,
                "h_sot_dom": h_sot_dom, "a_sot_dom": a_sot_dom,
                "sot_dom_diff": sot_dom_diff, "sh_diff_e10": sh_diff_e10, "sot_diff_e10": sot_diff_e10,
                "h_gf_trend": h_gf_trend, "a_gf_trend": a_gf_trend,
                "h_ga_trend": h_ga_trend, "a_ga_trend": a_ga_trend,
                "h_sot_trend": h_sot_trend, "a_sot_trend": a_sot_trend,
                "h_pts_e5": h_pts_e5, "a_pts_e5": a_pts_e5,
                "h_pts_trend": h_pts_trend, "a_pts_trend": a_pts_trend,
                "h_gd_slope6": h_gd_slope6, "a_gd_slope6": a_gd_slope6,
                "h_sot_slope6": h_sot_slope6, "a_sot_slope6": a_sot_slope6,
                "h_opp_adj_mom": h_opp_adj_mom, "a_opp_adj_mom": a_opp_adj_mom,
                "h_win_streak": h_win_streak, "a_win_streak": a_win_streak,
                "h_score_streak": h_score_streak, "a_score_streak": a_score_streak,
                "h_score_r10": h_score_r10, "a_score_r10": a_score_r10,
                "h_cs_r10": h_cs_r10, "a_cs_r10": a_cs_r10,
                "h_score_home_r8": h_score_home_r8, "a_score_away_r8": a_score_away_r8,
                "h_cs_home_r8": h_cs_home_r8, "a_cs_away_r8": a_cs_away_r8,
                "h_o25_r10": h_o25_r10, "a_o25_r10": a_o25_r10,
                "h_btts_r10": h_btts_r10, "a_btts_r10": a_btts_r10,
                "atk_def_home": atk_def_home, "atk_def_away": atk_def_away,
                "atk_def_venue_h": atk_def_venue_h, "atk_def_venue_a": atk_def_venue_a,
                "expected_tot_proxy": expected_tot_proxy,
                "sot_clash_h": sot_clash_h, "sot_clash_a": sot_clash_a,
                "btts_clash_proxy": btts_clash_proxy,
                "rest_h": rest_h, "rest_a": rest_a, "rest_diff": rest_diff,
                "g14_h": g14_h, "g14_a": g14_a, "seas_prog": seas_prog,
                "is_prom_h": is_prom_h, "is_prom_a": is_prom_a,
                "lg_avg_g": lg_avg_g, "lg_o25": lg_o25, "lg_btts_r": lg_btts_r, "lg_hw_r": lg_hw_r,
                "h2h_n": h2h_n, "h2h_gd": h2h_gd, "h2h_tg": h2h_tg, "h2h_bt": h2h_bt,
                "h_npxg_f_e5": h_npxg_f_e5, "h_npxg_f_e10": h_npxg_f_e10,
                "h_npxg_a_e5": h_npxg_a_e5, "h_npxg_a_e10": h_npxg_a_e10,
                "a_npxg_f_e5": a_npxg_f_e5, "a_npxg_f_e10": a_npxg_f_e10,
                "a_npxg_a_e5": a_npxg_a_e5, "a_npxg_a_e10": a_npxg_a_e10,
                "h_npxg_std10": h_npxg_std10, "a_npxg_std10": a_npxg_std10,
                "h_npxg_trend": h_npxg_trend, "a_npxg_trend": a_npxg_trend,
                "h_fin_luck": h_fin_luck, "a_fin_luck": a_fin_luck,
                "h_def_luck": h_def_luck, "a_def_luck": a_def_luck,
                "h_ppda_e10": h_ppda_e10, "a_ppda_e10": a_ppda_e10, "ppda_clash": ppda_clash,
                "h_deep_e10": h_deep_e10, "a_deep_e10": a_deep_e10, "deep_sum": deep_sum,
                "h_xpts_e10": h_xpts_e10, "a_xpts_e10": a_xpts_e10, "xpts_diff": xpts_diff,
                "npxg_clash_h": npxg_clash_h, "npxg_clash_a": npxg_clash_a,
                "npxg_clash_tot": npxg_clash_tot, "npxg_net_diff": npxg_net_diff,
            }
        )

        # ---- Actualización determinista de calendario (sin fuga; necesaria para horizonte de 7 días) ----
        dates_played[h].append(dt)
        dates_played[a].append(dt)
        season_games[(h, seas)] += 1
        season_games[(a, seas)] += 1

        # ---- Actualización estrictamente POST-PARTIDO (solo partidos ya finalizados) ----
        if pd.isna(r.home_score) or pd.isna(r.away_score):
            continue
        hs, as_ = float(r.home_score), float(r.away_score)
        gd, tg = hs - as_, hs + as_
        o25 = 1.0 if tg > 2.5 else 0.0
        bt = 1.0 if (hs > 0 and as_ > 0) else 0.0
        pts_h = 3.0 if hs > as_ else (1.0 if hs == as_ else 0.0)
        pts_a = 3.0 if as_ > hs else (1.0 if hs == as_ else 0.0)
        act_h_01 = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)

        pi_sys.update_ratings(h, a, int(gd))

        for side_id, v_dict, gf, ga, htgf, htga, h2gf, pts, shf, sha, sotf, sota, cf, ca, fl, yl, rd, xgf, xga, npxgf, npxga, ppda, deep, xpts, elov, resid in (
            (
                h, hist_home[h], hs, as_, r.ht_home_score, r.ht_away_score, r.h2_home_score,
                pts_h, r.shots_home, r.shots_away, r.sot_home, r.sot_away, r.corners_home, r.corners_away,
                r.fouls_home, r.yellow_home, r.red_home, r.xg_home, r.xg_away, r.npxg_home, r.npxg_away,
                r.ppda_home, r.deep_home, r.xpts_home, elo_h, act_h_01 - elo_prob_h,
            ),
            (
                a, hist_away[a], as_, hs, r.ht_away_score, r.ht_home_score, r.h2_away_score,
                pts_a, r.shots_away, r.shots_home, r.sot_away, r.sot_home, r.corners_away, r.corners_home,
                r.fouls_away, r.yellow_away, r.red_away, r.xg_away, r.xg_home, r.npxg_away, r.npxg_home,
                r.ppda_away, r.deep_away, r.xpts_away, elo_a, (1.0 - act_h_01) - (1.0 - elo_prob_h),
            ),
        ):
            d = hist[side_id]
            d["elo"].append(elov)
            d["gf"].append(gf)
            d["ga"].append(ga)
            d["gd"].append(gf - ga)
            d["totg"].append(tg)
            if not pd.isna(htgf): d["ht_gf"].append(float(htgf))
            if not pd.isna(htga): d["ht_ga"].append(float(htga))
            if not pd.isna(h2gf): d["h2_gf"].append(float(h2gf))
            d["pts"].append(pts)
            d["won"].append(1 if gf > ga else 0)
            d["scored"].append(1 if gf > 0 else 0)
            d["cs"].append(1 if ga == 0 else 0)
            d["o25"].append(o25)
            d["btts"].append(bt)
            d["elo_resid"].append(resid)
            if not pd.isna(shf): d["sh_f"].append(float(shf))
            if not pd.isna(sha): d["sh_a"].append(float(sha))
            if not pd.isna(sotf): d["sot_f"].append(float(sotf))
            if not pd.isna(sota): d["sot_a"].append(float(sota))
            if not pd.isna(sotf) and not pd.isna(sota): d["sot_diff"].append(float(sotf) - float(sota))
            if not pd.isna(cf): d["cor_f"].append(float(cf))
            if not pd.isna(ca): d["cor_a"].append(float(ca))
            if not pd.isna(fl): d["fouls"].append(float(fl))
            if not pd.isna(yl): d["yel"].append(float(yl))
            if not pd.isna(rd): d["red"].append(float(rd))
            if not pd.isna(xgf): d["xg_f"].append(float(xgf))
            if not pd.isna(xga): d["xg_a"].append(float(xga))
            if not pd.isna(npxgf): d["npxg_f"].append(float(npxgf))
            if not pd.isna(npxga): d["npxg_a"].append(float(npxga))
            if not pd.isna(ppda): d["ppda"].append(float(ppda))
            if not pd.isna(deep): d["deep"].append(float(deep))
            if not pd.isna(xpts): d["xpts"].append(float(xpts))

            v_dict["gf"].append(gf)
            v_dict["ga"].append(ga)
            v_dict["scored"].append(1 if gf > 0 else 0)
            v_dict["cs"].append(1 if ga == 0 else 0)

        pending_lg_updates.append((lg, tg, o25, bt, 1.0 if hs > as_ else 0.0))
        h2h_hist[pair_key].append((h, gd, tg, bt))

    _flush_lg_updates()

    feat_df = pd.DataFrame(rows_out, index=df.index)
    meta_cols = [
        c
        for c in [
            "event_id", "league_id", "league", "season", "event_date", "event_datetime_utc", "status",
            "home_id", "away_id", "home_team", "away_team",
            "home_score", "away_score", "total_goals", "goal_diff",
            "over_15", "over_25", "over_35", "btts", "result_1x2", "has_real_xg",
        ]
        if c in df.columns
    ]
    return df[meta_cols].copy(), feat_df
