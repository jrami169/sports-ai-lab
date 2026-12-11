"""Ingeniería de variables estrictamente pre-partido (Zero Data Leakage) para NBA.

Construye 8 familias de variables (125 features) especializadas en baloncesto NBA:
- F1_Ratings                  : Elo pre-partido, diferenciales, probabilidad Elo, delta 5/10 y % victorias de temporada.
- F2_Efficiency_Pace          : Pace (EWMA 5/10/20 + std), ORtg/DRtg (EWMA 5/10/20) y Net Rating.
- F3_Opp_Adjusted_Clash       : Eficiencia ajustada por calidad del rival y puntos proyectados por ritmo/eficiencia.
- F4_Four_Factors             : eFG%, TOV%, OREB%, FTr, volumen/acierto de triples y cruces ofensivos/defensivos.
- F5_Points_Venue_Vol         : Puntos EWMA 5/10, splits Local/Visitante y volatilidad de anotación/totales/márgenes.
- F6_Momentum_Style           : Tendencias Net/Pace/eFG, rachas de victorias, asistencias y puntos en la pintura.
- F7_Fatigue_Schedule_Context : Días de descanso, B2B, 3-in-4, 4-in-6, largo de gira/localía, altitud, playoffs y liga.
- F8_H2H                      : Historial directo reciente (últimos 6 duelos previos).

Garantías:
- Aislamiento estricto por fecha (Zero Same-Day Leakage): ninguna estadística de día D
  se incorpora hasta avanzar a un día > D.
- Soporte multi-jornada de partidos `scheduled` para calendario/fatiga sin contaminar promedios.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from src.core.db import build_engine
from src.sports.nba.player_impact import (
    NBA_PLAYER_FEATURE_COLS,
    build_nba_player_feature_block,
)
from src.sports.nba.team_mapping import canonical_nba_team_name, get_nba_team_meta


# ==============================================================================
# CARGA DESDE SQLITE
# ==============================================================================

def load_nba_matches(
    engine: Engine | None = None,
    include_scheduled: bool = False,
) -> pd.DataFrame:
    """Carga partidos NBA y estadísticas de box score/Elo desde SQLite."""
    eng = engine or build_engine()
    status_filter = (
        "((e.home_score IS NOT NULL AND e.away_score IS NOT NULL) OR e.status = 'scheduled')"
        if include_scheduled
        else "(e.home_score IS NOT NULL AND e.away_score IS NOT NULL)"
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
            MAX(CASE WHEN s.metric_name='elo_pre' AND s.side='home' THEN s.metric_value END) AS elo_home,
            MAX(CASE WHEN s.metric_name='elo_pre' AND s.side='away' THEN s.metric_value END) AS elo_away,
            MAX(CASE WHEN s.metric_name='possessions' AND s.side='home' THEN s.metric_value END) AS poss_home,
            MAX(CASE WHEN s.metric_name='possessions' AND s.side='away' THEN s.metric_value END) AS poss_away,
            MAX(CASE WHEN s.metric_name='ortg' AND s.side='home' THEN s.metric_value END) AS ortg_home,
            MAX(CASE WHEN s.metric_name='ortg' AND s.side='away' THEN s.metric_value END) AS ortg_away,
            MAX(CASE WHEN s.metric_name='drtg' AND s.side='home' THEN s.metric_value END) AS drtg_home,
            MAX(CASE WHEN s.metric_name='drtg' AND s.side='away' THEN s.metric_value END) AS drtg_away,
            MAX(CASE WHEN s.metric_name='efg_pct' AND s.side='home' THEN s.metric_value END) AS efg_home,
            MAX(CASE WHEN s.metric_name='efg_pct' AND s.side='away' THEN s.metric_value END) AS efg_away,
            MAX(CASE WHEN s.metric_name='tov_pct' AND s.side='home' THEN s.metric_value END) AS tov_pct_home,
            MAX(CASE WHEN s.metric_name='tov_pct' AND s.side='away' THEN s.metric_value END) AS tov_pct_away,
            MAX(CASE WHEN s.metric_name='oreb_pct' AND s.side='home' THEN s.metric_value END) AS oreb_pct_home,
            MAX(CASE WHEN s.metric_name='oreb_pct' AND s.side='away' THEN s.metric_value END) AS oreb_pct_away,
            MAX(CASE WHEN s.metric_name='ftr' AND s.side='home' THEN s.metric_value END) AS ftr_home,
            MAX(CASE WHEN s.metric_name='ftr' AND s.side='away' THEN s.metric_value END) AS ftr_away,
            MAX(CASE WHEN s.metric_name='fg3_rate' AND s.side='home' THEN s.metric_value END) AS fg3_rate_home,
            MAX(CASE WHEN s.metric_name='fg3_rate' AND s.side='away' THEN s.metric_value END) AS fg3_rate_away,
            MAX(CASE WHEN s.metric_name='fg3m' AND s.side='home' THEN s.metric_value END) AS fg3m_home,
            MAX(CASE WHEN s.metric_name='fg3a' AND s.side='home' THEN s.metric_value END) AS fg3a_home,
            MAX(CASE WHEN s.metric_name='fg3m' AND s.side='away' THEN s.metric_value END) AS fg3m_away,
            MAX(CASE WHEN s.metric_name='fg3a' AND s.side='away' THEN s.metric_value END) AS fg3a_away,
            MAX(CASE WHEN s.metric_name='ast' AND s.side='home' THEN s.metric_value END) AS ast_home,
            MAX(CASE WHEN s.metric_name='ast' AND s.side='away' THEN s.metric_value END) AS ast_away,
            MAX(CASE WHEN s.metric_name='stl' AND s.side='home' THEN s.metric_value END) AS stl_home,
            MAX(CASE WHEN s.metric_name='stl' AND s.side='away' THEN s.metric_value END) AS stl_away,
            MAX(CASE WHEN s.metric_name='blk' AND s.side='home' THEN s.metric_value END) AS blk_home,
            MAX(CASE WHEN s.metric_name='blk' AND s.side='away' THEN s.metric_value END) AS blk_away,
            MAX(CASE WHEN s.metric_name='pf' AND s.side='home' THEN s.metric_value END) AS pf_home,
            MAX(CASE WHEN s.metric_name='pf' AND s.side='away' THEN s.metric_value END) AS pf_away,
            MAX(CASE WHEN s.metric_name='fast_break_pts' AND s.side='home' THEN s.metric_value END) AS fast_break_home,
            MAX(CASE WHEN s.metric_name='fast_break_pts' AND s.side='away' THEN s.metric_value END) AS fast_break_away,
            MAX(CASE WHEN s.metric_name='paint_pts' AND s.side='home' THEN s.metric_value END) AS paint_home,
            MAX(CASE WHEN s.metric_name='paint_pts' AND s.side='away' THEN s.metric_value END) AS paint_away,
            MAX(CASE WHEN s.metric_name='is_playoffs' AND s.side='match' THEN s.metric_value END) AS is_playoffs,
            MAX(CASE WHEN s.metric_name='went_overtime' AND s.side='match' THEN s.metric_value END) AS went_overtime
        FROM events e
        JOIN sports sp ON sp.id = e.sport_id
        JOIN leagues l ON l.id = e.league_id
        JOIN participants ph ON ph.id = e.home_id
        JOIN participants pa ON pa.id = e.away_id
        LEFT JOIN event_stats s ON s.event_id = e.id
        WHERE sp.code = 'nba' AND {status_filter}
        GROUP BY e.id
        ORDER BY e.event_date, e.event_datetime_utc, e.id
        """
    )
    with eng.connect() as conn:
        df = pd.read_sql(query, conn)

    if df.empty:
        return df

    df["event_date"] = pd.to_datetime(df["event_date"])
    is_fin = df["home_score"].notna() & df["away_score"].notna()
    df["home_win"] = np.where(is_fin, (df["home_score"] > df["away_score"]).astype(float), np.nan)
    df["point_margin"] = np.where(is_fin, (df["home_score"] - df["away_score"]).astype(float), np.nan)
    df["total_points"] = np.where(is_fin, (df["home_score"] + df["away_score"]).astype(float), np.nan)
    df["home_points"] = np.where(is_fin, df["home_score"].astype(float), np.nan)
    df["away_points"] = np.where(is_fin, df["away_score"].astype(float), np.nan)

    def _alt(name: Any) -> float:
        canon = canonical_nba_team_name(str(name) if name is not None else "")
        if canon is None:
            return 150.0
        return float(get_nba_team_meta(canon)["altitude_m"])

    df["altitude_home_m"] = df["home_team"].map(_alt)
    df["altitude_away_m"] = df["away_team"].map(_alt)
    return df


# ==============================================================================
# HELPERS ESTADÍSTICOS DE SERIES TEMPORALES
# ==============================================================================

def _ewma(vals: Any, span: int) -> float:
    if not vals:
        return math.nan
    alpha = 2.0 / (span + 1.0)
    one_m = 1.0 - alpha
    it = iter(vals)
    res = None
    for v in it:
        if v is not None and not math.isnan(v):
            res = float(v)
            break
    if res is None:
        return math.nan
    for v in it:
        if v is not None and not math.isnan(v):
            res = alpha * float(v) + one_m * res
    return res


def _ewma_tail(dq: deque, limit: int, span: int) -> float:
    n = len(dq)
    if n == 0:
        return math.nan
    seq = list(dq)[-limit:] if n > limit else dq
    alpha = 2.0 / (span + 1.0)
    one_m = 1.0 - alpha
    it = iter(seq)
    res = float(next(it))
    for v in it:
        res = alpha * v + one_m * res
    return res


def _std_last(vals: Any, n: int) -> float:
    m = len(vals)
    if m < 3:
        return math.nan
    sub = list(vals)[-n:] if m > n else list(vals)
    k = len(sub)
    if k < 3:
        return math.nan
    mean_v = math.fsum(sub) / k
    var_v = math.fsum((x - mean_v) * (x - mean_v) for x in sub) / (k - 1)
    return math.sqrt(var_v)


def _win_streak(flags: Any) -> int:
    c = 0
    for f in reversed(flags):
        if f:
            c += 1
        else:
            break
    return c


def _venue_streak(venues: Any, target: str) -> int:
    c = 0
    for v in reversed(venues):
        if v == target:
            c += 1
        else:
            break
    return c


def _safe_diff(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return math.nan
    return a - b


# ==============================================================================
# DEFINICIÓN DE GRUPOS Y PERFILES POR MERCADO
# ==============================================================================

NBA_FEATURE_GROUPS: dict[str, list[str]] = {
    "F1_Ratings": [
        "elo_home", "elo_away", "elo_diff", "elo_sum", "elo_prob_h",
        "elo_delta5_h", "elo_delta5_a", "elo_delta10_h", "elo_delta10_a",
        "win_pct_s_h", "win_pct_s_a",
    ],
    "F2_Efficiency_Pace": [
        "h_pace_e5", "h_pace_e10", "h_pace_e20",
        "a_pace_e5", "a_pace_e10", "a_pace_e20",
        "pace_expected_clash", "pace_diff", "h_pace_std10", "a_pace_std10",
        "h_ortg_e5", "h_ortg_e10", "h_ortg_e20",
        "h_drtg_e5", "h_drtg_e10", "h_drtg_e20",
        "a_ortg_e5", "a_ortg_e10", "a_ortg_e20",
        "a_drtg_e5", "a_drtg_e10", "a_drtg_e20",
        "h_net_e10", "a_net_e10", "net_rtg_diff", "h_net_e20", "a_net_e20",
    ],
    "F3_Opp_Adjusted_Clash": [
        "h_adj_ortg_10", "h_adj_drtg_10", "a_adj_ortg_10", "a_adj_drtg_10",
        "h_adj_net_10", "a_adj_net_10", "adj_net_diff",
        "proj_pts_home", "proj_pts_away", "proj_pts_total", "proj_pts_margin",
    ],
    "F4_Four_Factors": [
        "h_efg_f_e10", "h_efg_a_e10", "a_efg_f_e10", "a_efg_a_e10",
        "h_tov_f_e10", "h_tov_a_e10", "a_tov_f_e10", "a_tov_a_e10",
        "h_oreb_f_e10", "h_oreb_a_e10", "a_oreb_f_e10", "a_oreb_a_e10",
        "h_ftr_f_e10", "h_ftr_a_e10", "a_ftr_f_e10", "a_ftr_a_e10",
        "h_fg3_rate_e10", "a_fg3_rate_e10", "h_fg3_pct_e10", "a_fg3_pct_e10",
        "efg_clash_h", "efg_clash_a",
    ],
    "F5_Points_Venue_Vol": [
        "h_pts_f_e5", "h_pts_f_e10", "h_pts_a_e10",
        "a_pts_f_e5", "a_pts_f_e10", "a_pts_a_e10",
        "h_pts_f_home_e10", "h_pts_a_home_e10",
        "a_pts_f_away_e10", "a_pts_a_away_e10",
        "h_tot_pts_e10", "a_tot_pts_e10",
        "h_pts_f_std10", "a_pts_f_std10",
        "h_tot_std10", "a_tot_std10",
        "h_margin_std10", "a_margin_std10",
    ],
    "F6_Momentum_Style": [
        "h_net_trend", "a_net_trend", "h_pace_trend", "a_pace_trend",
        "h_efg_trend", "a_efg_trend", "h_win_streak", "a_win_streak",
        "h_ast_e10", "a_ast_e10", "h_paint_e10", "a_paint_e10",
    ],
    "F7_Fatigue_Schedule_Context": [
        "rest_days_h", "rest_days_a", "rest_diff",
        "is_b2b_h", "is_b2b_a", "b2b_diff",
        "g_in_4d_h", "g_in_4d_a", "g_in_6d_h", "g_in_6d_a",
        "is_3in4_h", "is_3in4_a",
        "away_road_trip_len", "home_homestand_len",
        "altitude_home_m", "altitude_diff_m",
        "is_playoffs", "season_progress", "lg_avg_pts", "lg_avg_pace",
    ],
    "F8_H2H": [
        "h2h_n", "h2h_margin_h", "h2h_total_pts", "h2h_win_rate_h",
    ],
    "F9_Player_Roster_Availability": list(NBA_PLAYER_FEATURE_COLS),
}

ALL_NBA_FEATURE_COLS: list[str] = [
    col for group_cols in NBA_FEATURE_GROUPS.values() for col in group_cols
]

NBA_MARKET_FEATURE_SETS: dict[str, list[str]] = {
    "winner": (
        NBA_FEATURE_GROUPS["F1_Ratings"]
        + [
            "h_ortg_e10", "h_drtg_e10", "a_ortg_e10", "a_drtg_e10",
            "h_net_e10", "a_net_e10", "net_rtg_diff", "h_net_e20", "a_net_e20",
        ]
        + NBA_FEATURE_GROUPS["F3_Opp_Adjusted_Clash"]
        + [
            "h_efg_f_e10", "h_efg_a_e10", "a_efg_f_e10", "a_efg_a_e10",
            "h_tov_f_e10", "a_tov_f_e10", "h_oreb_f_e10", "a_oreb_f_e10",
            "h_ftr_f_e10", "a_ftr_f_e10", "efg_clash_h", "efg_clash_a",
            "h_pts_f_home_e10", "h_pts_a_home_e10", "a_pts_f_away_e10", "a_pts_a_away_e10",
            "h_net_trend", "a_net_trend", "h_win_streak", "a_win_streak",
        ]
        + NBA_FEATURE_GROUPS["F7_Fatigue_Schedule_Context"]
        + NBA_FEATURE_GROUPS["F8_H2H"]
        + NBA_FEATURE_GROUPS["F9_Player_Roster_Availability"]
    ),
    "spread": (
        NBA_FEATURE_GROUPS["F1_Ratings"]
        + NBA_FEATURE_GROUPS["F2_Efficiency_Pace"]
        + NBA_FEATURE_GROUPS["F3_Opp_Adjusted_Clash"]
        + [
            "h_efg_f_e10", "h_efg_a_e10", "a_efg_f_e10", "a_efg_a_e10",
            "h_tov_f_e10", "a_tov_f_e10", "h_oreb_f_e10", "a_oreb_f_e10",
            "h_ftr_f_e10", "a_ftr_f_e10", "efg_clash_h", "efg_clash_a",
            "h_pts_f_home_e10", "h_pts_a_home_e10", "a_pts_f_away_e10", "a_pts_a_away_e10",
            "h_margin_std10", "a_margin_std10",
            "h_net_trend", "a_net_trend", "h_win_streak", "a_win_streak",
        ]
        + NBA_FEATURE_GROUPS["F7_Fatigue_Schedule_Context"]
        + NBA_FEATURE_GROUPS["F8_H2H"]
        + NBA_FEATURE_GROUPS["F9_Player_Roster_Availability"]
    ),
    "total_points": (
        ["elo_sum", "elo_diff"]
        + NBA_FEATURE_GROUPS["F2_Efficiency_Pace"]
        + NBA_FEATURE_GROUPS["F3_Opp_Adjusted_Clash"]
        + NBA_FEATURE_GROUPS["F4_Four_Factors"]
        + NBA_FEATURE_GROUPS["F5_Points_Venue_Vol"]
        + NBA_FEATURE_GROUPS["F6_Momentum_Style"]
        + NBA_FEATURE_GROUPS["F7_Fatigue_Schedule_Context"]
        + ["h2h_n", "h2h_total_pts"]
        + NBA_FEATURE_GROUPS["F9_Player_Roster_Availability"]
    ),
    "home_points": (
        ["elo_home", "elo_away", "elo_diff", "elo_prob_h", "win_pct_s_h", "win_pct_s_a"]
        + [
            "h_pace_e5", "h_pace_e10", "h_pace_e20", "a_pace_e10", "pace_expected_clash",
            "h_ortg_e5", "h_ortg_e10", "h_ortg_e20",
            "a_drtg_e5", "a_drtg_e10", "a_drtg_e20",
            "h_adj_ortg_10", "a_adj_drtg_10", "proj_pts_home", "proj_pts_margin",
        ]
        + [
            "h_efg_f_e10", "a_efg_a_e10", "h_tov_f_e10", "a_tov_a_e10",
            "h_oreb_f_e10", "a_oreb_a_e10", "h_ftr_f_e10", "a_ftr_a_e10",
            "h_fg3_rate_e10", "h_fg3_pct_e10", "efg_clash_h",
            "h_pts_f_e5", "h_pts_f_e10", "a_pts_a_e10", "h_pts_f_home_e10", "a_pts_a_away_e10",
            "h_pts_f_std10", "h_net_trend", "h_pace_trend", "h_ast_e10", "h_paint_e10",
        ]
        + NBA_FEATURE_GROUPS["F7_Fatigue_Schedule_Context"]
        + NBA_FEATURE_GROUPS["F9_Player_Roster_Availability"]
    ),
    "away_points": (
        ["elo_home", "elo_away", "elo_diff", "elo_prob_h", "win_pct_s_h", "win_pct_s_a"]
        + [
            "a_pace_e5", "a_pace_e10", "a_pace_e20", "h_pace_e10", "pace_expected_clash",
            "a_ortg_e5", "a_ortg_e10", "a_ortg_e20",
            "h_drtg_e5", "h_drtg_e10", "h_drtg_e20",
            "a_adj_ortg_10", "h_adj_drtg_10", "proj_pts_away", "proj_pts_margin",
        ]
        + [
            "a_efg_f_e10", "h_efg_a_e10", "a_tov_f_e10", "h_tov_a_e10",
            "a_oreb_f_e10", "h_oreb_a_e10", "a_ftr_f_e10", "h_ftr_a_e10",
            "a_fg3_rate_e10", "a_fg3_pct_e10", "efg_clash_a",
            "a_pts_f_e5", "a_pts_f_e10", "h_pts_a_e10", "a_pts_f_away_e10", "h_pts_a_home_e10",
            "a_pts_f_std10", "a_net_trend", "a_pace_trend", "a_ast_e10", "a_paint_e10",
        ]
        + NBA_FEATURE_GROUPS["F7_Fatigue_Schedule_Context"]
        + NBA_FEATURE_GROUPS["F9_Player_Roster_Availability"]
    ),
    "all": ALL_NBA_FEATURE_COLS,
}


# ==============================================================================
# CONSTRUCTOR CAUSAL DE MATRIX DE FEATURES NBA
# ==============================================================================

def _new_team_hist() -> dict[str, deque]:
    return {
        "elo": deque(maxlen=40),
        "pace": deque(maxlen=40),
        "ortg": deque(maxlen=40),
        "drtg": deque(maxlen=40),
        "net": deque(maxlen=40),
        "adj_ortg": deque(maxlen=30),
        "adj_drtg": deque(maxlen=30),
        "efg_f": deque(maxlen=30),
        "efg_a": deque(maxlen=30),
        "tov_f": deque(maxlen=30),
        "tov_a": deque(maxlen=30),
        "oreb_f": deque(maxlen=30),
        "oreb_a": deque(maxlen=30),
        "ftr_f": deque(maxlen=30),
        "ftr_a": deque(maxlen=30),
        "fg3_rate": deque(maxlen=30),
        "fg3m": deque(maxlen=30),
        "fg3a": deque(maxlen=30),
        "pts_f": deque(maxlen=40),
        "pts_a": deque(maxlen=40),
        "tot_pts": deque(maxlen=40),
        "margin": deque(maxlen=40),
        "win": deque(maxlen=25),
        "ast": deque(maxlen=30),
        "paint": deque(maxlen=30),
    }


def _new_venue_hist() -> dict[str, deque]:
    return {
        "pts_f": deque(maxlen=30),
        "pts_a": deque(maxlen=30),
    }


def build_nba_feature_matrix(
    df_raw: pd.DataFrame,
    *,
    player_appearances_df: pd.DataFrame | None = None,
    live_injuries_by_event: dict[int, dict[str, dict[str, float]]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genera matriz de features estrictamente causal para NBA (153 features: 125 equipo + 28 jugadores).

    Retorna `(df_ordenado, X_features)` con índice alineado y `dtype=float64`.
    Garantiza aislamiento del mismo día y soporte limpio de eventos `scheduled`.
    """
    if df_raw.empty:
        return df_raw.copy(), pd.DataFrame(columns=ALL_NBA_FEATURE_COLS, dtype=float)

    df = df_raw.copy()
    df["event_date"] = pd.to_datetime(df["event_date"])

    sort_cols = ["event_date"]
    if "event_datetime_utc" in df.columns:
        df["_sort_dt"] = pd.to_datetime(df["event_datetime_utc"], errors="coerce", utc=True)
        df["_sort_dt"] = df["_sort_dt"].fillna(pd.Timestamp("2100-01-01", tz="UTC"))
        sort_cols.append("_sort_dt")
    if "event_id" in df.columns:
        sort_cols.append("event_id")

    df = df.sort_values(sort_cols).reset_index(drop=True)
    if "_sort_dt" in df.columns:
        df = df.drop(columns=["_sort_dt"])

    hist: dict[int, dict[str, deque]] = defaultdict(_new_team_hist)
    hist_home: dict[int, dict[str, deque]] = defaultdict(_new_venue_hist)
    hist_away: dict[int, dict[str, deque]] = defaultdict(_new_venue_hist)
    sched_dates: dict[int, deque] = defaultdict(lambda: deque(maxlen=20))
    sched_venues: dict[int, deque] = defaultdict(lambda: deque(maxlen=20))
    season_wins: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0])
    h2h_hist: dict[tuple[int, int], deque] = defaultdict(lambda: deque(maxlen=6))

    lg_window = 180
    lg_prior_weight = 40.0
    hca_window = 400
    hca_prior_weight = 150.0

    lg_pts_hist: deque[float] = deque(maxlen=lg_window)
    lg_pace_hist: deque[float] = deque(maxlen=lg_window)
    lg_ortg_hist: deque[float] = deque(maxlen=lg_window)
    lg_hca_hist: deque[float] = deque(maxlen=hca_window)
    lg_pts_sum = 0.0
    lg_pace_sum = 0.0
    lg_ortg_sum = 0.0
    lg_hca_sum = 0.0
    season_lg_pts: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # [sum, count]
    season_lg_hca: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # [sum, count]

    def _push_lg(dq: deque[float], cur_sum: float, val: float) -> float:
        if len(dq) == dq.maxlen:
            cur_sum -= dq[0]
        dq.append(val)
        return cur_sum + val

    pending_date_ord: int | None = None
    pending_updates: list[dict[str, Any]] = []

    def _flush_pending_updates() -> None:
        nonlocal pending_updates, lg_pts_sum, lg_pace_sum, lg_ortg_sum, lg_hca_sum
        for item in pending_updates:
            h_id = item["h"]
            a_id = item["a"]
            dt_ord = item["dt_ord"]

            # Calendario (aplica tanto a partidos finalizados como a scheduled ya pasados en días anteriores)
            sched_dates[h_id].append(dt_ord)
            sched_dates[a_id].append(dt_ord)
            sched_venues[h_id].append("H")
            sched_venues[a_id].append("A")

            if not item["is_finished"]:
                continue

            seas = item["season"]
            h_pts = item["h_pts"]
            a_pts = item["a_pts"]
            tot_p = h_pts + a_pts
            margin_h = h_pts - a_pts
            win_h = 1 if h_pts > a_pts else 0

            season_wins[(seas, h_id)][0] += win_h
            season_wins[(seas, h_id)][1] += 1
            season_wins[(seas, a_id)][0] += 1 - win_h
            season_wins[(seas, a_id)][1] += 1

            lg_pts_sum = _push_lg(lg_pts_hist, lg_pts_sum, 0.5 * tot_p)
            lg_hca_sum = _push_lg(lg_hca_hist, lg_hca_sum, margin_h)
            season_lg_pts[seas][0] += 0.5 * tot_p
            season_lg_pts[seas][1] += 1.0
            season_lg_hca[seas][0] += margin_h
            season_lg_hca[seas][1] += 1.0
            if item["pace"] is not None:
                lg_pace_sum = _push_lg(lg_pace_hist, lg_pace_sum, item["pace"])
            if item["ortg_h"] is not None:
                lg_ortg_sum = _push_lg(lg_ortg_hist, lg_ortg_sum, item["ortg_h"])
            if item["ortg_a"] is not None:
                lg_ortg_sum = _push_lg(lg_ortg_hist, lg_ortg_sum, item["ortg_a"])

            pair_key = (min(h_id, a_id), max(h_id, a_id))
            pair_margin_min = margin_h if h_id < a_id else -margin_h
            h2h_hist[pair_key].append((pair_margin_min, tot_p))

            hh_d = hist[h_id]
            ha_d = hist[a_id]

            hh_d["elo"].append(item["elo_h"])
            ha_d["elo"].append(item["elo_a"])

            hh_d["pts_f"].append(h_pts)
            hh_d["pts_a"].append(a_pts)
            hh_d["tot_pts"].append(tot_p)
            hh_d["margin"].append(margin_h)
            hh_d["win"].append(win_h)

            ha_d["pts_f"].append(a_pts)
            ha_d["pts_a"].append(h_pts)
            ha_d["tot_pts"].append(tot_p)
            ha_d["margin"].append(-margin_h)
            ha_d["win"].append(1 - win_h)

            hist_home[h_id]["pts_f"].append(h_pts)
            hist_home[h_id]["pts_a"].append(a_pts)
            hist_away[a_id]["pts_f"].append(a_pts)
            hist_away[a_id]["pts_a"].append(h_pts)

            for target_d, k, val in (
                (hh_d, "pace", item["pace"]),
                (ha_d, "pace", item["pace"]),
                (hh_d, "ortg", item["ortg_h"]),
                (hh_d, "drtg", item["drtg_h"]),
                (ha_d, "ortg", item["ortg_a"]),
                (ha_d, "drtg", item["drtg_a"]),
                (hh_d, "net", item["net_h"]),
                (ha_d, "net", item["net_a"]),
                (hh_d, "adj_ortg", item["adj_ortg_h"]),
                (hh_d, "adj_drtg", item["adj_drtg_h"]),
                (ha_d, "adj_ortg", item["adj_ortg_a"]),
                (ha_d, "adj_drtg", item["adj_drtg_a"]),
                (hh_d, "efg_f", item["efg_h"]),
                (hh_d, "efg_a", item["efg_a"]),
                (ha_d, "efg_f", item["efg_a"]),
                (ha_d, "efg_a", item["efg_h"]),
                (hh_d, "tov_f", item["tov_pct_h"]),
                (hh_d, "tov_a", item["tov_pct_a"]),
                (ha_d, "tov_f", item["tov_pct_a"]),
                (ha_d, "tov_a", item["tov_pct_h"]),
                (hh_d, "oreb_f", item["oreb_pct_h"]),
                (hh_d, "oreb_a", item["oreb_pct_a"]),
                (ha_d, "oreb_f", item["oreb_pct_a"]),
                (ha_d, "oreb_a", item["oreb_pct_h"]),
                (hh_d, "ftr_f", item["ftr_h"]),
                (hh_d, "ftr_a", item["ftr_a"]),
                (ha_d, "ftr_f", item["ftr_a"]),
                (ha_d, "ftr_a", item["ftr_h"]),
                (hh_d, "fg3_rate", item["fg3_rate_h"]),
                (ha_d, "fg3_rate", item["fg3_rate_a"]),
                (hh_d, "fg3m", item["fg3m_h"]),
                (hh_d, "fg3a", item["fg3a_h"]),
                (ha_d, "fg3m", item["fg3m_a"]),
                (ha_d, "fg3a", item["fg3a_a"]),
                (hh_d, "ast", item["ast_h"]),
                (ha_d, "ast", item["ast_a"]),
                (hh_d, "paint", item["paint_h"]),
                (ha_d, "paint", item["paint_a"]),
            ):
                if val is not None and not np.isnan(val):
                    target_d[k].append(float(val))
        pending_updates = []

    def _num_col(name: str) -> list[float]:
        if name not in df.columns:
            return [math.nan] * len(df)
        arr = df[name].to_numpy(dtype=float, copy=False)
        return arr.tolist()

    def _str_col(name: str) -> list[str]:
        if name not in df.columns:
            return [""] * len(df)
        return ["" if pd.isna(v) else str(v) for v in df[name].tolist()]

    n_rows = len(df)
    c_dt_ord = [d.toordinal() for d in df["event_date"].tolist()]
    c_home_id = [int(v) for v in df["home_id"].tolist()]
    c_away_id = [int(v) for v in df["away_id"].tolist()]
    c_season = _str_col("season")
    c_home_team = _str_col("home_team")
    c_away_team = _str_col("away_team")
    c_h_sc = _num_col("home_score")
    c_a_sc = _num_col("away_score")
    c_elo_h = _num_col("elo_home")
    c_elo_a = _num_col("elo_away")
    c_poss_h = _num_col("poss_home")
    c_poss_a = _num_col("poss_away")
    c_ortg_h = _num_col("ortg_home")
    c_drtg_h = _num_col("drtg_home")
    c_ortg_a = _num_col("ortg_away")
    c_drtg_a = _num_col("drtg_away")
    c_efg_h = _num_col("efg_home")
    c_efg_a = _num_col("efg_away")
    c_tov_h = _num_col("tov_pct_home")
    c_tov_a = _num_col("tov_pct_away")
    c_oreb_h = _num_col("oreb_pct_home")
    c_oreb_a = _num_col("oreb_pct_away")
    c_ftr_h = _num_col("ftr_home")
    c_ftr_a = _num_col("ftr_away")
    c_fg3r_h = _num_col("fg3_rate_home")
    c_fg3r_a = _num_col("fg3_rate_away")
    c_fg3m_h = _num_col("fg3m_home")
    c_fg3a_h = _num_col("fg3a_home")
    c_fg3m_a = _num_col("fg3m_away")
    c_fg3a_a = _num_col("fg3a_away")
    c_ast_h = _num_col("ast_home")
    c_ast_a = _num_col("ast_away")
    c_paint_h = _num_col("paint_home")
    c_paint_a = _num_col("paint_away")
    c_alt_h = _num_col("altitude_home_m")
    c_alt_a = _num_col("altitude_away_m")
    c_is_po = _num_col("is_playoffs")

    feat_rows: list[dict[str, float]] = []

    for i in range(n_rows):
        dt_ord = c_dt_ord[i]
        if pending_date_ord is not None and dt_ord != pending_date_ord:
            _flush_pending_updates()
        pending_date_ord = dt_ord

        h = c_home_id[i]
        a = c_away_id[i]
        seas = c_season[i]

        hh = hist[h]
        ha_d = hist[a]
        hh_v = hist_home[h]
        ha_v = hist_away[a]

        prior_pts = (lg_pts_sum / len(lg_pts_hist)) if lg_pts_hist else 112.0
        s_pts_acc, s_pts_n = season_lg_pts[seas]
        if s_pts_n >= lg_window:
            lg_avg_pts = prior_pts
        elif s_pts_n > 0:
            lg_avg_pts = (s_pts_acc + lg_prior_weight * prior_pts) / (s_pts_n + lg_prior_weight)
        else:
            lg_avg_pts = prior_pts

        lg_avg_pace = (lg_pace_sum / len(lg_pace_hist)) if lg_pace_hist else 99.0
        lg_avg_ortg = (lg_ortg_sum / len(lg_ortg_hist)) if lg_ortg_hist else 113.0

        prior_hca = (lg_hca_sum / len(lg_hca_hist)) if len(lg_hca_hist) >= 30 else 2.2
        s_hca_acc, s_hca_n = season_lg_hca[seas]
        if s_hca_n > 0:
            lg_hca_raw = (s_hca_acc + hca_prior_weight * prior_hca) / (s_hca_n + hca_prior_weight)
        else:
            lg_hca_raw = prior_hca
        lg_hca_pts = max(0.5, min(3.8, lg_hca_raw))

        # ---- F1: Ratings & temporada ----
        elo_h = c_elo_h[i]
        elo_a = c_elo_a[i]
        if math.isnan(elo_h):
            elo_h = 1500.0
        if math.isnan(elo_a):
            elo_a = 1500.0
        elo_diff = elo_h - elo_a
        elo_sum = elo_h + elo_a
        elo_prob_h = 1.0 / (1.0 + 10.0 ** ((elo_a - (elo_h + 50.0)) / 400.0))

        elo_hist_h = hh["elo"]
        elo_hist_a = ha_d["elo"]
        elo_delta5_h = (elo_h - elo_hist_h[-5]) if len(elo_hist_h) >= 5 else (elo_h - elo_hist_h[0] if elo_hist_h else 0.0)
        elo_delta5_a = (elo_a - elo_hist_a[-5]) if len(elo_hist_a) >= 5 else (elo_a - elo_hist_a[0] if elo_hist_a else 0.0)
        elo_delta10_h = (elo_h - elo_hist_h[-10]) if len(elo_hist_h) >= 10 else elo_delta5_h
        elo_delta10_a = (elo_a - elo_hist_a[-10]) if len(elo_hist_a) >= 10 else elo_delta5_a

        sw_h = season_wins[(seas, h)]
        sw_a = season_wins[(seas, a)]
        win_pct_s_h = (sw_h[0] + 2.0) / (sw_h[1] + 4.0)
        win_pct_s_a = (sw_a[0] + 2.0) / (sw_a[1] + 4.0)

        # ---- F2: Pace y eficiencia ofensiva/defensiva ----
        h_pace_e5 = _ewma_tail(hh["pace"], 12, 5)
        h_pace_e10 = _ewma_tail(hh["pace"], 25, 10)
        h_pace_e20 = _ewma_tail(hh["pace"], 38, 20)
        a_pace_e5 = _ewma_tail(ha_d["pace"], 12, 5)
        a_pace_e10 = _ewma_tail(ha_d["pace"], 25, 10)
        a_pace_e20 = _ewma_tail(ha_d["pace"], 38, 20)
        h_pace_std10 = _std_last(hh["pace"], 10)
        a_pace_std10 = _std_last(ha_d["pace"], 10)

        p_h_use = lg_avg_pace if math.isnan(h_pace_e10) else h_pace_e10
        p_a_use = lg_avg_pace if math.isnan(a_pace_e10) else a_pace_e10
        pace_expected_clash = (
            0.5 * (h_pace_e10 + a_pace_e10)
            if (not math.isnan(h_pace_e10) and not math.isnan(a_pace_e10))
            else math.nan
        )
        pace_diff = _safe_diff(h_pace_e10, a_pace_e10)

        h_ortg_e5 = _ewma_tail(hh["ortg"], 12, 5)
        h_ortg_e10 = _ewma_tail(hh["ortg"], 25, 10)
        h_ortg_e20 = _ewma_tail(hh["ortg"], 38, 20)
        h_drtg_e5 = _ewma_tail(hh["drtg"], 12, 5)
        h_drtg_e10 = _ewma_tail(hh["drtg"], 25, 10)
        h_drtg_e20 = _ewma_tail(hh["drtg"], 38, 20)

        a_ortg_e5 = _ewma_tail(ha_d["ortg"], 12, 5)
        a_ortg_e10 = _ewma_tail(ha_d["ortg"], 25, 10)
        a_ortg_e20 = _ewma_tail(ha_d["ortg"], 38, 20)
        a_drtg_e5 = _ewma_tail(ha_d["drtg"], 12, 5)
        a_drtg_e10 = _ewma_tail(ha_d["drtg"], 25, 10)
        a_drtg_e20 = _ewma_tail(ha_d["drtg"], 38, 20)

        h_net_e10 = _safe_diff(h_ortg_e10, h_drtg_e10)
        a_net_e10 = _safe_diff(a_ortg_e10, a_drtg_e10)
        net_rtg_diff = _safe_diff(h_net_e10, a_net_e10)
        h_net_e20 = _safe_diff(h_ortg_e20, h_drtg_e20)
        a_net_e20 = _safe_diff(a_ortg_e20, a_drtg_e20)

        # ---- F3: Eficiencia ajustada por rival y proyección de puntos ----
        h_adj_ortg_10 = _ewma_tail(hh["adj_ortg"], 25, 10)
        h_adj_drtg_10 = _ewma_tail(hh["adj_drtg"], 25, 10)
        a_adj_ortg_10 = _ewma_tail(ha_d["adj_ortg"], 25, 10)
        a_adj_drtg_10 = _ewma_tail(ha_d["adj_drtg"], 25, 10)
        # Mayor Net = más ataque ajustado y menos puntos recibidos ajustados
        h_adj_net_10 = _safe_diff(h_adj_ortg_10, h_adj_drtg_10)
        a_adj_net_10 = _safe_diff(a_adj_ortg_10, a_adj_drtg_10)
        adj_net_diff = _safe_diff(h_adj_net_10, a_adj_net_10)

        pace_proj = 0.5 * (p_h_use + p_a_use) if math.isnan(pace_expected_clash) else pace_expected_clash
        ho_use = lg_avg_ortg if math.isnan(h_ortg_e10) else h_ortg_e10
        hd_use = lg_avg_ortg if math.isnan(h_drtg_e10) else h_drtg_e10
        ao_use = lg_avg_ortg if math.isnan(a_ortg_e10) else a_ortg_e10
        ad_use = lg_avg_ortg if math.isnan(a_drtg_e10) else a_drtg_e10
        half_hca = 0.5 * lg_hca_pts
        proj_pts_home = pace_proj * (0.5 * (ho_use + ad_use)) / 100.0 + half_hca
        proj_pts_away = pace_proj * (0.5 * (ao_use + hd_use)) / 100.0 - half_hca
        proj_pts_total = proj_pts_home + proj_pts_away
        proj_pts_margin = proj_pts_home - proj_pts_away

        # ---- F4: Four Factors y triples ----
        h_efg_f_e10 = _ewma_tail(hh["efg_f"], 25, 10)
        h_efg_a_e10 = _ewma_tail(hh["efg_a"], 25, 10)
        a_efg_f_e10 = _ewma_tail(ha_d["efg_f"], 25, 10)
        a_efg_a_e10 = _ewma_tail(ha_d["efg_a"], 25, 10)

        h_tov_f_e10 = _ewma_tail(hh["tov_f"], 25, 10)
        h_tov_a_e10 = _ewma_tail(hh["tov_a"], 25, 10)
        a_tov_f_e10 = _ewma_tail(ha_d["tov_f"], 25, 10)
        a_tov_a_e10 = _ewma_tail(ha_d["tov_a"], 25, 10)

        h_oreb_f_e10 = _ewma_tail(hh["oreb_f"], 25, 10)
        h_oreb_a_e10 = _ewma_tail(hh["oreb_a"], 25, 10)
        a_oreb_f_e10 = _ewma_tail(ha_d["oreb_f"], 25, 10)
        a_oreb_a_e10 = _ewma_tail(ha_d["oreb_a"], 25, 10)

        h_ftr_f_e10 = _ewma_tail(hh["ftr_f"], 25, 10)
        h_ftr_a_e10 = _ewma_tail(hh["ftr_a"], 25, 10)
        a_ftr_f_e10 = _ewma_tail(ha_d["ftr_f"], 25, 10)
        a_ftr_a_e10 = _ewma_tail(ha_d["ftr_a"], 25, 10)

        h_fg3_rate_e10 = _ewma_tail(hh["fg3_rate"], 25, 10)
        a_fg3_rate_e10 = _ewma_tail(ha_d["fg3_rate"], 25, 10)

        h_fg3m_10 = math.fsum(list(hh["fg3m"])[-10:])
        h_fg3a_10 = math.fsum(list(hh["fg3a"])[-10:])
        a_fg3m_10 = math.fsum(list(ha_d["fg3m"])[-10:])
        a_fg3a_10 = math.fsum(list(ha_d["fg3a"])[-10:])
        h_fg3_pct_e10 = (h_fg3m_10 / h_fg3a_10) if h_fg3a_10 > 0 else math.nan
        a_fg3_pct_e10 = (a_fg3m_10 / a_fg3a_10) if a_fg3a_10 > 0 else math.nan

        efg_clash_h = (
            0.5 * (h_efg_f_e10 + a_efg_a_e10)
            if (not math.isnan(h_efg_f_e10) and not math.isnan(a_efg_a_e10))
            else math.nan
        )
        efg_clash_a = (
            0.5 * (a_efg_f_e10 + h_efg_a_e10)
            if (not math.isnan(a_efg_f_e10) and not math.isnan(h_efg_a_e10))
            else math.nan
        )

        # ---- F5: Puntos, splits por localía y volatilidad ----
        h_pts_f_e5 = _ewma_tail(hh["pts_f"], 12, 5)
        h_pts_f_e10 = _ewma_tail(hh["pts_f"], 25, 10)
        h_pts_a_e10 = _ewma_tail(hh["pts_a"], 25, 10)
        a_pts_f_e5 = _ewma_tail(ha_d["pts_f"], 12, 5)
        a_pts_f_e10 = _ewma_tail(ha_d["pts_f"], 25, 10)
        a_pts_a_e10 = _ewma_tail(ha_d["pts_a"], 25, 10)

        h_pts_f_home_e10 = _ewma_tail(hh_v["pts_f"], 20, 8)
        h_pts_a_home_e10 = _ewma_tail(hh_v["pts_a"], 20, 8)
        a_pts_f_away_e10 = _ewma_tail(ha_v["pts_f"], 20, 8)
        a_pts_a_away_e10 = _ewma_tail(ha_v["pts_a"], 20, 8)

        h_tot_pts_e10 = _ewma_tail(hh["tot_pts"], 25, 10)
        a_tot_pts_e10 = _ewma_tail(ha_d["tot_pts"], 25, 10)

        h_pts_f_std10 = _std_last(hh["pts_f"], 10)
        a_pts_f_std10 = _std_last(ha_d["pts_f"], 10)
        h_tot_std10 = _std_last(hh["tot_pts"], 10)
        a_tot_std10 = _std_last(ha_d["tot_pts"], 10)
        h_margin_std10 = _std_last(hh["margin"], 10)
        a_margin_std10 = _std_last(ha_d["margin"], 10)

        # ---- F6: Tendencias y estilo ----
        h_net_e5 = _ewma_tail(hh["net"], 12, 5)
        a_net_e5 = _ewma_tail(ha_d["net"], 12, 5)
        h_net_trend = (h_net_e5 - h_net_e10) if (not math.isnan(h_net_e5) and not math.isnan(h_net_e10)) else 0.0
        a_net_trend = (a_net_e5 - a_net_e10) if (not math.isnan(a_net_e5) and not math.isnan(a_net_e10)) else 0.0

        h_pace_trend = (h_pace_e5 - h_pace_e20) if (not math.isnan(h_pace_e5) and not math.isnan(h_pace_e20)) else 0.0
        a_pace_trend = (a_pace_e5 - a_pace_e20) if (not math.isnan(a_pace_e5) and not math.isnan(a_pace_e20)) else 0.0

        h_efg_e5 = _ewma_tail(hh["efg_f"], 12, 5)
        a_efg_e5 = _ewma_tail(ha_d["efg_f"], 12, 5)
        h_efg_trend = (h_efg_e5 - h_efg_f_e10) if (not math.isnan(h_efg_e5) and not math.isnan(h_efg_f_e10)) else 0.0
        a_efg_trend = (a_efg_e5 - a_efg_f_e10) if (not math.isnan(a_efg_e5) and not math.isnan(a_efg_f_e10)) else 0.0

        h_win_streak = float(_win_streak(hh["win"]))
        a_win_streak = float(_win_streak(ha_d["win"]))
        h_ast_e10 = _ewma_tail(hh["ast"], 25, 10)
        a_ast_e10 = _ewma_tail(ha_d["ast"], 25, 10)
        h_paint_e10 = _ewma_tail(hh["paint"], 25, 10)
        a_paint_e10 = _ewma_tail(ha_d["paint"], 25, 10)

        # ---- F7: Fatiga, calendario (multi-jornada scheduled) y altitud ----
        sd_h = sched_dates[h]
        sd_a = sched_dates[a]
        rest_days_h = float(min(dt_ord - sd_h[-1], 10)) if sd_h else 7.0
        rest_days_a = float(min(dt_ord - sd_a[-1], 10)) if sd_a else 7.0
        rest_diff = rest_days_h - rest_days_a

        is_b2b_h = 1.0 if rest_days_h <= 1.0 else 0.0
        is_b2b_a = 1.0 if rest_days_a <= 1.0 else 0.0
        b2b_diff = is_b2b_h - is_b2b_a

        # Conteo inclusive del partido actual en ventanas móviles de 4 y 6 días calendario
        g_in_4d_h = float(1 + sum(1 for d_o in sd_h if 0 < (dt_ord - d_o) <= 3))
        g_in_4d_a = float(1 + sum(1 for d_o in sd_a if 0 < (dt_ord - d_o) <= 3))
        g_in_6d_h = float(1 + sum(1 for d_o in sd_h if 0 < (dt_ord - d_o) <= 5))
        g_in_6d_a = float(1 + sum(1 for d_o in sd_a if 0 < (dt_ord - d_o) <= 5))
        is_3in4_h = 1.0 if g_in_4d_h >= 3.0 else 0.0
        is_3in4_a = 1.0 if g_in_4d_a >= 3.0 else 0.0

        away_road_trip_len = float(1 + _venue_streak(sched_venues[a], "A"))
        home_homestand_len = float(1 + _venue_streak(sched_venues[h], "H"))

        alt_h = c_alt_h[i]
        alt_a = c_alt_a[i]
        if math.isnan(alt_h):
            canon_h = canonical_nba_team_name(c_home_team[i])
            alt_h = float(get_nba_team_meta(canon_h)["altitude_m"]) if canon_h else 150.0
        if math.isnan(alt_a):
            canon_a = canonical_nba_team_name(c_away_team[i])
            alt_a = float(get_nba_team_meta(canon_a)["altitude_m"]) if canon_a else 150.0
        altitude_diff_m = alt_h - alt_a

        is_po = c_is_po[i]
        is_playoffs = 1.0 if (not math.isnan(is_po) and is_po >= 0.5) else 0.0
        season_progress = min(0.5 * (sw_h[1] + sw_a[1]) / 82.0, 1.0)

        # ---- F8: H2H ----
        pk = (min(h, a), max(h, a))
        h2h_dq = h2h_hist.get(pk)
        h2h_n = float(len(h2h_dq)) if h2h_dq else 0.0
        if h2h_n > 0:
            sign = 1.0 if h < a else -1.0
            margins_sum = 0.0
            tot_sum = 0.0
            wins_cnt = 0.0
            for m_raw, tp_raw in h2h_dq:  # type: ignore[union-attr]
                mh = m_raw * sign
                margins_sum += mh
                tot_sum += tp_raw
                if mh > 0:
                    wins_cnt += 1.0
            h2h_margin_h = margins_sum / h2h_n
            h2h_total_pts = tot_sum / h2h_n
            h2h_win_rate_h = wins_cnt / h2h_n
        else:
            h2h_margin_h = 0.0
            h2h_total_pts = lg_avg_pts * 2.0
            h2h_win_rate_h = 0.5

        feat_rows.append(
            {
                # F1
                "elo_home": elo_h,
                "elo_away": elo_a,
                "elo_diff": elo_diff,
                "elo_sum": elo_sum,
                "elo_prob_h": elo_prob_h,
                "elo_delta5_h": elo_delta5_h,
                "elo_delta5_a": elo_delta5_a,
                "elo_delta10_h": elo_delta10_h,
                "elo_delta10_a": elo_delta10_a,
                "win_pct_s_h": win_pct_s_h,
                "win_pct_s_a": win_pct_s_a,
                # F2
                "h_pace_e5": h_pace_e5,
                "h_pace_e10": h_pace_e10,
                "h_pace_e20": h_pace_e20,
                "a_pace_e5": a_pace_e5,
                "a_pace_e10": a_pace_e10,
                "a_pace_e20": a_pace_e20,
                "pace_expected_clash": pace_expected_clash,
                "pace_diff": pace_diff,
                "h_pace_std10": h_pace_std10,
                "a_pace_std10": a_pace_std10,
                "h_ortg_e5": h_ortg_e5,
                "h_ortg_e10": h_ortg_e10,
                "h_ortg_e20": h_ortg_e20,
                "h_drtg_e5": h_drtg_e5,
                "h_drtg_e10": h_drtg_e10,
                "h_drtg_e20": h_drtg_e20,
                "a_ortg_e5": a_ortg_e5,
                "a_ortg_e10": a_ortg_e10,
                "a_ortg_e20": a_ortg_e20,
                "a_drtg_e5": a_drtg_e5,
                "a_drtg_e10": a_drtg_e10,
                "a_drtg_e20": a_drtg_e20,
                "h_net_e10": h_net_e10,
                "a_net_e10": a_net_e10,
                "net_rtg_diff": net_rtg_diff,
                "h_net_e20": h_net_e20,
                "a_net_e20": a_net_e20,
                # F3
                "h_adj_ortg_10": h_adj_ortg_10,
                "h_adj_drtg_10": h_adj_drtg_10,
                "a_adj_ortg_10": a_adj_ortg_10,
                "a_adj_drtg_10": a_adj_drtg_10,
                "h_adj_net_10": h_adj_net_10,
                "a_adj_net_10": a_adj_net_10,
                "adj_net_diff": adj_net_diff,
                "proj_pts_home": proj_pts_home,
                "proj_pts_away": proj_pts_away,
                "proj_pts_total": proj_pts_total,
                "proj_pts_margin": proj_pts_margin,
                # F4
                "h_efg_f_e10": h_efg_f_e10,
                "h_efg_a_e10": h_efg_a_e10,
                "a_efg_f_e10": a_efg_f_e10,
                "a_efg_a_e10": a_efg_a_e10,
                "h_tov_f_e10": h_tov_f_e10,
                "h_tov_a_e10": h_tov_a_e10,
                "a_tov_f_e10": a_tov_f_e10,
                "a_tov_a_e10": a_tov_a_e10,
                "h_oreb_f_e10": h_oreb_f_e10,
                "h_oreb_a_e10": h_oreb_a_e10,
                "a_oreb_f_e10": a_oreb_f_e10,
                "a_oreb_a_e10": a_oreb_a_e10,
                "h_ftr_f_e10": h_ftr_f_e10,
                "h_ftr_a_e10": h_ftr_a_e10,
                "a_ftr_f_e10": a_ftr_f_e10,
                "a_ftr_a_e10": a_ftr_a_e10,
                "h_fg3_rate_e10": h_fg3_rate_e10,
                "a_fg3_rate_e10": a_fg3_rate_e10,
                "h_fg3_pct_e10": h_fg3_pct_e10,
                "a_fg3_pct_e10": a_fg3_pct_e10,
                "efg_clash_h": efg_clash_h,
                "efg_clash_a": efg_clash_a,
                # F5
                "h_pts_f_e5": h_pts_f_e5,
                "h_pts_f_e10": h_pts_f_e10,
                "h_pts_a_e10": h_pts_a_e10,
                "a_pts_f_e5": a_pts_f_e5,
                "a_pts_f_e10": a_pts_f_e10,
                "a_pts_a_e10": a_pts_a_e10,
                "h_pts_f_home_e10": h_pts_f_home_e10,
                "h_pts_a_home_e10": h_pts_a_home_e10,
                "a_pts_f_away_e10": a_pts_f_away_e10,
                "a_pts_a_away_e10": a_pts_a_away_e10,
                "h_tot_pts_e10": h_tot_pts_e10,
                "a_tot_pts_e10": a_tot_pts_e10,
                "h_pts_f_std10": h_pts_f_std10,
                "a_pts_f_std10": a_pts_f_std10,
                "h_tot_std10": h_tot_std10,
                "a_tot_std10": a_tot_std10,
                "h_margin_std10": h_margin_std10,
                "a_margin_std10": a_margin_std10,
                # F6
                "h_net_trend": h_net_trend,
                "a_net_trend": a_net_trend,
                "h_pace_trend": h_pace_trend,
                "a_pace_trend": a_pace_trend,
                "h_efg_trend": h_efg_trend,
                "a_efg_trend": a_efg_trend,
                "h_win_streak": h_win_streak,
                "a_win_streak": a_win_streak,
                "h_ast_e10": h_ast_e10,
                "a_ast_e10": a_ast_e10,
                "h_paint_e10": h_paint_e10,
                "a_paint_e10": a_paint_e10,
                # F7
                "rest_days_h": rest_days_h,
                "rest_days_a": rest_days_a,
                "rest_diff": rest_diff,
                "is_b2b_h": is_b2b_h,
                "is_b2b_a": is_b2b_a,
                "b2b_diff": b2b_diff,
                "g_in_4d_h": g_in_4d_h,
                "g_in_4d_a": g_in_4d_a,
                "g_in_6d_h": g_in_6d_h,
                "g_in_6d_a": g_in_6d_a,
                "is_3in4_h": is_3in4_h,
                "is_3in4_a": is_3in4_a,
                "away_road_trip_len": away_road_trip_len,
                "home_homestand_len": home_homestand_len,
                "altitude_home_m": alt_h,
                "altitude_diff_m": altitude_diff_m,
                "is_playoffs": is_playoffs,
                "season_progress": season_progress,
                "lg_avg_pts": lg_avg_pts,
                "lg_avg_pace": lg_avg_pace,
                # F8
                "h2h_n": h2h_n,
                "h2h_margin_h": h2h_margin_h,
                "h2h_total_pts": h2h_total_pts,
                "h2h_win_rate_h": h2h_win_rate_h,
            }
        )

        # Preparar actualización diferida al cierre del día
        h_sc = c_h_sc[i]
        a_sc = c_a_sc[i]
        is_fin = (not math.isnan(h_sc)) and (not math.isnan(a_sc))

        if is_fin:
            poss_h = c_poss_h[i]
            poss_a = c_poss_a[i]
            pace_val = poss_a if math.isnan(poss_h) else poss_h
            ortg_h = c_ortg_h[i]
            drtg_h = c_drtg_h[i]
            ortg_a = c_ortg_a[i]
            drtg_a = c_drtg_a[i]
            net_h = (ortg_h - drtg_h) if (not math.isnan(ortg_h) and not math.isnan(drtg_h)) else math.nan
            net_a = (ortg_a - drtg_a) if (not math.isnan(ortg_a) and not math.isnan(drtg_a)) else math.nan

            # Residuos causales contra el rating pre-partido del rival en este instante
            adj_ortg_h = (ortg_h - ad_use) if not math.isnan(ortg_h) else math.nan
            adj_drtg_h = (drtg_h - ao_use) if not math.isnan(drtg_h) else math.nan
            adj_ortg_a = (ortg_a - hd_use) if not math.isnan(ortg_a) else math.nan
            adj_drtg_a = (drtg_a - ho_use) if not math.isnan(drtg_a) else math.nan

            pending_updates.append(
                {
                    "is_finished": True,
                    "dt_ord": dt_ord,
                    "season": seas,
                    "h": h,
                    "a": a,
                    "h_pts": h_sc,
                    "a_pts": a_sc,
                    "elo_h": elo_h,
                    "elo_a": elo_a,
                    "pace": None if math.isnan(pace_val) else pace_val,
                    "ortg_h": None if math.isnan(ortg_h) else ortg_h,
                    "drtg_h": None if math.isnan(drtg_h) else drtg_h,
                    "ortg_a": None if math.isnan(ortg_a) else ortg_a,
                    "drtg_a": None if math.isnan(drtg_a) else drtg_a,
                    "net_h": None if math.isnan(net_h) else net_h,
                    "net_a": None if math.isnan(net_a) else net_a,
                    "adj_ortg_h": None if math.isnan(adj_ortg_h) else adj_ortg_h,
                    "adj_drtg_h": None if math.isnan(adj_drtg_h) else adj_drtg_h,
                    "adj_ortg_a": None if math.isnan(adj_ortg_a) else adj_ortg_a,
                    "adj_drtg_a": None if math.isnan(adj_drtg_a) else adj_drtg_a,
                    "efg_h": c_efg_h[i],
                    "efg_a": c_efg_a[i],
                    "tov_pct_h": c_tov_h[i],
                    "tov_pct_a": c_tov_a[i],
                    "oreb_pct_h": c_oreb_h[i],
                    "oreb_pct_a": c_oreb_a[i],
                    "ftr_h": c_ftr_h[i],
                    "ftr_a": c_ftr_a[i],
                    "fg3_rate_h": c_fg3r_h[i],
                    "fg3_rate_a": c_fg3r_a[i],
                    "fg3m_h": c_fg3m_h[i],
                    "fg3a_h": c_fg3a_h[i],
                    "fg3m_a": c_fg3m_a[i],
                    "fg3a_a": c_fg3a_a[i],
                    "ast_h": c_ast_h[i],
                    "ast_a": c_ast_a[i],
                    "paint_h": c_paint_h[i],
                    "paint_a": c_paint_a[i],
                }
            )
        else:
            pending_updates.append({"is_finished": False, "dt_ord": dt_ord, "h": h, "a": a})

    _flush_pending_updates()

    base_cols = [c for c in ALL_NBA_FEATURE_COLS if c not in NBA_PLAYER_FEATURE_COLS]
    X_base = pd.DataFrame(feat_rows, columns=base_cols, index=df.index, dtype=float)
    X_players, _ = build_nba_player_feature_block(
        df,
        player_appearances_df,
        live_injuries_by_event=live_injuries_by_event,
    )
    X = pd.concat([X_base, X_players], axis=1)[ALL_NBA_FEATURE_COLS]
    X = X.replace([np.inf, -np.inf], np.nan)
    return df, X
