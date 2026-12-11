"""Pruebas unitarias estrictas anti-fuga temporal (Zero Data Leakage) para NBA (Hito 2.2)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.sports.nba.features import (
    ALL_NBA_FEATURE_COLS,
    NBA_MARKET_FEATURE_SETS,
    build_nba_feature_matrix,
)


def _synthetic_nba_matches() -> pd.DataFrame:
    dates = pd.date_range("2024-11-01", periods=12, freq="2D")
    pairs = [(1, 2), (3, 4), (2, 3), (4, 1), (1, 3), (2, 4)] * 2
    scores = [
        (114, 108),
        (102, 99),
        (120, 125),
        (110, 104),
        (108, 100),
        (118, 112),
        (122, 115),
        (98, 104),
        (116, 111),
        (105, 109),
        (126, 119),
        (112, 101),
    ]
    names = {
        1: "Boston Celtics",
        2: "Los Angeles Lakers",
        3: "Denver Nuggets",
        4: "Miami Heat",
    }
    rows = []
    for i, (dt, (h, a), (hs, as_)) in enumerate(zip(dates, pairs, scores)):
        rows.append(
            {
                "event_id": i + 1,
                "league_id": 10,
                "league": "NBA",
                "season": "2024-25" if i < 6 else "2025-26",
                "event_date": dt,
                "home_id": h,
                "away_id": a,
                "home_team": names[h],
                "away_team": names[a],
                "status": "finished",
                "home_score": float(hs),
                "away_score": float(as_),
                "elo_home": 1520.0 + 5.0 * h,
                "elo_away": 1490.0 + 5.0 * a,
                "poss_home": 99.0 + (i % 4),
                "poss_away": 99.0 + (i % 4),
                "ortg_home": 113.5 + 1.2 * (hs > as_),
                "drtg_home": 109.0 + 1.5 * (hs < as_),
                "ortg_away": 110.5 + 1.2 * (as_ > hs),
                "drtg_away": 112.0 + 1.5 * (as_ < hs),
                "efg_home": 0.545,
                "efg_away": 0.525,
                "tov_pct_home": 0.128,
                "tov_pct_away": 0.134,
                "oreb_pct_home": 0.245,
                "oreb_pct_away": 0.220,
                "ftr_home": 0.250,
                "ftr_away": 0.230,
                "fg3_rate_home": 0.410,
                "fg3_rate_away": 0.390,
                "fg3m_home": 14.0,
                "fg3a_home": 37.0,
                "fg3m_away": 12.0,
                "fg3a_away": 34.0,
                "ast_home": 27.0,
                "ast_away": 24.0,
                "paint_home": 48.0,
                "paint_away": 44.0,
                "is_playoffs": 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_nba_zero_data_leakage_future_mutation() -> None:
    """Mutar drásticamente partidos futuros (índices 8..11) no altera ninguna feature de 0..8."""
    df_orig = _synthetic_nba_matches()
    _, X_orig = build_nba_feature_matrix(df_orig)

    assert len(ALL_NBA_FEATURE_COLS) == 153
    assert list(X_orig.columns) == ALL_NBA_FEATURE_COLS
    for mkt, cols in NBA_MARKET_FEATURE_SETS.items():
        assert all(c in X_orig.columns for c in cols), f"Columna faltante en perfil {mkt}"

    df_mut = df_orig.copy()
    df_mut.loc[8:, "home_score"] = 165.0
    df_mut.loc[8:, "away_score"] = 70.0
    df_mut.loc[8:, "poss_home"] = 128.0
    df_mut.loc[8:, "poss_away"] = 128.0
    df_mut.loc[8:, "ortg_home"] = 148.0
    df_mut.loc[8:, "drtg_home"] = 72.0
    df_mut.loc[8:, "efg_home"] = 0.78
    _, X_mut = build_nba_feature_matrix(df_mut)

    # Incluye índice 8 porque ese partido se predice ANTES del salto inicial
    pd.testing.assert_frame_equal(
        X_orig.iloc[:9], X_mut.iloc[:9], check_exact=False, rtol=1e-12, atol=1e-12
    )


def test_nba_same_day_isolation() -> None:
    """Dos partidos el mismo día D (equipos distintos) son 100 % independientes entre sí."""
    df = _synthetic_nba_matches().iloc[:6].copy()
    same_day = pd.Timestamp("2025-11-10")
    match_a = df.iloc[0].to_dict()
    match_a.update(
        {
            "event_id": 101,
            "event_date": same_day,
            "home_id": 1,
            "away_id": 2,
            "home_team": "Boston Celtics",
            "away_team": "Los Angeles Lakers",
            "home_score": 115.0,
            "away_score": 108.0,
            "poss_home": 101.0,
            "ortg_home": 118.0,
        }
    )
    match_b = df.iloc[1].to_dict()
    match_b.update(
        {
            "event_id": 102,
            "event_date": same_day,
            "home_id": 3,
            "away_id": 4,
            "home_team": "Denver Nuggets",
            "away_team": "Miami Heat",
            "home_score": 106.0,
            "away_score": 101.0,
            "poss_home": 96.0,
            "ortg_home": 110.0,
        }
    )

    df_a = pd.concat([df, pd.DataFrame([match_a, match_b])], ignore_index=True)
    _, X_a = build_nba_feature_matrix(df_a)

    df_b = df_a.copy()
    df_b.loc[df_b["event_id"] == 101, "home_score"] = 175.0
    df_b.loc[df_b["event_id"] == 101, "poss_home"] = 135.0
    df_b.loc[df_b["event_id"] == 101, "ortg_home"] = 155.0
    _, X_b = build_nba_feature_matrix(df_b)

    row_b_idx = df_a.index[df_a["event_id"] == 102][0]
    pd.testing.assert_series_equal(
        X_a.iloc[row_b_idx], X_b.iloc[row_b_idx], check_exact=False, rtol=1e-12, atol=1e-12
    )


def test_nba_fatigue_b2b_3in4_road_trip_and_altitude() -> None:
    """Verifica detección exacta de B2B, 3-in-4, gira de visitante y altitud en Denver."""
    base = _synthetic_nba_matches().iloc[0].to_dict()
    games = [
        # Día 1: Lakers juegan de visitantes en Miami
        {
            **base,
            "event_id": 201,
            "event_date": pd.Timestamp("2025-11-01"),
            "home_id": 4,
            "away_id": 2,
            "home_team": "Miami Heat",
            "away_team": "Los Angeles Lakers",
        },
        # Día 2 (B2B): Lakers juegan de visitantes en Boston
        {
            **base,
            "event_id": 202,
            "event_date": pd.Timestamp("2025-11-02"),
            "home_id": 1,
            "away_id": 2,
            "home_team": "Boston Celtics",
            "away_team": "Los Angeles Lakers",
        },
        # Día 4 (3-in-4, 3.er juego de gira): Lakers visitan Denver (1609 m)
        {
            **base,
            "event_id": 203,
            "event_date": pd.Timestamp("2025-11-04"),
            "home_id": 3,
            "away_id": 2,
            "home_team": "Denver Nuggets",
            "away_team": "Los Angeles Lakers",
        },
    ]
    _, X = build_nba_feature_matrix(pd.DataFrame(games))

    # Juego 2 (día 2): B2B visitante exacto
    assert X.loc[1, "rest_days_a"] == 1.0
    assert X.loc[1, "is_b2b_a"] == 1.0
    assert X.loc[1, "away_road_trip_len"] == 2.0

    # Juego 3 (día 4): 3-in-4 noches, gira de 3+ partidos en la altura de Denver
    assert X.loc[2, "rest_days_a"] == 2.0
    assert X.loc[2, "g_in_4d_a"] == 3.0
    assert X.loc[2, "is_3in4_a"] == 1.0
    assert X.loc[2, "away_road_trip_len"] >= 2.0
    assert X.loc[2, "altitude_home_m"] == 1609.0
    assert X.loc[2, "altitude_diff_m"] == 1609.0 - 87.0


def test_nba_scheduled_multiday_no_history_corruption() -> None:
    """Partidos `scheduled` consecutivos actualizan descanso/B2B sin corromper eficiencia histórica."""
    df_hist = _synthetic_nba_matches()
    _, X_hist_only = build_nba_feature_matrix(df_hist)

    fut_base = df_hist.iloc[-1].to_dict()
    fut_tue = {
        **fut_base,
        "event_id": 901,
        "event_date": pd.Timestamp("2025-12-09"),
        "home_id": 1,
        "away_id": 2,
        "home_team": "Boston Celtics",
        "away_team": "Los Angeles Lakers",
        "status": "scheduled",
        "home_score": np.nan,
        "away_score": np.nan,
        "poss_home": np.nan,
        "poss_away": np.nan,
        "ortg_home": np.nan,
        "drtg_home": np.nan,
        "ortg_away": np.nan,
        "drtg_away": np.nan,
        "efg_home": np.nan,
        "efg_away": np.nan,
    }
    # Segundo partido consecutivo (miércoles, B2B para Boston ahora como visitante en Miami)
    fut_wed = {
        **fut_tue,
        "event_id": 902,
        "event_date": pd.Timestamp("2025-12-10"),
        "home_id": 4,
        "away_id": 1,
        "home_team": "Miami Heat",
        "away_team": "Boston Celtics",
    }

    df_full = pd.concat([df_hist, pd.DataFrame([fut_tue, fut_wed])], ignore_index=True)
    _, X_full = build_nba_feature_matrix(df_full)

    # Filas históricas 100 % idénticas con/sin partidos scheduled
    pd.testing.assert_frame_equal(
        X_hist_only, X_full.iloc[: len(df_hist)], check_exact=False, rtol=1e-12, atol=1e-12
    )

    row_tue = len(df_hist)
    row_wed = len(df_hist) + 1
    assert X_full.loc[row_wed, "rest_days_a"] == 1.0
    assert X_full.loc[row_wed, "is_b2b_a"] == 1.0

    # Boston (home en martes -> away en miércoles): promedios de eficiencia intactos (no NaN)
    assert np.isclose(X_full.loc[row_wed, "a_ortg_e10"], X_full.loc[row_tue, "h_ortg_e10"], rtol=1e-12)
    assert np.isclose(X_full.loc[row_wed, "a_pace_e10"], X_full.loc[row_tue, "h_pace_e10"], rtol=1e-12)
    assert np.isclose(X_full.loc[row_wed, "a_pts_f_e10"], X_full.loc[row_tue, "h_pts_f_e10"], rtol=1e-12)


def test_nba_elo_hca50_and_adaptive_league_baselines_causal() -> None:
    """Verifica Elo HCA=50 en elo_prob_h, lg_avg_pts adaptativo por temporada y HCA causal en proj_pts."""
    base = _synthetic_nba_matches().iloc[0].to_dict()
    rows = []
    # 45 partidos en temporada 2025-26 de anotación alta (120-116, total=236 -> 118/eq, margen=+4)
    for i, dt in enumerate(pd.date_range("2025-11-01", periods=45, freq="D")):
        rows.append(
            {
                **base,
                "event_id": 1000 + i,
                "season": "2025-26",
                "event_date": dt,
                "home_id": 1 if i % 2 == 0 else 3,
                "away_id": 2 if i % 2 == 0 else 4,
                "home_score": 120.0,
                "away_score": 116.0,
                "elo_home": 1500.0,
                "elo_away": 1500.0,
            }
        )
    # 45 partidos en temporada 2026-27 de anotación más baja y menor HCA (106-105, total=211 -> 105.5/eq, margen=+1)
    for i, dt in enumerate(pd.date_range("2026-10-25", periods=45, freq="D")):
        rows.append(
            {
                **base,
                "event_id": 2000 + i,
                "season": "2026-27",
                "event_date": dt,
                "home_id": 1 if i % 2 == 0 else 3,
                "away_id": 2 if i % 2 == 0 else 4,
                "home_score": 106.0,
                "away_score": 105.0,
                "elo_home": 1500.0,
                "elo_away": 1500.0,
            }
        )
    _, X = build_nba_feature_matrix(pd.DataFrame(rows))

    # Elo igualado (1500 vs 1500) debe reflejar HCA=50 (~57.15 %), no 70 (~59.94 %)
    expected_p50 = 1.0 / (1.0 + 10.0 ** (-50.0 / 400.0))
    assert np.isclose(X.loc[0, "elo_prob_h"], expected_p50, atol=1e-6)

    # Al final de 2025-26 lg_avg_pts ~ 118; tras 44 partidos de 2026-27 debe haber bajado claramente (< 112)
    assert X.loc[44, "lg_avg_pts"] > 117.5
    assert X.loc[89, "lg_avg_pts"] < 112.0

    # Ventaja local implícita en proj_pts_margin debe comprimirse al bajar el margen real de +4 a +1
    assert X.loc[89, "proj_pts_margin"] < X.loc[44, "proj_pts_margin"]


def test_nba_block3_player_impact_zero_leakage_and_live_injuries() -> None:
    """Verifica Bloque 3: cero fuga temporal con player_appearances, baja aguda vs crónica y normalización."""
    from src.sports.nba.player_impact import (
        extract_espn_athlete_id,
        normalize_player_name,
    )

    assert normalize_player_name("Nikola Jokić") == "nikola jokic"
    assert normalize_player_name("Luka Dončić") == "luka doncic"
    assert normalize_player_name("Jabari Smith Jr.") == "jabari smith"
    assert normalize_player_name("P.J. Washington") == "pj washington"
    assert (
        extract_espn_athlete_id(
            {"links": [{"href": "https://www.espn.com/nba/player/_/id/4397020/luguentz-dort"}]}
        )
        == "4397020"
    )

    # 8 partidos históricos entre equipo 1 (con superestrella id=901) y equipo 2 (rotación pareja)
    base = _synthetic_nba_matches().iloc[0].to_dict()
    games = []
    app_rows = []
    for i, dt in enumerate(pd.date_range("2026-10-25", periods=8, freq="2D")):
        eid = 500 + i
        games.append(
            {
                **base,
                "event_id": eid,
                "season": "2026-27",
                "event_date": dt,
                "home_id": 1,
                "away_id": 2,
                "home_score": 118.0,
                "away_score": 108.0,
                "status": "finished",
            }
        )
        # Equipo 1: superestrella 901 (36 min, producción élite) + 4 compañeros promedio + 1 estrella lesionada larga 999 (solo jugó partido 0)
        app_rows.append(
            {
                "event_id": eid,
                "participant_id": 1,
                "side": "home",
                "athlete_id": "901",
                "athlete_name": "Nikola Jokić",
                "normalized_name": "nikola jokic",
                "minutes": 36.0,
                "starter": 1,
                "off_box_raw": 28.0,
                "def_box_raw": 8.0,
                "plus_minus": 14.0,
            }
        )
        for j in range(4):
            app_rows.append(
                {
                    "event_id": eid,
                    "participant_id": 1,
                    "side": "home",
                    "athlete_id": f"91{j}",
                    "athlete_name": f"Role Home {j}",
                    "normalized_name": f"role home {j}",
                    "minutes": 34.0,
                    "starter": 1,
                    "off_box_raw": 9.0,
                    "def_box_raw": 3.0,
                    "plus_minus": 2.0,
                }
            )
        # Equipo 2: 5 titulares promedio
        for j in range(5):
            app_rows.append(
                {
                    "event_id": eid,
                    "participant_id": 2,
                    "side": "away",
                    "athlete_id": f"82{j}",
                    "athlete_name": f"Role Away {j}",
                    "normalized_name": f"role away {j}",
                    "minutes": 35.0,
                    "starter": 1,
                    "off_box_raw": 9.0,
                    "def_box_raw": 3.0,
                    "plus_minus": -2.0,
                }
            )

    # Añadir 1 partido futuro (scheduled)
    fut_eid = 600
    games.append(
        {
            **base,
            "event_id": fut_eid,
            "season": "2026-27",
            "event_date": pd.Timestamp("2026-11-15"),
            "home_id": 1,
            "away_id": 2,
            "home_score": np.nan,
            "away_score": np.nan,
            "status": "scheduled",
        }
    )

    df_games = pd.DataFrame(games)
    df_apps = pd.DataFrame(app_rows)

    # A. Sano (sin lesiones en partido futuro)
    _, X_healthy = build_nba_feature_matrix(
        df_games, player_appearances_df=df_apps, live_injuries_by_event={}
    )
    # B. Estrella 901 Out en partido futuro (matched por nombre normalizado sin tilde!)
    _, X_star_out = build_nba_feature_matrix(
        df_games,
        player_appearances_df=df_apps,
        live_injuries_by_event={fut_eid: {"home": {"nm:nikola jokic": 1.0}}},
    )

    # Cero fuga hacia el pasado: filas históricas 0..7 son 100% idénticas
    pd.testing.assert_frame_equal(
        X_healthy.iloc[:8], X_star_out.iloc[:8], check_exact=False, rtol=1e-12, atol=1e-12
    )
    # En el partido futuro, con la superestrella Out, avail_imp_h y delta_lineup_h caen con fuerza y acute_miss_h > 0
    assert X_healthy.loc[8, "roster_imp_h"] > X_healthy.loc[8, "roster_imp_a"]
    assert X_star_out.loc[8, "avail_imp_h"] < X_healthy.loc[8, "avail_imp_h"] - 1.0
    assert X_star_out.loc[8, "delta_lineup_h"] < -1.0
    assert X_star_out.loc[8, "acute_miss_h"] > 1.0

    # Cero fuga al mutar apariciones de un partido futuro finalizado (índice 6..7)
    df_apps_mut = df_apps.copy()
    df_apps_mut.loc[df_apps_mut["event_id"] >= 506, "off_box_raw"] = 80.0
    _, X_mut = build_nba_feature_matrix(
        df_games, player_appearances_df=df_apps_mut, live_injuries_by_event={}
    )
    pd.testing.assert_frame_equal(
        X_healthy.iloc[:6], X_mut.iloc[:6], check_exact=False, rtol=1e-12, atol=1e-12
    )

