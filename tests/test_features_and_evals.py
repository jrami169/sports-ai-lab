"""Pruebas unitarias estrictas anti-fuga temporal (Zero Data Leakage) y coherencia de métricas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.evals import (
    build_season_walk_forward_folds,
    derive_dnb_from_1x2,
    evaluate_all_football_markets,
    poisson_deviance,
    rps_score,
)
from src.sports.football.features import build_feature_matrix


def _synthetic_matches() -> pd.DataFrame:
    dates = pd.date_range("2022-08-10", periods=12, freq="7D")
    rows = []
    pairs = [(1, 2), (3, 4), (2, 3), (4, 1), (1, 3), (2, 4)] * 2
    scores = [(2, 0), (1, 1), (0, 3), (2, 1), (1, 0), (2, 2), (3, 1), (0, 0), (1, 2), (2, 0), (0, 1), (4, 2)]
    for i, (dt, (h, a), (hs, as_)) in enumerate(zip(dates, pairs, scores)):
        rows.append(
            {
                "event_id": i + 1,
                "league_id": 1,
                "league": "Premier League",
                "season": "2022-23" if i < 6 else "2023-24",
                "event_date": dt,
                "home_id": h,
                "away_id": a,
                "home_team": f"Team_{h}",
                "away_team": f"Team_{a}",
                "home_score": hs,
                "away_score": as_,
                "ht_home_score": hs // 2,
                "ht_away_score": as_ // 2,
                "h2_home_score": hs - (hs // 2),
                "h2_away_score": as_ - (as_ // 2),
                "total_goals": hs + as_,
                "goal_diff": hs - as_,
                "over_15": int(hs + as_ > 1.5),
                "over_25": int(hs + as_ > 2.5),
                "over_35": int(hs + as_ > 3.5),
                "btts": int(hs > 0 and as_ > 0),
                "result_1x2": 0 if hs > as_ else (1 if hs == as_ else 2),
                "elo_home": 1500.0 + 10.0 * h,
                "elo_away": 1500.0 + 10.0 * a,
                "shots_home": 12.0,
                "shots_away": 9.0,
                "sot_home": 5.0,
                "sot_away": 3.0,
                "corners_home": 6.0,
                "corners_away": 4.0,
                "fouls_home": 11.0,
                "fouls_away": 12.0,
                "yellow_home": 2.0,
                "yellow_away": 2.0,
                "red_home": 0.0,
                "red_away": 0.0,
                "xg_home": 1.4,
                "xg_away": 0.9,
                "npxg_home": 1.3,
                "npxg_away": 0.9,
                "ppda_home": 9.5,
                "ppda_away": 11.0,
                "deep_home": 7.0,
                "deep_away": 4.0,
                "xpts_home": 1.9,
                "xpts_away": 0.8,
                "has_real_xg": 1,
            }
        )
    return pd.DataFrame(rows)


def test_zero_data_leakage_future_mutation_does_not_alter_past_features() -> None:
    """Si cambiamos drásticamente los resultados de los partidos futuros (índices 8..11),
    las features de los partidos anteriores (índices 0..7) deben permanecer 100 % idénticas."""
    df_orig = _synthetic_matches()
    _, X_orig = build_feature_matrix(df_orig, use_proxy_xg=False)

    df_mut = df_orig.copy()
    df_mut.loc[8:, "home_score"] = 9
    df_mut.loc[8:, "away_score"] = 0
    df_mut.loc[8:, "shots_home"] = 35.0
    df_mut.loc[8:, "npxg_home"] = 6.5
    _, X_mut = build_feature_matrix(df_mut, use_proxy_xg=False)

    # Todas las filas hasta el índice 8 inclusive (porque el partido 8 se predice ANTES de jugarse)
    pd.testing.assert_frame_equal(X_orig.iloc[:9], X_mut.iloc[:9], check_exact=False, rtol=1e-12, atol=1e-12)


def test_metrics_rps_dnb_and_walk_forward_folds() -> None:
    # RPS perfecto = 0.0
    p_perf = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    y = np.array([0, 1, 2])
    assert rps_score(p_perf, y) < 1e-12

    # RPS penaliza más predecir visitante cuando gana local que predecir empate
    p_draw_err = np.array([[0.0, 1.0, 0.0]])
    p_away_err = np.array([[0.0, 0.0, 1.0]])
    assert rps_score(p_draw_err, np.array([0])) < rps_score(p_away_err, np.array([0]))

    # DNB derivado: P(H)=0.5, P(D)=0.25, P(A)=0.25 -> DNB_H = 0.5 / 0.75 = 2/3
    dnb = derive_dnb_from_1x2(np.array([[0.50, 0.25, 0.25]]))
    assert np.isclose(dnb[0], 2.0 / 3.0, atol=1e-6)

    # Poisson deviance = 0 si y == mu
    assert poisson_deviance(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) < 1e-10

    # Walk-forward folds: ninguna temporada de train puede ser >= test
    seasons = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24"]
    folds = build_season_walk_forward_folds(seasons, ["2021-22", "2022-23", "2023-24"], window_size=2)
    assert len(folds) == 3
    for f in folds:
        assert len(f.train_seasons) == 2
        assert all(ts < f.test_season for ts in f.train_seasons)

    # Evaluación unificada de 5 mercados
    res = evaluate_all_football_markets(
        y_home=np.array([2, 1, 0]),
        y_away=np.array([0, 1, 2]),
        preds={
            "p_1x2": np.array([[0.6, 0.25, 0.15], [0.35, 0.35, 0.30], [0.2, 0.25, 0.55]]),
            "p_btts": np.array([0.4, 0.6, 0.45]),
            "exp_total_goals": np.array([2.5, 2.2, 2.4]),
            "p_over_25": np.array([0.5, 0.4, 0.48]),
            "exp_home_goals": np.array([1.6, 1.1, 0.9]),
            "exp_away_goals": np.array([0.9, 1.1, 1.5]),
        },
    )
    assert set(res.keys()) == {"1x2", "dnb", "btts", "total_goals", "home_goals", "away_goals"}
    assert res["dnb"]["n"] == 2.0  # El empate (1-1) se excluye de DNB


def test_penaltyblog_grid_extraction_returns_valid_probabilities() -> None:
    import penaltyblog as pb
    from src.sports.football.models import _grid_to_single_pred

    m = pb.models.DixonColesGoalModel(
        [2, 1, 0, 3, 1, 2, 0, 1],
        [0, 1, 2, 1, 0, 2, 1, 1],
        ["A", "B", "C", "A", "B", "C", "A", "B"],
        ["B", "C", "A", "C", "A", "B", "C", "A"],
    )
    m.fit()
    pred = _grid_to_single_pred(m.predict("A", "B"))
    assert np.isclose(pred["p_1x2"].sum(), 1.0, atol=1e-6)
    assert 0.0 < pred["p_dnb_h"] < 1.0
    assert 0.0 < pred["p_btts"] < 1.0
    assert 0.0 < pred["p_over_25"] < 1.0
    assert pred["p_home_over_05"] > pred["p_home_over_15"] > pred["p_home_over_25"]
    assert pred["p_away_over_05"] > pred["p_away_over_15"] > pred["p_away_over_25"]


def test_build_feature_matrix_handles_scheduled_events_without_corrupting_history() -> None:
    df = _synthetic_matches()
    fut = df.iloc[[-1]].copy()
    fut["event_id"] = 999
    fut["event_date"] = pd.Timestamp("2023-12-01")
    fut["home_score"] = np.nan
    fut["away_score"] = np.nan
    fut["ht_home_score"] = np.nan
    fut["ht_away_score"] = np.nan
    fut["status"] = "scheduled"
    df["status"] = "finished"

    comb = pd.concat([df, fut], ignore_index=True)
    meta, X = build_feature_matrix(comb, use_proxy_xg=False)
    assert len(meta) == len(comb)
    assert meta.iloc[-1]["status"] == "scheduled"
    assert not np.isnan(X.iloc[-1]["elo_diff"])
    assert not np.isnan(X.iloc[-1]["h_gf_e10"])


def test_features_multiday_scheduled_rest_and_penaltyblog_expectation() -> None:
    import penaltyblog as pb
    from src.sports.football.models import _grid_to_single_pred

    df = _synthetic_matches()
    df["status"] = "finished"
    fut1 = df.iloc[[-1]].copy()
    fut1["event_id"] = 998
    fut1["home_id"] = 1
    fut1["away_id"] = 2
    fut1["event_date"] = pd.Timestamp("2023-12-01")
    fut1["home_score"] = np.nan
    fut1["away_score"] = np.nan
    fut1["ht_home_score"] = np.nan
    fut1["ht_away_score"] = np.nan
    fut1["status"] = "scheduled"

    fut2 = fut1.copy()
    fut2["event_id"] = 999
    fut2["event_date"] = pd.Timestamp("2023-12-04")

    comb = pd.concat([df, fut1, fut2], ignore_index=True)
    meta, X = build_feature_matrix(comb, use_proxy_xg=False)
    assert meta.iloc[-1]["event_id"] == 999
    assert X.iloc[-1]["rest_h"] == 3.0
    assert X.iloc[-1]["rest_a"] == 3.0

    # Expectativa directa desde márgenes exactos de la grilla (sin sesgo de truncamiento)
    m = pb.models.DixonColesGoalModel(
        [2, 1, 0, 3, 1, 2, 0, 1],
        [0, 1, 2, 1, 0, 2, 1, 1],
        ["A", "B", "C", "A", "B", "C", "A", "B"],
        ["B", "C", "A", "C", "A", "B", "C", "A"],
    )
    m.fit()
    pred = _grid_to_single_pred(m.predict("A", "B"))
    assert np.isclose(pred["exp_total_goals"], pred["exp_home_goals"] + pred["exp_away_goals"], atol=1e-4)


def test_load_football_matches_filters_only_football_sport(tmp_path) -> None:
    """Verifica que load_football_matches excluye eventos de otros deportes (p. ej. NBA)."""
    from datetime import date

    from sqlalchemy.orm import Session

    from src.core.db import Base, Event, League, Participant, Sport, build_engine
    from src.sports.football.features import load_football_matches

    db_url = f"sqlite:///{tmp_path / 'multi_sport.db'}"
    eng = build_engine(db_url)
    Base.metadata.create_all(eng)

    with Session(eng) as session:
        sp_fb = Sport(code="football", name="Football")
        sp_nba = Sport(code="nba", name="NBA")
        session.add_all([sp_fb, sp_nba])
        session.flush()

        lg_pl = League(sport_id=sp_fb.id, code="E0", name="Premier League", country="England")
        lg_nba = League(sport_id=sp_nba.id, code="NBA", name="NBA", country="USA")
        session.add_all([lg_pl, lg_nba])
        session.flush()

        ars = Participant(sport_id=sp_fb.id, canonical_name="Arsenal")
        che = Participant(sport_id=sp_fb.id, canonical_name="Chelsea")
        lal = Participant(sport_id=sp_nba.id, canonical_name="Los Angeles Lakers")
        bos = Participant(sport_id=sp_nba.id, canonical_name="Boston Celtics")
        session.add_all([ars, che, lal, bos])
        session.flush()

        session.add_all(
            [
                Event(
                    sport_id=sp_fb.id,
                    league_id=lg_pl.id,
                    season="2026-27",
                    event_date=date(2026, 12, 5),
                    home_id=ars.id,
                    away_id=che.id,
                    status="finished",
                    home_score=2,
                    away_score=1,
                ),
                Event(
                    sport_id=sp_fb.id,
                    league_id=lg_pl.id,
                    season="2026-27",
                    event_date=date(2026, 12, 8),
                    home_id=che.id,
                    away_id=ars.id,
                    status="scheduled",
                ),
                Event(
                    sport_id=sp_nba.id,
                    league_id=lg_nba.id,
                    season="2026-27",
                    event_date=date(2026, 12, 5),
                    home_id=lal.id,
                    away_id=bos.id,
                    status="finished",
                    home_score=115,
                    away_score=108,
                ),
                Event(
                    sport_id=sp_nba.id,
                    league_id=lg_nba.id,
                    season="2026-27",
                    event_date=date(2026, 12, 8),
                    home_id=bos.id,
                    away_id=lal.id,
                    status="scheduled",
                ),
            ]
        )
        session.commit()

    df_fin = load_football_matches(engine=eng, include_scheduled=False)
    df_all = load_football_matches(engine=eng, include_scheduled=True)

    assert len(df_fin) == 1
    assert set(df_fin["league"].unique()) == {"Premier League"}
    assert len(df_all) == 2
    assert set(df_all["league"].unique()) == {"Premier League"}
    eng.dispose()


def test_build_feature_matrix_clears_zombie_history_for_returning_promoted_club() -> None:
    """Un equipo que regresa tras ausentarse >=1 temporada (>270d) no debe arrastrar EWMA viejos."""
    rows = [
        # Temporada 2022-23: equipo 10 anota 5 goles en su única aparición antigua
        {
            "event_id": 1, "league_id": 1, "league": "Premier League", "season": "2022-23",
            "event_date": pd.Timestamp("2023-04-01"), "status": "finished",
            "home_id": 10, "away_id": 20, "home_team": "OldClub", "away_team": "StayA",
            "home_score": 5.0, "away_score": 0.0, "ht_home_score": 3.0, "ht_away_score": 0.0,
            "elo_home": 1480.0, "elo_away": 1500.0,
            "shots_home": 18.0, "shots_away": 6.0, "sot_home": 9.0, "sot_away": 2.0,
            "corners_home": 8.0, "corners_away": 3.0, "fouls_home": 9.0, "fouls_away": 11.0,
            "yellow_home": 1.0, "yellow_away": 2.0, "red_home": 0.0, "red_away": 0.0,
            "xg_home": np.nan, "xg_away": np.nan, "npxg_home": np.nan, "npxg_away": np.nan,
            "ppda_home": np.nan, "ppda_away": np.nan, "deep_home": np.nan, "deep_away": np.nan,
            "xpts_home": np.nan, "xpts_away": np.nan,
        },
        # Temporada 2023-24: equipo 10 ausente; juegan 20 vs 30
        {
            "event_id": 2, "league_id": 1, "league": "Premier League", "season": "2023-24",
            "event_date": pd.Timestamp("2024-03-01"), "status": "finished",
            "home_id": 20, "away_id": 30, "home_team": "StayA", "away_team": "StayB",
            "home_score": 1.0, "away_score": 1.0, "ht_home_score": 0.0, "ht_away_score": 1.0,
            "elo_home": 1500.0, "elo_away": 1500.0,
            "shots_home": 11.0, "shots_away": 10.0, "sot_home": 4.0, "sot_away": 4.0,
            "corners_home": 5.0, "corners_away": 5.0, "fouls_home": 10.0, "fouls_away": 10.0,
            "yellow_home": 2.0, "yellow_away": 2.0, "red_home": 0.0, "red_away": 0.0,
            "xg_home": np.nan, "xg_away": np.nan, "npxg_home": np.nan, "npxg_away": np.nan,
            "ppda_home": np.nan, "ppda_away": np.nan, "deep_home": np.nan, "deep_away": np.nan,
            "xpts_home": np.nan, "xpts_away": np.nan,
        },
        # Temporada 2024-25: equipo 10 regresa tras >500 días; su historial previo debe estar limpio
        {
            "event_id": 3, "league_id": 1, "league": "Premier League", "season": "2024-25",
            "event_date": pd.Timestamp("2024-08-20"), "status": "finished",
            "home_id": 10, "away_id": 20, "home_team": "OldClub", "away_team": "StayA",
            "home_score": 0.0, "away_score": 2.0, "ht_home_score": 0.0, "ht_away_score": 1.0,
            "elo_home": 1410.0, "elo_away": 1505.0,
            "shots_home": 7.0, "shots_away": 14.0, "sot_home": 2.0, "sot_away": 6.0,
            "corners_home": 3.0, "corners_away": 6.0, "fouls_home": 12.0, "fouls_away": 9.0,
            "yellow_home": 2.0, "yellow_away": 1.0, "red_home": 0.0, "red_away": 0.0,
            "xg_home": np.nan, "xg_away": np.nan, "npxg_home": np.nan, "npxg_away": np.nan,
            "ppda_home": np.nan, "ppda_away": np.nan, "deep_home": np.nan, "deep_away": np.nan,
            "xpts_home": np.nan, "xpts_away": np.nan,
        },
        # Segundo partido de 2024-25: ahora sí debe reflejar SOLO el 0-2 reciente (NO el 5-0 de 2022-23)
        {
            "event_id": 4, "league_id": 1, "league": "Premier League", "season": "2024-25",
            "event_date": pd.Timestamp("2024-08-27"), "status": "scheduled",
            "home_id": 10, "away_id": 30, "home_team": "OldClub", "away_team": "StayB",
            "home_score": np.nan, "away_score": np.nan, "ht_home_score": np.nan, "ht_away_score": np.nan,
            "elo_home": 1400.0, "elo_away": 1500.0,
            "shots_home": np.nan, "shots_away": np.nan, "sot_home": np.nan, "sot_away": np.nan,
            "corners_home": np.nan, "corners_away": np.nan, "fouls_home": np.nan, "fouls_away": np.nan,
            "yellow_home": np.nan, "yellow_away": np.nan, "red_home": np.nan, "red_away": np.nan,
            "xg_home": np.nan, "xg_away": np.nan, "npxg_home": np.nan, "npxg_away": np.nan,
            "ppda_home": np.nan, "ppda_away": np.nan, "deep_home": np.nan, "deep_away": np.nan,
            "xpts_home": np.nan, "xpts_away": np.nan,
        },
    ]
    df = pd.DataFrame(rows)
    df["h2_home_score"] = df["home_score"] - df["ht_home_score"]
    df["h2_away_score"] = df["away_score"] - df["ht_away_score"]
    df["total_goals"] = df["home_score"] + df["away_score"]
    df["goal_diff"] = df["home_score"] - df["away_score"]
    df["over_15"] = np.where(df["total_goals"].notna(), (df["total_goals"] > 1.5).astype(float), np.nan)
    df["over_25"] = np.where(df["total_goals"].notna(), (df["total_goals"] > 2.5).astype(float), np.nan)
    df["over_35"] = np.where(df["total_goals"].notna(), (df["total_goals"] > 3.5).astype(float), np.nan)
    df["btts"] = np.where(df["total_goals"].notna(), ((df["home_score"] > 0) & (df["away_score"] > 0)).astype(float), np.nan)
    df["result_1x2"] = np.where(df["home_score"].isna(), np.nan, np.where(df["home_score"] > df["away_score"], 0.0, np.where(df["home_score"] == df["away_score"], 1.0, 2.0)))
    df["has_real_xg"] = 0

    _, X = build_feature_matrix(df, use_proxy_xg=False)
    # En su regreso (fila 2), no tiene EWMA viejo del 5-0 de 2022-23
    assert np.isnan(X.iloc[2]["h_gf_e10"])
    # En la jornada 2 de 2024-25 (fila 3), su EWMA refleja solo el 0-2 reciente (0.0 goles a favor)
    assert X.iloc[3]["h_gf_e10"] == 0.0
    assert X.iloc[3]["h_ga_e10"] == 2.0


def test_btts_platt_calibration_and_ensemble_weights() -> None:
    """Verifica que la calibración Platt de Dixon-Coles BTTS corrija el sesgo negativo y la sobreconfianza."""
    from src.sports.football.predict import (
        PRODUCTION_ENSEMBLE_WEIGHTS,
        STAT_DC_BTTS_PLATT,
        _combine_with_weights,
        calibrate_btts_platt,
    )

    btts_w = PRODUCTION_ENSEMBLE_WEIGHTS["btts"]
    assert abs(sum(btts_w.values()) - 1.0) < 1e-9
    assert "stat_dixon_coles_cal" in btts_w
    assert "stat_dixon_coles" not in btts_w

    raw_p = np.array([0.10, 0.35, 0.50, 0.65, 0.90])
    cal_p = calibrate_btts_platt(raw_p, STAT_DC_BTTS_PLATT)
    # Monotonía estricta y rango válido
    assert np.all(np.diff(cal_p) > 0)
    assert np.all((cal_p > 0.0) & (cal_p < 1.0))
    # Intercepto positivo corrige el sesgo hacia "No" en el centro (0.50 -> >0.53)
    assert cal_p[2] > 0.53
    # Slope < 1 reduce extremos sobreconfiados (0.10 sube, 0.90 baja)
    assert cal_p[0] > raw_p[0]
    assert cal_p[-1] < raw_p[-1]

    # Logit pooling produce salidas coherentes en (0, 1)
    members = {k: {"p_btts": np.array([0.52, 0.60])} for k in btts_w}
    pooled = _combine_with_weights(members, btts_w, "p_btts", logit_pool=True)
    assert np.allclose(pooled, np.array([0.52, 0.60]), atol=1e-6)

