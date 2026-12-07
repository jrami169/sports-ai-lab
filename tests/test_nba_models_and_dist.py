"""Pruebas unitarias y de integración para distribución bivariada, modelos y predictor NBA (Hito 2.3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, event as sa_event, select
from sqlalchemy.orm import sessionmaker

from src.core.db.models import Base, Event, EventStat, League, Participant, Prediction, Sport
from src.core.evals.points_dist import (
    BivariatePointsDist,
    evaluate_all_nba_markets,
    fit_residual_covariance,
    gaussian_crps,
    gaussian_nll,
)
from src.sports.nba.models import (
    NBA_TUNED_PARAMS,
    blend_nba_market_predictions,
    blend_nba_predictions,
    optimize_nba_ensemble_weights,
    reconcile_nba_point_predictions,
)
from src.sports.nba.predict import predict_upcoming_nba_matches


def _make_memory_session():
    engine = create_engine("sqlite:///:memory:", future=True)

    @sa_event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _rec):
        dbapi_conn.execute("PRAGMA foreign_keys=ON;")

    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    return SessionLocal()


def test_bivariate_points_dist_probabilities_push_and_sgp_correlation():
    dist = BivariatePointsDist(
        mu_home=116.0,
        mu_away=110.0,
        sigma_home=11.5,
        sigma_away=11.5,
        rho=0.25,
    )
    assert abs(dist.mu_margin - 6.0) < 1e-9
    assert abs(dist.mu_total - 226.0) < 1e-9
    assert dist.sigma_margin < dist.sigma_total

    # 1. Winner
    p_h, p_a = dist.prob_winner()
    assert 0.5 < p_h < 1.0
    assert abs((p_h + p_a) - 1.0) < 1e-9

    # 2. Spread: -6.0 entero vs -5.5 / -6.5 medio punto
    sp_int = dist.prob_spread(-6.0, side="home")
    assert sp_int["p_push"] > 0.0
    assert abs((sp_int["p_home_cover"] + sp_int["p_push"] + sp_int["p_away_cover"]) - 1.0) < 1e-9

    sp_half = dist.prob_spread(-5.5, side="home")
    assert sp_half["p_push"] == 0.0
    assert sp_half["p_home_cover"] > sp_int["p_home_cover"]

    # 3. Totales y puntos por equipo
    tot_int = dist.prob_total(226.0)
    assert tot_int["p_push"] > 0.0
    assert abs((tot_int["p_over"] + tot_int["p_under"] + tot_int["p_push"]) - 1.0) < 1e-9

    tot_half = dist.prob_total(226.5)
    assert tot_half["p_push"] == 0.0
    assert tot_half["p_over"] < 0.5 < tot_half["p_under"]

    hp = dist.prob_team_points(116.5, team="home")
    ap = dist.prob_team_points(110.0, team="away")
    assert 0.45 < hp["p_over"] < 0.52
    assert ap["p_push"] > 0.0

    # 4. SGP correlacionado: Home Win + Home Over están positivamente correlacionados (H-A y H)
    sgp_pos = dist.evaluate_sgp(
        [
            {"market": "winner", "side": "home"},
            {"market": "home_points", "side": "over", "line": 115.5},
        ],
        n_samples=60_000,
        seed=123,
    )
    assert sgp_pos["correlation_lift"] > 1.05
    assert sgp_pos["p_joint_win"] > sgp_pos["p_joint_naive"]

    # Home Win + Away Over tienen correlación negativa cuando H-A crece vs A crece
    sgp_neg = dist.evaluate_sgp(
        [
            {"market": "winner", "side": "home"},
            {"market": "away_points", "side": "over", "line": 115.5},
        ],
        n_samples=60_000,
        seed=123,
    )
    assert sgp_neg["correlation_lift"] < 0.95

    # Serialización roundtrip
    d_rt = BivariatePointsDist.from_dict(dist.to_dict())
    assert abs(d_rt.mu_home - dist.mu_home) < 1e-4
    assert abs(d_rt.rho - dist.rho) < 1e-4

    # CRPS, NLL y covarianza residual
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 11.5, size=(400, 2))
    mu_h = np.full(400, 114.0)
    mu_a = np.full(400, 109.0)
    cov = fit_residual_covariance(mu_h + noise[:, 0], mu_h, mu_a + noise[:, 1], mu_a)
    assert 9.0 < cov["sigma_home"] < 14.0
    assert gaussian_crps(mu_h, cov["sigma_home"], mu_h + noise[:, 0]) > 0.0
    assert gaussian_nll(mu_h, cov["sigma_home"], mu_h + noise[:, 0]) > 0.0

    all_m = evaluate_all_nba_markets(
        mu_h + noise[:, 0],
        mu_a + noise[:, 1],
        mu_h,
        mu_a,
        sigma_home=cov["sigma_home"],
        sigma_away=cov["sigma_away"],
        rho=cov["rho"],
    )
    assert set(["winner", "spread", "total_points", "home_points", "away_points", "team_points"]).issubset(
        all_m.keys()
    )


def test_nba_models_ensemble_reconciliation_and_predict_sealing():
    # 1. Reconciliación algebraica exacta
    mh = np.array([115.0, 108.0])
    ma = np.array([107.0, 112.0])
    mm = np.array([10.0, -6.0])
    mt = np.array([220.0, 224.0])
    rh, ra, rm, rt = reconcile_nba_point_predictions(mh, ma, mm, mt)
    assert np.allclose(rh - ra, rm)
    assert np.allclose(rh + ra, rt)

    # 2. Simplex optimization y blend
    rng = np.random.default_rng(11)
    n = 120
    true_h = 112.0 + rng.normal(0, 10, n)
    true_a = 109.0 + rng.normal(0, 10, n)
    y_dict = {
        "home_win": (true_h > true_a).astype(np.int64),
        "point_margin": true_h - true_a,
        "total_points": true_h + true_a,
        "home_points": true_h,
        "away_points": true_a,
    }
    preds_m = {
        "good": {
            "p_home_win": np.clip(0.5 + 0.03 * (true_h - true_a) + rng.normal(0, 0.05, n), 0.05, 0.95),
            "mu_margin": (true_h - true_a) * 0.6 + rng.normal(0, 3, n),
            "mu_total": (true_h + true_a) * 0.5 + 110.5,
            "mu_home": true_h * 0.5 + 56.0,
            "mu_away": true_a * 0.5 + 54.5,
        },
        "noisy": {
            "p_home_win": np.full(n, 0.5),
            "mu_margin": rng.normal(0, 15, n),
            "mu_total": rng.normal(221, 15, n),
            "mu_home": rng.normal(112, 10, n),
            "mu_away": rng.normal(109, 10, n),
        },
    }
    opt = optimize_nba_ensemble_weights(y_dict, preds_m, sigma_margin=13.5)
    assert abs(sum(opt["weights"].values()) - 1.0) < 1e-4
    assert opt["weights"]["good"] > opt["weights"]["noisy"]
    blended = blend_nba_predictions(preds_m, weights=opt["weights"], alpha_win_blend=opt["alpha_win_blend"])
    assert np.allclose(blended["mu_home"] - blended["mu_away"], blended["mu_margin"])

    # 2b. Verificar pesos por mercado (Optuna v2) y reconciliación coherente
    assert set(NBA_TUNED_PARAMS.keys()) == {"linear", "lightgbm", "xgboost", "catboost"}
    w_by_mkt = {
        "winner": {"good": 0.8, "noisy": 0.2},
        "spread": {"good": 0.9, "noisy": 0.1},
        "total_points": {"good": 0.7, "noisy": 0.3},
        "home_points": {"good": 0.85, "noisy": 0.15},
        "away_points": {"good": 0.75, "noisy": 0.25},
    }
    mkt_blended = blend_nba_market_predictions(
        preds_m, weights_by_market=w_by_mkt, margin_weight=0.313, total_weight=0.997, alpha_win_blend=0.5
    )
    assert np.allclose(mkt_blended["mu_home"] - mkt_blended["mu_away"], mkt_blended["mu_margin"])
    assert np.allclose(mkt_blended["mu_home"] + mkt_blended["mu_away"], mkt_blended["mu_total"])

    # 3. Integración end-to-end de predict_upcoming_nba_matches en SQLite en memoria
    session = _make_memory_session()
    sport = Sport(code="nba", name="Basketball")
    session.add(sport)
    session.flush()

    league = League(sport_id=sport.id, code="USA-NBA", name="NBA", country="USA")
    session.add(league)
    session.flush()

    teams = [
        Participant(sport_id=sport.id, canonical_name="Boston Celtics", country="USA"),
        Participant(sport_id=sport.id, canonical_name="New York Knicks", country="USA"),
        Participant(sport_id=sport.id, canonical_name="Miami Heat", country="USA"),
        Participant(sport_id=sport.id, canonical_name="Cleveland Cavaliers", country="USA"),
    ]
    session.add_all(teams)
    session.flush()

    now_utc = datetime.now(timezone.utc)
    # 60 partidos finalizados históricos
    pairs = [(0, 1), (2, 3), (1, 2), (3, 0), (0, 2), (1, 3)] * 10
    for idx, (hi, ai) in enumerate(pairs):
        dt = now_utc - timedelta(days=90 - idx)
        hs = float(110 + (idx % 11) + (3 if hi == 0 else 0))
        as_ = float(104 + ((idx * 3) % 9))
        ev = Event(
            sport_id=sport.id,
            league_id=league.id,
            season="2025-26",
            event_date=dt.date(),
            event_datetime_utc=dt,
            home_id=teams[hi].id,
            away_id=teams[ai].id,
            status="finished",
            home_score=hs,
            away_score=as_,
        )
        session.add(ev)
        session.flush()
        home_stats = {
            "elo_pre": (1520.0 + (idx % 5), "elo"),
            "possessions": (99.0, "box"),
            "ortg": (115.0, "box"),
            "drtg": (108.0, "box"),
            "efg_pct": (0.55, "box"),
            "tov_pct": (0.125, "box"),
            "oreb_pct": (0.24, "box"),
            "ftr": (0.25, "box"),
            "fg3_rate": (0.42, "box"),
        }
        away_stats = {
            "elo_pre": (1485.0 - (idx % 4), "elo"),
            "possessions": (99.0, "box"),
            "ortg": (109.0, "box"),
            "drtg": (113.0, "box"),
            "efg_pct": (0.52, "box"),
            "tov_pct": (0.135, "box"),
            "oreb_pct": (0.22, "box"),
            "ftr": (0.23, "box"),
            "fg3_rate": (0.38, "box"),
        }
        for side_lbl, pid, smap in (("home", teams[hi].id, home_stats), ("away", teams[ai].id, away_stats)):
            for m_name, (m_val, cat) in smap.items():
                session.add(
                    EventStat(
                        event_id=ev.id,
                        participant_id=pid,
                        side=side_lbl,
                        category=cat,
                        metric_name=m_name,
                        metric_value=m_val,
                        source="synthetic",
                    )
                )

    # 1 partido scheduled futuro válido y 1 scheduled ya iniciado (debe quedar excluido por pre_kickoff_mask)
    future_dt = now_utc + timedelta(hours=18)
    started_dt = now_utc - timedelta(minutes=30)

    ev_future = Event(
        sport_id=sport.id,
        league_id=league.id,
        season="2026-27",
        event_date=future_dt.date(),
        event_datetime_utc=future_dt,
        home_id=teams[0].id,
        away_id=teams[1].id,
        status="scheduled",
    )
    ev_started = Event(
        sport_id=sport.id,
        league_id=league.id,
        season="2026-27",
        event_date=started_dt.date(),
        event_datetime_utc=started_dt,
        home_id=teams[2].id,
        away_id=teams[3].id,
        status="scheduled",
    )
    session.add_all([ev_future, ev_started])
    session.commit()

    df_sum, run_id = predict_upcoming_nba_matches(session=session, days_ahead=5)
    assert run_id > 0
    assert len(df_sum) == 1
    assert int(df_sum.iloc[0]["event_id"]) == ev_future.id

    preds = session.scalars(select(Prediction).where(Prediction.event_id == ev_future.id)).all()
    markets = {p.market for p in preds}
    assert markets == {"winner", "spread", "total_points", "home_points", "away_points", "points_dist"}

    started_preds = session.scalars(select(Prediction).where(Prediction.event_id == ev_started.id)).all()
    assert started_preds == []

    # Idempotencia: segunda corrida reutiliza el mismo ModelRun y no duplica filas
    df_sum_2, run_id_2 = predict_upcoming_nba_matches(session=session, days_ahead=5)
    assert run_id_2 == run_id
    assert len(df_sum_2) == 1
    preds_after = session.scalars(select(Prediction).where(Prediction.event_id == ev_future.id)).all()
    assert len(preds_after) == 6
