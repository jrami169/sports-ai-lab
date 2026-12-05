"""Pruebas unitarias para la matriz de marcadores calibrada (IPF 7x7) y combinadas SGP dinámicas."""

from __future__ import annotations

import numpy as np
import pytest

from src.core.evals.score_matrix import (
    calibrate_score_matrix_ipf,
    evaluate_sgp_combo,
    matrix_from_predictions_dict,
    suggest_best_value_sgp_pick,
    suggest_dynamic_sgp_combos,
)


def test_ipf_score_matrix_matches_ensemble_marginals():
    """La matriz 7x7 calibrada con IPF debe reproducir 1X2, BTTS y O/U 1.5/2.5/3.5 con alta precisión."""
    mat = calibrate_score_matrix_ipf(
        exp_home=1.65,
        exp_away=1.05,
        p_1x2=(0.52, 0.25, 0.23),
        p_btts=0.53,
        p_over_15=0.76,
        p_over_25=0.52,
        p_over_35=0.29,
    )
    assert mat.shape == (7, 7)
    assert float(mat.sum()) == pytest.approx(1.0, abs=1e-6)

    ii, jj = np.indices(mat.shape)
    tot = ii + jj
    assert float(mat[ii > jj].sum()) == pytest.approx(0.52, abs=0.008)
    assert float(mat[ii == jj].sum()) == pytest.approx(0.25, abs=0.008)
    assert float(mat[ii < jj].sum()) == pytest.approx(0.23, abs=0.008)
    assert float(mat[(ii >= 1) & (jj >= 1)].sum()) == pytest.approx(0.53, abs=0.015)
    assert float(mat[tot > 1.5].sum()) == pytest.approx(0.76, abs=0.015)
    assert float(mat[tot > 2.5].sum()) == pytest.approx(0.52, abs=0.015)
    assert float(mat[tot > 3.5].sum()) == pytest.approx(0.29, abs=0.015)


def test_sgp_correlated_1x_plus_over_15_excludes_00_and_10():
    """Alavés 1X + Over 1.5 debe sumar exactamente {(i,j): i>=j y i+j>=2}, excluyendo 0-0 y 1-0."""
    mat = calibrate_score_matrix_ipf(
        exp_home=1.55,
        exp_away=0.90,
        p_1x2=(0.50, 0.27, 0.23),
        p_btts=0.47,
        p_over_15=0.73,
        p_over_25=0.46,
        p_over_35=0.24,
    )
    res = evaluate_sgp_combo(mat, [("double_chance", "1x"), ("total_goals", "over_15")])
    assert not res["is_contradictory"]
    assert not res["is_redundant"]

    ii, jj = np.indices(mat.shape)
    expected = float(mat[(ii >= jj) & ((ii + jj) >= 2)].sum())
    assert res["joint_prob"] == pytest.approx(expected, abs=1e-5)
    assert res["fair_odds"] == pytest.approx(1.0 / expected, abs=0.005)
    # 0-0 y 1-0 deben aparecer entre los perdedores, nunca en los ganadores
    win_scores = {s["score"] for s in res["top_winning_scores"]}
    lose_scores = {s["score"] for s in res["top_losing_scores"]}
    assert "0-0" not in win_scores and "1-0" not in win_scores
    assert "1-0" in lose_scores or "0-0" in lose_scores


def test_sgp_detects_contradictions_and_redundancies():
    """Detecta combinaciones imposibles (BTTS Sí + Under 1.5) y redundantes (BTTS Sí + Over 1.5)."""
    mat = calibrate_score_matrix_ipf(exp_home=1.5, exp_away=1.2, p_1x2=(0.45, 0.27, 0.28), p_btts=0.55)

    imp = evaluate_sgp_combo(mat, [("btts", "yes"), ("total_goals", "under_15")])
    assert imp["is_contradictory"] is True
    assert imp["joint_prob"] == 0.0
    assert imp["fair_odds"] is None

    red = evaluate_sgp_combo(mat, [("btts", "yes"), ("total_goals", "over_15")])
    assert red["is_contradictory"] is False
    assert red["is_redundant"] is True


def test_dynamic_sgp_suggestions_adapt_to_match_profile():
    """Las sugerencias dinámicas deben variar según si el partido es cerrado o goleador/visitante favorito."""
    # Partido cerrado con local fuerte (pocos goles)
    mat_low = calibrate_score_matrix_ipf(
        exp_home=1.25, exp_away=0.65,
        p_1x2=(0.50, 0.30, 0.20), p_btts=0.36, p_over_15=0.60, p_over_25=0.32, p_over_35=0.14,
    )
    # Partido muy goleador con visitante favorito
    mat_high_away = calibrate_score_matrix_ipf(
        exp_home=1.15, exp_away=2.30,
        p_1x2=(0.18, 0.21, 0.61), p_btts=0.64, p_over_15=0.88, p_over_25=0.71, p_over_35=0.49,
    )
    sug_low = suggest_dynamic_sgp_combos(mat_low, "Getafe", "Valencia", top_k=3)
    sug_high = suggest_dynamic_sgp_combos(mat_high_away, "Schalke", "Bayern", top_k=3)

    assert len(sug_low) >= 2
    assert len(sug_high) >= 2
    legs_low = {tuple(tuple(x) for x in c["legs"]) for c in sug_low}
    legs_high = {tuple(tuple(x) for x in c["legs"]) for c in sug_high}
    assert legs_low != legs_high


def test_matrix_from_predictions_dict_fallback():
    """Construye la matriz IPF al vuelo incluso si SQLite todavía no tiene `score_matrix` sellado."""
    preds = {
        "1x2": {"home": 0.48, "draw": 0.26, "away": 0.26},
        "btts": {"yes": 0.54, "no": 0.46},
        "total_goals": {"expected": 2.75, "over_15": 0.77, "over_25": 0.53, "over_35": 0.30},
        "home_goals": {"expected": 1.60},
        "away_goals": {"expected": 1.15},
    }
    mat = matrix_from_predictions_dict(preds)
    assert mat is not None and mat.shape == (7, 7)
    assert float(mat.sum()) == pytest.approx(1.0, abs=1e-6)


def test_suggest_best_value_sgp_pick_optimizes_prob_and_value():
    """Encuentra una combinada de 2 legs por partido con alta prob. exacta y ventaja real sobre mercado s/vig."""
    mat = calibrate_score_matrix_ipf(
        exp_home=1.75,
        exp_away=0.95,
        p_1x2=(0.58, 0.24, 0.18),
        p_btts=0.50,
        p_over_15=0.78,
        p_over_25=0.52,
        p_over_35=0.28,
    )
    # Mercado sin vig subestima al local y los goles totales respecto al modelo
    value_tables = {
        "1x2": {
            "rows": [
                {"odds_key": "odds_1x2_home", "model_prob": 0.58, "market_fair_prob": 0.48, "edge": 0.10},
                {"odds_key": "odds_1x2_draw", "model_prob": 0.24, "market_fair_prob": 0.26, "edge": -0.02},
                {"odds_key": "odds_1x2_away", "model_prob": 0.18, "market_fair_prob": 0.26, "edge": -0.08},
            ]
        },
        "btts": {
            "rows": [
                {"odds_key": "odds_btts_yes", "model_prob": 0.50, "market_fair_prob": 0.50, "edge": 0.0},
                {"odds_key": "odds_btts_no", "model_prob": 0.50, "market_fair_prob": 0.50, "edge": 0.0},
            ]
        },
        "total_goals": {
            "rows": [
                {"odds_key": "odds_total_over_15", "model_prob": 0.78, "market_fair_prob": 0.72, "edge": 0.06},
                {"odds_key": "odds_total_under_15", "model_prob": 0.22, "market_fair_prob": 0.28, "edge": -0.06},
                {"odds_key": "odds_total_over_25", "model_prob": 0.52, "market_fair_prob": 0.48, "edge": 0.04},
                {"odds_key": "odds_total_under_25", "model_prob": 0.48, "market_fair_prob": 0.52, "edge": -0.04},
                {"odds_key": "odds_total_over_35", "model_prob": 0.28, "market_fair_prob": 0.26, "edge": 0.02},
                {"odds_key": "odds_total_under_35", "model_prob": 0.72, "market_fair_prob": 0.74, "edge": -0.02},
            ]
        },
    }

    sgp = suggest_best_value_sgp_pick(
        mat, value_tables, "Arsenal", "Everton", expected_goals={"home": 1.75, "away": 0.95}
    )
    assert sgp is not None
    assert len(sgp["legs"]) == 2
    assert 0.54 <= sgp["joint_prob"] <= 0.78
    assert sgp["edge"] >= 0.05
    assert sgp["fair_ev"] >= 0.09
    assert 1.0 <= sgp["stake_kelly"] <= 3.0
    assert sgp["min_value_odds"] > sgp["fair_odds"]
    ev_exact = evaluate_sgp_combo(mat, [(l[0], l[1]) for l in sgp["legs"]])
    assert not ev_exact["is_contradictory"]
    assert not ev_exact["is_redundant"]
    assert sgp["joint_prob"] == pytest.approx(ev_exact["joint_prob"], abs=1e-3)


def test_suggest_best_value_sgp_pick_returns_none_when_no_market_edge():
    """Si el mercado sin vig coincide con el modelo en todos los mercados, debe devolver None sin inventar valor."""
    mat = calibrate_score_matrix_ipf(
        exp_home=1.45,
        exp_away=1.15,
        p_1x2=(0.45, 0.27, 0.28),
        p_btts=0.52,
        p_over_15=0.75,
        p_over_25=0.49,
        p_over_35=0.25,
    )
    value_tables = {
        "1x2": {
            "rows": [
                {"odds_key": "odds_1x2_home", "model_prob": 0.45, "market_fair_prob": 0.45, "edge": 0.0},
                {"odds_key": "odds_1x2_draw", "model_prob": 0.27, "market_fair_prob": 0.27, "edge": 0.0},
                {"odds_key": "odds_1x2_away", "model_prob": 0.28, "market_fair_prob": 0.28, "edge": 0.0},
            ]
        },
        "btts": {
            "rows": [
                {"odds_key": "odds_btts_yes", "model_prob": 0.52, "market_fair_prob": 0.52, "edge": 0.0},
                {"odds_key": "odds_btts_no", "model_prob": 0.48, "market_fair_prob": 0.48, "edge": 0.0},
            ]
        },
        "total_goals": {
            "rows": [
                {"odds_key": "odds_total_over_15", "model_prob": 0.75, "market_fair_prob": 0.75, "edge": 0.0},
                {"odds_key": "odds_total_under_15", "model_prob": 0.25, "market_fair_prob": 0.25, "edge": 0.0},
                {"odds_key": "odds_total_over_25", "model_prob": 0.49, "market_fair_prob": 0.49, "edge": 0.0},
                {"odds_key": "odds_total_under_25", "model_prob": 0.51, "market_fair_prob": 0.51, "edge": 0.0},
                {"odds_key": "odds_total_over_35", "model_prob": 0.25, "market_fair_prob": 0.25, "edge": 0.0},
                {"odds_key": "odds_total_under_35", "model_prob": 0.75, "market_fair_prob": 0.75, "edge": 0.0},
            ]
        },
    }
    assert suggest_best_value_sgp_pick(mat, value_tables, "Team A", "Team B") is None
