"""Motor matemático de matriz de marcadores calibrada (IPF 7x7) y combinadas dinámicas (Escalón A).

Permite calcular probabilidades conjuntas EXACTAS para cualquier combinación de mercados dentro
del mismo partido (Same-Game Parlay / Bet Builder), respetando la correlación real entre goles
y resultado (ej. 1X + Over 1.5 excluye 0-0 y 1-0) sin recurrir jamás a supuestos falsos de
independencia ni a estimaciones de un LLM.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import poisson as sp_poisson

DEFAULT_MAX_GOALS = 6


def calibrate_score_matrix_ipf(
    *,
    exp_home: float,
    exp_away: float,
    p_1x2: tuple[float, float, float] | Sequence[float] | None = None,
    p_btts: float | None = None,
    p_over_15: float | None = None,
    p_over_25: float | None = None,
    p_over_35: float | None = None,
    max_goals: int = DEFAULT_MAX_GOALS,
    base_grid: np.ndarray | None = None,
    max_iter: int = 80,
    tol: float = 1e-6,
) -> np.ndarray:
    """Construye una matriz `(max_goals+1, max_goals+1)` reconciliada vía IPF al Ensemble Híbrido.

    Proyecta iterativamente la distribución base (Bivariate Poisson/Dixon-Coles o Poisson bivariada)
    sobre las restricciones marginales coherentes del Ensemble:
    1. Bandas disjuntas de goles totales: `<=1`, `==2`, `==3`, `>=4` (desde O1.5, O2.5, O3.5)
    2. `BTTS`: sí (`i>=1 & j>=1`) vs no (`i==0 | j==0`)
    3. `1X2`: local (`i>j`), empate (`i==j`), visita (`i<j`)
    """
    n = max_goals + 1
    ks = np.arange(n, dtype=float)

    if base_grid is not None:
        raw = np.asarray(base_grid, dtype=float)
        mat = np.zeros((n, n), dtype=float)
        rm = min(n, raw.shape[0])
        cm = min(n, raw.shape[1])
        mat[:rm, :cm] = np.maximum(raw[:rm, :cm], 0.0)
        # Absorber cola >= max_goals si existía en la grilla original
        if raw.shape[0] > n:
            mat[n - 1, :cm] += np.maximum(raw[n:, :cm], 0.0).sum(axis=0)
        if raw.shape[1] > n:
            mat[:rm, n - 1] += np.maximum(raw[:rm, n:], 0.0).sum(axis=1)
        if raw.shape[0] > n and raw.shape[1] > n:
            mat[n - 1, n - 1] += float(np.maximum(raw[n:, n:], 0.0).sum())
    else:
        lam_h = float(np.clip(exp_home, 0.15, 4.8))
        lam_a = float(np.clip(exp_away, 0.15, 4.5))
        ph = sp_poisson.pmf(ks, lam_h)
        pa = sp_poisson.pmf(ks, lam_a)
        ph[-1] = max(ph[-1], 1.0 - float(ph[:-1].sum()))
        pa[-1] = max(pa[-1], 1.0 - float(pa[:-1].sum()))
        mat = np.outer(ph, pa)

    mat = np.maximum(mat, 1e-12)
    mat /= float(mat.sum())

    ii, jj = np.indices((n, n))
    tot = ii + jj

    mask_home = ii > jj
    mask_draw = ii == jj
    mask_away = ii < jj
    mask_btts_yes = (ii >= 1) & (jj >= 1)
    mask_btts_no = ~mask_btts_yes

    # Normalizar objetivos 1X2 si vienen informados
    t_1x2: tuple[float, float, float] | None = None
    if p_1x2 is not None and len(p_1x2) == 3:
        h, d, a = (max(float(x), 1e-4) for x in p_1x2)
        s = h + d + a
        t_1x2 = (h / s, d / s, a / s)

    t_btts: float | None = None
    if p_btts is not None:
        t_btts = float(np.clip(p_btts, 0.01, 0.99))

    # Bandas disjuntas de goles totales
    total_bands: list[tuple[np.ndarray, float]] = []
    if p_over_15 is not None and p_over_25 is not None and p_over_35 is not None:
        o15 = float(np.clip(p_over_15, 0.02, 0.99))
        o25 = float(np.clip(min(p_over_25, o15 - 1e-4), 0.01, 0.98))
        o35 = float(np.clip(min(p_over_35, o25 - 1e-4), 0.005, 0.97))
        b_vals = [max(1.0 - o15, 1e-4), max(o15 - o25, 1e-4), max(o25 - o35, 1e-4), max(o35, 1e-4)]
        b_sum = sum(b_vals)
        b_vals = [v / b_sum for v in b_vals]
        total_bands = [
            (tot <= 1, b_vals[0]),
            (tot == 2, b_vals[1]),
            (tot == 3, b_vals[2]),
            (tot >= 4, b_vals[3]),
        ]
    elif p_over_25 is not None:
        o25 = float(np.clip(p_over_25, 0.01, 0.99))
        total_bands = [(tot <= 2, 1.0 - o25), (tot >= 3, o25)]

    def _project_partition(m: np.ndarray, pairs: list[tuple[np.ndarray, float]]) -> None:
        for mask, target in pairs:
            cur = float(m[mask].sum())
            if cur > 1e-12 and target > 0.0:
                m[mask] *= target / cur

    for _ in range(max_iter):
        prev = mat.copy()
        if total_bands:
            _project_partition(mat, total_bands)
        if t_btts is not None:
            _project_partition(mat, [(mask_btts_yes, t_btts), (mask_btts_no, 1.0 - t_btts)])
        if t_1x2 is not None:
            _project_partition(
                mat,
                [(mask_home, t_1x2[0]), (mask_draw, t_1x2[1]), (mask_away, t_1x2[2])],
            )
        mat /= float(mat.sum())
        if float(np.max(np.abs(mat - prev))) < tol:
            break

    return mat


def _condition_mask(n: int, market: str, selection: str) -> np.ndarray:
    """Devuelve la máscara booleana `(n, n)` de los marcadores `(i, j)` que ganan la selección."""
    ii, jj = np.indices((n, n))
    tot = ii + jj

    if market == "1x2":
        if selection == "home":
            return ii > jj
        if selection == "draw":
            return ii == jj
        if selection == "away":
            return ii < jj
    elif market == "double_chance":
        if selection == "1x":
            return ii >= jj
        if selection == "2x":
            return jj >= ii
        if selection == "12":
            return ii != jj
    elif market == "btts":
        if selection == "yes":
            return (ii >= 1) & (jj >= 1)
        if selection == "no":
            return (ii == 0) | (jj == 0)
    elif market in ("total_goals", "home_goals", "away_goals"):
        arr = tot if market == "total_goals" else (ii if market == "home_goals" else jj)
        direction, _, suf = selection.partition("_")
        line_map = {"05": 0.5, "15": 1.5, "25": 2.5, "35": 3.5, "45": 4.5}
        line = line_map.get(suf)
        if line is not None:
            if direction == "over":
                return arr > line
            if direction == "under":
                return arr < line

    raise ValueError(f"Selección SGP no soportada: {market}:{selection}")


def top_scores_from_matrix(
    matrix: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Extrae los `top_k` marcadores `(i-j)` más probables dentro de `mask` (o en toda la matriz)."""
    mat = np.asarray(matrix, dtype=float)
    n = mat.shape[0]
    items: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(n):
            if mask is not None and not bool(mask[i, j]):
                continue
            p = float(mat[i, j])
            if p > 1e-6:
                items.append((p, i, j))
    items.sort(key=lambda x: -x[0])
    return [{"score": f"{i}-{j}", "home": i, "away": j, "prob": round(p, 4)} for p, i, j in items[:top_k]]


def evaluate_sgp_combo(
    matrix: np.ndarray,
    legs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Evalúa dinámicamente cualquier combinación de legs dentro del MISMO partido.

    Retorna probabilidad conjunta exacta (correlacionada), probabilidad ingenua independiente,
    cuota justa sin vig, detección de contradicciones/redundancias y marcadores clave.
    """
    mat = np.asarray(matrix, dtype=float)
    n = mat.shape[0]
    if not legs:
        return {
            "legs": [],
            "joint_prob": 0.0,
            "naive_indep_prob": 0.0,
            "correlation_ratio": None,
            "fair_odds": None,
            "is_contradictory": True,
            "is_redundant": False,
            "top_winning_scores": [],
            "top_losing_scores": [],
        }

    comb_mask = np.ones((n, n), dtype=bool)
    leg_probs: list[float] = []
    leg_masks: list[np.ndarray] = []
    for market, selection in legs:
        m = _condition_mask(n, market, selection)
        leg_masks.append(m)
        leg_probs.append(float(mat[m].sum()))
        comb_mask &= m

    joint_prob = float(mat[comb_mask].sum())
    naive_prob = float(np.prod(leg_probs)) if leg_probs else 0.0
    is_contradictory = (not bool(comb_mask.any())) or joint_prob < 1e-4

    # Detectar redundancia: si una combinación de >=2 legs tiene la misma máscara que alguna leg individual
    is_redundant = False
    if len(leg_masks) >= 2 and not is_contradictory:
        for lm in leg_masks:
            if np.array_equal(comb_mask, lm):
                is_redundant = True
                break

    fair_odds = round(1.0 / joint_prob, 3) if not is_contradictory else None
    corr_ratio = round(joint_prob / naive_prob, 4) if (not is_contradictory and naive_prob > 1e-6) else None

    return {
        "legs": [{"market": mk, "selection": sel, "prob": round(lp, 4)} for (mk, sel), lp in zip(legs, leg_probs)],
        "joint_prob": round(joint_prob, 5),
        "naive_indep_prob": round(naive_prob, 5),
        "correlation_ratio": corr_ratio,
        "fair_odds": fair_odds,
        "is_contradictory": is_contradictory,
        "is_redundant": is_redundant,
        "top_winning_scores": top_scores_from_matrix(mat, mask=comb_mask, top_k=4),
        "top_losing_scores": top_scores_from_matrix(mat, mask=~comb_mask, top_k=3),
    }


def _leg_label(market: str, selection: str, home_name: str, away_name: str) -> str:
    if market == "1x2":
        return {"home": f"Gana {home_name}", "draw": "Empate", "away": f"Gana {away_name}"}[selection]
    if market == "double_chance":
        return {"1x": f"{home_name} o Empate (1X)", "2x": f"{away_name} o Empate (X2)", "12": f"Sin Empate 12"}[selection]
    if market == "btts":
        return "Ambos Anotan: Sí" if selection == "yes" else "Ambos Anotan: No"
    if market == "total_goals":
        d, _, s = selection.partition("_")
        lbl = f"{s[0]}.{s[1]}"
        return f"Más de {lbl} goles" if d == "over" else f"Menos de {lbl} goles"
    if market == "home_goals":
        d, _, s = selection.partition("_")
        lbl = f"{s[0]}.{s[1]}"
        return f"{home_name} +{lbl} goles" if d == "over" else f"{home_name} -{lbl} goles"
    if market == "away_goals":
        d, _, s = selection.partition("_")
        lbl = f"{s[0]}.{s[1]}"
        return f"{away_name} +{lbl} goles" if d == "over" else f"{away_name} -{lbl} goles"
    return f"{market}:{selection}"


def suggest_dynamic_sgp_combos(
    matrix: np.ndarray,
    home_name: str,
    away_name: str,
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Genera sugerencias SGP dinámicas adaptadas al perfil real de goles y resultado del partido.

    Evalúa todo el abanico de pares no-redundantes (resultado × goles/BTTS) y selecciona
    hasta `top_k` perfiles distintos (Conservador ~58-74%, Equilibrado ~46-58%, Ambicioso ~34-46%).
    """
    mat = np.asarray(matrix, dtype=float)
    result_legs = [
        ("double_chance", "1x"),
        ("double_chance", "2x"),
        ("1x2", "home"),
        ("1x2", "away"),
    ]
    goal_legs = [
        ("total_goals", "over_15"),
        ("total_goals", "over_25"),
        ("total_goals", "under_35"),
        ("total_goals", "under_25"),
        ("btts", "yes"),
        ("btts", "no"),
    ]

    candidates: list[dict[str, Any]] = []
    for r_leg in result_legs:
        for g_leg in goal_legs:
            ev = evaluate_sgp_combo(mat, [r_leg, g_leg])
            if ev["is_contradictory"] or ev["is_redundant"]:
                continue
            jp = float(ev["joint_prob"])
            if not (0.33 <= jp <= 0.76):
                continue
            # Exigir que cada leg aporte filtro real (joint_prob al menos 4 pp debajo de la leg más chica)
            min_single = min(l["prob"] for l in ev["legs"])
            if (min_single - jp) < 0.035:
                continue
            label = f"{_leg_label(r_leg[0], r_leg[1], home_name, away_name)} + {_leg_label(g_leg[0], g_leg[1], home_name, away_name)}"
            candidates.append(
                {
                    "label": label,
                    "legs": [[r_leg[0], r_leg[1]], [g_leg[0], g_leg[1]]],
                    "joint_prob": ev["joint_prob"],
                    "fair_odds": ev["fair_odds"],
                    "correlation_ratio": ev["correlation_ratio"],
                    "top_winning_scores": ev["top_winning_scores"][:4],
                    "top_losing_scores": ev["top_losing_scores"][:2],
                    "r_key": r_leg,
                    "g_key": g_leg,
                }
            )

    # Seleccionar 1 candidato óptimo por banda de riesgo (evitando repetir la misma dirección/goles)
    bands = [
        ("Conservadora", 0.58, 0.76, 0.65),
        ("Equilibrada", 0.46, 0.58, 0.52),
        ("Ambiciosa", 0.33, 0.46, 0.40),
    ]
    selected: list[dict[str, Any]] = []
    used_pairs: set[tuple[str, str]] = set()
    used_goal_keys: set[tuple[str, str]] = set()

    for band_name, lo, hi, target_p in bands:
        if len(selected) >= top_k:
            break
        in_band = [
            c for c in candidates
            if lo <= c["joint_prob"] < hi and (c["r_key"][1], c["g_key"][1]) not in used_pairs
        ]
        if not in_band:
            continue
        # Preferir variedad en la leg de goles y cercanía al punto dulce de la banda + correlación positiva
        in_band.sort(
            key=lambda c: (
                1 if c["g_key"] in used_goal_keys else 0,
                abs(c["joint_prob"] - target_p) - 0.06 * ((c["correlation_ratio"] or 1.0) - 1.0),
            )
        )
        pick = dict(in_band[0])
        pick["profile"] = band_name
        used_pairs.add((pick["r_key"][1], pick["g_key"][1]))
        used_goal_keys.add(pick["g_key"])
        pick.pop("r_key", None)
        pick.pop("g_key", None)
        selected.append(pick)

    return selected


def matrix_from_predictions_dict(m_preds: dict[str, dict[str, Any]]) -> np.ndarray | None:
    """Recupera la matriz `score_matrix` sellada o la calibra al vuelo con IPF desde `m_preds`."""
    sm = m_preds.get("score_matrix")
    if isinstance(sm, dict) and isinstance(sm.get("matrix"), list) and sm["matrix"]:
        arr = np.asarray(sm["matrix"], dtype=float)
        if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.sum() > 0:
            return arr / float(arr.sum())

    if "1x2" not in m_preds:
        return None
    p1 = m_preds["1x2"]
    tg = m_preds.get("total_goals") or {}
    hg = m_preds.get("home_goals") or {}
    ag = m_preds.get("away_goals") or {}
    bt = m_preds.get("btts") or {}

    exp_h = float(hg.get("expected", float(tg.get("expected", 2.7)) * 0.55))
    exp_a = float(ag.get("expected", float(tg.get("expected", 2.7)) * 0.45))

    return calibrate_score_matrix_ipf(
        exp_home=exp_h,
        exp_away=exp_a,
        p_1x2=(float(p1["home"]), float(p1["draw"]), float(p1["away"])),
        p_btts=float(bt["yes"]) if "yes" in bt else None,
        p_over_15=float(tg["over_15"]) if "over_15" in tg else None,
        p_over_25=float(tg["over_25"]) if "over_25" in tg else None,
        p_over_35=float(tg["over_35"]) if "over_35" in tg else None,
    )
