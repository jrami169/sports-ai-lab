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


def _odds_key_to_leg(odds_key: str) -> tuple[str, str] | None:
    """Mapea una clave de cuota (`odds_*`) al par canónico `(market, selection)` de la matriz."""
    if not odds_key:
        return None
    if odds_key.startswith("odds_1x2_"):
        return ("1x2", odds_key[len("odds_1x2_"):])
    if odds_key.startswith("odds_dc_"):
        return ("double_chance", odds_key[len("odds_dc_"):])
    if odds_key.startswith("odds_btts_"):
        return ("btts", odds_key[len("odds_btts_"):])
    if odds_key.startswith("odds_total_"):
        return ("total_goals", odds_key[len("odds_total_"):])
    if odds_key.startswith("odds_home_"):
        return ("home_goals", odds_key[len("odds_home_"):])
    if odds_key.startswith("odds_away_"):
        return ("away_goals", odds_key[len("odds_away_"):])
    return None


def _extract_market_fair_map(value_tables: dict[str, Any] | None) -> dict[tuple[str, str], dict[str, Any]]:
    """Extrae un índice `(market, selection) -> fila_de_valor` para las selecciones con `market_fair_prob` real."""
    mkt_map: dict[tuple[str, str], dict[str, Any]] = {}
    if not isinstance(value_tables, dict):
        return mkt_map
    for tbl in value_tables.values():
        if not isinstance(tbl, dict):
            continue
        for row in tbl.get("rows") or []:
            if not isinstance(row, dict):
                continue
            fp = row.get("market_fair_prob")
            if fp is None:
                continue
            try:
                fp_f = float(fp)
            except (TypeError, ValueError):
                continue
            if not (0.005 <= fp_f <= 0.995):
                continue
            leg = _odds_key_to_leg(str(row.get("odds_key") or ""))
            if leg is not None:
                mkt_map[leg] = row

    # Derivar Doble Oportunidad sin vig desde 1X2 si faltara en value_tables
    if all(("1x2", s) in mkt_map for s in ("home", "draw", "away")):
        ph = float(mkt_map[("1x2", "home")]["market_fair_prob"])
        pd = float(mkt_map[("1x2", "draw")]["market_fair_prob"])
        pa = float(mkt_map[("1x2", "away")]["market_fair_prob"])
        mp_h = float(mkt_map[("1x2", "home")].get("model_prob") or ph)
        mp_d = float(mkt_map[("1x2", "draw")].get("model_prob") or pd)
        mp_a = float(mkt_map[("1x2", "away")].get("model_prob") or pa)
        for sel, fp_dc, mp_dc in (
            ("1x", min(ph + pd, 0.995), min(mp_h + mp_d, 0.995)),
            ("2x", min(pd + pa, 0.995), min(mp_d + mp_a, 0.995)),
            ("12", min(ph + pa, 0.995), min(mp_h + mp_a, 0.995)),
        ):
            if ("double_chance", sel) not in mkt_map:
                mkt_map[("double_chance", sel)] = {
                    "market_fair_prob": round(fp_dc, 5),
                    "model_prob": round(mp_dc, 5),
                    "edge": round(mp_dc - fp_dc, 5),
                    "source": "1x2_derived",
                }
    return mkt_map


def _build_market_fair_matrix(
    model_matrix: np.ndarray,
    mkt_map: dict[tuple[str, str], dict[str, Any]],
    expected_goals: dict[str, Any] | None = None,
) -> np.ndarray | None:
    """Proyecta la matriz del modelo sobre los marginales sin vig del mercado real vía IPF.

    Conserva la estructura de correlación bivariada del partido mientras alinea 1X2, BTTS
    y Goles Totales al consenso no-vig del mercado para estimar `market_joint_prob` sin
    inventar cuotas de casas de apuestas.
    """
    p_1x2: tuple[float, float, float] | None = None
    if all(("1x2", s) in mkt_map for s in ("home", "draw", "away")):
        p_1x2 = (
            float(mkt_map[("1x2", "home")]["market_fair_prob"]),
            float(mkt_map[("1x2", "draw")]["market_fair_prob"]),
            float(mkt_map[("1x2", "away")]["market_fair_prob"]),
        )
    p_btts = (
        float(mkt_map[("btts", "yes")]["market_fair_prob"])
        if ("btts", "yes") in mkt_map
        else None
    )
    p_o15 = (
        float(mkt_map[("total_goals", "over_15")]["market_fair_prob"])
        if ("total_goals", "over_15") in mkt_map
        else None
    )
    p_o25 = (
        float(mkt_map[("total_goals", "over_25")]["market_fair_prob"])
        if ("total_goals", "over_25") in mkt_map
        else None
    )
    p_o35 = (
        float(mkt_map[("total_goals", "over_35")]["market_fair_prob"])
        if ("total_goals", "over_35") in mkt_map
        else None
    )

    if p_1x2 is None and p_btts is None and p_o25 is None:
        return None

    eg = expected_goals or {}
    exp_h = float(eg.get("home") or 1.4)
    exp_a = float(eg.get("away") or 1.1)

    return calibrate_score_matrix_ipf(
        exp_home=exp_h,
        exp_away=exp_a,
        p_1x2=p_1x2,
        p_btts=p_btts,
        p_over_15=p_o15,
        p_over_25=p_o25,
        p_over_35=p_o35,
        base_grid=np.asarray(model_matrix, dtype=float),
    )


def suggest_best_value_sgp_pick(
    matrix: np.ndarray | None,
    value_tables: dict[str, Any] | None,
    home_name: str,
    away_name: str,
    *,
    expected_goals: dict[str, Any] | None = None,
    min_prob: float = 0.54,
    max_prob: float = 0.78,
    min_edge: float = 0.05,
    min_fair_ev: float = 0.09,
    min_leg_edge: float = -0.015,
) -> dict[str, Any] | None:
    """Encuentra la mejor combinada de 2 selecciones dentro del MISMO partido (probabilidad + valor).

    Evalúa pares realistas de Bet Builder usando:
    - `joint_prob` exacta (correlacionada) desde la matriz IPF 7×7 del modelo.
    - `market_joint_prob` estimada desde la matriz IPF proyectada sobre las probabilidades
      sin vig reales del mercado (`value_tables`), acotada por las cotas exactas de Fréchet.
    - Optimiza `(joint_prob ** 1.8) * fair_ev`, exigiendo alta probabilidad (`min_prob..max_prob`),
      aporte real de la segunda leg (`min_single - joint_prob >= 0.04`), y ventaja sólida
      contra el mercado sin vig (`edge >= min_edge` y `fair_ev >= min_fair_ev`).
    Retorna `None` con honestidad si ningún par del partido ofrece buena probabilidad y valor.
    """
    if matrix is None:
        return None
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim != 2 or mat.sum() <= 0:
        return None
    mat = mat / float(mat.sum())

    mkt_map = _extract_market_fair_map(value_tables)
    if len(mkt_map) < 2:
        return None
    market_mat = _build_market_fair_matrix(mat, mkt_map, expected_goals=expected_goals)
    if market_mat is None:
        return None

    result_legs = [
        ("double_chance", "1x"),
        ("double_chance", "2x"),
        ("double_chance", "12"),
        ("1x2", "home"),
        ("1x2", "away"),
    ]
    goal_btts_legs = [
        ("total_goals", "over_15"),
        ("total_goals", "over_25"),
        ("total_goals", "under_35"),
        ("total_goals", "under_25"),
        ("btts", "yes"),
        ("btts", "no"),
    ]
    team_legs = [
        ("home_goals", "over_05"),
        ("home_goals", "over_15"),
        ("home_goals", "under_15"),
        ("away_goals", "over_05"),
        ("away_goals", "over_15"),
        ("away_goals", "under_15"),
    ]

    candidate_pairs: list[tuple[tuple[str, str], tuple[str, str]]] = []
    for r_leg in result_legs:
        for g_leg in goal_btts_legs + team_legs:
            candidate_pairs.append((r_leg, g_leg))
    for b_sel in ("yes", "no"):
        for t_sel in ("over_25", "under_25", "under_35"):
            candidate_pairs.append((("btts", b_sel), ("total_goals", t_sel)))

    best: dict[str, Any] | None = None
    best_score = -1.0

    for leg1, leg2 in candidate_pairs:
        row1 = mkt_map.get(leg1)
        row2 = mkt_map.get(leg2)
        if row1 is None or row2 is None:
            continue

        fp1 = float(row1["market_fair_prob"])
        fp2 = float(row2["market_fair_prob"])
        edge1 = float(row1["edge"]) if row1.get("edge") is not None else (float(row1.get("model_prob") or fp1) - fp1)
        edge2 = float(row2["edge"]) if row2.get("edge") is not None else (float(row2.get("model_prob") or fp2) - fp2)
        if edge1 < min_leg_edge or edge2 < min_leg_edge:
            continue

        ev_model = evaluate_sgp_combo(mat, [leg1, leg2])
        if ev_model["is_contradictory"] or ev_model["is_redundant"]:
            continue

        jp = float(ev_model["joint_prob"])
        if not (min_prob <= jp <= max_prob):
            continue

        min_single = min(float(lg["prob"]) for lg in ev_model["legs"])
        if (min_single - jp) < 0.04:
            continue

        ev_mkt = evaluate_sgp_combo(market_mat, [leg1, leg2])
        if ev_mkt["is_contradictory"]:
            continue
        mkt_jp = float(ev_mkt["joint_prob"])

        # Ajuste marginal exacto si alguna leg (ej. goles de equipo o línea no anclada en IPF) difiere del consenso no-vig
        for idx_l, (leg_k, target_fp) in enumerate(((leg1, fp1), (leg2, fp2))):
            ev_mkt_leg_p = float(ev_mkt["legs"][idx_l]["prob"])
            if ev_mkt_leg_p > 1e-4 and abs(ev_mkt_leg_p - target_fp) > 0.015:
                mkt_jp *= target_fp / ev_mkt_leg_p

        # Cotas exactas de Fréchet para coherencia probabilística estricta
        frechet_lo = max(0.01, fp1 + fp2 - 1.0)
        frechet_hi = min(0.98, fp1, fp2)
        mkt_jp = float(np.clip(mkt_jp, frechet_lo, frechet_hi))

        sgp_edge = jp - mkt_jp
        fair_ev = (jp / mkt_jp) - 1.0 if mkt_jp > 1e-4 else 0.0
        if sgp_edge < min_edge or fair_ev < min_fair_ev:
            continue

        opt_score = (jp ** 1.8) * fair_ev
        if opt_score > best_score:
            best_score = opt_score
            lbl1 = _leg_label(leg1[0], leg1[1], home_name, away_name)
            lbl2 = _leg_label(leg2[0], leg2[1], home_name, away_name)
            fair_odds = round(1.0 / jp, 2)
            min_value_odds = round(1.03 / jp, 2)
            # Stake sugerido conservador (1..3 u) simulando ~4% vig de Bet Builder y 0.125x Kelly
            est_net_odds = max((1.0 / mkt_jp) * 0.96, 1.05)
            b_net = est_net_odds - 1.0
            f_star = (jp * b_net - (1.0 - jp)) / b_net if b_net > 0 else 0.0
            stake_u = max(1, min(3, int(round(max(f_star, 0.0) * 0.125 * 100))))
            if jp >= 0.64:
                profile = "Alta Prob. + Valor"
                profile_tone = "ok"
            elif jp >= 0.58:
                profile = "Equilibrada + Valor"
                profile_tone = "accent"
            else:
                profile = "Valor Alto"
                profile_tone = "warn"
            best = {
                "label": f"{lbl1} + {lbl2}",
                "legs": [[leg1[0], leg1[1]], [leg2[0], leg2[1]]],
                "leg_labels": [lbl1, lbl2],
                "leg_probs": [
                    round(float(ev_model["legs"][0]["prob"]), 4),
                    round(float(ev_model["legs"][1]["prob"]), 4),
                ],
                "joint_prob": round(jp, 4),
                "market_joint_prob": round(mkt_jp, 4),
                "edge": round(sgp_edge, 4),
                "fair_ev": round(fair_ev, 4),
                "fair_odds": fair_odds,
                "min_value_odds": min_value_odds,
                "stake_kelly": float(stake_u),
                "stake_bars": int(stake_u),
                "opt_score": round(opt_score, 5),
                "correlation_ratio": ev_model["correlation_ratio"],
                "profile": profile,
                "profile_tone": profile_tone,
                "top_winning_scores": ev_model["top_winning_scores"][:3],
                "top_losing_scores": ev_model["top_losing_scores"][:2],
            }

    return best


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
