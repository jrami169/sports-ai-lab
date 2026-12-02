"""Métricas probabilísticas y de conteo multi-deporte (Pilar 3 — Evals).

Todas las funciones son agnósticas al deporte y operan sobre arrays NumPy validados.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, root_mean_squared_error

EPS = 1e-7


def clip_probs(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=float)
    if arr.size > 0 and not np.isfinite(arr).all():
        raise ValueError("Probabilities contain NaN or infinite values.")
    arr = np.clip(arr, EPS, 1.0 - EPS)
    if arr.ndim == 2:
        row_sums = arr.sum(axis=1, keepdims=True)
        arr = arr / np.maximum(row_sums, EPS)
    return arr


def rps_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Ranked Probability Score (menor es mejor) para resultados ordinales (ej. 1X2: H=0, D=1, A=2)."""
    p = clip_probs(probs)
    y = np.asarray(y_true, dtype=int)
    n, k = p.shape
    y_oh = np.zeros((n, k), dtype=float)
    y_oh[np.arange(n), y] = 1.0
    cum_p = np.cumsum(p, axis=1)[:, :-1]
    cum_y = np.cumsum(y_oh, axis=1)[:, :-1]
    return float(np.mean(np.sum((cum_p - cum_y) ** 2, axis=1) / (k - 1)))


def multiclass_brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = clip_probs(probs)
    y = np.asarray(y_true, dtype=int)
    n, k = p.shape
    y_oh = np.zeros((n, k), dtype=float)
    y_oh[np.arange(n), y] = 1.0
    return float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))


def multiclass_log_loss(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = clip_probs(probs)
    y = np.asarray(y_true, dtype=int)
    return float(log_loss(y, p, labels=list(range(p.shape[1]))))


def binary_metrics(p_pos: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    p = clip_probs(p_pos)
    y = np.asarray(y_true, dtype=int)
    return {
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(np.mean((p >= 0.5).astype(int) == y)),
        "ece": expected_calibration_error(p, y),
    }


def expected_calibration_error(p_pos: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) en n_bins (menor es mejor)."""
    p = clip_probs(p_pos)
    y = np.asarray(y_true, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def poisson_deviance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Poisson Deviance (menor es mejor) para conteos de goles."""
    y = np.asarray(y_true, dtype=float)
    mu = np.clip(np.asarray(y_pred, dtype=float), EPS, None)
    term = np.where(y > 0, y * np.log(np.maximum(y, EPS) / mu), 0.0) - (y - mu)
    return float(2.0 * np.mean(term))


def count_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    mu_raw = np.asarray(y_pred, dtype=float)
    if (y.size > 0 and not np.isfinite(y).all()) or (mu_raw.size > 0 and not np.isfinite(mu_raw).all()):
        raise ValueError("Count metrics received NaN or infinite values.")
    mu = np.clip(mu_raw, EPS, None)
    return {
        "mae": float(mean_absolute_error(y, mu)),
        "rmse": float(root_mean_squared_error(y, mu)),
        "poisson_deviance": poisson_deviance(y, mu),
        "bias": float(np.mean(mu - y)),
    }


def derive_dnb_from_1x2(probs_1x2: np.ndarray) -> np.ndarray:
    """Deriva P(DNB_Home) = P(H) / (1 - P(D)) desde probabilidades 1X2 calibradas."""
    p = clip_probs(probs_1x2)
    denom = np.maximum(p[:, 0] + p[:, 2], EPS)
    return clip_probs(p[:, 0] / denom)


def evaluate_all_football_markets(
    y_home: np.ndarray,
    y_away: np.ndarray,
    preds: dict[str, Any],
) -> dict[str, dict[str, float]]:
    """Evalúa de forma homogénea los 5 mercados del MVP de Fútbol.

    `preds` puede contener:
      - 'p_1x2': ndarray (N, 3) [P(H), P(D), P(A)]
      - 'p_dnb_h': ndarray (N,) (si se omite, se deriva de 'p_1x2')
      - 'p_btts': ndarray (N,)
      - 'p_over_15', 'p_over_25', 'p_over_35': ndarray (N,)
      - 'exp_total_goals', 'exp_home_goals', 'exp_away_goals': ndarray (N,)
      - 'p_home_over_05', 'p_home_over_15', 'p_away_over_05', 'p_away_over_15': ndarray (N,)
    """
    yh = np.asarray(y_home, dtype=int)
    ya = np.asarray(y_away, dtype=int)
    ytot = yh + ya
    y_1x2 = np.where(yh > ya, 0, np.where(yh == ya, 1, 2))
    y_btts = ((yh > 0) & (ya > 0)).astype(int)

    out: dict[str, dict[str, float]] = {}

    if "p_1x2" in preds:
        p1 = clip_probs(preds["p_1x2"])
        out["1x2"] = {
            "rps": rps_score(p1, y_1x2),
            "log_loss": multiclass_log_loss(p1, y_1x2),
            "brier": multiclass_brier_score(p1, y_1x2),
            "accuracy": float(np.mean(np.argmax(p1, axis=1) == y_1x2)),
            "n": float(len(y_1x2)),
        }

    # DNB evaluado únicamente sobre partidos sin empate (empates = push/nulo)
    p_dnb = preds.get("p_dnb_h")
    if p_dnb is None and "p_1x2" in preds:
        p_dnb = derive_dnb_from_1x2(preds["p_1x2"])
    if p_dnb is not None:
        mask_nd = y_1x2 != 1
        if int(mask_nd.sum()) > 0:
            y_dnb = (y_1x2[mask_nd] == 0).astype(int)
            m_dnb = binary_metrics(np.asarray(p_dnb)[mask_nd], y_dnb)
            m_dnb["n"] = float(mask_nd.sum())
            out["dnb"] = m_dnb

    if "p_btts" in preds:
        m_bt = binary_metrics(preds["p_btts"], y_btts)
        m_bt["n"] = float(len(y_btts))
        out["btts"] = m_bt

    # Goles totales (conteo + líneas O/U)
    tot_block: dict[str, float] = {}
    if "exp_total_goals" in preds:
        tot_block.update(count_metrics(ytot, preds["exp_total_goals"]))
    for line, key in ((1.5, "p_over_15"), (2.5, "p_over_25"), (3.5, "p_over_35")):
        if key in preds:
            bm = binary_metrics(preds[key], (ytot > line).astype(int))
            tag = str(line).replace(".", "")
            tot_block[f"o{tag}_log_loss"] = bm["log_loss"]
            tot_block[f"o{tag}_brier"] = bm["brier"]
            tot_block[f"o{tag}_acc"] = bm["accuracy"]
            tot_block[f"o{tag}_accuracy"] = bm["accuracy"]
    if tot_block:
        tot_block["n"] = float(len(ytot))
        out["total_goals"] = tot_block

    # Goles Local
    hg_block: dict[str, float] = {}
    if "exp_home_goals" in preds:
        hg_block.update(count_metrics(yh, preds["exp_home_goals"]))
    for line, key in ((0.5, "p_home_over_05"), (1.5, "p_home_over_15"), (2.5, "p_home_over_25")):
        if key in preds:
            bm = binary_metrics(preds[key], (yh > line).astype(int))
            tag = str(line).replace(".", "")
            hg_block[f"o{tag}_log_loss"] = bm["log_loss"]
            hg_block[f"o{tag}_brier"] = bm["brier"]
            hg_block[f"o{tag}_acc"] = bm["accuracy"]
            hg_block[f"o{tag}_accuracy"] = bm["accuracy"]
    if hg_block:
        hg_block["n"] = float(len(yh))
        out["home_goals"] = hg_block

    # Goles Visitante
    ag_block: dict[str, float] = {}
    if "exp_away_goals" in preds:
        ag_block.update(count_metrics(ya, preds["exp_away_goals"]))
    for line, key in ((0.5, "p_away_over_05"), (1.5, "p_away_over_15"), (2.5, "p_away_over_25")):
        if key in preds:
            bm = binary_metrics(preds[key], (ya > line).astype(int))
            tag = str(line).replace(".", "")
            ag_block[f"o{tag}_log_loss"] = bm["log_loss"]
            ag_block[f"o{tag}_brier"] = bm["brier"]
            ag_block[f"o{tag}_acc"] = bm["accuracy"]
            ag_block[f"o{tag}_accuracy"] = bm["accuracy"]
    if ag_block:
        ag_block["n"] = float(len(ya))
        out["away_goals"] = ag_block

    return out
