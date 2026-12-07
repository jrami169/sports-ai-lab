"""Distribución bivariada continua de puntos (genérica por deporte).

No importa nada de ``src/sports/`` — vive en ``src/core/evals/`` para ser
reutilizada en NBA u otros deportes de alta anotación.

Modela conjuntamente el puntaje Local y Visitante como una Normal Bivariada:
    (H, A) ~ N_2([mu_h, mu_a], [[sigma_h^2, rho*sigma_h*sigma_a],
                                [rho*sigma_h*sigma_a, sigma_a^2]])

De esta distribución conjunta emergen de forma analíticamente coherente:
- Ganador (Moneyline): M = H - A > 0
- Hándicap (Spread): M > -line (con corrección de continuidad +-0.5 en enteros)
- Totales del partido: T = H + A > line
- Totales por equipo: H > line, A > line
- Evaluador correlacionado de combinadas del mismo partido (SGP) via Monte Carlo
- Métricas probabilísticas propias: CRPS, NLL, RMSE, MAE, cobertura y Brier/LogLoss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

from src.core.evals.metrics import EPS, binary_metrics, clip_probs


def gaussian_crps(
    mu: np.ndarray | float,
    sigma: np.ndarray | float,
    y: np.ndarray | float,
) -> float:
    """Continuous Ranked Probability Score (CRPS) cerrado para Normal(mu, sigma^2).

    Menor es mejor. Evalúa simultáneamente calibración y nitidez de la distribución.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    sig_arr = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)

    z = (y_arr - mu_arr) / sig_arr
    crps = sig_arr * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))
    return float(np.mean(crps))


def gaussian_nll(
    mu: np.ndarray | float,
    sigma: np.ndarray | float,
    y: np.ndarray | float,
) -> float:
    """Negative Log-Likelihood medio bajo Normal(mu, sigma^2). Menor es mejor."""
    mu_arr = np.asarray(mu, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    sig_arr = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)

    nll = 0.5 * np.log(2.0 * math.pi * sig_arr * sig_arr) + 0.5 * ((y_arr - mu_arr) / sig_arr) ** 2
    return float(np.mean(nll))


def fit_residual_covariance(
    y_home: np.ndarray,
    mu_home: np.ndarray,
    y_away: np.ndarray,
    mu_away: np.ndarray,
    clip_rho: tuple[float, float] = (-0.5, 0.7),
) -> dict[str, float]:
    """Ajusta (sigma_home, sigma_away, rho) a partir de residuos out-of-sample."""
    yh = np.asarray(y_home, dtype=np.float64)
    mh = np.asarray(mu_home, dtype=np.float64)
    ya = np.asarray(y_away, dtype=np.float64)
    ma = np.asarray(mu_away, dtype=np.float64)

    r_h = yh - mh
    r_a = ya - ma
    ddof = 1 if len(r_h) > 1 else 0

    sigma_home = max(float(np.std(r_h, ddof=ddof)), 1.0)
    sigma_away = max(float(np.std(r_a, ddof=ddof)), 1.0)

    if len(r_h) > 1 and float(np.std(r_h)) > 1e-9 and float(np.std(r_a)) > 1e-9:
        raw_rho = float(np.corrcoef(r_h, r_a)[0, 1])
    else:
        raw_rho = 0.0
    if not np.isfinite(raw_rho):
        raw_rho = 0.0
    rho = float(np.clip(raw_rho, clip_rho[0], clip_rho[1]))

    sigma_margin = math.sqrt(max(sigma_home**2 + sigma_away**2 - 2.0 * rho * sigma_home * sigma_away, 1e-6))
    sigma_total = math.sqrt(max(sigma_home**2 + sigma_away**2 + 2.0 * rho * sigma_home * sigma_away, 1e-6))

    return {
        "sigma_home": sigma_home,
        "sigma_away": sigma_away,
        "rho": rho,
        "sigma_margin": sigma_margin,
        "sigma_total": sigma_total,
    }


def _is_integer_line(line: float, tol: float = 1e-6) -> bool:
    return abs(float(line) - round(float(line))) < tol


def _normal_over_under_probs(mu: float, sigma: float, line: float) -> dict[str, float]:
    """Calcula P(Over), P(Under), P(Push) para una Normal con corrección de continuidad en enteros."""
    sig = max(float(sigma), 1e-6)
    line_f = float(line)

    if _is_integer_line(line_f):
        k = round(line_f)
        p_over = float(1.0 - norm.cdf((k + 0.5 - mu) / sig))
        p_under = float(norm.cdf((k - 0.5 - mu) / sig))
        p_push = max(0.0, 1.0 - p_over - p_under)
    else:
        p_over = float(1.0 - norm.cdf((line_f - mu) / sig))
        p_under = float(1.0 - p_over)
        p_push = 0.0

    p_over = float(np.clip(p_over, 0.0, 1.0))
    p_under = float(np.clip(p_under, 0.0, 1.0))
    p_push = float(np.clip(p_push, 0.0, 1.0))
    denom = max(p_over + p_under, EPS)
    return {
        "p_over": p_over,
        "p_under": p_under,
        "p_push": p_push,
        "p_over_no_push": float(np.clip(p_over / denom, EPS, 1.0 - EPS)),
        "p_under_no_push": float(np.clip(p_under / denom, EPS, 1.0 - EPS)),
    }


def project_normal_line_prob(
    closing_threshold: float,
    p_over_at_closing: float,
    target_threshold: float,
    sigma: float,
) -> dict[str, float]:
    """Proyecta la probabilidad justa (no-push) en `target_threshold` desde una línea de cierre movida.

    Dada una variable Normal `X ~ N(mu_close, sigma^2)` cuya probabilidad justa de superar
    `closing_threshold` al cierre es `p_over_at_closing`, invierte `mu_close` y evalúa
    `P_no_push(X > target_threshold)` con corrección de continuidad en enteros.
    """
    sig = max(float(sigma), 1.0)
    p_c = float(np.clip(p_over_at_closing, 0.01, 0.99))
    mu_close = float(closing_threshold) + sig * float(norm.ppf(p_c))
    return _normal_over_under_probs(mu_close, sig, float(target_threshold))


@dataclass(frozen=True)
class BivariatePointsDist:
    """Distribución Normal Bivariada (Home, Away) para un partido."""

    mu_home: float
    mu_away: float
    sigma_home: float
    sigma_away: float
    rho: float = 0.0
    p_home_win_override: float | None = None

    def __post_init__(self) -> None:
        if self.sigma_home <= 0 or self.sigma_away <= 0:
            raise ValueError("sigma_home y sigma_away deben ser positivos.")
        if not (-0.999 <= self.rho <= 0.999):
            raise ValueError("rho debe estar en [-0.999, 0.999].")

    @property
    def mu_margin(self) -> float:
        return float(self.mu_home - self.mu_away)

    @property
    def mu_total(self) -> float:
        return float(self.mu_home + self.mu_away)

    @property
    def sigma_margin(self) -> float:
        var = self.sigma_home**2 + self.sigma_away**2 - 2.0 * self.rho * self.sigma_home * self.sigma_away
        return math.sqrt(max(var, 1e-6))

    @property
    def sigma_total(self) -> float:
        var = self.sigma_home**2 + self.sigma_away**2 + 2.0 * self.rho * self.sigma_home * self.sigma_away
        return math.sqrt(max(var, 1e-6))

    def prob_winner(self) -> tuple[float, float]:
        """Devuelve (P(Home Win), P(Away Win))."""
        if self.p_home_win_override is not None:
            p_home = float(np.clip(self.p_home_win_override, EPS, 1.0 - EPS))
        else:
            p_home = float(np.clip(norm.cdf(self.mu_margin / self.sigma_margin), EPS, 1.0 - EPS))
        return p_home, 1.0 - p_home

    def prob_spread(self, line: float, side: str = "home") -> dict[str, float]:
        """Evalúa hándicap sobre el local (ej. line=-5.5 => Home -5.5 cubre si H - A > 5.5)."""
        side_norm = side.lower()
        if side_norm not in {"home", "away"}:
            raise ValueError(f"side inválido para spread: {side}")

        # Home + line > Away  <=>  (H - A) > -line
        threshold = -float(line)
        ou = _normal_over_under_probs(self.mu_margin, self.sigma_margin, threshold)
        p_home_cover = ou["p_over"]
        p_away_cover = ou["p_under"]
        p_push = ou["p_push"]

        if side_norm == "home":
            p_win, p_loss = p_home_cover, p_away_cover
        else:
            p_win, p_loss = p_away_cover, p_home_cover

        denom = max(p_win + p_loss, EPS)
        return {
            "p_win": p_win,
            "p_loss": p_loss,
            "p_push": p_push,
            "p_win_no_push": float(np.clip(p_win / denom, EPS, 1.0 - EPS)),
            "p_home_cover": p_home_cover,
            "p_away_cover": p_away_cover,
        }

    def prob_total(self, line: float) -> dict[str, float]:
        """Evalúa Over/Under para puntos totales del partido (H + A)."""
        return _normal_over_under_probs(self.mu_total, self.sigma_total, float(line))

    def prob_team_points(self, line: float, team: str = "home") -> dict[str, float]:
        """Evalúa Over/Under para puntos de un equipo ('home' o 'away')."""
        team_norm = team.lower()
        if team_norm == "home":
            return _normal_over_under_probs(self.mu_home, self.sigma_home, float(line))
        if team_norm == "away":
            return _normal_over_under_probs(self.mu_away, self.sigma_away, float(line))
        raise ValueError(f"team inválido: {team}")

    def evaluate_sgp(
        self,
        legs: list[dict[str, Any]],
        n_samples: int = 100_000,
        seed: int = 42,
    ) -> dict[str, float]:
        """Evalúa combinada del mismo partido (Same-Game Parlay) vía Monte Carlo determinista.

        Cada leg es un dict con:
        - market: 'winner' | 'spread' | 'total_points' | 'home_points' | 'away_points'
        - side: 'home' | 'away' (winner/spread) o 'over' | 'under' (totales)
        - line: float (obligatorio salvo en 'winner')
        """
        if not legs:
            return {
                "p_joint_win": 1.0,
                "p_joint_naive": 1.0,
                "p_joint_with_push_void": 1.0,
                "correlation_lift": 1.0,
            }

        rng = np.random.default_rng(seed)
        cov = np.array(
            [
                [self.sigma_home**2, self.rho * self.sigma_home * self.sigma_away],
                [self.rho * self.sigma_home * self.sigma_away, self.sigma_away**2],
            ],
            dtype=np.float64,
        )
        samples = rng.multivariate_normal(
            mean=np.array([self.mu_home, self.mu_away], dtype=np.float64),
            cov=cov,
            size=n_samples,
        )
        h = samples[:, 0]
        a = samples[:, 1]
        margin = h - a
        total = h + a

        all_win = np.ones(n_samples, dtype=bool)
        no_loss = np.ones(n_samples, dtype=bool)
        any_win = np.zeros(n_samples, dtype=bool)
        p_naive = 1.0

        for leg in legs:
            market = str(leg["market"]).lower()
            side = str(leg["side"]).lower()

            if market == "winner":
                p_h, p_a = self.prob_winner()
                if side == "home":
                    win_mask = margin > 0.0
                    p_naive *= p_h
                elif side == "away":
                    win_mask = margin < 0.0
                    p_naive *= p_a
                else:
                    raise ValueError(f"side inválido en winner: {side}")
                loss_mask = ~win_mask

            elif market == "spread":
                line = float(leg["line"])
                threshold = -line
                sp = self.prob_spread(line=line, side=side)
                p_naive *= sp["p_win"]
                if _is_integer_line(threshold):
                    k = round(threshold)
                    home_win = margin > (k + 0.5)
                    away_win = margin < (k - 0.5)
                else:
                    home_win = margin > threshold
                    away_win = margin < threshold
                win_mask = home_win if side == "home" else away_win
                loss_mask = away_win if side == "home" else home_win

            elif market in {"total_points", "home_points", "away_points"}:
                line = float(leg["line"])
                if market == "total_points":
                    arr = total
                    probs = self.prob_total(line)
                elif market == "home_points":
                    arr = h
                    probs = self.prob_team_points(line, team="home")
                else:
                    arr = a
                    probs = self.prob_team_points(line, team="away")

                if side == "over":
                    p_naive *= probs["p_over"]
                elif side == "under":
                    p_naive *= probs["p_under"]
                else:
                    raise ValueError(f"side inválido en {market}: {side}")

                if _is_integer_line(line):
                    k = round(line)
                    over_win = arr > (k + 0.5)
                    under_win = arr < (k - 0.5)
                else:
                    over_win = arr > line
                    under_win = arr < line
                win_mask = over_win if side == "over" else under_win
                loss_mask = under_win if side == "over" else over_win

            else:
                raise ValueError(f"Mercado SGP no soportado: {market}")

            all_win &= win_mask
            no_loss &= ~loss_mask
            any_win |= win_mask

        p_joint_win = float(np.mean(all_win))
        p_joint_void = float(np.mean(no_loss & any_win))
        return {
            "p_joint_win": p_joint_win,
            "p_joint_naive": float(p_naive),
            "p_joint_with_push_void": p_joint_void,
            "correlation_lift": float(p_joint_win / max(p_naive, EPS)),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serializa los parámetros de la distribución para persistir en SQLite."""
        p_h, p_a = self.prob_winner()
        out: dict[str, Any] = {
            "mu_home": round(float(self.mu_home), 4),
            "mu_away": round(float(self.mu_away), 4),
            "sigma_home": round(float(self.sigma_home), 4),
            "sigma_away": round(float(self.sigma_away), 4),
            "rho": round(float(self.rho), 4),
            "mu_margin": round(self.mu_margin, 4),
            "sigma_margin": round(self.sigma_margin, 4),
            "mu_total": round(self.mu_total, 4),
            "sigma_total": round(self.sigma_total, 4),
            "p_home_win": round(p_h, 6),
            "p_away_win": round(p_a, 6),
        }
        if self.p_home_win_override is not None:
            out["p_home_win_override"] = round(float(self.p_home_win_override), 6)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BivariatePointsDist:
        """Reconstruye ``BivariatePointsDist`` desde el dict almacenado."""
        return cls(
            mu_home=float(data["mu_home"]),
            mu_away=float(data["mu_away"]),
            sigma_home=float(data["sigma_home"]),
            sigma_away=float(data["sigma_away"]),
            rho=float(data.get("rho", 0.0)),
            p_home_win_override=(
                float(data["p_home_win_override"])
                if data.get("p_home_win_override") is not None
                else None
            ),
        )


def _continuous_market_metrics(
    mu: np.ndarray,
    sigma: float,
    y_true: np.ndarray,
) -> dict[str, float]:
    mu_arr = np.asarray(mu, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.float64)
    sig = max(float(sigma), 1e-6)
    err = y_arr - mu_arr
    abs_err = np.abs(err)

    return {
        "rmse": float(np.sqrt(np.mean(err * err))),
        "mae": float(np.mean(abs_err)),
        "crps": gaussian_crps(mu_arr, sig, y_arr),
        "nll": gaussian_nll(mu_arr, sig, y_arr),
        "coverage_68": float(np.mean(abs_err <= sig)),
        "coverage_95": float(np.mean(abs_err <= 1.959963984540054 * sig)),
        "n": int(len(y_arr)),
    }


def evaluate_all_nba_markets(
    y_home: np.ndarray,
    y_away: np.ndarray,
    mu_home: np.ndarray,
    mu_away: np.ndarray,
    sigma_home: float,
    sigma_away: float,
    rho: float,
    p_home_win: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Evalúa todos los mercados NBA de forma uniforme a partir de medias y covarianza residual."""
    yh = np.asarray(y_home, dtype=np.float64)
    ya = np.asarray(y_away, dtype=np.float64)
    mh = np.asarray(mu_home, dtype=np.float64)
    ma = np.asarray(mu_away, dtype=np.float64)

    sigma_margin = math.sqrt(max(sigma_home**2 + sigma_away**2 - 2.0 * rho * sigma_home * sigma_away, 1e-6))
    sigma_total = math.sqrt(max(sigma_home**2 + sigma_away**2 + 2.0 * rho * sigma_home * sigma_away, 1e-6))

    mu_margin = mh - ma
    y_margin = yh - ya
    mu_total = mh + ma
    y_total = yh + ya

    if p_home_win is None:
        p_win = clip_probs(norm.cdf(mu_margin / sigma_margin))
    else:
        p_win = clip_probs(np.asarray(p_home_win, dtype=np.float64))

    y_win = (y_margin > 0.0).astype(np.int64)
    winner_m = binary_metrics(p_win, y_win)
    winner_m["n"] = int(len(y_win))

    home_m = _continuous_market_metrics(mh, sigma_home, yh)
    away_m = _continuous_market_metrics(ma, sigma_away, ya)
    team_m = _continuous_market_metrics(
        np.concatenate([mh, ma]),
        0.5 * (sigma_home + sigma_away),
        np.concatenate([yh, ya]),
    )

    return {
        "winner": winner_m,
        "spread": _continuous_market_metrics(mu_margin, sigma_margin, y_margin),
        "total_points": _continuous_market_metrics(mu_total, sigma_total, y_total),
        "home_points": home_m,
        "away_points": away_m,
        "team_points": team_m,
    }
