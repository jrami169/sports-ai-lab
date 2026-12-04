"""Motor matemático de cuotas, remoción de margen (no-vig), Edge y Valor Esperado (EV).

Agnóstico al deporte (src/core/evals/):
- Convierte cuotas americanas a decimales.
- Remueve el margen de la casa (overround / vig) de forma proporcional para obtener
  la probabilidad justa implícita del mercado.
- Calcula Cuota Justa del Modelo (1/p), Edge (p_modelo - p_mercado_justa),
  Valor Esperado EV = (p_modelo * cuota_decimal) - 1 y clasificación conservadora de valor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

MIN_PROB = 1e-6


def american_to_decimal(american_odds: float | int | str | None) -> float | None:
    """Convierte cuota americana (ej. -150, +250, 'EVEN') a cuota decimal europea."""
    if american_odds is None:
        return None
    if isinstance(american_odds, str):
        cleaned = american_odds.strip().upper()
        if not cleaned:
            return None
        if cleaned in {"EVEN", "EV", "PK"}:
            return 2.0
        try:
            val = float(cleaned)
        except ValueError:
            return None
    else:
        val = float(american_odds)

    if val == 0:
        return None
    if val > 0:
        return round(1.0 + (val / 100.0), 4)
    return round(1.0 + (100.0 / abs(val)), 4)


def fair_decimal_odds(prob: float | None) -> float | None:
    """Retorna la cuota decimal justa del modelo (1 / p)."""
    if prob is None or prob < MIN_PROB:
        return None
    return round(1.0 / min(float(prob), 1.0), 3)


def remove_vig_proportional(
    decimal_odds: Sequence[float | None],
    *,
    target_sum: float = 1.0,
) -> tuple[list[float | None], float | None]:
    """Elimina el margen (vig/overround) de un mercado completo de forma proporcional.

    Args:
        decimal_odds: cuotas decimales de todos los resultados del grupo.
        target_sum: suma teórica justa de probabilidades (1.0 para mercados mutuamente
            excluyentes como 1X2/BTTS/O-U; 2.0 para Doble Oportunidad 1X/12/2X).

    Retorna `(probabilidades_justas, overround_pct)`. Si falta alguna cuota del mercado,
    alguna cuota <= 1.0 o el overround está corrupto (< -1.5% o > +35%), retorna `(None..., None)`.
    """
    if not decimal_odds or target_sum <= 0 or any(o is None or o <= 1.0 for o in decimal_odds):
        return [None for _ in decimal_odds], None

    raw_probs = [1.0 / float(o) for o in decimal_odds]  # type: ignore[arg-type]
    total_implied = sum(raw_probs)
    rel_sum = total_implied / float(target_sum)
    if rel_sum < 0.985 or rel_sum > 1.35:
        return [None for _ in decimal_odds], None

    fair_probs = [round(float(target_sum) * p / total_implied, 6) for p in raw_probs]
    overround = round(rel_sum - 1.0, 5)
    return fair_probs, overround


@dataclass(slots=True)
class ValueEvaluation:
    model_prob: float
    fair_odds: float | None
    market_odds: float | None
    market_fair_prob: float | None
    edge: float | None  # p_model - p_market_fair
    ev: float | None  # p_model * market_odds - 1
    verdict: str  # VALUE | WATCH | NO_VALUE | NO_MARKET


def evaluate_selection_value(
    model_prob: float,
    market_odds: float | None,
    market_fair_prob: float | None = None,
    *,
    min_value_ev: float = 0.03,
    min_value_edge: float = 0.02,
) -> ValueEvaluation:
    """Evalúa valor estadístico de una selección frente a la cuota de mercado.

    Umbrales conservadores por defecto:
    - `VALUE`: EV >= +3.0% y Edge >= +2.0% (evita confundir ruido de estimación con valor real).
    - `WATCH`: 0% < EV < +3.0% (o EV >= 3% con Edge < 2%).
    - `NO_VALUE`: EV <= 0%.
    - `NO_MARKET`: no hay cuota de mercado disponible todavía.
    """
    p = max(min(float(model_prob), 1.0), MIN_PROB)
    f_odds = fair_decimal_odds(p)
    if market_odds is None or market_odds <= 1.0:
        edge_only = round(p - market_fair_prob, 5) if market_fair_prob is not None else None
        return ValueEvaluation(
            model_prob=p,
            fair_odds=f_odds,
            market_odds=None,
            market_fair_prob=round(market_fair_prob, 5) if market_fair_prob is not None else None,
            edge=edge_only,
            ev=None,
            verdict="NO_MARKET",
        )

    m_odds = float(market_odds)
    m_fair = market_fair_prob if market_fair_prob is not None else (1.0 / m_odds)
    edge = p - m_fair
    ev = (p * m_odds) - 1.0

    if ev >= min_value_ev and edge >= min_value_edge:
        verdict = "VALUE"
    elif ev > 0.0:
        verdict = "WATCH"
    else:
        verdict = "NO_VALUE"

    return ValueEvaluation(
        model_prob=p,
        fair_odds=f_odds,
        market_odds=round(m_odds, 3),
        market_fair_prob=round(m_fair, 5),
        edge=round(edge, 5),
        ev=round(ev, 5),
        verdict=verdict,
    )
