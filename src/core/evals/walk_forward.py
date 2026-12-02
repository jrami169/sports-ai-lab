"""Motor genérico de validación cronológica walk-forward y registro en SQLite (Pilar 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.db import EvalMetric, League, ModelRun, Sport


@dataclass(frozen=True)
class WalkForwardFold:
    fold_name: str
    train_seasons: tuple[str, ...]
    test_season: str


def build_season_walk_forward_folds(
    seasons: list[str],
    test_seasons: list[str],
    window_size: int | None = None,
    min_train_seasons: int = 2,
) -> list[WalkForwardFold]:
    """Construye particiones cronológicas estrictas (cero fuga temporal).

    Args:
        seasons: lista ordenada de todas las temporadas disponibles (sin contar warm-up si se excluye).
        test_seasons: temporadas fuera de muestra a evaluar en secuencia cronológica.
        window_size: None = ventana expansiva (todas las temporadas previas);
                     int (ej. 2, 3, 5) = ventana deslizante con las últimas `window_size` temporadas previas.
    """
    if window_size is not None and window_size <= 0:
        raise ValueError(f"window_size debe ser positivo (> 0), recibido: {window_size}")
    ordered = sorted(set(seasons))
    idx_map = {s: i for i, s in enumerate(ordered)}
    folds: list[WalkForwardFold] = []

    for ts in test_seasons:
        if ts not in idx_map:
            continue
        pos = idx_map[ts]
        prev = ordered[:pos]
        if len(prev) < min_train_seasons:
            continue
        train_s = prev[-window_size:] if window_size is not None else prev
        win_tag = f"sliding_{window_size}y" if window_size is not None else "expanding"
        folds.append(
            WalkForwardFold(
                fold_name=f"{win_tag}_test_{ts}",
                train_seasons=tuple(train_s),
                test_season=ts,
            )
        )
    return folds


def record_eval_run(
    session: Session,
    sport_code: str,
    model_name: str,
    model_version: str,
    train_window_desc: str,
    params: dict[str, Any],
    metrics_by_league: dict[str | None, dict[str, dict[str, float]]],
    run_type: str = "backtest",
) -> int:
    """Persiste un ModelRun y sus EvalMetric en SQLite para trazabilidad histórica."""
    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        raise RuntimeError(f"Sport '{sport_code}' no encontrado en SQLite.")

    leagues_by_name = {
        lg.name: lg.id
        for lg in session.scalars(select(League).where(League.sport_id == sport.id))
    }

    run = ModelRun(
        sport_id=sport.id,
        model_name=model_name,
        model_version=model_version,
        run_type=run_type,
        train_window_desc=train_window_desc,
        params_json=params,
    )
    session.add(run)
    session.flush()

    for lg_name, markets_dict in metrics_by_league.items():
        if lg_name is not None and lg_name not in leagues_by_name:
            raise ValueError(f"Liga desconocida en record_eval_run: '{lg_name}'")
        lg_id = leagues_by_name.get(lg_name) if lg_name is not None else None
        for market, metric_map in markets_dict.items():
            n_samples = int(metric_map.get("n", 0))
            for m_name, m_val in metric_map.items():
                if m_name == "n" or pd.isna(m_val):
                    continue
                session.add(
                    EvalMetric(
                        model_run_id=run.id,
                        league_id=lg_id,
                        market=market,
                        metric_name=m_name,
                        metric_value=float(m_val),
                        n_samples=n_samples,
                    )
                )
    session.flush()
    return run.id
