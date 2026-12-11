"""Motor de Picks, Gestión de Stake (Kelly Fraccional + Flat paralelo) y Paper Trading (Pilar 3).

Reglas cuantitativas implementadas:
- Filtro de 4 compuertas anti-longshot:
  1. `EV >= min_ev` (default +3.0 %)
  2. `Edge >= min_edge` (default +2.0 %)
  3. `p_model >= min_model_prob` (default 40.0 % — descarta cuotas extremas de baja probabilidad)
  4. `min_odds <= cuota <= max_odds` (default [1.25, 3.50])
- Gestión de stake dual:
  - Kelly Fraccional (0.25x) con tope 5 % del bankroll actual (`u` abstractas, inicio 100 u)
  - Auditoría paralela Flat (1.0 u fija por pick)
- Sellado estricto pre-partido (Zero Data Leakage): un pick ya sellado no se sobrescribe,
  y si se detectara creación posterior al pitazo inicial se liquida como `void_leakage` (PnL 0).
"""

from __future__ import annotations

import itertools
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from src.core.config import get_sports_config
from src.core.db.models import (
    ContextSignal,
    Event,
    EventStat,
    League,
    ModelRun,
    PaperCombo,
    PaperPick,
    Participant,
    Prediction,
    Sport,
)
from src.core.evals.points_dist import BivariatePointsDist, project_normal_line_prob
from src.core.evals.score_matrix import _condition_mask
from src.core.evals.value import remove_vig_proportional

ODDS_SOURCE_PRIORITY: dict[str, int] = {
    "oddspapi_pinnacle": 4,
    "oddspapi_bet365": 3,
    "the_odds_api": 2,
    "espn_draftkings": 1,
}

MARKET_LABELS: dict[str, str] = {
    "1x2": "Resultado 1X2",
    "double_chance": "Doble Oportunidad (1X/X2)",
    "dnb": "Sin Empate (DNB)",
    "btts": "Ambos Anotan (BTTS)",
    "total_goals": "Goles Totales",
    "home_goals": "Goles Local",
    "away_goals": "Goles Visitante",
    "winner": "Ganador (ML)",
    "spread": "Hándicap (Spread)",
    "total_points": "Puntos Totales",
    "home_points": "Puntos Local",
    "away_points": "Puntos Visitante",
    "parlay_2": "Combinada (2 Part.)",
}

SPORT_LABELS: dict[str, str] = {
    "football": "Fútbol",
    "nba": "NBA",
    "tennis": "Tenis",
}
_GLOBAL_SPORT_CODES = ("all", "global")
_SPORT_DISPLAY_ORDER = ("football", "nba", "tennis")

_MONTH_NAMES_ES = (
    "",
    "Enero",
    "Febrero",
    "Marzo",
    "Abril",
    "Mayo",
    "Junio",
    "Julio",
    "Agosto",
    "Septiembre",
    "Octubre",
    "Noviembre",
    "Diciembre",
)
_MONTH_SHORT_ES = (
    "",
    "Ene",
    "Feb",
    "Mar",
    "Abr",
    "May",
    "Jun",
    "Jul",
    "Ago",
    "Sep",
    "Oct",
    "Nov",
    "Dic",
)


def _format_month_es(ym: str) -> tuple[str, str]:
    """Convierte 'YYYY-MM' a ('Diciembre 2026', 'Dic 2026')."""
    try:
        y_s, m_s = ym.split("-", 1)
        m_i = int(m_s)
        if 1 <= m_i <= 12:
            return f"{_MONTH_NAMES_ES[m_i]} {y_s}", f"{_MONTH_SHORT_ES[m_i]} {y_s}"
    except Exception:  # noqa: BLE001
        pass
    return ym, ym


def format_stake_units(stake_units: float | None) -> str:
    """Formatea unidades de stake en pasos limpios sin ceros sobrantes ('0.5', '1', '1.5', '4')."""
    if stake_units is None:
        return "0"
    val = round(float(stake_units), 2)
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.1f}" if abs(val * 10 - round(val * 10)) < 1e-4 else f"{val:.2f}".rstrip("0").rstrip(".")


def classify_confidence_label(stake_kelly: float) -> str:
    """Traduce el stake (escala 0.5..4.0 u v2 / 1..5 u legado) en nivel de confianza."""
    sk = float(stake_kelly or 0.0)
    if sk >= 3.0:
        return "Alta"
    if sk >= 1.5:
        return "Media"
    return "Base"


def _pk_get(pk: Any, field: str, default: Any = None) -> Any:
    if isinstance(pk, dict):
        return pk.get(field, default)
    return getattr(pk, field, default)


def compute_bayesian_posterior(
    model_prob: float,
    market_fair_prob: float | None,
    *,
    model_weight: float = 0.55,
) -> float:
    """Combina probabilidad del modelo con el prior sin vig del mercado (Encogimiento Bayesiano).

    Mitiga el Optimizer's Curse y la sobreconfianza al filtrar la cola EV+.
    """
    pm = max(1e-6, min(1.0 - 1e-6, float(model_prob)))
    w = max(0.0, min(1.0, float(model_weight)))
    if market_fair_prob is None or w >= 0.999999:
        return pm
    pf = max(1e-6, min(1.0 - 1e-6, float(market_fair_prob)))
    return max(1e-6, min(1.0 - 1e-6, w * pm + (1.0 - w) * pf))


def compute_posterior_ev(
    model_prob: float,
    market_odds: float,
    market_fair_prob: float | None,
    *,
    model_weight: float = 0.55,
) -> float:
    """Calcula el EV posterior post-vig: `p_post * market_odds - 1.0`."""
    p_post = compute_bayesian_posterior(model_prob, market_fair_prob, model_weight=model_weight)
    return round(p_post * float(market_odds) - 1.0, 5)


def pick_quality_score(
    model_prob: float,
    ev: float,
    context_multiplier: float = 1.0,
    *,
    market_fair_prob: float | None = None,
    market_odds: float | None = None,
    bayesian_model_weight: float | None = None,
) -> float:
    """Puntuación compuesta determinista que optimiza probabilidad y valor (EV).

    Pondera `p_eff^1.5 * EV_eff * context_multiplier` usando el posterior bayesiano
    cuando están disponibles `market_fair_prob`, `market_odds` y `bayesian_model_weight`.
    """
    p = max(0.0, min(1.0, float(model_prob or 0.0)))
    v = max(0.0, float(ev or 0.0))
    if (
        bayesian_model_weight is not None
        and bayesian_model_weight < 0.999999
        and market_fair_prob is not None
        and market_odds is not None
        and float(market_odds) > 1.0
    ):
        p = compute_bayesian_posterior(p, float(market_fair_prob), model_weight=float(bayesian_model_weight))
        v = max(0.0, p * float(market_odds) - 1.0)
    cm = max(0.25, min(1.0, float(context_multiplier if context_multiplier is not None else 1.0)))
    return round((p ** 1.5) * v * cm, 8)


def market_overlap_family(market: str) -> str:
    """Agrupa mercados que representan el mismo eje del partido (mutuamente sobrepuestos).

    - `1x2`, `dnb` y `double_chance` pertenecen a `match_result`.
    - `total_goals`, `home_goals`, `away_goals` y `btts` forman cada uno su propia familia
      (evita seleccionar simultáneamente líneas como -1.5 y -2.5 o -2.5 y -3.5).
    """
    mk = str(market or "").strip().lower()
    if mk in ("1x2", "dnb", "double_chance"):
        return "match_result"
    if mk in ("winner", "spread"):
        return "nba_match_result"
    return mk


def _selection_score_mask(market: str, selection: str) -> np.ndarray | None:
    """Devuelve la máscara booleana 7×7 de marcadores ganadores para detectar subconjuntos."""
    mk = str(market or "").strip().lower()
    sel = str(selection or "").strip().lower()
    if mk == "dnb":
        if sel in ("home", "away"):
            return _condition_mask(7, "1x2", sel)
        return None
    try:
        return _condition_mask(7, mk, sel)
    except ValueError:
        return None


_NBA_RESULT_MARKETS = frozenset({"winner", "spread"})
_NBA_TEAM_POINTS_MARKETS = frozenset({"home_points", "away_points"})


def picks_overlap(market_a: str, selection_a: str, market_b: str, selection_b: str) -> bool:
    """Determina si dos selecciones del mismo partido son sobrepuestas, anidadas o contradictorias.

    Reglas deterministas:
    1. Misma familia de mercado (`total_goals` -1.5 vs -2.5, `1x2` vs `dnb` vs `double_chance`,
       `winner` vs `spread`, etc.).
    2. NBA (Normal bivariada H, A):
       - `total_points` (H+A) se solapa con `home_points` (H) y `away_points` (A) (Corr ~0.79).
       - `home_points` y `away_points` se solapan entre sí (ritmo compartido + spread sintético).
       - `winner`/`spread` (H-A) se solapan con `home_points`/`away_points` (|Corr| ~0.61).
       - Único par ortogonal permitido en NBA: `winner`/`spread` + `total_points` (Corr ~0.02).
    3. Fútbol (matriz 7×7):
       - Contención lógica estricta (`A ⊆ B` o `B ⊆ A`) y contradicción mutua (`A ∩ B = ∅`).
    """
    if market_overlap_family(market_a) == market_overlap_family(market_b):
        return True

    mk_a = str(market_a or "").strip().lower()
    mk_b = str(market_b or "").strip().lower()
    pair = {mk_a, mk_b}
    if pair & (_NBA_RESULT_MARKETS | _NBA_TEAM_POINTS_MARKETS | {"total_points"}):
        # Cualquier combinación que involucre puntos por equipo (home_points / away_points)
        # tiene correlación fuerte con el total del partido (~0.79), el resultado/spread (~0.61)
        # o el otro equipo; solo winner/spread + total_points son ortogonales.
        if (mk_a in _NBA_TEAM_POINTS_MARKETS) or (mk_b in _NBA_TEAM_POINTS_MARKETS):
            return True
        return False

    mask_a = _selection_score_mask(market_a, selection_a)
    mask_b = _selection_score_mask(market_b, selection_b)
    if mask_a is None or mask_b is None:
        return False
    inter = mask_a & mask_b
    if not bool(inter.any()):
        return True
    if np.array_equal(inter, mask_a) or np.array_equal(inter, mask_b):
        return True
    return False


def _pick_sort_key(
    pk: Any,
    *,
    bayesian_model_weight: float | None = None,
) -> tuple[float, float, float, float, int, str, str]:
    """Ordena candidatos por calidad posterior (`qscore_post`) para evitar sesgo `1/(odds-1)` en solapes."""
    stake = float(_pk_get(pk, "stake_kelly", 0.0) or 0.0)
    prob = float(_pk_get(pk, "model_prob", 0.0) or 0.0)
    ev = float(_pk_get(pk, "ev", 0.0) or 0.0)
    odds = _pk_get(pk, "market_odds", None)
    fair_p = _pk_get(pk, "market_fair_prob", None)
    cm = float(_pk_get(pk, "context_multiplier", 1.0) if _pk_get(pk, "context_multiplier", 1.0) is not None else 1.0)
    cfg_w = (
        float(bayesian_model_weight)
        if bayesian_model_weight is not None
        else float(get_staking_config().get("bayesian_model_weight", 0.55))
    )
    qscore = pick_quality_score(
        prob,
        ev,
        cm,
        market_fair_prob=float(fair_p) if fair_p is not None else None,
        market_odds=float(odds) if odds is not None else None,
        bayesian_model_weight=cfg_w,
    )
    ev_eff = (
        compute_posterior_ev(prob, float(odds), float(fair_p), model_weight=cfg_w)
        if (fair_p is not None and odds is not None and float(odds) > 1.0 and cfg_w < 0.999999)
        else ev
    )
    pid = int(_pk_get(pk, "id", 0) or 0)
    mk = str(_pk_get(pk, "market", ""))
    sel = str(_pk_get(pk, "selection", ""))
    return (-qscore, -ev_eff, -stake, -prob, pid, mk, sel)


def select_non_overlapping_event_picks(
    candidates: list[Any],
    *,
    existing_picks: list[Any] | None = None,
    max_picks_per_event: int | None = 4,
    deduplicate_overlaps: bool = True,
    bayesian_model_weight: float | None = None,
) -> list[Any]:
    """Filtra y selecciona hasta `max_picks_per_event` picks no sobrepuestos por partido.

    Cuando existen mercados sobrepuestos (ej. -1.5 y -2.5, DNB y 1X2, o NBA spread y team_points),
    conserva únicamente la selección con mejor calidad posterior (`qscore_post`).
    Retorna solo los candidatos *nuevos* elegidos (sin duplicar `existing_picks`).
    """
    existing = list(existing_picks or [])
    chosen_all: list[Any] = list(existing)
    selected_new: list[Any] = []
    existing_keys = {(str(_pk_get(p, "market")), str(_pk_get(p, "selection"))) for p in existing}

    ordered = sorted(
        candidates,
        key=lambda p: _pick_sort_key(p, bayesian_model_weight=bayesian_model_weight),
    )
    for cand in ordered:
        if max_picks_per_event is not None and len(chosen_all) >= int(max_picks_per_event):
            break
        mk = str(_pk_get(cand, "market"))
        sel = str(_pk_get(cand, "selection"))
        if (mk, sel) in existing_keys:
            continue
        if deduplicate_overlaps and any(
            picks_overlap(mk, sel, str(_pk_get(ex, "market")), str(_pk_get(ex, "selection")))
            for ex in chosen_all
        ):
            continue
        chosen_all.append(cand)
        selected_new.append(cand)
        existing_keys.add((mk, sel))
    return selected_new


def rank_event_picks(
    picks: list[Any],
    *,
    sport_code: str | None = None,
) -> dict[int, int]:
    """Asigna rango determinista por partido (1 = Pick Principal, 2..N = Secundarios).

    Ordena dentro de cada `event_id` por calidad posterior `qscore_post`, EV, stake, probabilidad e ID.
    """
    by_event: dict[int, list[Any]] = {}
    for pk in picks:
        eid = int(_pk_get(pk, "event_id"))
        by_event.setdefault(eid, []).append(pk)

    bw = float(get_staking_config(sport_code).get("bayesian_model_weight", 0.55))
    ranks: dict[int, int] = {}
    for grp in by_event.values():
        grp_sorted = sorted(grp, key=lambda p: _pick_sort_key(p, bayesian_model_weight=bw))
        for idx, p in enumerate(grp_sorted, 1):
            pid = int(_pk_get(p, "id"))
            ranks[pid] = idx
    return ranks


def get_staking_config(sport_code: str | None = None) -> dict[str, Any]:
    raw_cfg = dict(get_sports_config().get("staking", {}) or {})
    overrides_all = raw_cfg.get("sport_overrides") or {}
    sport_ov = dict(overrides_all.get(str(sport_code).lower(), {}) or {}) if sport_code else {}
    cfg = {**raw_cfg, **sport_ov}
    base_ctx = dict(raw_cfg.get("context_adjustments", {}) or {})
    ov_ctx = dict(sport_ov.get("context_adjustments", {}) or {})
    ctx_cfg = {**base_ctx, **ov_ctx}

    raw_max = cfg.get("max_picks_per_event", 3)
    raw_ev_cap = cfg.get("max_event_stake_units", 6.0)
    raw_ev_pct = cfg.get("max_event_stake_pct", 0.06)
    raw_b_floor = cfg.get("odds_b_floor", 0.65)
    raw_min_ev_post = cfg.get("min_ev_post", 0.005)
    raw_max_edge = cfg.get("max_edge", None)
    raw_max_hrs = cfg.get("max_hours_before_kickoff", None)
    return {
        "initial_bankroll_units": float(cfg.get("initial_bankroll_units", 100.0)),
        "bayesian_model_weight": float(cfg.get("bayesian_model_weight", 0.55)),
        "min_ev_post": float(raw_min_ev_post) if raw_min_ev_post is not None else None,
        "kelly_fraction": float(cfg.get("kelly_fraction", 0.35)),
        "max_stake_pct": float(cfg.get("max_stake_pct", 0.04)),
        "min_stake_units": float(cfg.get("min_stake_units", 0.5)),
        "stake_step_units": float(cfg.get("stake_step_units", 0.5)),
        "flat_stake_units": float(cfg.get("flat_stake_units", 1.0)),
        "max_ev_for_kelly": (
            float(cfg["max_ev_for_kelly"])
            if cfg.get("max_ev_for_kelly") is not None
            else None
        ),
        "odds_b_floor": float(raw_b_floor) if raw_b_floor is not None else None,
        "min_ev": float(cfg.get("min_ev", 0.03)),
        "min_edge": float(cfg.get("min_edge", 0.02)),
        "max_edge": float(raw_max_edge) if raw_max_edge is not None else None,
        "min_model_prob": float(cfg.get("min_model_prob", 0.40)),
        "min_odds": float(cfg.get("min_odds", 1.25)),
        "max_odds": float(cfg.get("max_odds", 3.50)),
        "include_alt_lines": bool(cfg.get("include_alt_lines", True)),
        "block_high_injury_sides": bool(cfg.get("block_high_injury_sides", False)),
        "max_hours_before_kickoff": float(raw_max_hrs) if raw_max_hrs is not None else None,
        "seal_combos_enabled": bool(cfg.get("seal_combos_enabled", True)),
        "max_picks_per_event": int(raw_max) if raw_max is not None else None,
        "max_event_stake_units": float(raw_ev_cap) if raw_ev_cap is not None else None,
        "max_event_stake_pct": float(raw_ev_pct) if raw_ev_pct is not None else None,
        "combo_max_stake_units": float(cfg.get("combo_max_stake_units", 2.0)),
        "deduplicate_overlapping_markets": bool(cfg.get("deduplicate_overlapping_markets", True)),
        "context_adjustments_enabled": bool(ctx_cfg.get("enabled", True)),
        "context_medium_multiplier": float(ctx_cfg.get("medium_impact_multiplier", 0.90)),
        "context_high_multiplier": float(ctx_cfg.get("high_impact_multiplier", 0.75)),
        "context_critical_multiplier": float(ctx_cfg.get("critical_impact_multiplier", 0.60)),
    }


_IMPACT_SEVERITY: dict[str, int] = {
    "none": 0,
    "low": 0,
    "medium": 1,
    "high": 2,
    "critical": 3,
}


def _relevant_sides_for_pick(market: str, selection: str) -> set[str]:
    """Determina qué lados del partido (home/away/match) afectan al riesgo de un pick concreto."""
    if market in ("1x2", "dnb"):
        if selection == "home":
            return {"home", "match"}
        if selection == "away":
            return {"away", "match"}
        return {"home", "away", "match"}
    if market == "double_chance":
        if selection == "1x":
            return {"home", "match"}
        if selection == "2x":
            return {"away", "match"}
        return {"home", "away", "match"}
    if market == "btts":
        return {"home", "away", "match"} if selection == "yes" else {"match"}
    if market == "total_goals":
        return {"home", "away", "match"} if selection.startswith("over_") else {"match"}
    if market == "home_goals":
        return {"home", "match"} if selection.startswith("over_") else {"away", "match"}
    if market == "away_goals":
        return {"away", "match"} if selection.startswith("over_") else {"home", "match"}
    if market in ("winner", "spread"):
        if selection == "home" or selection.startswith("home_"):
            return {"home", "match"}
        if selection == "away" or selection.startswith("away_"):
            return {"away", "match"}
        return {"home", "away", "match"}
    if market == "total_points":
        return {"home", "away", "match"} if selection.startswith("over_") else {"match"}
    if market == "home_points":
        return {"home", "match"} if selection.startswith("over_") else {"away", "match"}
    if market == "away_points":
        return {"away", "match"} if selection.startswith("over_") else {"home", "match"}
    return {"match"}


def _load_prematch_context_risk(
    session: Session,
    events_meta: dict[int, tuple[datetime | None, int, int, str, str]],
    now_utc: datetime,
) -> dict[int, dict[str, tuple[str, str]]]:
    """Carga el peor nivel de impacto contextual pre-partido (medium/high/critical) por evento y lado."""
    ev_ids = list(events_meta.keys())
    if not ev_ids:
        return {}

    sig_rows = session.scalars(
        select(ContextSignal).where(
            ContextSignal.event_id.in_(ev_ids),
            ContextSignal.signal_type != "prematch_brief",
            ContextSignal.impact_level.in_(("medium", "high", "critical")),
            (ContextSignal.expires_at_utc.is_(None)) | (ContextSignal.expires_at_utc >= now_utc),
        )
    ).all()

    risk_by_ev: dict[int, dict[str, tuple[str, str]]] = {}
    for sig in sig_rows:
        eid = int(sig.event_id)
        meta = events_meta.get(eid)
        if meta is None:
            continue
        ko, home_id, away_id, home_name, away_name = meta

        # Cero fuga temporal: ignorar señales extraídas después del inicio del partido
        if ko is not None and sig.extracted_at_utc is not None:
            ko_u = ko.replace(tzinfo=timezone.utc) if ko.tzinfo is None else ko.astimezone(timezone.utc)
            ex_u = (
                sig.extracted_at_utc.replace(tzinfo=timezone.utc)
                if sig.extracted_at_utc.tzinfo is None
                else sig.extracted_at_utc.astimezone(timezone.utc)
            )
            if ex_u > ko_u:
                continue

        raw = sig.raw_json or {}
        if sig.participant_id == home_id or raw.get("side") == "home":
            side = "home"
            team_lbl = home_name
        elif sig.participant_id == away_id or raw.get("side") == "away":
            side = "away"
            team_lbl = away_name
        else:
            side = "match"
            team_lbl = f"{home_name} vs {away_name}"

        imp = str(sig.impact_level or "none").lower()
        sev = _IMPACT_SEVERITY.get(imp, 0)
        if sev <= 0:
            continue

        src_raw = str(raw.get("source") or raw.get("extraction_tier") or "contexto")
        src_clean = {
            "fpl_api": "FPL",
            "futbolfantasy": "FutbolFantasy",
            "ligainsider": "LigaInsider",
            "espn_nba_injuries": "ESPN NBA",
            "B_llm_pydantic": "Noticias/LLM",
        }.get(src_raw, src_raw)
        reason = f"baja {imp.upper()} en {team_lbl} ({src_clean})"

        ev_map = risk_by_ev.setdefault(eid, {})
        prev = ev_map.get(side)
        if prev is None or sev > _IMPACT_SEVERITY.get(prev[0], 0):
            ev_map[side] = (imp, reason)

    return risk_by_ev


def is_pick_blocked_by_context(
    market: str,
    selection: str,
    event_risk: dict[str, tuple[str, str]],
    cfg: dict[str, Any],
) -> tuple[bool, str | None]:
    """Veta un pick si depende de un equipo con bajas HIGH/CRITICAL y `block_high_injury_sides=True`."""
    if not cfg.get("block_high_injury_sides", False) or not event_risk:
        return False, None
    relevant = _relevant_sides_for_pick(market, selection)
    for side in relevant:
        entry = event_risk.get(side)
        if entry is None:
            continue
        imp, reason = entry
        if _IMPACT_SEVERITY.get(imp, 0) >= _IMPACT_SEVERITY["high"]:
            return True, reason
    return False, None


def compute_context_stake_adjustment(
    market: str,
    selection: str,
    event_risk: dict[str, tuple[str, str]],
    cfg: dict[str, Any],
) -> tuple[float, str | None]:
    """Calcula el multiplicador determinista de stake Kelly y la nota explicativa."""
    if not cfg.get("context_adjustments_enabled", True) or not event_risk:
        return 1.0, None

    relevant = _relevant_sides_for_pick(market, selection)
    worst_imp: str | None = None
    worst_sev = 0
    worst_reason: str | None = None

    for side in relevant:
        entry = event_risk.get(side)
        if entry is None:
            continue
        imp, reason = entry
        sev = _IMPACT_SEVERITY.get(imp, 0)
        if sev > worst_sev:
            worst_sev = sev
            worst_imp = imp
            worst_reason = reason

    if worst_imp is None:
        return 1.0, None

    mult_map = {
        "medium": float(cfg.get("context_medium_multiplier", 0.90)),
        "high": float(cfg.get("context_high_multiplier", 0.75)),
        "critical": float(cfg.get("context_critical_multiplier", 0.60)),
    }
    mult = max(0.25, min(1.0, mult_map.get(worst_imp, 1.0)))
    if mult >= 0.999:
        return 1.0, None

    pct_drop = int(round((1.0 - mult) * 100))
    note = f"Stake -{pct_drop}% por {worst_reason}"[:240]
    return round(mult, 4), note


def _quantize_half_up(val: float, step: float) -> float:
    """Cuantiza `val` al múltiplo más cercano de `step` usando redondeo estándar half-up."""
    st = max(float(step), 1e-4)
    return round(math.floor(float(val) / st + 0.5) * st, 4)


def compute_kelly_stake(
    model_prob: float,
    market_odds: float,
    bankroll: float,
    *,
    kelly_fraction: float = 0.25,
    max_stake_pct: float = 0.05,
    min_stake_units: float = 1.0,
    max_ev_for_kelly: float | None = None,
    stake_step: float = 1.0,
    odds_b_floor: float | None = None,
    market_fair_prob: float | None = None,
    bayesian_model_weight: float = 1.0,
) -> float:
    """Calcula el stake en unidades cuantizadas (`1.0 u = 1% del bankroll base`).

    Extensiones v2 (compatibles 100% con llamadas heredadas):
    - `bayesian_model_weight < 1.0` + `market_fair_prob`: encoge la probabilidad hacia el
      prior sin vig del mercado (`p_post`) antes de evaluar el EV efectivo.
    - `odds_b_floor`: impone un piso sobre `(market_odds - 1.0)` en el denominador de Kelly
      para frenar sobre-stake en cuotas cortas (`1.25–1.60`).
    - `stake_step`: permite pasos de `0.5 u` (eliminando saltos bruscos de redondeo entero).
    """
    if bankroll <= 0 or market_odds <= 1.0 or not (0.0 < model_prob < 1.0):
        return 0.0
    p_eff = (
        compute_bayesian_posterior(model_prob, market_fair_prob, model_weight=bayesian_model_weight)
        if (market_fair_prob is not None and bayesian_model_weight < 0.999999)
        else float(model_prob)
    )
    b = market_odds - 1.0
    b_eff = max(b, float(odds_b_floor)) if (odds_b_floor is not None and odds_b_floor > 0) else b
    ev_raw = p_eff * market_odds - 1.0
    if ev_raw <= 0:
        return 0.0
    eff_ev = min(ev_raw, float(max_ev_for_kelly)) if (max_ev_for_kelly is not None and max_ev_for_kelly > 0) else ev_raw
    f_star = eff_ev / b_eff
    if f_star <= 0:
        return 0.0
    pct = min(max_stake_pct, kelly_fraction * f_star)
    # 1.0 unidad absoluta = 1% del bankroll base (redondeo half-up al múltiplo de `stake_step`)
    raw_units = pct * 100.0
    step = max(float(stake_step), 0.1)
    max_units = max(step, _quantize_half_up(max_stake_pct * 100.0, step))
    min_units = max(step, _quantize_half_up(min_stake_units, step))
    bankroll_cap = round(math.floor(float(bankroll) / step) * step, 4)
    stake_q = _quantize_half_up(raw_units, step)
    if stake_q < min_units - 1e-9:
        return 0.0
    stake_q = min(stake_q, max_units, bankroll_cap)
    return round(float(stake_q), 2) if stake_q >= min_units - 1e-9 else 0.0


def apply_integer_context_stake(
    raw_stake: float,
    ctx_mult: float,
    *,
    min_stake_units: float = 1.0,
    stake_step: float = 1.0,
) -> float:
    """Aplica el multiplicador contextual manteniendo pasos limpios (`stake_step`)."""
    step = max(float(stake_step), 0.1)
    raw_q = _quantize_half_up(float(raw_stake), step)
    if raw_q <= 0:
        return 0.0
    if ctx_mult >= 0.999:
        return round(float(raw_q), 2)
    min_u = max(step, _quantize_half_up(min_stake_units, step))
    adj = _quantize_half_up(raw_q * float(ctx_mult), step)
    if raw_q > min_u + 1e-9 and ctx_mult <= 0.85 and adj >= raw_q - 1e-9:
        adj = round(raw_q - step, 4)
    return round(float(max(min_u, adj)), 2)


def compute_effective_event_stake_cap(
    bankroll: float,
    *,
    max_event_stake_units: float | None = 6.0,
    max_event_stake_pct: float | None = 0.06,
) -> float | None:
    """Calcula el presupuesto máximo correlacionado permitido en un mismo partido."""
    caps: list[float] = []
    if max_event_stake_units is not None and max_event_stake_units > 0:
        caps.append(float(max_event_stake_units))
    if max_event_stake_pct is not None and max_event_stake_pct > 0 and bankroll > 0:
        caps.append(float(max_event_stake_pct) * float(bankroll))
    if not caps:
        return None
    return round(min(caps), 4)


def apply_event_stake_cap(
    ordered_stakes: list[tuple[Any, float]],
    *,
    cap_units: float | None,
    stake_step: float = 0.5,
    min_stake_units: float = 0.5,
) -> dict[Any, float]:
    """Prorratea stakes de un mismo partido en orden de prioridad sin superar `cap_units`."""
    if not ordered_stakes:
        return {}
    step = max(float(stake_step), 0.1)
    min_u = max(step, _quantize_half_up(min_stake_units, step))
    total = sum(max(0.0, float(s)) for _, s in ordered_stakes)
    if cap_units is None or cap_units <= 0 or total <= cap_units + 1e-9:
        return {k: round(float(s), 2) for k, s in ordered_stakes if float(s) >= min_u - 1e-9}

    scale = float(cap_units) / total
    rem = round(math.floor(float(cap_units) / step + 1e-9) * step, 4)
    out: dict[Any, float] = {}
    for k, s in ordered_stakes:
        if rem < min_u - 1e-9:
            break
        sv = max(0.0, float(s))
        if sv <= 0:
            continue
        scaled = _quantize_half_up(sv * scale, step)
        if scaled < min_u - 1e-9:
            scaled = min_u
        if scaled > rem + 1e-9:
            scaled = round(math.floor(rem / step + 1e-9) * step, 4)
        if scaled >= min_u - 1e-9:
            out[k] = round(float(scaled), 2)
            rem = round(rem - scaled, 4)
    return out


def evaluate_pick_eligibility(
    model_prob: float,
    market_odds: float | None,
    market_fair_prob: float | None,
    *,
    min_ev: float = 0.03,
    min_edge: float = 0.02,
    max_edge: float | None = None,
    min_model_prob: float = 0.40,
    min_odds: float = 1.25,
    max_odds: float = 3.50,
    bayesian_model_weight: float = 1.0,
    min_ev_post: float | None = None,
) -> tuple[bool, str | None, float | None, float | None]:
    """Evalúa las compuertas base anti-longshot + filtro bayesiano post-vig (`EV_post`) + techo anti-anomalía.

    Retorna `(es_elegible, motivo_rechazo, ev, edge)`.
    """
    if market_odds is None or market_odds <= 1.0:
        return False, "no_market_odds", None, None

    ev = round(model_prob * market_odds - 1.0, 5)
    if market_fair_prob is None:
        return False, "missing_market_fair_prob", ev, None
    edge = round(model_prob - market_fair_prob, 5)

    if model_prob < min_model_prob:
        return False, "low_probability", ev, edge
    if market_odds < min_odds:
        return False, "odds_too_low", ev, edge
    if market_odds > max_odds:
        return False, "odds_too_high", ev, edge
    if ev < min_ev:
        return False, "ev_below_threshold", ev, edge
    if edge < min_edge:
        return False, "edge_below_threshold", ev, edge
    if max_edge is not None and edge > float(max_edge) + 1e-9:
        return False, "edge_above_anomaly_cap", ev, edge
    if bayesian_model_weight < 0.999999 and min_ev_post is not None:
        ev_post = compute_posterior_ev(
            model_prob,
            market_odds,
            market_fair_prob,
            model_weight=bayesian_model_weight,
        )
        if ev_post < float(min_ev_post):
            return False, "posterior_ev_below_threshold", ev, edge

    return True, None, ev, edge


def _load_odds_by_source_for_events(
    session: Session,
    event_kickoffs: dict[int, datetime | None],
) -> dict[int, dict[str, dict[str, float]]]:
    """Carga cuotas pre-partido agrupadas por `(event_id -> source -> metric_name -> price)`.

    Excluye cualquier cuota cuya marca `recorded_at_utc` sea posterior al `kickoff` del evento.
    """
    out: dict[int, dict[str, dict[str, float]]] = {}
    event_ids = list(event_kickoffs.keys())
    if not event_ids:
        return out
    rows = session.execute(
        select(
            EventStat.event_id,
            EventStat.metric_name,
            EventStat.metric_value,
            EventStat.source,
            EventStat.recorded_at_utc,
        ).where(
            EventStat.event_id.in_(event_ids),
            EventStat.category == "odds",
        )
    ).all()
    for eid, m_name, val, src, rec_at in rows:
        eid_i = int(eid)
        ko = event_kickoffs.get(eid_i)
        if ko is not None and rec_at is not None:
            ko_u = ko.replace(tzinfo=timezone.utc) if ko.tzinfo is None else ko
            rec_u = rec_at.replace(tzinfo=timezone.utc) if rec_at.tzinfo is None else rec_at
            if rec_u > ko_u:
                continue
        if not str(m_name).endswith("_line") and float(val) <= 1.0:
            continue
        out.setdefault(eid_i, {}).setdefault(str(src), {})[str(m_name)] = float(val)
    return out


def _extract_football_candidates(
    m_preds: dict[str, dict[str, Any]],
    ev_odds_by_src: dict[str, dict[str, float]],
    home_name: str,
    away_name: str,
) -> list[dict[str, Any]]:
    """Extrae selecciones de los 5 mercados usando un único bookmaker completo por grupo (No-Vig exacto)."""
    candidates: list[dict[str, Any]] = []
    ordered_sources = sorted(
        ev_odds_by_src.keys(),
        key=lambda s: ODDS_SOURCE_PRIORITY.get(s, 0),
        reverse=True,
    )

    def _process_group(
        market: str,
        items: list[tuple[str, str, float, str]],
        *,
        target_sum: float = 1.0,
    ) -> None:
        # Seleccionar la fuente de mayor prioridad que tenga TODOS los lados del mercado y vig válido
        chosen_src = "unknown"
        chosen_odds: list[float | None] = [None] * len(items)
        chosen_fair: list[float | None] = [None] * len(items)
        pinnacle_quote: dict[str, tuple[float, float]] = {}

        pin_map = ev_odds_by_src.get("oddspapi_pinnacle", {})
        if all(ok in pin_map for _, _, _, ok in items):
            pin_raw = [pin_map[ok] for _, _, _, ok in items]
            pin_fp, _ = remove_vig_proportional(pin_raw, target_sum=target_sum)
            if all(fp is not None for fp in pin_fp):
                for (_, _, _, ok), po, pfp in zip(items, pin_raw, pin_fp):
                    pinnacle_quote[ok] = (float(po), float(pfp))  # type: ignore[arg-type]

        for src in ordered_sources:
            src_map = ev_odds_by_src[src]
            if all(ok in src_map for _, _, _, ok in items):
                raw_o = [src_map[ok] for _, _, _, ok in items]
                fps, _ = remove_vig_proportional(raw_o, target_sum=target_sum)
                if all(fp is not None for fp in fps):
                    chosen_src = src
                    chosen_odds = [float(o) for o in raw_o]
                    chosen_fair = [float(fp) for fp in fps]  # type: ignore[arg-type]
                    break

        for (sel_key, sel_label, m_prob, ok), m_odd, fp in zip(items, chosen_odds, chosen_fair):
            src_quotes: dict[str, tuple[float, float]] = {}
            if chosen_src != "unknown" and m_odd is not None and fp is not None:
                src_quotes[chosen_src] = (float(m_odd), float(fp))
            if ok in pinnacle_quote:
                src_quotes["oddspapi_pinnacle"] = pinnacle_quote[ok]
            candidates.append(
                {
                    "market": market,
                    "selection": sel_key,
                    "selection_label": sel_label,
                    "odds_key": ok,
                    "odds_source": chosen_src,
                    "model_prob": float(m_prob),
                    "market_odds": float(m_odd) if m_odd is not None else None,
                    "market_fair_prob": float(fp) if fp is not None else None,
                    "source_quotes": src_quotes,
                }
            )

    if "1x2" in m_preds:
        p = m_preds["1x2"]
        _process_group(
            "1x2",
            [
                ("home", f"Gana {home_name}", p["home"], "odds_1x2_home"),
                ("draw", "Empate", p["draw"], "odds_1x2_draw"),
                ("away", f"Gana {away_name}", p["away"], "odds_1x2_away"),
            ],
        )
    if "double_chance" in m_preds or "1x2" in m_preds:
        dc = m_preds.get("double_chance")
        if dc is None:
            p1 = m_preds["1x2"]
            dc = {
                "1x": min(float(p1["home"]) + float(p1["draw"]), 0.9999),
                "12": min(float(p1["home"]) + float(p1["away"]), 0.9999),
                "2x": min(float(p1["draw"]) + float(p1["away"]), 0.9999),
            }
        _process_group(
            "double_chance",
            [
                ("1x", f"{home_name} o Empate (1X)", float(dc["1x"]), "odds_dc_1x"),
                ("12", f"{home_name} o {away_name} (12)", float(dc["12"]), "odds_dc_12"),
                ("2x", f"Empate o {away_name} (X2)", float(dc["2x"]), "odds_dc_2x"),
            ],
            target_sum=2.0,
        )
    if "dnb" in m_preds:
        p = m_preds["dnb"]
        _process_group(
            "dnb",
            [
                ("home", f"{home_name} (DNB)", p["home"], "odds_dnb_home"),
                ("away", f"{away_name} (DNB)", p["away"], "odds_dnb_away"),
            ],
        )
    if "btts" in m_preds:
        p = m_preds["btts"]
        _process_group(
            "btts",
            [
                ("yes", "Ambos anotan: Sí", p["yes"], "odds_btts_yes"),
                ("no", "Ambos anotan: No", p["no"], "odds_btts_no"),
            ],
        )
    if "total_goals" in m_preds:
        p = m_preds["total_goals"]
        for lbl, pkey, suf in (("1.5", "over_15", "15"), ("2.5", "over_25", "25"), ("3.5", "over_35", "35")):
            if pkey in p:
                ov = float(p[pkey])
                un = max(1.0 - ov, 1e-6)
                _process_group(
                    "total_goals",
                    [
                        (f"over_{suf}", f"Total + {lbl} goles", ov, f"odds_total_over_{suf}"),
                        (f"under_{suf}", f"Total - {lbl} goles", un, f"odds_total_under_{suf}"),
                    ],
                )
    for m_key, team_name, prefix in (("home_goals", home_name, "home"), ("away_goals", away_name, "away")):
        if m_key in m_preds:
            p = m_preds[m_key]
            for lbl, pkey, suf in (("0.5", "over_05", "05"), ("1.5", "over_15", "15"), ("2.5", "over_25", "25")):
                if pkey in p:
                    ov = float(p[pkey])
                    un = max(1.0 - ov, 1e-6)
                    _process_group(
                        m_key,
                        [
                            (f"over_{suf}", f"{team_name} + {lbl} goles", ov, f"odds_{prefix}_over_{suf}"),
                            (f"under_{suf}", f"{team_name} - {lbl} goles", un, f"odds_{prefix}_under_{suf}"),
                        ],
                    )
    return candidates


def _decode_nba_alt_line_token(tok: str) -> float | None:
    """Decodifica un token de línea alternativa (ej. 'm11_5' -> -11.5, 'p220_5' -> 220.5)."""
    s = str(tok or "").strip()
    if not s:
        return None
    if s == "0_0":
        return 0.0
    sign = 1.0
    if s.startswith("m"):
        sign = -1.0
        s = s[1:]
    elif s.startswith("p"):
        s = s[1:]
    try:
        return round(sign * float(s.replace("_", ".")), 1)
    except ValueError:
        return None


def _extract_nba_alt_pairs(
    smap: dict[str, float],
    prefix: str,
    side_a: str,
    side_b: str,
) -> list[tuple[float, str, str, float, float]]:
    """Extrae pares completos de cuotas alternativas (line, key_a, key_b, odds_a, odds_b)."""
    head = f"odds_{prefix}_alt_"
    suf_a = f"_{side_a}"
    suf_b = f"_{side_b}"
    out: list[tuple[float, str, str, float, float]] = []
    for k, va in smap.items():
        if not (k.startswith(head) and k.endswith(suf_a)):
            continue
        tok = k[len(head) : -len(suf_a)]
        kb = f"{head}{tok}{suf_b}"
        if kb not in smap:
            continue
        line = _decode_nba_alt_line_token(tok)
        if line is None:
            continue
        vb = float(smap[kb])
        if float(va) > 1.01 and vb > 1.01:
            out.append((line, k, kb, float(va), vb))
    out.sort(key=lambda x: x[0])
    return out


def _extract_nba_candidates(
    m_preds: dict[str, dict[str, Any]],
    ev_odds_by_src: dict[str, dict[str, float]],
    home_name: str,
    away_name: str,
    *,
    include_alt_lines: bool = True,
) -> list[dict[str, Any]]:
    """Extrae candidatos NBA usando BivariatePointsDist sobre líneas dinámicas de mercado."""
    if "points_dist" not in m_preds:
        return []

    dist = BivariatePointsDist.from_dict(m_preds["points_dist"])
    candidates: list[dict[str, Any]] = []
    ordered_sources = sorted(
        ev_odds_by_src.keys(),
        key=lambda s: ODDS_SOURCE_PRIORITY.get(s, 0),
        reverse=True,
    )
    pin_map = ev_odds_by_src.get("oddspapi_pinnacle", {})

    # 1. Winner (Moneyline)
    p_home, p_away = dist.prob_winner()
    w_src = "unknown"
    w_odds: list[float | None] = [None, None]
    w_fair: list[float | None] = [None, None]
    w_pin: dict[str, tuple[float, float]] = {}

    if "odds_winner_home" in pin_map and "odds_winner_away" in pin_map:
        p_raw = [pin_map["odds_winner_home"], pin_map["odds_winner_away"]]
        p_fp, _ = remove_vig_proportional(p_raw)
        if all(x is not None for x in p_fp):
            w_pin["odds_winner_home"] = (float(p_raw[0]), float(p_fp[0]))  # type: ignore[arg-type]
            w_pin["odds_winner_away"] = (float(p_raw[1]), float(p_fp[1]))  # type: ignore[arg-type]

    for src in ordered_sources:
        smap = ev_odds_by_src[src]
        if "odds_winner_home" in smap and "odds_winner_away" in smap:
            raw_o = [smap["odds_winner_home"], smap["odds_winner_away"]]
            fps, _ = remove_vig_proportional(raw_o)
            if all(x is not None for x in fps):
                w_src = src
                w_odds = [float(raw_o[0]), float(raw_o[1])]
                w_fair = [float(fps[0]), float(fps[1])]  # type: ignore[arg-type]
                break

    if w_src != "unknown":
        for (sel_k, sel_lbl, m_prob, ok), m_odd, fp in zip(
            [
                ("home", f"Gana {home_name}", p_home, "odds_winner_home"),
                ("away", f"Gana {away_name}", p_away, "odds_winner_away"),
            ],
            w_odds,
            w_fair,
        ):
            sq: dict[str, tuple[float, float]] = {w_src: (float(m_odd), float(fp))}  # type: ignore[arg-type]
            if ok in w_pin:
                sq["oddspapi_pinnacle"] = w_pin[ok]
            candidates.append(
                {
                    "market": "winner",
                    "selection": sel_k,
                    "selection_label": sel_lbl,
                    "odds_key": ok,
                    "odds_source": w_src,
                    "model_prob": float(m_prob),
                    "market_odds": float(m_odd),  # type: ignore[arg-type]
                    "market_fair_prob": float(fp),  # type: ignore[arg-type]
                    "source_quotes": sq,
                }
            )

    # 2. Spread (Hándicap de puntos — línea principal + líneas alternativas con corrección no-push)
    seen_spread_lines: set[float] = set()
    for src in ordered_sources:
        smap = ev_odds_by_src[src]
        spread_entries: list[tuple[float, str, str, float, float]] = []
        if all(k in smap for k in ("odds_spread_line", "odds_spread_home", "odds_spread_away")):
            spread_entries.append(
                (
                    round(float(smap["odds_spread_line"]), 1),
                    "odds_spread_home",
                    "odds_spread_away",
                    float(smap["odds_spread_home"]),
                    float(smap["odds_spread_away"]),
                )
            )
        if include_alt_lines:
            spread_entries.extend(_extract_nba_alt_pairs(smap, "spread", "home", "away"))
        if not spread_entries:
            continue

        pin_alt_map = (
            {
                ln: (oa, ob)
                for ln, _ka, _kb, oa, ob in _extract_nba_alt_pairs(pin_map, "spread", "home", "away")
            }
            if include_alt_lines
            else {}
        )
        if all(k in pin_map for k in ("odds_spread_line", "odds_spread_home", "odds_spread_away")):
            pin_alt_map[round(float(pin_map["odds_spread_line"]), 1)] = (
                float(pin_map["odds_spread_home"]),
                float(pin_map["odds_spread_away"]),
            )

        for line, kh, ka, oh, oa in spread_entries:
            if line in seen_spread_lines:
                continue
            raw_o = [oh, oa]
            fps, _ = remove_vig_proportional(raw_o)
            if any(x is None for x in fps):
                continue
            seen_spread_lines.add(line)

            pin_quotes: dict[str, tuple[float, float]] = {}
            if line in pin_alt_map:
                p_raw = list(pin_alt_map[line])
                p_fp, _ = remove_vig_proportional(p_raw)
                if all(x is not None for x in p_fp):
                    pin_quotes[kh] = (p_raw[0], float(p_fp[0]))  # type: ignore[arg-type]
                    pin_quotes[ka] = (p_raw[1], float(p_fp[1]))  # type: ignore[arg-type]

            sp_h = dist.prob_spread(line, side="home")
            sp_a = dist.prob_spread(line, side="away")
            away_line = round(-line, 1)
            for (sel_k, sel_lbl, m_prob, ok), m_odd, fp in zip(
                [
                    (f"home_{line:+.1f}", f"{home_name} {line:+.1f}", sp_h["p_win_no_push"], kh),
                    (f"away_{away_line:+.1f}", f"{away_name} {away_line:+.1f}", sp_a["p_win_no_push"], ka),
                ],
                raw_o,
                fps,
            ):
                sq = {src: (float(m_odd), float(fp))}  # type: ignore[arg-type]
                if ok in pin_quotes:
                    sq["oddspapi_pinnacle"] = pin_quotes[ok]
                candidates.append(
                    {
                        "market": "spread",
                        "selection": sel_k,
                        "selection_label": sel_lbl,
                        "odds_key": ok,
                        "odds_source": src,
                        "model_prob": float(m_prob),
                        "market_odds": float(m_odd),
                        "market_fair_prob": float(fp),  # type: ignore[arg-type]
                        "source_quotes": sq,
                    }
                )

    # 3. Totales (partido, local y visitante — línea principal + líneas alternativas)
    for mkt_name, prefix, team_lbl in (
        ("total_points", "total", ""),
        ("home_points", "home_pts", home_name),
        ("away_points", "away_pts", away_name),
    ):
        line_k = f"odds_{prefix}_line"
        ov_k = f"odds_{prefix}_over"
        un_k = f"odds_{prefix}_under"
        seen_tot_lines: set[float] = set()

        pin_tot_map = (
            {
                ln: (oa, ob)
                for ln, _ka, _kb, oa, ob in _extract_nba_alt_pairs(pin_map, prefix, "over", "under")
            }
            if include_alt_lines
            else {}
        )
        if all(k in pin_map for k in (line_k, ov_k, un_k)):
            pin_tot_map[round(float(pin_map[line_k]), 1)] = (
                float(pin_map[ov_k]),
                float(pin_map[un_k]),
            )

        for src in ordered_sources:
            smap = ev_odds_by_src[src]
            tot_entries: list[tuple[float, str, str, float, float]] = []
            if all(k in smap for k in (line_k, ov_k, un_k)):
                tot_entries.append(
                    (
                        round(float(smap[line_k]), 1),
                        ov_k,
                        un_k,
                        float(smap[ov_k]),
                        float(smap[un_k]),
                    )
                )
            if include_alt_lines:
                tot_entries.extend(_extract_nba_alt_pairs(smap, prefix, "over", "under"))
            if not tot_entries:
                continue

            for line, ko_ov, ko_un, o_ov, o_un in tot_entries:
                if line in seen_tot_lines:
                    continue
                raw_o = [o_ov, o_un]
                fps, _ = remove_vig_proportional(raw_o)
                if any(x is None for x in fps):
                    continue
                seen_tot_lines.add(line)

                pin_quotes = {}
                if line in pin_tot_map:
                    p_raw = list(pin_tot_map[line])
                    p_fp, _ = remove_vig_proportional(p_raw)
                    if all(x is not None for x in p_fp):
                        pin_quotes[ko_ov] = (p_raw[0], float(p_fp[0]))  # type: ignore[arg-type]
                        pin_quotes[ko_un] = (p_raw[1], float(p_fp[1]))  # type: ignore[arg-type]

                if mkt_name == "total_points":
                    probs = dist.prob_total(line)
                    ov_lbl = f"+ {line:.1f} pts"
                    un_lbl = f"- {line:.1f} pts"
                elif mkt_name == "home_points":
                    probs = dist.prob_team_points(line, team="home")
                    ov_lbl = f"{team_lbl} + {line:.1f} pts"
                    un_lbl = f"{team_lbl} - {line:.1f} pts"
                else:
                    probs = dist.prob_team_points(line, team="away")
                    ov_lbl = f"{team_lbl} + {line:.1f} pts"
                    un_lbl = f"{team_lbl} - {line:.1f} pts"

                for (sel_k, sel_lbl, m_prob, ok), m_odd, fp in zip(
                    [
                        (f"over_{line:.1f}", ov_lbl, probs["p_over_no_push"], ko_ov),
                        (f"under_{line:.1f}", un_lbl, probs["p_under_no_push"], ko_un),
                    ],
                    raw_o,
                    fps,
                ):
                    sq = {src: (float(m_odd), float(fp))}  # type: ignore[arg-type]
                    if ok in pin_quotes:
                        sq["oddspapi_pinnacle"] = pin_quotes[ok]
                    candidates.append(
                        {
                            "market": mkt_name,
                            "selection": sel_k,
                            "selection_label": sel_lbl,
                            "odds_key": ok,
                            "odds_source": src,
                            "model_prob": float(m_prob),
                            "market_odds": float(m_odd),
                            "market_fair_prob": float(fp),  # type: ignore[arg-type]
                            "source_quotes": sq,
                        }
                    )

    return candidates


def _current_bankroll_kelly(
    session: Session,
    initial_bankroll: float,
    *,
    sport_id: int | None = None,
) -> float:
    pick_stmt = select(PaperPick.pnl_kelly).where(
        PaperPick.status.in_(["won", "lost", "void"]),
        PaperPick.pnl_kelly.is_not(None),
    )
    combo_stmt = select(PaperCombo.pnl_kelly).where(
        PaperCombo.status.in_(["won", "lost", "void"]),
        PaperCombo.pnl_kelly.is_not(None),
    )
    if sport_id is not None:
        pick_stmt = pick_stmt.join(Event, Event.id == PaperPick.event_id).where(Event.sport_id == sport_id)
        combo_stmt = combo_stmt.where(PaperCombo.sport_id == sport_id)

    settled_pnls = session.scalars(pick_stmt).all()
    combo_pnls = session.scalars(combo_stmt).all()
    total_pnl = sum(float(x) for x in settled_pnls) + sum(float(x) for x in combo_pnls)
    return round(max(initial_bankroll + total_pnl, 0.0), 4)


def generate_and_seal_paper_picks(
    session: Session,
    *,
    sport_code: str = "football",
    days_ahead: int = 7,
    today: date | None = None,
    include_started: bool = False,
) -> dict[str, Any]:
    """Genera y sella picks pre-partido en `paper_picks` usando las 4 compuertas + Kelly 0.25x (máx 5%).

    Deduplica por `(event_id, market, selection)` en toda la tabla para no repetir picks entre
    distintos `model_run_id` diarios; en corridas sucesivas pre-partido solo actualiza `closing_odds`.
    """
    cfg = get_staking_config(sport_code)
    now_utc = datetime.now(timezone.utc)
    ref_today = today or now_utc.date()

    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return {"status": "sport_not_found", "picks_created": 0, "closing_updated": 0}

    latest_prod = session.scalar(
        select(ModelRun)
        .where(ModelRun.sport_id == sport.id, ModelRun.run_type == "production")
        .order_by(ModelRun.id.desc())
    )
    if latest_prod is None:
        return {"status": "no_production_run", "picks_created": 0, "closing_updated": 0}

    home_p = aliased(Participant)
    away_p = aliased(Participant)
    status_filter = ["scheduled", "finished"] if include_started else ["scheduled"]
    min_ev_date = (
        ref_today - timedelta(days=1) if (sport_code == "nba" and today is None) else ref_today
    )
    events = session.execute(
        select(
            Event.id,
            Event.event_date,
            Event.event_datetime_utc,
            Event.home_id,
            Event.away_id,
            home_p.canonical_name.label("home_name"),
            away_p.canonical_name.label("away_name"),
        )
        .join(home_p, home_p.id == Event.home_id)
        .join(away_p, away_p.id == Event.away_id)
        .where(
            Event.sport_id == sport.id,
            Event.status.in_(status_filter),
            Event.event_date >= min_ev_date,
            Event.event_date <= ref_today + timedelta(days=days_ahead),
        )
        .order_by(Event.event_date, Event.id)
    ).mappings().all()

    if not events:
        return {"status": "no_scheduled_events", "picks_created": 0, "closing_updated": 0, "context_adjusted": 0}

    ev_ids = [int(e["id"]) for e in events]
    pred_rows = session.scalars(
        select(Prediction).where(
            Prediction.model_run_id == latest_prod.id,
            Prediction.event_id.in_(ev_ids),
        )
    ).all()
    preds_by_ev: dict[int, dict[str, dict[str, Any]]] = {}
    for pr in pred_rows:
        preds_by_ev.setdefault(pr.event_id, {})[pr.market] = dict(pr.prediction_json)

    event_kickoffs = {int(e["id"]): e["event_datetime_utc"] for e in events}
    events_meta = {
        int(e["id"]): (
            e["event_datetime_utc"],
            int(e["home_id"]),
            int(e["away_id"]),
            str(e["home_name"]),
            str(e["away_name"]),
        )
        for e in events
    }
    odds_by_ev = _load_odds_by_source_for_events(session, event_kickoffs)
    context_risk_by_ev = _load_prematch_context_risk(session, events_meta, now_utc)

    # Deduplicación transversal a model_run_id (C1): nunca duplicar un pick en días consecutivos
    existing_rows = session.scalars(
        select(PaperPick).where(
            PaperPick.event_id.in_(ev_ids),
            PaperPick.status != "void_leakage",
        )
    ).all()
    existing_map: dict[tuple[int, str, str], PaperPick] = {
        (p.event_id, p.market, p.selection): p for p in existing_rows
    }

    current_bankroll = _current_bankroll_kelly(
        session, cfg["initial_bankroll_units"], sport_id=sport.id
    )
    picks_created = 0
    closing_updated = 0
    context_adjusted = 0
    events_with_picks = 0

    for ev in events:
        eid = int(ev["id"])
        kickoff = ev["event_datetime_utc"]
        started = False
        if kickoff is not None:
            if kickoff.tzinfo is None:
                kickoff = kickoff.replace(tzinfo=timezone.utc)
            if now_utc >= kickoff:
                started = True
                if not include_started:
                    # Nunca sellar picks nuevos ni alterar closing_odds después del pitazo inicial
                    continue
        elif today is None and ev["event_date"] <= now_utc.date():
            started = True
            if not include_started:
                continue

        m_preds = preds_by_ev.get(eid)
        ev_odds_by_src = odds_by_ev.get(eid)
        if not m_preds or not ev_odds_by_src:
            continue

        if sport_code == "nba":
            candidates = _extract_nba_candidates(
                m_preds,
                ev_odds_by_src,
                str(ev["home_name"]),
                str(ev["away_name"]),
                include_alt_lines=cfg["include_alt_lines"],
            )
        else:
            candidates = _extract_football_candidates(
                m_preds, ev_odds_by_src, str(ev["home_name"]), str(ev["away_name"])
            )

        # Actualizar closing_odds y modulación contextual solo pre-partido (nunca post-kickoff)
        ev_risk = context_risk_by_ev.get(eid, {})
        if not started:
            for cand in candidates:
                key = (eid, cand["market"], cand["selection"])
                if key not in existing_map:
                    continue
                ex = existing_map[key]
                if ex.status != "pending":
                    continue
                s_quotes = cand.get("source_quotes") or {}
                c_pair = s_quotes.get("oddspapi_pinnacle")
                c_src = "oddspapi_pinnacle"
                if c_pair is None and ex.odds_source in s_quotes:
                    c_pair = s_quotes[ex.odds_source]
                    c_src = ex.odds_source
                if c_pair is not None:
                    c_odd, c_fp = c_pair
                    if ex.closing_odds != round(c_odd, 4) or ex.closing_fair_prob != round(c_fp, 5):
                        ex.closing_odds = round(c_odd, 4)
                        ex.closing_fair_prob = round(c_fp, 5)
                        ex.closing_odds_source = c_src
                        closing_updated += 1

            # Recalibrar stake Kelly pre-partido si cambió el riesgo contextual en picks pendientes
            for (e_id, _mk, _sel), ex in existing_map.items():
                if e_id != eid or ex.status != "pending":
                    continue
                ctx_mult, ctx_note = compute_context_stake_adjustment(
                    ex.market, ex.selection, ev_risk, cfg
                )
                prev_mult = float(ex.context_multiplier if ex.context_multiplier is not None else 1.0)
                if abs(ctx_mult - prev_mult) > 1e-4 or (ctx_note != ex.context_note):
                    raw_k = compute_kelly_stake(
                        float(ex.model_prob),
                        float(ex.market_odds),
                        float(ex.bankroll_at_pick),
                        kelly_fraction=cfg["kelly_fraction"],
                        max_stake_pct=cfg["max_stake_pct"],
                        min_stake_units=cfg["min_stake_units"],
                        max_ev_for_kelly=cfg.get("max_ev_for_kelly"),
                        stake_step=cfg["stake_step_units"],
                        odds_b_floor=cfg.get("odds_b_floor"),
                        market_fair_prob=float(ex.market_fair_prob) if ex.market_fair_prob is not None else None,
                        bayesian_model_weight=cfg["bayesian_model_weight"],
                    )
                    if raw_k > 0:
                        adj_k = apply_integer_context_stake(
                            raw_k,
                            ctx_mult,
                            min_stake_units=cfg["min_stake_units"],
                            stake_step=cfg["stake_step_units"],
                        )
                        ex.stake_kelly = adj_k
                    ex.context_multiplier = ctx_mult
                    ex.context_note = ctx_note
                    if ctx_mult < 1.0:
                        context_adjusted += 1

        # Ventana máxima pre-salto inicial (ej. NBA <= 16h): evita sellar picks sobre líneas tempranas sin Injury Report
        max_hrs = cfg.get("max_hours_before_kickoff")
        too_early_to_seal = False
        if max_hrs is not None and not include_started and kickoff is not None:
            hrs_to_ko = (kickoff - now_utc).total_seconds() / 3600.0
            if hrs_to_ko > float(max_hrs):
                too_early_to_seal = True

        eligible: list[dict[str, Any]] = []
        if not too_early_to_seal:
            for cand in candidates:
                ok, _reason, ev_val, edge_val = evaluate_pick_eligibility(
                    cand["model_prob"],
                    cand["market_odds"],
                    cand["market_fair_prob"],
                    min_ev=cfg["min_ev"],
                    min_edge=cfg["min_edge"],
                    max_edge=cfg.get("max_edge"),
                    min_model_prob=cfg["min_model_prob"],
                    min_odds=cfg["min_odds"],
                    max_odds=cfg["max_odds"],
                    bayesian_model_weight=cfg["bayesian_model_weight"],
                    min_ev_post=cfg.get("min_ev_post"),
                )
                if not (ok and ev_val is not None):
                    continue
                blocked_ctx, _block_reason = is_pick_blocked_by_context(
                    cand["market"], cand["selection"], ev_risk, cfg
                )
                if blocked_ctx:
                    continue
                raw_stake_k = compute_kelly_stake(
                    cand["model_prob"],
                    float(cand["market_odds"]),
                    current_bankroll,
                    kelly_fraction=cfg["kelly_fraction"],
                    max_stake_pct=cfg["max_stake_pct"],
                    min_stake_units=cfg["min_stake_units"],
                    max_ev_for_kelly=cfg.get("max_ev_for_kelly"),
                    stake_step=cfg["stake_step_units"],
                    odds_b_floor=cfg.get("odds_b_floor"),
                    market_fair_prob=cand["market_fair_prob"],
                    bayesian_model_weight=cfg["bayesian_model_weight"],
                )
                if raw_stake_k <= 0:
                    continue
                ctx_mult, ctx_note = compute_context_stake_adjustment(
                    cand["market"], cand["selection"], ev_risk, cfg
                )
                stake_k = apply_integer_context_stake(
                    raw_stake_k,
                    ctx_mult,
                    min_stake_units=cfg["min_stake_units"],
                    stake_step=cfg["stake_step_units"],
                )
                cand["ev"] = ev_val
                cand["edge"] = edge_val
                cand["stake_kelly"] = stake_k
                cand["context_multiplier"] = ctx_mult
                cand["context_note"] = ctx_note
                eligible.append(cand)

        existing_ev_picks = [p for (e_id, _, _), p in existing_map.items() if e_id == eid]
        selected_cands = select_non_overlapping_event_picks(
            eligible,
            existing_picks=existing_ev_picks,
            max_picks_per_event=cfg["max_picks_per_event"],
            deduplicate_overlaps=cfg["deduplicate_overlapping_markets"],
            bayesian_model_weight=cfg["bayesian_model_weight"],
        )

        # Presupuesto correlacionado por partido: descontar lo ya sellado y acotar nuevos picks
        ev_cap = compute_effective_event_stake_cap(
            current_bankroll,
            max_event_stake_units=cfg.get("max_event_stake_units"),
            max_event_stake_pct=cfg.get("max_event_stake_pct"),
        )
        if ev_cap is not None and selected_cands:
            existing_ev_stake = sum(float(p.stake_kelly or 0.0) for p in existing_ev_picks)
            rem_cap = round(max(0.0, ev_cap - existing_ev_stake), 4)
            ordered_new = sorted(
                selected_cands,
                key=lambda c: _pick_sort_key(c, bayesian_model_weight=cfg["bayesian_model_weight"]),
            )
            capped_map = apply_event_stake_cap(
                [((c["market"], c["selection"]), float(c["stake_kelly"])) for c in ordered_new],
                cap_units=rem_cap,
                stake_step=cfg["stake_step_units"],
                min_stake_units=cfg["min_stake_units"],
            ) if rem_cap >= cfg["min_stake_units"] - 1e-9 else {}
            filtered_selected: list[dict[str, Any]] = []
            for c in ordered_new:
                ckey = (c["market"], c["selection"])
                if ckey in capped_map and capped_map[ckey] >= cfg["min_stake_units"] - 1e-9:
                    c["stake_kelly"] = capped_map[ckey]
                    filtered_selected.append(c)
            selected_cands = filtered_selected

        ev_had_pick = len(existing_ev_picks) > 0
        for cand in selected_cands:
            key = (eid, cand["market"], cand["selection"])
            if key in existing_map:
                ev_had_pick = True
                continue
            ctx_mult = float(cand["context_multiplier"])
            ctx_note = cand["context_note"]
            stake_k = float(cand["stake_kelly"])
            if ctx_mult < 1.0:
                context_adjusted += 1

            c_pair = (cand.get("source_quotes") or {}).get("oddspapi_pinnacle")
            c_odd = c_pair[0] if c_pair else float(cand["market_odds"])
            c_fp = c_pair[1] if c_pair else cand["market_fair_prob"]
            c_src = "oddspapi_pinnacle" if c_pair else cand["odds_source"]

            pick = PaperPick(
                event_id=eid,
                model_run_id=latest_prod.id,
                market=cand["market"],
                selection=cand["selection"],
                selection_label=cand["selection_label"],
                odds_key=cand["odds_key"],
                odds_source=cand["odds_source"],
                model_prob=round(cand["model_prob"], 5),
                market_odds=round(float(cand["market_odds"]), 4),
                market_fair_prob=round(float(cand["market_fair_prob"]), 5)
                if cand["market_fair_prob"] is not None
                else None,
                edge=cand["edge"],
                ev=cand["ev"],
                stake_kelly=stake_k,
                stake_flat=cfg["flat_stake_units"],
                context_multiplier=ctx_mult,
                context_note=ctx_note,
                bankroll_at_pick=current_bankroll,
                closing_odds=round(float(c_odd), 4),
                closing_fair_prob=round(float(c_fp), 5) if c_fp is not None else None,
                closing_odds_source=c_src,
                status="pending",
                created_at_utc=now_utc,
            )
            session.add(pick)
            existing_map[key] = pick
            picks_created += 1
            ev_had_pick = True

        if ev_had_pick:
            events_with_picks += 1

    session.commit()
    if cfg.get("seal_combos_enabled", True):
        combos_res = generate_and_seal_paper_combos(
            session,
            sport_code=sport_code,
            days_ahead=days_ahead,
            today=ref_today,
            include_started=include_started,
        )
    else:
        combos_res = {"status": "disabled_for_sport", "combos_created": 0}
    return {
        "status": "ok",
        "model_run_id": latest_prod.id,
        "bankroll_kelly": current_bankroll,
        "events_checked": len(events),
        "events_with_picks": events_with_picks,
        "picks_created": picks_created,
        "combos_created": int(combos_res.get("combos_created", 0)),
        "closing_updated": closing_updated,
        "context_adjusted": context_adjusted,
    }


def generate_and_seal_paper_combos(
    session: Session,
    *,
    sport_code: str = "football",
    days_ahead: int = 7,
    today: date | None = None,
    max_combos_per_day: int = 3,
    include_started: bool = False,
) -> dict[str, Any]:
    """Sella hasta `max_combos_per_day` combinadas dobles (2 partidos, cuotas reales) por día en `paper_combos`.

    Garantías:
    - Cero fuga temporal: solo combina eventos pre-kickoff (`now_utc < kickoff`) y guarda `earliest_kickoff_utc`.
    - Deduplicación estricta por `combo_key` canónico (nunca duplica combinadas entre corridas diarias).
    - Solo sella dobles con cuotas reales verificables de mercado (no inventa cuotas de Bet Builder SGP).
    """
    cfg = get_staking_config(sport_code)
    if not cfg.get("seal_combos_enabled", True):
        return {"status": "disabled_for_sport", "combos_created": 0}
    now_utc = datetime.now(timezone.utc)
    ref_today = today or now_utc.date()

    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return {"status": "sport_not_found", "combos_created": 0}

    latest_prod = session.scalar(
        select(ModelRun)
        .where(ModelRun.sport_id == sport.id, ModelRun.run_type == "production")
        .order_by(ModelRun.id.desc())
    )
    if latest_prod is None:
        return {"status": "no_production_run", "combos_created": 0}

    home_p = aliased(Participant)
    away_p = aliased(Participant)
    min_combo_date = (
        ref_today - timedelta(days=1) if (sport_code == "nba" and today is None) else ref_today
    )
    rows = session.execute(
        select(
            PaperPick,
            Event.event_date,
            Event.event_datetime_utc,
            Event.status.label("event_status"),
            League.name.label("league_name"),
            home_p.canonical_name.label("home_name"),
            away_p.canonical_name.label("away_name"),
        )
        .join(Event, Event.id == PaperPick.event_id)
        .join(League, League.id == Event.league_id)
        .join(home_p, home_p.id == Event.home_id)
        .join(away_p, away_p.id == Event.away_id)
        .where(
            Event.sport_id == sport.id,
            PaperPick.status == "pending",
            Event.event_date >= min_combo_date,
            Event.event_date <= ref_today + timedelta(days=days_ahead),
        )
        .order_by(Event.event_date.asc(), Event.id.asc(), PaperPick.id.asc())
    ).all()

    if not rows:
        return {"status": "no_pending_picks", "combos_created": 0}

    by_day: dict[date, list[dict[str, Any]]] = {}
    ko_by_event: dict[int, datetime | None] = {}
    date_by_event: dict[int, date] = {}
    for pk, ev_date, ev_dt, ev_status, lg_name, h_name, a_name in rows:
        if not include_started and ev_status != "scheduled":
            continue
        ko_u: datetime | None = None
        if ev_dt is not None:
            ko_u = ev_dt.replace(tzinfo=timezone.utc) if ev_dt.tzinfo is None else ev_dt.astimezone(timezone.utc)
            if not include_started and now_utc >= ko_u:
                continue
        elif not include_started and today is None and ev_date <= now_utc.date():
            continue

        eid = int(pk.event_id)
        ko_by_event[eid] = ko_u
        date_by_event[eid] = ev_date
        by_day.setdefault(ev_date, []).append(
            {
                "event_id": eid,
                "event_date": ev_date.isoformat(),
                "league_name": str(lg_name),
                "match": f"{h_name} vs {a_name}",
                "market": pk.market,
                "market_label": MARKET_LABELS.get(pk.market, pk.market),
                "selection": pk.selection,
                "selection_label": pk.selection_label,
                "odds_source": pk.odds_source,
                "model_prob": float(pk.model_prob),
                "market_odds": float(pk.market_odds),
                "market_fair_prob": float(pk.market_fair_prob) if pk.market_fair_prob is not None else None,
                "ev": float(pk.ev),
                "stake_kelly": float(pk.stake_kelly),
                "context_multiplier": float(pk.context_multiplier if pk.context_multiplier is not None else 1.0),
                "status": pk.status,
            }
        )

    existing_keys = set(
        session.scalars(
            select(PaperCombo.combo_key).where(PaperCombo.sport_id == sport.id)
        ).all()
    )
    current_bankroll = _current_bankroll_kelly(
        session, cfg["initial_bankroll_units"], sport_id=sport.id
    )
    combos_created = 0

    for day_date in sorted(by_day.keys()):
        day_picks = by_day[day_date]
        suggested = build_suggested_parlays(
            day_picks,
            max_combos=max_combos_per_day,
            max_appearances_per_event=1,
            kelly_fraction=cfg["kelly_fraction"],
            sport_code=sport_code,
        )
        if len(suggested) < min(2, max_combos_per_day):
            suggested = build_suggested_parlays(
                day_picks,
                max_combos=max_combos_per_day,
                max_appearances_per_event=2,
                kelly_fraction=cfg["kelly_fraction"],
                sport_code=sport_code,
            )

        for cb in suggested[:max_combos_per_day]:
            legs = cb.get("legs") or []
            if len(legs) != 2:
                continue
            leg_keys = sorted(
                f"{int(lg['event_id'])}:{lg['market']}:{lg['selection']}" for lg in legs
            )
            combo_key = "parlay_2:" + "|".join(leg_keys)
            if combo_key in existing_keys:
                continue

            kos = [ko_by_event.get(int(lg["event_id"])) for lg in legs]
            valid_kos = [k for k in kos if k is not None]
            earliest_ko = min(valid_kos) if valid_kos else None
            ev_dates = [date_by_event.get(int(lg["event_id"]), day_date) for lg in legs]
            settle_date = max(ev_dates)

            label = " + ".join(
                f"{lg['match']} ({lg['selection_label']})" for lg in legs
            )[:280]
            legs_payload = [
                {
                    "event_id": int(lg["event_id"]),
                    "event_date": str(lg.get("event_date") or day_date.isoformat()),
                    "league_name": str(lg.get("league_name") or ""),
                    "match": str(lg.get("match") or ""),
                    "market": str(lg["market"]),
                    "market_label": str(lg.get("market_label") or lg["market"]),
                    "selection": str(lg["selection"]),
                    "selection_label": str(lg.get("selection_label") or lg["selection"]),
                    "model_prob": round(float(lg["model_prob"]), 4),
                    "market_odds": round(float(lg["market_odds"]), 4),
                }
                for lg in legs
            ]

            combo_row = PaperCombo(
                sport_id=sport.id,
                model_run_id=latest_prod.id,
                combo_type="parlay_2",
                combo_key=combo_key,
                event_date=settle_date,
                earliest_kickoff_utc=earliest_ko,
                profile=str(cb.get("profile") or "Doble Equilibrada"),
                label=label,
                legs_json=legs_payload,
                joint_prob=round(float(cb["joint_prob"]), 5),
                combined_odds=round(float(cb["combined_odds"]), 4),
                fair_odds=round(float(cb["fair_odds"]), 3) if cb.get("fair_odds") else None,
                ev=round(float(cb["ev"]), 4),
                edge=round(float(cb["edge"]), 4) if cb.get("edge") is not None else None,
                stake_kelly=round(
                    max(float(cb.get("stake_units") or cfg["min_stake_units"]), cfg["min_stake_units"]),
                    2,
                ),
                stake_flat=cfg["flat_stake_units"],
                bankroll_at_pick=current_bankroll,
                status="pending",
                created_at_utc=now_utc,
            )
            session.add(combo_row)
            existing_keys.add(combo_key)
            combos_created += 1

    if combos_created > 0:
        session.commit()
    return {"status": "ok", "combos_created": combos_created}


def _closing_group_for_pick(market: str, selection: str) -> tuple[str, list[str]] | None:
    """Devuelve `(odds_key_objetivo, lista_completa_odds_keys_del_mercado)` para no-vig exacto."""
    if market == "1x2" and selection in ("home", "draw", "away"):
        return f"odds_1x2_{selection}", ["odds_1x2_home", "odds_1x2_draw", "odds_1x2_away"]
    if market == "double_chance" and selection in ("1x", "12", "2x"):
        return f"odds_dc_{selection}", ["odds_dc_1x", "odds_dc_12", "odds_dc_2x"]
    if market == "dnb" and selection in ("home", "away"):
        return f"odds_dnb_{selection}", ["odds_dnb_home", "odds_dnb_away"]
    if market == "btts" and selection in ("yes", "no"):
        return f"odds_btts_{selection}", ["odds_btts_yes", "odds_btts_no"]
    if market == "total_goals" and (selection.startswith("over_") or selection.startswith("under_")):
        suf = selection.split("_", 1)[1]
        return f"odds_total_{selection}", [f"odds_total_over_{suf}", f"odds_total_under_{suf}"]
    if market == "home_goals" and (selection.startswith("over_") or selection.startswith("under_")):
        suf = selection.split("_", 1)[1]
        return f"odds_home_{selection}", [f"odds_home_over_{suf}", f"odds_home_under_{suf}"]
    if market == "away_goals" and (selection.startswith("over_") or selection.startswith("under_")):
        suf = selection.split("_", 1)[1]
        return f"odds_away_{selection}", [f"odds_away_over_{suf}", f"odds_away_under_{suf}"]
    if market == "winner" and selection in ("home", "away"):
        return f"odds_winner_{selection}", ["odds_winner_home", "odds_winner_away"]
    if market == "spread" and (selection.startswith("home_") or selection.startswith("away_")):
        side = selection.split("_", 1)[0]
        return f"odds_spread_{side}", ["odds_spread_home", "odds_spread_away"]
    if market == "total_points" and (selection.startswith("over_") or selection.startswith("under_")):
        side = selection.split("_", 1)[0]
        return f"odds_total_{side}", ["odds_total_over", "odds_total_under"]
    if market == "home_points" and (selection.startswith("over_") or selection.startswith("under_")):
        side = selection.split("_", 1)[0]
        return f"odds_home_pts_{side}", ["odds_home_pts_over", "odds_home_pts_under"]
    if market == "away_points" and (selection.startswith("over_") or selection.startswith("under_")):
        side = selection.split("_", 1)[0]
        return f"odds_away_pts_{side}", ["odds_away_pts_over", "odds_away_pts_under"]
    return None


def _closing_line_requirement_for_pick(market: str, selection: str) -> tuple[str, float] | None:
    """Devuelve `(line_key, expected_home_or_total_line)` para mercados NBA con línea dinámica."""
    try:
        if market == "spread" and (selection.startswith("home_") or selection.startswith("away_")):
            side, line_s = selection.split("_", 1)
            line_v = float(line_s)
            home_line = line_v if side == "home" else -line_v
            return "odds_spread_line", round(home_line, 1)
        if market == "total_points" and (selection.startswith("over_") or selection.startswith("under_")):
            return "odds_total_line", round(float(selection.split("_", 1)[1]), 1)
        if market == "home_points" and (selection.startswith("over_") or selection.startswith("under_")):
            return "odds_home_pts_line", round(float(selection.split("_", 1)[1]), 1)
        if market == "away_points" and (selection.startswith("over_") or selection.startswith("under_")):
            return "odds_away_pts_line", round(float(selection.split("_", 1)[1]), 1)
    except ValueError:
        return None
    return None


def find_imminent_pending_pick_events(
    session: Session,
    *,
    sport_code: str = "football",
    window_minutes: int | None = 180,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Lista eventos `scheduled` con picks `pending` cuyo inicio es futuro (y dentro de `window_minutes`)."""
    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return []
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    max_ko = now + timedelta(minutes=window_minutes) if window_minutes is not None else None

    rows = session.execute(
        select(
            Event.id,
            Event.event_date,
            Event.event_datetime_utc,
            League.code.label("league_code"),
        )
        .join(League, League.id == Event.league_id)
        .join(PaperPick, PaperPick.event_id == Event.id)
        .where(
            Event.sport_id == sport.id,
            Event.status == "scheduled",
            PaperPick.status == "pending",
        )
        .distinct()
        .order_by(Event.event_datetime_utc, Event.id)
    ).mappings().all()

    out: list[dict[str, Any]] = []
    for r in rows:
        ko = r["event_datetime_utc"]
        if ko is None:
            continue
        ko_u = ko.replace(tzinfo=timezone.utc) if ko.tzinfo is None else ko.astimezone(timezone.utc)
        if ko_u <= now:
            continue
        if max_ko is not None and ko_u > max_ko:
            continue
        out.append(
            {
                "event_id": int(r["id"]),
                "event_date": r["event_date"],
                "event_datetime_utc": ko_u,
                "league_code": str(r["league_code"]),
                "minutes_to_kickoff": round((ko_u - now).total_seconds() / 60.0, 1),
            }
        )
    return out


_NBA_DEFAULT_SIGMAS: dict[str, float] = {
    "spread": 14.60,
    "total_points": 18.97,
    "home_points": 12.10,
    "away_points": 11.84,
}


def _load_nba_sigmas_for_events(
    session: Session,
    event_ids: list[int],
) -> dict[int, dict[str, float]]:
    """Carga las desviaciones estándar de `points_dist` del último ModelRun por evento NBA."""
    if not event_ids:
        return {}
    rows = session.execute(
        select(Prediction.event_id, Prediction.prediction_json)
        .where(
            Prediction.event_id.in_(event_ids),
            Prediction.market == "points_dist",
        )
        .order_by(Prediction.model_run_id.asc(), Prediction.id.asc())
    ).all()
    out: dict[int, dict[str, float]] = {}
    for eid, payload in rows:
        if not isinstance(payload, dict):
            continue
        try:
            dist = BivariatePointsDist.from_dict(payload)
            out[int(eid)] = {
                "spread": dist.sigma_margin,
                "total_points": dist.sigma_total,
                "home_points": dist.sigma_home,
                "away_points": dist.sigma_away,
            }
        except Exception:  # noqa: BLE001
            continue
    return out


def _nba_alt_spec_for_market(market: str) -> tuple[str, str, str] | None:
    """Devuelve `(alt_prefix, side_a, side_b)` para buscar líneas alternativas NBA en `event_stats`."""
    return {
        "spread": ("spread", "home", "away"),
        "total_points": ("total", "over", "under"),
        "home_points": ("home_pts", "over", "under"),
        "away_points": ("away_pts", "over", "under"),
    }.get(market)


def _match_closing_for_pick_source(
    pk: PaperPick,
    src: str,
    s_map: dict[str, float],
    target_key: str,
    group_keys: list[str],
    target_sum: float,
    line_req: tuple[str, float] | None,
    ev_sigmas: dict[str, float] | None = None,
) -> tuple[float, float, str] | None:
    """Resuelve `(closing_odds, closing_fair_prob, closing_source)` para una casa concreta.

    Para mercados NBA con línea dinámica:
    1. Si la línea exacta coincide con la línea principal o una línea alternativa, usa las cuotas reales.
    2. Si la línea principal se movió en puntos (`<= 15 pts`), proyecta la probabilidad justa de cierre
       a la línea original del pick mediante distribución Gaussiana (`{src}_line_adj`).
    """
    if line_req is None:
        if all(k in s_map for k in group_keys):
            raw_vals = [float(s_map[k]) for k in group_keys]
            fps, _ = remove_vig_proportional(raw_vals, target_sum=target_sum)
            if all(fp is not None for fp in fps):
                idx = group_keys.index(target_key)
                return float(raw_vals[idx]), float(fps[idx]), src  # type: ignore[arg-type]
        return None

    lk, expected_line = line_req

    # Nivel 1A: línea principal coincide exactamente con la del pick
    if (
        lk in s_map
        and abs(round(float(s_map[lk]), 1) - expected_line) <= 1e-3
        and all(k in s_map for k in group_keys)
    ):
        raw_vals = [float(s_map[k]) for k in group_keys]
        fps, _ = remove_vig_proportional(raw_vals, target_sum=target_sum)
        if all(fp is not None for fp in fps):
            idx = group_keys.index(target_key)
            return float(raw_vals[idx]), float(fps[idx]), src  # type: ignore[arg-type]

    # Nivel 1B: línea exacta disponible en cuotas alternativas NBA
    alt_spec = _nba_alt_spec_for_market(pk.market)
    if alt_spec is not None:
        prefix, side_a, side_b = alt_spec
        sel_side = pk.selection.split("_", 1)[0]
        for alt_line, _ka, _kb, oa, ob in _extract_nba_alt_pairs(s_map, prefix, side_a, side_b):
            if abs(round(alt_line, 1) - expected_line) <= 1e-3:
                fps, _ = remove_vig_proportional([oa, ob], target_sum=1.0)
                if all(fp is not None for fp in fps):
                    idx = 0 if sel_side == side_a else 1
                    return float([oa, ob][idx]), float(fps[idx]), src  # type: ignore[arg-type]

    # Nivel 2: línea principal movida en puntos -> proyección Gaussiana a la línea original del pick
    if lk in s_map and all(k in s_map for k in group_keys):
        closing_line = round(float(s_map[lk]), 1)
        if abs(closing_line - expected_line) <= 15.0:
            raw_vals = [float(s_map[k]) for k in group_keys]
            fps, overround = remove_vig_proportional(raw_vals, target_sum=1.0)
            if all(fp is not None for fp in fps) and overround is not None and overround > 0:
                sigma = float(
                    (ev_sigmas or {}).get(pk.market, _NBA_DEFAULT_SIGMAS.get(pk.market, 14.6))
                )
                sel_side = pk.selection.split("_", 1)[0]
                if pk.market == "spread":
                    # Home cubre si M > -home_line; group_keys[0] es odds_spread_home
                    proj = project_normal_line_prob(
                        closing_threshold=-closing_line,
                        p_over_at_closing=float(fps[0]),  # type: ignore[arg-type]
                        target_threshold=-expected_line,
                        sigma=sigma,
                    )
                    p_pick = proj["p_over_no_push"] if sel_side == "home" else proj["p_under_no_push"]
                else:
                    # group_keys[0] es odds_*_over
                    proj = project_normal_line_prob(
                        closing_threshold=closing_line,
                        p_over_at_closing=float(fps[0]),  # type: ignore[arg-type]
                        target_threshold=expected_line,
                        sigma=sigma,
                    )
                    p_pick = proj["p_over_no_push"] if sel_side == "over" else proj["p_under_no_push"]

                if 0.03 <= p_pick <= 0.97:
                    adj_odds = max(1.02, 1.0 / (p_pick * float(overround)))
                    return float(adj_odds), float(p_pick), f"{src}_line_adj"

    return None


def refresh_closing_odds_for_pending_picks(
    session: Session,
    *,
    sport_code: str = "football",
    window_minutes: int | None = 180,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Actualiza únicamente `closing_odds`, `closing_fair_prob` y `closing_odds_source` en picks pendientes pre-kickoff.

    Garantías:
    - Cero fuga temporal: omite eventos ya iniciados (`now_utc >= kickoff`) y cuotas con `recorded_at_utc > kickoff`.
    - Inmutabilidad del pick sellado: nunca modifica `market_odds`, `stake_kelly`, ni crea picks nuevos.
    - Prioridad de cierre: `oddspapi_pinnacle` -> `pick.odds_source` -> mayor prioridad disponible.
    """
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    imminent = find_imminent_pending_pick_events(
        session,
        sport_code=sport_code,
        window_minutes=window_minutes,
        now_utc=now,
    )
    if not imminent:
        return {
            "status": "no_imminent_pending_picks",
            "events_checked": 0,
            "picks_checked": 0,
            "closing_updated": 0,
        }

    ev_ids = [ev["event_id"] for ev in imminent]
    kickoffs = {ev["event_id"]: ev["event_datetime_utc"] for ev in imminent}
    odds_by_ev = _load_odds_by_source_for_events(session, kickoffs)
    nba_sigmas_by_ev = _load_nba_sigmas_for_events(session, ev_ids) if sport_code == "nba" else {}

    pending_picks = list(
        session.scalars(
            select(PaperPick).where(
                PaperPick.event_id.in_(ev_ids),
                PaperPick.status == "pending",
            )
        ).all()
    )

    closing_updated = 0
    for pk in pending_picks:
        ev_odds = odds_by_ev.get(int(pk.event_id))
        if not ev_odds:
            continue
        grp = _closing_group_for_pick(pk.market, pk.selection)
        if grp is None:
            continue
        target_key, group_keys = grp

        # Orden de preferencia: Pinnacle -> misma casa del pick -> resto por ODDS_SOURCE_PRIORITY
        ordered_all = sorted(
            ev_odds.keys(),
            key=lambda s: ODDS_SOURCE_PRIORITY.get(s, 0),
            reverse=True,
        )
        preferred: list[str] = []
        for cand_src in ("oddspapi_pinnacle", pk.odds_source, *ordered_all):
            if cand_src and cand_src in ev_odds and cand_src not in preferred:
                preferred.append(cand_src)

        chosen_pair: tuple[float, float, str] | None = None
        target_sum = 2.0 if pk.market == "double_chance" else 1.0
        line_req = _closing_line_requirement_for_pick(pk.market, pk.selection)
        ev_sigmas = nba_sigmas_by_ev.get(int(pk.event_id))
        for src in preferred:
            matched = _match_closing_for_pick_source(
                pk,
                src,
                ev_odds[src],
                target_key,
                group_keys,
                target_sum,
                line_req,
                ev_sigmas=ev_sigmas,
            )
            if matched is not None:
                chosen_pair = matched
                break

        if chosen_pair is None:
            continue

        c_odd, c_fp, c_src = chosen_pair
        r_odd = round(c_odd, 4)
        r_fp = round(c_fp, 5)
        if (
            pk.closing_odds != r_odd
            or pk.closing_fair_prob != r_fp
            or pk.closing_odds_source != c_src
        ):
            pk.closing_odds = r_odd
            pk.closing_fair_prob = r_fp
            pk.closing_odds_source = c_src
            closing_updated += 1

    if closing_updated > 0:
        session.commit()

    return {
        "status": "ok",
        "events_checked": len(imminent),
        "picks_checked": len(pending_picks),
        "closing_updated": closing_updated,
    }


def settle_outcome_football(market: str, selection: str, home_score: int, away_score: int) -> str:
    """Liquida un pick de fútbol dado el marcador final: 'won', 'lost' o 'void'."""
    total = home_score + away_score
    if market == "1x2":
        if selection == "home":
            return "won" if home_score > away_score else "lost"
        if selection == "draw":
            return "won" if home_score == away_score else "lost"
        if selection == "away":
            return "won" if away_score > home_score else "lost"
    elif market == "double_chance":
        if selection == "1x":
            return "won" if home_score >= away_score else "lost"
        if selection == "2x":
            return "won" if away_score >= home_score else "lost"
        if selection == "12":
            return "won" if home_score != away_score else "lost"
    elif market == "dnb":
        if home_score == away_score:
            return "void"
        if selection == "home":
            return "won" if home_score > away_score else "lost"
        if selection == "away":
            return "won" if away_score > home_score else "lost"
    elif market == "btts":
        both = home_score > 0 and away_score > 0
        if selection == "yes":
            return "won" if both else "lost"
        if selection == "no":
            return "won" if not both else "lost"
    elif market in {"total_goals", "home_goals", "away_goals"}:
        val = total if market == "total_goals" else (home_score if market == "home_goals" else away_score)
        direction, _, line_code = selection.partition("_")
        line_map = {"05": 0.5, "15": 1.5, "25": 2.5, "35": 3.5, "45": 4.5}
        line = line_map.get(line_code)
        if line is not None:
            if direction == "over":
                return "won" if val > line else "lost"
            if direction == "under":
                return "won" if val < line else "lost"
    return "void"


def settle_outcome_nba(market: str, selection: str, home_score: int, away_score: int) -> str:
    """Liquida un pick NBA dado el marcador final (incluye OT y push -> 'void')."""
    if market == "winner":
        if home_score == away_score:
            return "void"
        if selection == "home":
            return "won" if home_score > away_score else "lost"
        if selection == "away":
            return "won" if away_score > home_score else "lost"
        return "void"

    if market == "spread":
        side, _, line_str = selection.partition("_")
        try:
            line = float(line_str)
        except ValueError:
            return "void"
        if side == "home":
            diff = (home_score - away_score) + line
        elif side == "away":
            diff = (away_score - home_score) + line
        else:
            return "void"
        if abs(diff) < 1e-6:
            return "void"
        return "won" if diff > 0.0 else "lost"

    if market in {"total_points", "home_points", "away_points"}:
        direction, _, line_str = selection.partition("_")
        try:
            line = float(line_str)
        except ValueError:
            return "void"
        val = (
            home_score + away_score
            if market == "total_points"
            else (home_score if market == "home_points" else away_score)
        )
        if abs(val - line) < 1e-6:
            return "void"
        if direction == "over":
            return "won" if val > line else "lost"
        if direction == "under":
            return "won" if val < line else "lost"
    return "void"


def settle_outcome(
    sport_code: str,
    market: str,
    selection: str,
    home_score: int,
    away_score: int,
) -> str:
    """Despacha liquidación exacta por deporte."""
    if sport_code == "nba" or market in {"winner", "spread", "total_points", "home_points", "away_points"}:
        return settle_outcome_nba(market, selection, home_score, away_score)
    return settle_outcome_football(market, selection, home_score, away_score)


def settle_paper_picks(session: Session, *, sport_code: str = "football") -> dict[str, Any]:
    """Liquida todos los picks `pending` cuyos partidos ya terminaron en SQLite."""
    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return {"settled": 0, "won": 0, "lost": 0, "void": 0, "rejected_leakage": 0}

    rows = session.execute(
        select(PaperPick, Event)
        .join(Event, Event.id == PaperPick.event_id)
        .where(
            Event.sport_id == sport.id,
            PaperPick.status == "pending",
            Event.status == "finished",
            Event.home_score.is_not(None),
            Event.away_score.is_not(None),
        )
    ).all()

    # Cargar timestamps de predicciones para detectar cualquier fuga temporal también en Prediction
    ev_ids_pending = list({pk.event_id for pk, _ in rows})
    pred_ts_map: dict[tuple[int, int, str], datetime] = {}
    if ev_ids_pending:
        for pr in session.scalars(select(Prediction).where(Prediction.event_id.in_(ev_ids_pending))).all():
            pred_ts_map[(pr.event_id, pr.model_run_id, pr.market)] = pr.created_at_utc

    now_utc = datetime.now(timezone.utc)
    counts = {"settled": 0, "won": 0, "lost": 0, "void": 0, "rejected_leakage": 0}

    for pick, ev in rows:
        created = pick.created_at_utc
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        pred_ts = pred_ts_map.get((pick.event_id, pick.model_run_id, pick.market))
        if pred_ts is not None and pred_ts.tzinfo is None:
            pred_ts = pred_ts.replace(tzinfo=timezone.utc)

        is_leaked = False
        if ev.event_datetime_utc is not None:
            ko = ev.event_datetime_utc
            if ko.tzinfo is None:
                ko = ko.replace(tzinfo=timezone.utc)
            if created > ko or (pred_ts is not None and pred_ts > ko):
                is_leaked = True
        elif created.date() > ev.event_date or (pred_ts is not None and pred_ts.date() > ev.event_date):
            is_leaked = True

        if is_leaked:
            pick.status = "void_leakage"
            pick.pnl_kelly = 0.0
            pick.pnl_flat = 0.0
            pick.settled_at_utc = now_utc
            counts["rejected_leakage"] += 1
            continue

        outcome = settle_outcome(
            sport_code, pick.market, pick.selection, int(ev.home_score), int(ev.away_score)
        )
        pick.status = outcome
        if outcome == "won":
            pick.pnl_kelly = round(pick.stake_kelly * (pick.market_odds - 1.0), 4)
            pick.pnl_flat = round(pick.stake_flat * (pick.market_odds - 1.0), 4)
        elif outcome == "lost":
            pick.pnl_kelly = round(-pick.stake_kelly, 4)
            pick.pnl_flat = round(-pick.stake_flat, 4)
        else:
            pick.pnl_kelly = 0.0
            pick.pnl_flat = 0.0

        # CLV real sin vig si existe `closing_fair_prob` (o fallback cuota cruda)
        if pick.closing_fair_prob and 0.0 < pick.closing_fair_prob < 1.0:
            pick.clv_pct = round((pick.market_odds * pick.closing_fair_prob) - 1.0, 4)
        elif pick.closing_odds and pick.closing_odds > 1.0:
            pick.clv_pct = round((pick.market_odds / pick.closing_odds) - 1.0, 4)
        pick.settled_at_utc = now_utc
        counts["settled"] += 1
        counts[outcome] += 1

    session.commit()
    combo_counts = settle_paper_combos(session, sport_code=sport_code)
    counts.update(
        {
            "combos_settled": combo_counts["settled"],
            "combos_won": combo_counts["won"],
            "combos_lost": combo_counts["lost"],
            "combos_void": combo_counts["void"],
            "combos_rejected_leakage": combo_counts["rejected_leakage"],
        }
    )
    return counts


def settle_paper_combos(session: Session, *, sport_code: str = "football") -> dict[str, Any]:
    """Liquida combinadas `paper_combos` pendientes cuando todos sus partidos han finalizado.

    Reglas exactas:
    - Cero fuga temporal: si `created_at_utc > earliest_kickoff_utc` -> `void_leakage` (PnL 0).
    - Cualquier leg perdida -> `lost` (`-stake`).
    - Todas las legs nulas (ej. ambos DNB empatados) -> `void` (`0.0`).
    - Sin legs perdidas -> `won` con cuota efectiva = producto de cuotas de legs ganadas (legs `void` = 1.00).
    """
    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return {"settled": 0, "won": 0, "lost": 0, "void": 0, "rejected_leakage": 0}

    pending_combos = list(
        session.scalars(
            select(PaperCombo).where(
                PaperCombo.sport_id == sport.id,
                PaperCombo.status == "pending",
            )
        ).all()
    )
    if not pending_combos:
        return {"settled": 0, "won": 0, "lost": 0, "void": 0, "rejected_leakage": 0}

    all_ev_ids: set[int] = set()
    for cb in pending_combos:
        for lg in (cb.legs_json or []):
            if "event_id" in lg:
                all_ev_ids.add(int(lg["event_id"]))
    events_map = {
        int(ev.id): ev
        for ev in session.scalars(select(Event).where(Event.id.in_(all_ev_ids))).all()
    }

    now_utc = datetime.now(timezone.utc)
    counts = {"settled": 0, "won": 0, "lost": 0, "void": 0, "rejected_leakage": 0}

    for cb in pending_combos:
        legs = list(cb.legs_json or [])
        if not legs:
            continue
        ev_objs = [events_map.get(int(lg["event_id"])) for lg in legs]
        if any(
            ev is None or ev.status != "finished" or ev.home_score is None or ev.away_score is None
            for ev in ev_objs
        ):
            continue

        created = cb.created_at_utc
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        is_leaked = False
        if cb.earliest_kickoff_utc is not None:
            eko = cb.earliest_kickoff_utc
            if eko.tzinfo is None:
                eko = eko.replace(tzinfo=timezone.utc)
            if created > eko:
                is_leaked = True
        else:
            min_ev_date = min(ev.event_date for ev in ev_objs if ev is not None)
            if created.date() > min_ev_date:
                is_leaked = True

        if is_leaked:
            cb.status = "void_leakage"
            cb.pnl_kelly = 0.0
            cb.pnl_flat = 0.0
            cb.settled_at_utc = now_utc
            counts["rejected_leakage"] += 1
            continue

        outcomes: list[str] = []
        eff_odds = 1.0
        updated_legs: list[dict[str, Any]] = []
        for lg, ev in zip(legs, ev_objs):
            assert ev is not None
            oc = settle_outcome(
                sport_code, str(lg["market"]), str(lg["selection"]), int(ev.home_score), int(ev.away_score)
            )
            outcomes.append(oc)
            if oc == "won":
                eff_odds *= float(lg["market_odds"])
            lg_copy = dict(lg)
            lg_copy["outcome"] = oc
            lg_copy["score"] = f"{ev.home_score}-{ev.away_score}"
            updated_legs.append(lg_copy)

        cb.legs_json = updated_legs
        if "lost" in outcomes:
            final_status = "lost"
            cb.pnl_kelly = round(-float(cb.stake_kelly), 4)
            cb.pnl_flat = round(-float(cb.stake_flat), 4)
        elif all(o == "void" for o in outcomes):
            final_status = "void"
            cb.pnl_kelly = 0.0
            cb.pnl_flat = 0.0
        else:
            final_status = "won"
            cb.pnl_kelly = round(float(cb.stake_kelly) * (eff_odds - 1.0), 4)
            cb.pnl_flat = round(float(cb.stake_flat) * (eff_odds - 1.0), 4)

        cb.status = final_status
        cb.settled_at_utc = now_utc
        counts["settled"] += 1
        counts[final_status] += 1

    if counts["settled"] > 0 or counts["rejected_leakage"] > 0:
        session.commit()
    return counts


def _max_drawdown(curve: list[float]) -> float:
    if not curve:
        return 0.0
    peak = curve[0]
    max_dd = 0.0
    for val in curve:
        if val > peak:
            peak = val
        if peak > 0:
            dd = (peak - val) / peak
            if dd > max_dd:
                max_dd = dd
    return round(max_dd, 4)


def summarize_paper_trading(
    session: Session,
    *,
    sport_code: str = "football",
) -> dict[str, Any]:
    """Genera el resumen completo de Paper Trading (Simples + Combinadas), totalizado y por mes.

    Cuando ``sport_code`` es ``"all"`` o ``"global"``, agrega todos los deportes activos sobre una
    banca compartida de ``100.0 u`` (100 % distribuido entre los deportes) preservando las reglas de
    ranking de cada deporte y atribuyendo resultados por deporte, mercado y jornada diaria.
    """
    is_global = sport_code in _GLOBAL_SPORT_CODES
    norm_sport = "all" if is_global else sport_code
    cfg = get_staking_config(None if is_global else sport_code)
    init_bk = float(cfg["initial_bankroll_units"])

    if is_global:
        sports_rows = list(session.scalars(select(Sport)).all())
        sport_map = {int(sp.id): str(sp.code) for sp in sports_rows}
        sport_ids = list(sport_map.keys())
    else:
        sport = session.scalar(select(Sport).where(Sport.code == sport_code))
        sport_map = {int(sport.id): str(sport.code)} if sport is not None else {}
        sport_ids = list(sport_map.keys())

    if not sport_ids:
        return {
            "sport_code": norm_sport,
            "is_global": is_global,
            "initial_bankroll": init_bk,
            "total_picks": 0,
            "available_months": [],
            "by_sport": [],
            "by_period": {},
        }

    home_p = aliased(Participant)
    away_p = aliased(Participant)
    rows = session.execute(
        select(
            PaperPick,
            Event.event_date,
            Event.home_score,
            Event.away_score,
            League.name.label("league_name"),
            home_p.canonical_name.label("home_name"),
            away_p.canonical_name.label("away_name"),
            Event.event_datetime_utc,
            Sport.code.label("sport_code"),
        )
        .join(Event, Event.id == PaperPick.event_id)
        .join(Sport, Sport.id == Event.sport_id)
        .join(League, League.id == Event.league_id)
        .join(home_p, home_p.id == Event.home_id)
        .join(away_p, away_p.id == Event.away_id)
        .where(Event.sport_id.in_(sport_ids), PaperPick.status != "void_leakage")
        .order_by(
            Event.event_date.asc(),
            Event.event_datetime_utc.asc(),
            PaperPick.settled_at_utc.asc(),
            PaperPick.id.asc(),
        )
    ).all()

    if is_global:
        pick_ranks: dict[int, int] = {}
        picks_by_sport: dict[str, list[PaperPick]] = {}
        for r in rows:
            picks_by_sport.setdefault(str(r[8]), []).append(r[0])
        for sp_c, sp_picks in picks_by_sport.items():
            pick_ranks.update(rank_event_picks(sp_picks, sport_code=sp_c))
    else:
        pick_ranks = rank_event_picks([r[0] for r in rows], sport_code=sport_code)

    combo_rows = session.execute(
        select(PaperCombo, Sport.code.label("sport_code"))
        .join(Sport, Sport.id == PaperCombo.sport_id)
        .where(PaperCombo.sport_id.in_(sport_ids), PaperCombo.status != "void_leakage")
        .order_by(
            PaperCombo.event_date.asc(),
            PaperCombo.settled_at_utc.asc(),
            PaperCombo.id.asc(),
        )
    ).all()

    entries: list[dict[str, Any]] = []
    for r in rows:
        pk = r[0]
        ev_date = r[1]
        ev_dt = r[7]
        sp_c = str(r[8])
        sort_dt = (
            ev_dt.replace(tzinfo=timezone.utc)
            if (ev_dt is not None and ev_dt.tzinfo is None)
            else (ev_dt.astimezone(timezone.utc) if ev_dt is not None else datetime.combine(ev_date, datetime.min.time(), tzinfo=timezone.utc))
        )
        is_prin = pick_ranks.get(int(pk.id), 1) == 1
        mkt_fp = float(pk.market_fair_prob) if pk.market_fair_prob is not None else None
        cls_fp = float(pk.closing_fair_prob) if pk.closing_fair_prob is not None else None
        line_move_pp = (
            round((cls_fp - mkt_fp) * 100.0, 2)
            if (mkt_fp is not None and cls_fp is not None)
            else None
        )
        entries.append(
            {
                "id": int(pk.id),
                "sport_code": sp_c,
                "sport_label": SPORT_LABELS.get(sp_c, sp_c.upper()),
                "is_combo": False,
                "tier": "principal" if is_prin else "secundario",
                "event_date": ev_date,
                "month_key": ev_date.strftime("%Y-%m"),
                "sort_key": (ev_date, sort_dt, 0, int(pk.id)),
                "league_name": str(r[4]),
                "match_label": f"{r[5]} vs {r[6]}",
                "score": f"{r[2]}-{r[3]}" if r[2] is not None else "—",
                "market": pk.market,
                "market_label": MARKET_LABELS.get(pk.market, pk.market),
                "selection_label": pk.selection_label,
                "model_prob": float(pk.model_prob),
                "market_fair_prob": mkt_fp,
                "closing_fair_prob": cls_fp,
                "line_move_pp": line_move_pp,
                "market_odds": float(pk.market_odds),
                "ev": float(pk.ev),
                "stake_kelly": float(pk.stake_kelly),
                "stake_flat": float(pk.stake_flat),
                "status": pk.status,
                "pnl_kelly": float(pk.pnl_kelly or 0.0),
                "pnl_flat": float(pk.pnl_flat or 0.0),
                "clv_pct": float(pk.clv_pct) if pk.clv_pct is not None else None,
            }
        )

    for cb, sp_c in combo_rows:
        sp_c = str(sp_c)
        legs = cb.legs_json or []
        leg_leagues = {str(lg.get("league_name") or "") for lg in legs if lg.get("league_name")}
        cb_league = next(iter(leg_leagues)) if len(leg_leagues) == 1 else "Combinadas Multi-Liga"
        cb_scores = [str(lg.get("score")) for lg in legs if lg.get("score")]
        cb_score = " / ".join(cb_scores) if cb_scores else f"{len(legs)} part."
        cb_match = " + ".join(str(lg.get("match") or "") for lg in legs) if legs else cb.label
        cb_sel = " + ".join(str(lg.get("selection_label") or "") for lg in legs) if legs else cb.label
        eko = cb.earliest_kickoff_utc
        sort_dt = (
            eko.replace(tzinfo=timezone.utc)
            if (eko is not None and eko.tzinfo is None)
            else (eko.astimezone(timezone.utc) if eko is not None else datetime.combine(cb.event_date, datetime.max.time().replace(microsecond=0), tzinfo=timezone.utc))
        )
        entries.append(
            {
                "id": int(cb.id),
                "sport_code": sp_c,
                "sport_label": SPORT_LABELS.get(sp_c, sp_c.upper()),
                "is_combo": True,
                "tier": "combinada",
                "event_date": cb.event_date,
                "month_key": cb.event_date.strftime("%Y-%m"),
                "sort_key": (cb.event_date, sort_dt, 1, int(cb.id)),
                "league_name": cb_league,
                "match_label": cb_match,
                "score": cb_score,
                "market": cb.combo_type or "parlay_2",
                "market_label": MARKET_LABELS.get(cb.combo_type or "parlay_2", "Combinada (2 Part.)"),
                "selection_label": cb_sel,
                "model_prob": float(cb.joint_prob),
                "market_fair_prob": round(1.0 / float(cb.combined_odds), 5) if float(cb.combined_odds) > 1.0 else None,
                "closing_fair_prob": None,
                "line_move_pp": None,
                "market_odds": float(cb.combined_odds),
                "ev": float(cb.ev),
                "stake_kelly": float(cb.stake_kelly),
                "stake_flat": float(cb.stake_flat),
                "status": cb.status,
                "pnl_kelly": float(cb.pnl_kelly or 0.0),
                "pnl_flat": float(cb.pnl_flat or 0.0),
                "clv_pct": None,
            }
        )

    entries.sort(key=lambda e: e["sort_key"])

    def _aggregate_period(
        subset_entries: list[dict[str, Any]],
        period_key: str,
        period_label: str,
    ) -> dict[str, Any]:
        pending_entries = [e for e in subset_entries if e["status"] == "pending"]
        settled_entries = [e for e in subset_entries if e["status"] != "pending"]

        pending_picks = len(pending_entries)
        open_exp_k = sum(e["stake_kelly"] for e in pending_entries)
        open_exp_f = sum(e["stake_flat"] for e in pending_entries)

        won = sum(1 for e in settled_entries if e["status"] == "won")
        lost = sum(1 for e in settled_entries if e["status"] == "lost")
        void = sum(1 for e in settled_entries if e["status"] == "void")
        decided = won + lost

        staked_k = sum(e["stake_kelly"] for e in settled_entries if e["status"] in ("won", "lost"))
        staked_f = sum(e["stake_flat"] for e in settled_entries if e["status"] in ("won", "lost"))
        pnl_k = round(sum(e["pnl_kelly"] for e in settled_entries), 2)
        pnl_f = round(sum(e["pnl_flat"] for e in settled_entries), 2)

        bk_k = round(max(init_bk + pnl_k, 0.0), 2)
        bk_f = round(max(init_bk + pnl_f, 0.0), 2)

        def _agg_subset(sub: list[dict[str, Any]], label: str) -> dict[str, Any]:
            s_pend = [e for e in sub if e["status"] == "pending"]
            s_set = [e for e in sub if e["status"] != "pending"]
            s_won = sum(1 for e in s_set if e["status"] == "won")
            s_lost = sum(1 for e in s_set if e["status"] == "lost")
            s_void = sum(1 for e in s_set if e["status"] == "void")
            s_dec = s_won + s_lost
            s_stk_k = sum(e["stake_kelly"] for e in s_set if e["status"] in ("won", "lost"))
            s_stk_f = sum(e["stake_flat"] for e in s_set if e["status"] in ("won", "lost"))
            s_pnl_k = round(sum(e["pnl_kelly"] for e in s_set), 2)
            s_pnl_f = round(sum(e["pnl_flat"] for e in s_set), 2)
            s_open_k = round(sum(e["stake_kelly"] for e in s_pend), 2)
            s_open_f = round(sum(e["stake_flat"] for e in s_pend), 2)
            avg_o = round(sum(e["market_odds"] for e in sub) / len(sub), 2) if sub else None
            avg_e = round(sum(e["ev"] for e in sub) / len(sub), 4) if sub else None
            return {
                "label": label,
                "total_picks": len(sub),
                "pending_picks": len(s_pend),
                "settled_picks": len(s_set),
                "won": s_won,
                "lost": s_lost,
                "void": s_void,
                "win_rate": round(s_won / s_dec, 4) if s_dec > 0 else None,
                "staked_kelly": round(s_stk_k, 2),
                "pnl_kelly": s_pnl_k,
                "yield_kelly": round(s_pnl_k / s_stk_k, 4) if s_stk_k > 0 else None,
                "staked_flat": round(s_stk_f, 2),
                "pnl_flat": s_pnl_f,
                "yield_flat": round(s_pnl_f / s_stk_f, 4) if s_stk_f > 0 else None,
                "open_kelly": s_open_k,
                "open_flat": s_open_f,
                "avg_odds": avg_o,
                "avg_ev": avg_e,
            }

        principal_entries = [e for e in subset_entries if e["tier"] == "principal"]
        secondary_entries = [e for e in subset_entries if e["tier"] == "secundario"]
        combo_entries = [e for e in subset_entries if e["tier"] == "combinada"]
        by_tier = {
            "global": _agg_subset(subset_entries, "Global (Simples + Combinadas)"),
            "principal": _agg_subset(principal_entries, "Picks Principales (#1 por partido)"),
            "secundario": _agg_subset(secondary_entries, "Picks Secundarios (#2+ por partido)"),
            "combinada": _agg_subset(combo_entries, "Combinadas (Dobles 2 Partidos)"),
        }

        # Curva de bankroll (Global Kelly incluyendo combinadas, Solo Principales Kelly y Flat 1.0 u)
        curve_k = [init_bk]
        curve_kp = [init_bk]
        curve_f = [init_bk]
        equity_points: list[dict[str, Any]] = [
            {
                "step": 0,
                "date": "Inicio",
                "kelly": init_bk,
                "kelly_principal": init_bk,
                "flat": init_bk,
                "drawdown_kelly": 0.0,
                "drawdown_flat": 0.0,
                "pnl_kelly": 0.0,
                "pnl_flat": 0.0,
                "label": "Inicio",
            }
        ]
        run_k = init_bk
        run_kp = init_bk
        run_f = init_bk
        peak_k = init_bk
        peak_f = init_bk
        for idx, e in enumerate(settled_entries, 1):
            run_k = round(max(run_k + e["pnl_kelly"], 0.0), 2)
            if e["tier"] == "principal":
                run_kp = round(max(run_kp + e["pnl_kelly"], 0.0), 2)
            run_f = round(max(run_f + e["pnl_flat"], 0.0), 2)
            if run_k > peak_k:
                peak_k = run_k
            if run_f > peak_f:
                peak_f = run_f
            dd_k = round(((run_k - peak_k) / peak_k) * 100.0, 2) if peak_k > 0 else 0.0
            dd_f = round(((run_f - peak_f) / peak_f) * 100.0, 2) if peak_f > 0 else 0.0
            curve_k.append(run_k)
            curve_kp.append(run_kp)
            curve_f.append(run_f)
            equity_points.append(
                {
                    "step": idx,
                    "date": e["event_date"].isoformat(),
                    "sport_code": e["sport_code"],
                    "sport_label": e["sport_label"],
                    "kelly": run_k,
                    "kelly_principal": run_kp,
                    "flat": run_f,
                    "drawdown_kelly": dd_k,
                    "drawdown_flat": dd_f,
                    "pnl_kelly": round(e["pnl_kelly"], 2),
                    "pnl_flat": round(e["pnl_flat"], 2),
                    "label": (
                        f"[{e['sport_label']}] {e['match_label']} · {e['selection_label']}"
                        if is_global
                        else f"{e['match_label']} · {e['selection_label']}"
                    ),
                }
            )

        # Serie diaria (PnL por jornada + desglose por deporte y mercado + calendario heatmap)
        daily_map: dict[str, dict[str, Any]] = {}
        for e in settled_entries:
            d_iso = e["event_date"].isoformat()
            d_st = daily_map.setdefault(
                d_iso,
                {
                    "date": d_iso,
                    "month_key": e["month_key"],
                    "settled": 0,
                    "won": 0,
                    "lost": 0,
                    "void": 0,
                    "pnl_kelly": 0.0,
                    "pnl_flat": 0.0,
                    "staked_kelly": 0.0,
                    "staked_flat": 0.0,
                    "_sports": {},
                    "_markets": {},
                },
            )
            d_st["settled"] += 1
            if e["status"] == "won":
                d_st["won"] += 1
            elif e["status"] == "lost":
                d_st["lost"] += 1
            else:
                d_st["void"] += 1
            if e["status"] in ("won", "lost"):
                d_st["staked_kelly"] += e["stake_kelly"]
                d_st["staked_flat"] += e["stake_flat"]
            d_st["pnl_kelly"] += e["pnl_kelly"]
            d_st["pnl_flat"] += e["pnl_flat"]

            sp_c = e["sport_code"]
            sp_lbl = e["sport_label"]
            d_sp = d_st["_sports"].setdefault(
                sp_c,
                {
                    "sport_code": sp_c,
                    "label": sp_lbl,
                    "settled": 0,
                    "won": 0,
                    "lost": 0,
                    "void": 0,
                    "staked_kelly": 0.0,
                    "pnl_kelly": 0.0,
                    "staked_flat": 0.0,
                    "pnl_flat": 0.0,
                },
            )
            d_sp["settled"] += 1
            if e["status"] == "won":
                d_sp["won"] += 1
            elif e["status"] == "lost":
                d_sp["lost"] += 1
            else:
                d_sp["void"] += 1
            if e["status"] in ("won", "lost"):
                d_sp["staked_kelly"] += e["stake_kelly"]
                d_sp["staked_flat"] += e["stake_flat"]
            d_sp["pnl_kelly"] += e["pnl_kelly"]
            d_sp["pnl_flat"] += e["pnl_flat"]

            mkt_key = f"{sp_c}::{e['market']}" if is_global else e["market"]
            mkt_lbl = f"{sp_lbl} · {e['market_label']}" if is_global else e["market_label"]
            d_mk = d_st["_markets"].setdefault(
                mkt_key,
                {
                    "key": mkt_key,
                    "sport_code": sp_c,
                    "sport_label": sp_lbl,
                    "market": e["market"],
                    "label": mkt_lbl,
                    "settled": 0,
                    "won": 0,
                    "lost": 0,
                    "void": 0,
                    "staked_kelly": 0.0,
                    "pnl_kelly": 0.0,
                    "staked_flat": 0.0,
                    "pnl_flat": 0.0,
                },
            )
            d_mk["settled"] += 1
            if e["status"] == "won":
                d_mk["won"] += 1
            elif e["status"] == "lost":
                d_mk["lost"] += 1
            else:
                d_mk["void"] += 1
            if e["status"] in ("won", "lost"):
                d_mk["staked_kelly"] += e["stake_kelly"]
                d_mk["staked_flat"] += e["stake_flat"]
            d_mk["pnl_kelly"] += e["pnl_kelly"]
            d_mk["pnl_flat"] += e["pnl_flat"]

        def _sport_sort_rank(sc: str) -> tuple[int, str]:
            try:
                return (_SPORT_DISPLAY_ORDER.index(sc), sc)
            except ValueError:
                return (len(_SPORT_DISPLAY_ORDER), sc)

        daily_series: list[dict[str, Any]] = []
        d_cum_k = init_bk
        d_cum_f = init_bk
        d_peak_k = init_bk
        d_peak_f = init_bk
        for d_iso in sorted(daily_map.keys()):
            ds = daily_map[d_iso]
            raw_sports = ds.pop("_sports", {})
            raw_markets = ds.pop("_markets", {})
            ds["pnl_kelly"] = round(ds["pnl_kelly"], 2)
            ds["pnl_flat"] = round(ds["pnl_flat"], 2)
            ds["staked_kelly"] = round(ds["staked_kelly"], 2)
            ds["staked_flat"] = round(ds["staked_flat"], 2)
            ds["roi_on_bankroll"] = round(ds["pnl_kelly"] / init_bk, 4) if init_bk > 0 else 0.0
            ds["yield_kelly"] = round(ds["pnl_kelly"] / ds["staked_kelly"], 4) if ds["staked_kelly"] > 0 else None

            by_sp_day: list[dict[str, Any]] = []
            for sc_k in sorted(raw_sports.keys(), key=_sport_sort_rank):
                sb = raw_sports[sc_k]
                sb["staked_kelly"] = round(sb["staked_kelly"], 2)
                sb["pnl_kelly"] = round(sb["pnl_kelly"], 2)
                sb["staked_flat"] = round(sb["staked_flat"], 2)
                sb["pnl_flat"] = round(sb["pnl_flat"], 2)
                sb["roi_on_bankroll"] = round(sb["pnl_kelly"] / init_bk, 4) if init_bk > 0 else 0.0
                sb["yield_kelly"] = round(sb["pnl_kelly"] / sb["staked_kelly"], 4) if sb["staked_kelly"] > 0 else None
                by_sp_day.append(sb)
            ds["by_sport"] = by_sp_day

            by_mk_day: list[dict[str, Any]] = []
            for mb in raw_markets.values():
                mb["staked_kelly"] = round(mb["staked_kelly"], 2)
                mb["pnl_kelly"] = round(mb["pnl_kelly"], 2)
                mb["staked_flat"] = round(mb["staked_flat"], 2)
                mb["pnl_flat"] = round(mb["pnl_flat"], 2)
                mb["roi_on_bankroll"] = round(mb["pnl_kelly"] / init_bk, 4) if init_bk > 0 else 0.0
                mb["yield_kelly"] = round(mb["pnl_kelly"] / mb["staked_kelly"], 4) if mb["staked_kelly"] > 0 else None
                by_mk_day.append(mb)
            by_mk_day.sort(key=lambda x: (-x["pnl_kelly"], _sport_sort_rank(x["sport_code"]), x["key"]))
            ds["by_market"] = by_mk_day

            d_cum_k = round(max(d_cum_k + ds["pnl_kelly"], 0.0), 2)
            d_cum_f = round(max(d_cum_f + ds["pnl_flat"], 0.0), 2)
            if d_cum_k > d_peak_k:
                d_peak_k = d_cum_k
            if d_cum_f > d_peak_f:
                d_peak_f = d_cum_f
            ds["cum_kelly"] = d_cum_k
            ds["cum_flat"] = d_cum_f
            ds["drawdown_kelly"] = round(((d_cum_k - d_peak_k) / d_peak_k) * 100.0, 2) if d_peak_k > 0 else 0.0
            ds["drawdown_flat"] = round(((d_cum_f - d_peak_f) / d_peak_f) * 100.0, 2) if d_peak_f > 0 else 0.0
            daily_series.append(ds)

        # Métricas cuantitativas avanzadas (Salud del Modelo, Rachas, Profit Factor, Concentración)
        decided_entries = [e for e in settled_entries if e["status"] in ("won", "lost")]
        expected_wr = (
            round(sum(e["model_prob"] for e in decided_entries) / len(decided_entries), 4)
            if decided_entries
            else None
        )
        mkt_probs_dec = [e["market_fair_prob"] for e in decided_entries if e.get("market_fair_prob") is not None]
        market_wr = (
            round(sum(mkt_probs_dec) / len(mkt_probs_dec), 4)
            if mkt_probs_dec
            else None
        )
        moved_pp = [
            float(e["line_move_pp"])
            for e in settled_entries
            if e.get("line_move_pp") is not None and abs(float(e["line_move_pp"])) > 1e-4
        ]
        avg_line_move_pp = round(sum(moved_pp) / len(moved_pp), 2) if moved_pp else None
        line_move_beat_rate = (
            round(sum(1 for v in moved_pp if v > 0) / len(moved_pp), 4) if moved_pp else None
        )
        sample_tier = "solid" if decided >= 120 else ("validating" if decided >= 30 else "initial")

        # Rachas (ganadoras/perdedoras)
        cur_type = "N"
        cur_cnt = 0
        max_w_streak = 0
        max_l_streak = 0
        run_w = 0
        run_l = 0
        for e in decided_entries:
            if e["status"] == "won":
                run_w += 1
                run_l = 0
                max_w_streak = max(max_w_streak, run_w)
                cur_type, cur_cnt = "W", run_w
            else:
                run_l += 1
                run_w = 0
                max_l_streak = max(max_l_streak, run_l)
                cur_type, cur_cnt = "L", run_l

        # Profit Factor, Expectancy y Concentración (sin Top 3 ganadores)
        gross_win_k = sum(e["pnl_kelly"] for e in decided_entries if e["pnl_kelly"] > 0)
        gross_loss_k = abs(sum(e["pnl_kelly"] for e in decided_entries if e["pnl_kelly"] < 0))
        gross_win_f = sum(e["pnl_flat"] for e in decided_entries if e["pnl_flat"] > 0)
        gross_loss_f = abs(sum(e["pnl_flat"] for e in decided_entries if e["pnl_flat"] < 0))
        pf_k = round(gross_win_k / gross_loss_k, 2) if gross_loss_k > 1e-6 else (99.0 if gross_win_k > 0 else None)
        pf_f = round(gross_win_f / gross_loss_f, 2) if gross_loss_f > 1e-6 else (99.0 if gross_win_f > 0 else None)
        exp_k = round(pnl_k / decided, 3) if decided > 0 else None
        exp_f = round(pnl_f / decided, 3) if decided > 0 else None

        pos_k_sorted = sorted((e["pnl_kelly"] for e in decided_entries if e["pnl_kelly"] > 0), reverse=True)
        pos_f_sorted = sorted((e["pnl_flat"] for e in decided_entries if e["pnl_flat"] > 0), reverse=True)
        top3_k = sum(pos_k_sorted[:3])
        top3_f = sum(pos_f_sorted[:3])
        pnl_ex_top3_k = round(pnl_k - top3_k, 2)
        pnl_ex_top3_f = round(pnl_f - top3_f, 2)

        # Calibración (Reliability Plot bins)
        cal_specs = [
            ("b_low", "< 45%", 0.0, 0.45),
            ("b_45_55", "45 – 55%", 0.45, 0.55),
            ("b_55_65", "55 – 65%", 0.55, 0.65),
            ("b_65_75", "65 – 75%", 0.65, 0.75),
            ("b_75p", "75%+", 0.75, 1.01),
        ]
        calibration_bins: list[dict[str, Any]] = []
        for c_key, c_lbl, lo, hi in cal_specs:
            sub_c = [e for e in decided_entries if lo <= e["model_prob"] < hi]
            if not sub_c:
                continue
            c_won = sum(1 for e in sub_c if e["status"] == "won")
            c_pred = sum(e["model_prob"] for e in sub_c) / len(sub_c)
            c_mkts = [e["market_fair_prob"] for e in sub_c if e.get("market_fair_prob") is not None]
            calibration_bins.append(
                {
                    "key": c_key,
                    "label": c_lbl,
                    "n": len(sub_c),
                    "won": c_won,
                    "pred_avg": round(c_pred, 4),
                    "actual_rate": round(c_won / len(sub_c), 4),
                    "market_avg": round(sum(c_mkts) / len(c_mkts), 4) if c_mkts else None,
                }
            )

        clvs = [e["clv_pct"] for e in settled_entries if e["clv_pct"] is not None]
        avg_clv = round(sum(clvs) / len(clvs), 4) if clvs else None

        def _group_settled(key_fn: Any, label_fn: Any) -> list[dict[str, Any]]:
            buckets: dict[str, dict[str, Any]] = {}
            for e in settled_entries:
                k = key_fn(e)
                st = buckets.setdefault(
                    k,
                    {
                        "key": k,
                        "label": label_fn(k),
                        "total": 0,
                        "won": 0,
                        "lost": 0,
                        "void": 0,
                        "staked_kelly": 0.0,
                        "pnl_kelly": 0.0,
                        "staked_flat": 0.0,
                        "pnl_flat": 0.0,
                        "_sum_mod_p": 0.0,
                        "_sum_mkt_p": 0.0,
                        "_cnt_mkt_p": 0,
                    },
                )
                st["total"] += 1
                if e["status"] == "won":
                    st["won"] += 1
                elif e["status"] == "lost":
                    st["lost"] += 1
                else:
                    st["void"] += 1
                if e["status"] in ("won", "lost"):
                    st["staked_kelly"] += e["stake_kelly"]
                    st["staked_flat"] += e["stake_flat"]
                    st["_sum_mod_p"] += e["model_prob"]
                    if e.get("market_fair_prob") is not None:
                        st["_sum_mkt_p"] += float(e["market_fair_prob"])
                        st["_cnt_mkt_p"] += 1
                st["pnl_kelly"] += e["pnl_kelly"]
                st["pnl_flat"] += e["pnl_flat"]

            out_list: list[dict[str, Any]] = []
            for st in buckets.values():
                dec = st["won"] + st["lost"]
                st["win_rate"] = round(st["won"] / dec, 4) if dec > 0 else None
                st["expected_win_rate"] = round(st["_sum_mod_p"] / dec, 4) if dec > 0 else None
                st["market_win_rate"] = (
                    round(st["_sum_mkt_p"] / st["_cnt_mkt_p"], 4) if st["_cnt_mkt_p"] > 0 else None
                )
                st.pop("_sum_mod_p", None)
                st.pop("_sum_mkt_p", None)
                st.pop("_cnt_mkt_p", None)
                st["staked_kelly"] = round(st["staked_kelly"], 2)
                st["staked_flat"] = round(st["staked_flat"], 2)
                st["pnl_kelly"] = round(st["pnl_kelly"], 2)
                st["pnl_flat"] = round(st["pnl_flat"], 2)
                st["yield_kelly"] = round(st["pnl_kelly"] / st["staked_kelly"], 4) if st["staked_kelly"] > 0 else None
                st["yield_flat"] = round(st["pnl_flat"] / st["staked_flat"], 4) if st["staked_flat"] > 0 else None
                out_list.append(st)
            return out_list

        # Rendimiento desglosado por Deporte (incluyendo abiertos/pendientes + liquidados)
        present_sports = sorted({e["sport_code"] for e in subset_entries}, key=_sport_sort_rank)
        by_sport_list: list[dict[str, Any]] = []
        for sp_c in present_sports:
            sp_sub = [e for e in subset_entries if e["sport_code"] == sp_c]
            sp_agg = _agg_subset(sp_sub, SPORT_LABELS.get(sp_c, sp_c.upper()))
            sp_dec = [e for e in sp_sub if e["status"] in ("won", "lost")]
            sp_agg["sport_code"] = sp_c
            sp_agg["key"] = sp_c
            sp_agg["total"] = sp_agg["settled_picks"]
            sp_agg["expected_win_rate"] = (
                round(sum(e["model_prob"] for e in sp_dec) / len(sp_dec), 4) if sp_dec else None
            )
            sp_agg["roi_on_bankroll"] = round(sp_agg["pnl_kelly"] / init_bk, 4) if init_bk > 0 else 0.0
            by_sport_list.append(sp_agg)

        if is_global:
            def _mkt_key_global(e: dict[str, Any]) -> str:
                return f"{e['sport_code']}::{e['market']}"

            def _mkt_label_global(k: str) -> str:
                sc_p, raw_m = k.split("::", 1)
                return f"{SPORT_LABELS.get(sc_p, sc_p.upper())} · {MARKET_LABELS.get(raw_m, raw_m)}"

            by_market_list = sorted(
                _group_settled(_mkt_key_global, _mkt_label_global),
                key=lambda x: -x["pnl_kelly"],
            )
            for bm in by_market_list:
                sc_p, raw_m = bm["key"].split("::", 1)
                bm["sport_code"] = sc_p
                bm["sport_label"] = SPORT_LABELS.get(sc_p, sc_p.upper())
                bm["market"] = raw_m
                bm["roi_on_bankroll"] = round(bm["pnl_kelly"] / init_bk, 4) if init_bk > 0 else 0.0
        else:
            by_market_list = sorted(
                _group_settled(lambda e: e["market"], lambda k: MARKET_LABELS.get(k, k)),
                key=lambda x: -x["pnl_kelly"],
            )
            for bm in by_market_list:
                bm["sport_code"] = sport_code
                bm["sport_label"] = SPORT_LABELS.get(sport_code, sport_code.upper())
                bm["market"] = bm["key"]
                bm["roi_on_bankroll"] = round(bm["pnl_kelly"] / init_bk, 4) if init_bk > 0 else 0.0

        by_league_list = sorted(
            _group_settled(lambda e: e["league_name"], lambda k: k),
            key=lambda x: -x["pnl_kelly"],
        )

        def _odds_band(e: dict[str, Any]) -> str:
            odd = float(e["market_odds"])
            if odd <= 1.60:
                return "1_low"
            if odd <= 2.20:
                return "2_mid"
            return "3_high"

        odds_band_labels = {
            "1_low": "1.25 – 1.60 (Favoritos)",
            "2_mid": "1.61 – 2.20 (Equilibrados)",
            "3_high": "2.21+ (Cuotas Altas / Dobles)",
        }
        by_odds_band_list = sorted(
            _group_settled(_odds_band, lambda k: odds_band_labels.get(k, k)),
            key=lambda x: x["key"],
        )

        def _conf_band(e: dict[str, Any]) -> str:
            lbl = classify_confidence_label(float(e["stake_kelly"]))
            return {"Alta": "1_high", "Media": "2_mid", "Base": "3_base"}[lbl]

        conf_band_labels = {
            "1_high": "Confianza Alta (Stake 3 – 4+)",
            "2_mid": "Confianza Media (Stake 1.5 – 2.5)",
            "3_base": "Confianza Base (Stake 0.5 – 1)",
        }
        by_confidence_list = sorted(
            _group_settled(_conf_band, lambda k: conf_band_labels.get(k, k)),
            key=lambda x: x["key"],
        )

        # Matriz Heatmap: Mercado × Liga (si >=2 ligas, ej. Fútbol) o Mercado × Rango de Cuota (ej. NBA)
        single_settled = [e for e in settled_entries if not e["is_combo"]]
        distinct_leagues = sorted({e["league_name"] for e in single_settled})
        use_league_cols = len(distinct_leagues) >= 2
        if use_league_cols:
            hm_title = "Matriz Mercado × Liga"
            hm_col_label = "Liga"
            hm_cols = [{"key": lg_n, "label": lg_n} for lg_n in distinct_leagues]
            col_fn = lambda e: e["league_name"]  # noqa: E731
        else:
            hm_title = "Matriz Mercado × Rango de Cuota"
            hm_col_label = "Cuota"
            hm_cols = [
                {"key": "1_low", "label": "1.25–1.60"},
                {"key": "2_mid", "label": "1.61–2.20"},
                {"key": "3_high", "label": "2.21+"},
            ]
            col_fn = _odds_band

        if is_global:
            def _hm_row_key(e: dict[str, Any]) -> str:
                return f"{e['sport_code']}::{e['market']}"

            def _hm_row_label(mk: str) -> str:
                sc_p, raw_m = mk.split("::", 1)
                return f"{SPORT_LABELS.get(sc_p, sc_p.upper())} · {MARKET_LABELS.get(raw_m, raw_m)}"
        else:
            def _hm_row_key(e: dict[str, Any]) -> str:
                return str(e["market"])

            def _hm_row_label(mk: str) -> str:
                return MARKET_LABELS.get(mk, mk)

        hm_row_keys = sorted(
            {_hm_row_key(e) for e in single_settled},
            key=lambda mk: -sum(e["pnl_kelly"] for e in single_settled if _hm_row_key(e) == mk),
        )
        hm_rows = [{"key": mk, "label": _hm_row_label(mk)} for mk in hm_row_keys]
        hm_cells: dict[str, dict[str, Any]] = {}
        for e in single_settled:
            ck = f"{_hm_row_key(e)}||{col_fn(e)}"
            cell = hm_cells.setdefault(
                ck,
                {
                    "n": 0,
                    "won": 0,
                    "lost": 0,
                    "void": 0,
                    "pnl_kelly": 0.0,
                    "pnl_flat": 0.0,
                    "staked_kelly": 0.0,
                    "staked_flat": 0.0,
                    "_sum_p": 0.0,
                },
            )
            cell["n"] += 1
            if e["status"] == "won":
                cell["won"] += 1
            elif e["status"] == "lost":
                cell["lost"] += 1
            else:
                cell["void"] += 1
            if e["status"] in ("won", "lost"):
                cell["staked_kelly"] += e["stake_kelly"]
                cell["staked_flat"] += e["stake_flat"]
                cell["_sum_p"] += e["model_prob"]
            cell["pnl_kelly"] += e["pnl_kelly"]
            cell["pnl_flat"] += e["pnl_flat"]
        for cell in hm_cells.values():
            dec_c = cell["won"] + cell["lost"]
            cell["pnl_kelly"] = round(cell["pnl_kelly"], 2)
            cell["pnl_flat"] = round(cell["pnl_flat"], 2)
            cell["yield_kelly"] = (
                round(cell["pnl_kelly"] / cell["staked_kelly"], 4) if cell["staked_kelly"] > 0 else None
            )
            cell["yield_flat"] = (
                round(cell["pnl_flat"] / cell["staked_flat"], 4) if cell["staked_flat"] > 0 else None
            )
            cell["win_rate"] = round(cell["won"] / dec_c, 4) if dec_c > 0 else None
            cell["exp_win_rate"] = round(cell["_sum_p"] / dec_c, 4) if dec_c > 0 else None
            cell.pop("_sum_p", None)
            cell.pop("staked_kelly", None)
            cell.pop("staked_flat", None)

        heatmap_matrix = {
            "title": hm_title,
            "row_label": "Mercado",
            "col_label": hm_col_label,
            "rows": hm_rows,
            "cols": hm_cols,
            "cells": hm_cells,
        }

        recent_limit = 250 if is_global else 150
        recent_settled = [
            {
                "sport_code": e["sport_code"],
                "sport_label": e["sport_label"],
                "event_date": e["event_date"].isoformat(),
                "month_key": e["month_key"],
                "league_name": e["league_name"],
                "match_label": e["match_label"],
                "score": e["score"],
                "market": e["market"],
                "market_label": e["market_label"],
                "selection_label": e["selection_label"],
                "tier": e["tier"],
                "is_combo": e["is_combo"],
                "model_prob": e["model_prob"],
                "market_odds": e["market_odds"],
                "ev": e["ev"],
                "stake_kelly": e["stake_kelly"],
                "stake_flat": e["stake_flat"],
                "status": e["status"],
                "pnl_kelly": round(e["pnl_kelly"], 2),
                "pnl_flat": round(e["pnl_flat"], 2),
                "clv_pct": e["clv_pct"],
                "line_move_pp": e.get("line_move_pp"),
            }
            for e in reversed(settled_entries[-recent_limit:])
        ]

        return {
            "sport_code": norm_sport,
            "is_global": is_global,
            "period_key": period_key,
            "period_label": period_label,
            "config": cfg,
            "initial_bankroll": init_bk,
            "total_picks": len(subset_entries),
            "pending_picks": pending_picks,
            "open_exposure_kelly": round(open_exp_k, 2),
            "open_exposure_flat": round(open_exp_f, 2),
            "settled_picks": len(settled_entries),
            "won": won,
            "lost": lost,
            "void": void,
            "win_rate": round(won / decided, 4) if decided > 0 else None,
            "expected_win_rate": expected_wr,
            "market_win_rate": market_wr,
            "sample_tier": sample_tier,
            "current_streak": {"type": cur_type, "count": cur_cnt},
            "max_win_streak": max_w_streak,
            "max_loss_streak": max_l_streak,
            "bankroll_kelly": bk_k,
            "pnl_kelly": pnl_k,
            "roi_kelly": round(pnl_k / init_bk, 4) if init_bk > 0 else 0.0,
            "yield_kelly": round(pnl_k / staked_k, 4) if staked_k > 0 else None,
            "max_drawdown_kelly": _max_drawdown(curve_k),
            "profit_factor_kelly": pf_k,
            "expectancy_kelly": exp_k,
            "pnl_ex_top3_kelly": pnl_ex_top3_k,
            "bankroll_flat": bk_f,
            "pnl_flat": pnl_f,
            "roi_flat": round(pnl_f / init_bk, 4) if init_bk > 0 else 0.0,
            "yield_flat": round(pnl_f / staked_f, 4) if staked_f > 0 else None,
            "max_drawdown_flat": _max_drawdown(curve_f),
            "profit_factor_flat": pf_f,
            "expectancy_flat": exp_f,
            "pnl_ex_top3_flat": pnl_ex_top3_f,
            "avg_clv_pct": avg_clv,
            "avg_line_move_pp": avg_line_move_pp,
            "line_move_count": len(moved_pp),
            "line_move_beat_rate": line_move_beat_rate,
            "equity_curve": equity_points,
            "daily_series": daily_series,
            "calibration_bins": calibration_bins,
            "heatmap_matrix": heatmap_matrix,
            "by_sport": by_sport_list,
            "by_tier": by_tier,
            "by_market": by_market_list,
            "by_league": by_league_list,
            "by_odds_band": by_odds_band_list,
            "by_confidence": by_confidence_list,
            "recent_settled": recent_settled,
        }

    total_summary = _aggregate_period(entries, "all", "Totalizado")
    by_period: dict[str, dict[str, Any]] = {"all": total_summary}

    months_grouped: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        months_grouped.setdefault(e["month_key"], []).append(e)

    available_months: list[dict[str, Any]] = []
    for ym in sorted(months_grouped.keys(), reverse=True):
        full_lbl, short_lbl = _format_month_es(ym)
        m_sum = _aggregate_period(months_grouped[ym], ym, full_lbl)
        by_period[ym] = m_sum
        available_months.append(
            {
                "key": ym,
                "label": full_lbl,
                "short_label": short_lbl,
                "total_picks": m_sum["total_picks"],
                "settled_picks": m_sum["settled_picks"],
                "pending_picks": m_sum["pending_picks"],
                "pnl_kelly": m_sum["pnl_kelly"],
                "yield_kelly": m_sum["yield_kelly"],
            }
        )

    return {
        **total_summary,
        "available_months": available_months,
        "by_period": by_period,
    }


def _serialize_scope_periods(summary: dict[str, Any]) -> dict[str, Any]:
    """Serializa ``by_period`` (y fallback ``all``) eliminando objetos de configuración no JSON."""
    out: dict[str, Any] = {}
    for p_key, p_data in (summary.get("by_period") or {}).items():
        out[p_key] = {k: v for k, v in p_data.items() if k != "config"}
    if "all" not in out:
        out["all"] = {
            k: v
            for k, v in summary.items()
            if k not in ("config", "by_period", "available_months")
        }
    return {
        "sport_code": summary.get("sport_code", "football"),
        "is_global": bool(summary.get("is_global", False)),
        "initial_bankroll": float(summary.get("initial_bankroll", 100.0)),
        "available_months": summary.get("available_months") or [],
        "periods": out,
    }


def build_perf_scopes_payload(
    session: Session,
    *,
    primary_summary: dict[str, Any] | None = None,
    primary_sport_code: str = "football",
    include_scopes: tuple[str, ...] = ("all", "football", "nba"),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Construye los datos del Estudio de Rendimiento por alcance (Global 100 u + deportes).

    Reutiliza ``primary_summary`` cuando coincide con ``primary_sport_code`` para evitar consultas
    duplicadas. Devuelve ``(scopes_dict, scope_pills_meta)``.
    """
    existing_sports = {str(c) for c in session.scalars(select(Sport.code)).all()}
    scopes: dict[str, Any] = {}
    pills: list[dict[str, Any]] = []

    for sc in include_scopes:
        norm_sc = "all" if sc in _GLOBAL_SPORT_CODES else sc
        if primary_summary is not None and norm_sc == primary_sport_code:
            summary = primary_summary
        else:
            summary = summarize_paper_trading(session, sport_code=norm_sc)

        serialized = _serialize_scope_periods(summary)
        scopes[norm_sc] = serialized

        # Incluimos la píldora si es Global, si es el deporte de la página o si el deporte existe en DB
        if norm_sc == "all" or norm_sc == primary_sport_code or norm_sc in existing_sports:
            all_p = (serialized.get("periods") or {}).get("all") or {}
            init_bk = float(serialized.get("initial_bankroll") or 100.0)
            pnl_k = float(all_p.get("pnl_kelly") or 0.0)
            roi_k = float(all_p.get("roi_kelly") if all_p.get("roi_kelly") is not None else (pnl_k / init_bk if init_bk > 0 else 0.0))
            if norm_sc == "all":
                label = f"Global ({int(init_bk)} u)"
            else:
                label = SPORT_LABELS.get(norm_sc, norm_sc.upper())
            pills.append(
                {
                    "key": norm_sc,
                    "label": label,
                    "is_global": norm_sc == "all",
                    "initial_bankroll": init_bk,
                    "pnl_kelly": round(pnl_k, 2),
                    "roi_kelly": roi_k,
                    "settled_picks": int(all_p.get("settled_picks") or 0),
                    "pending_picks": int(all_p.get("pending_picks") or 0),
                }
            )

    return scopes, pills


def prune_redundant_pending_picks(
    session: Session,
    *,
    sport_code: str = "football",
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Elimina picks `pending` sobrepuestos o excedentes (>4) SOLO en partidos aún no iniciados.

    Reglas Zero Data Leakage:
    - Jamás modifica picks liquidados (`won`/`lost`/`void`/`void_leakage`).
    - Jamás modifica eventos ya iniciados (`now_utc >= kickoff`) ni `status != 'scheduled'`.
    - Conserva por partido el conjunto exacto de 1 principal + máx. 3 secundarios no sobrepuestos.
    """
    cfg = get_staking_config(sport_code)
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return {"status": "sport_not_found", "events_checked": 0, "picks_removed": 0}

    rows = session.execute(
        select(PaperPick, Event)
        .join(Event, Event.id == PaperPick.event_id)
        .where(
            Event.sport_id == sport.id,
            Event.status == "scheduled",
            PaperPick.status == "pending",
        )
    ).all()

    by_event: dict[int, list[PaperPick]] = {}
    for pk, ev in rows:
        ko = ev.event_datetime_utc
        if ko is not None:
            ko_u = ko.replace(tzinfo=timezone.utc) if ko.tzinfo is None else ko.astimezone(timezone.utc)
            if now >= ko_u:
                continue
        elif ev.event_date <= now.date():
            continue
        by_event.setdefault(int(ev.id), []).append(pk)

    removed = 0
    events_pruned = 0
    for _eid, ev_picks in by_event.items():
        keep = select_non_overlapping_event_picks(
            ev_picks,
            max_picks_per_event=cfg["max_picks_per_event"],
            deduplicate_overlaps=cfg["deduplicate_overlapping_markets"],
            bayesian_model_weight=cfg["bayesian_model_weight"],
        )
        keep_ids = {int(p.id) for p in keep}
        ev_removed = 0
        for pk in ev_picks:
            if int(pk.id) not in keep_ids:
                session.delete(pk)
                removed += 1
                ev_removed += 1
        if ev_removed > 0:
            events_pruned += 1

    if removed > 0:
        session.commit()

    return {
        "status": "ok",
        "events_checked": len(by_event),
        "events_pruned": events_pruned,
        "picks_removed": removed,
    }


def recalibrate_pending_picks_v2(
    session: Session,
    *,
    sport_code: str = "football",
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Recalibra picks y combinadas `pending` SOLO en eventos futuros aún no iniciados bajo Motor v2.

    Garantías Zero Data Leakage:
    - Jamás altera picks o combos liquidados (`won`/`lost`/`void`/`void_leakage`).
    - Jamás altera eventos ya iniciados (`now_utc >= kickoff`) ni con `status != 'scheduled'`.
    - Re-aplica: filtro bayesiano `EV_post`, Kelly v2 (`b_floor`, `step=0.5`, tope `4 u`),
      modulador contextual, poda sin solapes (`max_picks_per_event=3`) y tope por partido (`<= 6.0 u`).
    """
    cfg = get_staking_config(sport_code)
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return {"status": "sport_not_found", "events_checked": 0, "picks_removed": 0, "picks_updated": 0}

    current_bankroll = _current_bankroll_kelly(
        session, cfg["initial_bankroll_units"], sport_id=sport.id
    )
    ev_cap = compute_effective_event_stake_cap(
        current_bankroll,
        max_event_stake_units=cfg.get("max_event_stake_units"),
        max_event_stake_pct=cfg.get("max_event_stake_pct"),
    )

    home_p = aliased(Participant)
    away_p = aliased(Participant)
    rows = session.execute(
        select(
            PaperPick,
            Event,
            home_p.canonical_name.label("home_name"),
            away_p.canonical_name.label("away_name"),
        )
        .join(Event, Event.id == PaperPick.event_id)
        .join(home_p, home_p.id == Event.home_id)
        .join(away_p, away_p.id == Event.away_id)
        .where(
            Event.sport_id == sport.id,
            Event.status == "scheduled",
            PaperPick.status == "pending",
        )
    ).all()

    by_event: dict[int, list[PaperPick]] = {}
    events_meta: dict[int, tuple[datetime | None, int, int, str, str]] = {}
    skipped_started = 0
    for pk, ev, h_name, a_name in rows:
        ko = ev.event_datetime_utc
        if ko is not None:
            ko_u = ko.replace(tzinfo=timezone.utc) if ko.tzinfo is None else ko.astimezone(timezone.utc)
            if now >= ko_u:
                skipped_started += 1
                continue
        elif ev.event_date <= now.date():
            skipped_started += 1
            continue
        eid_i = int(ev.id)
        by_event.setdefault(eid_i, []).append(pk)
        events_meta[eid_i] = (ev.event_datetime_utc, int(ev.home_id), int(ev.away_id), str(h_name), str(a_name))

    context_risk_by_ev = _load_prematch_context_risk(session, events_meta, now)

    picks_removed = 0
    picks_updated = 0
    events_adjusted = 0
    stake_before = 0.0
    stake_after = 0.0
    surviving_keys: set[tuple[int, str, str]] = set()

    for eid, ev_picks in by_event.items():
        stake_before += sum(float(p.stake_kelly or 0.0) for p in ev_picks)
        ev_risk = context_risk_by_ev.get(eid, {})
        eligible_pks: list[PaperPick] = []
        proposed_stakes: dict[int, float] = {}
        for pk in ev_picks:
            if not cfg.get("include_alt_lines", True) and "_alt_" in str(pk.odds_key or ""):
                continue
            ok, _reason, _ev, _edge = evaluate_pick_eligibility(
                float(pk.model_prob),
                float(pk.market_odds),
                float(pk.market_fair_prob) if pk.market_fair_prob is not None else None,
                min_ev=cfg["min_ev"],
                min_edge=cfg["min_edge"],
                max_edge=cfg.get("max_edge"),
                min_model_prob=cfg["min_model_prob"],
                min_odds=cfg["min_odds"],
                max_odds=cfg["max_odds"],
                bayesian_model_weight=cfg["bayesian_model_weight"],
                min_ev_post=cfg.get("min_ev_post"),
            )
            if not ok:
                continue
            blocked_ctx, _ = is_pick_blocked_by_context(pk.market, pk.selection, ev_risk, cfg)
            if blocked_ctx:
                continue
            raw_k = compute_kelly_stake(
                float(pk.model_prob),
                float(pk.market_odds),
                current_bankroll,
                kelly_fraction=cfg["kelly_fraction"],
                max_stake_pct=cfg["max_stake_pct"],
                min_stake_units=cfg["min_stake_units"],
                max_ev_for_kelly=cfg.get("max_ev_for_kelly"),
                stake_step=cfg["stake_step_units"],
                odds_b_floor=cfg.get("odds_b_floor"),
                market_fair_prob=float(pk.market_fair_prob) if pk.market_fair_prob is not None else None,
                bayesian_model_weight=cfg["bayesian_model_weight"],
            )
            if raw_k <= 0:
                continue
            ctx_m = float(pk.context_multiplier if pk.context_multiplier is not None else 1.0)
            adj_k = apply_integer_context_stake(
                raw_k,
                ctx_m,
                min_stake_units=cfg["min_stake_units"],
                stake_step=cfg["stake_step_units"],
            )
            if adj_k < cfg["min_stake_units"] - 1e-9:
                continue
            proposed_stakes[int(pk.id)] = adj_k
            eligible_pks.append(pk)

        kept = select_non_overlapping_event_picks(
            eligible_pks,
            max_picks_per_event=cfg["max_picks_per_event"],
            deduplicate_overlaps=cfg["deduplicate_overlapping_markets"],
            bayesian_model_weight=cfg["bayesian_model_weight"],
        )
        kept_ordered = sorted(
            kept,
            key=lambda p: _pick_sort_key(p, bayesian_model_weight=cfg["bayesian_model_weight"]),
        )
        capped = apply_event_stake_cap(
            [(int(p.id), proposed_stakes[int(p.id)]) for p in kept_ordered],
            cap_units=ev_cap,
            stake_step=cfg["stake_step_units"],
            min_stake_units=cfg["min_stake_units"],
        )

        ev_changed = False
        for pk in ev_picks:
            pid = int(pk.id)
            if pid not in capped:
                session.delete(pk)
                picks_removed += 1
                ev_changed = True
            else:
                new_s = capped[pid]
                stake_after += new_s
                surviving_keys.add((int(pk.event_id), str(pk.market), str(pk.selection)))
                if abs(float(pk.stake_kelly) - new_s) > 1e-4:
                    pk.stake_kelly = new_s
                    picks_updated += 1
                    ev_changed = True
        if ev_changed:
            events_adjusted += 1

    # Recalibrar / depurar combinadas pendientes estrictamente futuras
    combos_removed = 0
    combos_updated = 0
    pending_combos = list(
        session.scalars(
            select(PaperCombo).where(
                PaperCombo.sport_id == sport.id,
                PaperCombo.status == "pending",
            )
        ).all()
    )
    future_ev_ids = set(by_event.keys())
    pick_fp_map: dict[tuple[int, str, str], float | None] = {}
    for _eid, ev_pks in by_event.items():
        for pk in ev_pks:
            pick_fp_map[(int(pk.event_id), str(pk.market), str(pk.selection))] = (
                float(pk.market_fair_prob) if pk.market_fair_prob is not None else None
            )

    for cb in pending_combos:
        eko = cb.earliest_kickoff_utc
        if eko is not None:
            eko_u = eko.replace(tzinfo=timezone.utc) if eko.tzinfo is None else eko.astimezone(timezone.utc)
            if now >= eko_u:
                continue
        elif cb.event_date <= now.date():
            continue

        legs = list(cb.legs_json or [])
        if not legs:
            continue
        if not cfg.get("seal_combos_enabled", True):
            session.delete(cb)
            combos_removed += 1
            continue
        # Si alguna leg pertenecía a eventos futuros y fue eliminada por v2, depurar la combinada
        leg_missing = False
        jp_post = 1.0
        tot_odds = 1.0
        for lg in legs:
            l_eid = int(lg["event_id"])
            l_key = (l_eid, str(lg["market"]), str(lg["selection"]))
            if l_eid in future_ev_ids and l_key not in surviving_keys:
                leg_missing = True
                break
            mfp = pick_fp_map.get(l_key)
            p_l = compute_bayesian_posterior(
                float(lg["model_prob"]),
                mfp,
                model_weight=cfg["bayesian_model_weight"],
            )
            jp_post *= p_l
            tot_odds *= float(lg["market_odds"])
        if leg_missing:
            session.delete(cb)
            combos_removed += 1
            continue
        ev_post_cb = jp_post * tot_odds - 1.0
        if ev_post_cb < 0.01:
            session.delete(cb)
            combos_removed += 1
            continue
        new_cb_stk = compute_kelly_stake(
            jp_post,
            tot_odds,
            current_bankroll,
            kelly_fraction=cfg["kelly_fraction"] * 0.5,
            max_stake_pct=cfg["combo_max_stake_units"] / 100.0,
            min_stake_units=cfg["min_stake_units"],
            max_ev_for_kelly=cfg.get("max_ev_for_kelly"),
            stake_step=cfg["stake_step_units"],
            odds_b_floor=cfg.get("odds_b_floor"),
        )
        if new_cb_stk <= 0:
            new_cb_stk = cfg["min_stake_units"]
        if abs(float(cb.stake_kelly) - new_cb_stk) > 1e-4:
            cb.stake_kelly = new_cb_stk
            combos_updated += 1

    if picks_removed or picks_updated or combos_removed or combos_updated:
        session.commit()

    return {
        "status": "ok",
        "events_checked": len(by_event),
        "events_adjusted": events_adjusted,
        "skipped_started_picks": skipped_started,
        "picks_removed": picks_removed,
        "picks_updated": picks_updated,
        "combos_removed": combos_removed,
        "combos_updated": combos_updated,
        "stake_before": round(stake_before, 2),
        "stake_after": round(stake_after, 2),
    }


def build_suggested_parlays(
    active_picks: list[dict[str, Any]],
    *,
    max_combos: int = 15,
    max_appearances_per_event: int = 3,
    kelly_fraction: float = 0.25,
    sport_code: str | None = None,
) -> list[dict[str, Any]]:
    """Construye combinadas multi-partido de máximo 2 partidos optimizando probabilidad y valor posterior.

    Reglas matemáticas estrictas (Escalón A):
    - Máximo 2 partidos por combinada (`n_legs == 2`) y máximo 1 selección por partido
      (`event_id` único): garantiza independencia real entre legs y controla la varianza.
    - Usa cuotas reales de mercado selladas y probabilidad posterior bayesiana (`p_post`, `ev_post`)
      tanto en la selección de la mejor pierna por partido como en el ranking de dobles.
    - Stake conservador de combinada (`0.5 × kelly_fraction`, tope `combo_max_stake_units`).
    """
    if not active_picks or max_combos <= 0:
        return []

    cfg_cb = get_staking_config(sport_code)
    w_b = float(cfg_cb.get("bayesian_model_weight", 0.55))

    open_picks = [
        p for p in active_picks
        if p.get("status", "pending") == "pending"
        and p.get("market_odds") is not None
        and float(p["market_odds"]) >= 1.20
        and float(p.get("ev") or 0.0) >= 0.03
    ]
    if not open_picks:
        return []

    def _leg_post_score(x: dict[str, Any]) -> float:
        mp = float(x.get("model_prob") or 0.0)
        odds_x = float(x.get("market_odds") or 1.0)
        mfp = x.get("market_fair_prob")
        cm = float(x.get("context_multiplier", 1.0) or 1.0)
        if mfp is not None:
            p_eff = compute_bayesian_posterior(mp, float(mfp), model_weight=w_b)
            ev_eff = max(p_eff * odds_x - 1.0, 0.0)
        else:
            p_eff = mp
            ev_eff = max(float(x.get("ev") or 0.0), 0.0)
        return (p_eff ** 1.8) * ev_eff * cm

    def _select_best_legs(min_prob: float) -> list[dict[str, Any]]:
        by_ev: dict[int, list[dict[str, Any]]] = {}
        for p in open_picks:
            if float(p.get("model_prob") or 0.0) < min_prob:
                continue
            by_ev.setdefault(int(p["event_id"]), []).append(p)
        legs: list[dict[str, Any]] = []
        for grp in by_ev.values():
            grp.sort(
                key=lambda x: (
                    -_leg_post_score(x),
                    -float(x.get("stake_kelly") or 0.0),
                    -float(x.get("model_prob") or 0.0),
                )
            )
            legs.append(grp[0])
        legs.sort(
            key=lambda x: (
                -_leg_post_score(x),
                -float(x.get("stake_kelly") or 0.0),
            )
        )
        return legs[:24]

    pool = _select_best_legs(0.50)
    if len(pool) < 2:
        pool = _select_best_legs(0.45)
    if len(pool) < 2:
        return []

    def _eval_double(pair: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        step_cb = float(cfg_cb.get("stake_step_units", 0.5))
        min_u_cb = float(cfg_cb.get("min_stake_units", 0.5))
        max_u_cb = float(cfg_cb.get("combo_max_stake_units", 2.0))

        jp = 1.0
        jp_post = 1.0
        has_fair = True
        tot_odds = 1.0
        min_cm = 1.0
        has_dnb = False
        for lg in pair:
            mp = float(lg["model_prob"])
            jp *= mp
            mfp = lg.get("market_fair_prob")
            if mfp is not None:
                jp_post *= compute_bayesian_posterior(mp, float(mfp), model_weight=w_b)
            else:
                has_fair = False
                jp_post *= mp
            tot_odds *= float(lg["market_odds"])
            min_cm = min(min_cm, float(lg.get("context_multiplier", 1.0) or 1.0))
            if lg.get("market") == "dnb":
                has_dnb = True
        fair_odds = round(1.0 / max(jp, 1e-6), 2)
        ev_val = jp * tot_odds - 1.0
        ev_post_val = jp_post * tot_odds - 1.0
        edge_val = jp - (1.0 / tot_odds)
        p_rank = jp_post if has_fair else jp
        ev_rank = ev_post_val if has_fair else ev_val
        opt_score = (p_rank ** 1.8) * max(ev_rank, 0.0) * min_cm
        stake_u = compute_kelly_stake(
            p_rank,
            tot_odds,
            100.0,
            kelly_fraction=kelly_fraction * 0.5,
            max_stake_pct=max_u_cb / 100.0,
            min_stake_units=min_u_cb,
            max_ev_for_kelly=cfg_cb.get("max_ev_for_kelly"),
            stake_step=step_cb,
            odds_b_floor=cfg_cb.get("odds_b_floor"),
        )
        if stake_u <= 0 and ev_rank >= 0.02:
            stake_u = min_u_cb
        if jp >= 0.50:
            profile = "Doble Segura"
            profile_tone = "ok"
            profile_hint = "Alta probabilidad conjunta con valor positivo"
        elif jp >= 0.43:
            profile = "Doble Equilibrada"
            profile_tone = "accent"
            profile_hint = "Balance óptimo entre probabilidad y valor"
        else:
            profile = "Doble Valor Alto"
            profile_tone = "warn"
            profile_hint = "Mayor cuota y EV compuesto · stake conservador"
        return {
            "event_ids": [int(lg["event_id"]) for lg in pair],
            "n_legs": 2,
            "joint_prob": round(jp, 4),
            "joint_prob_post": round(jp_post, 4),
            "combined_odds": round(tot_odds, 2),
            "fair_odds": fair_odds,
            "ev": round(ev_val, 4),
            "ev_post": round(ev_post_val, 4),
            "edge": round(edge_val, 4),
            "opt_score": round(opt_score, 5),
            "stake_units": round(float(stake_u), 2),
            "stake_display": format_stake_units(stake_u),
            "has_dnb": has_dnb,
            "context_factor": round(min_cm, 3),
            "profile": profile,
            "profile_tone": profile_tone,
            "profile_hint": profile_hint,
            "legs": [
                {
                    "event_id": int(lg["event_id"]),
                    "event_date": lg.get("event_date", ""),
                    "date_short_es": lg.get("date_short_es", ""),
                    "kickoff_cot": lg.get("kickoff_cot", ""),
                    "is_today": bool(lg.get("is_today", False)),
                    "league_name": lg.get("league_name", ""),
                    "league_badge": lg.get("league_badge", ""),
                    "league_hue": lg.get("league_hue", 220),
                    "match": lg.get("match", ""),
                    "market": lg["market"],
                    "market_label": lg.get("market_label", lg["market"]),
                    "selection": lg["selection"],
                    "selection_label": lg.get("selection_label", lg["selection"]),
                    "model_prob": round(float(lg["model_prob"]), 4),
                    "market_odds": round(float(lg["market_odds"]), 2),
                    "ev": round(float(lg.get("ev") or 0.0), 4),
                }
                for lg in pair
            ],
        }

    all_doubles = [_eval_double(pair) for pair in itertools.combinations(pool, 2)]
    passing = [
        c for c in all_doubles
        if c["joint_prob"] >= 0.38 and c["ev"] >= 0.08 and c["ev_post"] >= 0.01 and c["combined_odds"] <= 4.50 and c["stake_units"] > 0
    ]
    if len(passing) < 3:
        passing = [
            c for c in all_doubles
            if c["joint_prob"] >= 0.34 and c["ev"] >= 0.06 and c["ev_post"] >= 0.005 and c["combined_odds"] <= 5.50 and c["stake_units"] > 0
        ]

    passing.sort(
        key=lambda c: (
            -c["opt_score"],
            -c["joint_prob"],
            -c["ev"],
            c["event_ids"],
        )
    )

    selected: list[dict[str, Any]] = []
    used_pairs: set[frozenset[int]] = set()
    event_counts: dict[int, int] = {}

    # 1ª pasada: aplicar límite de apariciones por partido para dar variedad real
    for cand in passing:
        if len(selected) >= max_combos:
            break
        pair_key = frozenset(cand["event_ids"])
        if pair_key in used_pairs:
            continue
        if max_appearances_per_event > 0 and any(
            event_counts.get(eid, 0) >= max_appearances_per_event for eid in cand["event_ids"]
        ):
            continue
        selected.append(cand)
        used_pairs.add(pair_key)
        for eid in cand["event_ids"]:
            event_counts[eid] = event_counts.get(eid, 0) + 1

    # 2ª pasada (solo si la jornada es pequeña y quedaron < 6 dobles): relajar el tope por partido
    min_desired = min(6, max_combos)
    if len(selected) < min_desired:
        for cand in passing:
            if len(selected) >= min_desired:
                break
            pair_key = frozenset(cand["event_ids"])
            if pair_key in used_pairs:
                continue
            selected.append(cand)
            used_pairs.add(pair_key)

    return selected
