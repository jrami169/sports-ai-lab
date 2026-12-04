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

import math
from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from src.core.config import get_sports_config
from src.core.db.models import (
    ContextSignal,
    Event,
    EventStat,
    League,
    ModelRun,
    PaperPick,
    Participant,
    Prediction,
    Sport,
)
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
}


def classify_confidence_label(stake_kelly: float) -> str:
    """Traduce el stake entero (1..5 u, donde 1 u = 1% del bank) en nivel de confianza."""
    sk = float(stake_kelly or 0.0)
    if sk >= 4.0:
        return "Alta"
    if sk >= 2.0:
        return "Media"
    return "Base"


def rank_event_picks(picks: list[Any]) -> dict[int, int]:
    """Asigna rango determinista por partido (1 = Pick Principal, 2+ = Secundarios).

    Ordena dentro de cada `event_id` por confianza/stake Kelly descendente,
    desempatando por EV, probabilidad del modelo e ID.
    """
    by_event: dict[int, list[Any]] = {}
    for pk in picks:
        eid = int(pk["event_id"] if isinstance(pk, dict) else pk.event_id)
        by_event.setdefault(eid, []).append(pk)

    ranks: dict[int, int] = {}
    for grp in by_event.values():
        grp_sorted = sorted(
            grp,
            key=lambda p: (
                -float(p["stake_kelly"] if isinstance(p, dict) else p.stake_kelly),
                -float(p["ev"] if isinstance(p, dict) else p.ev),
                -float(p["model_prob"] if isinstance(p, dict) else p.model_prob),
                int(p["id"] if isinstance(p, dict) else p.id),
            ),
        )
        for idx, p in enumerate(grp_sorted, 1):
            pid = int(p["id"] if isinstance(p, dict) else p.id)
            ranks[pid] = idx
    return ranks


def get_staking_config() -> dict[str, Any]:
    cfg = get_sports_config().get("staking", {})
    ctx_cfg = cfg.get("context_adjustments", {}) or {}
    return {
        "initial_bankroll_units": float(cfg.get("initial_bankroll_units", 100.0)),
        "kelly_fraction": float(cfg.get("kelly_fraction", 0.25)),
        "max_stake_pct": float(cfg.get("max_stake_pct", 0.05)),
        "min_stake_units": float(cfg.get("min_stake_units", 1.0)),
        "flat_stake_units": float(cfg.get("flat_stake_units", 1.0)),
        "min_ev": float(cfg.get("min_ev", 0.03)),
        "min_edge": float(cfg.get("min_edge", 0.02)),
        "min_model_prob": float(cfg.get("min_model_prob", 0.40)),
        "min_odds": float(cfg.get("min_odds", 1.25)),
        "max_odds": float(cfg.get("max_odds", 3.50)),
        "max_picks_per_event": cfg.get("max_picks_per_event"),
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
            "B_llm_pydantic": "Noticias/LLM",
        }.get(src_raw, src_raw)
        reason = f"baja {imp.upper()} en {team_lbl} ({src_clean})"

        ev_map = risk_by_ev.setdefault(eid, {})
        prev = ev_map.get(side)
        if prev is None or sev > _IMPACT_SEVERITY.get(prev[0], 0):
            ev_map[side] = (imp, reason)

    return risk_by_ev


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


def compute_kelly_stake(
    model_prob: float,
    market_odds: float,
    bankroll: float,
    *,
    kelly_fraction: float = 0.25,
    max_stake_pct: float = 0.05,
    min_stake_units: float = 1.0,
) -> float:
    """Calcula el stake en unidades enteras absolutas (Stake 1 = 1% del bankroll, tope 5 u)."""
    if bankroll <= 0 or market_odds <= 1.0 or not (0.0 < model_prob < 1.0):
        return 0.0
    b = market_odds - 1.0
    q = 1.0 - model_prob
    f_star = (model_prob * b - q) / b
    if f_star <= 0:
        return 0.0
    pct = min(max_stake_pct, kelly_fraction * f_star)
    # 1 unidad absoluta = 1% del bankroll (redondeo estándar sin decimales)
    raw_units = pct * 100.0
    max_units = max(1, int(math.floor(max_stake_pct * 100.0 + 0.5)))
    min_units = max(1, int(math.floor(min_stake_units + 0.5)))
    stake_int = int(math.floor(raw_units + 0.5))
    if stake_int < min_units:
        return 0.0
    stake_int = min(stake_int, max_units, int(math.floor(bankroll)))
    return float(stake_int) if stake_int >= min_units else 0.0


def apply_integer_context_stake(
    raw_stake: float,
    ctx_mult: float,
    *,
    min_stake_units: float = 1.0,
) -> float:
    """Aplica el multiplicador contextual manteniendo unidades enteras (1..5 u)."""
    raw_int = int(math.floor(float(raw_stake) + 0.5))
    if raw_int <= 0:
        return 0.0
    if ctx_mult >= 0.999:
        return float(raw_int)
    min_u = max(1, int(math.floor(min_stake_units + 0.5)))
    adj = int(math.floor(raw_int * ctx_mult + 0.5))
    if raw_int > min_u and ctx_mult <= 0.85 and adj >= raw_int:
        adj = raw_int - 1
    return float(max(min_u, adj))


def evaluate_pick_eligibility(
    model_prob: float,
    market_odds: float | None,
    market_fair_prob: float | None,
    *,
    min_ev: float = 0.03,
    min_edge: float = 0.02,
    min_model_prob: float = 0.40,
    min_odds: float = 1.25,
    max_odds: float = 3.50,
) -> tuple[bool, str | None, float | None, float | None]:
    """Evalúa las 4 compuertas de calidad de un pick.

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
        if float(val) <= 1.0:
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


def _current_bankroll_kelly(session: Session, initial_bankroll: float) -> float:
    settled_pnls = session.scalars(
        select(PaperPick.pnl_kelly).where(
            PaperPick.status.in_(["won", "lost", "void"]),
            PaperPick.pnl_kelly.is_not(None),
        )
    ).all()
    total_pnl = sum(float(x) for x in settled_pnls)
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
    cfg = get_staking_config()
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
            Event.event_date >= ref_today,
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

    current_bankroll = _current_bankroll_kelly(session, cfg["initial_bankroll_units"])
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
                    )
                    if raw_k > 0:
                        adj_k = apply_integer_context_stake(
                            raw_k, ctx_mult, min_stake_units=cfg["min_stake_units"]
                        )
                        ex.stake_kelly = adj_k
                    ex.context_multiplier = ctx_mult
                    ex.context_note = ctx_note
                    if ctx_mult < 1.0:
                        context_adjusted += 1

        eligible: list[dict[str, Any]] = []
        for cand in candidates:
            ok, _reason, ev_val, edge_val = evaluate_pick_eligibility(
                cand["model_prob"],
                cand["market_odds"],
                cand["market_fair_prob"],
                min_ev=cfg["min_ev"],
                min_edge=cfg["min_edge"],
                min_model_prob=cfg["min_model_prob"],
                min_odds=cfg["min_odds"],
                max_odds=cfg["max_odds"],
            )
            if ok and ev_val is not None:
                cand["ev"] = ev_val
                cand["edge"] = edge_val
                eligible.append(cand)

        eligible.sort(key=lambda x: x["ev"], reverse=True)
        existing_for_ev = sum(1 for (e_id, _, _) in existing_map if e_id == eid)
        max_per_ev = cfg["max_picks_per_event"]
        if max_per_ev is not None:
            remaining_slots = max(0, int(max_per_ev) - existing_for_ev)
        else:
            remaining_slots = len(eligible)

        ev_had_pick = existing_for_ev > 0
        new_for_ev = 0
        for cand in eligible:
            key = (eid, cand["market"], cand["selection"])
            if key in existing_map:
                ev_had_pick = True
                continue
            if new_for_ev >= remaining_slots:
                break
            raw_stake_k = compute_kelly_stake(
                cand["model_prob"],
                float(cand["market_odds"]),
                current_bankroll,
                kelly_fraction=cfg["kelly_fraction"],
                max_stake_pct=cfg["max_stake_pct"],
                min_stake_units=cfg["min_stake_units"],
            )
            if raw_stake_k <= 0:
                continue
            ctx_mult, ctx_note = compute_context_stake_adjustment(
                cand["market"], cand["selection"], ev_risk, cfg
            )
            stake_k = apply_integer_context_stake(
                raw_stake_k, ctx_mult, min_stake_units=cfg["min_stake_units"]
            )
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
            new_for_ev += 1
            ev_had_pick = True

        if ev_had_pick:
            events_with_picks += 1

    session.commit()
    return {
        "status": "ok",
        "model_run_id": latest_prod.id,
        "bankroll_kelly": current_bankroll,
        "events_checked": len(events),
        "events_with_picks": events_with_picks,
        "picks_created": picks_created,
        "closing_updated": closing_updated,
        "context_adjusted": context_adjusted,
    }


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
        for src in preferred:
            s_map = ev_odds[src]
            if all(k in s_map for k in group_keys):
                raw_vals = [float(s_map[k]) for k in group_keys]
                fps, _ = remove_vig_proportional(raw_vals, target_sum=target_sum)
                if all(fp is not None for fp in fps):
                    idx = group_keys.index(target_key)
                    chosen_pair = (float(raw_vals[idx]), float(fps[idx]), src)  # type: ignore[arg-type]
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

        outcome = settle_outcome_football(
            pick.market, pick.selection, int(ev.home_score), int(ev.away_score)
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
    """Genera el resumen completo de Paper Trading (Kelly 0.25x máx 5% vs Flat 1u), curva y desglose por mercado."""
    cfg = get_staking_config()
    init_bk = cfg["initial_bankroll_units"]

    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return {"initial_bankroll": init_bk, "total_picks": 0}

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
        )
        .join(Event, Event.id == PaperPick.event_id)
        .join(League, League.id == Event.league_id)
        .join(home_p, home_p.id == Event.home_id)
        .join(away_p, away_p.id == Event.away_id)
        .where(Event.sport_id == sport.id, PaperPick.status != "void_leakage")
        .order_by(
            Event.event_date.asc(),
            Event.event_datetime_utc.asc(),
            PaperPick.settled_at_utc.asc(),
            PaperPick.id.asc(),
        )
    ).all()

    pick_ranks = rank_event_picks([r[0] for r in rows])

    pending_picks = 0
    open_exp_k = 0.0
    open_exp_f = 0.0
    settled_rows: list[tuple[Any, ...]] = []
    for row in rows:
        if row[0].status == "pending":
            pending_picks += 1
            open_exp_k += float(row[0].stake_kelly)
            open_exp_f += float(row[0].stake_flat)
        else:
            settled_rows.append(row)

    won = sum(1 for r in settled_rows if r[0].status == "won")
    lost = sum(1 for r in settled_rows if r[0].status == "lost")
    void = sum(1 for r in settled_rows if r[0].status == "void")
    decided = won + lost

    staked_k = sum(float(r[0].stake_kelly) for r in settled_rows if r[0].status in ("won", "lost"))
    staked_f = sum(float(r[0].stake_flat) for r in settled_rows if r[0].status in ("won", "lost"))
    pnl_k = round(sum(float(r[0].pnl_kelly or 0.0) for r in settled_rows), 2)
    pnl_f = round(sum(float(r[0].pnl_flat or 0.0) for r in settled_rows), 2)

    bk_k = round(max(init_bk + pnl_k, 0.0), 2)
    bk_f = round(max(init_bk + pnl_f, 0.0), 2)

    def _agg_subset(subset_rows: list[tuple[Any, ...]], label: str) -> dict[str, Any]:
        s_pend = [r for r in subset_rows if r[0].status == "pending"]
        s_set = [r for r in subset_rows if r[0].status != "pending"]
        s_won = sum(1 for r in s_set if r[0].status == "won")
        s_lost = sum(1 for r in s_set if r[0].status == "lost")
        s_void = sum(1 for r in s_set if r[0].status == "void")
        s_dec = s_won + s_lost
        s_stk_k = sum(float(r[0].stake_kelly) for r in s_set if r[0].status in ("won", "lost"))
        s_stk_f = sum(float(r[0].stake_flat) for r in s_set if r[0].status in ("won", "lost"))
        s_pnl_k = round(sum(float(r[0].pnl_kelly or 0.0) for r in s_set), 2)
        s_pnl_f = round(sum(float(r[0].pnl_flat or 0.0) for r in s_set), 2)
        s_open_k = round(sum(float(r[0].stake_kelly) for r in s_pend), 2)
        s_open_f = round(sum(float(r[0].stake_flat) for r in s_pend), 2)
        avg_o = (
            round(sum(float(r[0].market_odds) for r in subset_rows) / len(subset_rows), 2)
            if subset_rows
            else None
        )
        avg_e = (
            round(sum(float(r[0].ev) for r in subset_rows) / len(subset_rows), 4)
            if subset_rows
            else None
        )
        return {
            "label": label,
            "total_picks": len(subset_rows),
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

    principal_rows = [r for r in rows if pick_ranks.get(int(r[0].id), 1) == 1]
    secondary_rows = [r for r in rows if pick_ranks.get(int(r[0].id), 1) > 1]
    by_tier = {
        "global": _agg_subset(rows, "Global (Todos los picks)"),
        "principal": _agg_subset(principal_rows, "Picks Principales (#1 por partido)"),
        "secundario": _agg_subset(secondary_rows, "Picks Secundarios (#2+ por partido)"),
    }

    # Curva de bankroll (Global Kelly, Solo Principales Kelly y Flat 1.0 u)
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
        }
    ]
    run_k = init_bk
    run_kp = init_bk
    run_f = init_bk
    for idx, r in enumerate(settled_rows, 1):
        p = r[0]
        is_prin = pick_ranks.get(int(p.id), 1) == 1
        run_k = round(max(run_k + float(p.pnl_kelly or 0.0), 0.0), 2)
        if is_prin:
            run_kp = round(max(run_kp + float(p.pnl_kelly or 0.0), 0.0), 2)
        run_f = round(max(run_f + float(p.pnl_flat or 0.0), 0.0), 2)
        curve_k.append(run_k)
        curve_kp.append(run_kp)
        curve_f.append(run_f)
        equity_points.append(
            {
                "step": idx,
                "date": r[1].isoformat(),
                "kelly": run_k,
                "kelly_principal": run_kp,
                "flat": run_f,
            }
        )

    clvs = [float(r[0].clv_pct) for r in settled_rows if r[0].clv_pct is not None]
    avg_clv = round(sum(clvs) / len(clvs), 4) if clvs else None

    def _group_settled(key_fn: Any, label_fn: Any) -> list[dict[str, Any]]:
        buckets: dict[str, dict[str, Any]] = {}
        for r in settled_rows:
            p = r[0]
            k = key_fn(r)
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
                },
            )
            st["total"] += 1
            if p.status == "won":
                st["won"] += 1
            elif p.status == "lost":
                st["lost"] += 1
            else:
                st["void"] += 1
            if p.status in ("won", "lost"):
                st["staked_kelly"] += float(p.stake_kelly)
                st["staked_flat"] += float(p.stake_flat)
            st["pnl_kelly"] += float(p.pnl_kelly or 0.0)
            st["pnl_flat"] += float(p.pnl_flat or 0.0)

        out_list: list[dict[str, Any]] = []
        for st in buckets.values():
            dec = st["won"] + st["lost"]
            st["win_rate"] = round(st["won"] / dec, 4) if dec > 0 else None
            st["staked_kelly"] = round(st["staked_kelly"], 2)
            st["staked_flat"] = round(st["staked_flat"], 2)
            st["pnl_kelly"] = round(st["pnl_kelly"], 2)
            st["pnl_flat"] = round(st["pnl_flat"], 2)
            st["yield_kelly"] = round(st["pnl_kelly"] / st["staked_kelly"], 4) if st["staked_kelly"] > 0 else None
            st["yield_flat"] = round(st["pnl_flat"] / st["staked_flat"], 4) if st["staked_flat"] > 0 else None
            out_list.append(st)
        return out_list

    by_market_list = sorted(
        _group_settled(lambda r: r[0].market, lambda k: MARKET_LABELS.get(k, k)),
        key=lambda x: -x["pnl_kelly"],
    )
    for bm in by_market_list:
        bm["market"] = bm["key"]

    by_league_list = sorted(
        _group_settled(lambda r: str(r[4]), lambda k: k),
        key=lambda x: -x["pnl_kelly"],
    )

    def _odds_band(r: tuple[Any, ...]) -> str:
        odd = float(r[0].market_odds)
        if odd <= 1.60:
            return "1_low"
        if odd <= 2.20:
            return "2_mid"
        return "3_high"

    odds_band_labels = {
        "1_low": "1.25 – 1.60 (Favoritos)",
        "2_mid": "1.61 – 2.20 (Equilibrados)",
        "3_high": "2.21 – 3.50 (Cuotas Altas)",
    }
    by_odds_band_list = sorted(
        _group_settled(_odds_band, lambda k: odds_band_labels.get(k, k)),
        key=lambda x: x["key"],
    )

    def _conf_band(r: tuple[Any, ...]) -> str:
        lbl = classify_confidence_label(float(r[0].stake_kelly))
        return {"Alta": "1_high", "Media": "2_mid", "Base": "3_base"}[lbl]

    conf_band_labels = {
        "1_high": "Confianza Alta (Stake 4 – 5)",
        "2_mid": "Confianza Media (Stake 2 – 3)",
        "3_base": "Confianza Base (Stake 1)",
    }
    by_confidence_list = sorted(
        _group_settled(_conf_band, lambda k: conf_band_labels.get(k, k)),
        key=lambda x: x["key"],
    )

    recent_settled = [
        {
            "event_date": r[1].isoformat(),
            "league_name": r[4],
            "match_label": f"{r[5]} vs {r[6]}",
            "score": f"{r[2]}-{r[3]}" if r[2] is not None else "—",
            "market_label": MARKET_LABELS.get(r[0].market, r[0].market),
            "selection_label": r[0].selection_label,
            "tier": "principal" if pick_ranks.get(int(r[0].id), 1) == 1 else "secundario",
            "model_prob": r[0].model_prob,
            "market_odds": r[0].market_odds,
            "ev": r[0].ev,
            "stake_kelly": r[0].stake_kelly,
            "stake_flat": r[0].stake_flat,
            "status": r[0].status,
            "pnl_kelly": round(float(r[0].pnl_kelly or 0.0), 2),
            "pnl_flat": round(float(r[0].pnl_flat or 0.0), 2),
            "clv_pct": r[0].clv_pct,
        }
        for r in reversed(settled_rows[-30:])
    ]

    return {
        "config": cfg,
        "initial_bankroll": init_bk,
        "total_picks": len(rows),
        "pending_picks": pending_picks,
        "open_exposure_kelly": round(open_exp_k, 2),
        "open_exposure_flat": round(open_exp_f, 2),
        "settled_picks": len(settled_rows),
        "won": won,
        "lost": lost,
        "void": void,
        "win_rate": round(won / decided, 4) if decided > 0 else None,
        "bankroll_kelly": bk_k,
        "pnl_kelly": pnl_k,
        "roi_kelly": round(pnl_k / init_bk, 4) if init_bk > 0 else 0.0,
        "yield_kelly": round(pnl_k / staked_k, 4) if staked_k > 0 else None,
        "max_drawdown_kelly": _max_drawdown(curve_k),
        "bankroll_flat": bk_f,
        "pnl_flat": pnl_f,
        "roi_flat": round(pnl_f / init_bk, 4) if init_bk > 0 else 0.0,
        "yield_flat": round(pnl_f / staked_f, 4) if staked_f > 0 else None,
        "max_drawdown_flat": _max_drawdown(curve_f),
        "avg_clv_pct": avg_clv,
        "equity_curve": equity_points,
        "by_tier": by_tier,
        "by_market": by_market_list,
        "by_league": by_league_list,
        "by_odds_band": by_odds_band_list,
        "by_confidence": by_confidence_list,
        "recent_settled": recent_settled,
    }
