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

from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from src.core.config import get_sports_config
from src.core.db.models import (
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
    "dnb": "Sin Empate (DNB)",
    "btts": "Ambos Anotan (BTTS)",
    "total_goals": "Goles Totales",
    "home_goals": "Goles Local",
    "away_goals": "Goles Visitante",
}


def get_staking_config() -> dict[str, Any]:
    cfg = get_sports_config().get("staking", {})
    return {
        "initial_bankroll_units": float(cfg.get("initial_bankroll_units", 100.0)),
        "kelly_fraction": float(cfg.get("kelly_fraction", 0.25)),
        "max_stake_pct": float(cfg.get("max_stake_pct", 0.05)),
        "min_stake_units": float(cfg.get("min_stake_units", 0.25)),
        "flat_stake_units": float(cfg.get("flat_stake_units", 1.0)),
        "min_ev": float(cfg.get("min_ev", 0.03)),
        "min_edge": float(cfg.get("min_edge", 0.02)),
        "min_model_prob": float(cfg.get("min_model_prob", 0.40)),
        "min_odds": float(cfg.get("min_odds", 1.25)),
        "max_odds": float(cfg.get("max_odds", 3.50)),
        "max_picks_per_event": cfg.get("max_picks_per_event"),
    }


def compute_kelly_stake(
    model_prob: float,
    market_odds: float,
    bankroll: float,
    *,
    kelly_fraction: float = 0.25,
    max_stake_pct: float = 0.05,
    min_stake_units: float = 0.25,
) -> float:
    """Calcula el stake en unidades abstractas con Kelly Fraccional acotado."""
    if bankroll <= 0 or market_odds <= 1.0 or not (0.0 < model_prob < 1.0):
        return 0.0
    b = market_odds - 1.0
    q = 1.0 - model_prob
    f_star = (model_prob * b - q) / b
    if f_star <= 0:
        return 0.0
    pct = min(max_stake_pct, kelly_fraction * f_star)
    stake = round(bankroll * pct, 2)
    if 0.0 < stake < min_stake_units and bankroll >= min_stake_units:
        stake = round(min_stake_units, 2)
    return min(stake, round(bankroll, 2))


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
    edge = round(model_prob - market_fair_prob, 5) if market_fair_prob is not None else None

    if model_prob < min_model_prob:
        return False, "low_probability", ev, edge
    if market_odds < min_odds:
        return False, "odds_too_low", ev, edge
    if market_odds > max_odds:
        return False, "odds_too_high", ev, edge
    if ev < min_ev:
        return False, "ev_below_threshold", ev, edge
    if edge is not None and edge < min_edge:
        return False, "edge_below_threshold", ev, edge

    return True, None, ev, edge


def _load_best_odds_for_events(
    session: Session,
    event_ids: list[int],
) -> dict[int, dict[str, tuple[float, str]]]:
    """Carga la mejor cuota por métrica según prioridad de fuente."""
    out: dict[int, dict[str, tuple[float, str]]] = {}
    if not event_ids:
        return out
    rows = session.execute(
        select(
            EventStat.event_id,
            EventStat.metric_name,
            EventStat.metric_value,
            EventStat.source,
        ).where(
            EventStat.event_id.in_(event_ids),
            EventStat.category == "odds",
        )
    ).all()
    for eid, m_name, val, src in rows:
        eid_i = int(eid)
        ev_map = out.setdefault(eid_i, {})
        prev = ev_map.get(str(m_name))
        new_p = ODDS_SOURCE_PRIORITY.get(str(src), 0)
        old_p = ODDS_SOURCE_PRIORITY.get(prev[1], -1) if prev else -1
        if new_p >= old_p:
            ev_map[str(m_name)] = (float(val), str(src))
    return out


def _extract_football_candidates(
    m_preds: dict[str, dict[str, Any]],
    ev_odds: dict[str, tuple[float, str]],
    home_name: str,
    away_name: str,
) -> list[dict[str, Any]]:
    """Extrae todas las selecciones evaluables de los 5 mercados de fútbol con su prob sin vig."""
    candidates: list[dict[str, Any]] = []

    def _process_group(
        market: str,
        items: list[tuple[str, str, float, str]],
    ) -> None:
        # items: (selection_key, selection_label, model_prob, odds_key)
        raw_odds = [ev_odds.get(ok, (None, None))[0] for _, _, _, ok in items]
        sources = [ev_odds.get(ok, (None, None))[1] for _, _, _, ok in items]
        fair_probs: list[float | None] = [None] * len(items)
        if all(o is not None and o > 1.0 for o in raw_odds):
            fps, _ = remove_vig_proportional([float(o) for o in raw_odds])
            fair_probs = fps
        for (sel_key, sel_label, m_prob, ok), m_odd, src, fp in zip(items, raw_odds, sources, fair_probs):
            candidates.append(
                {
                    "market": market,
                    "selection": sel_key,
                    "selection_label": sel_label,
                    "odds_key": ok,
                    "odds_source": src or "unknown",
                    "model_prob": float(m_prob),
                    "market_odds": float(m_odd) if m_odd is not None else None,
                    "market_fair_prob": float(fp) if fp is not None else None,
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

    Si `include_started=True` (uso manual para retro-generar la jornada inicial de hoy con
    predicciones y cuotas ya guardadas en SQLite), permite generar picks para partidos
    iniciados o terminados hoy, sellando su timestamp con `kickoff - 5 min` cuando la
    predicción ya existía antes del inicio.
    """
    cfg = get_staking_config()
    ref_today = today or date.today()
    now_utc = datetime.now(timezone.utc)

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
        return {"status": "no_scheduled_events", "picks_created": 0, "closing_updated": 0}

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

    odds_by_ev = _load_best_odds_for_events(session, ev_ids)

    existing_rows = session.scalars(
        select(PaperPick).where(
            PaperPick.model_run_id == latest_prod.id,
            PaperPick.event_id.in_(ev_ids),
        )
    ).all()
    existing_map: dict[tuple[int, str, str], PaperPick] = {
        (p.event_id, p.market, p.selection): p for p in existing_rows
    }

    current_bankroll = _current_bankroll_kelly(session, cfg["initial_bankroll_units"])
    picks_created = 0
    closing_updated = 0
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

        m_preds = preds_by_ev.get(eid)
        ev_odds = odds_by_ev.get(eid)
        if not m_preds or not ev_odds:
            continue

        candidates = _extract_football_candidates(
            m_preds, ev_odds, str(ev["home_name"]), str(ev["away_name"])
        )

        # Actualizar closing_odds en picks ya sellados (solo mientras el partido siga pre-partido)
        if not started:
            for cand in candidates:
                key = (eid, cand["market"], cand["selection"])
                if key in existing_map and cand["market_odds"] is not None:
                    ex = existing_map[key]
                    if ex.status == "pending" and ex.closing_odds != cand["market_odds"]:
                        ex.closing_odds = cand["market_odds"]
                        closing_updated += 1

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
        max_per_ev = cfg["max_picks_per_event"]
        if max_per_ev is not None:
            eligible = eligible[: int(max_per_ev)]

        ev_had_pick = False
        for cand in eligible:
            key = (eid, cand["market"], cand["selection"])
            if key in existing_map:
                ev_had_pick = True
                continue
            stake_k = compute_kelly_stake(
                cand["model_prob"],
                float(cand["market_odds"]),
                current_bankroll,
                kelly_fraction=cfg["kelly_fraction"],
                max_stake_pct=cfg["max_stake_pct"],
                min_stake_units=cfg["min_stake_units"],
            )
            if stake_k <= 0:
                continue
            seal_ts = (
                kickoff - timedelta(minutes=5)
                if (started and kickoff is not None)
                else now_utc
            )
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
                bankroll_at_pick=current_bankroll,
                closing_odds=round(float(cand["market_odds"]), 4),
                status="pending",
                created_at_utc=seal_ts,
            )
            session.add(pick)
            existing_map[key] = pick
            picks_created += 1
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

    now_utc = datetime.now(timezone.utc)
    counts = {"settled": 0, "won": 0, "lost": 0, "void": 0, "rejected_leakage": 0}

    for pick, ev in rows:
        created = pick.created_at_utc
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        is_leaked = False
        if ev.event_datetime_utc is not None:
            ko = ev.event_datetime_utc
            if ko.tzinfo is None:
                ko = ko.replace(tzinfo=timezone.utc)
            if created > ko:
                is_leaked = True
        elif created.date() > ev.event_date:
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

        if pick.closing_odds and pick.closing_odds > 1.0:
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
        .order_by(Event.event_date.asc(), PaperPick.id.asc())
    ).all()

    pending_picks = 0
    settled_rows: list[tuple[Any, ...]] = []
    for row in rows:
        if row[0].status == "pending":
            pending_picks += 1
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

    bk_k = round(init_bk + pnl_k, 2)
    bk_f = round(init_bk + pnl_f, 2)

    # Curva de bankroll
    curve_k = [init_bk]
    curve_f = [init_bk]
    equity_points: list[dict[str, Any]] = [
        {"step": 0, "date": "Inicio", "kelly": init_bk, "flat": init_bk}
    ]
    run_k = init_bk
    run_f = init_bk
    for idx, r in enumerate(settled_rows, 1):
        p = r[0]
        run_k = round(run_k + float(p.pnl_kelly or 0.0), 2)
        run_f = round(run_f + float(p.pnl_flat or 0.0), 2)
        curve_k.append(run_k)
        curve_f.append(run_f)
        equity_points.append(
            {"step": idx, "date": r[1].isoformat(), "kelly": run_k, "flat": run_f}
        )

    clvs = [float(r[0].clv_pct) for r in settled_rows if r[0].clv_pct is not None]
    avg_clv = round(sum(clvs) / len(clvs), 4) if clvs else None

    # Desglose por mercado de picks liquidados
    mkt_stats: dict[str, dict[str, Any]] = {}
    for r in settled_rows:
        p = r[0]
        st = mkt_stats.setdefault(
            p.market,
            {
                "market": p.market,
                "label": MARKET_LABELS.get(p.market, p.market),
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

    by_market_list: list[dict[str, Any]] = []
    for st in mkt_stats.values():
        dec = st["won"] + st["lost"]
        st["win_rate"] = round(st["won"] / dec, 4) if dec > 0 else None
        st["pnl_kelly"] = round(st["pnl_kelly"], 2)
        st["pnl_flat"] = round(st["pnl_flat"], 2)
        st["yield_kelly"] = round(st["pnl_kelly"] / st["staked_kelly"], 4) if st["staked_kelly"] > 0 else None
        st["yield_flat"] = round(st["pnl_flat"] / st["staked_flat"], 4) if st["staked_flat"] > 0 else None
        by_market_list.append(st)

    recent_settled = [
        {
            "event_date": r[1].isoformat(),
            "league_name": r[4],
            "match_label": f"{r[5]} vs {r[6]}",
            "score": f"{r[2]}-{r[3]}" if r[2] is not None else "—",
            "market_label": MARKET_LABELS.get(r[0].market, r[0].market),
            "selection_label": r[0].selection_label,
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
        "by_market": by_market_list,
        "recent_settled": recent_settled,
    }
