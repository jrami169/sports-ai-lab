"""Generador determinista del Dashboard HTML interactivo local (Pilar 7 + Motor de Valor).

Regla de arquitectura:
- src/core/ nunca importa lógica específica de un deporte.
- Lee exclusivamente de SQLite (events, predictions, event_stats[odds], context_signals,
  model_runs, eval_metrics, llm_usage_logs) y renderiza HTML autónomo (100% offline, autoescape XSS).
"""

from __future__ import annotations

import json
import math
import re
import zlib
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from src.core.config import PROJECT_ROOT, get_sports_config
from src.core.db.models import (
    ContextSignal,
    EvalMetric,
    Event,
    EventStat,
    League,
    LlmUsageLog,
    ModelRun,
    PaperPick,
    Participant,
    Prediction,
    Sport,
)
from src.core.evals.picks import (
    MARKET_LABELS,
    build_perf_scopes_payload,
    build_suggested_parlays,
    classify_confidence_label,
    format_stake_units,
    get_staking_config,
    rank_event_picks,
    select_non_overlapping_event_picks,
    summarize_paper_trading,
)
from src.core.evals.pick_narrative import (
    LEAGUE_FLAGS,
    _describe_team_form,
    build_deterministic_pick_analysis,
    build_pick_factsheet,
    build_team_recent_form,
)
from src.core.evals.score_matrix import (
    matrix_from_predictions_dict,
    suggest_best_value_sgp_pick,
    suggest_dynamic_sgp_combos,
    top_scores_from_matrix,
)
from src.core.dashboard.match_analytics import (
    compute_comparison_bars,
    compute_h2h,
    compute_league_standings,
    compute_soccerstats_splits,
    compute_team_streaks,
    load_football_history,
    recent_match_stat_avgs,
)
from src.core.evals.value import evaluate_selection_value, remove_vig_proportional

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_DASHBOARD_PATH = PROJECT_ROOT / "output" / "dashboard" / "index.html"

_WEEKDAYS_ES = ("Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom")
_MONTHS_ES = ("", "Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic")
_IGNORE_MONOGRAM_TOKENS = {"fc", "cf", "ac", "as", "ss", "sc", "sv", "rb", "vfb", "vfl", "tsg", "rcd", "cd", "ud", "sd", "de", "la", "el", "the", "1.", "fsv"}


_ALLOWED_LOGO_PREFIXES = (
    "https://a.espncdn.com/",
    "https://a1.espncdn.com/",
    "https://s.espncdn.com/",
)


def _safe_logo_url(meta: dict[str, Any] | None, key: str = "logo_url") -> str | None:
    if not isinstance(meta, dict):
        return None
    url = meta.get(key)
    if isinstance(url, str):
        u = url.strip()
        if any(u.startswith(p) for p in _ALLOWED_LOGO_PREFIXES):
            return u
    return None


def _team_monogram(name: str) -> str:
    """Genera un monograma limpio de 2–3 letras para el escudo determinista del equipo/jugador."""
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", name or "").strip()
    tokens = [t for t in cleaned.split() if t]
    if not tokens:
        return "EQ"
    meaningful = [t for t in tokens if t.lower() not in _IGNORE_MONOGRAM_TOKENS] or tokens
    if len(meaningful) == 1:
        return meaningful[0][:3].upper()
    if len(meaningful) == 2:
        return (meaningful[0][0] + meaningful[1][:2]).upper()
    return "".join(t[0] for t in meaningful[:3]).upper()


def _name_hue(name: str) -> int:
    """Devuelve un tono HSL estable (0..359) por nombre para distinguir escudos sin imágenes externas."""
    return int(zlib.crc32((name or "").encode("utf-8")) % 360)


def _league_badge_code(league_code: str, country: str, league_name: str) -> str:
    """Código corto de competición (ej. ENG, ESP, GER, ITA)."""
    if league_code and "-" in league_code:
        prefix = league_code.split("-", 1)[0].strip().upper()
        if 2 <= len(prefix) <= 4 and prefix.isalpha():
            return prefix
    if country:
        return re.sub(r"[^A-Za-z]", "", country)[:3].upper() or "INT"
    return re.sub(r"[^A-Za-z]", "", league_name)[:3].upper() or "LIG"


def _stake_bars(stake_units: float) -> int:
    """Mapea el stake (0.5..4.0 u v2 / 1..5 u legado) a 1..5 barras visuales."""
    return max(1, min(5, int(math.ceil(float(stake_units or 0.5)))))


def _prob_tone(prob: float) -> str:
    """Semáforo discreto estilo Outlier: verde >=65%, ámbar 50-65%, neutro <50%."""
    p = float(prob or 0.0)
    if p >= 0.65:
        return "high"
    if p >= 0.50:
        return "mid"
    return "low"


def _format_date_es(d: date, ref_today: date) -> dict[str, Any]:
    wd = _WEEKDAYS_ES[d.weekday()]
    mo = _MONTHS_ES[d.month]
    is_today = d == ref_today
    if is_today:
        display = f"Hoy · {d.day:02d} {mo}"
    elif d == ref_today + timedelta(days=1):
        display = f"Mañana · {d.day:02d} {mo}"
    else:
        display = f"{wd} {d.day:02d} {mo}"
    return {
        "weekday_short": wd,
        "day_num": f"{d.day:02d}",
        "month_short": mo,
        "short_label": f"{d.day:02d} {mo}",
        "display_label": display,
    }


def _load_rag_doc_count() -> int:
    cfg = get_sports_config().get("rag", {})
    docs_path = (PROJECT_ROOT / cfg.get("store_dir", "data/rag_store") / "documents.json").resolve()
    if not docs_path.exists():
        return 0
    try:
        raw = json.loads(docs_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return len(raw.get("documents", []))
        if isinstance(raw, list):
            return len(raw)
    except Exception:  # noqa: BLE001
        return 0
    return 0


def _build_match_value_rows(
    *,
    home_name: str,
    away_name: str,
    m_preds: dict[str, dict[str, Any]],
    m_odds: dict[str, tuple[float, str]],
    min_ev: float,
    min_edge: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Construye evaluación completa (Cuota Justa, Mercado sin vig, Edge, EV) para los 5 mercados."""

    def _eval_group(
        market_label: str,
        selections: list[tuple[str, float, str]],
        *,
        target_sum: float = 1.0,
    ) -> tuple[list[dict[str, Any]], float | None]:
        raw_odds = [m_odds[key][0] if key in m_odds else None for _, _, key in selections]
        sources = [m_odds[key][1] if key in m_odds else None for _, _, key in selections]
        fair_probs, vig = remove_vig_proportional(raw_odds, target_sum=target_sum)
        rows: list[dict[str, Any]] = []
        for idx, (label, prob, okey) in enumerate(selections):
            ev_obj = evaluate_selection_value(
                model_prob=prob,
                market_odds=raw_odds[idx],
                market_fair_prob=fair_probs[idx],
                min_value_ev=min_ev,
                min_value_edge=min_edge,
            )
            row = {
                "market_label": market_label,
                "selection_label": label,
                "odds_key": okey,
                "source": sources[idx],
                **asdict(ev_obj),
            }
            rows.append(row)
        return rows, vig

    tables: dict[str, Any] = {}
    value_hits: list[dict[str, Any]] = []

    def _collect(rows: list[dict[str, Any]]) -> None:
        for r in rows:
            if r["verdict"] == "VALUE":
                value_hits.append(r)

    # 1. 1X2
    if "1x2" in m_preds:
        p = m_preds["1x2"]
        rows, vig = _eval_group(
            "1X2",
            [
                (f"Gana {home_name}", p["home"], "odds_1x2_home"),
                ("Empate", p["draw"], "odds_1x2_draw"),
                (f"Gana {away_name}", p["away"], "odds_1x2_away"),
            ],
        )
        tables["1x2"] = {"rows": rows, "vig": vig}
        _collect(rows)

    # 1B. Doble Oportunidad (1X, 12, X2) — target_sum=2.0; deriva desde 1X2 si faltan cuotas directas
    if "double_chance" in m_preds or "1x2" in m_preds:
        dc = m_preds.get("double_chance")
        if dc is None:
            p1 = m_preds["1x2"]
            dc = {
                "1x": min(float(p1["home"]) + float(p1["draw"]), 0.9999),
                "12": min(float(p1["home"]) + float(p1["away"]), 0.9999),
                "2x": min(float(p1["draw"]) + float(p1["away"]), 0.9999),
            }
        rows, vig = _eval_group(
            "Doble Oportunidad (1X/X2)",
            [
                (f"{home_name} o Empate (1X)", float(dc["1x"]), "odds_dc_1x"),
                (f"{home_name} o {away_name} (12)", float(dc["12"]), "odds_dc_12"),
                (f"Empate o {away_name} (X2)", float(dc["2x"]), "odds_dc_2x"),
            ],
            target_sum=2.0,
        )
        if vig is None and "1x2" in tables and tables["1x2"]["rows"][0]["market_fair_prob"] is not None:
            r1x2 = tables["1x2"]["rows"]
            ph_nv = float(r1x2[0]["market_fair_prob"])
            pd_nv = float(r1x2[1]["market_fair_prob"])
            pa_nv = float(r1x2[2]["market_fair_prob"])
            dc_mkt_probs = [round(ph_nv + pd_nv, 5), round(ph_nv + pa_nv, 5), round(pd_nv + pa_nv, 5)]
            for idx, sel_p in enumerate((float(dc["1x"]), float(dc["12"]), float(dc["2x"]))):
                if rows[idx]["market_fair_prob"] is None:
                    rows[idx]["market_fair_prob"] = dc_mkt_probs[idx]
                    rows[idx]["edge"] = round(sel_p - dc_mkt_probs[idx], 5)
                    rows[idx]["source"] = "espn_1x2_derived"
        tables["double_chance"] = {"rows": rows, "vig": vig}
        _collect(rows)

    # 2. DNB (si falta cuota directa, deriva la probabilidad justa de mercado gratis desde 1X2)
    if "dnb" in m_preds:
        p = m_preds["dnb"]
        rows, vig = _eval_group(
            "Sin Empate (DNB)",
            [
                (f"{home_name} (DNB)", p["home"], "odds_dnb_home"),
                (f"{away_name} (DNB)", p["away"], "odds_dnb_away"),
            ],
        )
        if vig is None and "1x2" in tables and tables["1x2"]["rows"][0]["market_fair_prob"] is not None:
            r1x2 = tables["1x2"]["rows"]
            ph_nv = float(r1x2[0]["market_fair_prob"])
            pa_nv = float(r1x2[2]["market_fair_prob"])
            denom = ph_nv + pa_nv
            if denom > 0:
                dnb_mkt_probs = [round(ph_nv / denom, 5), round(pa_nv / denom, 5)]
                for idx, sel_p in enumerate((float(p["home"]), float(p["away"]))):
                    if rows[idx]["market_fair_prob"] is None:
                        rows[idx]["market_fair_prob"] = dnb_mkt_probs[idx]
                        rows[idx]["edge"] = round(sel_p - dnb_mkt_probs[idx], 5)
                        rows[idx]["source"] = "espn_1x2_derived"
        tables["dnb"] = {"rows": rows, "vig": vig}
        _collect(rows)

    # 3. BTTS
    if "btts" in m_preds:
        p = m_preds["btts"]
        rows, vig = _eval_group(
            "Ambos Anotan (BTTS)",
            [
                ("Sí anotan ambos", p["yes"], "odds_btts_yes"),
                ("No anotan ambos", p["no"], "odds_btts_no"),
            ],
        )
        tables["btts"] = {"rows": rows, "vig": vig}
        _collect(rows)

    # 4. Goles Totales (1.5, 2.5, 3.5)
    if "total_goals" in m_preds:
        p = m_preds["total_goals"]
        tot_rows: list[dict[str, Any]] = []
        for lbl, pkey, osuf in (("1.5", "over_15", "15"), ("2.5", "over_25", "25"), ("3.5", "over_35", "35")):
            ov_p = float(p[pkey])
            un_p = max(1.0 - ov_p, 1e-6)
            r_pair, vig = _eval_group(
                f"Total Goles {lbl}",
                [
                    (f"Más de {lbl}", ov_p, f"odds_total_over_{osuf}"),
                    (f"Menos de {lbl}", un_p, f"odds_total_under_{osuf}"),
                ],
            )
            tot_rows.extend(r_pair)
            _collect(r_pair)
        tables["total_goals"] = {"expected": p["expected"], "rows": tot_rows}

    # 5. Goles por Equipo (Local y Visitante: 0.5, 1.5, 2.5)
    for side_key, team_name, prefix in (
        ("home_goals", home_name, "home"),
        ("away_goals", away_name, "away"),
    ):
        if side_key in m_preds:
            p = m_preds[side_key]
            side_rows: list[dict[str, Any]] = []
            for lbl, pkey, osuf in (("0.5", "over_05", "05"), ("1.5", "over_15", "15"), ("2.5", "over_25", "25")):
                ov_p = float(p[pkey])
                un_p = max(1.0 - ov_p, 1e-6)
                r_pair, _ = _eval_group(
                    f"Goles {team_name} {lbl}",
                    [
                        (f"Más de {lbl}", ov_p, f"odds_{prefix}_over_{osuf}"),
                        (f"Menos de {lbl}", un_p, f"odds_{prefix}_under_{osuf}"),
                    ],
                )
                side_rows.extend(r_pair)
                _collect(r_pair)
            tables[side_key] = {"expected": p["expected"], "rows": side_rows}

    return tables, value_hits


def collect_dashboard_data(
    session: Session,
    *,
    sport_code: str = "football",
    days_ahead: int = 7,
    today: date | None = None,
) -> dict[str, Any]:
    """Recopila todos los datos verificados desde SQLite para renderizar el dashboard."""
    now_utc = datetime.now(timezone.utc)
    bogota_tz = timezone(timedelta(hours=-5))
    ref_today = today or now_utc.astimezone(bogota_tz).date()
    cfg = get_sports_config()
    odds_cfg = cfg.get("odds", {})
    sport_cfg = cfg.get("sports", {}).get(sport_code, {})
    espn_slug_by_code = {
        str(lg_cfg.get("code", "")): str(lg_cfg.get("espn_slug", ""))
        for lg_cfg in sport_cfg.get("leagues", [])
        if lg_cfg.get("code") and lg_cfg.get("espn_slug")
    }
    league_cfg_by_code = {
        str(lg_cfg.get("code", "")): lg_cfg
        for lg_cfg in sport_cfg.get("leagues", [])
        if lg_cfg.get("code")
    }
    league_logos_by_name: dict[str, dict[str, Any]] = {}
    all_sports_cfgs = list((cfg.get("sports") or {}).values())
    if sport_cfg and sport_cfg not in all_sports_cfgs:
        all_sports_cfgs.append(sport_cfg)
    for sp_c_cfg in all_sports_cfgs:
        if not isinstance(sp_c_cfg, dict):
            continue
        for lg_cfg in sp_c_cfg.get("leagues", []):
            l_name = str(lg_cfg.get("name", "")).strip()
            if not l_name or l_name in league_logos_by_name:
                continue
            l_code = str(lg_cfg.get("code", ""))
            l_country = str(lg_cfg.get("country", ""))
            league_logos_by_name[l_name] = {
                "logo": _safe_logo_url(lg_cfg, "logo_url"),
                "logo_dark": _safe_logo_url(lg_cfg, "logo_dark_url") or _safe_logo_url(lg_cfg, "logo_url"),
                "badge": _league_badge_code(l_code, l_country, l_name),
                "hue": _name_hue(l_name),
            }
    staking_cfg = get_staking_config()
    min_ev = float(odds_cfg.get("value_min_ev", 0.03))
    min_edge = float(odds_cfg.get("value_min_edge", 0.02))

    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        raise RuntimeError(f"Deporte '{sport_code}' no encontrado en SQLite.")

    latest_prod = session.scalar(
        select(ModelRun)
        .where(ModelRun.sport_id == sport.id, ModelRun.run_type == "production")
        .order_by(ModelRun.id.desc())
    )

    home_p = aliased(Participant)
    away_p = aliased(Participant)

    upcoming_rows = session.execute(
        select(
            Event.id,
            Event.league_id,
            Event.season,
            Event.event_date,
            Event.event_datetime_utc,
            Event.status,
            Event.home_score,
            Event.away_score,
            Event.home_id,
            Event.away_id,
            Event.external_ids_json.label("external_ids_json"),
            League.code.label("league_code"),
            League.name.label("league_name"),
            League.country.label("league_country"),
            League.metadata_json.label("league_meta"),
            home_p.canonical_name.label("home_name"),
            away_p.canonical_name.label("away_name"),
            home_p.metadata_json.label("home_meta"),
            away_p.metadata_json.label("away_meta"),
        )
        .join(League, League.id == Event.league_id)
        .join(home_p, home_p.id == Event.home_id)
        .join(away_p, away_p.id == Event.away_id)
        .where(
            Event.sport_id == sport.id,
            Event.event_date >= ref_today,
            Event.event_date <= ref_today + timedelta(days=days_ahead),
        )
        .order_by(Event.event_date, Event.event_datetime_utc, League.name, Event.id)
    ).mappings().all()

    event_ids = [int(r["id"]) for r in upcoming_rows]
    event_ko_map: dict[int, datetime | None] = {}
    for r in upcoming_rows:
        ko = r["event_datetime_utc"]
        if ko is not None and ko.tzinfo is None:
            ko = ko.replace(tzinfo=timezone.utc)
        elif ko is not None:
            ko = ko.astimezone(timezone.utc)
        event_ko_map[int(r["id"])] = ko

    preds_by_event: dict[int, dict[str, dict[str, Any]]] = {}
    if event_ids:
        pred_rows = session.scalars(
            select(Prediction)
            .join(ModelRun, ModelRun.id == Prediction.model_run_id)
            .where(
                ModelRun.sport_id == sport.id,
                ModelRun.run_type == "production",
                Prediction.event_id.in_(event_ids),
            )
            .order_by(ModelRun.id.asc(), Prediction.id.asc())
        ).all()
        for pr in pred_rows:
            preds_by_event.setdefault(pr.event_id, {})[pr.market] = dict(pr.prediction_json)

    # Cargar Elo pre-partido y cuotas de mercado promediadas multi-casa por grupo completo y pre-kickoff
    elo_by_event: dict[int, dict[str, float]] = {}
    raw_odds_by_src: dict[int, dict[str, dict[str, float]]] = {}
    source_priority = {
        "oddspapi_pinnacle": 4,
        "oddspapi_bet365": 3,
        "the_odds_api": 2,
        "espn_draftkings": 1,
    }
    market_groups: tuple[tuple[tuple[str, ...], float], ...] = (
        (("odds_1x2_home", "odds_1x2_draw", "odds_1x2_away"), 1.0),
        (("odds_dc_1x", "odds_dc_12", "odds_dc_2x"), 2.0),
        (("odds_dnb_home", "odds_dnb_away"), 1.0),
        (("odds_btts_yes", "odds_btts_no"), 1.0),
        (("odds_total_over_15", "odds_total_under_15"), 1.0),
        (("odds_total_over_25", "odds_total_under_25"), 1.0),
        (("odds_total_over_35", "odds_total_under_35"), 1.0),
        (("odds_home_over_05", "odds_home_under_05"), 1.0),
        (("odds_home_over_15", "odds_home_under_15"), 1.0),
        (("odds_home_over_25", "odds_home_under_25"), 1.0),
        (("odds_away_over_05", "odds_away_under_05"), 1.0),
        (("odds_away_over_15", "odds_away_under_15"), 1.0),
        (("odds_away_over_25", "odds_away_under_25"), 1.0),
    )

    if event_ids:
        stat_rows = session.execute(
            select(
                EventStat.event_id,
                EventStat.side,
                EventStat.category,
                EventStat.metric_name,
                EventStat.metric_value,
                EventStat.source,
                EventStat.recorded_at_utc,
            )
            .where(
                EventStat.event_id.in_(event_ids),
                EventStat.category.in_(["rating", "odds"]),
            )
            .order_by(EventStat.id.asc())
        ).all()
        for eid, side, cat, m_name, val, src, rec_at in stat_rows:
            eid_i = int(eid)
            if cat == "rating" and m_name == "elo_pre":
                elo_by_event.setdefault(eid_i, {})[str(side)] = round(float(val), 1)
            elif cat == "odds":
                if val is None or float(val) <= 1.01:
                    continue
                ko = event_ko_map.get(eid_i)
                if ko is not None and rec_at is not None:
                    rec_utc = rec_at.replace(tzinfo=timezone.utc) if rec_at.tzinfo is None else rec_at.astimezone(timezone.utc)
                    if rec_utc > ko:
                        continue
                raw_odds_by_src.setdefault(eid_i, {}).setdefault(str(src), {})[str(m_name)] = float(val)

    odds_by_event: dict[int, dict[str, tuple[float, str]]] = {}
    for eid_i, src_map in raw_odds_by_src.items():
        ranked_sources = sorted(src_map.keys(), key=lambda s: -source_priority.get(s, 0))
        chosen = odds_by_event.setdefault(eid_i, {})
        for grp, t_sum in market_groups:
            valid_sources: list[str] = []
            for src in ranked_sources:
                s_odds = src_map[src]
                if all(k in s_odds for k in grp):
                    fps, _ = remove_vig_proportional([s_odds[k] for k in grp], target_sum=t_sum)
                    if all(fp is not None for fp in fps):
                        valid_sources.append(src)
            if valid_sources:
                src_label = (
                    f"consensus_{len(valid_sources)}books"
                    if len(valid_sources) > 1
                    else valid_sources[0]
                )
                for k in grp:
                    avg_val = round(
                        sum(float(src_map[s][k]) for s in valid_sources) / len(valid_sources),
                        4,
                    )
                    chosen[k] = (avg_val, src_label)

    signals_by_event: dict[int, list[ContextSignal]] = {}
    if event_ids:
        sig_rows = session.scalars(
            select(ContextSignal)
            .where(ContextSignal.event_id.in_(event_ids))
            .order_by(ContextSignal.id.desc())
        ).all()
        for sig in sig_rows:
            signals_by_event.setdefault(sig.event_id, []).append(sig)

    picks_by_event: dict[int, list[dict[str, Any]]] = {}
    if event_ids:
        pick_rows = session.scalars(
            select(PaperPick)
            .join(ModelRun, ModelRun.id == PaperPick.model_run_id)
            .where(
                ModelRun.sport_id == sport.id,
                ModelRun.run_type == "production",
                PaperPick.event_id.in_(event_ids),
                PaperPick.status != "void_leakage",
            )
            .order_by(PaperPick.stake_kelly.desc(), PaperPick.ev.desc(), PaperPick.id.asc())
        ).all()
        raw_by_event: dict[int, list[PaperPick]] = {}
        for pk in pick_rows:
            raw_by_event.setdefault(int(pk.event_id), []).append(pk)
        filtered_pick_rows: list[PaperPick] = []
        for ev_pks in raw_by_event.values():
            filtered_pick_rows.extend(
                select_non_overlapping_event_picks(
                    ev_pks,
                    max_picks_per_event=staking_cfg["max_picks_per_event"],
                    deduplicate_overlaps=staking_cfg["deduplicate_overlapping_markets"],
                )
            )
        pick_ranks = rank_event_picks(filtered_pick_rows)
        for pk in filtered_pick_rows:
            rank = pick_ranks.get(int(pk.id), 1)
            picks_by_event.setdefault(pk.event_id, []).append(
                {
                    "id": pk.id,
                    "pick_rank": rank,
                    "is_principal": rank == 1,
                    "tier": "principal" if rank == 1 else "secundario",
                    "confidence_label": classify_confidence_label(float(pk.stake_kelly)),
                    "market": pk.market,
                    "market_label": MARKET_LABELS.get(pk.market, pk.market),
                    "selection": pk.selection,
                    "selection_label": pk.selection_label,
                    "odds_source": pk.odds_source,
                    "model_prob": pk.model_prob,
                    "prob_tone": _prob_tone(float(pk.model_prob)),
                    "fair_odds": round(1.0 / max(float(pk.model_prob), 1e-4), 2),
                    "market_odds": pk.market_odds,
                    "market_fair_prob": pk.market_fair_prob,
                    "edge": pk.edge,
                    "ev": pk.ev,
                    "stake_kelly": pk.stake_kelly,
                    "stake_display": format_stake_units(float(pk.stake_kelly)),
                    "stake_bars": _stake_bars(float(pk.stake_kelly)),
                    "stake_flat": pk.stake_flat,
                    "context_multiplier": float(pk.context_multiplier if pk.context_multiplier is not None else 1.0),
                    "context_note": pk.context_note,
                    "status": pk.status,
                    "pnl_kelly": pk.pnl_kelly,
                    "pnl_flat": pk.pnl_flat,
                }
            )
        for ev_list in picks_by_event.values():
            ev_list.sort(key=lambda item: (item["pick_rank"], item["id"]))

    # Historial causal para Rachas, Comparativa pre-partido, Splits, H2H y Clasificación
    if upcoming_rows:
        finished_history, recent_match_stats, participants_by_id, leagues_by_id_hist = load_football_history(
            session, sport_code=sport_code
        )
    else:
        finished_history, recent_match_stats, participants_by_id, leagues_by_id_hist = [], {}, {}, {}
    standings_cache: dict[tuple[int, str, date], dict[str, Any]] = {}

    matches: list[dict[str, Any]] = []
    leagues_present: set[str] = set()
    league_match_counts: dict[str, int] = {}
    today_str = ref_today.isoformat()
    today_count = 0
    briefs_ok_count = 0
    all_value_signals: list[dict[str, Any]] = []
    all_active_picks: list[dict[str, Any]] = []
    events_with_market_odds = 0

    for r in upcoming_rows:
        eid = int(r["id"])
        ev_date_str = r["event_date"].isoformat()
        is_today = ev_date_str == today_str
        if is_today:
            today_count += 1
        lg_name = str(r["league_name"])
        leagues_present.add(lg_name)
        league_match_counts[lg_name] = league_match_counts.get(lg_name, 0) + 1

        m_preds = preds_by_event.get(eid, {})
        m_elo = elo_by_event.get(eid, {})
        m_odds = odds_by_event.get(eid, {})
        if m_odds:
            events_with_market_odds += 1

        value_tables, match_value_hits = _build_match_value_rows(
            home_name=str(r["home_name"]),
            away_name=str(r["away_name"]),
            m_preds=m_preds,
            m_odds=m_odds,
            min_ev=min_ev,
            min_edge=min_edge,
        )
        for vh in match_value_hits:
            all_value_signals.append(
                {
                    "event_id": eid,
                    "event_date": ev_date_str,
                    "is_today": is_today,
                    "league_name": str(r["league_name"]),
                    "match": f"{r['home_name']} vs {r['away_name']}",
                    **vh,
                }
            )

        brief_data: dict[str, Any] | None = None
        pick_analysis_sig: dict[str, Any] | None = None
        medical_home: list[dict[str, Any]] = []
        medical_away: list[dict[str, Any]] = []
        llm_alerts: list[dict[str, Any]] = []

        for sig in signals_by_event.get(eid, []):
            raw = sig.raw_json or {}
            tier = raw.get("extraction_tier")
            if sig.signal_type == "pick_analysis" and pick_analysis_sig is None:
                if isinstance(raw, dict) and raw.get("momento_local") and raw.get("tesis_del_pick"):
                    pick_analysis_sig = raw
            elif sig.signal_type == "prematch_brief" and brief_data is None:
                brief_data = {
                    "status": raw.get("context_status", "UNAVAILABLE"),
                    "headline": raw.get("headline") or sig.summary,
                    "key_factors": raw.get("key_factors") or [],
                    "missing_data_note": raw.get("missing_data_note"),
                    "citations": raw.get("citations") or [],
                    "provider": raw.get("provider", "unknown"),
                    "model_name": raw.get("model_name", ""),
                }
                if brief_data["status"] == "OK":
                    briefs_ok_count += 1
            elif tier == "A_deterministic":
                players = raw.get("players") or []
                entry = {
                    "source": raw.get("source", "official"),
                    "impact_level": sig.impact_level,
                    "source_url": sig.source_url,
                    "players": players,
                }
                if raw.get("side") == "home" or sig.participant_id == r["home_id"]:
                    medical_home.append(entry)
                elif raw.get("side") == "away" or sig.participant_id == r["away_id"]:
                    medical_away.append(entry)
            elif tier == "B_llm_pydantic":
                llm_alerts.append(
                    {
                        "side": raw.get("side", "match"),
                        "participant_name": raw.get("participant_name", ""),
                        "signal_type": sig.signal_type,
                        "impact_level": sig.impact_level,
                        "affected_players": raw.get("affected_players") or [],
                        "summary": sig.summary,
                        "evidence_quote": raw.get("evidence_quote", ""),
                        "source_url": sig.source_url,
                        "confidence": raw.get("confidence"),
                    }
                )

        has_context = bool(
            (brief_data and brief_data["status"] == "OK")
            or medical_home
            or medical_away
            or llm_alerts
        )

        player_names = []
        for grp in medical_home + medical_away:
            player_names.extend(p.get("player_name", "") for p in grp.get("players", []))
        for al in llm_alerts:
            player_names.extend(al.get("affected_players", []))
        search_blob = " ".join(
            [
                str(r["home_name"]),
                str(r["away_name"]),
                str(r["league_name"]),
                *player_names,
            ]
        ).lower()

        kickoff_dt = r["event_datetime_utc"]
        if kickoff_dt is not None:
            ko_utc_dt = kickoff_dt.replace(tzinfo=timezone.utc) if kickoff_dt.tzinfo is None else kickoff_dt.astimezone(timezone.utc)
            kickoff_utc = ko_utc_dt.strftime("%H:%M UTC")
            kickoff_cot = (ko_utc_dt - timedelta(hours=5)).strftime("%H:%M")
            kickoff_sort_key = ko_utc_dt.strftime("%Y-%m-%dT%H:%M:%S")
            kickoff_iso_utc = ko_utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            kickoff_utc = "Hora TBD"
            kickoff_cot = "TBD"
            kickoff_sort_key = f"{ev_date_str}T99:99:99"
            kickoff_iso_utc = ""

        ext_ids = r["external_ids_json"] if isinstance(r["external_ids_json"], dict) else {}
        espn_id_str = str(ext_ids.get("espn_id") or "").strip()
        espn_slug_str = espn_slug_by_code.get(str(r["league_code"]), "")
        lg_cfg_entry = league_cfg_by_code.get(str(r["league_code"]), {})
        lg_logo = _safe_logo_url(r["league_meta"], "logo_url") or _safe_logo_url(lg_cfg_entry, "logo_url")
        lg_logo_dark = (
            _safe_logo_url(r["league_meta"], "logo_dark_url")
            or _safe_logo_url(lg_cfg_entry, "logo_dark_url")
            or lg_logo
        )

        date_meta = _format_date_es(r["event_date"], ref_today)
        home_name_str = str(r["home_name"])
        away_name_str = str(r["away_name"])
        lg_code_str = str(r["league_code"])
        lg_country_str = str(r["league_country"] or "")
        total_med_players = sum(len(grp.get("players", [])) for grp in medical_home) + sum(
            len(grp.get("players", [])) for grp in medical_away
        )

        p1x2_raw = m_preds.get("1x2") or {}
        vt_1x2_rows = value_tables.get("1x2", {}).get("rows", [])
        quick_1x2 = {
            "home_pct": round(float(p1x2_raw["home"]) * 100, 1) if "home" in p1x2_raw else None,
            "draw_pct": round(float(p1x2_raw["draw"]) * 100, 1) if "draw" in p1x2_raw else None,
            "away_pct": round(float(p1x2_raw["away"]) * 100, 1) if "away" in p1x2_raw else None,
            "home_odds": vt_1x2_rows[0].get("market_odds") if len(vt_1x2_rows) >= 3 else None,
            "draw_odds": vt_1x2_rows[1].get("market_odds") if len(vt_1x2_rows) >= 3 else None,
            "away_odds": vt_1x2_rows[2].get("market_odds") if len(vt_1x2_rows) >= 3 else None,
        }
        expected_goals = {
            "total": value_tables.get("total_goals", {}).get("expected"),
            "home": value_tables.get("home_goals", {}).get("expected"),
            "away": value_tables.get("away_goals", {}).get("expected"),
        }

        ev_picks = picks_by_event.get(eid, [])
        ev_kelly_exposure = round(sum(float(pk["stake_kelly"]) for pk in ev_picks), 2)
        ev_flat_exposure = round(sum(float(pk["stake_flat"]) for pk in ev_picks), 2)
        lg_badge_str = _league_badge_code(lg_code_str, lg_country_str, lg_name)
        lg_hue_val = _name_hue(lg_name)
        h_mono = _team_monogram(home_name_str)
        a_mono = _team_monogram(away_name_str)
        h_hue = _name_hue(home_name_str)
        a_hue = _name_hue(away_name_str)
        h_logo = _safe_logo_url(r["home_meta"])
        a_logo = _safe_logo_url(r["away_meta"])
        for pk in ev_picks:
            all_active_picks.append(
                {
                    "event_id": eid,
                    "event_date": ev_date_str,
                    "date_short_es": date_meta["short_label"],
                    "date_display_es": date_meta["display_label"],
                    "kickoff_cot": kickoff_cot,
                    "kickoff_sort_key": kickoff_sort_key,
                    "is_today": is_today,
                    "league_name": lg_name,
                    "league_code": lg_code_str,
                    "league_country": lg_country_str,
                    "league_badge": lg_badge_str,
                    "league_hue": lg_hue_val,
                    "league_logo": lg_logo,
                    "league_logo_dark": lg_logo_dark,
                    "home_name": home_name_str,
                    "away_name": away_name_str,
                    "home_monogram": h_mono,
                    "away_monogram": a_mono,
                    "home_hue": h_hue,
                    "away_hue": a_hue,
                    "home_logo": h_logo,
                    "away_logo": a_logo,
                    "match": f"{home_name_str} vs {away_name_str}",
                    **pk,
                }
            )

        # Lectura informativa más probable (sin stake) para partidos NO BET
        most_probable: dict[str, Any] | None = None
        best_prob = -1.0
        for mk_key in ("1x2", "dnb", "btts", "total_goals"):
            for row_item in value_tables.get(mk_key, {}).get("rows", []):
                mp = float(row_item.get("model_prob") or 0.0)
                if mp > best_prob and mp < 0.92:
                    best_prob = mp
                    most_probable = {
                        "market_label": row_item["market_label"],
                        "selection_label": row_item["selection_label"],
                        "model_prob": mp,
                        "market_odds": row_item.get("market_odds"),
                    }

        score_mat = matrix_from_predictions_dict(m_preds)
        top_scores = top_scores_from_matrix(score_mat, top_k=4) if score_mat is not None else []
        suggested_combos = (
            suggest_dynamic_sgp_combos(score_mat, home_name_str, away_name_str, top_k=3)
            if score_mat is not None
            else []
        )
        best_sgp_pick = (
            suggest_best_value_sgp_pick(
                score_mat,
                value_tables,
                home_name_str,
                away_name_str,
                expected_goals=expected_goals,
            )
            if score_mat is not None
            else None
        )
        if best_sgp_pick is not None:
            all_active_picks.append(
                {
                    "id": -eid,
                    "event_id": eid,
                    "event_date": ev_date_str,
                    "date_short_es": date_meta["short_label"],
                    "date_display_es": date_meta["display_label"],
                    "kickoff_cot": kickoff_cot,
                    "kickoff_sort_key": kickoff_sort_key,
                    "is_today": is_today,
                    "league_name": lg_name,
                    "league_code": lg_code_str,
                    "league_country": lg_country_str,
                    "league_badge": lg_badge_str,
                    "league_hue": lg_hue_val,
                    "league_logo": lg_logo,
                    "league_logo_dark": lg_logo_dark,
                    "home_name": home_name_str,
                    "away_name": away_name_str,
                    "home_monogram": h_mono,
                    "away_monogram": a_mono,
                    "home_hue": h_hue,
                    "away_hue": a_hue,
                    "home_logo": h_logo,
                    "away_logo": a_logo,
                    "match": f"{home_name_str} vs {away_name_str}",
                    "pick_rank": 99,
                    "is_principal": False,
                    "is_sgp": True,
                    "tier": "sgp",
                    "confidence_label": classify_confidence_label(float(best_sgp_pick["stake_kelly"])),
                    "market": "sgp_2",
                    "market_label": "Combinada Partido",
                    "selection": "sgp_2",
                    "selection_label": best_sgp_pick["label"],
                    "odds_source": "market_fair_ipf",
                    "model_prob": float(best_sgp_pick["joint_prob"]),
                    "prob_tone": _prob_tone(float(best_sgp_pick["joint_prob"])),
                    "fair_odds": float(best_sgp_pick["fair_odds"]),
                    "market_odds": float(best_sgp_pick["fair_odds"]),
                    "min_value_odds": float(best_sgp_pick["min_value_odds"]),
                    "market_fair_prob": float(best_sgp_pick["market_joint_prob"]),
                    "edge": float(best_sgp_pick["edge"]),
                    "ev": float(best_sgp_pick["fair_ev"]),
                    "stake_kelly": float(best_sgp_pick["stake_kelly"]),
                    "stake_display": format_stake_units(float(best_sgp_pick["stake_kelly"])),
                    "stake_bars": int(best_sgp_pick["stake_bars"]),
                    "stake_flat": 1.0,
                    "context_multiplier": 1.0,
                    "context_note": None,
                    "status": "suggested",
                    "pnl_kelly": None,
                    "pnl_flat": None,
                    "sgp_legs": best_sgp_pick["legs"],
                    "sgp_profile": best_sgp_pick["profile"],
                    "sgp_profile_tone": best_sgp_pick["profile_tone"],
                    "top_winning_scores": best_sgp_pick["top_winning_scores"],
                }
            )
        score_mat_list = (
            [[round(float(x), 5) for x in r_row] for r_row in score_mat]
            if score_mat is not None
            else None
        )

        # Forma reciente verificada desde SQLite (Zero Data Leakage) para análisis opcional del pick y Combinador
        h_form = build_team_recent_form(session, int(r["home_id"]), before_date=r["event_date"], last_n=5)
        a_form = build_team_recent_form(session, int(r["away_id"]), before_date=r["event_date"], last_n=5)
        h_vform = build_team_recent_form(session, int(r["home_id"]), before_date=r["event_date"], last_n=5, side_filter="home")
        a_vform = build_team_recent_form(session, int(r["away_id"]), before_date=r["event_date"], last_n=5, side_filter="away")
        home_form_text = _describe_team_form(home_name_str, h_form, h_vform, is_home=True)
        away_form_text = _describe_team_form(away_name_str, a_form, a_vform, is_home=False)
        injuries_short = [al["summary"] for al in llm_alerts[:2]]
        if not injuries_short:
            for grp in (medical_home + medical_away)[:2]:
                pl_names = [p.get("player_name", "") for p in grp.get("players", [])[:2] if p.get("player_name")]
                if pl_names:
                    injuries_short.append(f"Bajas reportadas: {', '.join(pl_names)}")

        principal_analysis: dict[str, Any] | None = None
        if ev_picks:
            pp0 = ev_picks[0]
            if (
                pick_analysis_sig is not None
                and pick_analysis_sig.get("market") == pp0["market"]
                and pick_analysis_sig.get("selection") == pp0["selection"]
            ):
                principal_analysis = pick_analysis_sig
            else:
                fs = build_pick_factsheet(
                    league_code=lg_code_str,
                    league_name=lg_name,
                    home_name=home_name_str,
                    away_name=away_name_str,
                    event_date_str=ev_date_str,
                    selection_label=str(pp0["selection_label"]),
                    market=str(pp0["market"]),
                    selection=str(pp0["selection"]),
                    model_prob=float(pp0["model_prob"]),
                    market_odds=float(pp0["market_odds"]),
                    fair_odds=round(1.0 / max(float(pp0["model_prob"]), 1e-4), 2),
                    ev=float(pp0["ev"]),
                    edge=float(pp0["edge"]) if pp0.get("edge") is not None else None,
                    stake_kelly=float(pp0["stake_kelly"]),
                    home_form=h_form,
                    away_form=a_form,
                    home_venue_form=h_vform,
                    away_venue_form=a_vform,
                    score_matrix=score_mat,
                    injuries_note=injuries_short,
                )
                principal_analysis = build_deterministic_pick_analysis(fs)

        # Analítica pre-partido causal (Rachas, Comparativa, Splits, H2H, Clasificación)
        lid_i = int(r["league_id"])
        season_s = str(r["season"])
        ev_date_d = r["event_date"]
        hid_i = int(r["home_id"])
        aid_i = int(r["away_id"])

        st_key = (lid_i, season_s, ev_date_d)
        if st_key not in standings_cache:
            standings_cache[st_key] = compute_league_standings(
                finished_history, participants_by_id, lid_i, season_s, ev_date_d
            )
        match_standings = standings_cache[st_key]
        pos_map = {row_st["team_id"]: row_st["pos"] for row_st in match_standings["rows"]}

        h_split_all = compute_soccerstats_splits(hid_i, finished_history, ev_date_d, season_s, venue=None)
        a_split_all = compute_soccerstats_splits(aid_i, finished_history, ev_date_d, season_s, venue=None)
        h_split_venue = compute_soccerstats_splits(hid_i, finished_history, ev_date_d, season_s, venue="home")
        a_split_venue = compute_soccerstats_splits(aid_i, finished_history, ev_date_d, season_s, venue="away")

        h_streaks = compute_team_streaks(home_name_str, hid_i, finished_history, ev_date_d, venue_role="home")
        a_streaks = compute_team_streaks(away_name_str, aid_i, finished_history, ev_date_d, venue_role="away")
        h_stats_10 = recent_match_stat_avgs(hid_i, finished_history, recent_match_stats, ev_date_d, limit=10)
        a_stats_10 = recent_match_stat_avgs(aid_i, finished_history, recent_match_stats, ev_date_d, limit=10)
        match_cmp_bars = compute_comparison_bars(
            elo_home=m_elo.get("home"),
            elo_away=m_elo.get("away"),
            home_all=h_split_all,
            away_all=a_split_all,
            home_venue=h_split_venue,
            away_venue=a_split_venue,
            home_stats_10=h_stats_10,
            away_stats_10=a_stats_10,
        )
        match_h2h = compute_h2h(
            hid_i,
            aid_i,
            finished_history,
            participants_by_id,
            ev_date_d,
            limit=8,
            leagues_by_id=leagues_by_id_hist,
        )

        matches.append(
            {
                "event_id": eid,
                "home_id": hid_i,
                "away_id": aid_i,
                "home_pos": pos_map.get(hid_i),
                "away_pos": pos_map.get(aid_i),
                "event_date": ev_date_str,
                "date_short_es": date_meta["short_label"],
                "date_display_es": date_meta["display_label"],
                "is_today": is_today,
                "kickoff_utc": kickoff_utc,
                "kickoff_cot": kickoff_cot,
                "kickoff_iso_utc": kickoff_iso_utc,
                "espn_id": espn_id_str,
                "espn_slug": espn_slug_str,
                "status": str(r["status"]),
                "league_code": lg_code_str,
                "league_name": lg_name,
                "league_country": lg_country_str,
                "league_flag": LEAGUE_FLAGS.get(lg_code_str, "⚽"),
                "league_badge": _league_badge_code(lg_code_str, lg_country_str, lg_name),
                "league_hue": _name_hue(lg_name),
                "league_logo": lg_logo,
                "league_logo_dark": lg_logo_dark,
                "home_name": home_name_str,
                "away_name": away_name_str,
                "home_monogram": _team_monogram(home_name_str),
                "away_monogram": _team_monogram(away_name_str),
                "home_hue": _name_hue(home_name_str),
                "away_hue": _name_hue(away_name_str),
                "home_logo": h_logo,
                "away_logo": a_logo,
                "home_score": r["home_score"],
                "away_score": r["away_score"],
                "elo_home": m_elo.get("home"),
                "elo_away": m_elo.get("away"),
                "quick_1x2": quick_1x2,
                "expected_goals": expected_goals,
                "total_med_players": total_med_players,
                "predictions": m_preds,
                "value_tables": value_tables,
                "value_hits": sorted(match_value_hits, key=lambda x: -(x["ev"] or 0.0)),
                "has_value": len(match_value_hits) > 0,
                "picks": ev_picks,
                "principal_pick": ev_picks[0] if ev_picks else None,
                "principal_analysis": principal_analysis,
                "home_form_text": home_form_text,
                "away_form_text": away_form_text,
                "injuries_short": injuries_short,
                "secondary_picks": ev_picks[1:] if len(ev_picks) > 1 else [],
                "has_picks": len(ev_picks) > 0,
                "kelly_exposure": ev_kelly_exposure,
                "flat_exposure": ev_flat_exposure,
                "most_probable": most_probable,
                "odds_count": len(m_odds),
                "odds_map": {k: round(float(v[0]), 4) for k, v in m_odds.items()},
                "score_matrix": score_mat_list,
                "top_scores": top_scores,
                "suggested_combos": suggested_combos,
                "best_sgp_pick": best_sgp_pick,
                "brief": brief_data,
                "medical_home": medical_home,
                "medical_away": medical_away,
                "llm_alerts": llm_alerts,
                "has_context": has_context,
                "streaks": h_streaks + a_streaks,
                "comparison_bars": match_cmp_bars,
                "splits": {
                    "home_venue": h_split_venue,
                    "away_venue": a_split_venue,
                    "home_all": h_split_all,
                    "away_all": a_split_all,
                },
                "h2h": match_h2h,
                "standings": match_standings,
                "search_blob": search_blob,
            }
        )

    # Agrupación determinista por fecha y por competición para el shell tipo Sofascore
    dates_bucket: dict[str, dict[str, Any]] = {}
    leagues_bucket: dict[str, dict[str, Any]] = {}
    for m in matches:
        d_key = m["event_date"]
        if d_key not in dates_bucket:
            d_obj = date.fromisoformat(d_key)
            d_fmt = _format_date_es(d_obj, ref_today)
            dates_bucket[d_key] = {
                "date": d_key,
                "is_today": m["is_today"],
                **d_fmt,
                "count": 0,
                "picks_count": 0,
            }
        dates_bucket[d_key]["count"] += 1
        if m["has_picks"]:
            dates_bucket[d_key]["picks_count"] += 1

        lg_key = m["league_name"]
        if lg_key not in leagues_bucket:
            leagues_bucket[lg_key] = {
                "name": lg_key,
                "code": m["league_code"],
                "country": m["league_country"],
                "badge": m["league_badge"],
                "hue": _name_hue(lg_key),
                "logo": m["league_logo"],
                "logo_dark": m["league_logo_dark"],
                "count": 0,
                "picks_count": 0,
                "matches": [],
            }
        leagues_bucket[lg_key]["count"] += 1
        if m["has_picks"]:
            leagues_bucket[lg_key]["picks_count"] += 1
        leagues_bucket[lg_key]["matches"].append(m)

    dates_summary = [dates_bucket[k] for k in sorted(dates_bucket.keys())]
    leagues_meta = [leagues_bucket[k] for k in sorted(leagues_bucket.keys())]

    all_value_signals.sort(key=lambda x: (not x["is_today"], -(x["ev"] or 0.0)))
    today_value_signals = [v for v in all_value_signals if v["is_today"]]
    def _pick_within_match_key(x: dict[str, Any]) -> tuple[Any, ...]:
        return (
            -float(x["stake_kelly"]),
            0 if x["is_principal"] else (2 if x.get("is_sgp") else 1),
            -(x["ev"] or 0.0),
            x["id"],
        )

    def _pick_chronological_key(x: dict[str, Any]) -> tuple[Any, ...]:
        return (
            x["kickoff_sort_key"],
            x["match"].lower(),
            x["event_id"],
            *_pick_within_match_key(x),
        )

    all_active_picks.sort(key=_pick_chronological_key)
    today_active_picks = [p for p in all_active_picks if p["is_today"]]

    # Agrupación principal de picks por partido y por día: Hora ↑ → Partido → Stake ↓
    match_ctx_by_id = {int(m["event_id"]): m for m in matches}
    picks_match_buckets: dict[int, dict[str, Any]] = {}
    for p in all_active_picks:
        eid_p = int(p["event_id"])
        if eid_p not in picks_match_buckets:
            m_ref = match_ctx_by_id.get(eid_p, {})
            p_analysis = m_ref.get("principal_analysis")
            inj_list = m_ref.get("injuries_short") or []
            med_cnt = int(m_ref.get("total_med_players") or 0)
            picks_match_buckets[eid_p] = {
                "event_id": eid_p,
                "event_date": p["event_date"],
                "date_short_es": p["date_short_es"],
                "date_display_es": p.get("date_display_es") or p["date_short_es"],
                "is_today": p["is_today"],
                "kickoff_cot": p["kickoff_cot"],
                "kickoff_sort_key": p["kickoff_sort_key"],
                "kickoff_iso_utc": m_ref.get("kickoff_iso_utc", ""),
                "espn_id": m_ref.get("espn_id", ""),
                "espn_slug": m_ref.get("espn_slug", ""),
                "db_status": m_ref.get("status", "scheduled"),
                "home_score": m_ref.get("home_score"),
                "away_score": m_ref.get("away_score"),
                "league_name": p["league_name"],
                "league_code": p.get("league_code", ""),
                "league_country": p.get("league_country", ""),
                "league_badge": p["league_badge"],
                "league_hue": p["league_hue"],
                "home_name": p["home_name"],
                "away_name": p["away_name"],
                "home_monogram": p["home_monogram"],
                "away_monogram": p["away_monogram"],
                "home_hue": p["home_hue"],
                "away_hue": p["away_hue"],
                "home_logo": p["home_logo"],
                "away_logo": p["away_logo"],
                "match": p["match"],
                "principal_analysis": p_analysis,
                "injuries_short": inj_list,
                "total_med_players": med_cnt,
                "has_context_preview": bool(p_analysis or inj_list),
                "total_stake": 0.0,
                "max_stake": 0.0,
                "picks_count": 0,
                "principal_count": 0,
                "sgp_count": 0,
                "picks": [],
            }
        mb = picks_match_buckets[eid_p]
        sk = float(p["stake_kelly"])
        mb["picks"].append(p)
        mb["picks_count"] += 1
        mb["total_stake"] = round(mb["total_stake"] + sk, 2)
        mb["max_stake"] = max(mb["max_stake"], sk)
        if p.get("is_principal"):
            mb["principal_count"] += 1
        if p.get("is_sgp"):
            mb["sgp_count"] += 1

    active_picks_by_match: list[dict[str, Any]] = []
    for mb in sorted(
        picks_match_buckets.values(),
        key=lambda m: (m["kickoff_sort_key"], m["match"].lower(), m["event_id"]),
    ):
        mb["picks"].sort(key=_pick_within_match_key)
        active_picks_by_match.append(mb)

    picks_day_buckets: dict[str, dict[str, Any]] = {}
    for mb in active_picks_by_match:
        dk = mb["event_date"]
        if dk not in picks_day_buckets:
            picks_day_buckets[dk] = {
                "date": dk,
                "is_today": mb["is_today"],
                "display_label": mb["date_display_es"],
                "short_label": mb["date_short_es"],
                "matches_count": 0,
                "picks_count": 0,
                "total_stake": 0.0,
                "matches": [],
            }
        dbkt = picks_day_buckets[dk]
        dbkt["matches"].append(mb)
        dbkt["matches_count"] += 1
        dbkt["picks_count"] += mb["picks_count"]
        dbkt["total_stake"] = round(dbkt["total_stake"] + mb["total_stake"], 2)

    active_picks_by_day: list[dict[str, Any]] = [
        picks_day_buckets[k] for k in sorted(picks_day_buckets.keys())
    ]

    # Agrupación por liga conservando tarjetas de partido ordenadas por Hora ↑ → Partido → Stake ↓
    matches_by_league: dict[str, list[dict[str, Any]]] = {}
    for mb in active_picks_by_match:
        matches_by_league.setdefault(mb["league_name"], []).append(mb)

    picks_league_buckets: dict[str, dict[str, Any]] = {}
    for p in all_active_picks:
        lg_n = p["league_name"]
        if lg_n not in picks_league_buckets:
            lg_matches = matches_by_league.get(lg_n, [])
            picks_league_buckets[lg_n] = {
                "name": lg_n,
                "code": p.get("league_code", ""),
                "country": p.get("league_country", ""),
                "badge": p["league_badge"],
                "hue": p["league_hue"],
                "logo": p.get("league_logo"),
                "logo_dark": p.get("league_logo_dark"),
                "total_stake": 0.0,
                "max_stake": 0.0,
                "matches_count": len(lg_matches),
                "picks_count": 0,
                "today_count": 0,
                "matches": lg_matches,
                "picks": [],
            }
        bkt = picks_league_buckets[lg_n]
        sk = float(p["stake_kelly"])
        bkt["picks"].append(p)
        bkt["picks_count"] += 1
        bkt["total_stake"] = round(bkt["total_stake"] + sk, 2)
        bkt["max_stake"] = max(bkt["max_stake"], sk)
        if p["is_today"]:
            bkt["today_count"] += 1

    active_picks_by_league: list[dict[str, Any]] = []
    for bkt in sorted(
        picks_league_buckets.values(),
        key=lambda x: (-x["total_stake"], -x["max_stake"], x["name"]),
    ):
        bkt["picks"].sort(key=_pick_chronological_key)
        active_picks_by_league.append(bkt)

    # Combinadas multi-partido sugeridas (máximo 2 partidos por combinada, muchas opciones optimizadas)
    suggested_parlays = {
        "today": build_suggested_parlays(
            today_active_picks, max_combos=15, kelly_fraction=staking_cfg["kelly_fraction"]
        ),
        "all": build_suggested_parlays(
            all_active_picks, max_combos=15, kelly_fraction=staking_cfg["kelly_fraction"]
        ),
        "by_league": {
            lg: build_suggested_parlays(
                [p for p in all_active_picks if p["league_name"] == lg],
                max_combos=15,
                kelly_fraction=staking_cfg["kelly_fraction"],
            )
            for lg in sorted(leagues_present)
        },
        "today_by_league": {
            lg: build_suggested_parlays(
                [p for p in today_active_picks if p["league_name"] == lg],
                max_combos=15,
                kelly_fraction=staking_cfg["kelly_fraction"],
            )
            for lg in sorted(leagues_present)
        },
    }
    suggested_parlays_json = json.dumps(suggested_parlays, ensure_ascii=False).replace("</", "<\\/")

    # Combinadas sugeridas por partido (2 selecciones dentro del mismo partido, prob. exacta + valor vs mercado s/vig)
    all_match_sgps: list[dict[str, Any]] = []
    for m in matches:
        sgp = m.get("best_sgp_pick")
        if not sgp:
            continue
        all_match_sgps.append(
            {
                "event_id": m["event_id"],
                "event_date": m["event_date"],
                "date_short_es": m["date_short_es"],
                "kickoff_cot": m["kickoff_cot"],
                "is_today": m["is_today"],
                "league_name": m["league_name"],
                "league_badge": m["league_badge"],
                "league_hue": m["league_hue"],
                "home_name": m["home_name"],
                "away_name": m["away_name"],
                "home_monogram": m["home_monogram"],
                "away_monogram": m["away_monogram"],
                "home_hue": m["home_hue"],
                "away_hue": m["away_hue"],
                "match": f"{m['home_name']} vs {m['away_name']}",
                **sgp,
            }
        )
    all_match_sgps.sort(
        key=lambda x: (
            -float(x["opt_score"]),
            -float(x["joint_prob"]),
            -float(x["fair_ev"]),
            x["event_id"],
        )
    )
    today_match_sgps = [x for x in all_match_sgps if x["is_today"]]
    suggested_match_sgps = {
        "today": today_match_sgps,
        "all": all_match_sgps,
        "by_league": {
            lg: [x for x in all_match_sgps if x["league_name"] == lg]
            for lg in sorted(leagues_present)
        },
        "today_by_league": {
            lg: [x for x in today_match_sgps if x["league_name"] == lg]
            for lg in sorted(leagues_present)
        },
    }
    suggested_match_sgps_json = json.dumps(suggested_match_sgps, ensure_ascii=False).replace("</", "<\\/")

    # Resumen lateral para la pestaña Picks y Stake (distribución por liga y nivel de confianza)
    total_active_stake = round(sum(float(p["stake_kelly"]) for p in all_active_picks), 2)
    principal_active_picks = [p for p in all_active_picks if p["is_principal"]]
    secondary_active_picks = [p for p in all_active_picks if p.get("tier") == "secundario"]
    sgp_active_picks = [p for p in all_active_picks if p.get("tier") == "sgp"]
    principal_active_stake = round(sum(float(p["stake_kelly"]) for p in principal_active_picks), 2)
    secondary_active_stake = round(sum(float(p["stake_kelly"]) for p in secondary_active_picks + sgp_active_picks), 2)

    league_stake_map: dict[str, dict[str, Any]] = {}
    conf_stake_map: dict[str, dict[str, Any]] = {
        "Alta": {"label": "Alta (Stake 3 – 4+)", "count": 0, "stake": 0.0, "color": "var(--green)"},
        "Media": {"label": "Media (Stake 1.5 – 2.5)", "count": 0, "stake": 0.0, "color": "var(--brand)"},
        "Base": {"label": "Base (Stake 0.5 – 1)", "count": 0, "stake": 0.0, "color": "var(--amber)"},
    }
    for p in all_active_picks:
        lg_n = p["league_name"]
        if lg_n not in league_stake_map:
            league_stake_map[lg_n] = {
                "name": lg_n,
                "badge": p["league_badge"],
                "hue": p["league_hue"],
                "logo": p.get("league_logo"),
                "logo_dark": p.get("league_logo_dark"),
                "count": 0,
                "stake": 0.0,
            }
        league_stake_map[lg_n]["count"] += 1
        league_stake_map[lg_n]["stake"] = round(league_stake_map[lg_n]["stake"] + float(p["stake_kelly"]), 2)
        c_lbl = p.get("confidence_label") or "Base"
        if c_lbl not in conf_stake_map:
            c_lbl = "Base"
        conf_stake_map[c_lbl]["count"] += 1
        conf_stake_map[c_lbl]["stake"] = round(conf_stake_map[c_lbl]["stake"] + float(p["stake_kelly"]), 2)

    by_league_active = sorted(league_stake_map.values(), key=lambda x: -x["stake"])
    max_lg_stake = max((x["stake"] for x in by_league_active), default=1.0) or 1.0
    for item in by_league_active:
        item["bar_pct"] = round((item["stake"] / max_lg_stake) * 100, 1)
        item["share_pct"] = round((item["stake"] / total_active_stake) * 100, 1) if total_active_stake > 0 else 0.0

    by_conf_active = []
    for k_c in ("Alta", "Media", "Base"):
        it = conf_stake_map[k_c]
        it["share_pct"] = round((it["count"] / len(all_active_picks)) * 100, 1) if all_active_picks else 0.0
        by_conf_active.append(it)

    picks_sidebar_summary = {
        "total_picks": len(all_active_picks),
        "total_stake": total_active_stake,
        "principal_count": len(principal_active_picks),
        "principal_stake": principal_active_stake,
        "secondary_count": len(secondary_active_picks),
        "secondary_stake": secondary_active_stake,
        "principal_share_pct": round((principal_active_stake / total_active_stake) * 100, 1) if total_active_stake > 0 else 0.0,
        "avg_odds": round(sum(float(p["market_odds"]) for p in all_active_picks) / len(all_active_picks), 2) if all_active_picks else None,
        "avg_ev_pct": round((sum(float(p["ev"]) for p in all_active_picks) / len(all_active_picks)) * 100, 1) if all_active_picks else None,
        "by_league": by_league_active,
        "by_confidence": by_conf_active,
    }

    # Resumen Paper Trading + Curva SVG determinista
    paper_summary = summarize_paper_trading(session, sport_code=sport_code)

    def _build_svg_curve(points: list[dict[str, Any]]) -> dict[str, Any]:
        w, h, pad_x, pad_y = 640, 200, 56, 20
        if len(points) < 2:
            return {"has_data": False, "width": w, "height": h, "pad_x": pad_x, "pad_y": pad_y}
        vals = (
            [p["kelly"] for p in points]
            + [p.get("kelly_principal", p["kelly"]) for p in points]
            + [p["flat"] for p in points]
        )
        y_min = min(vals)
        y_max = max(vals)
        span = max(y_max - y_min, 5.0)
        y_lo = y_min - span * 0.14
        y_hi = y_max + span * 0.14
        n = len(points) - 1
        right_pad = 22

        def _x(idx: int) -> float:
            return pad_x + (idx / n) * (w - pad_x - right_pad)

        def _y(v: float) -> float:
            return h - pad_y - ((v - y_lo) / (y_hi - y_lo)) * (h - 2 * pad_y)

        def _xy(idx: int, v: float) -> str:
            return f"{_x(idx):.1f},{_y(v):.1f}"

        kelly_pts = [_xy(i, p["kelly"]) for i, p in enumerate(points)]
        kelly_area = (
            f"{_x(0):.1f},{h - pad_y:.1f} "
            + " ".join(kelly_pts)
            + f" {_x(n):.1f},{h - pad_y:.1f}"
        )
        base_y = _y(staking_cfg["initial_bankroll_units"])
        y_mid_val = (y_hi + y_lo) / 2.0
        last_pt = points[-1]
        return {
            "has_data": True,
            "width": w,
            "height": h,
            "pad_x": pad_x,
            "pad_y": pad_y,
            "right_x": w - right_pad,
            "label_x": pad_x - 8,
            "base_y": round(base_y, 1),
            "mid_y": round(_y(y_mid_val), 1),
            "y_max_label": f"{y_hi:.1f} u",
            "y_mid_label": f"{y_mid_val:.1f} u",
            "y_min_label": f"{y_lo:.1f} u",
            "kelly_poly": " ".join(kelly_pts),
            "kelly_area": kelly_area,
            "kelly_principal_poly": " ".join(
                _xy(i, p.get("kelly_principal", p["kelly"])) for i, p in enumerate(points)
            ),
            "flat_poly": " ".join(_xy(i, p["flat"]) for i, p in enumerate(points)),
            "end_x": round(_x(n), 1),
            "end_y": round(_y(last_pt["kelly"]), 1),
            "end_prin_y": round(_y(last_pt.get("kelly_principal", last_pt["kelly"])), 1),
            "end_flat_y": round(_y(last_pt["flat"]), 1),
        }

    svg_curve = _build_svg_curve(paper_summary.get("equity_curve", []))
    perf_periods_payload: dict[str, Any] = {}
    for p_key, p_data in (paper_summary.get("by_period") or {}).items():
        p_copy = {k: v for k, v in p_data.items() if k != "config"}
        p_copy["svg_curve"] = _build_svg_curve(p_data.get("equity_curve", []))
        perf_periods_payload[p_key] = p_copy
    if "all" not in perf_periods_payload:
        perf_periods_payload["all"] = {
            **{k: v for k, v in paper_summary.items() if k not in ("config", "by_period", "available_months")},
            "svg_curve": svg_curve,
        }
    perf_periods_json = json.dumps(perf_periods_payload, ensure_ascii=False).replace("</", "<\\/")
    perf_scopes_payload, perf_scope_pills = build_perf_scopes_payload(
        session,
        primary_summary=paper_summary,
        primary_sport_code=sport_code,
    )
    perf_scopes_json = json.dumps(perf_scopes_payload, ensure_ascii=False).replace("</", "<\\/")

    # === Tab 2: Auditoría de Modelos ===
    leagues_by_id = {
        lg.id: lg.name for lg in session.scalars(select(League).where(League.sport_id == sport.id))
    }
    eval_rows = session.execute(
        select(
            ModelRun.id,
            ModelRun.model_name,
            ModelRun.model_version,
            ModelRun.run_type,
            ModelRun.train_window_desc,
            EvalMetric.league_id,
            EvalMetric.market,
            EvalMetric.metric_name,
            EvalMetric.metric_value,
            EvalMetric.n_samples,
        )
        .join(EvalMetric, EvalMetric.model_run_id == ModelRun.id)
        .where(ModelRun.sport_id == sport.id)
        .order_by(ModelRun.id)
    ).all()

    backtest_by_league: dict[str, dict[int, dict[str, Any]]] = {}
    prod_audit_rows: dict[int, dict[str, Any]] = {}

    for (
        run_id,
        m_name,
        m_ver,
        r_type,
        win_desc,
        lg_id,
        market,
        metric_name,
        metric_val,
        n_samp,
    ) in eval_rows:
        lg_label = leagues_by_id.get(lg_id, "Global") if lg_id is not None else "Global"
        key = f"{market}.{metric_name}"

        if r_type == "backtest":
            bucket = backtest_by_league.setdefault(lg_label, {})
            entry = bucket.setdefault(
                run_id,
                {
                    "run_id": run_id,
                    "model_name": m_name,
                    "model_version": m_ver,
                    "train_window": win_desc or "",
                    "n_samples": n_samp,
                    "n_samples_by_market": {},
                    "metrics": {},
                },
            )
            entry["metrics"][key] = float(metric_val)
            entry["n_samples_by_market"][market] = int(n_samp)
            if market == "1x2":
                entry["n_samples"] = n_samp
        elif r_type == "production" and lg_id is None:
            entry = prod_audit_rows.setdefault(
                run_id,
                {
                    "run_id": run_id,
                    "model_name": m_name,
                    "model_version": m_ver,
                    "train_window": win_desc or "",
                    "n_samples": n_samp,
                    "n_samples_by_market": {},
                    "metrics": {},
                },
            )
            entry["metrics"][key] = float(metric_val)
            entry["n_samples_by_market"][market] = int(n_samp)
            if market == "1x2":
                entry["n_samples"] = n_samp

    key_cols = [
        ("1x2.rps", "min"),
        ("1x2.accuracy", "max"),
        ("dnb.log_loss", "min"),
        ("btts.log_loss", "min"),
        ("total_goals.o25_log_loss", "min"),
        ("total_goals.mae", "min"),
        ("home_goals.mae", "min"),
        ("away_goals.mae", "min"),
    ]
    audit_tables: dict[str, dict[str, Any]] = {}
    for lg_label, runs_map in backtest_by_league.items():
        ordered = sorted(runs_map.values(), key=lambda x: x["metrics"].get("1x2.rps", 99.0))
        best_vals: dict[str, float] = {}
        for col, mode in key_cols:
            vals = [r["metrics"][col] for r in ordered if col in r["metrics"]]
            if vals:
                best_vals[col] = min(vals) if mode == "min" else max(vals)
        audit_tables[lg_label] = {"rows": ordered, "best": best_vals}

    ordered_audit_leagues = [
        lg for lg in ["Global", *sorted(leagues_by_id.values())] if lg in audit_tables
    ]

    # Tabla dedicada de validación por los 5 mercados (Producción post-partido ponderada si existe, o referencia walk-forward)
    prod_list = list(prod_audit_rows.values())
    if prod_list:
        if len(prod_list) == 1:
            val_src = prod_list[0]
        else:
            weighted_sum: dict[str, float] = {}
            weight_den: dict[str, int] = {}
            n_by_mkt_agg: dict[str, int] = {}
            for pr_row in prod_list:
                mkt_counts = pr_row.get("n_samples_by_market", {})
                for mk, mk_n in mkt_counts.items():
                    n_by_mkt_agg[mk] = n_by_mkt_agg.get(mk, 0) + int(mk_n)
                for full_k, val in pr_row["metrics"].items():
                    mk = full_k.split(".", 1)[0]
                    w = int(mkt_counts.get(mk, pr_row["n_samples"]) or 0)
                    if w > 0:
                        weighted_sum[full_k] = weighted_sum.get(full_k, 0.0) + float(val) * w
                        weight_den[full_k] = weight_den.get(full_k, 0) + w
            val_src = {
                "metrics": {k: weighted_sum[k] / weight_den[k] for k in weighted_sum if weight_den.get(k, 0) > 0},
                "n_samples": sum(int(r["n_samples"] or 0) for r in prod_list),
                "n_samples_by_market": n_by_mkt_agg,
            }
        val_mode = "production_live"
    else:
        global_rows = audit_tables.get("Global", {}).get("rows", [])
        val_src = next(
            (r for r in global_rows if "ensemble_hybrid_per_league" in r["model_name"]),
            global_rows[0] if global_rows else None,
        )
        val_mode = "walk_forward_benchmark"

    market_validation_rows: list[dict[str, Any]] = []
    if val_src is not None:
        mt = val_src["metrics"]
        ns = val_src["n_samples"]
        n_mkt = val_src.get("n_samples_by_market", {})
        market_validation_rows = [
            {
                "market": "1. Resultado Final (1X2)",
                "n_samples": n_mkt.get("1x2", ns),
                "accuracy": mt.get("1x2.accuracy"),
                "brier": mt.get("1x2.brier"),
                "log_loss": mt.get("1x2.log_loss"),
                "extra_metric": f"RPS {mt['1x2.rps']:.4f}" if "1x2.rps" in mt else "—",
            },
            {
                "market": "2. Sin Empate (DNB)",
                "n_samples": n_mkt.get("dnb", ns),
                "accuracy": mt.get("dnb.accuracy"),
                "brier": mt.get("dnb.brier"),
                "log_loss": mt.get("dnb.log_loss"),
                "extra_metric": "Excluye empates",
            },
            {
                "market": "3. Ambos Anotan (BTTS)",
                "n_samples": n_mkt.get("btts", ns),
                "accuracy": mt.get("btts.accuracy"),
                "brier": mt.get("btts.brier"),
                "log_loss": mt.get("btts.log_loss"),
                "extra_metric": "Sí / No",
            },
            {
                "market": "4. Goles Totales (O/U 2.5)",
                "n_samples": n_mkt.get("total_goals", ns),
                "accuracy": mt.get("total_goals.o25_accuracy")
                if mt.get("total_goals.o25_accuracy") is not None
                else mt.get("total_goals.o25_acc"),
                "brier": mt.get("total_goals.o25_brier"),
                "log_loss": mt.get("total_goals.o25_log_loss"),
                "extra_metric": f"MAE {mt['total_goals.mae']:.3f} g" if "total_goals.mae" in mt else "—",
            },
            {
                "market": "5a. Goles Local (O/U 1.5)",
                "n_samples": n_mkt.get("home_goals", ns),
                "accuracy": mt.get("home_goals.o15_accuracy")
                if mt.get("home_goals.o15_accuracy") is not None
                else mt.get("home_goals.o15_acc"),
                "brier": mt.get("home_goals.o15_brier"),
                "log_loss": mt.get("home_goals.o15_log_loss"),
                "extra_metric": f"MAE {mt['home_goals.mae']:.3f} g" if "home_goals.mae" in mt else "—",
            },
            {
                "market": "5b. Goles Visitante (O/U 1.5)",
                "n_samples": n_mkt.get("away_goals", ns),
                "accuracy": mt.get("away_goals.o15_accuracy")
                if mt.get("away_goals.o15_accuracy") is not None
                else mt.get("away_goals.o15_acc"),
                "brier": mt.get("away_goals.o15_brier"),
                "log_loss": mt.get("away_goals.o15_log_loss"),
                "extra_metric": f"MAE {mt['away_goals.mae']:.3f} g" if "away_goals.mae" in mt else "—",
            },
        ]

    # === Tab 3: FinOps ===
    usage_rows = session.execute(
        select(
            LlmUsageLog.provider,
            LlmUsageLog.model_name,
            LlmUsageLog.status,
            func.count(LlmUsageLog.id),
            func.coalesce(func.sum(LlmUsageLog.prompt_tokens), 0),
            func.coalesce(func.sum(LlmUsageLog.completion_tokens), 0),
            func.avg(LlmUsageLog.latency_ms),
        )
        .group_by(LlmUsageLog.provider, LlmUsageLog.model_name, LlmUsageLog.status)
        .order_by(LlmUsageLog.provider, LlmUsageLog.status)
    ).all()

    finops_rows: list[dict[str, Any]] = []
    total_llm_calls = 0
    total_llm_ok = 0
    total_tokens_in = 0
    total_tokens_out = 0
    for prov, mod, st, cnt, tok_in, tok_out, avg_lat in usage_rows:
        cnt_i = int(cnt)
        total_llm_calls += cnt_i
        if st == "ok":
            total_llm_ok += cnt_i
        total_tokens_in += int(tok_in or 0)
        total_tokens_out += int(tok_out or 0)
        finops_rows.append(
            {
                "provider": prov,
                "model_name": mod,
                "status": st,
                "calls": cnt_i,
                "prompt_tokens": int(tok_in or 0),
                "completion_tokens": int(tok_out or 0),
                "avg_latency_ms": round(float(avg_lat), 0) if avg_lat is not None else 0,
            }
        )

    total_finished = (
        session.scalar(
            select(func.count(Event.id)).where(Event.sport_id == sport.id, Event.status == "finished")
        )
        or 0
    )
    total_sealed_preds = (
        session.scalar(
            select(func.count(Prediction.id))
            .join(ModelRun, ModelRun.id == Prediction.model_run_id)
            .where(ModelRun.sport_id == sport.id, ModelRun.run_type == "production")
        )
        or 0
    )

    combo_matches_payload = [
        {
            "event_id": m["event_id"],
            "event_date": m["event_date"],
            "date_short_es": m["date_short_es"],
            "date_display_es": m["date_display_es"],
            "kickoff_cot": m["kickoff_cot"],
            "is_today": m["is_today"],
            "league_name": m["league_name"],
            "league_country": m["league_country"],
            "league_flag": m["league_flag"],
            "league_badge": m["league_badge"],
            "league_hue": m["league_hue"],
            "league_logo": m["league_logo"],
            "league_logo_dark": m["league_logo_dark"],
            "home_name": m["home_name"],
            "away_name": m["away_name"],
            "home_monogram": m["home_monogram"],
            "away_monogram": m["away_monogram"],
            "home_hue": m["home_hue"],
            "away_hue": m["away_hue"],
            "home_logo": m["home_logo"],
            "away_logo": m["away_logo"],
            "quick_1x2": m["quick_1x2"],
            "expected_goals": m["expected_goals"],
            "dnb_probs": m["predictions"].get("dnb"),
            "has_picks": m["has_picks"],
            "principal_pick": {
                "market": m["principal_pick"]["market"],
                "market_label": m["principal_pick"]["market_label"],
                "selection": m["principal_pick"]["selection"],
                "selection_label": m["principal_pick"]["selection_label"],
                "model_prob": m["principal_pick"]["model_prob"],
                "market_odds": m["principal_pick"]["market_odds"],
                "ev": m["principal_pick"]["ev"],
                "stake_kelly": m["principal_pick"]["stake_kelly"],
            }
            if m["principal_pick"]
            else None,
            "home_form_text": m["home_form_text"],
            "away_form_text": m["away_form_text"],
            "injuries_short": m["injuries_short"],
            "matrix": m["score_matrix"],
            "top_scores": m["top_scores"],
            "suggested_combos": m["suggested_combos"],
            "best_sgp_pick": m["best_sgp_pick"],
            "odds": m["odds_map"],
        }
        for m in matches
        if m["score_matrix"] is not None
    ]
    combo_matches_json = json.dumps(combo_matches_payload, ensure_ascii=False).replace("</", "<\\/")

    espn_live_config = {
        "sport_path": "soccer" if sport_code == "football" else sport_code,
        "slugs": sorted({m["espn_slug"] for m in active_picks_by_match if m.get("espn_slug")}),
    }
    espn_live_config_json = json.dumps(espn_live_config, ensure_ascii=False).replace("</", "<\\/")
    league_logos_json = json.dumps(league_logos_by_name, ensure_ascii=False).replace("</", "<\\/")

    return {
        "sport_code": sport.code,
        "sport_name": sport.name,
        "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
        "generated_at_bogota": (now_utc - timedelta(hours=5)).strftime("%Y-%m-%d %H:%M COT"),
        "today_str": today_str,
        "days_ahead": days_ahead,
        "value_thresholds": {"min_ev_pct": round(min_ev * 100, 1), "min_edge_pct": round(min_edge * 100, 1)},
        "latest_prod": {
            "id": latest_prod.id,
            "model_name": latest_prod.model_name,
            "model_version": latest_prod.model_version,
            "train_window": latest_prod.train_window_desc,
            "created_at": latest_prod.created_at_utc.strftime("%Y-%m-%d %H:%M UTC"),
        }
        if latest_prod is not None
        else None,
        "kpis": {
            "today_matches": today_count,
            "upcoming_matches": len(matches),
            "events_with_odds": events_with_market_odds,
            "today_value_signals": len(today_value_signals),
            "all_value_signals": len(all_value_signals),
            "today_picks_count": len(today_active_picks),
            "all_picks_count": len(all_active_picks),
            "today_kelly_exposure": round(sum(float(p["stake_kelly"]) for p in today_active_picks), 2),
            "all_kelly_exposure": round(sum(float(p["stake_kelly"]) for p in all_active_picks), 2),
            "today_flat_exposure": round(sum(float(p["stake_flat"]) for p in today_active_picks), 2),
            "all_flat_exposure": round(sum(float(p["stake_flat"]) for p in all_active_picks), 2),
            "briefs_ok": briefs_ok_count,
            "total_finished_history": int(total_finished),
            "total_sealed_predictions": int(total_sealed_preds),
            "rag_docs": _load_rag_doc_count(),
            "llm_calls_total": total_llm_calls,
            "llm_calls_ok": total_llm_ok,
            "llm_tokens_total": total_tokens_in + total_tokens_out,
        },
        "staking_cfg": staking_cfg,
        "paper_summary": paper_summary,
        "svg_curve": svg_curve,
        "perf_periods_json": perf_periods_json,
        "perf_scopes_json": perf_scopes_json,
        "perf_scope_pills": perf_scope_pills,
        "default_perf_scope": "all",
        "active_picks": all_active_picks,
        "today_active_picks": today_active_picks,
        "active_picks_by_day": active_picks_by_day,
        "active_picks_by_match": active_picks_by_match,
        "active_picks_by_league": active_picks_by_league,
        "espn_live_config_json": espn_live_config_json,
        "league_logos_json": league_logos_json,
        "league_logos": league_logos_by_name,
        "suggested_parlays": suggested_parlays,
        "suggested_parlays_json": suggested_parlays_json,
        "suggested_match_sgps": suggested_match_sgps,
        "suggested_match_sgps_json": suggested_match_sgps_json,
        "picks_sidebar": picks_sidebar_summary,
        "market_validation_mode": val_mode,
        "market_validation_rows": market_validation_rows,
        "leagues": sorted(leagues_present),
        "league_counts": league_match_counts,
        "leagues_meta": leagues_meta,
        "dates_summary": dates_summary,
        "matches": matches,
        "combo_matches_json": combo_matches_json,
        "value_signals": all_value_signals,
        "today_value_signals": today_value_signals,
        "audit_leagues": ordered_audit_leagues,
        "audit_tables": audit_tables,
        "prod_audit_rows": prod_list,
        "finops_rows": finops_rows,
    }


def render_dashboard_html(
    session: Session,
    *,
    output_path: Path | str | None = None,
    sport_code: str = "football",
    days_ahead: int = 7,
    today: date | None = None,
    write_dated_snapshot: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Renderiza el Dashboard HTML autónomo a disco desde SQLite."""
    if sport_code == "nba":
        from src.core.dashboard.nba_generator import render_nba_dashboard_html

        return render_nba_dashboard_html(
            session,
            output_path=output_path,
            days_ahead=days_ahead,
            today=today,
            write_dated_snapshot=write_dated_snapshot,
        )

    data = collect_dashboard_data(
        session,
        sport_code=sport_code,
        days_ahead=days_ahead,
        today=today,
    )
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("dashboard.html.j2")
    html_content = template.render(**data)

    target = Path(output_path) if output_path is not None else DEFAULT_DASHBOARD_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_content, encoding="utf-8")

    if write_dated_snapshot:
        snap = target.parent / f"dashboard_{data['today_str']}.html"
        snap.write_text(html_content, encoding="utf-8")

    return target, data
