"""Generador determinista del Dashboard HTML minimalista para NBA (Hito 2.5).

Regla de arquitectura:
- Vive en ``src/core/dashboard/`` y nunca importa código de ``src/sports/``.
- Lee exclusivamente de SQLite (events, predictions, event_stats[odds], context_signals,
  paper_picks, paper_combos, model_runs) con rendimiento y bankroll 100% separados de Fútbol.
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from src.core.config import PROJECT_ROOT, get_sports_config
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
from src.core.evals.picks import (
    MARKET_LABELS,
    ODDS_SOURCE_PRIORITY,
    build_perf_scopes_payload,
    build_suggested_parlays,
    classify_confidence_label,
    format_stake_units,
    get_staking_config,
    rank_event_picks,
    summarize_paper_trading,
)
from src.core.evals.points_dist import BivariatePointsDist
from src.core.evals.value import remove_vig_proportional

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_NBA_DASHBOARD_PATH = PROJECT_ROOT / "output" / "dashboard" / "nba.html"

_WEEKDAYS_ES = ("Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom")
_MONTHS_ES = ("", "Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic")
_ALLOWED_LOGO_PREFIXES = (
    "https://a.espncdn.com/",
    "https://a1.espncdn.com/",
    "https://s.espncdn.com/",
)

_STATUS_LABEL_MAP = {
    "won": ("Ganado", "won"),
    "lost": ("Perdido", "lost"),
    "void": ("Nulo", "void"),
    "pending": ("Pendiente", "pending"),
}


def _safe_logo_url(meta: dict[str, Any] | None, key: str = "logo_url") -> str | None:
    if not isinstance(meta, dict):
        return None
    url = meta.get(key)
    if isinstance(url, str):
        u = url.strip()
        if any(u.startswith(p) for p in _ALLOWED_LOGO_PREFIXES):
            return u
    return None


def _format_date_es(d: date, ref_today: date) -> dict[str, Any]:
    wd = _WEEKDAYS_ES[d.weekday()]
    mo = _MONTHS_ES[d.month]
    if d == ref_today:
        display = f"Hoy · {d.day:02d} {mo}"
    elif d == ref_today + timedelta(days=1):
        display = f"Mañana · {d.day:02d} {mo}"
    else:
        display = f"{wd} {d.day:02d} {mo}"
    return {
        "iso": d.isoformat(),
        "weekday_short": wd,
        "short_label": f"{d.day:02d} {mo}",
        "display_label": display,
    }


def _nba_short_name(full_name: str) -> str:
    """Devuelve el apodo corto NBA estilo Sofascore (ej. 'Houston Rockets' -> 'Rockets')."""
    s = str(full_name or "").strip()
    if "Trail Blazers" in s:
        return "Trail Blazers"
    parts = s.split()
    return parts[-1] if parts else s


def _fair_odds(prob: float) -> float | None:
    p = float(prob or 0.0)
    if p <= 0.001 or p >= 0.9999:
        return None
    return round(1.0 / p, 2)


def _prob_tone(prob: float) -> str:
    p = float(prob or 0.0)
    if p >= 0.65:
        return "high"
    if p >= 0.50:
        return "mid"
    return "low"


def _build_bankroll_svg(curve: list[dict[str, Any]], initial_bankroll: float = 100.0) -> dict[str, Any]:
    """Construye geometría SVG simple de la curva de bankroll NBA."""
    if len(curve) < 2:
        return {"has_data": False, "polyline": "", "min_val": initial_bankroll, "max_val": initial_bankroll}
    vals = [float(p.get("kelly", initial_bankroll)) for p in curve]
    lo = min(min(vals), initial_bankroll) - 2.0
    hi = max(max(vals), initial_bankroll) + 2.0
    span = max(hi - lo, 4.0)
    w, h, pad = 640.0, 170.0, 18.0
    pts: list[str] = []
    n = len(vals)
    for idx, v in enumerate(vals):
        x = pad + (w - 2 * pad) * (idx / max(n - 1, 1))
        y = h - pad - (h - 2 * pad) * ((v - lo) / span)
        pts.append(f"{x:.1f},{y:.1f}")
    base_y = h - pad - (h - 2 * pad) * ((initial_bankroll - lo) / span)
    return {
        "has_data": True,
        "polyline": " ".join(pts),
        "base_y": round(base_y, 1),
        "min_val": round(lo, 1),
        "max_val": round(hi, 1),
        "width": int(w),
        "height": int(h),
        "positive": vals[-1] >= initial_bankroll,
    }


def _pick_best_odds_for_nba_event(
    odds_by_src: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Selecciona cuotas de mayor prioridad (Pinnacle > Bet365 > DraftKings) por mercado NBA."""
    ordered = sorted(
        odds_by_src.keys(),
        key=lambda s: ODDS_SOURCE_PRIORITY.get(s, 0),
        reverse=True,
    )
    out: dict[str, Any] = {
        "has_odds": False,
        "winner": None,
        "spread": None,
        "total_points": None,
        "home_points": None,
        "away_points": None,
        "spread_alts": {},
        "total_alts": {},
        "home_pts_alts": {},
        "away_pts_alts": {},
    }

    def _decode_alt_tok(tok: str) -> float | None:
        s = str(tok or "").strip()
        if not s:
            return None
        if s == "0_0":
            return 0.0
        sign = -1.0 if s.startswith("m") else 1.0
        if s[0] in ("m", "p"):
            s = s[1:]
        try:
            return round(sign * float(s.replace("_", ".")), 1)
        except ValueError:
            return None

    for src in ordered:
        sm = odds_by_src[src]
        if out["winner"] is None and "odds_winner_home" in sm and "odds_winner_away" in sm:
            oh, oa = sm["odds_winner_home"], sm["odds_winner_away"]
            fp, _ = remove_vig_proportional([oh, oa])
            if all(x is not None for x in fp):
                out["winner"] = {
                    "source": src,
                    "home_odds": round(oh, 3),
                    "away_odds": round(oa, 3),
                    "home_fair": round(float(fp[0]), 4),
                    "away_fair": round(float(fp[1]), 4),
                }
                out["has_odds"] = True

        if out["spread"] is None and all(k in sm for k in ("odds_spread_line", "odds_spread_home", "odds_spread_away")):
            line = round(float(sm["odds_spread_line"]), 1)
            oh, oa = sm["odds_spread_home"], sm["odds_spread_away"]
            fp, _ = remove_vig_proportional([oh, oa])
            if all(x is not None for x in fp):
                out["spread"] = {
                    "source": src,
                    "line": line,
                    "away_line": round(-line, 1),
                    "home_odds": round(oh, 3),
                    "away_odds": round(oa, 3),
                    "home_fair": round(float(fp[0]), 4),
                    "away_fair": round(float(fp[1]), 4),
                }
                out["has_odds"] = True

        # Extraer líneas alternativas de Spread
        for k, oh in sm.items():
            if k.startswith("odds_spread_alt_") and k.endswith("_home"):
                tok = k[len("odds_spread_alt_") : -len("_home")]
                ka = f"odds_spread_alt_{tok}_away"
                if ka not in sm:
                    continue
                ln = _decode_alt_tok(tok)
                if ln is not None and ln not in out["spread_alts"]:
                    oa = float(sm[ka])
                    if float(oh) > 1.01 and oa > 1.01:
                        out["spread_alts"][ln] = {"source": src, "home_odds": round(float(oh), 3), "away_odds": round(oa, 3)}
                        out["has_odds"] = True

        for key, pref, alt_bucket in (
            ("total_points", "total", "total_alts"),
            ("home_points", "home_pts", "home_pts_alts"),
            ("away_points", "away_pts", "away_pts_alts"),
        ):
            lk, ok, uk = f"odds_{pref}_line", f"odds_{pref}_over", f"odds_{pref}_under"
            if out[key] is None and all(k in sm for k in (lk, ok, uk)):
                line = round(float(sm[lk]), 1)
                ov, un = sm[ok], sm[uk]
                fp, _ = remove_vig_proportional([ov, un])
                if all(x is not None for x in fp):
                    out[key] = {
                        "source": src,
                        "line": line,
                        "over_odds": round(ov, 3),
                        "under_odds": round(un, 3),
                        "over_fair": round(float(fp[0]), 4),
                        "under_fair": round(float(fp[1]), 4),
                    }
                    out["has_odds"] = True
            head = f"odds_{pref}_alt_"
            for k, ov in sm.items():
                if k.startswith(head) and k.endswith("_over"):
                    tok = k[len(head) : -len("_over")]
                    ku = f"{head}{tok}_under"
                    if ku not in sm:
                        continue
                    ln = _decode_alt_tok(tok)
                    if ln is not None and ln not in out[alt_bucket]:
                        un = float(sm[ku])
                        if float(ov) > 1.01 and un > 1.01:
                            out[alt_bucket][ln] = {"source": src, "over_odds": round(float(ov), 3), "under_odds": round(un, 3)}
                            out["has_odds"] = True

    return out


def _build_nba_value_tables(
    *,
    dist: BivariatePointsDist,
    ev_odds: dict[str, Any],
    home_abbr: str,
    away_abbr: str,
    winner_block: dict[str, Any],
    spread_block: dict[str, Any],
    total_block: dict[str, Any],
    home_pts_block: dict[str, Any],
    away_pts_block: dict[str, Any],
    min_ev: float,
    min_edge: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Construye tablas de valor con escalera multi-línea (principal + alternativas)."""

    def _eval_pair(
        market_label: str,
        items: list[tuple[str, float, float | None]],
        pair_id: str,
    ) -> tuple[list[dict[str, Any]], float | None]:
        odds_vals = [o for _, _, o in items]
        fair_probs: list[float | None] = [None] * len(items)
        vig: float | None = None
        if all(o is not None and o > 1.01 for o in odds_vals):
            nv, v = remove_vig_proportional([float(o) for o in odds_vals])
            fair_probs = [round(float(x), 5) for x in nv]
            vig = round(float(v), 5)
        rows: list[dict[str, Any]] = []
        for idx, (lbl, m_prob, m_odds) in enumerate(items):
            mp = max(min(float(m_prob), 0.999), 0.001)
            fo = _fair_odds(mp)
            mfp = fair_probs[idx]
            edge = round(mp - mfp, 5) if mfp is not None else None
            ev = round(mp * float(m_odds) - 1.0, 5) if (m_odds is not None and m_odds > 1.01) else None
            verdict: str | None = None
            if ev is not None:
                eff_edge = edge if edge is not None else (mp - (1.0 / float(m_odds)))
                if ev >= min_ev and eff_edge >= min_edge:
                    verdict = "VALUE"
                elif ev > 0.0:
                    verdict = "WATCH"
                else:
                    verdict = "NO_VALUE"
            rows.append(
                {
                    "pair_id": pair_id,
                    "market_label": market_label,
                    "selection_label": lbl,
                    "model_prob": mp,
                    "fair_odds": fo,
                    "market_odds": round(float(m_odds), 2) if (m_odds is not None and m_odds > 1.01) else None,
                    "market_fair_prob": mfp,
                    "edge": edge,
                    "ev": ev,
                    "verdict": verdict,
                }
            )
        return rows, vig

    tables: dict[str, Any] = {}
    value_hits: list[dict[str, Any]] = []

    def _collect(rows: list[dict[str, Any]]) -> None:
        for r in rows:
            if r["verdict"] == "VALUE":
                value_hits.append(r)

    # 1. Ganador (Moneyline)
    w_odds = winner_block.get("odds") or {}
    w_rows, w_vig = _eval_pair(
        "Ganador (Moneyline)",
        [
            (f"Gana {home_abbr}", winner_block["p_home"] / 100.0, w_odds.get("home_odds")),
            (f"Gana {away_abbr}", winner_block["p_away"] / 100.0, w_odds.get("away_odds")),
        ],
        pair_id="winner",
    )
    tables["winner"] = {"rows": w_rows, "vig": w_vig}
    _collect(w_rows)

    # 2. Hándicap (Spread) — Escalera principal + alternativas (reales de OddsPapi o escalera modelo)
    sp_main = float(spread_block["line"])
    sp_alts: dict[float, dict[str, Any]] = dict(ev_odds.get("spread_alts") or {})
    if spread_block.get("odds"):
        sp_alts[sp_main] = spread_block["odds"]
    if len(sp_alts) <= 1:
        sp_lines = sorted({round(sp_main + d, 1) for d in (-5.0, -2.5, 0.0, 2.5, 5.0)})
    else:
        sp_lines = sorted(set(sp_alts.keys()) | {sp_main})
    sp_rows: list[dict[str, Any]] = []
    sp_vig: float | None = None
    for idx_l, ln in enumerate(sp_lines):
        q = sp_alts.get(ln) or {}
        ph = dist.prob_spread(ln, side="home")["p_win_no_push"]
        pa = dist.prob_spread(ln, side="away")["p_win_no_push"]
        al = round(-ln, 1)
        tag = " ★" if abs(ln - sp_main) < 1e-6 else ""
        r_pair, v = _eval_pair(
            f"Hándicap {ln:+.1f}",
            [
                (f"{home_abbr} {ln:+.1f}{tag}", ph, q.get("home_odds")),
                (f"{away_abbr} {al:+.1f}{tag}", pa, q.get("away_odds")),
            ],
            pair_id=f"sp_{idx_l}",
        )
        if abs(ln - sp_main) < 1e-6:
            sp_vig = v
        sp_rows.extend(r_pair)
        _collect(r_pair)
    tables["spread"] = {"line": sp_main, "rows": sp_rows, "vig": sp_vig, "n_lines": len(sp_lines)}

    # 3. Puntos Totales — Escalera principal + alternativas
    tot_main = float(total_block["line"])
    tot_alts: dict[float, dict[str, Any]] = dict(ev_odds.get("total_alts") or {})
    if total_block.get("odds"):
        tot_alts[tot_main] = total_block["odds"]
    if len(tot_alts) <= 1:
        tot_lines = sorted({round(tot_main + d, 1) for d in (-8.0, -4.0, 0.0, 4.0, 8.0)})
    else:
        tot_lines = sorted(set(tot_alts.keys()) | {tot_main})
    tot_rows: list[dict[str, Any]] = []
    tot_vig: float | None = None
    for idx_l, ln in enumerate(tot_lines):
        q = tot_alts.get(ln) or {}
        pt = dist.prob_total(ln)
        tag = " ★" if abs(ln - tot_main) < 1e-6 else ""
        r_pair, v = _eval_pair(
            f"Total {ln:.1f}",
            [
                (f"Más de {ln:.1f}{tag}", pt["p_over_no_push"], q.get("over_odds")),
                (f"Menos de {ln:.1f}{tag}", pt["p_under_no_push"], q.get("under_odds")),
            ],
            pair_id=f"tot_{idx_l}",
        )
        if abs(ln - tot_main) < 1e-6:
            tot_vig = v
        tot_rows.extend(r_pair)
        _collect(r_pair)
    tables["total_points"] = {
        "line": tot_main,
        "expected": total_block["expected"],
        "rows": tot_rows,
        "vig": tot_vig,
        "n_lines": len(tot_lines),
    }

    # 4. Puntos por Equipo (Local y Visitante) — Escalera principal + alternativas
    for key_t, block_t, alt_key, team_side, abbr in (
        ("home_points", home_pts_block, "home_pts_alts", "home", home_abbr),
        ("away_points", away_pts_block, "away_pts_alts", "away", away_abbr),
    ):
        t_main = float(block_t["line"])
        t_alts: dict[float, dict[str, Any]] = dict(ev_odds.get(alt_key) or {})
        if block_t.get("odds"):
            t_alts[t_main] = block_t["odds"]
        if len(t_alts) <= 1:
            t_lines = sorted({round(t_main + d, 1) for d in (-4.0, 0.0, 4.0)})
        else:
            t_lines = sorted(set(t_alts.keys()) | {t_main})
        t_rows: list[dict[str, Any]] = []
        t_vig: float | None = None
        for idx_l, ln in enumerate(t_lines):
            q = t_alts.get(ln) or {}
            pt = dist.prob_team_points(ln, team=team_side)
            tag = " ★" if abs(ln - t_main) < 1e-6 else ""
            r_pair, v = _eval_pair(
                f"Puntos {abbr} {ln:.1f}",
                [
                    (f"Más de {ln:.1f}{tag}", pt["p_over_no_push"], q.get("over_odds")),
                    (f"Menos de {ln:.1f}{tag}", pt["p_under_no_push"], q.get("under_odds")),
                ],
                pair_id=f"{team_side}_{idx_l}",
            )
            if abs(ln - t_main) < 1e-6:
                t_vig = v
            t_rows.extend(r_pair)
            _collect(r_pair)
        tables[key_t] = {
            "line": t_main,
            "expected": block_t["expected"],
            "rows": t_rows,
            "vig": t_vig,
            "n_lines": len(t_lines),
        }

    return tables, value_hits


def collect_nba_dashboard_data(
    session: Session,
    *,
    days_ahead: int = 7,
    today: date | None = None,
) -> dict[str, Any]:
    """Recopila todos los datos de NBA desde SQLite para renderizar ``nba.html``."""
    now_utc = datetime.now(timezone.utc)
    bogota_tz = timezone(timedelta(hours=-5))
    now_bogota = now_utc.astimezone(bogota_tz)
    ref_today = today or now_bogota.date()
    today_str = ref_today.isoformat()

    cfg = get_sports_config()
    odds_cfg = cfg.get("odds") or {}
    min_ev = float(odds_cfg.get("value_min_ev", 0.03))
    min_edge = float(odds_cfg.get("value_min_edge", 0.02))
    nba_cfg = (cfg.get("sports") or {}).get("nba") or {}
    league_cfg = (nba_cfg.get("leagues") or [{}])[0]
    nba_logo_light = league_cfg.get("logo_url") or "https://a.espncdn.com/i/teamlogos/leagues/500/nba.png"
    nba_logo_dark = league_cfg.get("logo_dark_url") or "https://a.espncdn.com/i/teamlogos/leagues/500-dark/nba.png"

    sport = session.scalar(select(Sport).where(Sport.code == "nba"))
    paper_summary = summarize_paper_trading(session, sport_code="nba")
    perf_scopes_payload, perf_scope_pills = build_perf_scopes_payload(
        session,
        primary_summary=paper_summary,
        primary_sport_code="nba",
    )
    perf_scopes_json = json.dumps(perf_scopes_payload, ensure_ascii=False).replace("</", "<\\/")
    staking_cfg = get_staking_config("nba")

    if sport is None:
        return {
            "sport_code": "nba",
            "sport_name": "NBA",
            "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
            "generated_at_bogota": now_bogota.strftime("%d %b %H:%M COT"),
            "today_str": today_str,
            "nba_logo_light": nba_logo_light,
            "nba_logo_dark": nba_logo_dark,
            "matches": [],
            "dates_summary": [],
            "active_picks": [],
            "picks_matches": [],
            "today_active_picks": False,
            "value_thresholds": {"min_ev_pct": round(min_ev * 100.0, 1), "min_edge_pct": round(min_edge * 100.0, 1)},
            "suggested_parlays": [],
            "combo_matches_json": "[]",
            "paper_summary": paper_summary,
            "svg_curve": {"has_data": False},
            "perf_periods_json": "{}",
            "perf_scopes_json": perf_scopes_json,
            "perf_scope_pills": perf_scope_pills,
            "default_perf_scope": "all",
            "kpis": {"upcoming_matches": 0, "today_matches": 0, "briefs_ok": 0, "rag_docs": 0, "llm_calls_ok": 0, "llm_calls_total": 0, "llm_tokens_total": 0},
        }

    latest_prod = session.scalar(
        select(ModelRun)
        .where(ModelRun.sport_id == sport.id, ModelRun.run_type == "production")
        .order_by(ModelRun.id.desc())
    )

    home_p = aliased(Participant)
    away_p = aliased(Participant)
    ev_rows = session.execute(
        select(
            Event.id,
            Event.event_date,
            Event.event_datetime_utc,
            Event.status,
            Event.home_score,
            Event.away_score,
            Event.home_id,
            Event.away_id,
            Event.external_ids_json,
            League.name.label("league_name"),
            home_p.canonical_name.label("home_name"),
            home_p.metadata_json.label("home_meta"),
            away_p.canonical_name.label("away_name"),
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
        .order_by(Event.event_date.asc(), Event.event_datetime_utc.asc(), Event.id.asc())
    ).mappings().all()

    ev_ids = [int(r["id"]) for r in ev_rows]

    # Predicciones selladas: prioriza la corrida production más reciente y hace fallback
    # a corridas archived pre-tipoff (evita perder partidos que ya iniciaron antes de un upgrade)
    preds_by_ev: dict[int, dict[str, dict[str, Any]]] = {}
    if ev_ids:
        pred_rows = session.execute(
            select(Prediction, ModelRun.run_type)
            .join(ModelRun, ModelRun.id == Prediction.model_run_id)
            .where(
                ModelRun.sport_id == sport.id,
                ModelRun.run_type.in_(["production", "archived"]),
                Prediction.event_id.in_(ev_ids),
            )
            .order_by(ModelRun.id.asc(), Prediction.id.asc())
        ).all()
        pred_rows_sorted = sorted(
            pred_rows,
            key=lambda row: (
                1 if str(row[1]) == "production" else 0,
                int(row[0].model_run_id),
                int(row[0].id),
            ),
        )
        for pr, _run_type in pred_rows_sorted:
            preds_by_ev.setdefault(int(pr.event_id), {})[pr.market] = dict(pr.prediction_json)

    # Cuotas por evento y fuente
    odds_by_ev: dict[int, dict[str, dict[str, float]]] = {}
    if ev_ids:
        for es in session.scalars(
            select(EventStat).where(
                EventStat.event_id.in_(ev_ids),
                EventStat.category == "odds",
            )
        ).all():
            odds_by_ev.setdefault(int(es.event_id), {}).setdefault(str(es.source), {})[
                str(es.metric_name)
            ] = float(es.metric_value)

    # Elo pre-partido por evento
    elo_by_ev: dict[int, dict[str, float]] = {}
    if ev_ids:
        for es in session.scalars(
            select(EventStat).where(
                EventStat.event_id.in_(ev_ids),
                EventStat.metric_name == "elo_pre",
            )
        ).all():
            elo_by_ev.setdefault(int(es.event_id), {})[str(es.side)] = float(es.metric_value)

    # Señales contextuales (lesiones ESPN NBA + briefs RAG)
    ctx_by_ev: dict[int, dict[str, Any]] = {}
    briefs_ok = 0
    if ev_ids:
        for cs in session.scalars(
            select(ContextSignal).where(
                ContextSignal.event_id.in_(ev_ids),
                (ContextSignal.expires_at_utc.is_(None)) | (ContextSignal.expires_at_utc >= now_utc),
            )
        ).all():
            eid = int(cs.event_id)
            bucket = ctx_by_ev.setdefault(eid, {"home_injuries": [], "away_injuries": [], "brief": None})
            raw = cs.raw_json or {}
            if cs.signal_type == "prematch_brief":
                bucket["brief"] = {"summary": cs.summary, "key_points": raw.get("key_points") or []}
                briefs_ok += 1
            else:
                side = raw.get("side")
                items = raw.get("items") or []
                entry = {
                    "impact": cs.impact_level,
                    "summary": cs.summary,
                    "items": items,
                }
                if side == "home":
                    bucket["home_injuries"].append(entry)
                elif side == "away":
                    bucket["away_injuries"].append(entry)

    # Picks activos de estos partidos
    picks_by_ev: dict[int, list[PaperPick]] = {}
    all_pick_objs: list[PaperPick] = []
    if ev_ids:
        all_pick_objs = list(
            session.scalars(
                select(PaperPick).where(
                    PaperPick.event_id.in_(ev_ids),
                    PaperPick.status != "void_leakage",
                )
            ).all()
        )
        for pk in all_pick_objs:
            picks_by_ev.setdefault(int(pk.event_id), []).append(pk)
    pick_ranks = rank_event_picks(all_pick_objs, sport_code="nba")

    matches: list[dict[str, Any]] = []
    combo_matches: list[dict[str, Any]] = []
    active_picks: list[dict[str, Any]] = []
    date_counts: dict[date, int] = {}
    today_matches_cnt = 0

    for r in ev_rows:
        eid = int(r["id"])
        ev_date: date = r["event_date"]
        ko_utc = r["event_datetime_utc"]
        ko_cot_str = "Por confirmar"
        ko_iso = ""
        if ko_utc is not None:
            ko_u = ko_utc.replace(tzinfo=timezone.utc) if ko_utc.tzinfo is None else ko_utc.astimezone(timezone.utc)
            ko_cot = ko_u.astimezone(bogota_tz)
            ko_cot_str = ko_cot.strftime("%H:%M")
            ko_iso = ko_u.isoformat()

        m_preds = preds_by_ev.get(eid) or {}
        has_prediction = "points_dist" in m_preds
        ev_odds = _pick_best_odds_for_nba_event(odds_by_ev.get(eid) or {})

        dist: BivariatePointsDist | None = None
        winner_block: dict[str, Any] | None = None
        spread_block: dict[str, Any] | None = None
        total_block: dict[str, Any] | None = None
        home_pts_block: dict[str, Any] | None = None
        away_pts_block: dict[str, Any] | None = None
        sp_line: float | None = None
        tot_line: float | None = None
        hp_line: float | None = None
        ap_line: float | None = None

        if has_prediction:
            dist = BivariatePointsDist.from_dict(m_preds["points_dist"])
            p_home, p_away = dist.prob_winner()

            # Línea principal a mostrar en tarjeta (mercado real o justa del modelo)
            sp_line = ev_odds["spread"]["line"] if ev_odds["spread"] else round(-dist.mu_margin * 2.0) / 2.0
            sp_h = dist.prob_spread(sp_line, side="home")
            sp_a = dist.prob_spread(sp_line, side="away")

            tot_line = ev_odds["total_points"]["line"] if ev_odds["total_points"] else round(dist.mu_total * 2.0) / 2.0
            tot_p = dist.prob_total(tot_line)

            hp_line = ev_odds["home_points"]["line"] if ev_odds["home_points"] else round(dist.mu_home * 2.0) / 2.0
            hp_p = dist.prob_team_points(hp_line, team="home")

            ap_line = ev_odds["away_points"]["line"] if ev_odds["away_points"] else round(dist.mu_away * 2.0) / 2.0
            ap_p = dist.prob_team_points(ap_line, team="away")

            winner_block = {
                "p_home": round(100.0 * p_home, 1),
                "p_away": round(100.0 * p_away, 1),
                "fair_home": _fair_odds(p_home),
                "fair_away": _fair_odds(p_away),
                "odds": ev_odds["winner"],
            }
            spread_block = {
                "line": sp_line,
                "away_line": round(-sp_line, 1),
                "expected_margin": round(dist.mu_margin, 1),
                "fair_home_line": round(-dist.mu_margin, 1),
                "p_home": round(100.0 * sp_h["p_win_no_push"], 1),
                "p_away": round(100.0 * sp_a["p_win_no_push"], 1),
                "p_push": round(100.0 * sp_h["p_push"], 1),
                "fair_home": _fair_odds(sp_h["p_win_no_push"]),
                "fair_away": _fair_odds(sp_a["p_win_no_push"]),
                "odds": ev_odds["spread"],
            }
            total_block = {
                "line": tot_line,
                "expected": round(dist.mu_total, 1),
                "p_over": round(100.0 * tot_p["p_over_no_push"], 1),
                "p_under": round(100.0 * tot_p["p_under_no_push"], 1),
                "p_push": round(100.0 * tot_p["p_push"], 1),
                "fair_over": _fair_odds(tot_p["p_over_no_push"]),
                "fair_under": _fair_odds(tot_p["p_under_no_push"]),
                "odds": ev_odds["total_points"],
            }
            home_pts_block = {
                "line": hp_line,
                "expected": round(dist.mu_home, 1),
                "p_over": round(100.0 * hp_p["p_over_no_push"], 1),
                "p_under": round(100.0 * hp_p["p_under_no_push"], 1),
                "fair_over": _fair_odds(hp_p["p_over_no_push"]),
                "fair_under": _fair_odds(hp_p["p_under_no_push"]),
                "odds": ev_odds["home_points"],
            }
            away_pts_block = {
                "line": ap_line,
                "expected": round(dist.mu_away, 1),
                "p_over": round(100.0 * ap_p["p_over_no_push"], 1),
                "p_under": round(100.0 * ap_p["p_under_no_push"], 1),
                "fair_over": _fair_odds(ap_p["p_over_no_push"]),
                "fair_under": _fair_odds(ap_p["p_under_no_push"]),
                "odds": ev_odds["away_points"],
            }

        home_name = str(r["home_name"])
        away_name = str(r["away_name"])
        home_meta = r["home_meta"] or {}
        away_meta = r["away_meta"] or {}
        ext = r["external_ids_json"] or {}

        home_abbr = str(home_meta.get("abbr") or home_name[:3].upper())
        away_abbr = str(away_meta.get("abbr") or away_name[:3].upper())

        value_tables: dict[str, Any] = {}
        value_hits: list[dict[str, Any]] = []
        most_probable: dict[str, Any] | None = None
        if has_prediction and dist is not None and winner_block and spread_block and total_block and home_pts_block and away_pts_block:
            value_tables, value_hits = _build_nba_value_tables(
                dist=dist,
                ev_odds=ev_odds,
                home_abbr=home_abbr,
                away_abbr=away_abbr,
                winner_block=winner_block,
                spread_block=spread_block,
                total_block=total_block,
                home_pts_block=home_pts_block,
                away_pts_block=away_pts_block,
                min_ev=min_ev,
                min_edge=min_edge,
            )
            candidates = [
                {"selection_label": f"Gana {home_name}", "model_prob": winner_block["p_home"] / 100.0},
                {"selection_label": f"Gana {away_name}", "model_prob": winner_block["p_away"] / 100.0},
                {"selection_label": f"{home_abbr} {spread_block['line']:+.1f}", "model_prob": spread_block["p_home"] / 100.0},
                {"selection_label": f"{away_abbr} {spread_block['away_line']:+.1f}", "model_prob": spread_block["p_away"] / 100.0},
                {"selection_label": f"Total Más de {total_block['line']:.1f}", "model_prob": total_block["p_over"] / 100.0},
                {"selection_label": f"Total Menos de {total_block['line']:.1f}", "model_prob": total_block["p_under"] / 100.0},
            ]
            most_probable = max(candidates, key=lambda c: c["model_prob"])

        ev_picks_formatted: list[dict[str, Any]] = []
        for idx_pk, pk in enumerate(
            sorted(picks_by_ev.get(eid) or [], key=lambda x: (pick_ranks.get(int(x.id), 99), -float(x.stake_kelly), -float(x.ev), x.id)),
            start=1,
        ):
            rank = pick_ranks.get(int(pk.id), idx_pk)
            st_lbl, st_cls = _STATUS_LABEL_MAP.get(pk.status, ("Pendiente", "pending"))
            stake_val = round(float(pk.stake_kelly or 0.5), 2)
            stake_int = max(1, int(math.ceil(stake_val)))
            stake_display = format_stake_units(stake_val)
            item = {
                "id": int(pk.id),
                "event_id": eid,
                "espn_id": str(ext.get("espn_id") or ""),
                "event_date": ev_date.isoformat(),
                "is_today": ev_date == ref_today,
                "kickoff_cot": ko_cot_str,
                "match": f"{home_name} vs {away_name}",
                "home_name": home_name,
                "away_name": away_name,
                "home_logo": _safe_logo_url(home_meta),
                "away_logo": _safe_logo_url(away_meta),
                "league_name": "NBA",
                "market": pk.market,
                "market_label": MARKET_LABELS.get(pk.market, pk.market),
                "selection": pk.selection,
                "selection_label": pk.selection_label,
                "model_prob": float(pk.model_prob),
                "market_fair_prob": float(pk.market_fair_prob) if pk.market_fair_prob is not None else None,
                "prob_pct": round(100.0 * float(pk.model_prob), 1),
                "prob_tone": _prob_tone(float(pk.model_prob)),
                "fair_odds": _fair_odds(float(pk.model_prob)),
                "market_odds": round(float(pk.market_odds), 2),
                "ev": float(pk.ev),
                "edge": float(pk.edge),
                "stake_kelly": stake_val,
                "stake_int": stake_int,
                "stake_display": stake_display,
                "pick_rank": rank,
                "confidence": classify_confidence_label(float(pk.stake_kelly)),
                "is_principal": rank == 1,
                "tier": "principal" if rank == 1 else "secundario",
                "status": pk.status,
                "status_label": st_lbl,
                "status_cls": st_cls,
            }
            ev_picks_formatted.append(item)
            active_picks.append(item)

        principal_pick = next((p for p in ev_picks_formatted if p["is_principal"]), None)
        secondary_picks = [p for p in ev_picks_formatted if not p["is_principal"]]

        ev_ctx = ctx_by_ev.get(eid) or {"home_injuries": [], "away_injuries": [], "brief": None}
        home_med_items = [it for blk in ev_ctx["home_injuries"] for it in (blk.get("items") or [])]
        away_med_items = [it for blk in ev_ctx["away_injuries"] for it in (blk.get("items") or [])]
        total_med_players = len(home_med_items) + len(away_med_items)
        injuries_short = [
            f"{home_abbr}: {it.get('player', '')} ({it.get('status', '')})"
            for it in home_med_items[:4]
            if it.get("player")
        ] + [
            f"{away_abbr}: {it.get('player', '')} ({it.get('status', '')})"
            for it in away_med_items[:4]
            if it.get("player")
        ]
        has_high_injury = any(
            str(blk.get("impact") or "").lower() in ("high", "critical")
            for blk in (ev_ctx["home_injuries"] + ev_ctx["away_injuries"])
        )
        ev_elo = elo_by_ev.get(eid) or {}
        date_info = _format_date_es(ev_date, ref_today)
        date_counts[ev_date] = date_counts.get(ev_date, 0) + 1
        if ev_date == ref_today:
            today_matches_cnt += 1

        match_card = {
            "event_id": eid,
            "espn_id": str(ext.get("espn_id") or ""),
            "event_date": ev_date.isoformat(),
            "date_label": date_info["display_label"],
            "short_date": date_info["short_label"],
            "kickoff_cot": ko_cot_str,
            "kickoff_utc": ko_iso,
            "status": str(r["status"]),
            "home_score": int(r["home_score"]) if r["home_score"] is not None else None,
            "away_score": int(r["away_score"]) if r["away_score"] is not None else None,
            "home_name": home_name,
            "away_name": away_name,
            "home_short": _nba_short_name(home_name),
            "away_short": _nba_short_name(away_name),
            "home_abbr": home_abbr,
            "away_abbr": away_abbr,
            "home_logo": _safe_logo_url(home_meta),
            "away_logo": _safe_logo_url(away_meta),
            "elo_home": round(ev_elo["home"], 0) if "home" in ev_elo else None,
            "elo_away": round(ev_elo["away"], 0) if "away" in ev_elo else None,
            "home_med_items": home_med_items,
            "away_med_items": away_med_items,
            "injuries_short": injuries_short,
            "total_med_players": total_med_players,
            "has_high_injury": has_high_injury,
            "has_prediction": has_prediction,
            "dist": dist.to_dict() if dist is not None else None,
            "winner": winner_block,
            "spread": spread_block,
            "total_points": total_block,
            "home_points": home_pts_block,
            "away_points": away_pts_block,
            "value_tables": value_tables,
            "value_hits": value_hits,
            "most_probable": most_probable,
            "has_odds": ev_odds["has_odds"],
            "picks": ev_picks_formatted,
            "principal_pick": principal_pick,
            "secondary_picks": secondary_picks,
            "context": ev_ctx,
        }
        matches.append(match_card)

        if has_prediction and dist is not None:
            combo_matches.append(
                {
                    "event_id": eid,
                    "event_date": ev_date.isoformat(),
                    "kickoff_cot": ko_cot_str,
                    "home_name": home_name,
                    "away_name": away_name,
                    "home_abbr": match_card["home_abbr"],
                    "away_abbr": match_card["away_abbr"],
                    "home_logo": match_card["home_logo"],
                    "away_logo": match_card["away_logo"],
                    "dist": dist.to_dict(),
                    "lines": {
                        "spread": sp_line,
                        "total_points": tot_line,
                        "home_points": hp_line,
                        "away_points": ap_line,
                    },
                    "odds": {
                        "winner_home": ev_odds["winner"]["home_odds"] if ev_odds["winner"] else None,
                        "winner_away": ev_odds["winner"]["away_odds"] if ev_odds["winner"] else None,
                        "spread_home": ev_odds["spread"]["home_odds"] if ev_odds["spread"] else None,
                        "spread_away": ev_odds["spread"]["away_odds"] if ev_odds["spread"] else None,
                        "total_over": ev_odds["total_points"]["over_odds"] if ev_odds["total_points"] else None,
                        "total_under": ev_odds["total_points"]["under_odds"] if ev_odds["total_points"] else None,
                        "home_over": ev_odds["home_points"]["over_odds"] if ev_odds["home_points"] else None,
                        "home_under": ev_odds["home_points"]["under_odds"] if ev_odds["home_points"] else None,
                        "away_over": ev_odds["away_points"]["over_odds"] if ev_odds["away_points"] else None,
                        "away_under": ev_odds["away_points"]["under_odds"] if ev_odds["away_points"] else None,
                    },
                }
            )

    # Agrupar picks por partido (misma estructura visual y cronológica que Fútbol)
    picks_matches: list[dict[str, Any]] = []
    for mc in matches:
        if not mc["picks"]:
            continue
        brief_obj = (mc.get("context") or {}).get("brief")
        brief_summary = brief_obj.get("summary") if isinstance(brief_obj, dict) else None
        picks_matches.append(
            {
                "event_id": mc["event_id"],
                "espn_id": mc["espn_id"],
                "event_date": mc["event_date"],
                "is_today": mc["event_date"] == today_str,
                "date_display_es": mc["date_label"],
                "date_short_es": mc["short_date"],
                "kickoff_cot": mc["kickoff_cot"],
                "kickoff_iso_utc": mc["kickoff_utc"],
                "db_status": mc["status"],
                "home_name": mc["home_name"],
                "away_name": mc["away_name"],
                "home_logo": mc["home_logo"],
                "away_logo": mc["away_logo"],
                "home_score": mc["home_score"],
                "away_score": mc["away_score"],
                "match": f"{mc['home_name']} vs {mc['away_name']}",
                "picks": mc["picks"],
                "total_med_players": mc["total_med_players"],
                "injuries_short": mc["injuries_short"],
                "brief_summary": brief_summary,
                "has_context_preview": bool(brief_summary or mc["injuries_short"]),
            }
        )
    today_active_picks = any(pm["is_today"] for pm in picks_matches)

    # Ordenar picks planos por Stake desc, fecha/hora asc (para combinadas sugeridas)
    active_picks.sort(key=lambda p: (-p["stake_int"], not p["is_principal"], p["event_date"], p["kickoff_cot"]))

    # Sugerir dobles multi-partido NBA EV+ (solo si combinadas habilitadas para NBA)
    pending_for_parlays = [p for p in active_picks if p["status"] == "pending"]
    suggested_parlays = (
        build_suggested_parlays(
            pending_for_parlays,
            max_combos=12,
            max_appearances_per_event=2,
            kelly_fraction=staking_cfg["kelly_fraction"],
            sport_code="nba",
        )
        if staking_cfg.get("seal_combos_enabled", True)
        else []
    )

    date_picks_counts: dict[str, int] = {}
    for pk in active_picks:
        d_iso = str(pk["event_date"])
        date_picks_counts[d_iso] = date_picks_counts.get(d_iso, 0) + 1
    today_picks_cnt = date_picks_counts.get(today_str, 0)

    dates_summary = [
        {
            **_format_date_es(d, ref_today),
            "date": d.isoformat(),
            "count": cnt,
            "picks_count": date_picks_counts.get(d.isoformat(), 0),
        }
        for d, cnt in sorted(date_counts.items())
    ]

    # Rendimiento NBA separado (Totalizado y Por Mes — mismo esquema completo del Studio Cuantitativo)
    by_period = paper_summary.get("by_period") or {}
    all_period = by_period.get("all") or {}
    svg_curve = _build_bankroll_svg(
        all_period.get("equity_curve") or paper_summary.get("equity_curve") or [],
        initial_bankroll=float(paper_summary.get("initial_bankroll", 100.0)),
    )

    perf_periods_payload: dict[str, Any] = {}
    for pk_key, pdata in by_period.items():
        p_copy = {k: v for k, v in pdata.items() if k != "config"}
        p_copy["svg_curve"] = _build_bankroll_svg(
            pdata.get("equity_curve") or [],
            initial_bankroll=float(paper_summary.get("initial_bankroll", 100.0)),
        )
        perf_periods_payload[pk_key] = p_copy
    if "all" not in perf_periods_payload:
        perf_periods_payload["all"] = {
            **{
                k: v
                for k, v in paper_summary.items()
                if k not in ("config", "by_period", "available_months")
            },
            "svg_curve": svg_curve,
        }

    return {
        "sport_code": "nba",
        "sport_name": "NBA",
        "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
        "generated_at_bogota": now_bogota.strftime("%d %b %H:%M COT"),
        "today_str": today_str,
        "days_ahead": days_ahead,
        "nba_logo_light": nba_logo_light,
        "nba_logo_dark": nba_logo_dark,
        "latest_prod": {
            "id": latest_prod.id,
            "model_version": latest_prod.model_version,
            "train_window": latest_prod.train_window_desc,
        }
        if latest_prod is not None
        else None,
        "matches": matches,
        "dates_summary": dates_summary,
        "active_picks": active_picks,
        "picks_matches": picks_matches,
        "today_active_picks": today_active_picks,
        "value_thresholds": {"min_ev_pct": round(min_ev * 100.0, 1), "min_edge_pct": round(min_edge * 100.0, 1)},
        "suggested_parlays": suggested_parlays,
        "combo_matches_json": json.dumps(combo_matches, ensure_ascii=False).replace("</", "<\\/"),
        "paper_summary": paper_summary,
        "svg_curve": svg_curve,
        "perf_periods_json": json.dumps(perf_periods_payload, ensure_ascii=False).replace("</", "<\\/"),
        "perf_scopes_json": perf_scopes_json,
        "perf_scope_pills": perf_scope_pills,
        "default_perf_scope": "all",
        "available_months": paper_summary.get("available_months") or [],
        "kpis": {
            "upcoming_matches": len(matches),
            "today_matches": today_matches_cnt,
            "today_picks_count": today_picks_cnt,
            "briefs_ok": briefs_ok,
            "rag_docs": 0,
            "llm_calls_ok": 0,
            "llm_calls_total": 0,
            "llm_tokens_total": 0,
        },
    }


def render_nba_dashboard_html(
    session: Session,
    *,
    output_path: Path | str | None = None,
    days_ahead: int = 7,
    today: date | None = None,
    write_dated_snapshot: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Renderiza el Dashboard HTML autónomo de NBA (`output/dashboard/nba.html`)."""
    data = collect_nba_dashboard_data(session, days_ahead=days_ahead, today=today)
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("nba_dashboard.html.j2")
    html_content = template.render(**data)

    target = Path(output_path) if output_path is not None else DEFAULT_NBA_DASHBOARD_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_content, encoding="utf-8")

    if write_dated_snapshot:
        snap = target.parent / f"nba_{data['today_str']}.html"
        snap.write_text(html_content, encoding="utf-8")

    return target, data
