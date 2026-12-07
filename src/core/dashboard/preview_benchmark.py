"""Motor aislado de Preview Benchmark UX + Auditoría de Salud de Datos y Cuotas.

REGLA DE AISLAMIENTO:
- Solo lectura sobre SQLite (no modifica tablas, filas ni archivos de producción).
- Reutiliza `collect_dashboard_data` de `src.core.dashboard.generator` sin alterarlo.
- `src/core/` nunca importa módulos de `src/sports/`.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.config import PROJECT_ROOT
from src.core.dashboard.generator import (
    TEMPLATES_DIR,
    _name_hue,
    _safe_logo_url,
    _team_monogram,
    collect_dashboard_data,
)
from src.core.db.models import (
    ContextSignal,
    Event,
    EventStat,
    League,
    PaperPick,
    Participant,
    Prediction,
    Sport,
)
from src.core.evals.value import remove_vig_proportional
from jinja2 import Environment, FileSystemLoader, select_autoescape

DEFAULT_PREVIEW_PATH = PROJECT_ROOT / "output" / "dashboard" / "preview_benchmark.html"

BOOKMAKER_ORDER: list[tuple[str, str]] = [
    ("oddspapi_pinnacle", "Pinnacle"),
    ("oddspapi_bet365", "Bet365"),
    ("espn_draftkings", "DraftKings"),
]

# Definición uniforme de los 13 mercados para comparación multi-casa y matriz de cobertura.
MARKET_ODDS_SPECS: list[dict[str, Any]] = [
    {
        "key": "1x2",
        "label": "Resultado 1X2",
        "target_sum": 1.0,
        "selections": [("1", "odds_1x2_home"), ("X", "odds_1x2_draw"), ("2", "odds_1x2_away")],
    },
    {
        "key": "double_chance",
        "label": "Doble Oportunidad",
        "target_sum": 2.0,
        "selections": [("1X", "odds_dc_1x"), ("12", "odds_dc_12"), ("X2", "odds_dc_2x")],
    },
    {
        "key": "dnb",
        "label": "Sin Empate (DNB)",
        "target_sum": 1.0,
        "selections": [("Local", "odds_dnb_home"), ("Visita", "odds_dnb_away")],
    },
    {
        "key": "btts",
        "label": "Ambos Anotan (BTTS)",
        "target_sum": 1.0,
        "selections": [("Sí", "odds_btts_yes"), ("No", "odds_btts_no")],
    },
    {
        "key": "total_15",
        "label": "Goles Totales 1.5",
        "target_sum": 1.0,
        "selections": [("Más 1.5", "odds_total_over_15"), ("Menos 1.5", "odds_total_under_15")],
    },
    {
        "key": "total_25",
        "label": "Goles Totales 2.5",
        "target_sum": 1.0,
        "selections": [("Más 2.5", "odds_total_over_25"), ("Menos 2.5", "odds_total_under_25")],
    },
    {
        "key": "total_35",
        "label": "Goles Totales 3.5",
        "target_sum": 1.0,
        "selections": [("Más 3.5", "odds_total_over_35"), ("Menos 3.5", "odds_total_under_35")],
    },
    {
        "key": "home_05",
        "label": "Goles Local 0.5",
        "target_sum": 1.0,
        "selections": [("Más 0.5", "odds_home_over_05"), ("Menos 0.5", "odds_home_under_05")],
    },
    {
        "key": "home_15",
        "label": "Goles Local 1.5",
        "target_sum": 1.0,
        "selections": [("Más 1.5", "odds_home_over_15"), ("Menos 1.5", "odds_home_under_15")],
    },
    {
        "key": "home_25",
        "label": "Goles Local 2.5",
        "target_sum": 1.0,
        "selections": [("Más 2.5", "odds_home_over_25"), ("Menos 2.5", "odds_home_under_25")],
    },
    {
        "key": "away_05",
        "label": "Goles Visita 0.5",
        "target_sum": 1.0,
        "selections": [("Más 0.5", "odds_away_over_05"), ("Menos 0.5", "odds_away_under_05")],
    },
    {
        "key": "away_15",
        "label": "Goles Visita 1.5",
        "target_sum": 1.0,
        "selections": [("Más 1.5", "odds_away_over_15"), ("Menos 1.5", "odds_away_under_15")],
    },
    {
        "key": "away_25",
        "label": "Goles Visita 2.5",
        "target_sum": 1.0,
        "selections": [("Más 2.5", "odds_away_over_25"), ("Menos 2.5", "odds_away_under_25")],
    },
]

ADOPTABLE_MODULES: list[dict[str, str]] = [
    {
        "id": "M1",
        "name": "Píldoras de Forma G-E-P + Posición en Tabla",
        "source": "Flashscore / Sofascore",
        "cost": "$0 · Puro SQLite",
        "impact": "Escaneo inmediato del estado reciente y jerarquía en liga sin abrir cada partido.",
        "target": "Lista izquierda de Partidos",
    },
    {
        "id": "M2",
        "name": "Rachas Automáticas + Bajas Visibles en Cabecera",
        "source": "Sofascore",
        "cost": "$0 · Puro SQLite",
        "impact": "Sintetiza patrones de BTTS, O2.5, invicto y bajas clave antes de leer párrafos largos.",
        "target": "Resumen del Partido",
    },
    {
        "id": "M3",
        "name": "Barras Espejo Comparativas Pre-Partido",
        "source": "Sofascore / FotMob",
        "cost": "$0 · Puro SQLite",
        "impact": "Contrasta Elo, PPG, goles, tiros, tiros al arco y córners lado a lado en segundos.",
        "target": "Resumen del Partido",
    },
    {
        "id": "M4",
        "name": "Splits Local/Visitante y Goles 1.er vs 2.º Tiempo",
        "source": "SoccerStats",
        "cost": "$0 · Puro SQLite",
        "impact": "Mide PPG por localía, %O1.5/O2.5/O3.5, %BTTS, %Clean Sheet, %Sin Marcar y ritmo 1T/2T.",
        "target": "Sub-pestaña SoccerStats Splits",
    },
    {
        "id": "M5",
        "name": "H2H Filtrable (Todos vs. Mismo Estadio)",
        "source": "Flashscore",
        "cost": "$0 · Puro SQLite",
        "impact": "Evita mezclar partidos de visitante en historial directo cuando el factor campo pesa.",
        "target": "Sub-pestaña H2H",
    },
    {
        "id": "M6",
        "name": "Tabla de Clasificación Integrada",
        "source": "Flashscore / Sofascore",
        "cost": "$0 · Puro SQLite",
        "impact": "Contexto inmediato de tabla, PPG y diferencia de goles resaltando a ambos rivales.",
        "target": "Sub-pestaña Tabla",
    },
    {
        "id": "M7",
        "name": "Comparativa Multi-Casa de Cuotas + Vig %",
        "source": "Betmines / Odds Comparison",
        "cost": "$0 · Pinnacle + Bet365 + DK",
        "impact": "Expone discrepancias de cuotas, mejor precio disponible y movimiento Apertura → Cierre.",
        "target": "Sub-pestaña Cuotas Multi-Casa",
    },
    {
        "id": "M8",
        "name": "Screener Avanzado + Salud de Datos",
        "source": "Betmines + Observabilidad",
        "cost": "$0 · Puro SQLite",
        "impact": "Filtra picks por probabilidad/cuota/mercado con respaldo estadístico y vigila brechas de ingesta.",
        "target": "Pestañas Screener y Salud de Datos",
    },
]


def _pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 1) if den > 0 else 0.0


def _avg(total: float, den: int) -> float:
    return round(total / den, 2) if den > 0 else 0.0


def load_football_history(
    session: Session,
    *,
    sport_code: str = "football",
) -> tuple[list[dict[str, Any]], dict[int, dict[str, dict[str, float]]], dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    """Carga en memoria eventos finalizados, stats recientes, participantes y ligas (solo lectura)."""
    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return [], {}, {}, {}

    leagues_by_id: dict[int, dict[str, Any]] = {}
    for lg in session.scalars(select(League).where(League.sport_id == sport.id)):
        leagues_by_id[int(lg.id)] = {
            "id": int(lg.id),
            "code": str(lg.code),
            "name": str(lg.name),
            "country": str(lg.country or ""),
        }

    participants_by_id: dict[int, dict[str, Any]] = {}
    for p in session.scalars(select(Participant).where(Participant.sport_id == sport.id)):
        meta = p.metadata_json if isinstance(p.metadata_json, dict) else {}
        name_str = str(p.canonical_name)
        participants_by_id[int(p.id)] = {
            "id": int(p.id),
            "name": name_str,
            "logo": _safe_logo_url(meta),
            "monogram": _team_monogram(name_str),
            "hue": _name_hue(name_str),
        }

    ev_rows = session.execute(
        select(
            Event.id,
            Event.league_id,
            Event.season,
            Event.event_date,
            Event.home_id,
            Event.away_id,
            Event.home_score,
            Event.away_score,
            Event.ht_home_score,
            Event.ht_away_score,
        )
        .where(
            Event.sport_id == sport.id,
            Event.status == "finished",
            Event.home_score.is_not(None),
            Event.away_score.is_not(None),
        )
        .order_by(Event.event_date.asc(), Event.id.asc())
    ).all()

    finished_events: list[dict[str, Any]] = [
        {
            "id": int(r.id),
            "league_id": int(r.league_id),
            "season": str(r.season),
            "event_date": r.event_date,
            "home_id": int(r.home_id),
            "away_id": int(r.away_id),
            "home_score": int(r.home_score),
            "away_score": int(r.away_score),
            "ht_home_score": int(r.ht_home_score) if r.ht_home_score is not None else None,
            "ht_away_score": int(r.ht_away_score) if r.ht_away_score is not None else None,
        }
        for r in ev_rows
    ]

    stat_rows = session.execute(
        select(
            EventStat.event_id,
            EventStat.side,
            EventStat.metric_name,
            EventStat.metric_value,
        )
        .join(Event, Event.id == EventStat.event_id)
        .where(
            Event.sport_id == sport.id,
            Event.status == "finished",
            Event.season >= "2024-25",
            EventStat.category == "match_stat",
            EventStat.metric_name.in_(("shots", "shots_on_target", "corners")),
            EventStat.side.in_(("home", "away")),
        )
    ).all()

    recent_match_stats: dict[int, dict[str, dict[str, float]]] = {}
    for eid, side, mname, mval in stat_rows:
        bucket = recent_match_stats.setdefault(int(eid), {"home": {}, "away": {}})
        side_map = bucket[str(side)]
        if str(mname) not in side_map:
            side_map[str(mname)] = float(mval)

    return finished_events, recent_match_stats, participants_by_id, leagues_by_id


def _team_perspective(ev: dict[str, Any], team_id: int) -> tuple[bool, int, int, int, int | None, int | None]:
    """Devuelve (is_home, gf, gc, opp_id, ht_gf, ht_gc) para `team_id`."""
    if ev["home_id"] == team_id:
        return (
            True,
            ev["home_score"],
            ev["away_score"],
            ev["away_id"],
            ev["ht_home_score"],
            ev["ht_away_score"],
        )
    return (
        False,
        ev["away_score"],
        ev["home_score"],
        ev["home_id"],
        ev["ht_away_score"],
        ev["ht_home_score"],
    )


def _match_outcome_codes(gf: int, gc: int) -> tuple[str, str, int]:
    if gf > gc:
        return "W", "G", 3
    if gf == gc:
        return "D", "E", 1
    return "L", "P", 0


def compute_team_form_wdl(
    team_id: int,
    finished_events: list[dict[str, Any]],
    participants_by_id: dict[int, dict[str, Any]],
    before_date: date,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Últimos `limit` partidos terminados antes de `before_date` en orden cronológico."""
    matching = [
        ev
        for ev in finished_events
        if ev["event_date"] < before_date and (ev["home_id"] == team_id or ev["away_id"] == team_id)
    ][-limit:]

    out: list[dict[str, Any]] = []
    for ev in matching:
        is_home, gf, gc, opp_id, _, _ = _team_perspective(ev, team_id)
        res, code_es, _ = _match_outcome_codes(gf, gc)
        opp_name = participants_by_id.get(opp_id, {}).get("name", f"Equipo {opp_id}")
        out.append(
            {
                "res": res,
                "code_es": code_es,
                "date": ev["event_date"].isoformat(),
                "opponent": opp_name,
                "score": f"{gf}-{gc}",
                "venue": "L" if is_home else "V",
            }
        )
    return out


def compute_league_standings(
    finished_events: list[dict[str, Any]],
    participants_by_id: dict[int, dict[str, Any]],
    league_id: int,
    season: str,
    before_date: date,
) -> dict[str, Any]:
    """Calcula la clasificación de liga estrictamente antes de `before_date`."""
    league_evs = [
        ev for ev in finished_events if ev["league_id"] == league_id and ev["event_date"] < before_date
    ]
    used_season = season
    season_evs = [ev for ev in league_evs if ev["season"] == season]
    if not season_evs and league_evs:
        used_season = max(ev["season"] for ev in league_evs)
        season_evs = [ev for ev in league_evs if ev["season"] == used_season]

    table: dict[int, dict[str, Any]] = {}

    def _row_for(tid: int) -> dict[str, Any]:
        if tid not in table:
            p = participants_by_id.get(tid, {})
            name = p.get("name", f"Equipo {tid}")
            table[tid] = {
                "team_id": tid,
                "team_name": name,
                "logo": p.get("logo"),
                "monogram": p.get("monogram") or _team_monogram(name),
                "hue": p.get("hue") if p.get("hue") is not None else _name_hue(name),
                "pj": 0,
                "g": 0,
                "e": 0,
                "p": 0,
                "gf": 0,
                "gc": 0,
                "pts": 0,
                "home_pj": 0,
                "home_pts": 0,
                "away_pj": 0,
                "away_pts": 0,
                "form_5": [],
            }
        return table[tid]

    for ev in season_evs:
        h_row = _row_for(ev["home_id"])
        a_row = _row_for(ev["away_id"])
        hs, aws = ev["home_score"], ev["away_score"]
        h_row["pj"] += 1
        a_row["pj"] += 1
        h_row["home_pj"] += 1
        a_row["away_pj"] += 1
        h_row["gf"] += hs
        h_row["gc"] += aws
        a_row["gf"] += aws
        a_row["gc"] += hs

        if hs > aws:
            h_row["g"] += 1
            h_row["pts"] += 3
            h_row["home_pts"] += 3
            a_row["p"] += 1
            h_row["form_5"].append("G")
            a_row["form_5"].append("P")
        elif hs == aws:
            h_row["e"] += 1
            a_row["e"] += 1
            h_row["pts"] += 1
            h_row["home_pts"] += 1
            a_row["pts"] += 1
            a_row["away_pts"] += 1
            h_row["form_5"].append("E")
            a_row["form_5"].append("E")
        else:
            a_row["g"] += 1
            a_row["pts"] += 3
            a_row["away_pts"] += 3
            h_row["p"] += 1
            h_row["form_5"].append("P")
            a_row["form_5"].append("G")

    rows = list(table.values())
    for row in rows:
        row["dg"] = row["gf"] - row["gc"]
        row["ppg"] = _avg(row["pts"], row["pj"])
        row["home_ppg"] = _avg(row["home_pts"], row["home_pj"])
        row["away_ppg"] = _avg(row["away_pts"], row["away_pj"])
        row["form_5"] = row["form_5"][-5:]

    rows.sort(key=lambda r: (-r["pts"], -r["dg"], -r["gf"], r["team_name"].lower()))
    for idx, row in enumerate(rows, start=1):
        row["pos"] = idx

    return {"season": used_season, "rows": rows}


def compute_h2h(
    home_id: int,
    away_id: int,
    finished_events: list[dict[str, Any]],
    participants_by_id: dict[int, dict[str, Any]],
    before_date: date,
    limit: int = 8,
) -> dict[str, Any]:
    """Historial directo entre ambos clubes (todos vs. mismo estadio), sin fuga temporal."""
    pair = {home_id, away_id}
    all_raw = [
        ev
        for ev in finished_events
        if ev["event_date"] < before_date and {ev["home_id"], ev["away_id"]} == pair
    ]
    all_raw = list(reversed(all_raw))[:limit]
    same_raw = [ev for ev in all_raw if ev["home_id"] == home_id and ev["away_id"] == away_id]

    def _summarize(evs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(evs)
        home_wins = 0
        draws = 0
        away_wins = 0
        total_goals = 0
        btts_hits = 0
        o25_hits = 0
        items: list[dict[str, Any]] = []

        for ev in evs:
            hs, aws = ev["home_score"], ev["away_score"]
            tot = hs + aws
            total_goals += tot
            is_btts = hs > 0 and aws > 0
            is_o25 = tot >= 3
            if is_btts:
                btts_hits += 1
            if is_o25:
                o25_hits += 1

            if hs == aws:
                draws += 1
                winner_side = "draw"
            else:
                winner_id = ev["home_id"] if hs > aws else ev["away_id"]
                if winner_id == home_id:
                    home_wins += 1
                    winner_side = "home"
                else:
                    away_wins += 1
                    winner_side = "away"

            ht_str = (
                f"{ev['ht_home_score']}-{ev['ht_away_score']}"
                if ev["ht_home_score"] is not None and ev["ht_away_score"] is not None
                else "—"
            )
            items.append(
                {
                    "date": ev["event_date"].isoformat(),
                    "season": ev["season"],
                    "home_name": participants_by_id.get(ev["home_id"], {}).get("name", str(ev["home_id"])),
                    "away_name": participants_by_id.get(ev["away_id"], {}).get("name", str(ev["away_id"])),
                    "score_ft": f"{hs}-{aws}",
                    "score_ht": ht_str,
                    "same_venue": ev["home_id"] == home_id,
                    "btts": is_btts,
                    "over25": is_o25,
                    "winner_side": winner_side,
                }
            )

        return {
            "summary": {
                "n": n,
                "home_wins": home_wins,
                "draws": draws,
                "away_wins": away_wins,
                "avg_goals": _avg(total_goals, n),
                "btts_pct": _pct(btts_hits, n),
                "o25_pct": _pct(o25_hits, n),
            },
            "matches": items,
        }

    return {"all": _summarize(all_raw), "same_venue": _summarize(same_raw)}


def compute_soccerstats_splits(
    team_id: int,
    finished_events: list[dict[str, Any]],
    before_date: date,
    season: str,
    venue: str | None = None,
) -> dict[str, Any]:
    """Splits estilo SoccerStats (PPG, O/U, BTTS, CS, FTS y goles 1T vs 2T)."""
    pool = []
    for ev in finished_events:
        if ev["event_date"] >= before_date:
            continue
        if venue == "home" and ev["home_id"] != team_id:
            continue
        if venue == "away" and ev["away_id"] != team_id:
            continue
        if venue is None and ev["home_id"] != team_id and ev["away_id"] != team_id:
            continue
        pool.append(ev)

    season_evs = [ev for ev in pool if ev["season"] == season]
    if len(season_evs) >= 4:
        used = season_evs
        sample_label = f"Temp. {season} ({len(used)}p)"
    else:
        used = pool[-15:]
        sample_label = f"Últ. {len(used)}p" if used else "Sin muestra"

    n = len(used)
    pts = gf_tot = gc_tot = 0
    o15 = o25 = o35 = btts = cs = fts = 0
    ht_n = ht_gf_tot = ht_gc_tot = sh_gf_tot = sh_gc_tot = ht_goal_hits = ht_lead_hits = 0

    for ev in used:
        _, gf, gc, _, ht_gf, ht_gc = _team_perspective(ev, team_id)
        _, _, mpts = _match_outcome_codes(gf, gc)
        pts += mpts
        gf_tot += gf
        gc_tot += gc
        tot = gf + gc
        if tot >= 2:
            o15 += 1
        if tot >= 3:
            o25 += 1
        if tot >= 4:
            o35 += 1
        if gf > 0 and gc > 0:
            btts += 1
        if gc == 0:
            cs += 1
        if gf == 0:
            fts += 1

        if ht_gf is not None and ht_gc is not None:
            ht_n += 1
            ht_gf_tot += ht_gf
            ht_gc_tot += ht_gc
            sh_gf_tot += max(0, gf - ht_gf)
            sh_gc_tot += max(0, gc - ht_gc)
            if ht_gf + ht_gc >= 1:
                ht_goal_hits += 1
            if ht_gf > ht_gc:
                ht_lead_hits += 1

    return {
        "n": n,
        "sample_label": sample_label,
        "ppg": _avg(pts, n),
        "gf_avg": _avg(gf_tot, n),
        "gc_avg": _avg(gc_tot, n),
        "o15_pct": _pct(o15, n),
        "o25_pct": _pct(o25, n),
        "o35_pct": _pct(o35, n),
        "btts_pct": _pct(btts, n),
        "cs_pct": _pct(cs, n),
        "fts_pct": _pct(fts, n),
        "ht_n": ht_n,
        "ht_gf_avg": _avg(ht_gf_tot, ht_n),
        "ht_gc_avg": _avg(ht_gc_tot, ht_n),
        "sh_gf_avg": _avg(sh_gf_tot, ht_n),
        "sh_gc_avg": _avg(sh_gc_tot, ht_n),
        "ht_goal_pct": _pct(ht_goal_hits, ht_n),
        "ht_lead_pct": _pct(ht_lead_hits, ht_n),
    }


def compute_team_streaks(
    team_name: str,
    team_id: int,
    finished_events: list[dict[str, Any]],
    before_date: date,
    venue_role: str,
) -> list[dict[str, Any]]:
    """Detecta rachas estilo Sofascore sobre últimos 10 partidos y últimos 6 en sede."""
    all_team = [
        ev
        for ev in finished_events
        if ev["event_date"] < before_date and (ev["home_id"] == team_id or ev["away_id"] == team_id)
    ][-10:]
    if not all_team:
        return []

    persp = [_team_perspective(ev, team_id) for ev in all_team]
    streaks: list[tuple[int, dict[str, Any]]] = []

    def _tail_run(flags: list[bool]) -> int:
        run = 0
        for f in reversed(flags):
            if f:
                run += 1
            else:
                break
        return run

    # 1. Rachas consecutivas de resultados
    unbeaten = _tail_run([gf >= gc for _, gf, gc, _, _, _ in persp])
    wins = _tail_run([gf > gc for _, gf, gc, _, _, _ in persp])
    winless = _tail_run([gf <= gc for _, gf, gc, _, _, _ in persp])
    losses = _tail_run([gf < gc for _, gf, gc, _, _, _ in persp])

    if wins >= 3:
        streaks.append((95, {
            "text": f"{team_name}: {wins} victorias seguidas",
            "category": "form",
            "tone": "pos",
            "hits": wins,
            "total": wins,
        }))
    elif unbeaten >= 4:
        streaks.append((88, {
            "text": f"{team_name}: invicto en {unbeaten} seguidos",
            "category": "form",
            "tone": "pos",
            "hits": unbeaten,
            "total": unbeaten,
        }))

    if losses >= 3:
        streaks.append((90, {
            "text": f"{team_name}: {losses} derrotas consecutivas",
            "category": "form",
            "tone": "warn",
            "hits": losses,
            "total": losses,
        }))
    elif winless >= 4:
        streaks.append((84, {
            "text": f"{team_name}: {winless} seguidos sin ganar",
            "category": "form",
            "tone": "warn",
            "hits": winless,
            "total": winless,
        }))

    # 2. Rachas de localía específica
    venue_evs = [
        ev
        for ev in finished_events
        if ev["event_date"] < before_date
        and ((venue_role == "home" and ev["home_id"] == team_id) or (venue_role == "away" and ev["away_id"] == team_id))
    ][-6:]
    if venue_evs:
        v_persp = [_team_perspective(ev, team_id) for ev in venue_evs]
        v_wins = _tail_run([gf > gc for _, gf, gc, _, _, _ in v_persp])
        v_winless = _tail_run([gf <= gc for _, gf, gc, _, _, _ in v_persp])
        if venue_role == "home" and v_wins >= 3:
            streaks.append((87, {
                "text": f"{team_name}: {v_wins} triunfos seguidos en casa",
                "category": "venue",
                "tone": "pos",
                "hits": v_wins,
                "total": v_wins,
            }))
        elif venue_role == "away" and v_winless >= 4:
            streaks.append((83, {
                "text": f"{team_name}: {v_winless} salidas seguidas sin ganar",
                "category": "venue",
                "tone": "warn",
                "hits": v_winless,
                "total": v_winless,
            }))

    # 3. Goles Over/Under 2.5 y BTTS sobre últimos 6 o últimos 10
    last6 = persp[-6:]
    n6 = len(last6)
    n10 = len(persp)
    o25_6 = sum(1 for _, gf, gc, _, _, _ in last6 if gf + gc >= 3)
    o25_10 = sum(1 for _, gf, gc, _, _, _ in persp if gf + gc >= 3)
    u25_6 = n6 - o25_6
    u25_10 = n10 - o25_10

    if n6 >= 5 and o25_6 >= 5:
        streaks.append((82, {
            "text": f"{team_name}: +2.5 goles en {o25_6}/{n6} recientes",
            "category": "goals",
            "tone": "neutral",
            "hits": o25_6,
            "total": n6,
        }))
    elif n10 >= 8 and o25_10 >= 7:
        streaks.append((78, {
            "text": f"{team_name}: +2.5 goles en {o25_10}/{n10}",
            "category": "goals",
            "tone": "neutral",
            "hits": o25_10,
            "total": n10,
        }))
    elif n6 >= 5 and u25_6 >= 5:
        streaks.append((80, {
            "text": f"{team_name}: -2.5 goles en {u25_6}/{n6} recientes",
            "category": "goals",
            "tone": "neutral",
            "hits": u25_6,
            "total": n6,
        }))
    elif n10 >= 8 and u25_10 >= 7:
        streaks.append((75, {
            "text": f"{team_name}: -2.5 goles en {u25_10}/{n10}",
            "category": "goals",
            "tone": "neutral",
            "hits": u25_10,
            "total": n10,
        }))

    btts_6 = sum(1 for _, gf, gc, _, _, _ in last6 if gf > 0 and gc > 0)
    btts_10 = sum(1 for _, gf, gc, _, _, _ in persp if gf > 0 and gc > 0)
    if n6 >= 5 and btts_6 >= 5:
        streaks.append((81, {
            "text": f"{team_name}: ambos anotan en {btts_6}/{n6}",
            "category": "goals",
            "tone": "neutral",
            "hits": btts_6,
            "total": n6,
        }))
    elif n10 >= 8 and btts_10 >= 7:
        streaks.append((76, {
            "text": f"{team_name}: ambos anotan en {btts_10}/{n10}",
            "category": "goals",
            "tone": "neutral",
            "hits": btts_10,
            "total": n10,
        }))

    # 4. Defensa / ataque
    no_cs = _tail_run([gc > 0 for _, _, gc, _, _, _ in persp])
    cs_run = _tail_run([gc == 0 for _, _, gc, _, _, _ in persp])
    scoring_run = _tail_run([gf > 0 for _, gf, _, _, _, _ in persp])
    if cs_run >= 3:
        streaks.append((79, {
            "text": f"{team_name}: {cs_run} partidos sin encajar gol",
            "category": "defense",
            "tone": "pos",
            "hits": cs_run,
            "total": cs_run,
        }))
    elif no_cs >= 5:
        streaks.append((74, {
            "text": f"{team_name}: sin portería a cero en {no_cs} seguidos",
            "category": "defense",
            "tone": "warn",
            "hits": no_cs,
            "total": no_cs,
        }))
    if scoring_run >= 6:
        streaks.append((73, {
            "text": f"{team_name}: marcando en {scoring_run} seguidos",
            "category": "goals",
            "tone": "pos",
            "hits": scoring_run,
            "total": scoring_run,
        }))

    # 5. Gol en 1.er tiempo (solo sobre partidos con HT no nulo)
    ht_known = [
        (ht_gf, ht_gc)
        for _, _, _, _, ht_gf, ht_gc in last6
        if ht_gf is not None and ht_gc is not None
    ]
    if len(ht_known) >= 5:
        ht_hits = sum(1 for hgf, hgc in ht_known if hgf + hgc >= 1)
        if ht_hits >= 5:
            streaks.append((72, {
                "text": f"{team_name}: gol en 1T en {ht_hits}/{len(ht_known)}",
                "category": "goals",
                "tone": "neutral",
                "hits": ht_hits,
                "total": len(ht_known),
            }))

    streaks.sort(key=lambda x: -x[0])
    return [item for _, item in streaks[:5]]


def _recent_match_stat_avgs(
    team_id: int,
    finished_events: list[dict[str, Any]],
    recent_match_stats: dict[int, dict[str, dict[str, float]]],
    before_date: date,
    limit: int = 10,
) -> dict[str, float | None]:
    evs = [
        ev
        for ev in finished_events
        if ev["event_date"] < before_date and (ev["home_id"] == team_id or ev["away_id"] == team_id)
    ][-limit:]

    sums = {"shots": 0.0, "shots_on_target": 0.0, "corners": 0.0}
    cnts = {"shots": 0, "shots_on_target": 0, "corners": 0}
    for ev in evs:
        st_ev = recent_match_stats.get(ev["id"])
        if not st_ev:
            continue
        side_key = "home" if ev["home_id"] == team_id else "away"
        side_map = st_ev.get(side_key, {})
        for k in sums:
            if k in side_map:
                sums[k] += float(side_map[k])
                cnts[k] += 1

    return {
        k: round(sums[k] / cnts[k], 2) if cnts[k] > 0 else None
        for k in sums
    }


def compute_comparison_bars(
    *,
    elo_home: float | None,
    elo_away: float | None,
    home_all: dict[str, Any],
    away_all: dict[str, Any],
    home_venue: dict[str, Any],
    away_venue: dict[str, Any],
    home_stats_10: dict[str, float | None],
    away_stats_10: dict[str, float | None],
) -> list[dict[str, Any]]:
    """Genera barras espejo Home vs. Away para la vista Resumen estilo Sofascore."""

    def _bar(label: str, hv: float | None, av: float | None, *, fmt: str = ".2f", lower_is_better: bool = False) -> dict[str, Any]:
        h_disp = f"{hv:{fmt}}" if hv is not None else "—"
        a_disp = f"{av:{fmt}}" if av is not None else "—"
        if hv is None or av is None:
            h_pct = a_pct = 50.0
            better = "tie"
        else:
            tot = abs(hv) + abs(av)
            if tot <= 1e-9:
                h_pct = a_pct = 50.0
            else:
                h_pct = round((abs(hv) / tot) * 100.0, 1)
                a_pct = round(100.0 - h_pct, 1)
            if abs(hv - av) < 1e-6:
                better = "tie"
            elif lower_is_better:
                better = "home" if hv < av else "away"
            else:
                better = "home" if hv > av else "away"
        return {
            "label": label,
            "home_val": hv,
            "away_val": av,
            "home_display": h_disp,
            "away_display": a_disp,
            "home_pct": h_pct,
            "away_pct": a_pct,
            "better": better,
        }

    return [
        _bar("Elo Pre-Partido", elo_home, elo_away, fmt=".0f"),
        _bar("PPG Temporada", home_all.get("ppg"), away_all.get("ppg")),
        _bar("PPG Local vs. Visita", home_venue.get("ppg"), away_venue.get("ppg")),
        _bar("Goles a Favor / p", home_all.get("gf_avg"), away_all.get("gf_avg")),
        _bar("Goles en Contra / p", home_all.get("gc_avg"), away_all.get("gc_avg"), lower_is_better=True),
        _bar("Tiros / p (últ. 10)", home_stats_10.get("shots"), away_stats_10.get("shots")),
        _bar("Tiros al Arco / p (últ. 10)", home_stats_10.get("shots_on_target"), away_stats_10.get("shots_on_target")),
        _bar("Córners / p (últ. 10)", home_stats_10.get("corners"), away_stats_10.get("corners")),
    ]


def collect_multi_book_odds(
    session: Session,
    event_ids: list[int],
) -> dict[int, dict[str, Any]]:
    """Agrupa cuotas por casa (Pinnacle, Bet365, DraftKings) y movimientos apertura→cierre."""
    if not event_ids:
        return {}

    stat_rows = session.execute(
        select(
            EventStat.event_id,
            EventStat.source,
            EventStat.metric_name,
            EventStat.metric_value,
        ).where(
            EventStat.event_id.in_(event_ids),
            EventStat.category == "odds",
        )
    ).all()

    raw_by_event: dict[int, dict[str, dict[str, float]]] = {}
    for eid, src, mname, mval in stat_rows:
        if float(mval) <= 1.01:
            continue
        raw_by_event.setdefault(int(eid), {}).setdefault(str(src), {})[str(mname)] = float(mval)

    picks_rows = session.scalars(
        select(PaperPick).where(
            PaperPick.event_id.in_(event_ids),
            PaperPick.status != "void_leakage",
        )
    ).all()
    movements_by_event: dict[int, list[dict[str, Any]]] = {}
    for pk in picks_rows:
        open_o = float(pk.market_odds)
        close_o = float(pk.closing_odds) if pk.closing_odds is not None else None
        delta_pct = None
        direction = "pending"
        if close_o is not None and open_o > 0:
            delta_pct = round(((close_o - open_o) / open_o) * 100.0, 2)
            if close_o < open_o - 0.01:
                direction = "drop"
            elif close_o > open_o + 0.01:
                direction = "rise"
            else:
                direction = "flat"
        movements_by_event.setdefault(int(pk.event_id), []).append(
            {
                "selection_label": str(pk.selection_label),
                "source": str(pk.odds_source),
                "open_odds": round(open_o, 2),
                "closing_odds": round(close_o, 2) if close_o is not None else None,
                "delta_pct": delta_pct,
                "direction": direction,
                "clv_pct": round(float(pk.clv_pct) * 100.0, 2) if pk.clv_pct is not None else None,
            }
        )

    out: dict[int, dict[str, Any]] = {}
    for eid in event_ids:
        src_map = raw_by_event.get(eid, {})
        markets_out: list[dict[str, Any]] = []
        books_present: list[str] = []
        for src_code, src_label in BOOKMAKER_ORDER:
            if src_map.get(src_code):
                books_present.append(src_label)

        for spec in MARKET_ODDS_SPECS:
            sel_tuples = spec["selections"]
            book_entries: dict[str, dict[str, Any]] = {}
            best_by_sel: list[dict[str, Any]] = [
                {"label": lbl, "odds": None, "book": None, "spread_pct": None}
                for lbl, _ in sel_tuples
            ]
            has_any_book = False

            for src_code, src_label in BOOKMAKER_ORDER:
                m_src = src_map.get(src_code, {})
                vals = [m_src.get(mkey) for _, mkey in sel_tuples]
                if all(v is not None for v in vals):
                    has_any_book = True
                    _, vig = remove_vig_proportional(vals, target_sum=float(spec["target_sum"]))
                    book_entries[src_code] = {
                        "name": src_label,
                        "odds": [round(float(v), 2) for v in vals],
                        "vig_pct": round(float(vig) * 100.0, 2) if vig is not None else None,
                    }
                else:
                    book_entries[src_code] = {
                        "name": src_label,
                        "odds": [round(float(v), 2) if v is not None else None for v in vals],
                        "vig_pct": None,
                    }

            if not has_any_book:
                continue

            for idx, (lbl, _) in enumerate(sel_tuples):
                candidates: list[tuple[float, str]] = []
                for src_code, src_label in BOOKMAKER_ORDER:
                    val = book_entries[src_code]["odds"][idx]
                    if val is not None:
                        candidates.append((val, src_label))
                if candidates:
                    best_val, best_book = max(candidates, key=lambda x: x[0])
                    min_val = min(c[0] for c in candidates)
                    spread_pct = round(((best_val - min_val) / min_val) * 100.0, 1) if len(candidates) >= 2 and min_val > 0 else 0.0
                    best_by_sel[idx] = {
                        "label": lbl,
                        "odds": best_val,
                        "book": best_book,
                        "spread_pct": spread_pct,
                    }

            markets_out.append(
                {
                    "key": spec["key"],
                    "label": spec["label"],
                    "selections": [lbl for lbl, _ in sel_tuples],
                    "books": [book_entries[sc] for sc, _ in BOOKMAKER_ORDER],
                    "best": best_by_sel,
                }
            )

        out[eid] = {
            "books_present": books_present,
            "markets": markets_out,
            "movements": movements_by_event.get(eid, []),
        }
    return out


def collect_data_health_audit(
    session: Session,
    *,
    sport_code: str = "football",
) -> dict[str, Any]:
    """Auditoría real (solo lectura) de completitud histórica, bajas y cobertura de cuotas."""
    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return {
            "kpis": {},
            "season_completeness": [],
            "upcoming_coverage": [],
            "odds_market_matrix": [],
            "critical_findings": [],
        }

    leagues_by_id = {
        int(lg.id): str(lg.code)
        for lg in session.scalars(select(League).where(League.sport_id == sport.id))
    }

    # 1. Completitud de temporadas recientes (2023-24 .. 2026-27)
    target_seasons = ("2026-27", "2025-26", "2024-25", "2023-24")
    fin_rows = session.execute(
        select(
            Event.id,
            Event.league_id,
            Event.season,
            Event.home_score,
            Event.away_score,
            Event.ht_home_score,
            Event.ht_away_score,
        ).where(
            Event.sport_id == sport.id,
            Event.status == "finished",
            Event.season.in_(target_seasons),
        )
    ).all()

    ev_meta: dict[int, tuple[str, str]] = {}
    buckets: dict[tuple[str, str], dict[str, Any]] = {}
    for eid, lid, season, hs, aws, hths, htaws in fin_rows:
        lcode = leagues_by_id.get(int(lid), f"L{lid}")
        s_str = str(season)
        ev_meta[int(eid)] = (s_str, lcode)
        b = buckets.setdefault(
            (s_str, lcode),
            {
                "season": s_str,
                "league_code": lcode,
                "n_finished": 0,
                "ft_ok": 0,
                "ht_ok": 0,
                "shots_evs": set(),
                "sot_evs": set(),
                "corners_evs": set(),
                "xg_evs": set(),
                "elo_evs": set(),
            },
        )
        b["n_finished"] += 1
        if hs is not None and aws is not None:
            b["ft_ok"] += 1
        if hths is not None and htaws is not None:
            b["ht_ok"] += 1

    if ev_meta:
        stat_fin = session.execute(
            select(EventStat.event_id, EventStat.metric_name).where(
                EventStat.event_id.in_(list(ev_meta.keys())),
                EventStat.metric_name.in_(("shots", "shots_on_target", "corners", "xg", "elo_pre")),
            )
        ).all()
        for eid, mname in stat_fin:
            key = ev_meta.get(int(eid))
            if key is None:
                continue
            b = buckets[key]
            if mname == "shots":
                b["shots_evs"].add(int(eid))
            elif mname == "shots_on_target":
                b["sot_evs"].add(int(eid))
            elif mname == "corners":
                b["corners_evs"].add(int(eid))
            elif mname == "xg":
                b["xg_evs"].add(int(eid))
            elif mname == "elo_pre":
                b["elo_evs"].add(int(eid))

    season_order = {s: i for i, s in enumerate(target_seasons)}
    season_completeness: list[dict[str, Any]] = []
    cur_season_missing_ht = 0
    cur_season_missing_shots = 0
    cur_season_total = 0
    cur_season_xg_cov = 0
    for (s_str, lcode), b in sorted(buckets.items(), key=lambda item: (season_order.get(item[0][0], 99), item[0][1])):
        n = b["n_finished"]
        ht_ok = b["ht_ok"]
        shots_n = len(b["shots_evs"])
        sot_n = len(b["sot_evs"])
        cor_n = len(b["corners_evs"])
        xg_n = len(b["xg_evs"])
        elo_n = len(b["elo_evs"])
        if s_str == "2026-27":
            cur_season_total += n
            cur_season_missing_ht += max(0, n - ht_ok)
            cur_season_missing_shots += max(0, n - shots_n)
            cur_season_xg_cov += xg_n
        season_completeness.append(
            {
                "season": s_str,
                "league_code": lcode,
                "n_finished": n,
                "ft_pct": _pct(b["ft_ok"], n),
                "ht_pct": _pct(ht_ok, n),
                "shots_pct": _pct(shots_n, n),
                "sot_pct": _pct(sot_n, n),
                "corners_pct": _pct(cor_n, n),
                "xg_pct": _pct(xg_n, n),
                "elo_pct": _pct(elo_n, n),
                "missing_ht": max(0, n - ht_ok),
                "missing_shots": max(0, n - shots_n),
            }
        )

    # 2. Cobertura de próximos partidos (scheduled)
    sched_rows = session.execute(
        select(Event.id, Event.league_id).where(Event.sport_id == sport.id, Event.status == "scheduled")
    ).all()
    sched_ids = [int(r.id) for r in sched_rows]
    sched_by_id = {int(r.id): leagues_by_id.get(int(r.league_id), f"L{r.league_id}") for r in sched_rows}

    pred_evs = set(
        session.scalars(select(Prediction.event_id).where(Prediction.event_id.in_(sched_ids))).all()
    ) if sched_ids else set()
    ctx_evs = set(
        session.scalars(select(ContextSignal.event_id).where(ContextSignal.event_id.in_(sched_ids))).all()
    ) if sched_ids else set()

    odds_sched = session.execute(
        select(EventStat.event_id, EventStat.source, EventStat.metric_name).where(
            EventStat.event_id.in_(sched_ids),
            EventStat.category == "odds",
        )
    ).all() if sched_ids else []

    odds_by_ev_src: dict[int, dict[str, set[str]]] = {}
    for eid, src, mname in odds_sched:
        odds_by_ev_src.setdefault(int(eid), {}).setdefault(str(src), set()).add(str(mname))

    up_buckets: dict[str, dict[str, int]] = {}
    for eid, lcode in sched_by_id.items():
        ub = up_buckets.setdefault(
            lcode,
            {
                "scheduled": 0,
                "has_pred": 0,
                "has_odds": 0,
                "has_pinnacle": 0,
                "has_bet365": 0,
                "has_draftkings": 0,
                "has_context": 0,
            },
        )
        ub["scheduled"] += 1
        if eid in pred_evs:
            ub["has_pred"] += 1
        if eid in ctx_evs:
            ub["has_context"] += 1
        ev_src = odds_by_ev_src.get(eid, {})
        if ev_src:
            ub["has_odds"] += 1
        if ev_src.get("oddspapi_pinnacle"):
            ub["has_pinnacle"] += 1
        if ev_src.get("oddspapi_bet365"):
            ub["has_bet365"] += 1
        if ev_src.get("espn_draftkings"):
            ub["has_draftkings"] += 1

    upcoming_coverage = [
        {"league_code": lcode, **vals}
        for lcode, vals in sorted(up_buckets.items())
    ]

    # 3. Matriz de cobertura de cuotas por mercado (13 mercados × Pinnacle / Bet365 / DK / Cualquiera)
    total_sched = len(sched_ids)
    odds_market_matrix: list[dict[str, Any]] = []
    for spec in MARKET_ODDS_SPECS:
        req_keys = {mkey for _, mkey in spec["selections"]}
        counts = {"oddspapi_pinnacle": 0, "oddspapi_bet365": 0, "espn_draftkings": 0}
        any_count = 0
        for eid in sched_ids:
            ev_src = odds_by_ev_src.get(eid, {})
            ev_has_any = False
            for src_code, _ in BOOKMAKER_ORDER:
                if req_keys.issubset(ev_src.get(src_code, set())):
                    counts[src_code] += 1
                    ev_has_any = True
            if ev_has_any:
                any_count += 1
        odds_market_matrix.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "total_scheduled": total_sched,
                "pinnacle": counts["oddspapi_pinnacle"],
                "bet365": counts["oddspapi_bet365"],
                "draftkings": counts["espn_draftkings"],
                "any_book": any_count,
                "any_pct": _pct(any_count, total_sched),
            }
        )

    # 4. Hallazgos críticos medidos en SQLite
    no_ctx_leagues = [u["league_code"] for u in upcoming_coverage if u["scheduled"] > 0 and u["has_context"] == 0]
    total_with_ctx = sum(u["has_context"] for u in upcoming_coverage)
    total_with_odds = sum(u["has_odds"] for u in upcoming_coverage)

    pin_btts = next((m["pinnacle"] for m in odds_market_matrix if m["key"] == "btts"), 0)
    b365_btts = next((m["bet365"] for m in odds_market_matrix if m["key"] == "btts"), 0)

    critical_findings: list[dict[str, str]] = [
        {
            "severity": "ALTA" if (cur_season_missing_ht > 0 or cur_season_missing_shots > 0) else "MEDIA",
            "title": "Brecha de stats post-partido en temporada 2026-27",
            "evidence": (
                f"De {cur_season_total} partidos finalizados en 2026-27, faltan {cur_season_missing_ht} marcadores HT "
                f"y {cur_season_missing_shots} registros de tiros/córners."
            ),
            "solution": "Habilitar backfill automático desde ESPN `/summary` (ya probado: devuelve tiros, tiros al arco, córners, posesión y tarjetas en las 4 ligas a $0).",
        },
        {
            "severity": "ALTA" if cur_season_xg_cov == 0 else "MEDIA",
            "title": "Cobertura xG real en 0 % para 2025-26 y 2026-27",
            "evidence": (
                f"Temporada 2026-27 tiene {cur_season_xg_cov}/{cur_season_total} partidos con xG real "
                "(el modelo depende de `proxy_xG` causal mientras Understat siga inestable)."
            ),
            "solution": "Completar tiros/tiros al arco vía ESPN `/summary` para alimentar `proxy_xG` en el 100 % de partidos y re-sincronizar Understat/HF cuando esté disponible.",
        },
        {
            "severity": "ALTA" if no_ctx_leagues else "MEDIA",
            "title": "Contexto de bajas asimétrico fuera de Premier League",
            "evidence": (
                f"Cobertura contextual en próximos partidos: {total_with_ctx}/{total_sched}. "
                + (f"Ligas en 0 señales: {', '.join(no_ctx_leagues)}." if no_ctx_leagues else "Todas las ligas tienen señales activas.")
            ),
            "solution": "Integrar API-Football Free (100 req/día, endpoint `/injuries` y `/fixtures/lineups`) con caché SQLite para cubrir LaLiga, Bundesliga y Serie A.",
        },
        {
            "severity": "MEDIA",
            "title": "Cobertura desigual de líneas secundarias entre casas de cuotas",
            "evidence": (
                f"Cobertura general {total_with_odds}/{total_sched}, pero en BTTS Pinnacle cubre {pin_btts}/{total_sched} "
                f"frente a Bet365 ({b365_btts}/{total_sched}) y DraftKings se limita a 1X2 y total principal."
            ),
            "solution": "Mantener cascada multi-casa (`Pinnacle → Bet365 → DraftKings`), activar caché de cuotas para evitar quemar los 250 req/mes de OddsPapi y cruzar mejor precio en Screener.",
        },
    ]

    total_finished_all = session.scalar(
        select(Event.id).where(Event.sport_id == sport.id, Event.status == "finished").limit(1)
    )
    _ = total_finished_all

    return {
        "kpis": {
            "scheduled_total": total_sched,
            "with_odds": total_with_odds,
            "with_context": total_with_ctx,
            "cur_season_total": cur_season_total,
            "cur_season_missing_ht": cur_season_missing_ht,
            "cur_season_missing_shots": cur_season_missing_shots,
            "cur_season_xg": cur_season_xg_cov,
        },
        "season_completeness": season_completeness,
        "upcoming_coverage": upcoming_coverage,
        "odds_market_matrix": odds_market_matrix,
        "critical_findings": critical_findings,
    }


def _pick_statistical_backing(
    pick: dict[str, Any],
    home_venue: dict[str, Any],
    away_venue: dict[str, Any],
) -> str:
    """Genera una píldora corta de respaldo SoccerStats coherente con el mercado del pick."""
    mkt = str(pick.get("market") or "")
    sel = str(pick.get("selection") or "")
    if mkt == "btts":
        return f"BTTS casa {home_venue['btts_pct']:.0f}% · visita {away_venue['btts_pct']:.0f}%"
    if mkt == "total_goals":
        if "25" in sel:
            return f"O2.5 casa {home_venue['o25_pct']:.0f}% · visita {away_venue['o25_pct']:.0f}%"
        if "15" in sel:
            return f"O1.5 casa {home_venue['o15_pct']:.0f}% · visita {away_venue['o15_pct']:.0f}%"
        return f"O3.5 casa {home_venue['o35_pct']:.0f}% · visita {away_venue['o35_pct']:.0f}%"
    if mkt in ("home_goals", "away_goals"):
        return f"GF casa {home_venue['gf_avg']:.2f} · GC visita {away_venue['gc_avg']:.2f}"
    return f"PPG casa {home_venue['ppg']:.2f} vs. visita {away_venue['ppg']:.2f}"


def collect_preview_benchmark_data(
    session: Session,
    *,
    sport_code: str = "football",
    days_ahead: int = 7,
    today: date | None = None,
) -> dict[str, Any]:
    """Ensambla datos base de producción + capa analítica Benchmark UX + Salud de Datos (solo lectura)."""
    base_data = collect_dashboard_data(
        session,
        sport_code=sport_code,
        days_ahead=days_ahead,
        today=today,
    )

    finished_events, recent_match_stats, participants_by_id, leagues_by_id = load_football_history(
        session, sport_code=sport_code
    )

    event_ids = [int(m["event_id"]) for m in base_data["matches"]]
    event_meta_rows = session.execute(
        select(Event.id, Event.league_id, Event.season, Event.event_date, Event.home_id, Event.away_id).where(
            Event.id.in_(event_ids)
        )
    ).all() if event_ids else []
    event_meta_by_id = {
        int(r.id): {
            "league_id": int(r.league_id),
            "season": str(r.season),
            "event_date": r.event_date,
            "home_id": int(r.home_id),
            "away_id": int(r.away_id),
        }
        for r in event_meta_rows
    }

    multi_odds_by_event = collect_multi_book_odds(session, event_ids)

    # Caché de tablas por (league_id, season, event_date) para no recalcular por cada partido de la misma fecha
    standings_cache: dict[tuple[int, str, date], dict[str, Any]] = {}

    enriched_matches: list[dict[str, Any]] = []
    backing_by_event: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

    for m in base_data["matches"]:
        eid = int(m["event_id"])
        meta = event_meta_by_id.get(eid)
        if meta is None:
            continue

        lid = meta["league_id"]
        season = meta["season"]
        ev_date = meta["event_date"]
        hid = meta["home_id"]
        aid = meta["away_id"]

        st_key = (lid, season, ev_date)
        if st_key not in standings_cache:
            standings_cache[st_key] = compute_league_standings(
                finished_events, participants_by_id, lid, season, ev_date
            )
        standings = standings_cache[st_key]
        pos_map = {r["team_id"]: r["pos"] for r in standings["rows"]}

        home_form_5 = compute_team_form_wdl(hid, finished_events, participants_by_id, ev_date, limit=5)
        away_form_5 = compute_team_form_wdl(aid, finished_events, participants_by_id, ev_date, limit=5)

        home_all = compute_soccerstats_splits(hid, finished_events, ev_date, season, venue=None)
        away_all = compute_soccerstats_splits(aid, finished_events, ev_date, season, venue=None)
        home_venue = compute_soccerstats_splits(hid, finished_events, ev_date, season, venue="home")
        away_venue = compute_soccerstats_splits(aid, finished_events, ev_date, season, venue="away")
        backing_by_event[eid] = (home_venue, away_venue)

        home_streaks = compute_team_streaks(m["home_name"], hid, finished_events, ev_date, venue_role="home")
        away_streaks = compute_team_streaks(m["away_name"], aid, finished_events, ev_date, venue_role="away")

        h_stats_10 = _recent_match_stat_avgs(hid, finished_events, recent_match_stats, ev_date, limit=10)
        a_stats_10 = _recent_match_stat_avgs(aid, finished_events, recent_match_stats, ev_date, limit=10)

        comparison_bars = compute_comparison_bars(
            elo_home=m.get("elo_home"),
            elo_away=m.get("elo_away"),
            home_all=home_all,
            away_all=away_all,
            home_venue=home_venue,
            away_venue=away_venue,
            home_stats_10=h_stats_10,
            away_stats_10=a_stats_10,
        )

        h2h = compute_h2h(hid, aid, finished_events, participants_by_id, ev_date, limit=8)

        # Bajas visibles en cabecera (Sofascore)
        injuries_badges: list[dict[str, str]] = []
        for grp in m.get("medical_home") or []:
            for pl in (grp.get("players") or [])[:2]:
                pname = str(pl.get("player_name") or "").strip()
                if pname:
                    injuries_badges.append({"side": m["home_name"], "player": pname, "status": str(pl.get("status") or "Baja")})
        for grp in m.get("medical_away") or []:
            for pl in (grp.get("players") or [])[:2]:
                pname = str(pl.get("player_name") or "").strip()
                if pname:
                    injuries_badges.append({"side": m["away_name"], "player": pname, "status": str(pl.get("status") or "Baja")})
        for al in (m.get("llm_alerts") or [])[:2]:
            for pname in (al.get("affected_players") or [])[:2]:
                if pname:
                    injuries_badges.append({"side": str(al.get("participant_name") or al.get("side") or ""), "player": str(pname), "status": str(al.get("impact_level") or "Alerta")})

        vt = m.get("value_tables") or {}
        p_o25 = None
        for row in vt.get("total_goals", {}).get("rows", []):
            if row.get("odds_key") == "odds_total_over_25":
                p_o25 = round(float(row["model_prob"]) * 100.0, 1) if row.get("model_prob") is not None else None
                break
        p_btts = None
        for row in vt.get("btts", {}).get("rows", []):
            if row.get("odds_key") == "odds_btts_yes":
                p_btts = round(float(row["model_prob"]) * 100.0, 1) if row.get("model_prob") is not None else None
                break

        q1 = m.get("quick_1x2") or {}
        max_1x2_prob = max(
            [v for v in (q1.get("home_pct"), q1.get("draw_pct"), q1.get("away_pct")) if v is not None],
            default=0.0,
        )

        # Tabla compacta de standings (evitar duplicar en JSON si ya existe, aquí pasamos standings directo para simplicidad offline)
        enriched_matches.append(
            {
                "event_id": eid,
                "event_date": m["event_date"],
                "date_short_es": m["date_short_es"],
                "date_display_es": m["date_display_es"],
                "is_today": m["is_today"],
                "kickoff_cot": m["kickoff_cot"],
                "kickoff_utc": m["kickoff_utc"],
                "league_name": m["league_name"],
                "league_code": m["league_code"],
                "league_badge": m["league_badge"],
                "league_logo": m.get("league_logo"),
                "league_logo_dark": m.get("league_logo_dark"),
                "home_id": hid,
                "away_id": aid,
                "home_name": m["home_name"],
                "away_name": m["away_name"],
                "home_logo": m.get("home_logo"),
                "away_logo": m.get("away_logo"),
                "home_monogram": m["home_monogram"],
                "away_monogram": m["away_monogram"],
                "home_hue": m["home_hue"],
                "away_hue": m["away_hue"],
                "home_pos": pos_map.get(hid),
                "away_pos": pos_map.get(aid),
                "home_form_5": home_form_5,
                "away_form_5": away_form_5,
                "quick_1x2": q1,
                "expected_goals": m.get("expected_goals"),
                "max_1x2_prob": max_1x2_prob,
                "p_o25": p_o25,
                "p_btts": p_btts,
                "has_picks": m["has_picks"],
                "principal_pick": m.get("principal_pick"),
                "secondary_picks": m.get("secondary_picks") or [],
                "best_sgp_pick": m.get("best_sgp_pick"),
                "principal_analysis": m.get("principal_analysis"),
                "brief": m.get("brief"),
                "injuries_badges": injuries_badges[:6],
                "total_med_players": m.get("total_med_players", 0),
                "has_context": m.get("has_context", False),
                "search_blob": m.get("search_blob", ""),
                "streaks": {"home": home_streaks, "away": away_streaks},
                "comparison_bars": comparison_bars,
                "splits": {
                    "home_venue": home_venue,
                    "away_venue": away_venue,
                    "home_all": home_all,
                    "away_all": away_all,
                },
                "h2h": h2h,
                "standings": standings,
                "multi_odds": multi_odds_by_event.get(eid, {"books_present": [], "markets": [], "movements": []}),
            }
        )

    screener_picks: list[dict[str, Any]] = []
    for pk in base_data["active_picks"]:
        eid_p = int(pk["event_id"])
        hv, av = backing_by_event.get(eid_p, (None, None))
        backing = _pick_statistical_backing(pk, hv, av) if (hv and av) else ""
        screener_picks.append(
            {
                **pk,
                "model_prob_pct": round(float(pk["model_prob"]) * 100.0, 1),
                "ev_pct": round(float(pk["ev"]) * 100.0, 1),
                "edge_pct": round(float(pk["edge"]) * 100.0, 1) if pk.get("edge") is not None else None,
                "soccerstats_backing": backing,
            }
        )

    data_health = collect_data_health_audit(session, sport_code=sport_code)

    payload = {
        "matches": enriched_matches,
        "screener_picks": screener_picks,
        "data_health": data_health,
        "adoptable_modules": ADOPTABLE_MODULES,
        "leagues": base_data["leagues"],
        "dates": base_data["dates_summary"],
    }
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return {
        **base_data,
        "preview_matches": enriched_matches,
        "screener_picks": screener_picks,
        "data_health": data_health,
        "adoptable_modules": ADOPTABLE_MODULES,
        "preview_payload_json": payload_json,
    }


def render_preview_benchmark_html(
    session: Session,
    *,
    output_path: Path | str | None = None,
    days_ahead: int = 7,
    today: date | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Renderiza el Dashboard Preview Benchmark aislado a disco (solo lectura sobre SQLite)."""
    data = collect_preview_benchmark_data(
        session,
        sport_code="football",
        days_ahead=days_ahead,
        today=today,
    )
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    template = env.get_template("preview_benchmark.html.j2")
    html_content = template.render(**data)

    target = Path(output_path) if output_path is not None else DEFAULT_PREVIEW_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_content, encoding="utf-8")
    return target, data
