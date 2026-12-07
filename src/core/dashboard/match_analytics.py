"""Analítica pre-partido causal (solo lectura sobre SQLite) para el Dashboard de Fútbol.

Garantías:
- Zero Data Leakage: todo cálculo filtra estrictamente `event_date < before_date`.
- Agnóstico al deporte en la capa `src/core/` (0 imports de `src/sports/`).
- Sin menciones externas ni textos entre paréntesis en etiquetas de visualización.
"""

from __future__ import annotations

import re
import zlib
from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.db.models import Event, EventStat, League, Participant, Sport

_IGNORE_MONOGRAM_TOKENS = {
    "fc", "cf", "ac", "as", "ss", "sc", "sv", "rb", "vfb", "vfl", "tsg",
    "rcd", "cd", "ud", "sd", "de", "la", "el", "the", "1.", "fsv",
}
_ALLOWED_LOGO_PREFIXES = (
    "https://a.espncdn.com/",
    "https://a1.espncdn.com/",
    "https://s.espncdn.com/",
)

# Iniciales cortas de competición (solo datos presentes en la BD)
_COMP_INITIALS: dict[str, str] = {
    "ENG-Premier League": "PL",
    "ESP-La Liga": "LL",
    "GER-Bundesliga": "BL",
    "ITA-Serie A": "SA",
    "FRA-Ligue 1": "L1",
    "UCL": "UCL",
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


def _team_monogram(name: str) -> str:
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
    return int(zlib.crc32((name or "").encode("utf-8")) % 360)


def _league_initials(code: str, name: str, country: str = "") -> str:
    if code in _COMP_INITIALS:
        return _COMP_INITIALS[code]
    cleaned = re.sub(r"[^A-Za-z\s]", " ", name or "").strip()
    words = [w for w in cleaned.split() if w]
    if len(words) >= 2:
        return "".join(w[0] for w in words[:3]).upper()
    if code and "-" in code:
        return code.split("-", 1)[0][:3].upper()
    return (country or name or "LIG")[:3].upper()


def _pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 1) if den > 0 else 0.0


def _avg(total: float, den: int) -> float:
    return round(total / den, 2) if den > 0 else 0.0


def load_football_history(
    session: Session,
    *,
    sport_code: str = "football",
) -> tuple[
    list[dict[str, Any]],
    dict[int, dict[str, dict[str, float]]],
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
]:
    """Carga eventos finalizados, stats recientes, participantes y ligas (solo lectura)."""
    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return [], {}, {}, {}

    leagues_by_id: dict[int, dict[str, Any]] = {}
    for lg in session.scalars(select(League).where(League.sport_id == sport.id)):
        code_s = str(lg.code)
        name_s = str(lg.name)
        country_s = str(lg.country or "")
        leagues_by_id[int(lg.id)] = {
            "id": int(lg.id),
            "code": code_s,
            "name": name_s,
            "country": country_s,
            "initials": _league_initials(code_s, name_s, country_s),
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


def _team_perspective(
    ev: dict[str, Any],
    team_id: int,
) -> tuple[bool, int, int, int, int | None, int | None]:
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
    leagues_by_id: dict[int, dict[str, Any]] | None = None,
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
            h_info = participants_by_id.get(ev["home_id"], {})
            a_info = participants_by_id.get(ev["away_id"], {})
            h_name = h_info.get("name", str(ev["home_id"]))
            a_name = a_info.get("name", str(ev["away_id"]))
            h_mono = h_info.get("monogram") or _team_monogram(h_name)
            a_mono = a_info.get("monogram") or _team_monogram(a_name)
            lg_info = (leagues_by_id or {}).get(ev.get("league_id", -1), {})
            comp_code = lg_info.get("initials") or ""

            items.append(
                {
                    "date": ev["event_date"].isoformat(),
                    "season": ev["season"],
                    "comp_code": comp_code,
                    "home_name": h_name,
                    "away_name": a_name,
                    "home_monogram": h_mono,
                    "away_monogram": a_mono,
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
    """Splits de rendimiento (PPG, O/U, BTTS, portería a cero, sin marcar y mitades)."""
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
        sample_label = f"Temp. {season} · {len(used)}p"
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
    """Detecta rachas recientes causales sobre últimos 10 partidos y últimos 6 en sede."""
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


def recent_match_stat_avgs(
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
    """Barras espejo comparativas pre-partido con etiquetas limpias (sin paréntesis)."""

    def _bar(
        label: str,
        hv: float | None,
        av: float | None,
        *,
        fmt: str = ".2f",
        lower_is_better: bool = False,
    ) -> dict[str, Any]:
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
        _bar("Tiros / p", home_stats_10.get("shots"), away_stats_10.get("shots")),
        _bar("Tiros al Arco / p", home_stats_10.get("shots_on_target"), away_stats_10.get("shots_on_target")),
        _bar("Córners / p", home_stats_10.get("corners"), away_stats_10.get("corners")),
    ]
