"""Ingesta histórica, sincronización diaria cloud-safe (ESPN) y Elo NBA -> SQLite.

Diseñado bajo presupuesto $0 y 100 % compatible con GitHub Actions:
- Histórico (2015-16 .. 2026-27): CSV oficiales de SportsDataverse (`espn_nba_team_boxscores`),
  sin depender de `stats.nba.com` (que bloquea IPs cloud).
- Diario: ESPN Public NBA API (`scoreboard` + `summary` para box scores finales y
  próximos partidos), filtrando estrictamente pretemporada y exhibiciones/All-Star.
- Ratings: Elo NBA cronológico pre-partido con ajuste por margen de victoria y
  regresión entre temporadas (cero fuga temporal).
"""

from __future__ import annotations

import logging
import math
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.core.config import get_sports_config
from src.core.db.models import Event, EventStat, League, Participant, Player, PlayerAppearance, Sport
from src.core.db.repository import (
    bulk_upsert_event_stats,
    bulk_upsert_player_appearances,
    bulk_upsert_players,
    seed_catalog_from_config,
)
from src.sports.nba.player_impact import (
    compute_box_off_def_raw,
    extract_espn_athlete_id,
    normalize_player_name,
)
from src.sports.nba.team_mapping import canonical_nba_team_name, seed_nba_teams

logger = logging.getLogger(__name__)

USER_AGENT = "SportsAILab/1.0 (+academic-zero-budget)"
ET_TZ = ZoneInfo("America/New_York")

SPORTSDATAVERSE_TEAM_BOX_URL = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
    "espn_nba_team_boxscores/team_box_{year}.csv"
)
SPORTSDATAVERSE_PLAYER_BOX_URL = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
    "espn_nba_player_boxscores/player_box_{year}.csv"
)
ESPN_NBA_SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
)
ESPN_NBA_SUMMARY_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
)

_OFFICIAL_SEASON_TYPES = {2, 3}  # 2 = Regular Season, 3 = Playoffs / Play-In


def _safe_float(val: Any) -> float | None:
    """Convierte a float finito o devuelve None si es NaN/Inf/inválido."""
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    if f is None:
        return None
    return int(round(f))


def _season_label(end_year: int) -> str:
    """Convierte el año final de temporada NBA (ej. 2027) a '2026-27'."""
    return f"{end_year - 1}-{str(end_year)[-2:]}"


def _parse_utc_dt(raw: Any) -> datetime | None:
    """Convierte timestamp ISO de ESPN/SportsDataverse a datetime UTC aware."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _et_date_from_utc(dt: datetime | None, fallback: date) -> date:
    if dt is None:
        return fallback
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return aware.astimezone(ET_TZ).date()


def _parse_made_attempted(val: Any) -> tuple[float | None, float | None]:
    """Parsea formatos ESPN tipo '45-84' a (made, attempted)."""
    if val is None:
        return None, None
    s = str(val).strip()
    if "-" not in s:
        return None, None
    left, right = s.split("-", 1)
    return _safe_float(left), _safe_float(right)


def compute_derived_box_metrics(
    team_box: dict[str, float | None],
    opp_box: dict[str, float | None],
    team_pts: float | None,
    opp_pts: float | None,
) -> dict[str, float]:
    """Calcula posesiones (fórmula Dean Oliver), ORtg, DRtg y Four Factors."""
    out: dict[str, float] = {}
    fgm = _safe_float(team_box.get("fgm"))
    fga = _safe_float(team_box.get("fga"))
    fg3m = _safe_float(team_box.get("fg3m"))
    fg3a = _safe_float(team_box.get("fg3a"))
    fta = _safe_float(team_box.get("fta"))
    oreb = _safe_float(team_box.get("oreb"))
    tov = _safe_float(team_box.get("tov"))

    opp_fga = _safe_float(opp_box.get("fga"))
    opp_fta = _safe_float(opp_box.get("fta"))
    opp_oreb = _safe_float(opp_box.get("oreb"))
    opp_dreb = _safe_float(opp_box.get("dreb"))
    opp_tov = _safe_float(opp_box.get("tov"))

    possessions: float | None = None
    if None not in (fga, fta, oreb, tov, opp_fga, opp_fta, opp_oreb, opp_tov):
        poss_team = fga + 0.44 * fta - oreb + tov  # type: ignore[operator]
        poss_opp = opp_fga + 0.44 * opp_fta - opp_oreb + opp_tov  # type: ignore[operator]
        avg_poss = 0.5 * (poss_team + poss_opp)
        if avg_poss > 0:
            possessions = round(avg_poss, 2)
            out["possessions"] = possessions
            t_pts = _safe_float(team_pts)
            o_pts = _safe_float(opp_pts)
            if t_pts is not None:
                out["ortg"] = round(100.0 * t_pts / avg_poss, 3)
            if o_pts is not None:
                out["drtg"] = round(100.0 * o_pts / avg_poss, 3)

    if fga is not None and fga > 0:
        if fgm is not None and fg3m is not None:
            out["efg_pct"] = round((fgm + 0.5 * fg3m) / fga, 4)
        if fta is not None:
            out["ftr"] = round(fta / fga, 4)
        if fg3a is not None:
            out["fg3_rate"] = round(fg3a / fga, 4)

    if None not in (fga, fta, tov):
        tov_denom = fga + 0.44 * fta + tov  # type: ignore[operator]
        if tov_denom > 0:
            out["tov_pct"] = round(tov / tov_denom, 4)  # type: ignore[operator]

    if oreb is not None and opp_dreb is not None:
        reb_denom = oreb + opp_dreb
        if reb_denom > 0:
            out["oreb_pct"] = round(oreb / reb_denom, 4)

    return out


def _get_nba_context(session: Session) -> tuple[Sport, League, dict[str, Participant]]:
    seed_catalog_from_config(session)
    sport = session.scalar(select(Sport).where(Sport.code == "nba"))
    if sport is None:
        raise RuntimeError("No existe el deporte 'nba' en catálogo.")
    league = session.scalar(
        select(League).where(League.sport_id == sport.id, League.code == "USA-NBA")
    )
    if league is None:
        raise RuntimeError("No existe la liga 'USA-NBA' en catálogo.")
    teams = seed_nba_teams(session, sport.id)
    return sport, league, teams


# Métricas NBA estrictamente necesarias para features.py y auditoría box score (evita inflar SQLite EAV)
_NBA_STORED_TEAM_METRICS: frozenset[str] = frozenset(
    {
        "ast",
        "drtg",
        "efg_pct",
        "fg3_rate",
        "fg3a",
        "fg3m",
        "fga",
        "fgm",
        "ftr",
        "oreb_pct",
        "ortg",
        "paint_pts",
        "possessions",
        "tov_pct",
    }
)


def _build_box_stat_rows(
    event_id: int,
    home_id: int,
    away_id: int,
    home_pts: int,
    away_pts: int,
    home_box: dict[str, float | None],
    away_box: dict[str, float | None],
    *,
    is_playoffs: bool = False,
    went_overtime: bool | None = None,
    source: str = "espn_nba",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    home_derived = compute_derived_box_metrics(home_box, away_box, home_pts, away_pts)
    away_derived = compute_derived_box_metrics(away_box, home_box, away_pts, home_pts)

    for side_label, pid, raw_box, derived in (
        ("home", home_id, home_box, home_derived),
        ("away", away_id, away_box, away_derived),
    ):
        merged = {**raw_box, **derived}
        for m_name, m_val in merged.items():
            if m_name not in _NBA_STORED_TEAM_METRICS:
                continue
            f_val = _safe_float(m_val)
            if f_val is None:
                continue
            rows.append(
                {
                    "event_id": event_id,
                    "participant_id": pid,
                    "side": side_label,
                    "category": "match_stat",
                    "metric_name": m_name,
                    "metric_value": f_val,
                    "source": source,
                }
            )

    match_metrics: dict[str, float] = {
        "is_playoffs": 1.0 if is_playoffs else 0.0,
    }
    if went_overtime is not None:
        match_metrics["went_overtime"] = 1.0 if went_overtime else 0.0

    for m_name, m_val in match_metrics.items():
        rows.append(
            {
                "event_id": event_id,
                "participant_id": None,
                "side": "match",
                "category": "match_stat",
                "metric_name": m_name,
                "metric_value": m_val,
                "source": source,
            }
        )
    return rows


def _extract_sdv_box(row: dict[str, Any]) -> dict[str, float | None]:
    tov_total = _safe_float(row.get("total_turnovers"))
    tov_raw = _safe_float(row.get("turnovers"))
    return {
        "fgm": _safe_float(row.get("field_goals_made")),
        "fga": _safe_float(row.get("field_goals_attempted")),
        "fg3m": _safe_float(row.get("three_point_field_goals_made")),
        "fg3a": _safe_float(row.get("three_point_field_goals_attempted")),
        "ftm": _safe_float(row.get("free_throws_made")),
        "fta": _safe_float(row.get("free_throws_attempted")),
        "oreb": _safe_float(row.get("offensive_rebounds")),
        "dreb": _safe_float(row.get("defensive_rebounds")),
        "reb": _safe_float(row.get("total_rebounds")),
        "ast": _safe_float(row.get("assists")),
        "stl": _safe_float(row.get("steals")),
        "blk": _safe_float(row.get("blocks")),
        "tov": tov_total if tov_total is not None else tov_raw,
        "pf": _safe_float(row.get("fouls")),
        "fast_break_pts": _safe_float(row.get("fast_break_points")),
        "paint_pts": _safe_float(row.get("points_in_paint")),
        "tov_pts": _safe_float(row.get("turnover_points")),
    }


def _default_csv_loader(year: int) -> pd.DataFrame | None:
    url = SPORTSDATAVERSE_TEAM_BOX_URL.format(year=year)
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=45)
    except requests.RequestException as exc:
        logger.warning("Error de red descargando SportsDataverse NBA %d: %s", year, exc)
        return None
    if resp.status_code == 404:
        logger.warning("Dataset NBA %d aún no publicado en SportsDataverse (404).", year)
        return None
    if resp.status_code != 200:
        logger.warning("HTTP %s descargando NBA %d desde SportsDataverse.", resp.status_code, year)
        return None
    from io import StringIO

    return pd.read_csv(StringIO(resp.text))


def ingest_nba_historical_sportsdataverse(
    session: Session,
    *,
    start_year: int = 2016,
    end_year: int = 2027,
    csv_loader: Callable[[int], pd.DataFrame | None] | None = None,
) -> dict[str, Any]:
    """Carga histórica de temporadas NBA desde SportsDataverse (`team_box_{year}.csv`)."""
    sport, league, teams_by_name = _get_nba_context(session)
    loader = csv_loader or _default_csv_loader

    existing_events = list(
        session.scalars(select(Event).where(Event.league_id == league.id))
    )
    events_by_key: dict[tuple[date, int, int], Event] = {
        (ev.event_date, ev.home_id, ev.away_id): ev for ev in existing_events
    }
    events_by_espn_id: dict[str, Event] = {}
    for ev in existing_events:
        eid = str((ev.external_ids_json or {}).get("espn_id") or "").strip()
        if eid:
            events_by_espn_id[eid] = ev

    seasons_loaded = 0
    events_inserted = 0
    events_updated = 0
    stats_written = 0
    skipped_games = 0

    for year in range(start_year, end_year + 1):
        df = loader(year)
        if df is None or df.empty:
            continue
        if "season_type" in df.columns:
            df = df[df["season_type"].isin(_OFFICIAL_SEASON_TYPES)]
        if df.empty:
            continue

        seasons_loaded += 1
        season_str = _season_label(year)
        grouped: dict[str, dict[str, dict[str, Any]]] = {}
        for row in df.to_dict(orient="records"):
            gid = str(row.get("game_id") or "").strip()
            ha = str(row.get("team_home_away") or "").strip().lower()
            if not gid or ha not in {"home", "away"}:
                continue
            grouped.setdefault(gid, {})[ha] = row

        pending_pairs: list[tuple[Event, dict[str, Any], dict[str, Any], int, int, bool]] = []

        for gid, sides in grouped.items():
            home_row = sides.get("home")
            away_row = sides.get("away")
            if not home_row or not away_row:
                skipped_games += 1
                continue

            h_canon = canonical_nba_team_name(home_row.get("team_display_name"))
            a_canon = canonical_nba_team_name(away_row.get("team_display_name"))
            if h_canon is None or a_canon is None or h_canon == a_canon:
                skipped_games += 1
                continue

            h_part = teams_by_name[h_canon]
            a_part = teams_by_name[a_canon]
            h_score = _safe_int(home_row.get("team_score"))
            a_score = _safe_int(away_row.get("team_score"))
            if h_score is None or a_score is None:
                skipped_games += 1
                continue

            dt_utc = _parse_utc_dt(home_row.get("game_date_time"))
            raw_date = str(home_row.get("game_date") or "")[:10]
            try:
                ev_date = date.fromisoformat(raw_date)
            except ValueError:
                if dt_utc is None:
                    skipped_games += 1
                    continue
                ev_date = _et_date_from_utc(dt_utc, dt_utc.date())

            stype = _safe_int(home_row.get("season_type")) or 2
            ext_payload = {"espn_id": gid, "season_type": stype}

            ev = events_by_espn_id.get(gid) or events_by_key.get((ev_date, h_part.id, a_part.id))
            if ev is None:
                ev = Event(
                    sport_id=sport.id,
                    league_id=league.id,
                    season=season_str,
                    event_date=ev_date,
                    event_datetime_utc=dt_utc,
                    home_id=h_part.id,
                    away_id=a_part.id,
                    status="finished",
                    home_score=h_score,
                    away_score=a_score,
                    external_ids_json=ext_payload,
                )
                session.add(ev)
                events_by_key[(ev_date, h_part.id, a_part.id)] = ev
                events_by_espn_id[gid] = ev
                events_inserted += 1
            else:
                ev.season = season_str
                ev.status = "finished"
                ev.home_score = h_score
                ev.away_score = a_score
                if dt_utc is not None:
                    ev.event_datetime_utc = dt_utc
                ext = dict(ev.external_ids_json or {})
                ext.update(ext_payload)
                ev.external_ids_json = ext
                events_updated += 1

            pending_pairs.append(
                (ev, home_row, away_row, h_score, a_score, stype == 3)
            )

        session.flush()

        stat_rows: list[dict[str, Any]] = []
        for ev, home_row, away_row, h_score, a_score, is_po in pending_pairs:
            h_box = _extract_sdv_box(home_row)
            a_box = _extract_sdv_box(away_row)
            stat_rows.extend(
                _build_box_stat_rows(
                    ev.id,
                    ev.home_id,
                    ev.away_id,
                    h_score,
                    a_score,
                    h_box,
                    a_box,
                    is_playoffs=is_po,
                    source="espn_nba",
                )
            )

        stats_written += bulk_upsert_event_stats(session, stat_rows)
        session.commit()

    return {
        "source": "sportsdataverse_espn_nba",
        "seasons_loaded": seasons_loaded,
        "events_inserted": events_inserted,
        "events_updated": events_updated,
        "stats_written": stats_written,
        "skipped_games": skipped_games,
    }


_SDV_PLAYER_USECOLS: frozenset[str] = frozenset(
    {
        "game_id",
        "season_type",
        "athlete_id",
        "athlete_display_name",
        "athlete_position_abbreviation",
        "team_display_name",
        "home_away",
        "minutes",
        "starter",
        "points",
        "field_goals_made",
        "field_goals_attempted",
        "free_throws_made",
        "free_throws_attempted",
        "offensive_rebounds",
        "defensive_rebounds",
        "assists",
        "steals",
        "blocks",
        "turnovers",
        "fouls",
        "plus_minus",
    }
)


def _default_player_csv_loader(year: int) -> pd.DataFrame | None:
    url = SPORTSDATAVERSE_PLAYER_BOX_URL.format(year=year)
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    except requests.RequestException as exc:
        logger.warning("Error de red descargando SportsDataverse NBA players %d: %s", year, exc)
        return None
    if resp.status_code == 404:
        logger.warning("Dataset NBA players %d aún no publicado en SportsDataverse (404).", year)
        return None
    if resp.status_code != 200:
        logger.warning("HTTP %s descargando NBA players %d desde SportsDataverse.", resp.status_code, year)
        return None
    from io import StringIO

    return pd.read_csv(StringIO(resp.text), usecols=lambda c: c in _SDV_PLAYER_USECOLS, low_memory=False)


def _parse_minutes_float(raw: Any) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "--"}:
        return None
    if ":" in s:
        parts = s.split(":", 1)
        m = _safe_float(parts[0])
        sec = _safe_float(parts[1])
        if m is None:
            return None
        return m + (sec or 0.0) / 60.0
    return _safe_float(s)


def _extract_espn_summary_players(
    summ: dict[str, Any],
    *,
    event_id: int,
    home_id: int,
    away_id: int,
    home_name: str,
    away_name: str,
    sport_id: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extrae jugadores y apariciones activas (`minutes > 0`) desde ESPN `/summary` (0 req extra)."""
    p_blocks = (summ.get("boxscore") or {}).get("players") or []
    if not p_blocks:
        return [], []

    players_out: list[dict[str, Any]] = []
    apps_out: list[dict[str, Any]] = []

    for blk in p_blocks:
        t_canon = canonical_nba_team_name((blk.get("team") or {}).get("displayName"))
        if t_canon == home_name:
            side, pid = "home", home_id
        elif t_canon == away_name:
            side, pid = "away", away_id
        else:
            continue

        stats_groups = blk.get("statistics") or []
        if not stats_groups:
            continue
        st0 = stats_groups[0]
        raw_keys = st0.get("keys") or st0.get("names") or []
        k_idx = {str(k).strip().lower(): idx for idx, k in enumerate(raw_keys)}

        def _get_stat(vals: list[Any], *aliases: str) -> Any:
            for al in aliases:
                i = k_idx.get(al)
                if i is not None and i < len(vals):
                    return vals[i]
            return None

        for a_row in st0.get("athletes") or []:
            if a_row.get("didNotPlay"):
                continue
            vals = a_row.get("stats") or []
            if not vals:
                continue
            mins = _parse_minutes_float(_get_stat(vals, "minutes", "min"))
            if mins is None or mins <= 0.0:
                continue

            ath = a_row.get("athlete") or {}
            ext_id = extract_espn_athlete_id(ath)
            full_name = str(ath.get("displayName") or ath.get("shortName") or "").strip()[:120]
            if not ext_id or not full_name:
                continue
            pos = str((ath.get("position") or {}).get("abbreviation") or "").strip()[:12] or None

            pts = _safe_float(_get_stat(vals, "points", "pts")) or 0.0
            fgm, fga = _parse_made_attempted(
                _get_stat(vals, "fieldgoalsmade-fieldgoalsattempted", "fg")
            )
            ftm, fta = _parse_made_attempted(
                _get_stat(vals, "freethrowsmade-freethrowsattempted", "ft")
            )
            oreb = _safe_float(_get_stat(vals, "offensiverebounds", "oreb")) or 0.0
            dreb = _safe_float(_get_stat(vals, "defensiverebounds", "dreb")) or 0.0
            ast = _safe_float(_get_stat(vals, "assists", "ast")) or 0.0
            stl = _safe_float(_get_stat(vals, "steals", "stl")) or 0.0
            blk_v = _safe_float(_get_stat(vals, "blocks", "blk")) or 0.0
            tov = _safe_float(_get_stat(vals, "turnovers", "to")) or 0.0
            pf = _safe_float(_get_stat(vals, "fouls", "pf")) or 0.0
            pm = _safe_float(_get_stat(vals, "plusminus", "+/-"))

            off_raw, def_raw = compute_box_off_def_raw(
                pts=pts,
                fgm=fgm or 0.0,
                fga=fga or 0.0,
                ftm=ftm or 0.0,
                fta=fta or 0.0,
                oreb=oreb,
                dreb=dreb,
                ast=ast,
                stl=stl,
                blk=blk_v,
                tov=tov,
                pf=pf,
            )

            players_out.append(
                {
                    "sport_id": sport_id,
                    "external_source": "espn_nba",
                    "external_id": ext_id,
                    "full_name": full_name,
                    "normalized_name": normalize_player_name(full_name),
                    "position": pos,
                }
            )
            apps_out.append(
                {
                    "event_id": event_id,
                    "external_id": ext_id,
                    "participant_id": pid,
                    "side": side,
                    "minutes": round(float(mins), 2),
                    "starter": 1 if a_row.get("starter") else 0,
                    "off_box_raw": off_raw,
                    "def_box_raw": def_raw,
                    "plus_minus": round(float(pm), 1) if pm is not None else None,
                }
            )

    return players_out, apps_out


def _persist_nba_player_rows(
    session: Session,
    sport_id: int,
    player_rows: list[dict[str, Any]],
    raw_app_rows: list[dict[str, Any]],
) -> tuple[int, int]:
    """Persiste jugadores y apariciones NBA resolviendo `external_id -> player_id` en lote."""
    if not player_rows or not raw_app_rows:
        return 0, 0

    dedup_players: dict[str, dict[str, Any]] = {}
    for pr in player_rows:
        dedup_players[str(pr["external_id"])] = pr

    p_written = bulk_upsert_players(session, list(dedup_players.values()))
    session.flush()

    ext_to_pid = {
        str(ext_id): int(pid)
        for pid, ext_id in session.execute(
            select(Player.id, Player.external_id).where(
                Player.sport_id == sport_id,
                Player.external_source == "espn_nba",
            )
        ).all()
    }

    # Deduplicar por (event_id, player_id) conservando última aparición válida
    dedup_apps: dict[tuple[int, int], dict[str, Any]] = {}
    for ar in raw_app_rows:
        pid = ext_to_pid.get(str(ar["external_id"]))
        if pid is None:
            continue
        eid = int(ar["event_id"])
        dedup_apps[(eid, pid)] = {
            "event_id": eid,
            "player_id": pid,
            "participant_id": int(ar["participant_id"]),
            "side": str(ar["side"]),
            "minutes": float(ar["minutes"]),
            "starter": int(ar["starter"]),
            "off_box_raw": ar.get("off_box_raw"),
            "def_box_raw": ar.get("def_box_raw"),
            "plus_minus": ar.get("plus_minus"),
        }

    a_written = bulk_upsert_player_appearances(session, list(dedup_apps.values()))
    return p_written, a_written


def ingest_nba_player_boxscores_sportsdataverse(
    session: Session,
    *,
    start_year: int = 2016,
    end_year: int = 2027,
    csv_loader: Callable[[int], pd.DataFrame | None] | None = None,
) -> dict[str, Any]:
    """Carga histórica compacta de apariciones individuales NBA (`minutes > 0`) desde SportsDataverse ($0)."""
    sport, league, teams_by_name = _get_nba_context(session)
    loader = csv_loader or _default_player_csv_loader

    existing_events = list(
        session.scalars(select(Event).where(Event.league_id == league.id))
    )
    events_by_espn_id: dict[str, Event] = {}
    for ev in existing_events:
        eid = str((ev.external_ids_json or {}).get("espn_id") or "").strip()
        if eid:
            events_by_espn_id[eid] = ev

    seasons_loaded = 0
    players_upserted = 0
    appearances_written = 0
    unmatched_games = 0

    for year in range(start_year, end_year + 1):
        df = loader(year)
        if df is None or df.empty:
            continue
        if "season_type" in df.columns:
            df = df[df["season_type"].isin(_OFFICIAL_SEASON_TYPES)]
        if df.empty:
            continue

        mins_s = pd.to_numeric(df["minutes"], errors="coerce").fillna(0.0)
        df = df.loc[mins_s > 0.0].copy()
        if df.empty:
            continue

        seasons_loaded += 1
        gids = df["game_id"].astype(str).str.strip().tolist()
        aids = df["athlete_id"].astype(str).str.strip().tolist()
        names = df["athlete_display_name"].fillna("").astype(str).str.strip().tolist()
        poss = (
            df["athlete_position_abbreviation"].fillna("").astype(str).str.strip().tolist()
            if "athlete_position_abbreviation" in df.columns
            else [""] * len(df)
        )
        teams_raw = df["team_display_name"].fillna("").astype(str).tolist()
        has_raw = df["home_away"].fillna("").astype(str).str.strip().str.lower().tolist()
        starters = df["starter"].fillna(False).astype(bool).tolist() if "starter" in df.columns else [False] * len(df)

        def _col_arr(col_name: str) -> np.ndarray:
            if col_name not in df.columns:
                return np.zeros(len(df), dtype=float)
            return pd.to_numeric(df[col_name], errors="coerce").fillna(0.0).to_numpy(dtype=float)

        mins_arr = _col_arr("minutes")
        pts_arr = _col_arr("points")
        fgm_arr = _col_arr("field_goals_made")
        fga_arr = _col_arr("field_goals_attempted")
        ftm_arr = _col_arr("free_throws_made")
        fta_arr = _col_arr("free_throws_attempted")
        oreb_arr = _col_arr("offensive_rebounds")
        dreb_arr = _col_arr("defensive_rebounds")
        ast_arr = _col_arr("assists")
        stl_arr = _col_arr("steals")
        blk_arr = _col_arr("blocks")
        tov_arr = _col_arr("turnovers")
        pf_arr = _col_arr("fouls")
        pm_series = (
            pd.to_numeric(df["plus_minus"], errors="coerce").to_numpy(dtype=float)
            if "plus_minus" in df.columns
            else np.full(len(df), np.nan)
        )

        off_arr = pts_arr + 0.4 * fgm_arr - 0.7 * fga_arr - 0.4 * (fta_arr - ftm_arr) + 0.7 * oreb_arr + 0.7 * ast_arr - tov_arr
        def_arr = 0.3 * dreb_arr + stl_arr + 0.7 * blk_arr - 0.4 * pf_arr

        player_rows: list[dict[str, Any]] = []
        raw_app_rows: list[dict[str, Any]] = []
        seen_unmatched: set[str] = set()

        for idx in range(len(df)):
            gid = gids[idx]
            ev = events_by_espn_id.get(gid)
            if ev is None:
                seen_unmatched.add(gid)
                continue
            ext_id = aids[idx]
            full_name = names[idx][:120]
            if not ext_id or ext_id.lower() == "nan" or not full_name:
                continue

            ha = has_raw[idx]
            if ha == "home":
                side, pid = "home", ev.home_id
            elif ha == "away":
                side, pid = "away", ev.away_id
            else:
                t_canon = canonical_nba_team_name(teams_raw[idx])
                t_part = teams_by_name.get(t_canon) if t_canon else None
                if t_part is None:
                    continue
                if t_part.id == ev.home_id:
                    side, pid = "home", ev.home_id
                elif t_part.id == ev.away_id:
                    side, pid = "away", ev.away_id
                else:
                    continue

            pm_val = pm_series[idx]
            player_rows.append(
                {
                    "sport_id": sport.id,
                    "external_source": "espn_nba",
                    "external_id": ext_id,
                    "full_name": full_name,
                    "normalized_name": normalize_player_name(full_name),
                    "position": poss[idx][:12] or None,
                }
            )
            raw_app_rows.append(
                {
                    "event_id": ev.id,
                    "external_id": ext_id,
                    "participant_id": pid,
                    "side": side,
                    "minutes": round(float(mins_arr[idx]), 2),
                    "starter": 1 if starters[idx] else 0,
                    "off_box_raw": round(float(off_arr[idx]), 4),
                    "def_box_raw": round(float(def_arr[idx]), 4),
                    "plus_minus": None if math.isnan(pm_val) else round(float(pm_val), 1),
                }
            )

        unmatched_games += len(seen_unmatched)
        p_w, a_w = _persist_nba_player_rows(session, sport.id, player_rows, raw_app_rows)
        players_upserted += p_w
        appearances_written += a_w
        session.commit()

    return {
        "source": "sportsdataverse_espn_nba_players",
        "seasons_loaded": seasons_loaded,
        "players_upserted": players_upserted,
        "appearances_written": appearances_written,
        "unmatched_games": unmatched_games,
    }


def _extract_espn_summary_box(team_block: dict[str, Any]) -> dict[str, float | None]:
    stats_map: dict[str, Any] = {}
    for entry in team_block.get("statistics") or []:
        name = str(entry.get("name") or "").strip()
        if name:
            stats_map[name] = entry.get("displayValue")

    fgm, fga = _parse_made_attempted(stats_map.get("fieldGoalsMade-fieldGoalsAttempted"))
    fg3m, fg3a = _parse_made_attempted(
        stats_map.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted")
    )
    ftm, fta = _parse_made_attempted(stats_map.get("freeThrowsMade-freeThrowsAttempted"))
    tov_total = _safe_float(stats_map.get("totalTurnovers"))
    tov_raw = _safe_float(stats_map.get("turnovers"))

    return {
        "fgm": fgm,
        "fga": fga,
        "fg3m": fg3m,
        "fg3a": fg3a,
        "ftm": ftm,
        "fta": fta,
        "oreb": _safe_float(stats_map.get("offensiveRebounds")),
        "dreb": _safe_float(stats_map.get("defensiveRebounds")),
        "reb": _safe_float(stats_map.get("totalRebounds")),
        "ast": _safe_float(stats_map.get("assists")),
        "stl": _safe_float(stats_map.get("steals")),
        "blk": _safe_float(stats_map.get("blocks")),
        "tov": tov_total if tov_total is not None else tov_raw,
        "pf": _safe_float(stats_map.get("fouls")),
        "fast_break_pts": _safe_float(stats_map.get("fastBreakPoints")),
        "paint_pts": _safe_float(stats_map.get("pointsInPaint")),
        "tov_pts": _safe_float(stats_map.get("turnoverPoints")),
    }


def sync_recent_finished_nba_espn(
    session: Session,
    *,
    days_back: int = 3,
    today: date | None = None,
    http_session: Any | None = None,
) -> dict[str, Any]:
    """Sincroniza resultados NBA recientes y box scores faltantes desde ESPN API."""
    sport, league, teams_by_name = _get_nba_context(session)
    http = http_session or requests.Session()
    ref_day = today or datetime.now(ET_TZ).date()

    existing_events = list(
        session.scalars(select(Event).where(Event.league_id == league.id))
    )
    events_by_key: dict[tuple[date, int, int], Event] = {
        (ev.event_date, ev.home_id, ev.away_id): ev for ev in existing_events
    }
    events_by_espn_id: dict[str, Event] = {}
    events_by_pair: dict[tuple[int, int], list[Event]] = {}
    for ev in existing_events:
        eid = str((ev.external_ids_json or {}).get("espn_id") or "").strip()
        if eid:
            events_by_espn_id[eid] = ev
        events_by_pair.setdefault((ev.home_id, ev.away_id), []).append(ev)

    events_with_poss: set[int] = set(
        session.scalars(
            select(EventStat.event_id)
            .join(Event, Event.id == EventStat.event_id)
            .where(
                Event.league_id == league.id,
                EventStat.metric_name == "possessions",
                EventStat.source == "espn_nba",
            )
        ).all()
    )
    events_with_players: set[int] = set(
        session.scalars(
            select(PlayerAppearance.event_id)
            .join(Event, Event.id == PlayerAppearance.event_id)
            .where(Event.league_id == league.id)
            .distinct()
        ).all()
    )

    events_closed = 0
    boxscores_synced = 0
    stats_written = 0
    player_apps_written = 0
    stat_rows: list[dict[str, Any]] = []
    pending_players: list[dict[str, Any]] = []
    pending_player_apps: list[dict[str, Any]] = []

    for offset in range(max(days_back, 0), -1, -1):
        d = ref_day - timedelta(days=offset)
        try:
            resp = http.get(
                ESPN_NBA_SCOREBOARD_URL,
                params={"dates": d.strftime("%Y%m%d")},
                timeout=15,
            )
            if resp.status_code != 200:
                continue
            payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error consultando ESPN NBA scoreboard (%s): %s", d, exc)
            continue

        for item in payload.get("events") or []:
            season_obj = item.get("season") or {}
            stype = _safe_int(season_obj.get("type")) or 2
            if stype not in _OFFICIAL_SEASON_TYPES:
                continue
            season_year = _safe_int(season_obj.get("year")) or (
                d.year + 1 if d.month >= 10 else d.year
            )
            season_str = _season_label(season_year)

            comps = item.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            st_type = (comp.get("status") or {}).get("type") or {}
            if str(st_type.get("state") or "").lower() != "post" or not st_type.get("completed"):
                continue

            competitors = comp.get("competitors") or []
            home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue

            h_canon = canonical_nba_team_name((home_c.get("team") or {}).get("displayName"))
            a_canon = canonical_nba_team_name((away_c.get("team") or {}).get("displayName"))
            if h_canon is None or a_canon is None or h_canon == a_canon:
                continue

            h_part = teams_by_name[h_canon]
            a_part = teams_by_name[a_canon]
            h_score = _safe_int(home_c.get("score"))
            a_score = _safe_int(away_c.get("score"))
            if h_score is None or a_score is None:
                continue

            espn_id = str(item.get("id") or "").strip()
            dt_utc = _parse_utc_dt(item.get("date"))
            ev_date = _et_date_from_utc(dt_utc, d)

            ev = events_by_espn_id.get(espn_id) or events_by_key.get((ev_date, h_part.id, a_part.id))
            if ev is None:
                for cand in events_by_pair.get((h_part.id, a_part.id), []):
                    if cand.status == "scheduled" and abs((cand.event_date - ev_date).days) <= 1:
                        ev = cand
                        break

            was_finished = ev is not None and ev.status == "finished"
            if ev is None:
                ev = Event(
                    sport_id=sport.id,
                    league_id=league.id,
                    season=season_str,
                    event_date=ev_date,
                    event_datetime_utc=dt_utc,
                    home_id=h_part.id,
                    away_id=a_part.id,
                    status="finished",
                    home_score=h_score,
                    away_score=a_score,
                    external_ids_json={"espn_id": espn_id, "season_type": stype},
                )
                session.add(ev)
                session.flush()
                events_by_key[(ev_date, h_part.id, a_part.id)] = ev
                events_by_espn_id[espn_id] = ev
                events_by_pair.setdefault((h_part.id, a_part.id), []).append(ev)
                events_closed += 1
            else:
                ev.status = "finished"
                ev.home_score = h_score
                ev.away_score = a_score
                if dt_utc is not None:
                    ev.event_datetime_utc = dt_utc
                ext = dict(ev.external_ids_json or {})
                ext.update({"espn_id": espn_id, "season_type": stype})
                ev.external_ids_json = ext
                if not was_finished:
                    events_closed += 1

            went_ot = len(home_c.get("linescores") or []) > 4 or len(away_c.get("linescores") or []) > 4

            if (ev.id not in events_with_poss or ev.id not in events_with_players) and espn_id:
                try:
                    s_resp = http.get(
                        ESPN_NBA_SUMMARY_URL,
                        params={"event": espn_id},
                        timeout=15,
                    )
                    if s_resp.status_code == 200:
                        summ = s_resp.json()
                        if ev.id not in events_with_poss:
                            bs_teams = (summ.get("boxscore") or {}).get("teams") or []
                            h_blk = next((b for b in bs_teams if b.get("homeAway") == "home"), None)
                            a_blk = next((b for b in bs_teams if b.get("homeAway") == "away"), None)
                            if h_blk and a_blk:
                                h_box = _extract_espn_summary_box(h_blk)
                                a_box = _extract_espn_summary_box(a_blk)
                                stat_rows.extend(
                                    _build_box_stat_rows(
                                        ev.id,
                                        h_part.id,
                                        a_part.id,
                                        h_score,
                                        a_score,
                                        h_box,
                                        a_box,
                                        is_playoffs=(stype == 3),
                                        went_overtime=went_ot,
                                        source="espn_nba",
                                    )
                                )
                                events_with_poss.add(ev.id)
                                boxscores_synced += 1
                        if ev.id not in events_with_players:
                            p_rows, a_rows = _extract_espn_summary_players(
                                summ,
                                event_id=ev.id,
                                home_id=h_part.id,
                                away_id=a_part.id,
                                home_name=h_canon,
                                away_name=a_canon,
                                sport_id=sport.id,
                            )
                            if p_rows and a_rows:
                                pending_players.extend(p_rows)
                                pending_player_apps.extend(a_rows)
                                events_with_players.add(ev.id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Error descargando box score ESPN NBA %s: %s", espn_id, exc)
                if http_session is None:
                    time.sleep(0.1)

    if stat_rows:
        stats_written += bulk_upsert_event_stats(session, stat_rows)
    if pending_players and pending_player_apps:
        _, player_apps_written = _persist_nba_player_rows(
            session, sport.id, pending_players, pending_player_apps
        )
    session.commit()

    return {
        "source": "espn_nba_recent_finished",
        "days_back": days_back,
        "events_closed": events_closed,
        "boxscores_synced": boxscores_synced,
        "stats_written": stats_written,
        "player_appearances_written": player_apps_written,
    }


def ingest_upcoming_fixtures_nba_espn(
    session: Session,
    *,
    days_ahead: int = 7,
    today: date | None = None,
    http_session: Any | None = None,
) -> dict[str, Any]:
    """Ingesta próximos partidos NBA desde ESPN API sin sobrescribir eventos finalizados."""
    sport, league, teams_by_name = _get_nba_context(session)
    http = http_session or requests.Session()
    ref_day = today or datetime.now(ET_TZ).date()

    existing_events = list(
        session.scalars(select(Event).where(Event.league_id == league.id))
    )
    events_by_key: dict[tuple[date, int, int], Event] = {
        (ev.event_date, ev.home_id, ev.away_id): ev for ev in existing_events
    }
    events_by_espn_id: dict[str, Event] = {}
    events_by_pair: dict[tuple[int, int], list[Event]] = {}
    for ev in existing_events:
        eid = str((ev.external_ids_json or {}).get("espn_id") or "").strip()
        if eid:
            events_by_espn_id[eid] = ev
        events_by_pair.setdefault((ev.home_id, ev.away_id), []).append(ev)

    inserted = 0
    updated = 0

    for offset in range(0, max(days_ahead, 0) + 1):
        d = ref_day + timedelta(days=offset)
        try:
            resp = http.get(
                ESPN_NBA_SCOREBOARD_URL,
                params={"dates": d.strftime("%Y%m%d")},
                timeout=15,
            )
            if resp.status_code != 200:
                continue
            payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error consultando calendario NBA ESPN (%s): %s", d, exc)
            continue

        for item in payload.get("events") or []:
            season_obj = item.get("season") or {}
            stype = _safe_int(season_obj.get("type")) or 2
            if stype not in _OFFICIAL_SEASON_TYPES:
                continue
            season_year = _safe_int(season_obj.get("year")) or (
                d.year + 1 if d.month >= 10 else d.year
            )
            season_str = _season_label(season_year)

            comps = item.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            st_type = (comp.get("status") or {}).get("type") or {}
            state = str(st_type.get("state") or "").lower()
            if state not in {"pre", "in"}:
                continue

            competitors = comp.get("competitors") or []
            home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue

            h_canon = canonical_nba_team_name((home_c.get("team") or {}).get("displayName"))
            a_canon = canonical_nba_team_name((away_c.get("team") or {}).get("displayName"))
            if h_canon is None or a_canon is None or h_canon == a_canon:
                continue

            h_part = teams_by_name[h_canon]
            a_part = teams_by_name[a_canon]
            espn_id = str(item.get("id") or "").strip()
            dt_utc = _parse_utc_dt(item.get("date"))
            ev_date = _et_date_from_utc(dt_utc, d)

            ev = events_by_espn_id.get(espn_id) or events_by_key.get((ev_date, h_part.id, a_part.id))
            if ev is None:
                for cand in events_by_pair.get((h_part.id, a_part.id), []):
                    if cand.status == "scheduled" and abs((cand.event_date - ev_date).days) <= 1:
                        ev = cand
                        break

            ext_payload = {"espn_id": espn_id, "season_type": stype}
            if ev is None:
                ev = Event(
                    sport_id=sport.id,
                    league_id=league.id,
                    season=season_str,
                    event_date=ev_date,
                    event_datetime_utc=dt_utc,
                    home_id=h_part.id,
                    away_id=a_part.id,
                    status="scheduled",
                    external_ids_json=ext_payload,
                )
                session.add(ev)
                session.flush()
                events_by_key[(ev_date, h_part.id, a_part.id)] = ev
                if espn_id:
                    events_by_espn_id[espn_id] = ev
                events_by_pair.setdefault((h_part.id, a_part.id), []).append(ev)
                inserted += 1
            else:
                if ev.status == "finished":
                    continue
                ev.event_date = ev_date
                ev.event_datetime_utc = dt_utc
                ev.season = season_str
                ext = dict(ev.external_ids_json or {})
                ext.update(ext_payload)
                ev.external_ids_json = ext
                updated += 1

        if http_session is None:
            time.sleep(0.1)

    session.commit()
    return {
        "source": "espn_nba_upcoming_fixtures",
        "days_ahead": days_ahead,
        "fixtures_inserted": inserted,
        "fixtures_updated": updated,
    }


def compute_and_store_nba_elo(
    session: Session,
    *,
    k_factor: float = 20.0,
    hca: float = 50.0,
    season_carryover: float = 0.55,
) -> dict[str, Any]:
    """Calcula Elo NBA estrictamente pre-partido con ajuste por margen y carryover.

    Parámetros recalibrados vía walk-forward cronológico (2022-23..2026-27):
    - ``hca=50.0`` (~1.8–2.0 pts, reflejando la caída estructural de la ventaja local en NBA moderna).
    - ``season_carryover=0.55`` (regresión del 45 % a 1500 entre temporadas para acelerar adaptación a nuevos rosters).
    """
    sport, _league, _teams = _get_nba_context(session)
    events = list(
        session.scalars(
            select(Event)
            .where(Event.sport_id == sport.id)
            .order_by(Event.event_date.asc(), Event.event_datetime_utc.asc(), Event.id.asc())
        )
    )

    ratings: dict[int, float] = {}
    last_season: str | None = None
    stat_rows: list[dict[str, Any]] = []
    finished_processed = 0
    scheduled_assigned = 0

    for ev in events:
        if last_season is not None and ev.season != last_season:
            for pid in list(ratings.keys()):
                ratings[pid] = season_carryover * ratings[pid] + (1.0 - season_carryover) * 1500.0
        last_season = ev.season

        r_h = ratings.get(ev.home_id, 1500.0)
        r_a = ratings.get(ev.away_id, 1500.0)

        # Registro estrictamente pre-partido antes de consumir marcador
        stat_rows.append(
            {
                "event_id": ev.id,
                "participant_id": ev.home_id,
                "side": "home",
                "category": "elo",
                "metric_name": "elo_pre",
                "metric_value": round(r_h, 2),
                "source": "local_elo_nba",
            }
        )
        stat_rows.append(
            {
                "event_id": ev.id,
                "participant_id": ev.away_id,
                "side": "away",
                "category": "elo",
                "metric_name": "elo_pre",
                "metric_value": round(r_a, 2),
                "source": "local_elo_nba",
            }
        )

        if ev.status == "finished" and ev.home_score is not None and ev.away_score is not None:
            diff_h = r_h + hca - r_a
            exp_h = 1.0 / (1.0 + 10.0 ** (-diff_h / 400.0))
            if ev.home_score > ev.away_score:
                s_h = 1.0
            elif ev.home_score < ev.away_score:
                s_h = 0.0
            else:
                s_h = 0.5
            margin = abs(ev.home_score - ev.away_score)
            elo_diff_winner = diff_h if s_h == 1.0 else -diff_h
            mov_mult = ((margin + 3.0) ** 0.8) / max(7.5 + 0.006 * elo_diff_winner, 1.0)
            delta = k_factor * mov_mult * (s_h - exp_h)
            ratings[ev.home_id] = r_h + delta
            ratings[ev.away_id] = r_a - delta
            finished_processed += 1
        elif ev.status == "scheduled":
            scheduled_assigned += 1

    written = bulk_upsert_event_stats(session, stat_rows)
    session.commit()
    return {
        "source": "local_elo_nba",
        "events_total": len(events),
        "finished_processed": finished_processed,
        "scheduled_assigned": scheduled_assigned,
        "elo_rows_written": written,
    }


def audit_nba_database(session: Session) -> dict[str, Any]:
    """Resume cobertura de partidos, box scores y Elo NBA en SQLite."""
    sport, league, _ = _get_nba_context(session)
    total_events = session.scalar(select(func.count(Event.id)).where(Event.league_id == league.id)) or 0
    finished_events = (
        session.scalar(
            select(func.count(Event.id)).where(Event.league_id == league.id, Event.status == "finished")
        )
        or 0
    )
    scheduled_events = (
        session.scalar(
            select(func.count(Event.id)).where(Event.league_id == league.id, Event.status == "scheduled")
        )
        or 0
    )
    total_participants = (
        session.scalar(select(func.count(Participant.id)).where(Participant.sport_id == sport.id)) or 0
    )
    min_d = session.scalar(select(func.min(Event.event_date)).where(Event.league_id == league.id))
    max_d = session.scalar(select(func.max(Event.event_date)).where(Event.league_id == league.id))

    n_poss = (
        session.scalar(
            select(func.count(func.distinct(EventStat.event_id)))
            .join(Event, Event.id == EventStat.event_id)
            .where(Event.league_id == league.id, EventStat.metric_name == "possessions")
        )
        or 0
    )
    n_elo = (
        session.scalar(
            select(func.count(func.distinct(EventStat.event_id)))
            .join(Event, Event.id == EventStat.event_id)
            .where(Event.league_id == league.id, EventStat.metric_name == "elo_pre")
        )
        or 0
    )
    n_players = (
        session.scalar(select(func.count(Player.id)).where(Player.sport_id == sport.id)) or 0
    )
    n_player_events = (
        session.scalar(
            select(func.count(func.distinct(PlayerAppearance.event_id)))
            .join(Event, Event.id == PlayerAppearance.event_id)
            .where(Event.league_id == league.id)
        )
        or 0
    )

    return {
        "total_events": total_events,
        "finished_events": finished_events,
        "scheduled_events": scheduled_events,
        "total_participants": total_participants,
        "total_players": n_players,
        "date_range": f"{min_d} .. {max_d}" if min_d else "N/A",
        "possessions_coverage_pct": round(100.0 * n_poss / finished_events, 1) if finished_events else 0.0,
        "player_box_coverage_pct": round(100.0 * n_player_events / finished_events, 1) if finished_events else 0.0,
        "elo_coverage_pct": round(100.0 * n_elo / total_events, 1) if total_events else 0.0,
    }


def get_default_nba_year_bounds() -> tuple[int, int]:
    """Retorna (start_year, end_year) para SportsDataverse (ej. 2016 .. 2027)."""
    cfg = get_sports_config()
    nba_cfg = (cfg.get("sports") or {}).get("nba") or {}
    ds_cfg = nba_cfg.get("data_sources") or {}
    start_year = int(ds_cfg.get("historical_start_year", 2016))
    today = datetime.now(ET_TZ).date()
    end_year = today.year + 1 if today.month >= 10 else today.year
    return start_year, end_year
