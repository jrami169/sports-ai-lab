"""Ingesta histórica y diaria ($0) para Fútbol MVP (4 ligas europeas).

Fuentes primarias:
1. DataHub / Open-Matchday -> resultados FT/HT, tiros, tiros al arco, faltas, córners, tarjetas.
2. Understat (+ HF mirror) -> xG, npxG, PPDA, deep, xPTS.
3. Elo local / ClubElo     -> Elo histórico diario pre-partido.

Todas las descargas se cachean en data/raw/football/ y los upserts en SQLite son
100 % idempotentes.
"""

from __future__ import annotations

import codecs
import io
import json
import logging
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.core.config import RAW_DATA_DIR, get_sports_config
from src.core.db import (
    Event,
    EventStat,
    League,
    Participant,
    Sport,
    bulk_upsert_event_stats,
    get_or_create_participant,
)
from src.sports.football.team_mapping import (
    CLUB_BY_CANONICAL,
    ClubInfo,
    canonical_team_name,
    resolve_club,
)

logger = logging.getLogger(__name__)

FOOTBALL_RAW_DIR = RAW_DATA_DIR / "football"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def _http_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _season_label(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def _fd_season_code(start_year: int) -> str:
    return f"{str(start_year)[-2:]}{str(start_year + 1)[-2:]}"


def _safe_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, str) and val.strip() == "":
        return None
    try:
        num = float(val)
        return None if np.isnan(num) or np.isinf(num) else num
    except (ValueError, TypeError):
        return None


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    return int(round(f)) if f is not None else None


def _ensure_club_participant(
    session: Session,
    sport_id: int,
    raw_name: str,
    source: str,
    fallback_country: str | None = None,
    cache: dict[str, Participant] | None = None,
    unmapped_tracker: set[str] | None = None,
) -> Participant:
    """Resuelve o crea un participante y su estadio sede a partir del catálogo."""
    club: ClubInfo | None = resolve_club(raw_name)
    canonical = club.canonical if club is not None else raw_name.strip()
    if club is None and unmapped_tracker is not None:
        unmapped_tracker.add(raw_name.strip())

    if cache is not None and canonical in cache:
        part = cache[canonical]
        return part

    country = club.country if club is not None else fallback_country

    aliases: dict[str, list[str]] = {source: [raw_name.strip()]}
    if club is not None:
        aliases.setdefault("clubelo", []).append(club.clubelo)
        for al in club.aliases:
            aliases.setdefault("catalog", []).append(al)

    part = get_or_create_participant(
        session=session,
        sport_id=sport_id,
        canonical_name=canonical,
        country=country,
        aliases=aliases,
    )
    if cache is not None:
        cache[canonical] = part
    return part


def _get_football_leagues(session: Session) -> tuple[Sport, list[League]]:
    sport = session.scalar(select(Sport).where(Sport.code == "football"))
    if sport is None:
        raise RuntimeError(
            "Deporte 'football' no existe en SQLite. Ejecuta scripts/init_db.py primero."
        )
    leagues = list(
        session.scalars(select(League).where(League.sport_id == sport.id).order_by(League.id))
    )
    return sport, leagues


# ==============================================================================
# 1. FOOTBALL-DATA.CO.UK
# ==============================================================================

FD_MATCH_STATS_HOME = {
    "HS": "shots",
    "HST": "shots_on_target",
    "HF": "fouls",
    "HC": "corners",
    "HY": "yellow_cards",
    "HR": "red_cards",
}
FD_MATCH_STATS_AWAY = {
    "AS": "shots",
    "AST": "shots_on_target",
    "AF": "fouls",
    "AC": "corners",
    "AY": "yellow_cards",
    "AR": "red_cards",
}

# Mapeo de columnas de cuotas (incluye compatibilidad 2014-2018 BbAv* y 2019+ Avg*)
FD_ODDS_CANDIDATES: list[tuple[str, tuple[str, ...]]] = [
    ("pinnacle_h", ("PSH",)),
    ("pinnacle_d", ("PSD",)),
    ("pinnacle_a", ("PSA",)),
    ("pinnacle_close_h", ("PSCH",)),
    ("pinnacle_close_d", ("PSCD",)),
    ("pinnacle_close_a", ("PSCA",)),
    ("avg_h", ("AvgH", "BbAvH")),
    ("avg_d", ("AvgD", "BbAvD")),
    ("avg_a", ("AvgA", "BbAvA")),
    ("max_h", ("MaxH", "BbMxH")),
    ("max_d", ("MaxD", "BbMxD")),
    ("max_a", ("MaxA", "BbMxA")),
    ("pinnacle_over_25", ("P>2.5",)),
    ("pinnacle_under_25", ("P<2.5",)),
    ("pinnacle_close_over_25", ("PC>2.5",)),
    ("pinnacle_close_under_25", ("PC<2.5",)),
    ("avg_over_25", ("Avg>2.5", "BbAv>2.5")),
    ("avg_under_25", ("Avg<2.5", "BbAv<2.5")),
    ("ah_line", ("AHh", "BbAHh")),
    ("pinnacle_ah_h", ("PAHH",)),
    ("pinnacle_ah_a", ("PAHA",)),
    ("pinnacle_close_ah_h", ("PCAHH",)),
    ("pinnacle_close_ah_a", ("PCAHA",)),
    ("avg_ah_h", ("AvgAHH", "BbAvAHH")),
    ("avg_ah_a", ("AvgAHA", "BbAvAHA")),
]


def _parse_fd_date(raw_date: Any, raw_time: Any) -> tuple[date | None, datetime | None]:
    if raw_date is None or pd.isna(raw_date):
        return None, None
    s = str(raw_date).strip()
    if not s:
        return None, None
    parsed_date: date | None = None
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"):
        try:
            parsed_date = datetime.strptime(s, fmt).date()
            break
        except ValueError:
            continue
    if parsed_date is None:
        return None, None

    dt_utc: datetime | None = None
    if raw_time is not None and not pd.isna(raw_time):
        ts = str(raw_time).strip()
        if re.match(r"^\d{1,2}:\d{2}$", ts):
            h, m = map(int, ts.split(":"))
            dt_utc = datetime(
                parsed_date.year, parsed_date.month, parsed_date.day, h, m, tzinfo=timezone.utc
            )
    return parsed_date, dt_utc


def _is_valid_match_csv(content: bytes) -> bool:
    """Descarta páginas HTML de bloqueo/error y verifica cabecera CSV real."""
    head = content[:300].decode("utf-8-sig", errors="ignore").lstrip()
    if head.lower().startswith("<!doctype") or head.lower().startswith("<html"):
        return False
    return ("HomeTeam" in head and "AwayTeam" in head) or ("home" in head and "away" in head)


def ingest_football_data_co_uk(
    session: Session,
    start_season: int,
    end_season: int,
    refresh_current: bool = True,
) -> dict[str, Any]:
    """Descarga resultados y estadísticas de partido desde DataHub + Open-Matchday (y Football-Data si está disponible).

    - Temporadas históricas (2014-15 .. 2025-26): GitHub `datasets/football-datasets` (DataHub oficial).
    - Temporada actual en curso (2026-27+): GitHub `oladeeayo/open-matchday` (CSVs diarios con hora exacta).
    """
    sport, leagues = _get_football_leagues(session)
    cache_dir = FOOTBALL_RAW_DIR / "match_csv"
    cache_dir.mkdir(parents=True, exist_ok=True)
    http = _http_session()

    participant_cache: dict[str, Participant] = {}
    unmapped: set[str] = set()
    events_inserted = 0
    events_updated = 0
    stats_written = 0
    seasons_found: list[str] = []

    for league in leagues:
        meta_lg = league.metadata_json or {}
        fd_code = meta_lg.get("football_data_code")
        dh_slug = meta_lg.get("datahub_slug")
        om_slug = meta_lg.get("open_matchday_slug")
        if not fd_code:
            continue

        for year in range(start_season, end_season + 1):
            code = _fd_season_code(year)
            season_str = _season_label(year)
            csv_path = cache_dir / f"{fd_code}_{code}.csv"
            source_used = "datahub"

            should_download = (not csv_path.exists()) or (
                refresh_current and year >= end_season - 1
            )
            if should_download:
                candidate_urls: list[tuple[str, str]] = []
                if dh_slug:
                    candidate_urls.append(
                        (
                            "datahub",
                            f"https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/{dh_slug}/season-{code}.csv",
                        )
                    )
                if om_slug:
                    candidate_urls.append(
                        (
                            "open_matchday",
                            f"https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data/{om_slug}/results_{code}.csv",
                        )
                    )

                downloaded = False
                for src_tag, url in candidate_urls:
                    try:
                        resp = http.get(url, timeout=20)
                        if resp.status_code == 200 and _is_valid_match_csv(resp.content):
                            csv_path.write_bytes(resp.content)
                            source_used = src_tag
                            downloaded = True
                            time.sleep(0.1)
                            break
                    except requests.RequestException as exc:
                        logger.warning("Fallo descargando %s: %s", url, exc)
                if not downloaded and not csv_path.exists():
                    logger.info("Sin CSV disponible para %s %s", fd_code, season_str)
                    continue

            if not csv_path.exists():
                continue

            raw_bytes = csv_path.read_bytes()
            if not _is_valid_match_csv(raw_bytes):
                continue

            text = raw_bytes.decode("utf-8-sig", errors="replace")
            df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
            if df.empty:
                continue

            # Normalizar columnas de open-matchday al esquema estándar DataHub/FD
            if "home" in df.columns and "HomeTeam" not in df.columns:
                source_used = "open_matchday"
                df = df.rename(
                    columns={
                        "date": "Date",
                        "time": "Time",
                        "home": "HomeTeam",
                        "away": "AwayTeam",
                        "ft_home": "FTHG",
                        "ft_away": "FTAG",
                        "ht_home": "HTHG",
                        "ht_away": "HTAG",
                        "home_shots": "HS",
                        "away_shots": "AS",
                        "home_target": "HST",
                        "away_target": "AST",
                        "home_fouls": "HF",
                        "away_fouls": "AF",
                        "home_corners": "HC",
                        "away_corners": "AC",
                        "home_yellow": "HY",
                        "away_yellow": "AY",
                        "home_red": "HR",
                        "away_red": "AR",
                    }
                )

            if "HomeTeam" not in df.columns or "AwayTeam" not in df.columns:
                continue

            seasons_found.append(f"{fd_code}:{season_str}")

            existing_events = {
                (ev.event_date, ev.home_id, ev.away_id): ev
                for ev in session.scalars(
                    select(Event).where(Event.league_id == league.id, Event.season == season_str)
                )
            }

            stat_rows: list[dict[str, Any]] = []
            for row in df.to_dict(orient="records"):
                home_raw = row.get("HomeTeam")
                away_raw = row.get("AwayTeam")
                if pd.isna(home_raw) or pd.isna(away_raw):
                    continue
                ev_date, ev_dt = _parse_fd_date(row.get("Date"), row.get("Time"))
                if ev_date is None:
                    continue

                fthg = _safe_int(row.get("FTHG"))
                ftag = _safe_int(row.get("FTAG"))
                if fthg is None or ftag is None:
                    continue
                hthg = _safe_int(row.get("HTHG"))
                htag = _safe_int(row.get("HTAG"))

                home_part = _ensure_club_participant(
                    session, sport.id, str(home_raw), source_used, league.country,
                    participant_cache, unmapped,
                )
                away_part = _ensure_club_participant(
                    session, sport.id, str(away_raw), source_used, league.country,
                    participant_cache, unmapped,
                )

                key = (ev_date, home_part.id, away_part.id)
                ev = existing_events.get(key)
                referee = row.get("Referee")
                meta = {"referee": str(referee).strip()} if referee is not None and not pd.isna(referee) else None

                if ev is None:
                    ev = Event(
                        sport_id=sport.id,
                        league_id=league.id,
                        season=season_str,
                        event_date=ev_date,
                        event_datetime_utc=ev_dt,
                        home_id=home_part.id,
                        away_id=away_part.id,
                        status="finished",
                        home_score=fthg,
                        away_score=ftag,
                        ht_home_score=hthg,
                        ht_away_score=htag,
                        metadata_json=meta,
                    )
                    session.add(ev)
                    session.flush()
                    existing_events[key] = ev
                    events_inserted += 1
                else:
                    ev.home_score = fthg
                    ev.away_score = ftag
                    ev.ht_home_score = hthg
                    ev.ht_away_score = htag
                    ev.status = "finished"
                    if ev.event_datetime_utc is None and ev_dt is not None:
                        ev.event_datetime_utc = ev_dt
                    events_updated += 1

                for col, metric in FD_MATCH_STATS_HOME.items():
                    val = _safe_float(row.get(col))
                    if val is not None:
                        stat_rows.append(
                            {
                                "event_id": ev.id,
                                "participant_id": home_part.id,
                                "side": "home",
                                "category": "match_stat",
                                "metric_name": metric,
                                "metric_value": val,
                                "source": source_used,
                            }
                        )
                for col, metric in FD_MATCH_STATS_AWAY.items():
                    val = _safe_float(row.get(col))
                    if val is not None:
                        stat_rows.append(
                            {
                                "event_id": ev.id,
                                "participant_id": away_part.id,
                                "side": "away",
                                "category": "match_stat",
                                "metric_name": metric,
                                "metric_value": val,
                                "source": source_used,
                            }
                        )

                for metric, cols in FD_ODDS_CANDIDATES:
                    val = None
                    for col in cols:
                        if col in row:
                            val = _safe_float(row.get(col))
                            if val is not None:
                                break
                    if val is not None:
                        stat_rows.append(
                            {
                                "event_id": ev.id,
                                "participant_id": None,
                                "side": "match",
                                "category": "odds",
                                "metric_name": metric,
                                "metric_value": val,
                                "source": source_used,
                            }
                        )

            stats_written += bulk_upsert_event_stats(session, stat_rows)
            session.commit()

    return {
        "source": "datahub_and_open_matchday",
        "seasons_loaded": len(seasons_found),
        "events_inserted": events_inserted,
        "events_updated": events_updated,
        "stats_written": stats_written,
        "unmapped_teams": sorted(unmapped),
    }


# ==============================================================================
# 2. UNDERSTAT (xG, npxG, PPDA, deep, xPTS, datetime UTC)
# ==============================================================================

def _extract_understat_var(html: str, var_name: str) -> Any:
    pattern = rf"var\s+{re.escape(var_name)}\s*=\s*JSON\.parse\('([^']+)'\)"
    match = re.search(pattern, html)
    if not match:
        return None
    raw = match.group(1)
    decoded = codecs.decode(raw, "unicode_escape")
    try:
        return json.loads(decoded)
    except json.JSONDecodeError:
        return json.loads(decoded.encode("latin1").decode("utf-8"))


def _fetch_understat_league_season(
    http: requests.Session,
    understat_league: str,
    start_year: int,
    cache_dir: Path,
    force_refresh: bool = False,
) -> dict[str, Any] | None:
    cache_path = cache_dir / f"{understat_league}_{start_year}.json"
    if cache_path.exists() and not force_refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    # Intento 1: endpoint AJAX interno de Understat (introducido/actualizado recientemente)
    ajax_url = f"https://understat.com/getLeagueData/{understat_league}/{start_year}"
    resp_ajax = http.get(
        ajax_url,
        headers={
            "X-Requested-With": "XMLHttpRequest",
            "Referer": f"https://understat.com/league/{understat_league}/{start_year}",
        },
        timeout=30,
    )
    if resp_ajax.status_code == 200:
        try:
            payload = resp_ajax.json()
            if payload and ("dates" in payload or "teams" in payload):
                data = {
                    "datesData": payload.get("dates", []),
                    "teamsData": payload.get("teams", {}),
                }
                cache_path.write_text(json.dumps(data), encoding="utf-8")
                time.sleep(0.5)
                return data
        except ValueError:
            pass

    # Intento 2: HTML con JSON.parse embebido
    url = f"https://understat.com/league/{understat_league}/{start_year}"
    resp = http.get(url, timeout=30)
    if resp.status_code != 200:
        logger.warning("Understat HTTP %s para %s %s", resp.status_code, understat_league, start_year)
        return None

    dates_data = _extract_understat_var(resp.text, "datesData")
    teams_data = _extract_understat_var(resp.text, "teamsData")
    if not dates_data and not teams_data:
        logger.warning("Understat sin datos embebidos para %s %s", understat_league, start_year)
        return None

    data = {"datesData": dates_data or [], "teamsData": teams_data or {}}
    cache_path.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(0.5)
    return data


def _compute_ppda(ppda_obj: Any) -> float | None:
    if not isinstance(ppda_obj, dict):
        return None
    att = _safe_float(ppda_obj.get("att"))
    def_acts = _safe_float(ppda_obj.get("def"))
    if att is None or def_acts is None:
        return None
    return att / max(def_acts, 1.0)


HF_UNDERSTAT_URL = (
    "https://huggingface.co/datasets/ganendraditya/understat-data/resolve/main/processed/team_match.csv"
)


def _ingest_understat_from_hf(
    session: Session,
    sport: Sport,
    leagues: list[League],
    participants_by_name: dict[str, Participant],
    cache_dir: Path,
    http: requests.Session,
) -> dict[str, Any]:
    """Fallback automático desde Hugging Face (ganendraditya/understat-data, 2014-2024)."""
    csv_path = cache_dir / "hf_understat_team_match.csv"
    if not csv_path.exists():
        resp = http.get(HF_UNDERSTAT_URL, timeout=60)
        if resp.status_code != 200 or len(resp.content) < 1000:
            return {"source": "understat_hf", "error": f"HTTP {resp.status_code}"}
        csv_path.write_bytes(resp.content)

    df = pd.read_csv(csv_path)
    league_by_us = {
        (lg.metadata_json or {}).get("understat_name"): lg
        for lg in leagues
        if (lg.metadata_json or {}).get("understat_name")
    }

    # Indexar eventos por (league_id, participant_id, side) -> list[(event_date, event_id)]
    ev_index: dict[tuple[int, int, str], list[tuple[date, int]]] = {}
    for ev in session.scalars(select(Event).where(Event.sport_id == sport.id)):
        ev_index.setdefault((ev.league_id, ev.home_id, "h"), []).append((ev.event_date, ev.id))
        ev_index.setdefault((ev.league_id, ev.away_id, "a"), []).append((ev.event_date, ev.id))

    stat_rows: list[dict[str, Any]] = []
    matched_rows = 0
    unmatched_rows = 0
    unmapped_teams: set[str] = set()

    for row in df.to_dict(orient="records"):
        lg_us = str(row.get("league", ""))
        league = league_by_us.get(lg_us)
        if league is None:
            continue

        raw_team = str(row.get("team", ""))
        canon = canonical_team_name(raw_team)
        if resolve_club(raw_team) is None:
            unmapped_teams.add(raw_team)
        part = participants_by_name.get(canon)
        if part is None:
            unmatched_rows += 1
            continue

        ha = str(row.get("home_away", "")).lower().strip()
        if ha not in ("h", "a"):
            continue
        side_label = "home" if ha == "h" else "away"

        try:
            row_date = datetime.strptime(str(row.get("date", ""))[:10], "%Y-%m-%d").date()
        except ValueError:
            unmatched_rows += 1
            continue

        candidates = ev_index.get((league.id, part.id, ha), [])
        best_ev_id: int | None = None
        best_diff = 99
        for ev_d, ev_id in candidates:
            diff = abs((ev_d - row_date).days)
            if diff <= 3 and diff < best_diff:
                best_diff = diff
                best_ev_id = ev_id
        if best_ev_id is None:
            unmatched_rows += 1
            continue

        matched_rows += 1
        ppda_att = _safe_float(row.get("ppda_att"))
        ppda_def = _safe_float(row.get("ppda_def"))
        ppda_val = (ppda_att / max(ppda_def, 1.0)) if (ppda_att is not None and ppda_def is not None) else None

        metrics = {
            "xg": _safe_float(row.get("xG")),
            "npxg": _safe_float(row.get("npxG")),
            "deep": _safe_float(row.get("deep")),
            "xpts": _safe_float(row.get("xpts")),
            "ppda": ppda_val,
        }
        for m_name, m_val in metrics.items():
            if m_val is not None:
                stat_rows.append(
                    {
                        "event_id": best_ev_id,
                        "participant_id": part.id,
                        "side": side_label,
                        "category": "xg",
                        "metric_name": m_name,
                        "metric_value": m_val,
                        "source": "understat_hf",
                    }
                )

    stats_written = bulk_upsert_event_stats(session, stat_rows)
    session.commit()
    return {
        "source": "understat_hf_fallback",
        "matched_team_rows": matched_rows,
        "unmatched_team_rows": unmatched_rows,
        "stats_written": stats_written,
        "leagues_in_hf": sorted(df["league"].dropna().unique().tolist()),
        "unmapped_teams": sorted(unmapped_teams),
    }


def ingest_understat(
    session: Session,
    start_season: int,
    end_season: int,
    refresh_current: bool = True,
) -> dict[str, Any]:
    """Enriquece eventos de SQLite con xG, npxG, PPDA, deep y xPTS desde Understat (o fallback HF)."""
    sport, leagues = _get_football_leagues(session)
    cache_dir = FOOTBALL_RAW_DIR / "understat"
    cache_dir.mkdir(parents=True, exist_ok=True)
    http = _http_session()

    participants_by_name: dict[str, Participant] = {
        p.canonical_name: p
        for p in session.scalars(select(Participant).where(Participant.sport_id == sport.id))
    }

    # Sonda rápida para detectar si understat.com está en mantenimiento
    understat_up = False
    try:
        probe = http.get("https://understat.com/league/EPL/2024", timeout=10)
        understat_up = (
            probe.status_code == 200
            and "come back soon" not in probe.text.lower()
            and ("datesData" in probe.text or "teamsData" in probe.text)
        )
    except requests.RequestException:
        understat_up = False

    if not understat_up:
        logger.warning(
            "Understat.com en mantenimiento o no disponible. Usando espejo abierto de Hugging Face..."
        )
        return _ingest_understat_from_hf(
            session, sport, leagues, participants_by_name, cache_dir, http
        )

    matched_events = 0
    unmatched_events = 0
    stats_written = 0
    unmapped_teams: set[str] = set()
    seasons_loaded = 0

    for league in leagues:
        us_name = (league.metadata_json or {}).get("understat_name")
        if not us_name:
            continue

        for year in range(start_season, end_season + 1):
            season_str = _season_label(year)
            payload = _fetch_understat_league_season(
                http, us_name, year, cache_dir, force_refresh=(refresh_current and year >= end_season - 1)
            )
            if not payload:
                continue

            dates_data = payload.get("datesData") or []
            teams_data = payload.get("teamsData") or {}
            if not dates_data:
                continue
            seasons_loaded += 1

            # Indexar historial por equipo y fecha desde teamsData: (canonical_team, date_str, h_a) -> hist_row
            team_hist_index: dict[tuple[str, str, str], dict[str, Any]] = {}
            for _tid, tinfo in teams_data.items():
                raw_title = tinfo.get("title", "")
                canon = canonical_team_name(raw_title)
                if resolve_club(raw_title) is None:
                    unmapped_teams.add(raw_title)
                for hrow in tinfo.get("history", []):
                    d_str = str(hrow.get("date", ""))[:10]
                    ha = str(hrow.get("h_a", "")).lower()
                    team_hist_index[(canon, d_str, ha)] = hrow

            # Cargar eventos de esta liga y temporada agrupados por (home_id, away_id)
            events_in_season = list(
                session.scalars(
                    select(Event).where(Event.league_id == league.id, Event.season == season_str)
                )
            )
            events_by_pair: dict[tuple[int, int], list[Event]] = {}
            for ev in events_in_season:
                events_by_pair.setdefault((ev.home_id, ev.away_id), []).append(ev)

            stat_rows: list[dict[str, Any]] = []
            for m in dates_data:
                if not m.get("isResult"):
                    continue
                h_raw = (m.get("h") or {}).get("title", "")
                a_raw = (m.get("a") or {}).get("title", "")
                h_canon = canonical_team_name(h_raw)
                a_canon = canonical_team_name(a_raw)
                if resolve_club(h_raw) is None:
                    unmapped_teams.add(h_raw)
                if resolve_club(a_raw) is None:
                    unmapped_teams.add(a_raw)

                h_part = participants_by_name.get(h_canon)
                a_part = participants_by_name.get(a_canon)
                if h_part is None or a_part is None:
                    unmatched_events += 1
                    continue

                dt_raw = str(m.get("datetime", "")).strip()
                try:
                    us_dt = datetime.strptime(dt_raw, "%Y-%m-%d %H:%M:%S").replace(
                        tzinfo=timezone.utc
                    )
                except ValueError:
                    unmatched_events += 1
                    continue

                candidates = events_by_pair.get((h_part.id, a_part.id), [])
                best_ev: Event | None = None
                for cand in candidates:
                    if abs((cand.event_date - us_dt.date()).days) <= 3:
                        best_ev = cand
                        break
                if best_ev is None and len(candidates) == 1:
                    best_ev = candidates[0]

                if best_ev is None:
                    unmatched_events += 1
                    continue

                matched_events += 1
                best_ev.event_datetime_utc = us_dt
                ext = dict(best_ev.external_ids_json or {})
                ext["understat_id"] = str(m.get("id"))
                best_ev.external_ids_json = ext

                # xG desde datesData
                xg_h = _safe_float((m.get("xG") or {}).get("h"))
                xg_a = _safe_float((m.get("xG") or {}).get("a"))
                if xg_h is not None:
                    stat_rows.append(
                        {
                            "event_id": best_ev.id,
                            "participant_id": h_part.id,
                            "side": "home",
                            "category": "xg",
                            "metric_name": "xg",
                            "metric_value": xg_h,
                            "source": "understat",
                        }
                    )
                if xg_a is not None:
                    stat_rows.append(
                        {
                            "event_id": best_ev.id,
                            "participant_id": a_part.id,
                            "side": "away",
                            "category": "xg",
                            "metric_name": "xg",
                            "metric_value": xg_a,
                            "source": "understat",
                        }
                    )

                # npxG, PPDA, deep, xPTS desde teamsData
                d_str = us_dt.strftime("%Y-%m-%d")
                for side_label, part_obj, canon_name, ha_flag in (
                    ("home", h_part, h_canon, "h"),
                    ("away", a_part, a_canon, "a"),
                ):
                    hrow = team_hist_index.get((canon_name, d_str, ha_flag))
                    if not hrow:
                        continue
                    extras = {
                        "npxg": _safe_float(hrow.get("npxG")),
                        "deep": _safe_float(hrow.get("deep")),
                        "xpts": _safe_float(hrow.get("xpts")),
                        "ppda": _compute_ppda(hrow.get("ppda")),
                    }
                    for m_name, m_val in extras.items():
                        if m_val is not None:
                            stat_rows.append(
                                {
                                    "event_id": best_ev.id,
                                    "participant_id": part_obj.id,
                                    "side": side_label,
                                    "category": "xg",
                                    "metric_name": m_name,
                                    "metric_value": m_val,
                                    "source": "understat",
                                }
                            )

            stats_written += bulk_upsert_event_stats(session, stat_rows)
            session.commit()

    return {
        "source": "understat",
        "seasons_loaded": seasons_loaded,
        "matched_events": matched_events,
        "unmatched_events": unmatched_events,
        "stats_written": stats_written,
        "unmapped_teams": sorted(unmapped_teams),
    }


# ==============================================================================
# 3. CLUBELO (Elo histórico diario pre-partido)
# ==============================================================================

def _load_clubelo_series(
    http: requests.Session,
    clubelo_name: str,
    cache_dir: Path,
    force_refresh: bool = False,
) -> pd.DataFrame | None:
    csv_path = cache_dir / f"{clubelo_name}.csv"
    if not csv_path.exists() or force_refresh:
        url = f"http://api.clubelo.com/{clubelo_name}"
        resp = http.get(url, timeout=30)
        if resp.status_code != 200 or "Elo" not in resp.text[:200]:
            logger.warning("ClubElo sin datos para %s (HTTP %s)", clubelo_name, resp.status_code)
            return None
        csv_path.write_text(resp.text, encoding="utf-8")
        time.sleep(0.15)

    df = pd.read_csv(csv_path)
    if df.empty or not {"From", "To", "Elo"}.issubset(df.columns):
        return None
    df["From"] = pd.to_datetime(df["From"]).dt.date
    df["To"] = pd.to_datetime(df["To"]).dt.date
    df = df.sort_values("From").reset_index(drop=True)
    return df


def _lookup_elo_pre_match(df: pd.DataFrame, match_date: date) -> float | None:
    """Retorna el Elo vigente ANTES del inicio del partido (cero fuga temporal).

    En ClubElo, el ajuste tras un partido jugado en fecha D comienza en From = D+1,
    por lo que el intervalo From <= D <= To corresponde exactamente al Elo pre-partido.
    """
    mask = (df["From"] <= match_date) & (df["To"] >= match_date)
    hits = df.loc[mask, "Elo"]
    if not hits.empty:
        return _safe_float(hits.iloc[-1])
    # Fallback estricto al último rating anterior a la fecha del partido
    prior = df.loc[df["From"] < match_date, "Elo"]
    if not prior.empty:
        return _safe_float(prior.iloc[-1])
    return None


ELO_BASE_RATING = 1500.0
ELO_PROMOTED_PRIOR = 1410.0
ELO_PROMOTED_FLOOR = 1360.0
ELO_SEASON_RETAIN = 0.75


def _resolve_team_season_elo(
    pid: int,
    ratings: dict[int, float],
    curr_season_teams: set[int],
    prev_season_teams: set[int],
    season_idx: int,
) -> float:
    """Resuelve el Elo pre-partido de un club aplicando prior de recién ascendido si estuvo ausente."""
    if pid not in curr_season_teams:
        if season_idx == 0:
            ratings.setdefault(pid, ELO_BASE_RATING)
        elif pid not in prev_season_teams:
            # Recién ascendido o ausente >= 1 temporada: evitar premio artificial hacia 1500
            if pid in ratings:
                ratings[pid] = max(ELO_PROMOTED_FLOOR, min(ratings[pid], ELO_PROMOTED_PRIOR))
            else:
                ratings[pid] = ELO_PROMOTED_PRIOR
        else:
            ratings.setdefault(pid, ELO_BASE_RATING)
        curr_season_teams.add(pid)
    return ratings[pid]


def _step_league_elo(
    finished_events: list[Event],
) -> tuple[dict[int, float], set[int], set[int], int, str | None, list[dict[str, Any]]]:
    """Itera cronológicamente los partidos finalizados de una liga calculando Elo estrictamente pre-partido."""
    ratings: dict[int, float] = {}
    prev_season_teams: set[int] = set()
    curr_season_teams: set[int] = set()
    season_idx = 0
    last_season: str | None = None
    stat_rows: list[dict[str, Any]] = []

    for ev in finished_events:
        if last_season is not None and ev.season != last_season:
            prev_season_teams = set(curr_season_teams)
            curr_season_teams.clear()
            season_idx += 1
            # Regresión 25% hacia 1500 SOLO para clubes que compitieron en la temporada inmediata anterior
            for pid in prev_season_teams:
                ratings[pid] = (
                    ELO_SEASON_RETAIN * ratings[pid] + (1.0 - ELO_SEASON_RETAIN) * ELO_BASE_RATING
                )
        last_season = ev.season

        r_home = _resolve_team_season_elo(
            ev.home_id, ratings, curr_season_teams, prev_season_teams, season_idx
        )
        r_away = _resolve_team_season_elo(
            ev.away_id, ratings, curr_season_teams, prev_season_teams, season_idx
        )

        # Guardar estrictamente ANTES de aplicar el resultado del partido
        stat_rows.append(
            {
                "event_id": ev.id,
                "participant_id": ev.home_id,
                "side": "home",
                "category": "rating",
                "metric_name": "elo_pre",
                "metric_value": round(r_home, 2),
                "source": "local_elo",
            }
        )
        stat_rows.append(
            {
                "event_id": ev.id,
                "participant_id": ev.away_id,
                "side": "away",
                "category": "rating",
                "metric_name": "elo_pre",
                "metric_value": round(r_away, 2),
                "source": "local_elo",
            }
        )

        # Actualizar Elo después del partido
        hfa = 65.0
        expected_home = 1.0 / (1.0 + 10.0 ** ((r_away - (r_home + hfa)) / 400.0))
        if ev.home_score > ev.away_score:
            actual_home = 1.0
        elif ev.home_score == ev.away_score:
            actual_home = 0.5
        else:
            actual_home = 0.0

        gd = abs(ev.home_score - ev.away_score)
        if gd <= 1:
            g_mult = 1.0
        elif gd == 2:
            g_mult = 1.5
        else:
            g_mult = (11.0 + gd) / 8.0

        delta = 20.0 * g_mult * (actual_home - expected_home)
        ratings[ev.home_id] = r_home + delta
        ratings[ev.away_id] = r_away - delta

    return ratings, curr_season_teams, prev_season_teams, season_idx, last_season, stat_rows


def compute_local_elo(session: Session) -> dict[str, Any]:
    """Calcula Elo histórico diario estrictamente pre-partido desde los resultados en SQLite.

    Usa fórmula estándar de fútbol con ventaja de localía (+65), ajuste por margen de gol,
    regresión del 25 % hacia la media (1500) solo para clubes activos la temporada previa,
    y prior realista de recién ascendido (1410) para debutantes o clubes ausentes >=1 temporada.
    """
    sport, leagues = _get_football_leagues(session)
    stat_rows: list[dict[str, Any]] = []
    matched_sides = 0

    for league in leagues:
        events = list(
            session.scalars(
                select(Event)
                .where(
                    Event.league_id == league.id,
                    Event.home_score.is_not(None),
                    Event.away_score.is_not(None),
                )
                .order_by(Event.event_date, Event.id)
            )
        )
        _, _, _, _, _, league_rows = _step_league_elo(events)
        stat_rows.extend(league_rows)
        matched_sides += len(league_rows)

    stats_written = bulk_upsert_event_stats(session, stat_rows)
    session.commit()
    return {
        "source": "local_elo",
        "matched_event_sides": matched_sides,
        "stats_written": stats_written,
    }


def ingest_clubelo(
    session: Session,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Descarga series históricas de ClubElo por club; si no responde, cae a local_elo."""
    sport, _ = _get_football_leagues(session)
    cache_dir = FOOTBALL_RAW_DIR / "clubelo"
    cache_dir.mkdir(parents=True, exist_ok=True)
    http = _http_session()

    # Sonda rápida de conectividad para no acumular timeouts si api.clubelo.com está caída
    has_cache = any(cache_dir.glob("*.csv"))
    clubelo_reachable = False
    if not has_cache or force_refresh:
        try:
            probe = http.get("http://api.clubelo.com/Arsenal", timeout=5)
            clubelo_reachable = probe.status_code == 200 and "Elo" in probe.text[:200]
        except requests.RequestException:
            clubelo_reachable = False

    if not clubelo_reachable and not has_cache:
        logger.warning(
            "api.clubelo.com no respondió (timeout). Calculando Elo local pre-partido determinista..."
        )
        local_res = compute_local_elo(session)
        local_res["fallback_reason"] = "api.clubelo.com unreachable"
        return local_res

    participants = list(
        session.scalars(select(Participant).where(Participant.sport_id == sport.id))
    )
    elo_frames: dict[int, pd.DataFrame] = {}
    missing_clubs: list[str] = []

    for part in participants:
        club = CLUB_BY_CANONICAL.get(part.canonical_name)
        ce_name = club.clubelo if club is not None else re.sub(r"[^A-Za-z0-9]", "", part.canonical_name)
        df = _load_clubelo_series(http, ce_name, cache_dir, force_refresh=force_refresh)
        if df is not None:
            elo_frames[part.id] = df
        else:
            missing_clubs.append(part.canonical_name)

    events = list(
        session.scalars(
            select(Event).where(Event.sport_id == sport.id).order_by(Event.event_date)
        )
    )
    stat_rows: list[dict[str, Any]] = []
    matched_sides = 0
    for ev in events:
        for side_label, pid in (("home", ev.home_id), ("away", ev.away_id)):
            df = elo_frames.get(pid)
            if df is None:
                continue
            val = _lookup_elo_pre_match(df, ev.event_date)
            if val is not None:
                matched_sides += 1
                stat_rows.append(
                    {
                        "event_id": ev.id,
                        "participant_id": pid,
                        "side": side_label,
                        "category": "rating",
                        "metric_name": "elo_pre",
                        "metric_value": val,
                        "source": "clubelo",
                    }
                )

    stats_written = bulk_upsert_event_stats(session, stat_rows)
    session.commit()

    return {
        "source": "clubelo",
        "clubs_loaded": len(elo_frames),
        "missing_clubs": sorted(missing_clubs),
        "matched_event_sides": matched_sides,
        "stats_written": stats_written,
    }


# ==============================================================================
# 4. PRÓXIMOS PARTIDOS (FIXTURES FUTUROS VÍA ESPN PUBLIC API — $0)
# ==============================================================================

_ALLOWED_LOGO_PREFIXES = (
    "https://a.espncdn.com/",
    "https://a1.espncdn.com/",
    "https://s.espncdn.com/",
)


def _is_safe_logo_url(url: str | None) -> bool:
    if not isinstance(url, str):
        return False
    u = url.strip()
    return any(u.startswith(pref) for pref in _ALLOWED_LOGO_PREFIXES)


def _attach_participant_logo(
    part: Participant,
    logo_url: str | None,
    espn_team_id: str | None = None,
) -> bool:
    """Guarda `logo_url` verificado de ESPN en `Participant.metadata_json` si aporta o actualiza valor."""
    if not _is_safe_logo_url(logo_url):
        return False
    meta = dict(part.metadata_json or {})
    changed = False
    clean_url = str(logo_url).strip()
    if meta.get("logo_url") != clean_url:
        meta["logo_url"] = clean_url
        changed = True
    if espn_team_id and meta.get("espn_team_id") != str(espn_team_id):
        meta["espn_team_id"] = str(espn_team_id)
        changed = True
    if changed:
        part.metadata_json = meta
    return changed


def sync_team_logos_espn(session: Session) -> dict[str, Any]:
    """Sincroniza escudos oficiales 500x500 PNG ($0) desde ESPN Teams API para las 4 ligas."""
    sport, leagues = _get_football_leagues(session)
    http = _http_session()
    participants_by_name: dict[str, Participant] = {
        p.canonical_name: p
        for p in session.scalars(select(Participant).where(Participant.sport_id == sport.id))
    }
    updated = 0
    matched = 0
    by_league: dict[str, int] = {}

    for league in leagues:
        espn_slug = (league.metadata_json or {}).get("espn_slug")
        if not espn_slug:
            continue
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slug}/teams"
        try:
            resp = http.get(url, params={"limit": 100}, timeout=15)
        except requests.RequestException as exc:
            logger.warning("ESPN teams logos %s falló: %s", espn_slug, exc)
            continue
        if resp.status_code != 200:
            continue
        payload = resp.json()
        teams_list = (
            ((payload.get("sports") or [{}])[0].get("leagues") or [{}])[0].get("teams")
            or []
        )
        lg_matched = 0
        for item in teams_list:
            t = item.get("team") or {}
            raw_name = str(t.get("displayName") or t.get("name") or "").strip()
            if not raw_name:
                continue
            logos = t.get("logos") or []
            logo_href = logos[0].get("href") if logos and isinstance(logos[0], dict) else None
            if not logo_href:
                logo_href = t.get("logo")
            canon = canonical_team_name(raw_name)
            part = participants_by_name.get(canon)
            if part is None:
                continue
            if _is_safe_logo_url(logo_href):
                matched += 1
                lg_matched += 1
                if _attach_participant_logo(part, logo_href, str(t.get("id") or "")):
                    updated += 1
        by_league[league.name] = lg_matched
        time.sleep(0.1)

    if updated > 0:
        session.commit()
    return {
        "source": "espn_team_logos",
        "matched": matched,
        "updated": updated,
        "by_league": by_league,
    }


def ingest_upcoming_fixtures_espn(
    session: Session,
    days_ahead: int = 7,
) -> dict[str, Any]:
    """Descarga los partidos próximos (status='scheduled') de las 4 ligas desde ESPN API ($0).

    También asigna el `elo_pre` vigente (último Elo post-partido real) para cada participante.
    """
    sport, leagues = _get_football_leagues(session)
    http = _http_session()
    today = datetime.now(timezone.utc).date()
    _, current_start = get_default_season_bounds()
    current_season = _season_label(current_start)

    participant_cache: dict[str, Participant] = {
        p.canonical_name: p
        for p in session.scalars(select(Participant).where(Participant.sport_id == sport.id))
    }
    unmapped: set[str] = set()
    inserted = 0
    updated = 0
    by_league_counts: dict[str, int] = {}

    for league in leagues:
        espn_slug = (league.metadata_json or {}).get("espn_slug")
        if not espn_slug:
            continue

        # Precargar eventos de la temporada actual para deduplicación segura
        season_events = list(
            session.scalars(
                select(Event).where(Event.league_id == league.id, Event.season == current_season)
            )
        )
        existing_events = {
            (ev.event_date, ev.home_id, ev.away_id): ev for ev in season_events
        }
        existing_by_espn_id = {
            str((ev.external_ids_json or {}).get("espn_id")): ev
            for ev in season_events
            if (ev.external_ids_json or {}).get("espn_id")
        }
        # También mapear por par (home_id, away_id) para fixtures reprogramados +-3 días
        existing_by_pair: dict[tuple[int, int], list[Event]] = {}
        for ev in season_events:
            existing_by_pair.setdefault((ev.home_id, ev.away_id), []).append(ev)

        seen_espn_ids: set[str] = set()
        lg_count = 0
        for d_off in range(days_ahead + 1):
            day_str = (today + timedelta(days=d_off)).strftime("%Y%m%d")
            url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slug}/scoreboard"
            try:
                resp = http.get(url, params={"dates": day_str}, timeout=15)
            except requests.RequestException as exc:
                logger.warning("ESPN %s %s falló: %s", espn_slug, day_str, exc)
                continue
            if resp.status_code != 200:
                continue

            for ev_json in resp.json().get("events", []):
                espn_id = str(ev_json.get("id", ""))
                if not espn_id or espn_id in seen_espn_ids:
                    continue
                comps = ev_json.get("competitions") or []
                if not comps:
                    continue
                comp = comps[0]
                state = ((comp.get("status") or {}).get("type") or {}).get("state", "")
                if state != "pre":
                    continue
                seen_espn_ids.add(espn_id)

                competitors_map = {
                    c.get("homeAway"): (c.get("team") or {})
                    for c in (comp.get("competitors") or [])
                }
                h_team = competitors_map.get("home") or {}
                a_team = competitors_map.get("away") or {}
                h_raw = str(h_team.get("displayName", ""))
                a_raw = str(a_team.get("displayName", ""))
                if not h_raw or not a_raw:
                    continue

                dt_raw = str(ev_json.get("date", "")).replace("Z", "+00:00")
                try:
                    ev_dt = datetime.fromisoformat(dt_raw).astimezone(timezone.utc)
                except ValueError:
                    continue
                ev_date = ev_dt.date()

                home_part = _ensure_club_participant(
                    session, sport.id, h_raw, "espn", league.country, participant_cache, unmapped
                )
                away_part = _ensure_club_participant(
                    session, sport.id, a_raw, "espn", league.country, participant_cache, unmapped
                )
                _attach_participant_logo(home_part, h_team.get("logo"), str(h_team.get("id") or ""))
                _attach_participant_logo(away_part, a_team.get("logo"), str(a_team.get("id") or ""))

                ev = existing_by_espn_id.get(espn_id) or existing_events.get(
                    (ev_date, home_part.id, away_part.id)
                )
                if ev is None:
                    # Revisar si existía como scheduled con diferencia <= 2 días
                    for cand in existing_by_pair.get((home_part.id, away_part.id), []):
                        if cand.status == "scheduled" and abs((cand.event_date - ev_date).days) <= 2:
                            ev = cand
                            break

                if ev is None:
                    ev = Event(
                        sport_id=sport.id,
                        league_id=league.id,
                        season=current_season,
                        event_date=ev_date,
                        event_datetime_utc=ev_dt,
                        home_id=home_part.id,
                        away_id=away_part.id,
                        status="scheduled",
                        external_ids_json={"espn_id": espn_id},
                    )
                    session.add(ev)
                    session.flush()
                    existing_events[(ev_date, home_part.id, away_part.id)] = ev
                    existing_by_espn_id[espn_id] = ev
                    existing_by_pair.setdefault((home_part.id, away_part.id), []).append(ev)
                    inserted += 1
                else:
                    if ev.status == "scheduled":
                        ev.event_date = ev_date
                        ev.event_datetime_utc = ev_dt
                    ext = dict(ev.external_ids_json or {})
                    ext["espn_id"] = espn_id
                    ev.external_ids_json = ext
                    updated += 1
                lg_count += 1
            time.sleep(0.15)
        by_league_counts[league.name] = lg_count

    session.commit()
    # Si algún participante con partido programado aún no tiene escudo ESPN, sincronizar escudos ($0)
    missing_logo_sched = session.scalars(
        select(Participant)
        .where(
            Participant.sport_id == sport.id,
            Participant.id.in_(
                select(Event.home_id).where(Event.sport_id == sport.id, Event.status == "scheduled")
            )
            | Participant.id.in_(
                select(Event.away_id).where(Event.sport_id == sport.id, Event.status == "scheduled")
            ),
        )
    ).all()
    if any(not (p.metadata_json or {}).get("logo_url") for p in missing_logo_sched):
        sync_team_logos_espn(session)
    # Recalcular Elo local incluyendo asignar `elo_pre` vigente a los eventos scheduled
    _assign_elo_to_scheduled_events(session)

    return {
        "source": "espn_upcoming_fixtures",
        "days_ahead": days_ahead,
        "fixtures_inserted": inserted,
        "fixtures_updated": updated,
        "by_league": by_league_counts,
        "unmapped_teams": sorted(unmapped),
    }


def _assign_elo_to_scheduled_events(session: Session) -> int:
    """Asigna el Elo vigente actual (post último partido finalizado) a eventos scheduled."""
    sport, leagues = _get_football_leagues(session)
    stat_rows: list[dict[str, Any]] = []

    for league in leagues:
        finished = list(
            session.scalars(
                select(Event)
                .where(
                    Event.league_id == league.id,
                    Event.home_score.is_not(None),
                    Event.away_score.is_not(None),
                )
                .order_by(Event.event_date, Event.id)
            )
        )
        ratings, curr_season_teams, prev_season_teams, season_idx, last_season, _ = _step_league_elo(
            finished
        )

        scheduled = list(
            session.scalars(
                select(Event)
                .where(Event.league_id == league.id, Event.status == "scheduled")
                .order_by(Event.event_date, Event.id)
            )
        )
        regressed_for_season: str | None = None
        for ev in scheduled:
            if last_season is not None and ev.season != last_season and regressed_for_season != ev.season:
                prev_season_teams = set(curr_season_teams)
                curr_season_teams.clear()
                season_idx += 1
                for pid in prev_season_teams:
                    ratings[pid] = (
                        ELO_SEASON_RETAIN * ratings[pid] + (1.0 - ELO_SEASON_RETAIN) * ELO_BASE_RATING
                    )
                regressed_for_season = ev.season
            r_h = _resolve_team_season_elo(
                ev.home_id, ratings, curr_season_teams, prev_season_teams, season_idx
            )
            r_a = _resolve_team_season_elo(
                ev.away_id, ratings, curr_season_teams, prev_season_teams, season_idx
            )
            stat_rows.append(
                {
                    "event_id": ev.id,
                    "participant_id": ev.home_id,
                    "side": "home",
                    "category": "rating",
                    "metric_name": "elo_pre",
                    "metric_value": round(r_h, 2),
                    "source": "local_elo",
                }
            )
            stat_rows.append(
                {
                    "event_id": ev.id,
                    "participant_id": ev.away_id,
                    "side": "away",
                    "category": "rating",
                    "metric_name": "elo_pre",
                    "metric_value": round(r_a, 2),
                    "source": "local_elo",
                }
            )

    written = bulk_upsert_event_stats(session, stat_rows)
    session.commit()
    return written


def sync_finished_scores_espn(
    session: Session,
    *,
    days_back: int = 5,
    timeout: int = 12,
) -> dict[str, Any]:
    """Actualiza resultados finales de eventos scheduled recientes usando ESPN Scoreboard ($0)."""
    sport, leagues = _get_football_leagues(session)
    http = _http_session()
    today = datetime.now(timezone.utc).date()

    pending_events = list(
        session.scalars(
            select(Event).where(
                Event.sport_id == sport.id,
                Event.status == "scheduled",
                Event.event_date <= today,
                Event.event_date >= today - timedelta(days=days_back),
            )
        )
    )
    if not pending_events:
        return {"checked_events": 0, "updated_to_finished": 0, "by_league": {}}

    by_espn_id: dict[str, Event] = {}
    by_key: dict[tuple[int, date, int, int], Event] = {}
    for ev in pending_events:
        eid = (ev.external_ids_json or {}).get("espn_id")
        if eid:
            by_espn_id[str(eid)] = ev
        by_key[(ev.league_id, ev.event_date, ev.home_id, ev.away_id)] = ev

    participants_by_name: dict[str, Participant] = {
        p.canonical_name: p
        for p in session.scalars(select(Participant).where(Participant.sport_id == sport.id))
    }

    updated = 0
    by_league: dict[str, int] = {}

    for league in leagues:
        espn_slug = (league.metadata_json or {}).get("espn_slug")
        if not espn_slug:
            continue
        league_dates = sorted({ev.event_date for ev in pending_events if ev.league_id == league.id})
        for d in league_dates:
            url = (
                f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_slug}/scoreboard"
                f"?dates={d.strftime('%Y%m%d')}"
            )
            try:
                resp = http.get(url, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:  # noqa: BLE001
                logger.warning("ESPN scoreboard falló para %s %s: %s", league.name, d, exc)
                continue

            for item in payload.get("events", []):
                comps = item.get("competitions") or []
                if not comps:
                    continue
                comp = comps[0]
                status_obj = (comp.get("status") or {}).get("type") or {}
                status_name = str(status_obj.get("name") or "").upper()
                if "POSTPONED" in status_name or "CANCEL" in status_name:
                    target_ev = by_espn_id.get(str(item.get("id") or ""))
                    if target_ev is not None and target_ev.status == "scheduled":
                        target_ev.status = "cancelled" if "CANCEL" in status_name else "postponed"
                    continue
                if not status_obj.get("completed"):
                    continue

                competitors = comp.get("competitors") or []
                home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
                away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
                if not home_c or not away_c:
                    continue

                h_score = _safe_int(home_c.get("score"))
                a_score = _safe_int(away_c.get("score"))
                if h_score is None or a_score is None:
                    continue

                target_ev = by_espn_id.get(str(item.get("id") or ""))
                if target_ev is None:
                    h_canon = canonical_team_name((home_c.get("team") or {}).get("displayName", ""))
                    a_canon = canonical_team_name((away_c.get("team") or {}).get("displayName", ""))
                    hp = participants_by_name.get(h_canon)
                    ap = participants_by_name.get(a_canon)
                    if hp and ap:
                        target_ev = by_key.get((league.id, d, hp.id, ap.id))
                if target_ev is None or target_ev.status == "finished":
                    continue

                target_ev.status = "finished"
                target_ev.home_score = h_score
                target_ev.away_score = a_score
                updated += 1
                by_league[league.name] = by_league.get(league.name, 0) + 1

    if updated > 0:
        session.commit()
    return {
        "checked_events": len(pending_events),
        "updated_to_finished": updated,
        "by_league": by_league,
    }


# ==============================================================================
# AUDITORÍA DE INTEGRIDAD EN SQLITE
# ==============================================================================

def audit_football_database(session: Session) -> dict[str, Any]:
    """Genera resumen verificable de cobertura por liga, temporada y fuente."""
    sport, leagues = _get_football_leagues(session)
    total_events = session.scalar(
        select(func.count(Event.id)).where(Event.sport_id == sport.id)
    ) or 0
    total_participants = session.scalar(
        select(func.count(Participant.id)).where(Participant.sport_id == sport.id)
    ) or 0

    by_league: list[dict[str, Any]] = []
    for lg in leagues:
        n_ev = session.scalar(select(func.count(Event.id)).where(Event.league_id == lg.id)) or 0
        min_d = session.scalar(select(func.min(Event.event_date)).where(Event.league_id == lg.id))
        max_d = session.scalar(select(func.max(Event.event_date)).where(Event.league_id == lg.id))
        n_xg = (
            session.scalar(
                select(func.count(func.distinct(EventStat.event_id)))
                .join(Event, Event.id == EventStat.event_id)
                .where(Event.league_id == lg.id, EventStat.metric_name == "npxg")
            )
            or 0
        )
        n_elo = (
            session.scalar(
                select(func.count(func.distinct(EventStat.event_id)))
                .join(Event, Event.id == EventStat.event_id)
                .where(Event.league_id == lg.id, EventStat.metric_name == "elo_pre")
            )
            or 0
        )
        by_league.append(
            {
                "league": lg.name,
                "events": n_ev,
                "date_range": f"{min_d} .. {max_d}" if min_d else "N/A",
                "xg_coverage_pct": round(100.0 * n_xg / n_ev, 1) if n_ev else 0.0,
                "elo_coverage_pct": round(100.0 * n_elo / n_ev, 1) if n_ev else 0.0,
            }
        )

    return {
        "total_events": total_events,
        "total_participants": total_participants,
        "by_league": by_league,
    }


def get_default_season_bounds() -> tuple[int, int]:
    cfg = get_sports_config()
    start_s = int(cfg["sports"]["football"]["data_sources"]["historical_start_season"])
    today = datetime.now(timezone.utc).date()
    # La temporada europea actual empieza en agosto
    current_start = today.year if today.month >= 8 else today.year - 1
    return start_s, current_start
