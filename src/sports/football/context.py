"""Ingesta y enriquecimiento contextual para Fútbol MVP (Pilares 2, 4, 5 y 6).

Aplica la Escalera A -> B -> C:
- Escalón A (determinista, $0): API oficial de Fantasy Premier League (lesiones,
  sanciones y dudas médicas ya estructuradas) + ingesta de noticias ESPN y RSS BBC/ESPN.
- Escalón B (Pydantic + Guardias + FinOps): extracción JSON estricta de señales desde
  noticias no estructuradas (LaLiga, Bundesliga, Serie A y Premier League).
- Escalón C (RAG local FAISS + TTL): generación de briefs previos al partido con citas
  verificables y abstención explícita cuando falta evidencia vigente.
"""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import requests
from bs4 import BeautifulSoup
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, aliased

from src.core.config import get_sports_config
from src.core.contracts.schemas import ContextStatus, ImpactLevel, SignalType
from src.core.db.models import ContextSignal, Event, EventStat, League, Participant, Sport
from src.core.llm.router import FinOpsLlmRouter
from src.core.rag.store import (
    LocalRagStore,
    RagDocument,
    default_expiry_iso,
    extract_event_context_signals,
    generate_grounded_prematch_brief,
    make_doc_id,
)
from src.core.security.guardrails import strip_html_and_control_chars
from src.sports.football.team_mapping import CLUB_CATALOG, resolve_club

logger = logging.getLogger(__name__)

FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FUTBOLFANTASY_INJURIES_URLS: dict[str, str] = {
    "ESP-La Liga": "https://www.futbolfantasy.com/laliga/lesionados",
    "ITA-Serie A": "https://www.futbolfantasy.com/serie-a/lesionados",
}
LIGAINSIDER_BUNDESLIGA_URL = "https://www.ligainsider.de/bundesliga/verletzte-und-gesperrte-spieler/"
ESPN_NEWS_URL_TMPL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/news"
RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("bbc_football_rss", "https://feeds.bbci.co.uk/sport/football/rss.xml"),
    ("espn_soccer_rss", "https://www.espn.com/espn/rss/soccer/news"),
)
USER_AGENT = "SportsAILab/1.0 (+academic-zero-budget)"

_PERMANENT_EXIT_RE = re.compile(
    r"\b(?:joined|loan|transferred|departed|left the club|contract terminated)\b",
    re.IGNORECASE,
)


def _build_team_match_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Compila patrones con fronteras de palabra evitando falsos positivos en español/inglés/italiano."""
    patterns: list[tuple[str, re.Pattern[str]]] = []
    # Tokens ambiguos como palabras sueltas (preposiciones, palabras comunes o colisiones entre clubes)
    ambiguous_tokens = {
        "inter",
        "real",
        "city",
        "united",
        "athletic",
        "sporting",
        "roma",
        "como",
        "union",
        "forest",
        "wolves",
        "spurs",
        "villa",
        "deportivo",
        "sociedad",
        "racing",
        "milan",
        "palace",
        "albion",
        "rovers",
        "wanderers",
        "hotspur",
        "town",
        "county",
    }
    for club in CLUB_CATALOG:
        terms = [club.canonical, *club.aliases]
        safe_terms: list[str] = []
        for term in terms:
            cleaned = term.strip()
            if len(cleaned) < 4:
                continue
            if cleaned.lower() in ambiguous_tokens:
                continue
            safe_terms.append(r"\b" + re.escape(cleaned) + r"\b")

        if club.canonical == "Inter":
            safe_terms.extend([r"\bInter\s+Milan\b", r"\bInternazionale\b", r"\bFC\s+Inter\b"])
        elif club.canonical == "Milan":
            safe_terms.extend([r"\bAC\s+Milan\b", r"(?<!Inter\s)(?<!Internazionale\s)\bMilan\b"])
        elif club.canonical == "Roma":
            safe_terms.extend([r"\bAS\s+Roma\b", r"\bRoma\b"])
        elif club.canonical == "Como":
            safe_terms.extend(
                [
                    r"\bComo\s+1907\b",
                    r"\bFC\s+Como\b",
                    r"\bComo's\b",
                    r"\bvs\.?\s+Como\b",
                    r"\bComo\s+vs\.?\b",
                ]
            )

        if safe_terms:
            regex = re.compile(r"(?:" + "|".join(dict.fromkeys(safe_terms)) + r")", re.IGNORECASE)
            patterns.append((club.canonical, regex))
    return patterns


_TEAM_PATTERNS = _build_team_match_patterns()


def detect_mentioned_teams(text: str, *, allowed_teams: set[str] | None = None) -> list[str]:
    """Detecta equipos canónicos mencionados explícitamente en un titular o resumen."""
    if not text:
        return []
    found: list[str] = []
    for canonical, pattern in _TEAM_PATTERNS:
        if allowed_teams is not None and canonical not in allowed_teams:
            continue
        if pattern.search(text):
            found.append(canonical)
    return found


@dataclass(slots=True)
class FplPlayerAvailability:
    canonical_team: str
    player_name: str
    status: str  # i=injured, s=suspended, d=doubtful, n=unavailable
    chance_next_round: int | None
    minutes_played: int
    news: str
    news_added_utc: str

    @property
    def signal_type(self) -> str:
        if self.status == "s" or "suspend" in self.news.lower():
            return SignalType.SUSPENSION.value
        return SignalType.INJURY.value

    @property
    def impact_level(self) -> str:
        # Calibración determinista basada en minutos jugados y probabilidad de ausencia
        if self.chance_next_round is not None:
            chance = self.chance_next_round
        elif self.status == "d":
            chance = 50
        else:
            chance = 0
        if self.minutes_played >= 700 and chance <= 25:
            return ImpactLevel.HIGH.value
        if self.minutes_played >= 350 and chance <= 50:
            return ImpactLevel.MEDIUM.value
        if self.minutes_played >= 150:
            return ImpactLevel.LOW.value
        return ImpactLevel.NONE.value


def fetch_fpl_availability(
    timeout: int = 15,
    ttl_hours: int = 24,
) -> tuple[dict[str, list[FplPlayerAvailability]], list[RagDocument]]:
    """Descarga partes médicos oficiales de la Premier League (FPL API, Escalón A)."""
    now = datetime.now(timezone.utc)
    resp = requests.get(
        FPL_BOOTSTRAP_URL,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    resp.raise_for_status()
    data = resp.json()

    team_id_to_canonical: dict[int, str] = {}
    for team in data.get("teams", []):
        raw_name = str(team.get("name") or "")
        club = resolve_club(raw_name)
        if club is not None:
            team_id_to_canonical[int(team["id"])] = club.canonical

    by_team: dict[str, list[FplPlayerAvailability]] = {}
    for el in data.get("elements", []):
        status = str(el.get("status") or "a").lower()
        news = strip_html_and_control_chars(str(el.get("news") or ""))
        if status == "a" or not news:
            continue
        if status == "u" and _PERMANENT_EXIT_RE.search(news):
            continue
        canonical = team_id_to_canonical.get(int(el.get("team", -1)))
        if not canonical:
            continue

        item = FplPlayerAvailability(
            canonical_team=canonical,
            player_name=str(el.get("web_name") or el.get("second_name") or "Unknown"),
            status=status,
            chance_next_round=el.get("chance_of_playing_next_round"),
            minutes_played=int(el.get("minutes") or 0),
            news=news,
            news_added_utc=str(el.get("news_added") or now.isoformat()),
        )
        by_team.setdefault(canonical, []).append(item)

    rag_docs: list[RagDocument] = []
    expires_iso = default_expiry_iso(ttl_hours=ttl_hours, now_utc=now)
    for canonical, items in by_team.items():
        # Ordenar por relevancia deportiva (minutos jugados desc)
        items.sort(key=lambda x: (-x.minutes_played, x.chance_next_round or 0))
        relevant = [i for i in items if i.minutes_played >= 90][:8] or items[:5]
        lines = [
            f"- {i.player_name} ({i.signal_type}, chance={i.chance_next_round}%, mins={i.minutes_played}): {i.news}"
            for i in relevant
        ]
        title = f"Official FPL Medical & Availability Report: {canonical}"
        content = "\n".join(lines)
        rag_docs.append(
            RagDocument(
                doc_id=make_doc_id("fpl_api", FPL_BOOTSTRAP_URL, title, content),
                sport_code="football",
                league_code="ENG-Premier League",
                participants=[canonical],
                source_name="fpl_api",
                source_url=FPL_BOOTSTRAP_URL,
                title=title,
                content=content,
                published_at_utc=now.isoformat(),
                expires_at_utc=expires_iso,
                metadata={"structured_source": True, "player_count": len(relevant)},
            )
        )

    return by_team, rag_docs


@dataclass(slots=True)
class ClubMedicalEntry:
    canonical_team: str
    league_code: str
    player_name: str
    signal_type: str  # injury | suspension
    chance_pct: int | None
    detail: str
    source_name: str
    source_url: str


def fetch_futbolfantasy_injuries(
    league_code: str,
    *,
    timeout: int = 15,
    ttl_hours: int = 24,
) -> tuple[dict[str, list[ClubMedicalEntry]], list[RagDocument]]:
    """Descarga lesionados y dudas de LaLiga o Serie A desde FutbolFantasy (Escalón A)."""
    url = FUTBOLFANTASY_INJURIES_URLS.get(league_code)
    if not url:
        return {}, []

    now = datetime.now(timezone.utc)
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    by_team: dict[str, list[ClubMedicalEntry]] = {}
    for block in soup.select("div.physical-status-widget"):
        hdr = block.select_one("header.v3-widget-header")
        raw_team = strip_html_and_control_chars(hdr.get_text(" ", strip=True)) if hdr else ""
        club = resolve_club(raw_team)
        if club is None:
            continue

        entries: list[ClubMedicalEntry] = []
        for card in block.select(".elemento.lesionado"):
            name_el = card.select_one("a.jugador") or card.select_one(".jugador")
            prob_el = card.select_one("span.probabilidad-widget")
            comm_el = card.select_one("div.comentario")

            card_txt = strip_html_and_control_chars(card.get_text(" ", strip=True))
            if re.search(r"(?<!\bno\s)\bdisponible\s+para\b", card_txt, re.IGNORECASE):
                continue

            player_name = strip_html_and_control_chars(name_el.get_text(" ", strip=True)) if name_el else ""
            if not player_name:
                continue

            prob_txt = strip_html_and_control_chars(prob_el.get_text(" ", strip=True)) if prob_el else ""
            m_prob = re.search(r"(\d{1,3})\s*%", prob_txt)
            chance = int(m_prob.group(1)) if m_prob else None
            if chance is not None and chance >= 95:
                continue

            detail = strip_html_and_control_chars(comm_el.get_text(" ", strip=True)) if comm_el else ""
            if re.search(r"(?<!\bno\s)\b(?:alta\s+médica|disponible)\b", detail, re.IGNORECASE):
                continue
            detail = detail[:180]
            sig_type = (
                SignalType.SUSPENSION.value
                if any(w in detail.lower() for w in ("sancion", "expuls", "tarjetas", "suspens"))
                else SignalType.INJURY.value
            )
            entries.append(
                ClubMedicalEntry(
                    canonical_team=club.canonical,
                    league_code=league_code,
                    player_name=player_name,
                    signal_type=sig_type,
                    chance_pct=chance,
                    detail=detail or "Lesionado / duda médica",
                    source_name="futbolfantasy",
                    source_url=url,
                )
            )
        if entries:
            by_team[club.canonical] = entries

    rag_docs: list[RagDocument] = []
    expires_iso = default_expiry_iso(ttl_hours=ttl_hours, now_utc=now)
    for canonical, entries in by_team.items():
        lines = [
            f"- {e.player_name} ({e.chance_pct if e.chance_pct is not None else '?'}% disponibilidad): {e.detail}"
            for e in entries[:10]
        ]
        title = f"Parte médico oficial/actualizado ({league_code}): {canonical}"
        content = "\n".join(lines)
        rag_docs.append(
            RagDocument(
                doc_id=make_doc_id("futbolfantasy", url, title, content),
                sport_code="football",
                league_code=league_code,
                participants=[canonical],
                source_name="futbolfantasy",
                source_url=url,
                title=title,
                content=content,
                published_at_utc=now.isoformat(),
                expires_at_utc=expires_iso,
                metadata={"structured_source": True, "player_count": len(entries)},
            )
        )
    return by_team, rag_docs


def fetch_ligainsider_bundesliga_injuries(
    *,
    timeout: int = 15,
    ttl_hours: int = 24,
) -> tuple[dict[str, list[ClubMedicalEntry]], list[RagDocument]]:
    """Descarga lesionados y sancionados de Bundesliga desde LigaInsider (Escalón A)."""
    now = datetime.now(timezone.utc)
    resp = requests.get(
        LIGAINSIDER_BUNDESLIGA_URL,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    by_team: dict[str, list[ClubMedicalEntry]] = {}
    for title_div in soup.select("div.leg_table_title"):
        h2 = title_div.find("h2")
        raw_team = strip_html_and_control_chars(h2.get_text(" ", strip=True)) if h2 else ""
        club = resolve_club(raw_team)
        if club is None:
            continue

        table_div = title_div.find_next_sibling("div")
        if table_div is None:
            continue

        entries: list[ClubMedicalEntry] = []
        for row in table_div.select(".leg_column_row"):
            cols = [
                strip_html_and_control_chars(c.get_text(" ", strip=True))
                for c in row.find_all("div", recursive=False)
            ]
            cols = [c for c in cols if c]
            if len(cols) < 2:
                continue
            player_name = cols[0][:80]
            if player_name.lower() in {"spieler", "player"}:
                continue
            reason = " — ".join(cols[1:3])[:180]
            sig_type = (
                SignalType.SUSPENSION.value
                if any(w in reason.lower() for w in ("sperre", "gelb", "rot", "suspend"))
                else SignalType.INJURY.value
            )
            entries.append(
                ClubMedicalEntry(
                    canonical_team=club.canonical,
                    league_code="GER-Bundesliga",
                    player_name=player_name,
                    signal_type=sig_type,
                    chance_pct=0,
                    detail=reason,
                    source_name="ligainsider",
                    source_url=LIGAINSIDER_BUNDESLIGA_URL,
                )
            )
        if entries:
            by_team[club.canonical] = entries

    rag_docs: list[RagDocument] = []
    expires_iso = default_expiry_iso(ttl_hours=ttl_hours, now_utc=now)
    for canonical, entries in by_team.items():
        lines = [f"- {e.player_name} ({e.signal_type}): {e.detail}" for e in entries[:10]]
        title = f"Bundesliga Verletzte & Gesperrte (LigaInsider): {canonical}"
        content = "\n".join(lines)
        rag_docs.append(
            RagDocument(
                doc_id=make_doc_id("ligainsider", LIGAINSIDER_BUNDESLIGA_URL, title, content),
                sport_code="football",
                league_code="GER-Bundesliga",
                participants=[canonical],
                source_name="ligainsider",
                source_url=LIGAINSIDER_BUNDESLIGA_URL,
                title=title,
                content=content,
                published_at_utc=now.isoformat(),
                expires_at_utc=expires_iso,
                metadata={"structured_source": True, "player_count": len(entries)},
            )
        )
    return by_team, rag_docs


def _normalize_iso_date(raw_date: str | None, fallback: datetime) -> str:
    if not raw_date:
        return fallback.isoformat()
    text = raw_date.strip()
    try:
        if text.endswith("Z"):
            return datetime.fromisoformat(text[:-1] + "+00:00").astimezone(timezone.utc).isoformat()
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError):
        return fallback.isoformat()


def fetch_espn_league_news(
    *,
    allowed_teams: set[str] | None = None,
    timeout: int = 12,
    ttl_hours: int = 72,
) -> list[RagDocument]:
    """Descarga noticias vigentes de ESPN para las 4 ligas configuradas con deduplicación por URL."""
    cfg = get_sports_config()
    leagues = cfg["sports"]["football"]["leagues"]
    now = datetime.now(timezone.utc)
    docs_by_key: dict[str, RagDocument] = {}

    for league in leagues:
        slug = league.get("espn_slug")
        league_code = league["code"]
        if not slug:
            continue
        url = ESPN_NEWS_URL_TMPL.format(slug=slug)
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            articles = resp.json().get("articles", [])
        except Exception as exc:  # noqa: BLE001
            logger.warning("No se pudo obtener noticias ESPN para %s: %s", league_code, exc)
            continue

        for art in articles:
            headline = strip_html_and_control_chars(str(art.get("headline") or ""))
            desc = strip_html_and_control_chars(str(art.get("description") or ""))
            if not headline:
                continue
            link_raw = (art.get("links") or {}).get("web", {}).get("href")
            link = str(link_raw).strip() if link_raw else None
            published_iso = _normalize_iso_date(art.get("published"), now)
            pub_dt = min(datetime.fromisoformat(published_iso), now)
            published_iso = pub_dt.isoformat()
            expires_iso = (pub_dt + timedelta(hours=ttl_hours)).isoformat()

            # Detectar equipos por categorías estructuradas de ESPN + mención en texto (respetando allowed_teams)
            teams_found: list[str] = []
            for cat in art.get("categories", []):
                if cat.get("type") == "team":
                    team_desc = (cat.get("team") or {}).get("description") or cat.get("description") or ""
                    club = resolve_club(str(team_desc))
                    if (
                        club is not None
                        and (allowed_teams is None or club.canonical in allowed_teams)
                        and club.canonical not in teams_found
                    ):
                        teams_found.append(club.canonical)
            for t in detect_mentioned_teams(f"{headline} {desc}", allowed_teams=allowed_teams):
                if t not in teams_found:
                    teams_found.append(t)

            if not teams_found:
                continue

            dedup_key = link or f"title:{headline.lower()}"
            existing_doc = docs_by_key.get(dedup_key)
            if existing_doc is not None:
                for t in teams_found:
                    if t not in existing_doc.participants:
                        existing_doc.participants.append(t)
                continue

            body = desc or headline
            docs_by_key[dedup_key] = RagDocument(
                doc_id=make_doc_id(f"espn_{slug}", link, headline, body),
                sport_code="football",
                league_code=league_code,
                participants=teams_found,
                source_name=f"espn_news_{slug}",
                source_url=link,
                title=headline,
                content=body,
                published_at_utc=published_iso,
                expires_at_utc=expires_iso,
                metadata={"structured_source": False},
            )
    return list(docs_by_key.values())


def fetch_rss_football_news(
    *,
    allowed_teams: set[str] | None = None,
    timeout: int = 12,
    ttl_hours: int = 72,
) -> list[RagDocument]:
    """Descarga titulares RSS de BBC Football y ESPN Soccer filtrados a equipos MVP."""
    now = datetime.now(timezone.utc)
    docs: list[RagDocument] = []
    seen_urls: set[str] = set()

    for source_name, feed_url in RSS_FEEDS:
        try:
            resp = requests.get(feed_url, timeout=timeout, headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").lower()
            raw_text = (resp.text or "").lstrip()
            if "html" in ctype or raw_text.startswith("<!DOCTYPE html") or "<html" in raw_text[:200].lower():
                logger.info("Feed RSS %s devolvió HTML no parseable como XML; omitiendo.", source_name)
                continue
            root = ET.fromstring(resp.content)
        except Exception as exc:  # noqa: BLE001
            logger.info("Feed RSS %s no disponible (%s); continuando.", source_name, exc)
            continue

        for item in root.findall(".//item")[:40]:
            title = strip_html_and_control_chars(item.findtext("title") or "")
            desc = strip_html_and_control_chars(item.findtext("description") or "")
            link = (item.findtext("link") or "").strip() or None
            pub_raw = item.findtext("pubDate")
            if not title:
                continue
            if link and link in seen_urls:
                continue

            teams = detect_mentioned_teams(f"{title} {desc}", allowed_teams=allowed_teams)
            if not teams:
                continue

            published_iso = _normalize_iso_date(pub_raw, now)
            pub_dt = min(datetime.fromisoformat(published_iso), now)
            published_iso = pub_dt.isoformat()
            expires_iso = (pub_dt + timedelta(hours=ttl_hours)).isoformat()
            if link:
                seen_urls.add(link)

            body = desc or title
            docs.append(
                RagDocument(
                    doc_id=make_doc_id(source_name, link, title, body),
                    sport_code="football",
                    league_code=None,
                    participants=teams,
                    source_name=source_name,
                    source_url=link,
                    title=title,
                    content=body,
                    published_at_utc=published_iso,
                    expires_at_utc=expires_iso,
                    metadata={"structured_source": False},
                )
            )
    return docs


def _load_upcoming_events(
    session: Session,
    *,
    days_ahead: int = 7,
    target_date: date | None = None,
) -> list[dict[str, Any]]:
    """Carga partidos scheduled próximos con su Elo pre-partido promedio para priorización FinOps."""
    home_p = aliased(Participant)
    away_p = aliased(Participant)

    now_utc = datetime.now(timezone.utc)
    today = now_utc.date()
    stmt = (
        select(
            Event.id,
            Event.event_date,
            Event.home_id,
            Event.away_id,
            League.code.label("league_code"),
            League.name.label("league_name"),
            home_p.canonical_name.label("home_name"),
            away_p.canonical_name.label("away_name"),
        )
        .join(Sport, Sport.id == Event.sport_id)
        .join(League, League.id == Event.league_id)
        .join(home_p, home_p.id == Event.home_id)
        .join(away_p, away_p.id == Event.away_id)
        .where(Sport.code == "football", Event.status == "scheduled")
    )
    if target_date is not None:
        stmt = stmt.where(Event.event_date == target_date)
    else:
        stmt = stmt.where(
            Event.event_date >= today,
            Event.event_date <= today + timedelta(days=days_ahead),
            (Event.event_datetime_utc.is_(None)) | (Event.event_datetime_utc > now_utc),
        )
    stmt = stmt.order_by(Event.event_date, Event.id)
    rows = session.execute(stmt).mappings().all()

    event_ids = [int(r["id"]) for r in rows]
    elo_map: dict[int, list[float]] = {}
    if event_ids:
        elo_rows = session.execute(
            select(EventStat.event_id, EventStat.metric_value).where(
                EventStat.event_id.in_(event_ids),
                EventStat.metric_name == "elo_pre",
            )
        ).all()
        for eid, val in elo_rows:
            elo_map.setdefault(int(eid), []).append(float(val))

    events: list[dict[str, Any]] = []
    for r in rows:
        eid = int(r["id"])
        elos = elo_map.get(eid) or [1500.0]
        events.append(
            {
                "event_id": eid,
                "event_date": r["event_date"],
                "home_id": int(r["home_id"]),
                "away_id": int(r["away_id"]),
                "league_code": str(r["league_code"]),
                "league_name": str(r["league_name"]),
                "home_name": str(r["home_name"]),
                "away_name": str(r["away_name"]),
                "avg_elo": sum(elos) / len(elos),
            }
        )
    return events


def _save_fpl_signals_for_event(
    session: Session,
    event: dict[str, Any],
    fpl_by_team: dict[str, list[FplPlayerAvailability]],
    *,
    now_utc: datetime,
    ttl_hours: int = 24,
) -> int:
    """Persiste bajas oficiales de FPL (Escalón A) para un partido de Premier League."""
    if event["league_code"] != "ENG-Premier League":
        return 0

    expires = now_utc + timedelta(hours=ttl_hours)
    inserted = 0

    for side_key, team_name, pid in (
        ("home", event["home_name"], event["home_id"]),
        ("away", event["away_name"], event["away_id"]),
    ):
        items = fpl_by_team.get(team_name) or []
        meaningful = [i for i in items if i.impact_level != ImpactLevel.NONE.value][:6]
        if not meaningful:
            continue

        top_impact = max(
            meaningful,
            key=lambda x: {"low": 1, "medium": 2, "high": 3, "critical": 4}.get(x.impact_level, 0),
        ).impact_level
        susp_count = sum(1 for i in meaningful if i.signal_type == SignalType.SUSPENSION.value)
        main_sig_type = (
            SignalType.SUSPENSION.value
            if susp_count > len(meaningful) / 2
            else SignalType.INJURY.value
        )
        players_txt = "; ".join(
            f"{i.player_name} ({i.chance_next_round}% - {i.news})" for i in meaningful
        )
        summary = f"FPL oficial ({team_name}): {players_txt}"[:500]
        session.add(
            ContextSignal(
                event_id=event["event_id"],
                participant_id=pid,
                signal_type=main_sig_type,
                impact_level=top_impact,
                summary=summary,
                source_url=FPL_BOOTSTRAP_URL,
                extracted_at_utc=now_utc,
                expires_at_utc=expires,
                raw_json={
                    "source": "fpl_api",
                    "side": side_key,
                    "extraction_tier": "A_deterministic",
                    "players": [
                        {
                            "player_name": i.player_name,
                            "status": i.status,
                            "signal_type": i.signal_type,
                            "impact_level": i.impact_level,
                            "chance_next_round": i.chance_next_round,
                            "minutes_played": i.minutes_played,
                            "news": i.news,
                        }
                        for i in meaningful
                    ],
                },
            )
        )
        inserted += 1
    return inserted


def _save_club_medical_signals_for_event(
    session: Session,
    event: dict[str, Any],
    medical_by_team: dict[str, list[ClubMedicalEntry]],
    *,
    now_utc: datetime,
    ttl_hours: int = 24,
) -> int:
    """Persiste bajas médicas estructuradas (FutbolFantasy / LigaInsider) en Escalón A."""
    expires = now_utc + timedelta(hours=ttl_hours)
    inserted = 0

    for side_key, team_name, pid in (
        ("home", event["home_name"], event["home_id"]),
        ("away", event["away_name"], event["away_id"]),
    ):
        entries = medical_by_team.get(team_name) or []
        if not entries:
            continue
        top_entries = entries[:8]
        confirmed_out = sum(
            1 for e in top_entries if e.chance_pct is not None and e.chance_pct <= 25
        )
        unknown_doubt = sum(1 for e in top_entries if e.chance_pct is None or e.chance_pct <= 50)
        impact = (
            ImpactLevel.HIGH.value
            if confirmed_out >= 3
            else (
                ImpactLevel.MEDIUM.value
                if (confirmed_out >= 1 or unknown_doubt >= 3)
                else ImpactLevel.LOW.value
            )
        )
        susp_count = sum(1 for e in top_entries if e.signal_type == SignalType.SUSPENSION.value)
        main_sig_type = (
            SignalType.SUSPENSION.value
            if susp_count > len(top_entries) / 2
            else SignalType.INJURY.value
        )
        source_name = top_entries[0].source_name
        source_url = top_entries[0].source_url
        players_txt = "; ".join(
            f"{e.player_name} ({e.chance_pct if e.chance_pct is not None else '?'}% - {e.detail})"
            for e in top_entries
        )
        summary = f"Parte médico {source_name} ({team_name}): {players_txt}"[:500]
        session.add(
            ContextSignal(
                event_id=event["event_id"],
                participant_id=pid,
                signal_type=main_sig_type,
                impact_level=impact,
                summary=summary,
                source_url=source_url,
                extracted_at_utc=now_utc,
                expires_at_utc=expires,
                raw_json={
                    "source": source_name,
                    "side": side_key,
                    "extraction_tier": "A_deterministic",
                    "players": [
                        {
                            "player_name": e.player_name,
                            "signal_type": e.signal_type,
                            "chance_pct": e.chance_pct,
                            "detail": e.detail,
                        }
                        for e in top_entries
                    ],
                },
            )
        )
        inserted += 1
    return inserted


def enrich_upcoming_football_context(
    session: Session,
    *,
    days_ahead: int = 0,
    llm_days_ahead: int | None = None,
    target_date: date | None = None,
    max_llm_matches: int = 12,
    use_llm: bool = True,
    force_provider: str | None = None,
    rag_store: LocalRagStore | None = None,
    router: FinOpsLlmRouter | None = None,
) -> dict[str, Any]:
    """Ejecuta el pipeline completo del Hito 1.3 (Escalón A sobre `days_ahead`, LLM sobre `llm_days_ahead`)."""
    now = datetime.now(timezone.utc)
    cfg = get_sports_config()
    rag_cfg = cfg.get("rag", {})
    ttl_hours = int(rag_cfg.get("default_ttl_hours", 72))
    top_k = int(rag_cfg.get("top_k", 5))
    min_sim = float(rag_cfg.get("min_similarity", 0.15))

    events = _load_upcoming_events(session, days_ahead=days_ahead, target_date=target_date)
    if not events:
        return {"events_found": 0, "message": "No hay partidos scheduled en el rango indicado."}

    active_teams = {e["home_name"] for e in events} | {e["away_name"] for e in events}
    active_leagues = {e["league_code"] for e in events}

    # 1. Escalón A: Recolección de fuentes gratuitas reales (solo ligas con partido hoy)
    fpl_by_team: dict[str, list[FplPlayerAvailability]] = {}
    fpl_docs: list[RagDocument] = []
    if "ENG-Premier League" in active_leagues:
        try:
            fpl_by_team, fpl_docs = fetch_fpl_availability(ttl_hours=24)
        except Exception as exc:  # noqa: BLE001
            logger.warning("FPL API no disponible: %s", exc)

    medical_by_team: dict[str, list[ClubMedicalEntry]] = {}
    medical_docs: list[RagDocument] = []
    for lcode in ("ESP-La Liga", "ITA-Serie A"):
        if lcode in active_leagues:
            try:
                ff_map, ff_docs = fetch_futbolfantasy_injuries(lcode, ttl_hours=24)
                medical_by_team.update(ff_map)
                medical_docs.extend(ff_docs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("FutbolFantasy %s no disponible: %s", lcode, exc)

    if "GER-Bundesliga" in active_leagues:
        try:
            li_map, li_docs = fetch_ligainsider_bundesliga_injuries(ttl_hours=24)
            medical_by_team.update(li_map)
            medical_docs.extend(li_docs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LigaInsider Bundesliga no disponible: %s", exc)

    espn_docs = fetch_espn_league_news(allowed_teams=active_teams, ttl_hours=ttl_hours)
    rss_docs = fetch_rss_football_news(allowed_teams=active_teams, ttl_hours=ttl_hours)
    all_fresh_docs = fpl_docs + medical_docs + espn_docs + rss_docs

    # 2. Pilar 4: Actualizar índice vectorial local con sanitización y purga TTL
    store = rag_store or LocalRagStore()
    store.load()
    purged = store.purge_expired(now_utc=now)
    index_stats = store.add_documents(all_fresh_docs, now_utc=now)

    # 3. Priorización FinOps y limpieza selectiva por escalón (preservar briefs/LLM en --no-llm)
    llm_router = router or FinOpsLlmRouter()
    llm_horizon_days = days_ahead if llm_days_ahead is None else llm_days_ahead
    llm_cutoff_date = now.date() + timedelta(days=llm_horizon_days)
    llm_eligible_events = (
        [e for e in events if target_date is not None or e["event_date"] <= llm_cutoff_date]
        if use_llm
        else []
    )
    prioritized_events = (
        sorted(llm_eligible_events, key=lambda e: (e["event_date"], -e["avg_elo"]))[:max_llm_matches]
        if use_llm
        else []
    )
    prioritized_ids = {int(ev["event_id"]) for ev in prioritized_events}

    event_ids = [int(e["event_id"]) for e in events]
    existing_sigs = session.scalars(
        select(ContextSignal).where(ContextSignal.event_id.in_(event_ids))
    ).all()
    for sig_row in existing_sigs:
        tier = (sig_row.raw_json or {}).get("extraction_tier")
        if tier in (None, "A_deterministic"):
            session.delete(sig_row)
        elif use_llm and int(sig_row.event_id) in prioritized_ids:
            session.delete(sig_row)
    session.flush()

    fpl_signals_saved = 0
    for ev in events:
        fpl_signals_saved += _save_fpl_signals_for_event(session, ev, fpl_by_team, now_utc=now)
        fpl_signals_saved += _save_club_medical_signals_for_event(
            session, ev, medical_by_team, now_utc=now
        )

    llm_signals_saved = 0
    briefs_ok = 0
    briefs_abstained = 0
    briefs_unavailable = 0
    match_summaries: list[dict[str, Any]] = []

    for idx, ev in enumerate(prioritized_events):
        is_priority = idx < llm_router.max_cloud_matches_per_day
        ev_date_str = str(ev["event_date"])

        # Buscar solo documentos no estructurados (noticias) vigentes para extracción de señales
        hits = store.search(
            f"{ev['home_name']} vs {ev['away_name']} {ev['league_name']} injury suspension news",
            sport_code="football",
            league_code=ev["league_code"],
            participants=[ev["home_name"], ev["away_name"]],
            structured_only=False,
            top_k=top_k,
            min_similarity=min_sim,
            now_utc=now,
        )
        unstructured_docs = [h.document.to_untrusted_dict() for h in hits]

        extracted_count = 0
        extraction_status = ContextStatus.ABSTAINED_NO_EVIDENCE.value
        if unstructured_docs:
            ext_res, _ = extract_event_context_signals(
                home_name=ev["home_name"],
                away_name=ev["away_name"],
                league_name=ev["league_name"],
                event_date=ev_date_str,
                documents=unstructured_docs,
                router=llm_router,
                event_id=ev["event_id"],
                priority=is_priority,
                session=session,
                force_provider=force_provider,
            )
            extraction_status = ext_res.context_status.value
            for sig in ext_res.signals:
                pid = (
                    ev["home_id"]
                    if sig.side.value == "home"
                    else (ev["away_id"] if sig.side.value == "away" else None)
                )
                session.add(
                    ContextSignal(
                        event_id=ev["event_id"],
                        participant_id=pid,
                        signal_type=sig.signal_type.value,
                        impact_level=sig.impact_level.value,
                        summary=sig.summary,
                        source_url=sig.source_url,
                        extracted_at_utc=now,
                        expires_at_utc=now + timedelta(hours=ttl_hours),
                        raw_json={
                            "extraction_tier": "B_llm_pydantic",
                            **sig.model_dump(mode="json"),
                        },
                    )
                )
                llm_signals_saved += 1
                extracted_count += 1

        # Pilar 4: Brief previo al partido con citas verificables (o abstención)
        brief, brief_hits, brief_call = generate_grounded_prematch_brief(
            home_name=ev["home_name"],
            away_name=ev["away_name"],
            league_name=ev["league_name"],
            event_date=ev_date_str,
            rag_store=store,
            router=llm_router,
            sport_code="football",
            league_code=ev["league_code"],
            event_id=ev["event_id"],
            priority=is_priority,
            session=session,
            top_k=top_k,
            min_similarity=min_sim,
            force_provider=force_provider,
            now_utc=now,
        )

        if brief.context_status == ContextStatus.OK:
            briefs_ok += 1
        elif brief.context_status == ContextStatus.ABSTAINED_NO_EVIDENCE:
            briefs_abstained += 1
        else:
            briefs_unavailable += 1

        first_url = brief.citations[0].source_url if brief.citations else None
        session.add(
            ContextSignal(
                event_id=ev["event_id"],
                participant_id=None,
                signal_type="prematch_brief",
                impact_level=ImpactLevel.LOW.value if brief.context_status == ContextStatus.OK else ImpactLevel.NONE.value,
                summary=brief.headline,
                source_url=first_url,
                extracted_at_utc=now,
                expires_at_utc=now + timedelta(hours=ttl_hours),
                raw_json={
                    "extraction_tier": "C_rag_brief",
                    "provider": brief_call.provider if brief_call else "none_abstained",
                    "model_name": brief_call.model_name if brief_call else "none",
                    "rag_hits": len(brief_hits),
                    **brief.model_dump(mode="json"),
                },
            )
        )

        match_summaries.append(
            {
                "event_id": ev["event_id"],
                "date": ev_date_str,
                "league": ev["league_name"],
                "match": f"{ev['home_name']} vs {ev['away_name']}",
                "rag_hits": len(brief_hits),
                "extraction_status": extraction_status,
                "llm_signals": extracted_count,
                "brief_status": brief.context_status.value,
                "headline": brief.headline,
                "citations": len(brief.citations),
                "provider": brief_call.provider if brief_call else "abstained",
            }
        )

    session.commit()
    store.save()
    return {
        "events_found": len(events),
        "sources": {
            "fpl_docs": len(fpl_docs),
            "medical_eu_docs": len(medical_docs),
            "espn_docs": len(espn_docs),
            "rss_docs": len(rss_docs),
        },
        "rag_store": {
            "purged_expired": purged,
            "total_indexed": len(store.documents),
            **index_stats,
        },
        "signals": {
            "fpl_deterministic_saved": fpl_signals_saved,
            "llm_extracted_saved": llm_signals_saved,
        },
        "briefs": {
            "processed": len(prioritized_events),
            "ok": briefs_ok,
            "abstained": briefs_abstained,
            "unavailable": briefs_unavailable,
        },
        "matches": match_summaries,
    }
