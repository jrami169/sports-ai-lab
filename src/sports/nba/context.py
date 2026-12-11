"""Ingesta y enriquecimiento contextual para NBA (Hito 2.4 — Pilares 2, 4, 5 y 6).

Aplica la Escalera A -> B -> C con presupuesto $0:
- Escalón A (determinista, $0): ESPN NBA `/injuries` (parte médico oficial de las
  30 franquicias: Out, Doubtful, Questionable, Day-To-Day, Suspension) + noticias
  ESPN NBA API y RSS ESPN NBA sanitizadas.
- Escalón B (Pydantic + Guardias + FinOps): extracción JSON estricta de señales desde
  noticias no estructuradas (opcional con `--use-llm`).
- Escalón C (RAG local con citas y TTL 24-48 h): generación de briefs previos al
  partido con citas verificables y abstención explícita cuando falta evidencia.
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
from sqlalchemy import select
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
from src.sports.nba.player_impact import (
    STATUS_MISS_PROB,
    extract_espn_athlete_id,
    get_latest_nba_player_ratings,
    normalize_player_name,
)
from src.sports.nba.team_mapping import NBA_TEAMS, canonical_nba_team_name

logger = logging.getLogger(__name__)

ESPN_NBA_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ESPN_NBA_NEWS_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news"
ESPN_NBA_INJURIES_WEB = "https://www.espn.com/nba/injuries"
NBA_RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("espn_nba_rss", "https://www.espn.com/espn/rss/nba/news"),
)
USER_AGENT = "SportsAILab/1.0 (+academic-zero-budget)"

# Palabras cortas/genéricas en inglés que causarían falsos positivos si se buscan sueltas
_AMBIGUOUS_NBA_NICKNAMES = {
    "heat",
    "magic",
    "jazz",
    "nets",
    "kings",
    "suns",
    "spurs",
    "bulls",
    "bucks",
    "hawks",
    "thunder",
}


def _build_nba_team_patterns() -> list[tuple[str, re.Pattern[str]]]:
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for team in NBA_TEAMS:
        canonical = str(team) if isinstance(team, str) else str(team.canonical_name)
        terms: list[str] = [canonical]
        # Agregar apodo solo si es inequívoco (ej. Celtics, Lakers, Nuggets, 76ers)
        parts = canonical.split()
        if parts:
            nickname = parts[-1]
            if len(nickname) >= 5 and nickname.lower() not in _AMBIGUOUS_NBA_NICKNAMES:
                terms.append(nickname)
        if canonical == "Philadelphia 76ers":
            terms.extend(["Sixers", "76ers"])
        elif canonical == "Portland Trail Blazers":
            terms.extend(["Trail Blazers", "Blazers"])
        elif canonical == "LA Clippers":
            terms.append("Los Angeles Clippers")
        elif canonical == "Los Angeles Lakers":
            terms.append("LA Lakers")
        elif canonical == "Oklahoma City Thunder":
            terms.append("OKC Thunder")

        safe_terms = [r"\b" + re.escape(t) + r"\b" for t in dict.fromkeys(terms)]
        patterns.append((canonical, re.compile(r"(?:" + "|".join(safe_terms) + r")", re.IGNORECASE)))
    return patterns


_NBA_TEAM_PATTERNS = _build_nba_team_patterns()


def detect_mentioned_nba_teams(text: str, *, allowed_teams: set[str] | None = None) -> list[str]:
    """Detecta franquicias NBA mencionadas explícitamente sin falsos positivos."""
    if not text:
        return []
    found: list[str] = []
    for canonical, pat in _NBA_TEAM_PATTERNS:
        if allowed_teams is not None and canonical not in allowed_teams:
            continue
        if pat.search(text):
            found.append(canonical)
    return found


@dataclass(slots=True)
class NbaInjuryEntry:
    canonical_team: str
    player_name: str
    status: str  # Out | Doubtful | Questionable | Day-To-Day | Suspension | Probable
    injury_detail: str
    short_comment: str
    long_comment: str
    updated_utc: str
    athlete_id: str | None = None

    @property
    def status_norm(self) -> str:
        s = (self.status or "").strip().lower()
        txt = f"{self.short_comment} {self.long_comment}".lower()
        if "suspend" in s or "suspension" in txt:
            return "suspension"
        if "out" in s:
            return "out"
        if "doubtful" in s:
            return "doubtful"
        if "questionable" in s:
            return "questionable"
        if "day-to-day" in s or "day to day" in s:
            if "out for" in txt or "won't play" in txt or "ruled out" in txt:
                return "out"
            if "doubtful" in txt:
                return "doubtful"
            return "questionable"
        if "probable" in s:
            return "probable"
        return "questionable"

    @property
    def signal_type(self) -> str:
        if self.status_norm == "suspension":
            return SignalType.SUSPENSION.value
        return SignalType.INJURY.value

    @property
    def severity_rank(self) -> int:
        return {
            "out": 3,
            "suspension": 3,
            "doubtful": 2,
            "questionable": 1,
            "probable": 0,
        }.get(self.status_norm, 1)


def parse_espn_nba_injuries_payload(
    payload: dict[str, Any],
    *,
    ttl_hours: int = 24,
    now_utc: datetime | None = None,
) -> tuple[dict[str, list[NbaInjuryEntry]], list[RagDocument]]:
    """Parsea la respuesta JSON de ESPN NBA `/injuries` a entradas tipadas y RagDocuments."""
    now = now_utc or datetime.now(timezone.utc)
    by_team: dict[str, list[NbaInjuryEntry]] = {}
    docs: list[RagDocument] = []

    for team_block in payload.get("injuries") or []:
        raw_team = str(team_block.get("displayName") or "")
        canonical = canonical_nba_team_name(raw_team)
        if not canonical:
            continue

        entries: list[NbaInjuryEntry] = []
        for item in team_block.get("injuries") or []:
            athlete = item.get("athlete") or {}
            player = strip_html_and_control_chars(
                str(athlete.get("displayName") or athlete.get("shortName") or "")
            )[:80]
            if not player:
                continue
            status = strip_html_and_control_chars(str(item.get("status") or ""))[:40]
            details = item.get("details") or {}
            inj_type = strip_html_and_control_chars(
                str(details.get("type") or details.get("detail") or "")
            )[:80]
            short_c = strip_html_and_control_chars(str(item.get("shortComment") or ""))[:260]
            long_c = strip_html_and_control_chars(str(item.get("longComment") or ""))[:400]
            upd = str(item.get("date") or now.isoformat())

            entry = NbaInjuryEntry(
                canonical_team=canonical,
                player_name=player,
                status=status or "Day-To-Day",
                injury_detail=inj_type,
                short_comment=short_c,
                long_comment=long_c,
                updated_utc=upd,
                athlete_id=extract_espn_athlete_id(athlete),
            )
            if entry.status_norm == "probable":
                continue
            entries.append(entry)

        if not entries:
            continue

        entries.sort(key=lambda e: (-e.severity_rank, e.player_name))
        by_team[canonical] = entries

        lines = [
            f"- {e.player_name} [{e.status}]"
            + (f" ({e.injury_detail})" if e.injury_detail else "")
            + (f": {e.short_comment}" if e.short_comment else "")
            for e in entries[:10]
        ]
        doc_text = f"Official ESPN NBA Injury Report for {canonical}:\n" + "\n".join(lines)
        title = f"NBA Injury Report - {canonical}"
        doc_id = make_doc_id("espn_nba_injuries", ESPN_NBA_INJURIES_WEB, title, doc_text)
        docs.append(
            RagDocument(
                doc_id=doc_id,
                sport_code="nba",
                league_code="USA-NBA",
                participants=[canonical],
                source_name="espn_nba_injuries",
                source_url=ESPN_NBA_INJURIES_WEB,
                title=title,
                content=doc_text,
                published_at_utc=now.isoformat(),
                expires_at_utc=default_expiry_iso(ttl_hours=ttl_hours, now_utc=now),
                metadata={"structured": True},
            )
        )

    return by_team, docs


def fetch_espn_nba_injuries(
    *,
    ttl_hours: int = 24,
    timeout: int = 15,
    _http_session: Any | None = None,
) -> tuple[dict[str, list[NbaInjuryEntry]], list[RagDocument]]:
    """Descarga el parte médico oficial NBA desde ESPN (gratuito, sin API key)."""
    http = _http_session or requests.Session()
    if _http_session is None:
        http.headers.update({"User-Agent": USER_AGENT})
    resp = http.get(ESPN_NBA_INJURIES_URL, timeout=timeout)
    resp.raise_for_status()
    return parse_espn_nba_injuries_payload(resp.json(), ttl_hours=ttl_hours)


def fetch_espn_nba_news(
    *,
    allowed_teams: set[str] | None = None,
    ttl_hours: int = 48,
    limit: int = 35,
    timeout: int = 15,
    _http_session: Any | None = None,
) -> list[RagDocument]:
    """Descarga noticias recientes de NBA desde ESPN News API y las asocia a franquicias."""
    now = datetime.now(timezone.utc)
    http = _http_session or requests.Session()
    if _http_session is None:
        http.headers.update({"User-Agent": USER_AGENT})

    docs: list[RagDocument] = []
    try:
        resp = http.get(ESPN_NBA_NEWS_URL, params={"limit": limit}, timeout=timeout)
        if resp.status_code != 200:
            return []
        articles = resp.json().get("articles") or []
    except Exception as exc:  # noqa: BLE001
        logger.warning("ESPN NBA news falló: %s", exc)
        return []

    for art in articles:
        headline = strip_html_and_control_chars(str(art.get("headline") or ""))[:240]
        desc = strip_html_and_control_chars(str(art.get("description") or ""))[:500]
        combined = f"{headline}. {desc}".strip()
        if not combined:
            continue

        teams = detect_mentioned_nba_teams(combined, allowed_teams=allowed_teams)
        if not teams:
            continue

        links = art.get("links") or {}
        url = str(((links.get("web") or {}).get("href")) or "https://www.espn.com/nba/")
        pub_raw = str(art.get("published") or now.isoformat())
        doc_id = make_doc_id("espn_nba_news", url, headline, combined)
        docs.append(
            RagDocument(
                doc_id=doc_id,
                sport_code="nba",
                league_code="USA-NBA",
                participants=teams,
                source_name="espn_nba_news",
                source_url=url,
                title=headline,
                content=combined,
                published_at_utc=pub_raw,
                expires_at_utc=default_expiry_iso(ttl_hours=ttl_hours, now_utc=now),
                metadata={"structured": False},
            )
        )
    return docs


def fetch_rss_nba_news(
    *,
    allowed_teams: set[str] | None = None,
    ttl_hours: int = 48,
    timeout: int = 15,
    _http_session: Any | None = None,
) -> list[RagDocument]:
    """Descarga titulares RSS de NBA y los indexa como documentos con TTL."""
    now = datetime.now(timezone.utc)
    http = _http_session or requests.Session()
    if _http_session is None:
        http.headers.update({"User-Agent": USER_AGENT})

    docs: list[RagDocument] = []
    for src_name, feed_url in NBA_RSS_FEEDS:
        try:
            resp = http.get(feed_url, timeout=timeout)
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.content)
        except Exception as exc:  # noqa: BLE001
            logger.warning("RSS NBA %s falló: %s", src_name, exc)
            continue

        for item in root.findall(".//item")[:40]:
            title = strip_html_and_control_chars(item.findtext("title") or "")[:240]
            desc = strip_html_and_control_chars(item.findtext("description") or "")[:500]
            link = (item.findtext("link") or feed_url).strip()
            combined = f"{title}. {desc}".strip()
            if not combined:
                continue

            teams = detect_mentioned_nba_teams(combined, allowed_teams=allowed_teams)
            if not teams:
                continue

            pub_iso = now.isoformat()
            pub_raw = item.findtext("pubDate")
            if pub_raw:
                try:
                    dt = parsedate_to_datetime(pub_raw)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    pub_iso = dt.astimezone(timezone.utc).isoformat()
                except Exception:  # noqa: BLE001
                    pass

            doc_id = make_doc_id(src_name, link, title, combined)
            docs.append(
                RagDocument(
                    doc_id=doc_id,
                    sport_code="nba",
                    league_code="USA-NBA",
                    participants=teams,
                    source_name=src_name,
                    source_url=link,
                    title=title,
                    content=combined,
                    published_at_utc=pub_iso,
                    expires_at_utc=default_expiry_iso(ttl_hours=ttl_hours, now_utc=now),
                    metadata={"structured": False},
                )
            )
    return docs


def _load_upcoming_nba_events(
    session: Session,
    *,
    days_ahead: int = 3,
    target_date: date | None = None,
) -> list[dict[str, Any]]:
    home_p = aliased(Participant)
    away_p = aliased(Participant)
    now_utc = datetime.now(timezone.utc)
    today = now_utc.date()

    stmt = (
        select(
            Event.id,
            Event.event_date,
            Event.event_datetime_utc,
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
        .where(Sport.code == "nba", Event.status == "scheduled")
    )
    if target_date is not None:
        stmt = stmt.where(Event.event_date == target_date)
    else:
        stmt = stmt.where(
            Event.event_date >= today - timedelta(days=1),
            Event.event_date <= today + timedelta(days=days_ahead),
        )
    stmt = stmt.order_by(Event.event_date, Event.event_datetime_utc, Event.id)

    rows = session.execute(stmt).mappings().all()
    ev_ids = [int(r["id"]) for r in rows]
    elo_map: dict[int, list[float]] = {}
    if ev_ids:
        for es in session.scalars(
            select(EventStat).where(
                EventStat.event_id.in_(ev_ids),
                EventStat.metric_name == "elo_pre",
            )
        ).all():
            elo_map.setdefault(int(es.event_id), []).append(float(es.metric_value))

    out: list[dict[str, Any]] = []
    for r in rows:
        ko = r["event_datetime_utc"]
        if ko is not None:
            ko_u = ko.replace(tzinfo=timezone.utc) if ko.tzinfo is None else ko.astimezone(timezone.utc)
            if ko_u <= now_utc:
                continue
        eid = int(r["id"])
        elos = elo_map.get(eid) or [1500.0]
        out.append(
            {
                "event_id": eid,
                "event_date": r["event_date"],
                "event_datetime_utc": ko,
                "home_id": int(r["home_id"]),
                "away_id": int(r["away_id"]),
                "league_code": str(r["league_code"]),
                "league_name": str(r["league_name"]),
                "home_name": str(r["home_name"]),
                "away_name": str(r["away_name"]),
                "avg_elo": sum(elos) / len(elos),
            }
        )
    return out


def _save_nba_injury_signals_for_event(
    session: Session,
    event: dict[str, Any],
    injuries_by_team: dict[str, list[NbaInjuryEntry]],
    *,
    now_utc: datetime,
    ttl_hours: int = 24,
    player_ratings_by_id: dict[str, dict[str, Any]] | None = None,
    player_ratings_by_name: dict[str, dict[str, Any]] | None = None,
) -> int:
    """Persiste bajas médicas oficiales ESPN NBA en Escalón A ponderadas por impacto causal (VORP)."""
    expires = now_utc + timedelta(hours=ttl_hours)
    inserted = 0
    has_ratings = bool(player_ratings_by_id or player_ratings_by_name)
    r_by_id = player_ratings_by_id or {}
    r_by_nm = player_ratings_by_name or {}

    def _lookup_vorp(e: NbaInjuryEntry) -> float:
        info = None
        if e.athlete_id and str(e.athlete_id) in r_by_id:
            info = r_by_id[str(e.athlete_id)]
        else:
            nk = normalize_player_name(e.player_name)
            if nk and nk in r_by_nm:
                info = r_by_nm[nk]
        return float(info.get("vorp_game", 0.0)) if info else 0.0

    for side_key, team_name, pid in (
        ("home", event["home_name"], event["home_id"]),
        ("away", event["away_name"], event["away_id"]),
    ):
        entries = list(injuries_by_team.get(team_name) or [])
        if not entries:
            continue

        # Priorizar estrellas de mayor impacto para que nunca queden fuera del tope [:8]
        scored_entries = [(e, _lookup_vorp(e)) for e in entries]
        scored_entries.sort(key=lambda pair: (-pair[0].severity_rank, -pair[1], pair[0].player_name))
        top_scored = scored_entries[:8]
        top_entries = [e for e, _ in top_scored]

        n_out = sum(1 for e in top_entries if e.status_norm in ("out", "suspension"))
        n_doubt = sum(1 for e in top_entries if e.status_norm == "doubtful")
        n_quest = sum(1 for e in top_entries if e.status_norm == "questionable")
        missing_vorp_total = round(
            sum(STATUS_MISS_PROB.get(e.status_norm, 0.0) * v for e, v in top_scored), 2
        )

        if has_ratings:
            # Clasificación calibrada por impacto real (ej. 1 estrella MVP >= 4.5 VORP = HIGH; 3 reservas < 1.8 = LOW)
            if missing_vorp_total >= 4.5 or n_out >= 4:
                impact = ImpactLevel.HIGH.value
            elif missing_vorp_total >= 1.8 or (missing_vorp_total == 0.0 and (n_out >= 1 or n_doubt >= 1)):
                impact = ImpactLevel.MEDIUM.value
            else:
                impact = ImpactLevel.LOW.value
        else:
            if n_out >= 3 or (n_out >= 2 and n_doubt >= 1):
                impact = ImpactLevel.HIGH.value
            elif n_out >= 1 or n_doubt >= 1 or n_quest >= 2:
                impact = ImpactLevel.MEDIUM.value
            else:
                impact = ImpactLevel.LOW.value

        susp_count = sum(1 for e in top_entries if e.signal_type == SignalType.SUSPENSION.value)
        main_sig_type = (
            SignalType.SUSPENSION.value if susp_count > len(top_entries) / 2 else SignalType.INJURY.value
        )

        players_txt = "; ".join(
            f"{e.player_name} ({e.status}" + (f" - {e.injury_detail}" if e.injury_detail else "") + ")"
            for e in top_entries
        )
        summary = f"Parte médico NBA ESPN ({team_name}): {players_txt}"[:500]

        session.add(
            ContextSignal(
                event_id=event["event_id"],
                participant_id=pid,
                signal_type=main_sig_type,
                impact_level=impact,
                summary=summary,
                source_url=ESPN_NBA_INJURIES_WEB,
                extracted_at_utc=now_utc,
                expires_at_utc=expires,
                raw_json={
                    "extraction_tier": "A_deterministic",
                    "source": "espn_nba_injuries",
                    "side": side_key,
                    "n_out": n_out,
                    "n_doubtful": n_doubt,
                    "n_questionable": n_quest,
                    "missing_vorp_total": missing_vorp_total,
                    "impact_weighted": has_ratings,
                    "items": [
                        {
                            "player": e.player_name,
                            "athlete_id": e.athlete_id,
                            "vorp_game": round(v, 2),
                            "status": e.status,
                            "status_norm": e.status_norm,
                            "injury_detail": e.injury_detail,
                            "short_comment": e.short_comment,
                        }
                        for e, v in top_scored
                    ],
                },
            )
        )
        inserted += 1

    return inserted


def enrich_upcoming_nba_context(
    session: Session,
    *,
    days_ahead: int = 3,
    llm_days_ahead: int | None = 1,
    target_date: date | None = None,
    use_llm: bool = False,
    max_llm_matches: int = 6,
    rag_store: LocalRagStore | None = None,
    router: FinOpsLlmRouter | None = None,
    _http_session: Any | None = None,
) -> dict[str, Any]:
    """Ejecuta el pipeline contextual NBA (Escalón A obligatorio + B/C opcional)."""
    now = datetime.now(timezone.utc)
    cfg = get_sports_config()
    rag_cfg = cfg.get("rag", {})
    ttl_hours = min(int(rag_cfg.get("default_ttl_hours", 48)), 48)
    top_k = int(rag_cfg.get("top_k", 5))
    min_sim = float(rag_cfg.get("min_similarity", 0.15))

    events = _load_upcoming_nba_events(session, days_ahead=days_ahead, target_date=target_date)
    if not events:
        return {"events_found": 0, "message": "No hay partidos NBA scheduled en el rango indicado."}

    active_teams = {e["home_name"] for e in events} | {e["away_name"] for e in events}

    # 1. Escalón A: ESPN NBA Injuries + Noticias NBA
    injuries_by_team: dict[str, list[NbaInjuryEntry]] = {}
    injury_docs: list[RagDocument] = []
    try:
        injuries_by_team, injury_docs = fetch_espn_nba_injuries(ttl_hours=24, _http_session=_http_session)
    except Exception as exc:  # noqa: BLE001
        logger.warning("ESPN NBA injuries no disponible: %s", exc)

    espn_docs = fetch_espn_nba_news(allowed_teams=active_teams, ttl_hours=ttl_hours, _http_session=_http_session)
    rss_docs = fetch_rss_nba_news(allowed_teams=active_teams, ttl_hours=ttl_hours, _http_session=_http_session)
    all_fresh_docs = injury_docs + espn_docs + rss_docs

    # 2. Pilar 4: Índice vectorial local compartido (filtrado por sport_code='nba')
    store = rag_store or LocalRagStore()
    store.load()
    purged = store.purge_expired(now_utc=now)
    index_stats = store.add_documents(all_fresh_docs, now_utc=now)
    store.save()

    # 3. Limpieza selectiva por escalón (preserva briefs/LLM si se corre --no-llm)
    llm_router = router or FinOpsLlmRouter()
    llm_horizon = days_ahead if llm_days_ahead is None else llm_days_ahead
    llm_cutoff = now.date() + timedelta(days=llm_horizon)
    llm_eligible = (
        [e for e in events if target_date is not None or e["event_date"] <= llm_cutoff]
        if use_llm
        else []
    )
    prioritized_events = (
        sorted(llm_eligible, key=lambda e: (e["event_date"], -e["avg_elo"]))[:max_llm_matches]
        if use_llm
        else []
    )
    prioritized_ids = {int(ev["event_id"]) for ev in prioritized_events}

    ev_ids = [int(e["event_id"]) for e in events]
    existing_sigs = session.scalars(select(ContextSignal).where(ContextSignal.event_id.in_(ev_ids))).all()
    for sig_row in existing_sigs:
        tier = (sig_row.raw_json or {}).get("extraction_tier")
        if tier in (None, "A_deterministic"):
            session.delete(sig_row)
        elif use_llm and int(sig_row.event_id) in prioritized_ids:
            session.delete(sig_row)
    session.flush()

    ratings_by_id, ratings_by_name = get_latest_nba_player_ratings(session)
    injury_signals_saved = 0
    for ev in events:
        injury_signals_saved += _save_nba_injury_signals_for_event(
            session,
            ev,
            injuries_by_team,
            now_utc=now,
            ttl_hours=24,
            player_ratings_by_id=ratings_by_id,
            player_ratings_by_name=ratings_by_name,
        )

    llm_signals_saved = 0
    briefs_ok = 0
    briefs_abstained = 0
    briefs_unavailable = 0

    for idx, ev in enumerate(prioritized_events):
        is_priority = idx < llm_router.max_cloud_matches_per_day
        ev_date_str = str(ev["event_date"])

        hits = store.search(
            f"{ev['home_name']} vs {ev['away_name']} NBA injury lineup rest news",
            sport_code="nba",
            league_code="USA-NBA",
            participants=[ev["home_name"], ev["away_name"]],
            structured_only=False,
            top_k=top_k,
            min_similarity=min_sim,
            now_utc=now,
        )
        unstructured_docs = [h.document.to_untrusted_dict() for h in hits]

        if unstructured_docs:
            ext_res, _ = extract_event_context_signals(
                home_name=ev["home_name"],
                away_name=ev["away_name"],
                league_name="NBA",
                event_date_str=ev_date_str,
                docs=unstructured_docs,
                router=llm_router,
                session=session,
                is_priority_match=is_priority,
            )
            if ext_res.status == ContextStatus.OK:
                for sig in ext_res.signals:
                    pid = (
                        ev["home_id"]
                        if sig.team_canonical == ev["home_name"]
                        else (ev["away_id"] if sig.team_canonical == ev["away_name"] else None)
                    )
                    side_k = (
                        "home"
                        if pid == ev["home_id"]
                        else ("away" if pid == ev["away_id"] else "match")
                    )
                    session.add(
                        ContextSignal(
                            event_id=ev["event_id"],
                            participant_id=pid,
                            signal_type=sig.signal_type.value,
                            impact_level=sig.impact_level.value,
                            summary=sig.summary[:500],
                            source_url=sig.source_url,
                            extracted_at_utc=now,
                            expires_at_utc=now + timedelta(hours=ttl_hours),
                            raw_json={
                                "extraction_tier": "B_llm_pydantic",
                                "side": side_k,
                                "player": sig.player_name,
                                "evidence_quote": sig.evidence_quote,
                            },
                        )
                    )
                    llm_signals_saved += 1

        struct_hits = store.search(
            f"{ev['home_name']} {ev['away_name']} NBA injury report",
            sport_code="nba",
            league_code="USA-NBA",
            participants=[ev["home_name"], ev["away_name"]],
            structured_only=True,
            top_k=4,
            min_similarity=0.05,
            now_utc=now,
        )
        brief_docs = [h.document.to_untrusted_dict() for h in struct_hits] + unstructured_docs[:4]
        if brief_docs:
            brief_res, _ = generate_grounded_prematch_brief(
                home_name=ev["home_name"],
                away_name=ev["away_name"],
                league_name="NBA",
                event_date_str=ev_date_str,
                docs=brief_docs,
                router=llm_router,
                session=session,
                is_priority_match=is_priority,
            )
            if brief_res.status == ContextStatus.OK:
                briefs_ok += 1
                session.add(
                    ContextSignal(
                        event_id=ev["event_id"],
                        participant_id=None,
                        signal_type="prematch_brief",
                        impact_level=ImpactLevel.LOW.value,
                        summary=brief_res.summary[:500],
                        source_url=brief_res.citations[0].source_url if brief_res.citations else None,
                        extracted_at_utc=now,
                        expires_at_utc=now + timedelta(hours=ttl_hours),
                        raw_json={
                            "extraction_tier": "C_rag_brief",
                            "key_points": brief_res.key_points,
                            "citations": [c.model_dump() for c in brief_res.citations],
                        },
                    )
                )
            elif brief_res.status == ContextStatus.ABSTAINED_NO_EVIDENCE:
                briefs_abstained += 1
            else:
                briefs_unavailable += 1

    session.commit()
    return {
        "events_found": len(events),
        "teams_with_injuries": len(injuries_by_team),
        "docs_fetched": {
            "espn_nba_injuries": len(injury_docs),
            "espn_nba_news": len(espn_docs),
            "rss_nba_news": len(rss_docs),
        },
        "rag_purged": purged,
        "rag_index": index_stats,
        "injury_signals_saved": injury_signals_saved,
        "llm_signals_saved": llm_signals_saved,
        "briefs": {
            "ok": briefs_ok,
            "abstained": briefs_abstained,
            "unavailable": briefs_unavailable,
        },
    }
