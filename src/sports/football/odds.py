"""Ingesta de cuotas de mercado para Fútbol MVP ($0 sostenible: OddsPapi v4 + ESPN + The Odds API reserva).

Estrategia FinOps $0 en 3 niveles:
1. Tier 1 Principal — OddsPapi v4 (`ODDSPAPI_API_KEY`, 250 req/mes sin tarjeta):
   `GET /v4/odds-by-tournaments?tournamentIds=17,8,35,23&verbosity=3` devuelve TODOS los
   partidos próximos de las 4 ligas y los 5 mercados completos (11 líneas: 1X2, DNB, BTTS,
   Goles Totales 1.5/2.5/3.5 y Goles por Equipo Local/Visitante 0.5/1.5/2.5) en 1 sola
   petición por casa (`pinnacle` sharp benchmark + `bet365` cobertura total = ~36-50 req/mes).
2. Tier 2 Respaldo ilimitado — ESPN `pickcenter` (DraftKings): gratuito, ilimitado y sin API key.
   Cubre `1X2` y la línea principal de `Goles Totales` en las 4 ligas MVP.
3. Tier 3 Reserva — The Odds API Free Tier (`THE_ODDS_API_KEY`, 500 créditos/mes sin tarjeta):
   desactivado por defecto en la corrida automática para conservar créditos de reserva.

Todas las cuotas se almacenan en `event_stats` con `category='odds'` (sin alterar esquema SQLite).
"""

from __future__ import annotations

import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any

import requests
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from src.core.config import get_sports_config, load_env
from src.core.db.models import Event, EventStat, League, Participant, Sport
from src.core.db.repository import bulk_upsert_event_stats
from src.core.evals.value import american_to_decimal, remove_vig_proportional
from src.sports.football.team_mapping import canonical_team_name

logger = logging.getLogger(__name__)

USER_AGENT = "SportsAILab/1.0 (+academic-zero-budget)"
ESPN_SUMMARY_TMPL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary?event={espn_id}"

ODDSPAPI_BASE = "https://api.oddspapi.io/v4"
ODDSPAPI_TOURNAMENT_IDS: dict[str, int] = {
    "ENG-Premier League": 17,
    "ESP-La Liga": 8,
    "GER-Bundesliga": 35,
    "ITA-Serie A": 23,
}
ODDSPAPI_ID_TO_LEAGUE: dict[int, str] = {v: k for k, v in ODDSPAPI_TOURNAMENT_IDS.items()}

# Mapa verificado contra /v4/markets (sportId=10, period=fulltime).
# Cada tupla define: (market_id, [(outcome_id, metric_name, side), ...])
ODDSPAPI_MARKET_GROUPS: list[tuple[str, list[tuple[str, str, str]]]] = [
    ("101", [("101", "odds_1x2_home", "home"), ("102", "odds_1x2_draw", "match"), ("103", "odds_1x2_away", "away")]),
    ("101902", [("101902", "odds_dc_1x", "home"), ("101903", "odds_dc_12", "match"), ("101904", "odds_dc_2x", "away")]),
    ("10214", [("10214", "odds_dnb_home", "home"), ("10215", "odds_dnb_away", "away")]),
    ("104", [("104", "odds_btts_yes", "match"), ("105", "odds_btts_no", "match")]),
    ("108", [("108", "odds_total_over_15", "match"), ("109", "odds_total_under_15", "match")]),
    ("1010", [("1010", "odds_total_over_25", "match"), ("1011", "odds_total_under_25", "match")]),
    ("1012", [("1012", "odds_total_over_35", "match"), ("1013", "odds_total_under_35", "match")]),
    ("10224", [("10224", "odds_home_over_05", "home"), ("10225", "odds_home_under_05", "home")]),
    ("10226", [("10226", "odds_home_over_15", "home"), ("10227", "odds_home_under_15", "home")]),
    ("10228", [("10228", "odds_home_over_25", "home"), ("10229", "odds_home_under_25", "home")]),
    ("10240", [("10240", "odds_away_over_05", "away"), ("10241", "odds_away_under_05", "away")]),
    ("10242", [("10242", "odds_away_over_15", "away"), ("10243", "odds_away_under_15", "away")]),
    ("10244", [("10244", "odds_away_over_25", "away"), ("10245", "odds_away_under_25", "away")]),
]
# Fallback DNB: Asian Handicap 0.0 (market 1072) si una casa no publica 10214
ODDSPAPI_DNB_FALLBACK: tuple[str, list[tuple[str, str, str]]] = (
    "1072",
    [("1072", "odds_dnb_home", "home"), ("1073", "odds_dnb_away", "away")],
)

THE_ODDS_API_BASE = "https://api.the-odds-api.com/v4"
THE_ODDS_SPORT_KEYS: dict[str, str] = {
    "ENG-Premier League": "soccer_epl",
    "ESP-La Liga": "soccer_spain_la_liga",
    "GER-Bundesliga": "soccer_germany_bundesliga",
    "ITA-Serie A": "soccer_italy_serie_a",
}

LINE_KEY_MAP = {
    0.5: "05",
    1.5: "15",
    2.5: "25",
    3.5: "35",
    4.5: "45",
}


def _line_suffix(point: float | None) -> str | None:
    if point is None:
        return None
    rounded = round(float(point), 1)
    return LINE_KEY_MAP.get(rounded)


def _load_scheduled_football_events(
    session: Session,
    *,
    days_ahead: int = 7,
    target_date: date | None = None,
    include_started: bool = False,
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
            Event.external_ids_json,
            League.code.label("league_code"),
            League.name.label("league_name"),
            League.metadata_json.label("league_meta"),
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
        )
    stmt = stmt.order_by(Event.event_date, Event.id)

    out: list[dict[str, Any]] = []
    for r in session.execute(stmt).mappings().all():
        kickoff = r["event_datetime_utc"]
        if not include_started and kickoff is not None:
            ko = kickoff.replace(tzinfo=timezone.utc) if kickoff.tzinfo is None else kickoff
            if ko <= now_utc:
                continue
        meta = r["league_meta"] or {}
        ext = r["external_ids_json"] or {}
        out.append(
            {
                "event_id": int(r["id"]),
                "event_date": r["event_date"],
                "event_datetime_utc": kickoff,
                "home_id": int(r["home_id"]),
                "away_id": int(r["away_id"]),
                "espn_id": ext.get("espn_id"),
                "espn_slug": meta.get("espn_slug"),
                "league_code": str(r["league_code"]),
                "league_name": str(r["league_name"]),
                "home_name": str(r["home_name"]),
                "away_name": str(r["away_name"]),
            }
        )
    return out


def _make_odd_row(
    event_id: int,
    metric_name: str,
    decimal_odd: float,
    source: str,
    side: str = "match",
    participant_id: int | None = None,
) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "participant_id": participant_id,
        "side": side,
        "category": "odds",
        "metric_name": metric_name,
        "metric_value": round(float(decimal_odd), 4),
        "source": source,
    }


def ingest_espn_odds(
    session: Session,
    *,
    days_ahead: int = 7,
    target_date: date | None = None,
    timeout: int = 10,
) -> dict[str, Any]:
    """Descarga cuotas gratuitas (DraftKings) desde ESPN summary para partidos scheduled."""
    events = _load_scheduled_football_events(session, days_ahead=days_ahead, target_date=target_date)
    if not events:
        return {"source": "espn_draftkings", "events_checked": 0, "events_with_odds": 0, "odds_written": 0}

    http = requests.Session()
    http.headers.update({"User-Agent": USER_AGENT})

    stat_rows: list[dict[str, Any]] = []
    events_with_odds = 0

    for ev in events:
        if not ev["espn_id"] or not ev["espn_slug"]:
            continue
        url = ESPN_SUMMARY_TMPL.format(slug=ev["espn_slug"], espn_id=ev["espn_id"])
        try:
            resp = http.get(url, timeout=timeout)
            if resp.status_code != 200:
                continue
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("ESPN odds falló para evento %s: %s", ev["event_id"], exc)
            continue

        pcs = data.get("pickcenter") or data.get("odds") or []
        if not pcs:
            continue
        pc = pcs[0]

        ev_rows: list[dict[str, Any]] = []
        h_ml = american_to_decimal((pc.get("homeTeamOdds") or {}).get("moneyLine"))
        d_ml = american_to_decimal((pc.get("drawOdds") or {}).get("moneyLine"))
        a_ml = american_to_decimal((pc.get("awayTeamOdds") or {}).get("moneyLine"))

        # Fallback por si drawOdds viene dentro de moneyline.draw.close.odds
        ml_block = pc.get("moneyline") or {}
        if h_ml is None:
            h_ml = american_to_decimal(((ml_block.get("home") or {}).get("close") or {}).get("odds"))
        if d_ml is None:
            d_ml = american_to_decimal(((ml_block.get("draw") or {}).get("close") or {}).get("odds"))
        if a_ml is None:
            a_ml = american_to_decimal(((ml_block.get("away") or {}).get("close") or {}).get("odds"))

        if h_ml and d_ml and a_ml:
            ev_rows.append(_make_odd_row(ev["event_id"], "odds_1x2_home", h_ml, "espn_draftkings", "home", ev["home_id"]))
            ev_rows.append(_make_odd_row(ev["event_id"], "odds_1x2_draw", d_ml, "espn_draftkings", "match"))
            ev_rows.append(_make_odd_row(ev["event_id"], "odds_1x2_away", a_ml, "espn_draftkings", "away", ev["away_id"]))

        ou_line = _line_suffix(pc.get("overUnder"))
        over_dec = american_to_decimal(pc.get("overOdds"))
        under_dec = american_to_decimal(pc.get("underOdds"))
        if ou_line and over_dec and under_dec:
            ev_rows.append(_make_odd_row(ev["event_id"], f"odds_total_over_{ou_line}", over_dec, "espn_draftkings"))
            ev_rows.append(_make_odd_row(ev["event_id"], f"odds_total_under_{ou_line}", under_dec, "espn_draftkings"))

        if ev_rows:
            events_with_odds += 1
            stat_rows.extend(ev_rows)

    written = bulk_upsert_event_stats(session, stat_rows)
    session.commit()
    return {
        "source": "espn_draftkings",
        "events_checked": len(events),
        "events_with_odds": events_with_odds,
        "odds_written": written,
    }


def _median_odd(values: list[float]) -> float | None:
    clean = sorted(v for v in values if v > 1.0)
    if not clean:
        return None
    mid = len(clean) // 2
    if len(clean) % 2 == 1:
        return round(clean[mid], 4)
    return round((clean[mid - 1] + clean[mid]) / 2.0, 4)


def ingest_the_odds_api(
    session: Session,
    *,
    days_ahead: int = 0,
    target_date: date | None = None,
    max_events_per_run: int | None = None,
    min_remaining_credits: int | None = None,
    regions: str = "eu",
    markets: str = "btts,team_totals",
    timeout: int = 12,
) -> dict[str, Any]:
    """Enriquece mercados secundarios con The Odds API Free Tier (500 créd/mes, sin tarjeta).

    Control FinOps estricto:
    - Pide por defecto solo `btts,team_totals` (<= 2 créd/partido) porque `1X2`, `DNB`
      y `Total principal` ya se obtienen/derivan gratis desde ESPN.
    - Omite partidos que ya tienen `odds_btts_yes` en SQLite para no gastar créditos duplicados.
    - Respeta `max_events_per_run` (default 25 = toda la jornada del día) y se detiene
      si `x-requests-remaining < min_remaining_credits`.
    """
    load_env()
    api_key = (os.getenv("THE_ODDS_API_KEY") or "").strip()
    if not api_key or api_key.startswith("your_"):
        return {
            "source": "the_odds_api",
            "status": "skipped_no_api_key",
            "events_enriched": 0,
            "odds_written": 0,
        }

    cfg = get_sports_config().get("odds", {})
    min_credits = (
        min_remaining_credits
        if min_remaining_credits is not None
        else int(cfg.get("the_odds_min_remaining_credits", 40))
    )
    cap = (
        max_events_per_run
        if max_events_per_run is not None
        else int(os.getenv("THE_ODDS_MAX_EVENTS_PER_RUN") or cfg.get("the_odds_max_events_per_run", 25))
    )
    events = _load_scheduled_football_events(session, days_ahead=days_ahead, target_date=target_date)
    if not events:
        return {"source": "the_odds_api", "status": "no_events", "events_enriched": 0, "odds_written": 0}

    # Filtrar eventos que ya tienen cuotas secundarias de the_odds_api para evitar doble gasto
    ev_ids = [e["event_id"] for e in events]
    already_done = set(
        session.scalars(
            select(EventStat.event_id).where(
                EventStat.event_id.in_(ev_ids),
                EventStat.source == "the_odds_api",
                EventStat.metric_name == "odds_btts_yes",
            )
        ).all()
    )
    events = [e for e in events if e["event_id"] not in already_done]
    if not events:
        return {
            "source": "the_odds_api",
            "status": "already_cached_today",
            "events_enriched": 0,
            "odds_written": 0,
        }

    http = requests.Session()
    http.headers.update({"User-Agent": USER_AGENT})

    # Mapear eventos por (league_code, home_name, away_name)
    by_league: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        by_league.setdefault(ev["league_code"], []).append(ev)

    stat_rows: list[dict[str, Any]] = []
    events_enriched = 0
    credits_remaining: int | None = None

    for lcode, league_events in by_league.items():
        sport_key = THE_ODDS_SPORT_KEYS.get(lcode)
        if not sport_key or events_enriched >= cap:
            continue

        # /events cuesta 0 créditos en The Odds API
        try:
            ev_resp = http.get(
                f"{THE_ODDS_API_BASE}/sports/{sport_key}/events",
                params={"apiKey": api_key},
                timeout=timeout,
            )
            if ev_resp.status_code != 200:
                logger.warning("The Odds API /events %s HTTP %s", sport_key, ev_resp.status_code)
                continue
            remote_events = ev_resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("The Odds API /events falló para %s: %s", sport_key, exc)
            continue

        remote_map: dict[tuple[str, str], str] = {}
        for rem in remote_events:
            h_c = canonical_team_name(str(rem.get("home_team") or ""))
            a_c = canonical_team_name(str(rem.get("away_team") or ""))
            if h_c and a_c and rem.get("id"):
                remote_map[(h_c, a_c)] = str(rem["id"])

        for ev in league_events:
            if events_enriched >= cap:
                break
            if credits_remaining is not None and credits_remaining < min_credits:
                logger.warning(
                    "The Odds API detenido por protección FinOps (remaining=%s < %s).",
                    credits_remaining,
                    min_credits,
                )
                break

            rem_id = remote_map.get((ev["home_name"], ev["away_name"]))
            if not rem_id:
                continue

            try:
                odd_resp = http.get(
                    f"{THE_ODDS_API_BASE}/sports/{sport_key}/events/{rem_id}/odds",
                    params={
                        "apiKey": api_key,
                        "regions": regions,
                        "markets": markets,
                        "oddsFormat": "decimal",
                    },
                    timeout=timeout,
                )
                rem_hdr = odd_resp.headers.get("x-requests-remaining")
                if rem_hdr is not None and rem_hdr.isdigit():
                    credits_remaining = int(rem_hdr)
                if odd_resp.status_code != 200:
                    logger.warning(
                        "The Odds API /odds HTTP %s para %s vs %s: %s",
                        odd_resp.status_code,
                        ev["home_name"],
                        ev["away_name"],
                        odd_resp.text[:160],
                    )
                    continue
                payload = odd_resp.json()
            except Exception as exc:  # noqa: BLE001
                logger.warning("The Odds API /odds falló para %s: %s", ev["event_id"], exc)
                continue

            # Agregar mediana entre bookmakers por mercado/selección para reducir outliers
            buckets: dict[tuple[str, str, int | None], list[float]] = {}
            for bm in payload.get("bookmakers", []):
                for mkt in bm.get("markets", []):
                    mkey = str(mkt.get("key") or "")
                    for oc in mkt.get("outcomes", []):
                        price = oc.get("price")
                        if not isinstance(price, (int, float)) or price <= 1.0:
                            continue
                        name = str(oc.get("name") or "").strip()
                        desc = str(oc.get("description") or "").strip()
                        pt = oc.get("point")

                        if mkey == "h2h":
                            c_name = canonical_team_name(name)
                            if c_name == ev["home_name"]:
                                buckets.setdefault(("odds_1x2_home", "home", ev["home_id"]), []).append(float(price))
                            elif c_name == ev["away_name"]:
                                buckets.setdefault(("odds_1x2_away", "away", ev["away_id"]), []).append(float(price))
                            elif name.lower() == "draw":
                                buckets.setdefault(("odds_1x2_draw", "match", None), []).append(float(price))
                        elif mkey == "draw_no_bet":
                            c_name = canonical_team_name(name)
                            if c_name == ev["home_name"]:
                                buckets.setdefault(("odds_dnb_home", "home", ev["home_id"]), []).append(float(price))
                            elif c_name == ev["away_name"]:
                                buckets.setdefault(("odds_dnb_away", "away", ev["away_id"]), []).append(float(price))
                        elif mkey == "btts":
                            if name.lower() == "yes":
                                buckets.setdefault(("odds_btts_yes", "match", None), []).append(float(price))
                            elif name.lower() == "no":
                                buckets.setdefault(("odds_btts_no", "match", None), []).append(float(price))
                        elif mkey in {"totals", "alternate_totals"}:
                            lsuf = _line_suffix(pt)
                            if lsuf and name.lower() in {"over", "under"}:
                                buckets.setdefault((f"odds_total_{name.lower()}_{lsuf}", "match", None), []).append(float(price))
                        elif mkey in {"team_totals", "alternate_team_totals"}:
                            lsuf = _line_suffix(pt)
                            c_team = canonical_team_name(desc)
                            if lsuf and name.lower() in {"over", "under"}:
                                if c_team == ev["home_name"]:
                                    buckets.setdefault((f"odds_home_{name.lower()}_{lsuf}", "home", ev["home_id"]), []).append(float(price))
                                elif c_team == ev["away_name"]:
                                    buckets.setdefault((f"odds_away_{name.lower()}_{lsuf}", "away", ev["away_id"]), []).append(float(price))

            medians: dict[tuple[str, str, int | None], float] = {}
            for key_t, vals in buckets.items():
                med = _median_odd(vals)
                if med is not None:
                    medians[key_t] = med

            # Emitir solo grupos de mercado completos con overround válido (M1)
            toa_groups: list[list[tuple[str, str, int | None]]] = [
                [("odds_1x2_home", "home", ev["home_id"]), ("odds_1x2_draw", "match", None), ("odds_1x2_away", "away", ev["away_id"])],
                [("odds_dnb_home", "home", ev["home_id"]), ("odds_dnb_away", "away", ev["away_id"])],
                [("odds_btts_yes", "match", None), ("odds_btts_no", "match", None)],
            ]
            for suf in ("05", "15", "25", "35", "45"):
                toa_groups.append([(f"odds_total_over_{suf}", "match", None), (f"odds_total_under_{suf}", "match", None)])
                toa_groups.append([(f"odds_home_over_{suf}", "home", ev["home_id"]), (f"odds_home_under_{suf}", "home", ev["home_id"])])
                toa_groups.append([(f"odds_away_over_{suf}", "away", ev["away_id"]), (f"odds_away_under_{suf}", "away", ev["away_id"])])

            ev_written = 0
            for grp in toa_groups:
                if all(k in medians for k in grp):
                    fps, _ = remove_vig_proportional([medians[k] for k in grp])
                    if all(fp is not None for fp in fps):
                        for (metric_name, side, pid) in grp:
                            stat_rows.append(_make_odd_row(ev["event_id"], metric_name, medians[(metric_name, side, pid)], "the_odds_api", side, pid))
                            ev_written += 1
            if ev_written > 0:
                events_enriched += 1

    written = bulk_upsert_event_stats(session, stat_rows)
    session.commit()
    return {
        "source": "the_odds_api",
        "status": "ok",
        "events_enriched": events_enriched,
        "odds_written": written,
        "credits_remaining": credits_remaining,
    }


def _extract_oddspapi_price(market_obj: dict[str, Any], outcome_id: str) -> float | None:
    """Extrae el precio decimal activo (>1.0) de un outcome dentro de un mercado de OddsPapi v4."""
    if market_obj.get("marketActive") is False:
        return None
    outcomes = market_obj.get("outcomes")
    if not isinstance(outcomes, dict):
        return None
    oc = outcomes.get(outcome_id)
    if not isinstance(oc, dict):
        return None
    players = oc.get("players")
    if not isinstance(players, dict):
        return None
    p0 = players.get("0")
    if not isinstance(p0, dict):
        p0 = next((v for v in players.values() if isinstance(v, dict)), None)
    if not isinstance(p0, dict) or p0.get("active") is False:
        return None
    price = p0.get("price")
    if isinstance(price, (int, float)) and float(price) > 1.0:
        return round(float(price), 4)
    return None


def _parse_oddspapi_fixture_markets(
    ev: dict[str, Any],
    markets_dict: dict[str, Any],
    source: str,
) -> list[dict[str, Any]]:
    """Convierte los mercados activos y completos de un fixture OddsPapi en filas para `event_stats`.

    Regla cuantitativa: solo emite un grupo de mercado (1X2 de 3 vías o mercado de 2 vías)
    cuando TODOS sus lados están activos (`active != False`), presentes en la misma casa y
    su overround implícito es válido (rechaza placeholders corruptos como `[1.01, 1.01]`).
    """
    rows: list[dict[str, Any]] = []
    if not isinstance(markets_dict, dict):
        return rows

    def _pid_for_side(side: str) -> int | None:
        if side == "home":
            return ev["home_id"]
        if side == "away":
            return ev["away_id"]
        return None

    def _emit_group(
        mkt_obj: dict[str, Any],
        specs: list[tuple[str, str, str]],
        *,
        target_sum: float = 1.0,
    ) -> bool:
        prices: list[float] = []
        parsed: list[dict[str, Any]] = []
        for oid, metric_name, side in specs:
            price = _extract_oddspapi_price(mkt_obj, oid)
            if price is None:
                return False
            prices.append(price)
            parsed.append(
                _make_odd_row(ev["event_id"], metric_name, price, source, side, _pid_for_side(side))
            )
        fair_probs, _ = remove_vig_proportional(prices, target_sum=target_sum)
        if any(fp is None for fp in fair_probs):
            return False
        rows.extend(parsed)
        return True

    has_dnb = False
    for market_id, outcome_specs in ODDSPAPI_MARKET_GROUPS:
        mkt = markets_dict.get(market_id)
        if not isinstance(mkt, dict):
            continue
        t_sum = 2.0 if market_id == "101902" else 1.0
        if _emit_group(mkt, outcome_specs, target_sum=t_sum) and market_id == "10214":
            has_dnb = True

    # Fallback DNB: Asian Handicap 0.0 (market 1072) si la casa no publicó 10214 activo
    if not has_dnb:
        fb_mid, fb_specs = ODDSPAPI_DNB_FALLBACK
        fb_mkt = markets_dict.get(fb_mid)
        if isinstance(fb_mkt, dict):
            _emit_group(fb_mkt, fb_specs)

    return rows


def ingest_oddspapi(
    session: Session,
    *,
    days_ahead: int = 7,
    target_date: date | None = None,
    bookmakers: list[str] | tuple[str, ...] | None = None,
    force: bool = False,
    cooldown_seconds: float = 1.2,
    timeout: int = 25,
    _http_session: Any | None = None,
) -> dict[str, Any]:
    """Tier 1 Principal ($0): descarga cuotas de todos los mercados desde OddsPapi v4.

    Usa `GET /v4/odds-by-tournaments` (hasta 5 torneos por petición, 1 petición = 4 ligas).
    Con `pinnacle` + `bet365` en días de partido consume ~36-50 req/mes de 250 gratis.
    """
    load_env()
    api_key = (os.getenv("ODDSPAPI_API_KEY") or "").strip()
    if not api_key or api_key.startswith("your_"):
        return {
            "source": "oddspapi",
            "status": "skipped_no_api_key",
            "requests_made": 0,
            "events_checked": 0,
            "events_matched": 0,
            "odds_written": 0,
            "per_bookmaker": {},
        }

    cfg = get_sports_config().get("odds", {})
    bk_list = list(bookmakers or cfg.get("oddspapi_bookmakers") or ["pinnacle", "bet365"])
    events = _load_scheduled_football_events(session, days_ahead=days_ahead, target_date=target_date)
    if not events:
        return {
            "source": "oddspapi",
            "status": "no_events",
            "requests_made": 0,
            "events_checked": 0,
            "events_matched": 0,
            "odds_written": 0,
            "per_bookmaker": {},
        }

    # Protección FinOps: en días sin partidos HOY, revisar caché POR CASA para no omitir Pinnacle si solo Bet365 existe
    ref_today = target_date or datetime.now(timezone.utc).date()
    has_today = any(ev["event_date"] == ref_today for ev in events)
    bks_to_fetch: list[str] = []
    if force or has_today:
        bks_to_fetch = [str(bk).strip().lower() for bk in bk_list]
    else:
        ev_ids = [ev["event_id"] for ev in events]
        for bk in bk_list:
            bk_clean = str(bk).strip().lower()
            cached_ids = set(
                session.scalars(
                    select(EventStat.event_id).where(
                        EventStat.event_id.in_(ev_ids),
                        EventStat.category == "odds",
                        EventStat.source == f"oddspapi_{bk_clean}",
                    )
                ).all()
            )
            if len(cached_ids) < len(ev_ids):
                bks_to_fetch.append(bk_clean)
        if not bks_to_fetch:
            return {
                "source": "oddspapi",
                "status": "already_cached_no_matches_today",
                "requests_made": 0,
                "events_checked": len(events),
                "events_matched": len(ev_ids),
                "odds_written": 0,
                "per_bookmaker": {},
            }

    # Construir índice de eventos locales por (league_code, home_canonical, away_canonical)
    local_index: dict[tuple[str, str, str], dict[str, Any]] = {}
    tourn_ids_needed: list[int] = []
    for ev in events:
        local_index[(ev["league_code"], ev["home_name"], ev["away_name"])] = ev
        tid = ODDSPAPI_TOURNAMENT_IDS.get(ev["league_code"])
        if tid is not None and tid not in tourn_ids_needed:
            tourn_ids_needed.append(tid)

    if not tourn_ids_needed:
        return {
            "source": "oddspapi",
            "status": "no_mapped_tournaments",
            "requests_made": 0,
            "events_checked": len(events),
            "events_matched": 0,
            "odds_written": 0,
            "per_bookmaker": {},
        }

    # Chunk de máximo 5 torneos por petición (límite documentado de OddsPapi v4)
    chunks = [tourn_ids_needed[i : i + 5] for i in range(0, len(tourn_ids_needed), 5)]

    http = _http_session or requests.Session()
    if _http_session is None:
        http.headers.update({"User-Agent": USER_AGENT})

    stat_rows: list[dict[str, Any]] = []
    matched_event_ids: set[int] = set()
    per_bookmaker: dict[str, dict[str, int]] = {}
    requests_made = 0

    for bk_idx, bk_clean in enumerate(bks_to_fetch):
        source_name = f"oddspapi_{bk_clean}"
        bk_matched = 0
        bk_rows = 0

        for ch_idx, chunk in enumerate(chunks):
            if requests_made > 0 and cooldown_seconds > 0:
                time.sleep(cooldown_seconds)
            tids_param = ",".join(str(t) for t in chunk)
            try:
                resp = http.get(
                    f"{ODDSPAPI_BASE}/odds-by-tournaments",
                    params={
                        "tournamentIds": tids_param,
                        "bookmaker": bk_clean,
                        "verbosity": "3",
                        "language": "en",
                        "apiKey": api_key,
                    },
                    timeout=timeout,
                )
                requests_made += 1
                if resp.status_code != 200:
                    logger.warning(
                        "OddsPapi /odds-by-tournaments (%s) HTTP %s: %s",
                        bk_clean,
                        resp.status_code,
                        resp.text[:200],
                    )
                    continue
                fixtures = resp.json()
            except Exception as exc:  # noqa: BLE001
                logger.warning("OddsPapi (%s) falló: %s", bk_clean, exc)
                continue

            if not isinstance(fixtures, list):
                continue

            for fx in fixtures:
                # Filtrar estrictamente partidos no pre-game (live/finished/cancelled)
                if fx.get("statusId") not in (0, None):
                    continue
                lcode = ODDSPAPI_ID_TO_LEAGUE.get(int(fx.get("tournamentId") or 0))
                if not lcode:
                    continue
                h_candidates = {
                    canonical_team_name(str(fx.get("participant1Name") or "")),
                    canonical_team_name(str(fx.get("participant1ShortName") or "")),
                }
                a_candidates = {
                    canonical_team_name(str(fx.get("participant2Name") or "")),
                    canonical_team_name(str(fx.get("participant2ShortName") or "")),
                }
                ev = None
                for hc in h_candidates:
                    for ac in a_candidates:
                        if hc and ac and (lcode, hc, ac) in local_index:
                            ev = local_index[(lcode, hc, ac)]
                            break
                    if ev is not None:
                        break
                if ev is None:
                    continue

                # Validar ventana de fecha +-1 día si startTime viene informado
                st_raw = fx.get("startTime")
                if isinstance(st_raw, str) and len(st_raw) >= 10:
                    try:
                        fx_date = date.fromisoformat(st_raw[:10])
                        if abs((fx_date - ev["event_date"]).days) > 1:
                            continue
                    except ValueError:
                        pass

                bk_odds = (fx.get("bookmakerOdds") or {}).get(bk_clean) or {}
                if bk_odds.get("suspended") is True:
                    continue
                markets_dict = bk_odds.get("markets") or {}
                ev_rows = _parse_oddspapi_fixture_markets(ev, markets_dict, source_name)
                if ev_rows:
                    stat_rows.extend(ev_rows)
                    matched_event_ids.add(ev["event_id"])
                    bk_matched += 1
                    bk_rows += len(ev_rows)

        per_bookmaker[bk_clean] = {"events_matched": bk_matched, "rows": bk_rows}

    written = bulk_upsert_event_stats(session, stat_rows) if stat_rows else 0
    session.commit()
    return {
        "source": "oddspapi",
        "status": "ok" if requests_made > 0 else "no_requests",
        "requests_made": requests_made,
        "events_checked": len(events),
        "events_matched": len(matched_event_ids),
        "odds_written": written,
        "per_bookmaker": per_bookmaker,
    }
