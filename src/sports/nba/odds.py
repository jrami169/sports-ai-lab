"""Ingesta de cuotas de mercado para NBA ($0 sostenible: OddsPapi v4 + ESPN Pickcenter).

Estrategia FinOps $0 en 2 niveles:
1. Tier 1 Principal — OddsPapi v4 (`ODDSPAPI_API_KEY`, `sportId=11`, `tournamentId=132`):
   `GET /v4/odds-by-tournaments?tournamentIds=132&verbosity=3` devuelve en 1 sola petición
   por casa (`pinnacle`, `bet365`) todos los partidos próximos NBA con los 4 mercados:
   - Ganador (`winner`, Moneyline incl. OT — marketId 111)
   - Hándicap (`spread` — línea principal más balanceada incl. OT)
   - Puntos Totales (`total_points` — línea principal más balanceada incl. OT)
   - Puntos por Equipo (`home_points`, `away_points` — Over Under Team 1 / Team 2 incl. OT)
   El catálogo `/v4/markets?sportId=11` se cachea localmente (`data/cache/oddspapi_nba_markets.json`,
   TTL 7 días) para no repetir descargas innecesarias.
2. Tier 2 Respaldo ilimitado — ESPN NBA `summary` (`pickcenter` DraftKings):
   gratuito, ilimitado y sin API key; cubre Moneyline, Spread y Total principal.

Todas las cuotas se almacenan en `event_stats` con `category='odds'` sin modificar el esquema SQLite.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from src.core.config import get_sports_config, load_env
from src.core.db.models import Event, EventStat, League, Participant, Sport
from src.core.db.repository import bulk_upsert_event_stats
from src.core.evals.value import american_to_decimal, remove_vig_proportional
from src.sports.nba.team_mapping import canonical_nba_team_name

logger = logging.getLogger(__name__)

USER_AGENT = "SportsAILab/1.0 (+academic-zero-budget)"
ESPN_NBA_SUMMARY_TMPL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={espn_id}"
)

ODDSPAPI_BASE = "https://api.oddspapi.io/v4"
ODDSPAPI_NBA_SPORT_ID = 11
ODDSPAPI_NBA_TOURNAMENT_ID = 132
ODDSPAPI_MARKET_CACHE_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "oddspapi_nba_markets.json"
)
ODDSPAPI_MARKET_CACHE_TTL_DAYS = 7

# Mapeo de marketName en /v4/markets?sportId=11 (period == "result") a clave interna
_NBA_MARKET_NAME_MAP: dict[str, str] = {
    "Winner (incl. overtime)": "winner",
    "Handicap (incl. overtime)": "spread",
    "Over Under (incl. overtime)": "total_points",
    "Over Under Team 1 (incl. overtime)": "home_points",
    "Over Under Team 2 (incl. overtime)": "away_points",
}


def _make_odd_row(
    event_id: int,
    metric_name: str,
    metric_value: float,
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
        "metric_value": round(float(metric_value), 4),
        "source": source,
    }


def _load_scheduled_nba_events(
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
    stmt = stmt.order_by(Event.event_date, Event.id)

    out: list[dict[str, Any]] = []
    for r in session.execute(stmt).mappings().all():
        kickoff = r["event_datetime_utc"]
        if not include_started and kickoff is not None:
            ko = kickoff.replace(tzinfo=timezone.utc) if kickoff.tzinfo is None else kickoff
            if ko <= now_utc:
                continue
        ext = r["external_ids_json"] or {}
        out.append(
            {
                "event_id": int(r["id"]),
                "event_date": r["event_date"],
                "event_datetime_utc": kickoff,
                "home_id": int(r["home_id"]),
                "away_id": int(r["away_id"]),
                "espn_id": ext.get("espn_id"),
                "league_code": str(r["league_code"]),
                "league_name": str(r["league_name"]),
                "home_name": str(r["home_name"]),
                "away_name": str(r["away_name"]),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Tier 2: ESPN NBA Pickcenter (DraftKings, gratuito e ilimitado)
# ---------------------------------------------------------------------------
def parse_espn_nba_pickcenter(
    ev: dict[str, Any],
    pickcenter_obj: dict[str, Any],
    source: str = "espn_draftkings",
) -> list[dict[str, Any]]:
    """Extrae Moneyline, Spread principal y Total principal desde ESPN NBA pickcenter."""
    rows: list[dict[str, Any]] = []
    eid = int(ev["event_id"])
    home_id = int(ev["home_id"])
    away_id = int(ev["away_id"])

    home_odds_obj = pickcenter_obj.get("homeTeamOdds") or {}
    away_odds_obj = pickcenter_obj.get("awayTeamOdds") or {}
    ml_block = pickcenter_obj.get("moneyline") or {}

    # 1. Winner (Moneyline)
    h_ml = american_to_decimal(home_odds_obj.get("moneyLine"))
    a_ml = american_to_decimal(away_odds_obj.get("moneyLine"))
    if h_ml is None:
        h_ml = american_to_decimal(((ml_block.get("home") or {}).get("close") or {}).get("odds"))
    if a_ml is None:
        a_ml = american_to_decimal(((ml_block.get("away") or {}).get("close") or {}).get("odds"))
    if h_ml and a_ml and h_ml > 1.01 and a_ml > 1.01:
        fp, _ = remove_vig_proportional([h_ml, a_ml])
        if all(p is not None for p in fp):
            rows.append(_make_odd_row(eid, "odds_winner_home", h_ml, source, "home", home_id))
            rows.append(_make_odd_row(eid, "odds_winner_away", a_ml, source, "away", away_id))

    # 2. Spread principal (convención: spread negativo significa Local favorito, ej. -5.5)
    raw_spread = pickcenter_obj.get("spread")
    sp_home_dec = american_to_decimal(home_odds_obj.get("spreadOdds"))
    sp_away_dec = american_to_decimal(away_odds_obj.get("spreadOdds"))
    ps_block = pickcenter_obj.get("pointSpread") or {}
    if sp_home_dec is None:
        sp_home_dec = american_to_decimal(((ps_block.get("home") or {}).get("close") or {}).get("odds"))
    if sp_away_dec is None:
        sp_away_dec = american_to_decimal(((ps_block.get("away") or {}).get("close") or {}).get("odds"))

    if raw_spread is not None:
        try:
            spread_line = round(float(raw_spread), 1)
        except (TypeError, ValueError):
            spread_line = None
        if spread_line is not None and sp_home_dec and sp_away_dec and sp_home_dec > 1.01 and sp_away_dec > 1.01:
            fp, _ = remove_vig_proportional([sp_home_dec, sp_away_dec])
            if all(p is not None for p in fp):
                rows.append(_make_odd_row(eid, "odds_spread_line", spread_line, source, "match"))
                rows.append(_make_odd_row(eid, "odds_spread_home", sp_home_dec, source, "home", home_id))
                rows.append(_make_odd_row(eid, "odds_spread_away", sp_away_dec, source, "away", away_id))

    # 3. Total Points principal
    raw_total = pickcenter_obj.get("overUnder")
    ov_dec = american_to_decimal(pickcenter_obj.get("overOdds"))
    un_dec = american_to_decimal(pickcenter_obj.get("underOdds"))
    tot_block = pickcenter_obj.get("total") or {}
    if ov_dec is None:
        ov_dec = american_to_decimal(((tot_block.get("over") or {}).get("close") or {}).get("odds"))
    if un_dec is None:
        un_dec = american_to_decimal(((tot_block.get("under") or {}).get("close") or {}).get("odds"))

    if raw_total is not None:
        try:
            total_line = round(float(raw_total), 1)
        except (TypeError, ValueError):
            total_line = None
        if total_line is not None and total_line > 100.0 and ov_dec and un_dec and ov_dec > 1.01 and un_dec > 1.01:
            fp, _ = remove_vig_proportional([ov_dec, un_dec])
            if all(p is not None for p in fp):
                rows.append(_make_odd_row(eid, "odds_total_line", total_line, source, "match"))
                rows.append(_make_odd_row(eid, "odds_total_over", ov_dec, source, "match"))
                rows.append(_make_odd_row(eid, "odds_total_under", un_dec, source, "match"))

    return rows


def ingest_espn_nba_odds(
    session: Session,
    *,
    days_ahead: int = 7,
    target_date: date | None = None,
    timeout: int = 12,
    _http_session: Any | None = None,
) -> dict[str, Any]:
    """Descarga cuotas gratuitas (DraftKings) desde ESPN NBA summary para partidos scheduled."""
    events = _load_scheduled_nba_events(session, days_ahead=days_ahead, target_date=target_date)
    if not events:
        return {"source": "espn_draftkings", "events_checked": 0, "events_with_odds": 0, "odds_written": 0}

    http = _http_session or requests.Session()
    if _http_session is None:
        http.headers.update({"User-Agent": USER_AGENT})

    stat_rows: list[dict[str, Any]] = []
    events_with_odds = 0

    for ev in events:
        espn_id = ev.get("espn_id")
        if not espn_id:
            continue
        url = ESPN_NBA_SUMMARY_TMPL.format(espn_id=espn_id)
        try:
            resp = http.get(url, timeout=timeout)
            if resp.status_code != 200:
                continue
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("ESPN NBA odds falló para evento %s: %s", ev["event_id"], exc)
            continue

        pcs = data.get("pickcenter") or data.get("odds") or []
        if not pcs:
            continue

        ev_rows = parse_espn_nba_pickcenter(ev, pcs[0], source="espn_draftkings")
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


# ---------------------------------------------------------------------------
# Tier 1: OddsPapi v4 NBA (Pinnacle / Bet365 — 4 mercados completos)
# ---------------------------------------------------------------------------
def _extract_oddspapi_price(mkt_obj: dict[str, Any], outcome_id: str) -> float | None:
    """Extrae la cuota decimal activa para `outcome_id` rechazando precios inactivos o <= 1.01."""
    outcomes = mkt_obj.get("outcomes") or {}
    odata = outcomes.get(str(outcome_id))
    if not isinstance(odata, dict):
        return None
    players = odata.get("players") or {}
    if not isinstance(players, dict):
        return None

    best_price: float | None = None
    for pdata in players.values():
        if not isinstance(pdata, dict):
            continue
        if pdata.get("active") is False:
            continue
        raw_price = pdata.get("price")
        if raw_price is None:
            continue
        try:
            price = float(raw_price)
        except (TypeError, ValueError):
            continue
        if price <= 1.01 or price > 100.0:
            continue
        if best_price is None or price > best_price:
            best_price = price
    return best_price


def build_nba_market_catalog_index(raw_markets: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Convierte `/v4/markets?sportId=11` en un índice liviano `marketId -> spec`."""
    index: dict[str, dict[str, Any]] = {}
    for m in raw_markets:
        if m.get("period") != "result":
            continue
        mname = str(m.get("marketName") or "")
        kind = _NBA_MARKET_NAME_MAP.get(mname)
        if kind is None:
            continue

        mid = str(m.get("marketId"))
        handicap = m.get("handicap")
        outcomes = m.get("outcomes") or []
        out_map: dict[str, str] = {}
        for o in outcomes:
            oname = str(o.get("outcomeName") or "").strip().lower()
            oid = str(o.get("outcomeId"))
            if kind in ("winner", "spread"):
                if oname in ("1", "home"):
                    out_map["home"] = oid
                elif oname in ("2", "away"):
                    out_map["away"] = oid
            else:
                if oname == "over":
                    out_map["over"] = oid
                elif oname == "under":
                    out_map["under"] = oid

        if (kind in ("winner", "spread") and "home" in out_map and "away" in out_map) or (
            kind in ("total_points", "home_points", "away_points") and "over" in out_map and "under" in out_map
        ):
            index[mid] = {
                "kind": kind,
                "handicap": round(float(handicap), 2) if handicap is not None else 0.0,
                "outcomes": out_map,
            }
    return index


def load_or_fetch_nba_market_catalog(
    api_key: str,
    *,
    cache_path: Path = ODDSPAPI_MARKET_CACHE_PATH,
    timeout: int = 20,
    _http_session: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Lee el catálogo de mercados NBA desde caché local o lo descarga de `/v4/markets?sportId=11`."""
    if cache_path.exists():
        age_sec = time.time() - cache_path.stat().st_mtime
        if age_sec < ODDSPAPI_MARKET_CACHE_TTL_DAYS * 86400:
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and "111" in cached:
                    return cached
            except Exception:  # noqa: BLE001
                pass

    http = _http_session or requests.Session()
    if _http_session is None:
        http.headers.update({"User-Agent": USER_AGENT})

    resp = http.get(
        f"{ODDSPAPI_BASE}/markets",
        params={"apiKey": api_key, "sportId": ODDSPAPI_NBA_SPORT_ID},
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"OddsPapi /v4/markets NBA HTTP {resp.status_code}")

    index = build_nba_market_catalog_index(resp.json())
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(index), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        logger.warning("No se pudo cachear catálogo OddsPapi NBA: %s", exc)
    return index


def encode_alt_line_token(line: float) -> str:
    """Codifica una línea numérica para metric_name seguro en event_stats (ej. -11.5 -> 'm11_5', 220.5 -> '220_5')."""
    val = round(float(line), 1)
    if abs(val) < 1e-6:
        return "0_0"
    prefix = "m" if val < 0 else "p"
    return f"{prefix}{abs(val):.1f}".replace(".", "_")


def _select_alternate_ladder(
    candidates: list[tuple[float, float, float, float]],
    main_line: float,
    *,
    min_step: float,
    max_per_side: int = 2,
) -> list[tuple[float, float, float]]:
    """Elige hasta `max_per_side` líneas alternativas por debajo y por encima de la línea principal.

    Filtra cuotas líquidas (1.15..6.50) y prioriza líneas .5 espaciadas al menos `min_step` puntos.
    """
    below: list[tuple[float, float, float, float]] = []
    above: list[tuple[float, float, float, float]] = []
    for _score, line, p1, p2 in candidates:
        if abs(line - main_line) < min_step - 1e-6:
            continue
        if not (1.15 <= p1 <= 6.50 and 1.15 <= p2 <= 6.50):
            continue
        is_half = abs(line - round(line)) > 0.25
        # Ordenar por cercanía a main_line, prefiriendo .5 en empates
        dist_m = abs(line - main_line)
        entry = (dist_m, 0 if is_half else 1, line, p1, p2)
        if line < main_line:
            below.append(entry)  # type: ignore[arg-type]
        else:
            above.append(entry)  # type: ignore[arg-type]

    def _pick_spaced(bucket: list[Any]) -> list[tuple[float, float, float]]:
        bucket.sort(key=lambda x: (x[0], x[1]))
        chosen: list[tuple[float, float, float]] = []
        last_line = main_line
        for _d, _h, ln, p1, p2 in bucket:
            if abs(ln - last_line) >= min_step - 1e-6:
                chosen.append((ln, p1, p2))
                last_line = ln
                if len(chosen) >= max_per_side:
                    break
        return chosen

    selected = _pick_spaced(below) + _pick_spaced(above)
    selected.sort(key=lambda x: x[0])
    return selected


def parse_oddspapi_nba_fixture_markets(
    ev: dict[str, Any],
    markets_dict: dict[str, Any],
    market_catalog: dict[str, dict[str, Any]],
    source: str,
) -> list[dict[str, Any]]:
    """Parsea un fixture NBA de OddsPapi extrayendo línea principal + escalera de líneas alternativas."""
    eid = int(ev["event_id"])
    home_id = int(ev["home_id"])
    away_id = int(ev["away_id"])

    rows: list[dict[str, Any]] = []
    # Almacena todos los candidatos 2-way por tipo de mercado para elegir principal + alternativas
    best_by_kind: dict[str, tuple[float, float, float, float]] = {}
    all_by_kind: dict[str, list[tuple[float, float, float, float]]] = {}
    # kind -> (imbalance_abs, line, price_a, price_b)

    for mid, mkt_obj in markets_dict.items():
        if not isinstance(mkt_obj, dict):
            continue
        spec = market_catalog.get(str(mid))
        if spec is None:
            continue

        kind = spec["kind"]
        line = float(spec["handicap"])
        omap = spec["outcomes"]

        if kind == "winner":
            p_h = _extract_oddspapi_price(mkt_obj, omap["home"])
            p_a = _extract_oddspapi_price(mkt_obj, omap["away"])
            if p_h and p_a:
                fp, _ = remove_vig_proportional([p_h, p_a])
                if all(x is not None for x in fp):
                    rows.append(_make_odd_row(eid, "odds_winner_home", p_h, source, "home", home_id))
                    rows.append(_make_odd_row(eid, "odds_winner_away", p_a, source, "away", away_id))
            continue

        if kind == "spread":
            p_1 = _extract_oddspapi_price(mkt_obj, omap["home"])
            p_2 = _extract_oddspapi_price(mkt_obj, omap["away"])
        else:
            p_1 = _extract_oddspapi_price(mkt_obj, omap["over"])
            p_2 = _extract_oddspapi_price(mkt_obj, omap["under"])

        if not (p_1 and p_2):
            continue
        fp, _ = remove_vig_proportional([p_1, p_2])
        if any(x is None for x in fp):
            continue

        # Elegir la línea principal del mercado (menor desequilibrio |p_fair - 0.5|)
        imbalance = abs(float(fp[0]) - 0.5)
        is_int_penalty = 0.002 if abs(line - round(line)) < 1e-6 else 0.0
        score = imbalance + is_int_penalty
        all_by_kind.setdefault(kind, []).append((score, line, p_1, p_2))
        prev = best_by_kind.get(kind)
        if prev is None or score < prev[0]:
            best_by_kind[kind] = (score, line, p_1, p_2)

    if "spread" in best_by_kind:
        _, main_line, p_h, p_a = best_by_kind["spread"]
        rows.append(_make_odd_row(eid, "odds_spread_line", main_line, source, "match"))
        rows.append(_make_odd_row(eid, "odds_spread_home", p_h, source, "home", home_id))
        rows.append(_make_odd_row(eid, "odds_spread_away", p_a, source, "away", away_id))
        for alt_line, ah, aa in _select_alternate_ladder(all_by_kind.get("spread", []), main_line, min_step=2.5, max_per_side=2):
            tok = encode_alt_line_token(alt_line)
            rows.append(_make_odd_row(eid, f"odds_spread_alt_{tok}_home", ah, source, "home", home_id))
            rows.append(_make_odd_row(eid, f"odds_spread_alt_{tok}_away", aa, source, "away", away_id))

    if "total_points" in best_by_kind:
        _, main_line, p_ov, p_un = best_by_kind["total_points"]
        rows.append(_make_odd_row(eid, "odds_total_line", main_line, source, "match"))
        rows.append(_make_odd_row(eid, "odds_total_over", p_ov, source, "match"))
        rows.append(_make_odd_row(eid, "odds_total_under", p_un, source, "match"))
        for alt_line, aov, aun in _select_alternate_ladder(all_by_kind.get("total_points", []), main_line, min_step=3.5, max_per_side=2):
            tok = encode_alt_line_token(alt_line)
            rows.append(_make_odd_row(eid, f"odds_total_alt_{tok}_over", aov, source, "match"))
            rows.append(_make_odd_row(eid, f"odds_total_alt_{tok}_under", aun, source, "match"))

    if "home_points" in best_by_kind:
        _, main_line, p_ov, p_un = best_by_kind["home_points"]
        rows.append(_make_odd_row(eid, "odds_home_pts_line", main_line, source, "home", home_id))
        rows.append(_make_odd_row(eid, "odds_home_pts_over", p_ov, source, "home", home_id))
        rows.append(_make_odd_row(eid, "odds_home_pts_under", p_un, source, "home", home_id))
        for alt_line, aov, aun in _select_alternate_ladder(all_by_kind.get("home_points", []), main_line, min_step=2.5, max_per_side=2):
            tok = encode_alt_line_token(alt_line)
            rows.append(_make_odd_row(eid, f"odds_home_pts_alt_{tok}_over", aov, source, "home", home_id))
            rows.append(_make_odd_row(eid, f"odds_home_pts_alt_{tok}_under", aun, source, "home", home_id))

    if "away_points" in best_by_kind:
        _, main_line, p_ov, p_un = best_by_kind["away_points"]
        rows.append(_make_odd_row(eid, "odds_away_pts_line", main_line, source, "away", away_id))
        rows.append(_make_odd_row(eid, "odds_away_pts_over", p_ov, source, "away", away_id))
        rows.append(_make_odd_row(eid, "odds_away_pts_under", p_un, source, "away", away_id))
        for alt_line, aov, aun in _select_alternate_ladder(all_by_kind.get("away_points", []), main_line, min_step=2.5, max_per_side=2):
            tok = encode_alt_line_token(alt_line)
            rows.append(_make_odd_row(eid, f"odds_away_pts_alt_{tok}_over", aov, source, "away", away_id))
            rows.append(_make_odd_row(eid, f"odds_away_pts_alt_{tok}_under", aun, source, "away", away_id))

    return rows


def ingest_oddspapi_nba(
    session: Session,
    *,
    days_ahead: int = 7,
    target_date: date | None = None,
    bookmakers: list[str] | tuple[str, ...] | None = None,
    force: bool = False,
    smart_fallback: bool = True,
    cooldown_seconds: float = 1.2,
    timeout: int = 25,
    _http_session: Any | None = None,
    _market_catalog: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Tier 1 Principal ($0): descarga cuotas NBA de todos los mercados desde OddsPapi v4."""
    load_env()
    api_key = (os.getenv("ODDSPAPI_API_KEY") or "").strip()
    if not api_key or api_key.startswith("your_"):
        return {
            "source": "oddspapi_nba",
            "status": "skipped_no_api_key",
            "requests_made": 0,
            "events_checked": 0,
            "events_matched": 0,
            "odds_written": 0,
            "per_bookmaker": {},
        }

    cfg = get_sports_config().get("odds", {})
    bk_list = list(bookmakers or cfg.get("oddspapi_bookmakers") or ["pinnacle", "bet365"])
    events = _load_scheduled_nba_events(session, days_ahead=days_ahead, target_date=target_date)
    if not events:
        return {
            "source": "oddspapi_nba",
            "status": "no_events",
            "requests_made": 0,
            "events_checked": 0,
            "events_matched": 0,
            "odds_written": 0,
            "per_bookmaker": {},
        }

    ref_today = target_date or datetime.now(timezone.utc).date()
    has_today = any(ev["event_date"] <= ref_today for ev in events)
    # Asegurar que pinnacle vaya primero para evaluar cobertura antes de casas de respaldo
    bk_clean_list = [str(bk).strip().lower() for bk in bk_list]
    if "pinnacle" in bk_clean_list:
        bk_clean_list = ["pinnacle", *[b for b in bk_clean_list if b != "pinnacle"]]

    bks_to_fetch: list[str] = []
    if force or has_today:
        bks_to_fetch = bk_clean_list
    else:
        ev_ids = [ev["event_id"] for ev in events]
        for bk_clean in bk_clean_list:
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
                "source": "oddspapi_nba",
                "status": "already_cached_no_matches_today",
                "requests_made": 0,
                "events_checked": len(events),
                "events_matched": len(ev_ids),
                "odds_written": 0,
                "per_bookmaker": {},
            }

    http = _http_session or requests.Session()
    if _http_session is None:
        http.headers.update({"User-Agent": USER_AGENT})

    catalog = (
        _market_catalog
        if _market_catalog is not None
        else load_or_fetch_nba_market_catalog(api_key, timeout=timeout, _http_session=http)
    )

    # Índice local por (home_canonical, away_canonical) -> lista ordenada por fecha
    local_index: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ev in events:
        local_index.setdefault((ev["home_name"], ev["away_name"]), []).append(ev)

    stat_rows: list[dict[str, Any]] = []
    matched_event_ids: set[int] = set()
    matched_by_bk: dict[str, set[int]] = {}
    per_bookmaker: dict[str, dict[str, int]] = {}
    requests_made = 0
    near_term_ids = {int(ev["event_id"]) for ev in events if ev["event_date"] <= ref_today + timedelta(days=1)}

    for bk_clean in bks_to_fetch:
        if (
            smart_fallback
            and not force
            and bk_clean != "pinnacle"
            and "pinnacle" in matched_by_bk
            and near_term_ids
            and near_term_ids.issubset(matched_by_bk["pinnacle"])
        ):
            per_bookmaker[bk_clean] = {"matched": 0, "rows": 0, "skipped_smart_fallback": 1}
            continue

        if requests_made > 0 and cooldown_seconds > 0:
            time.sleep(cooldown_seconds)
        source_name = f"oddspapi_{bk_clean}"
        bk_matched = 0
        bk_rows = 0

        try:
            resp = http.get(
                f"{ODDSPAPI_BASE}/odds-by-tournaments",
                params={
                    "tournamentIds": str(ODDSPAPI_NBA_TOURNAMENT_ID),
                    "bookmaker": bk_clean,
                    "verbosity": "3",
                    "language": "en",
                    "apiKey": api_key,
                },
                timeout=timeout,
            )
            requests_made += 1
            if resp.status_code != 200:
                logger.warning("OddsPapi NBA (%s) HTTP %s: %s", bk_clean, resp.status_code, resp.text[:200])
                per_bookmaker[bk_clean] = {"matched": 0, "rows": 0}
                continue
            fixtures = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("OddsPapi NBA (%s) falló: %s", bk_clean, exc)
            per_bookmaker[bk_clean] = {"matched": 0, "rows": 0}
            continue

        if not isinstance(fixtures, list):
            per_bookmaker[bk_clean] = {"matched": 0, "rows": 0}
            continue

        for fx in fixtures:
            h_raw = str(fx.get("participant1Name") or "")
            a_raw = str(fx.get("participant2Name") or "")
            h_can = canonical_nba_team_name(h_raw)
            a_can = canonical_nba_team_name(a_raw)
            if not h_can or not a_can:
                continue

            candidates = local_index.get((h_can, a_can))
            if not candidates:
                continue

            # Emparejar por fecha más cercana (NBA tiene back-to-backs entre los mismos equipos)
            ev_matched = candidates[0]
            start_raw = fx.get("startTime")
            if start_raw and len(candidates) > 1:
                try:
                    fx_dt = datetime.fromisoformat(str(start_raw).replace("Z", "+00:00"))
                    ev_matched = min(
                        candidates,
                        key=lambda c: abs(
                            (
                                (c["event_datetime_utc"].replace(tzinfo=timezone.utc) if c["event_datetime_utc"].tzinfo is None else c["event_datetime_utc"])
                                - fx_dt
                            ).total_seconds()
                        )
                        if c.get("event_datetime_utc") is not None
                        else abs((c["event_date"] - fx_dt.date()).days) * 86400,
                    )
                except Exception:  # noqa: BLE001
                    pass

            bk_block = (fx.get("bookmakerOdds") or {}).get(bk_clean) or {}
            markets_dict = bk_block.get("markets") or {}
            if not markets_dict:
                continue

            ev_rows = parse_oddspapi_nba_fixture_markets(ev_matched, markets_dict, catalog, source_name)
            if ev_rows:
                stat_rows.extend(ev_rows)
                ev_i = int(ev_matched["event_id"])
                matched_event_ids.add(ev_i)
                matched_by_bk.setdefault(bk_clean, set()).add(ev_i)
                bk_matched += 1
                bk_rows += len(ev_rows)

        per_bookmaker[bk_clean] = {"matched": bk_matched, "rows": bk_rows}

    written = bulk_upsert_event_stats(session, stat_rows)
    session.commit()
    return {
        "source": "oddspapi_nba",
        "status": "ok",
        "requests_made": requests_made,
        "events_checked": len(events),
        "events_matched": len(matched_event_ids),
        "odds_written": written,
        "per_bookmaker": per_bookmaker,
    }


def ingest_all_nba_odds(
    session: Session,
    *,
    days_ahead: int = 7,
    target_date: date | None = None,
    use_oddspapi: bool = True,
    use_espn: bool = True,
    bookmakers: list[str] | tuple[str, ...] | None = None,
    force_oddspapi: bool = False,
) -> dict[str, Any]:
    """Orquesta Tier 1 (OddsPapi Pinnacle/Bet365) + Tier 2 (ESPN DraftKings) para NBA."""
    summary: dict[str, Any] = {}
    if use_oddspapi:
        summary["oddspapi"] = ingest_oddspapi_nba(
            session,
            days_ahead=days_ahead,
            target_date=target_date,
            bookmakers=bookmakers,
            force=force_oddspapi,
        )
    if use_espn:
        summary["espn"] = ingest_espn_nba_odds(
            session,
            days_ahead=days_ahead,
            target_date=target_date,
        )
    return summary
