"""Catálogo canónico de las 30 franquicias oficiales de la NBA, alias y escudos ESPN.

Incluye metadatos físicos (conferencia, división, altitud de sede), IDs oficiales
de ESPN, abreviaturas multi-fuente (ESPN, Basketball-Reference, OddsPapi) y filtro
estricto para excluir equipos de exhibición o All-Star.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from src.core.db.models import Participant, ParticipantAlias

_RAW_NBA_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "canonical": "Atlanta Hawks",
        "espn_team_id": 1,
        "abbr": "ATL",
        "conference": "East",
        "division": "Southeast",
        "altitude_m": 320,
        "aliases": ("Atlanta", "Hawks"),
    },
    {
        "canonical": "Boston Celtics",
        "espn_team_id": 2,
        "abbr": "BOS",
        "conference": "East",
        "division": "Atlantic",
        "altitude_m": 14,
        "aliases": ("Boston", "Celtics"),
    },
    {
        "canonical": "Brooklyn Nets",
        "espn_team_id": 17,
        "abbr": "BKN",
        "conference": "East",
        "division": "Atlantic",
        "altitude_m": 15,
        "aliases": ("BRK", "Brooklyn", "Nets", "New Jersey Nets"),
    },
    {
        "canonical": "Charlotte Hornets",
        "espn_team_id": 30,
        "abbr": "CHA",
        "conference": "East",
        "division": "Southeast",
        "altitude_m": 229,
        "aliases": ("CHO", "Charlotte", "Hornets", "Charlotte Bobcats"),
    },
    {
        "canonical": "Chicago Bulls",
        "espn_team_id": 4,
        "abbr": "CHI",
        "conference": "East",
        "division": "Central",
        "altitude_m": 181,
        "aliases": ("Chicago", "Bulls"),
    },
    {
        "canonical": "Cleveland Cavaliers",
        "espn_team_id": 5,
        "abbr": "CLE",
        "conference": "East",
        "division": "Central",
        "altitude_m": 199,
        "aliases": ("Cleveland", "Cavaliers", "Cavs"),
    },
    {
        "canonical": "Dallas Mavericks",
        "espn_team_id": 6,
        "abbr": "DAL",
        "conference": "West",
        "division": "Southwest",
        "altitude_m": 131,
        "aliases": ("Dallas", "Mavericks", "Mavs"),
    },
    {
        "canonical": "Denver Nuggets",
        "espn_team_id": 7,
        "abbr": "DEN",
        "conference": "West",
        "division": "Northwest",
        "altitude_m": 1609,
        "aliases": ("Denver", "Nuggets"),
    },
    {
        "canonical": "Detroit Pistons",
        "espn_team_id": 8,
        "abbr": "DET",
        "conference": "East",
        "division": "Central",
        "altitude_m": 183,
        "aliases": ("Detroit", "Pistons"),
    },
    {
        "canonical": "Golden State Warriors",
        "espn_team_id": 9,
        "abbr": "GS",
        "conference": "West",
        "division": "Pacific",
        "altitude_m": 16,
        "aliases": ("GSW", "Golden State", "Warriors"),
    },
    {
        "canonical": "Houston Rockets",
        "espn_team_id": 10,
        "abbr": "HOU",
        "conference": "West",
        "division": "Southwest",
        "altitude_m": 15,
        "aliases": ("Houston", "Rockets"),
    },
    {
        "canonical": "Indiana Pacers",
        "espn_team_id": 11,
        "abbr": "IND",
        "conference": "East",
        "division": "Central",
        "altitude_m": 218,
        "aliases": ("Indiana", "Pacers"),
    },
    {
        "canonical": "LA Clippers",
        "espn_team_id": 12,
        "abbr": "LAC",
        "conference": "West",
        "division": "Pacific",
        "altitude_m": 87,
        "aliases": ("Los Angeles Clippers", "L.A. Clippers", "Clippers"),
    },
    {
        "canonical": "Los Angeles Lakers",
        "espn_team_id": 13,
        "abbr": "LAL",
        "conference": "West",
        "division": "Pacific",
        "altitude_m": 87,
        "aliases": ("LA Lakers", "L.A. Lakers", "Lakers"),
    },
    {
        "canonical": "Memphis Grizzlies",
        "espn_team_id": 29,
        "abbr": "MEM",
        "conference": "West",
        "division": "Southwest",
        "altitude_m": 103,
        "aliases": ("Memphis", "Grizzlies"),
    },
    {
        "canonical": "Miami Heat",
        "espn_team_id": 14,
        "abbr": "MIA",
        "conference": "East",
        "division": "Southeast",
        "altitude_m": 2,
        "aliases": ("Miami", "Heat"),
    },
    {
        "canonical": "Milwaukee Bucks",
        "espn_team_id": 15,
        "abbr": "MIL",
        "conference": "East",
        "division": "Central",
        "altitude_m": 188,
        "aliases": ("Milwaukee", "Bucks"),
    },
    {
        "canonical": "Minnesota Timberwolves",
        "espn_team_id": 16,
        "abbr": "MIN",
        "conference": "West",
        "division": "Northwest",
        "altitude_m": 253,
        "aliases": ("Minnesota", "Timberwolves", "Wolves"),
    },
    {
        "canonical": "New Orleans Pelicans",
        "espn_team_id": 3,
        "abbr": "NO",
        "conference": "West",
        "division": "Southwest",
        "altitude_m": 2,
        "aliases": ("NOP", "New Orleans", "Pelicans", "New Orleans Hornets"),
    },
    {
        "canonical": "New York Knicks",
        "espn_team_id": 18,
        "abbr": "NY",
        "conference": "East",
        "division": "Atlantic",
        "altitude_m": 10,
        "aliases": ("NYK", "New York", "Knicks"),
    },
    {
        "canonical": "Oklahoma City Thunder",
        "espn_team_id": 25,
        "abbr": "OKC",
        "conference": "West",
        "division": "Northwest",
        "altitude_m": 366,
        "aliases": ("Oklahoma City", "Thunder"),
    },
    {
        "canonical": "Orlando Magic",
        "espn_team_id": 19,
        "abbr": "ORL",
        "conference": "East",
        "division": "Southeast",
        "altitude_m": 25,
        "aliases": ("Orlando", "Magic"),
    },
    {
        "canonical": "Philadelphia 76ers",
        "espn_team_id": 20,
        "abbr": "PHI",
        "conference": "East",
        "division": "Atlantic",
        "altitude_m": 12,
        "aliases": ("Philly 76ers", "76ers", "Philadelphia", "Sixers"),
    },
    {
        "canonical": "Phoenix Suns",
        "espn_team_id": 21,
        "abbr": "PHX",
        "conference": "West",
        "division": "Pacific",
        "altitude_m": 331,
        "aliases": ("PHO", "Phoenix", "Suns"),
    },
    {
        "canonical": "Portland Trail Blazers",
        "espn_team_id": 22,
        "abbr": "POR",
        "conference": "West",
        "division": "Northwest",
        "altitude_m": 15,
        "aliases": ("Portland", "Trail Blazers", "Blazers"),
    },
    {
        "canonical": "Sacramento Kings",
        "espn_team_id": 23,
        "abbr": "SAC",
        "conference": "West",
        "division": "Pacific",
        "altitude_m": 9,
        "aliases": ("Sacramento", "Kings"),
    },
    {
        "canonical": "San Antonio Spurs",
        "espn_team_id": 24,
        "abbr": "SA",
        "conference": "West",
        "division": "Southwest",
        "altitude_m": 198,
        "aliases": ("SAS", "San Antonio", "Spurs"),
    },
    {
        "canonical": "Toronto Raptors",
        "espn_team_id": 28,
        "abbr": "TOR",
        "conference": "East",
        "division": "Atlantic",
        "altitude_m": 76,
        "aliases": ("Toronto", "Raptors"),
    },
    {
        "canonical": "Utah Jazz",
        "espn_team_id": 26,
        "abbr": "UTAH",
        "conference": "West",
        "division": "Northwest",
        "altitude_m": 1288,
        "aliases": ("UTA", "Utah", "Jazz"),
    },
    {
        "canonical": "Washington Wizards",
        "espn_team_id": 27,
        "abbr": "WSH",
        "conference": "East",
        "division": "Southeast",
        "altitude_m": 12,
        "aliases": ("WAS", "Washington", "Wizards"),
    },
)


def _normalize_key(text: str) -> str:
    """Normaliza un nombre eliminando tildes, puntuación y espacios redundantes."""
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-zA-Z0-9\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


NBA_TEAMS: dict[str, dict[str, Any]] = {}
_LOOKUP_INDEX: dict[str, str] = {}
_ESPN_ID_INDEX: dict[str, str] = {}

for _item in _RAW_NBA_CATALOG:
    _canon = _item["canonical"]
    _abbr = _item["abbr"]
    _meta = {
        "canonical": _canon,
        "espn_team_id": int(_item["espn_team_id"]),
        "abbr": _abbr,
        "conference": _item["conference"],
        "division": _item["division"],
        "altitude_m": int(_item["altitude_m"]),
        "logo_url": f"https://a.espncdn.com/i/teamlogos/nba/500/{_abbr.lower()}.png",
        "aliases": tuple(_item["aliases"]),
    }
    NBA_TEAMS[_canon] = _meta
    _ESPN_ID_INDEX[str(_meta["espn_team_id"])] = _canon
    for _key_cand in (_canon, _abbr, *_item["aliases"]):
        _norm = _normalize_key(_key_cand)
        if _norm and _norm not in _LOOKUP_INDEX:
            _LOOKUP_INDEX[_norm] = _canon


def canonical_nba_team_name(raw_name: str | None) -> str | None:
    """Resuelve un nombre o abreviatura al nombre canónico oficial de la NBA.

    Retorna `None` si el nombre no corresponde a ninguna de las 30 franquicias
    oficiales (por ejemplo, combinados All-Star o equipos de exhibición).
    """
    if raw_name is None:
        return None
    cleaned = str(raw_name).strip()
    if not cleaned:
        return None
    if cleaned in NBA_TEAMS:
        return cleaned
    if cleaned in _ESPN_ID_INDEX:
        return _ESPN_ID_INDEX[cleaned]
    norm = _normalize_key(cleaned)
    return _LOOKUP_INDEX.get(norm)


def is_official_nba_team(raw_name: str | None) -> bool:
    """Retorna True si el texto corresponde a una de las 30 franquicias oficiales NBA."""
    return canonical_nba_team_name(raw_name) is not None


def get_nba_team_meta(canonical_name: str) -> dict[str, Any]:
    """Devuelve metadatos de una franquicia NBA oficial (acepta alias si resuelve)."""
    canon = canonical_nba_team_name(canonical_name)
    if canon is None:
        raise KeyError(f"Equipo NBA no reconocido: {canonical_name!r}")
    return dict(NBA_TEAMS[canon])


def seed_nba_teams(session: Session, sport_id: int) -> dict[str, Participant]:
    """Siembra o actualiza las 30 franquicias NBA oficiales y sus alias en SQLite."""
    existing_participants = {
        p.canonical_name: p
        for p in session.scalars(
            select(Participant).where(Participant.sport_id == sport_id)
        )
    }

    result: dict[str, Participant] = {}
    alias_rows: list[dict[str, Any]] = []

    for canon, meta in NBA_TEAMS.items():
        country = "Canada" if canon == "Toronto Raptors" else "USA"
        meta_payload = {
            "logo_url": meta["logo_url"],
            "espn_team_id": meta["espn_team_id"],
            "abbr": meta["abbr"],
            "conference": meta["conference"],
            "division": meta["division"],
            "altitude_m": meta["altitude_m"],
        }
        part = existing_participants.get(canon)
        if part is None:
            part = Participant(
                sport_id=sport_id,
                canonical_name=canon,
                country=country,
                metadata_json=meta_payload,
            )
            session.add(part)
            session.flush()
            existing_participants[canon] = part
        else:
            if not part.country:
                part.country = country
            merged = dict(part.metadata_json or {})
            merged.update(meta_payload)
            part.metadata_json = merged

        result[canon] = part

    session.flush()

    for canon, meta in NBA_TEAMS.items():
        pid = result[canon].id
        alias_rows.append({"participant_id": pid, "source": "espn_nba", "alias_name": canon})
        alias_rows.append({"participant_id": pid, "source": "nba_abbr", "alias_name": meta["abbr"]})
        for al in meta["aliases"]:
            alias_rows.append({"participant_id": pid, "source": "nba_alias", "alias_name": al})

    if alias_rows:
        stmt = (
            sqlite_insert(ParticipantAlias)
            .values(alias_rows)
            .on_conflict_do_nothing(index_elements=["source", "alias_name"])
        )
        session.execute(stmt)

    session.flush()
    return result
