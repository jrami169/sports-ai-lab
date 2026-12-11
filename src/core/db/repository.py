"""Funciones repositorio multi-deporte para poblar catálogos y hacer upserts seguros."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from src.core.config import get_sports_config
from src.core.db.models import (
    EventStat,
    League,
    Participant,
    ParticipantAlias,
    Player,
    PlayerAppearance,
    Sport,
    utc_now,
)


SPORT_DISPLAY_NAMES = {
    "football": "Football",
    "nba": "Basketball (NBA)",
    "tennis": "Tennis",
}


def seed_catalog_from_config(session: Session) -> dict[str, int]:
    """Siembra deportes y ligas declarados en config/sports_config.yaml."""
    cfg = get_sports_config()
    sports_cfg: dict[str, Any] = cfg.get("sports", {})
    counts = {"sports_created": 0, "leagues_created": 0}

    for sport_code, sport_block in sports_cfg.items():
        sport = session.scalar(select(Sport).where(Sport.code == sport_code))
        if sport is None:
            sport = Sport(
                code=sport_code,
                name=SPORT_DISPLAY_NAMES.get(sport_code, sport_code.title()),
            )
            session.add(sport)
            session.flush()
            counts["sports_created"] += 1

        leagues_list = sport_block.get("leagues", [])
        for league_def in leagues_list:
            code = league_def["code"]
            existing = session.scalar(select(League).where(League.code == code))
            meta = {
                k: v
                for k, v in league_def.items()
                if k not in {"code", "name", "country"}
            }
            if existing is None:
                session.add(
                    League(
                        sport_id=sport.id,
                        code=code,
                        name=league_def["name"],
                        country=league_def.get("country"),
                        metadata_json=meta or None,
                    )
                )
                counts["leagues_created"] += 1
            else:
                existing.name = league_def["name"]
                existing.country = league_def.get("country")
                existing.metadata_json = meta or None

        for tour in sport_block.get("tours", []):
            code = f"TENNIS-{tour}"
            existing = session.scalar(select(League).where(League.code == code))
            if existing is None:
                session.add(
                    League(
                        sport_id=sport.id,
                        code=code,
                        name=tour,
                        country="International",
                        metadata_json={"tour": tour},
                    )
                )
                counts["leagues_created"] += 1

    session.flush()
    return counts


def get_or_create_participant(
    session: Session,
    sport_id: int,
    canonical_name: str,
    country: str | None = None,
    aliases: dict[str, list[str]] | None = None,
) -> Participant:
    participant = session.scalar(
        select(Participant).where(
            Participant.sport_id == sport_id,
            Participant.canonical_name == canonical_name,
        )
    )
    if participant is None:
        participant = Participant(
            sport_id=sport_id,
            canonical_name=canonical_name,
            country=country,
        )
        session.add(participant)
        session.flush()
    else:
        if country and not participant.country:
            participant.country = country

    if aliases:
        for source, names in aliases.items():
            for alias_name in names:
                stmt = (
                    sqlite_insert(ParticipantAlias)
                    .values(
                        participant_id=participant.id,
                        source=source,
                        alias_name=alias_name,
                    )
                    .on_conflict_do_nothing(index_elements=["source", "alias_name"])
                )
                session.execute(stmt)
    return participant


def bulk_upsert_event_stats(session: Session, rows: list[dict[str, Any]]) -> int:
    """Inserta o actualiza métricas en event_stats de forma idempotente (batch SQLite)."""
    if not rows:
        return 0
    chunk_size = 500
    total = 0
    for i in range(0, len(rows), chunk_size):
        chunk = rows[i : i + chunk_size]
        stmt = sqlite_insert(EventStat).values(chunk)
        stmt = stmt.on_conflict_do_update(
            index_elements=["event_id", "side", "metric_name", "source"],
            set_={
                "metric_value": stmt.excluded.metric_value,
                "participant_id": stmt.excluded.participant_id,
                "category": stmt.excluded.category,
                "recorded_at_utc": utc_now(),
            },
        )
        session.execute(stmt)
        total += len(chunk)
    return total


def bulk_upsert_players(session: Session, rows: list[dict[str, Any]]) -> int:
    """Inserta o actualiza jugadores en `players` de forma idempotente (batch SQLite)."""
    if not rows:
        return 0
    chunk_size = 500
    total = 0
    for i in range(0, len(rows), chunk_size):
        chunk = rows[i : i + chunk_size]
        stmt = sqlite_insert(Player).values(chunk)
        stmt = stmt.on_conflict_do_update(
            index_elements=["sport_id", "external_source", "external_id"],
            set_={
                "full_name": stmt.excluded.full_name,
                "normalized_name": stmt.excluded.normalized_name,
                "position": stmt.excluded.position,
            },
        )
        session.execute(stmt)
        total += len(chunk)
    return total


def bulk_upsert_player_appearances(session: Session, rows: list[dict[str, Any]]) -> int:
    """Inserta o actualiza apariciones individuales en `player_appearances` (batch SQLite)."""
    if not rows:
        return 0
    chunk_size = 500
    total = 0
    for i in range(0, len(rows), chunk_size):
        chunk = rows[i : i + chunk_size]
        stmt = sqlite_insert(PlayerAppearance).values(chunk)
        stmt = stmt.on_conflict_do_update(
            index_elements=["event_id", "player_id"],
            set_={
                "participant_id": stmt.excluded.participant_id,
                "side": stmt.excluded.side,
                "minutes": stmt.excluded.minutes,
                "starter": stmt.excluded.starter,
                "off_box_raw": stmt.excluded.off_box_raw,
                "def_box_raw": stmt.excluded.def_box_raw,
                "plus_minus": stmt.excluded.plus_minus,
            },
        )
        session.execute(stmt)
        total += len(chunk)
    return total
