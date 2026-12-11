"""Paquete de base de datos relacional multi-deporte (SQLAlchemy 2.0)."""

from src.core.db.models import (
    Base,
    ContextSignal,
    EvalMetric,
    Event,
    EventStat,
    League,
    LlmUsageLog,
    ModelRun,
    PaperCombo,
    PaperPick,
    Participant,
    ParticipantAlias,
    Player,
    PlayerAppearance,
    Prediction,
    Sport,
)
from src.core.db.repository import (
    bulk_upsert_event_stats,
    bulk_upsert_player_appearances,
    bulk_upsert_players,
    get_or_create_participant,
    seed_catalog_from_config,
)
from src.core.db.session import build_engine, init_db, make_session_factory, session_scope

__all__ = [
    "Base",
    "ContextSignal",
    "EvalMetric",
    "Event",
    "EventStat",
    "League",
    "LlmUsageLog",
    "ModelRun",
    "PaperCombo",
    "PaperPick",
    "Participant",
    "ParticipantAlias",
    "Player",
    "PlayerAppearance",
    "Prediction",
    "Sport",
    "build_engine",
    "bulk_upsert_event_stats",
    "bulk_upsert_player_appearances",
    "bulk_upsert_players",
    "get_or_create_participant",
    "seed_catalog_from_config",
    "session_scope",
]
