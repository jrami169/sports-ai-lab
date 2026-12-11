"""Esquema relacional multi-deporte en SQLAlchemy 2.0 (SQLite WAL / PostgreSQL ready).

Regla de arquitectura: src/core/ nunca importa módulos específicos de un deporte.
Todos los conceptos son genéricos: Sport, League, Venue, Participant, Event,
EventStat, ContextSignal, ModelRun, Prediction, EvalMetric y LlmUsageLog.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import (
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Sport(Base):
    __tablename__ = "sports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(64), nullable=False)

    leagues: Mapped[list[League]] = relationship(back_populates="sport")
    participants: Mapped[list[Participant]] = relationship(back_populates="sport")


class League(Base):
    __tablename__ = "leagues"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport_id: Mapped[int] = mapped_column(ForeignKey("sports.id"), nullable=False)
    code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    country: Mapped[str | None] = mapped_column(String(64))
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    sport: Mapped[Sport] = relationship(back_populates="leagues")
    events: Mapped[list[Event]] = relationship(back_populates="league")


class Participant(Base):
    """Equipo (Fútbol/NBA) o Jugador (Tenis)."""

    __tablename__ = "participants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport_id: Mapped[int] = mapped_column(ForeignKey("sports.id"), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(128), nullable=False)
    country: Mapped[str | None] = mapped_column(String(64))
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    sport: Mapped[Sport] = relationship(back_populates="participants")
    aliases: Mapped[list[ParticipantAlias]] = relationship(
        back_populates="participant", cascade="all, delete-orphan"
    )

    __table_args__ = (
        UniqueConstraint("sport_id", "canonical_name", name="uq_participant_sport_name"),
    )


class ParticipantAlias(Base):
    """Mapeo de nombres por fuente externa hacia el nombre canónico."""

    __tablename__ = "participant_aliases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    participant_id: Mapped[int] = mapped_column(
        ForeignKey("participants.id", ondelete="CASCADE"), nullable=False
    )
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    alias_name: Mapped[str] = mapped_column(String(128), nullable=False)

    participant: Mapped[Participant] = relationship(back_populates="aliases")

    __table_args__ = (
        UniqueConstraint("source", "alias_name", name="uq_alias_source_name"),
        Index("ix_alias_lookup", "source", "alias_name"),
    )


class Event(Base):
    """Partido o enfrentamiento 1 vs 1 / equipo vs equipo."""

    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport_id: Mapped[int] = mapped_column(ForeignKey("sports.id"), nullable=False)
    league_id: Mapped[int] = mapped_column(ForeignKey("leagues.id"), nullable=False)
    season: Mapped[str] = mapped_column(String(16), nullable=False)
    matchday: Mapped[int | None] = mapped_column(Integer)
    event_date: Mapped[date] = mapped_column(Date, nullable=False)
    event_datetime_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    home_id: Mapped[int] = mapped_column(ForeignKey("participants.id"), nullable=False)
    away_id: Mapped[int] = mapped_column(ForeignKey("participants.id"), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="scheduled", nullable=False)
    home_score: Mapped[int | None] = mapped_column(Integer)
    away_score: Mapped[int | None] = mapped_column(Integer)
    ht_home_score: Mapped[int | None] = mapped_column(Integer)
    ht_away_score: Mapped[int | None] = mapped_column(Integer)
    external_ids_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    league: Mapped[League] = relationship(back_populates="events")
    home_participant: Mapped[Participant] = relationship(foreign_keys=[home_id])
    away_participant: Mapped[Participant] = relationship(foreign_keys=[away_id])
    stats: Mapped[list[EventStat]] = relationship(
        back_populates="event", cascade="all, delete-orphan"
    )

    __table_args__ = (
        UniqueConstraint(
            "league_id",
            "event_date",
            "home_id",
            "away_id",
            name="uq_event_league_date_teams",
        ),
        Index("ix_events_league_season_date", "league_id", "season", "event_date"),
        Index("ix_events_date", "event_date"),
        Index("ix_events_home_date", "home_id", "event_date"),
        Index("ix_events_away_date", "away_id", "event_date"),
    )


class EventStat(Base):
    """Métricas numéricas tipadas por partido (goles/tiros/xG/PPDA/Elo/cuotas/clima)."""

    __tablename__ = "event_stats"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("events.id", ondelete="CASCADE"), nullable=False
    )
    participant_id: Mapped[int | None] = mapped_column(ForeignKey("participants.id"))
    side: Mapped[str] = mapped_column(String(16), nullable=False)  # home | away | match
    category: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # match_stat | xg | rating | odds
    metric_name: Mapped[str] = mapped_column(String(64), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    recorded_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    event: Mapped[Event] = relationship(back_populates="stats")

    __table_args__ = (
        UniqueConstraint(
            "event_id",
            "side",
            "metric_name",
            "source",
            name="uq_event_stat_key",
        ),
        Index("ix_event_stats_event_cat", "event_id", "category"),
        Index("ix_event_stats_metric", "metric_name", "source"),
    )


class ContextSignal(Base):
    """Señales contextuales estructuradas extraídas por LLM (Pilar 2, 4 y 5)."""

    __tablename__ = "context_signals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("events.id", ondelete="CASCADE"), nullable=False
    )
    participant_id: Mapped[int | None] = mapped_column(ForeignKey("participants.id"))
    signal_type: Mapped[str] = mapped_column(String(64), nullable=False)
    impact_level: Mapped[str] = mapped_column(String(16), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[str | None] = mapped_column(String(512))
    extracted_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    expires_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    raw_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)


class ModelRun(Base):
    """Registro versionado de cada entrenamiento o corrida de backtest."""

    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport_id: Mapped[int] = mapped_column(ForeignKey("sports.id"), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    run_type: Mapped[str] = mapped_column(
        String(32), default="backtest", nullable=False
    )  # backtest | production
    train_window_desc: Mapped[str | None] = mapped_column(String(128))
    params_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class Prediction(Base):
    """Predicción sellada antes del inicio del evento (regla anti-fuga)."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("events.id", ondelete="CASCADE"), nullable=False
    )
    model_run_id: Mapped[int] = mapped_column(
        ForeignKey("model_runs.id", ondelete="CASCADE"), nullable=False
    )
    market: Mapped[str] = mapped_column(String(64), nullable=False)
    prediction_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "event_id", "model_run_id", "market", name="uq_prediction_event_run_market"
        ),
        Index("ix_predictions_market", "market", "model_run_id"),
    )


class EvalMetric(Base):
    """Métricas agregadas de auditoría por corrida, liga y mercado (Pilar 3)."""

    __tablename__ = "eval_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_run_id: Mapped[int] = mapped_column(
        ForeignKey("model_runs.id", ondelete="CASCADE"), nullable=False
    )
    league_id: Mapped[int | None] = mapped_column(ForeignKey("leagues.id"))
    market: Mapped[str] = mapped_column(String(64), nullable=False)
    metric_name: Mapped[str] = mapped_column(String(64), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    n_samples: Mapped[int] = mapped_column(Integer, nullable=False)
    evaluated_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class LlmUsageLog(Base):
    """Registro FinOps de llamadas a Ollama local y Gemini Free Tier (Pilar 6)."""

    __tablename__ = "llm_usage_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int | None] = mapped_column(ForeignKey("events.id"))
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class PaperPick(Base):
    """Pick sellado pre-partido con gestión de stake (Kelly 0.25x máx 5% + Flat 1u) y liquidación post-partido."""

    __tablename__ = "paper_picks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("events.id", ondelete="CASCADE"), nullable=False
    )
    model_run_id: Mapped[int] = mapped_column(
        ForeignKey("model_runs.id", ondelete="CASCADE"), nullable=False
    )
    market: Mapped[str] = mapped_column(String(64), nullable=False)
    selection: Mapped[str] = mapped_column(String(64), nullable=False)
    selection_label: Mapped[str] = mapped_column(String(128), nullable=False)
    odds_key: Mapped[str] = mapped_column(String(64), nullable=False)
    odds_source: Mapped[str] = mapped_column(String(64), nullable=False)
    model_prob: Mapped[float] = mapped_column(Float, nullable=False)
    market_odds: Mapped[float] = mapped_column(Float, nullable=False)
    market_fair_prob: Mapped[float | None] = mapped_column(Float)
    edge: Mapped[float | None] = mapped_column(Float)
    ev: Mapped[float] = mapped_column(Float, nullable=False)
    stake_kelly: Mapped[float] = mapped_column(Float, nullable=False)
    stake_flat: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    context_multiplier: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    context_note: Mapped[str | None] = mapped_column(String(240))
    bankroll_at_pick: Mapped[float] = mapped_column(Float, default=100.0, nullable=False)
    closing_odds: Mapped[float | None] = mapped_column(Float)
    closing_fair_prob: Mapped[float | None] = mapped_column(Float)
    closing_odds_source: Mapped[str | None] = mapped_column(String(64))
    clv_pct: Mapped[float | None] = mapped_column(Float)
    status: Mapped[str] = mapped_column(
        String(24), default="pending", nullable=False
    )  # pending | won | lost | void | void_leakage
    pnl_kelly: Mapped[float | None] = mapped_column(Float)
    pnl_flat: Mapped[float | None] = mapped_column(Float)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    settled_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        UniqueConstraint(
            "event_id",
            "model_run_id",
            "market",
            "selection",
            name="uq_paper_pick_event_run_market_sel",
        ),
        Index("ix_paper_picks_status_event", "status", "event_id"),
    )


class PaperCombo(Base):
    """Combinada sellada pre-partido (ej. Doble de 2 partidos con cuotas reales) para auditoría de rendimiento."""

    __tablename__ = "paper_combos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport_id: Mapped[int] = mapped_column(ForeignKey("sports.id"), nullable=False)
    model_run_id: Mapped[int] = mapped_column(
        ForeignKey("model_runs.id", ondelete="CASCADE"), nullable=False
    )
    combo_type: Mapped[str] = mapped_column(
        String(32), default="parlay_2", nullable=False
    )  # parlay_2
    combo_key: Mapped[str] = mapped_column(String(220), unique=True, nullable=False)
    event_date: Mapped[date] = mapped_column(Date, nullable=False)
    earliest_kickoff_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    profile: Mapped[str] = mapped_column(String(64), default="Doble Equilibrada", nullable=False)
    label: Mapped[str] = mapped_column(String(280), nullable=False)
    legs_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    joint_prob: Mapped[float] = mapped_column(Float, nullable=False)
    combined_odds: Mapped[float] = mapped_column(Float, nullable=False)
    fair_odds: Mapped[float | None] = mapped_column(Float)
    ev: Mapped[float] = mapped_column(Float, nullable=False)
    edge: Mapped[float | None] = mapped_column(Float)
    stake_kelly: Mapped[float] = mapped_column(Float, nullable=False)
    stake_flat: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    bankroll_at_pick: Mapped[float] = mapped_column(Float, default=100.0, nullable=False)
    status: Mapped[str] = mapped_column(
        String(24), default="pending", nullable=False
    )  # pending | won | lost | void | void_leakage
    pnl_kelly: Mapped[float | None] = mapped_column(Float)
    pnl_flat: Mapped[float | None] = mapped_column(Float)
    created_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    settled_at_utc: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        Index("ix_paper_combos_status_date", "status", "event_date"),
    )


class Player(Base):
    """Jugador individual multi-deporte (NBA, Fútbol, Tenis) con ID externo canónico."""

    __tablename__ = "players"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport_id: Mapped[int] = mapped_column(ForeignKey("sports.id"), nullable=False)
    external_source: Mapped[str] = mapped_column(String(32), nullable=False)
    external_id: Mapped[str] = mapped_column(String(64), nullable=False)
    full_name: Mapped[str] = mapped_column(String(128), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(128), nullable=False)
    position: Mapped[str | None] = mapped_column(String(16))

    __table_args__ = (
        UniqueConstraint(
            "sport_id",
            "external_source",
            "external_id",
            name="uq_player_sport_src_ext",
        ),
        Index("ix_players_sport_norm_name", "sport_id", "normalized_name"),
    )


class PlayerAppearance(Base):
    """Aparición individual por partido (compacta y numérica) para ratings causales sin fuga temporal."""

    __tablename__ = "player_appearances"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("events.id", ondelete="CASCADE"), nullable=False
    )
    player_id: Mapped[int] = mapped_column(
        ForeignKey("players.id", ondelete="CASCADE"), nullable=False
    )
    participant_id: Mapped[int] = mapped_column(
        ForeignKey("participants.id"), nullable=False
    )
    side: Mapped[str] = mapped_column(String(8), nullable=False)  # home | away
    minutes: Mapped[float] = mapped_column(Float, nullable=False)
    starter: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    off_box_raw: Mapped[float | None] = mapped_column(Float)
    def_box_raw: Mapped[float | None] = mapped_column(Float)
    plus_minus: Mapped[float | None] = mapped_column(Float)

    __table_args__ = (
        UniqueConstraint(
            "event_id",
            "player_id",
            name="uq_player_appearance_event_player",
        ),
        Index("ix_player_appearances_event", "event_id"),
        Index("ix_player_appearances_player", "player_id"),
    )
