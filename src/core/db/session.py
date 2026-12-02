"""Gestión de motor SQLAlchemy y sesiones SQLite con WAL y llaves foráneas."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from src.core.config import get_database_url
from src.core.db.models import Base


def _configure_sqlite(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.execute("PRAGMA temp_store=MEMORY;")
    cursor.close()


def build_engine(database_url: str | None = None) -> Engine:
    url = database_url or get_database_url()
    connect_args = {"timeout": 30} if url.startswith("sqlite") else {}
    engine = create_engine(url, future=True, echo=False, connect_args=connect_args)
    if url.startswith("sqlite"):
        event.listen(engine, "connect", _configure_sqlite)
    return engine


def _run_sqlite_migrations(engine: Engine) -> None:
    """Migraciones idempotentes de esquema SQLite para bases persistentes (db-latest)."""
    if engine.dialect.name != "sqlite":
        return
    with engine.begin() as conn:
        cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(paper_picks)")).fetchall()
        }
        if cols:
            if "closing_fair_prob" not in cols:
                conn.execute(text("ALTER TABLE paper_picks ADD COLUMN closing_fair_prob FLOAT"))
            if "closing_odds_source" not in cols:
                conn.execute(text("ALTER TABLE paper_picks ADD COLUMN closing_odds_source VARCHAR(64)"))
            if "context_multiplier" not in cols:
                conn.execute(
                    text("ALTER TABLE paper_picks ADD COLUMN context_multiplier FLOAT NOT NULL DEFAULT 1.0")
                )
            if "context_note" not in cols:
                conn.execute(text("ALTER TABLE paper_picks ADD COLUMN context_note VARCHAR(240)"))

            # Limpiar posibles duplicados históricos multi-run antes de crear índice único activo
            conn.execute(
                text(
                    """
                    DELETE FROM paper_picks
                    WHERE status != 'void_leakage'
                      AND id NOT IN (
                        SELECT MIN(id) FROM paper_picks
                        WHERE status != 'void_leakage'
                        GROUP BY event_id, market, selection
                      )
                    """
                )
            )
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_paper_pick_active_ems "
                    "ON paper_picks (event_id, market, selection) "
                    "WHERE status != 'void_leakage'"
                )
            )
        conn.execute(text("PRAGMA user_version = 3"))


def init_db(database_url: str | None = None) -> Engine:
    """Crea todas las tablas declaradas en Base y aplica migraciones idempotentes."""
    engine = build_engine(database_url)
    Base.metadata.create_all(engine)
    _run_sqlite_migrations(engine)
    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    """Context manager transaccional seguro."""
    eng = engine or build_engine()
    factory = make_session_factory(eng)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
