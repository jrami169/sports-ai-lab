"""Pruebas unitarias de esquema SQLite multi-deporte, normalización y anti-fuga en ingesta."""

from __future__ import annotations

from datetime import date

import pandas as pd
from sqlalchemy import func, select, text

from src.core.db import (
    Event,
    EventStat,
    League,
    Participant,
    Sport,
    bulk_upsert_event_stats,
    get_or_create_participant,
    init_db,
    seed_catalog_from_config,
    session_scope,
)
from src.sports.football.ingest import (
    _is_valid_match_csv,
    _lookup_elo_pre_match,
    compute_local_elo,
)
from src.sports.football.team_mapping import canonical_team_name, resolve_club


def test_init_db_wal_fk_and_seed(tmp_path) -> None:
    db_file = tmp_path / "test_lab.db"
    engine = init_db(f"sqlite:///{db_file.as_posix()}")

    with engine.connect() as conn:
        journal = conn.execute(text("PRAGMA journal_mode;")).scalar()
        fk = conn.execute(text("PRAGMA foreign_keys;")).scalar()
        assert str(journal).lower() == "wal"
        assert fk == 1

    with session_scope(engine) as session:
        counts_1 = seed_catalog_from_config(session)
        assert counts_1["sports_created"] == 3
        assert counts_1["leagues_created"] >= 8
        # Idempotencia al volver a sembrar
        counts_2 = seed_catalog_from_config(session)
        assert counts_2["sports_created"] == 0
        assert counts_2["leagues_created"] == 0

        n_sports = session.scalar(select(func.count(Sport.id)))
        n_leagues = session.scalar(select(func.count(League.id)))
        assert n_sports == 3
        assert n_leagues >= 8


def test_team_mapping_aliases_across_sources() -> None:
    cases = {
        "Man United": "Manchester United",
        "Man Utd": "Manchester United",
        "ManUnited": "Manchester United",
        "Nott'm Forest": "Nottingham Forest",
        "Ath Madrid": "Atletico Madrid",
        "Ath Bilbao": "Athletic Club",
        "Ein Frankfurt": "Eintracht Frankfurt",
        "M'gladbach": "Borussia M.Gladbach",
        "FC Koln": "FC Cologne",
        "RB Leipzig": "RasenBallsport Leipzig",
        "Internazionale": "Inter",
        "Verona": "Hellas Verona",
        "Spal": "SPAL",
        "Atlético de Madrid": "Atletico Madrid",
        "RC Deportivo": "Deportivo La Coruna",
        "RCD Espanyol de Barcelona": "Espanyol",
        "Coventry": "Coventry",
        "R. Racing Club": "Racing Santander",
        "SV 07 Elversberg": "Elversberg",
    }
    for raw, expected in cases.items():
        assert canonical_team_name(raw) == expected
        club = resolve_club(raw)
        assert club is not None


def test_clubelo_lookup_strictly_pre_match() -> None:
    df = pd.DataFrame(
        {
            "From": [date(2024, 8, 1), date(2024, 8, 18)],
            "To": [date(2024, 8, 17), date(2024, 8, 24)],
            "Elo": [1950.0, 1962.5],
        }
    )
    # Partido el 17 de agosto debe leer 1950.0 (no 1962.5 del 18 de agosto)
    assert _lookup_elo_pre_match(df, date(2024, 8, 17)) == 1950.0
    # Partido el 24 de agosto debe leer 1962.5
    assert _lookup_elo_pre_match(df, date(2024, 8, 24)) == 1962.5
    # Fecha anterior al primer registro -> None
    assert _lookup_elo_pre_match(df, date(2024, 7, 15)) is None


def test_upsert_event_stats_idempotent(tmp_path) -> None:
    db_file = tmp_path / "test_stats.db"
    engine = init_db(f"sqlite:///{db_file.as_posix()}")

    with session_scope(engine) as session:
        seed_catalog_from_config(session)
        sport = session.scalar(select(Sport).where(Sport.code == "football"))
        league = session.scalar(select(League).where(League.code == "ENG-Premier League"))
        p1 = get_or_create_participant(session, sport.id, "Arsenal", "England")
        p2 = get_or_create_participant(session, sport.id, "Chelsea", "England")
        ev = Event(
            sport_id=sport.id,
            league_id=league.id,
            season="2024-25",
            event_date=date(2024, 11, 10),
            home_id=p1.id,
            away_id=p2.id,
            status="finished",
            home_score=2,
            away_score=1,
        )
        session.add(ev)
        session.flush()

        rows = [
            {
                "event_id": ev.id,
                "participant_id": p1.id,
                "side": "home",
                "category": "xg",
                "metric_name": "npxg",
                "metric_value": 1.85,
                "source": "understat",
            }
        ]
        bulk_upsert_event_stats(session, rows)
        rows[0]["metric_value"] = 1.92
        bulk_upsert_event_stats(session, rows)

        all_stats = list(session.scalars(select(EventStat).where(EventStat.event_id == ev.id)))
        assert len(all_stats) == 1
        assert all_stats[0].metric_value == 1.92


def test_is_valid_match_csv_rejects_html() -> None:
    assert not _is_valid_match_csv(b"<!DOCTYPE html><html><body>Bloqueado</body></html>")
    assert _is_valid_match_csv(b"Date,HomeTeam,AwayTeam,FTHG,FTAG\n16/08/2024,Arsenal,Wolves,2,0\n")
    assert _is_valid_match_csv(b"gw,date,time,home,away,ft_home,ft_away\n1,2026-08-15,15:00,Arsenal,Chelsea,2,1\n")


def test_compute_local_elo_zero_leakage_and_season_regression(tmp_path) -> None:
    db_file = tmp_path / "test_elo.db"
    engine = init_db(f"sqlite:///{db_file.as_posix()}")

    with session_scope(engine) as session:
        seed_catalog_from_config(session)
        sport = session.scalar(select(Sport).where(Sport.code == "football"))
        league = session.scalar(select(League).where(League.code == "ENG-Premier League"))
        p1 = get_or_create_participant(session, sport.id, "Arsenal", "England")
        p2 = get_or_create_participant(session, sport.id, "Chelsea", "England")

        ev1 = Event(
            sport_id=sport.id, league_id=league.id, season="2023-24",
            event_date=date(2024, 5, 1), home_id=p1.id, away_id=p2.id,
            status="finished", home_score=3, away_score=0,
        )
        ev2 = Event(
            sport_id=sport.id, league_id=league.id, season="2024-25",
            event_date=date(2024, 8, 18), home_id=p2.id, away_id=p1.id,
            status="finished", home_score=1, away_score=1,
        )
        session.add_all([ev1, ev2])
        session.flush()

        res = compute_local_elo(session)
        assert res["matched_event_sides"] == 4

        e1_home = session.scalar(
            select(EventStat.metric_value).where(
                EventStat.event_id == ev1.id, EventStat.side == "home", EventStat.metric_name == "elo_pre"
            )
        )
        e2_away = session.scalar(
            select(EventStat.metric_value).where(
                EventStat.event_id == ev2.id, EventStat.side == "away", EventStat.metric_name == "elo_pre"
            )
        )
        # Antes del primer partido ambos inician en 1500.0 (cero fuga del resultado 3-0)
        assert e1_home == 1500.0
        # Al iniciar la nueva temporada, Arsenal (ev2 away) mantiene ventaja > 1500 pero regresada 25 %
        assert e2_away is not None and 1505.0 < e2_away < 1525.0


def test_compute_local_elo_promoted_and_returning_clubs_no_phantom_inflation(tmp_path) -> None:
    """Equipos debutantes o ausentes >=1 temporada no deben inflarse hacia 1500.0."""
    db_file = tmp_path / "test_elo_promoted.db"
    engine = init_db(f"sqlite:///{db_file.as_posix()}")

    with session_scope(engine) as session:
        seed_catalog_from_config(session)
        sport = session.scalar(select(Sport).where(Sport.code == "football"))
        league = session.scalar(select(League).where(League.code == "ENG-Premier League"))
        ars = get_or_create_participant(session, sport.id, "Arsenal", "England")
        che = get_or_create_participant(session, sport.id, "Chelsea", "England")
        hull = get_or_create_participant(session, sport.id, "Hull", "England")
        elv = get_or_create_participant(session, sport.id, "Elversberg", "Germany")

        # Temporada 1: Hull pierde fuerte ante Arsenal -> Elo baja por debajo de 1500
        ev1 = Event(
            sport_id=sport.id, league_id=league.id, season="2022-23",
            event_date=date(2023, 5, 1), home_id=ars.id, away_id=hull.id,
            status="finished", home_score=4, away_score=0,
        )
        # Temporadas 2..4: Hull ausente (en segunda división); solo juegan Arsenal y Chelsea
        ev2 = Event(
            sport_id=sport.id, league_id=league.id, season="2023-24",
            event_date=date(2024, 5, 1), home_id=ars.id, away_id=che.id,
            status="finished", home_score=1, away_score=1,
        )
        ev3 = Event(
            sport_id=sport.id, league_id=league.id, season="2024-25",
            event_date=date(2025, 5, 1), home_id=che.id, away_id=ars.id,
            status="finished", home_score=1, away_score=1,
        )
        # Temporada 5: Hull regresa y Elversberg debuta por primera vez
        ev4 = Event(
            sport_id=sport.id, league_id=league.id, season="2025-26",
            event_date=date(2025, 8, 20), home_id=hull.id, away_id=elv.id,
            status="finished", home_score=1, away_score=0,
        )
        session.add_all([ev1, ev2, ev3, ev4])
        session.flush()

        compute_local_elo(session)

        hull_return = session.scalar(
            select(EventStat.metric_value).where(
                EventStat.event_id == ev4.id, EventStat.side == "home", EventStat.metric_name == "elo_pre"
            )
        )
        elv_debut = session.scalar(
            select(EventStat.metric_value).where(
                EventStat.event_id == ev4.id, EventStat.side == "away", EventStat.metric_name == "elo_pre"
            )
        )
        # Ni el equipo que retorna tras años fuera ni el debutante arrancan cerca de 1500
        assert hull_return is not None and hull_return <= 1410.0
        assert elv_debut == 1410.0
