"""Pruebas unitarias para Hito 2.1 (Catálogo NBA, Ingesta Histórica, ESPN Diario y Elo)."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pandas as pd
import pytest
from sqlalchemy import create_engine, event as sa_event, select
from sqlalchemy.orm import sessionmaker

from src.core.db.models import Base, Event, EventStat, League, Participant, Sport
from src.sports.nba.ingest import (
    compute_and_store_nba_elo,
    compute_derived_box_metrics,
    ingest_nba_historical_sportsdataverse,
    ingest_upcoming_fixtures_nba_espn,
    sync_recent_finished_nba_espn,
)
from src.sports.nba.team_mapping import (
    NBA_TEAMS,
    canonical_nba_team_name,
    get_nba_team_meta,
    is_official_nba_team,
)


def _make_memory_session():
    engine = create_engine("sqlite:///:memory:", future=True)

    @sa_event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _rec):
        dbapi_conn.execute("PRAGMA foreign_keys=ON;")

    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    return SessionLocal()


def test_nba_team_mapping_canonical_aliases_and_allstar_filter():
    assert len(NBA_TEAMS) == 30

    assert canonical_nba_team_name("Los Angeles Clippers") == "LA Clippers"
    assert canonical_nba_team_name("LA Clippers") == "LA Clippers"
    assert canonical_nba_team_name("LA Lakers") == "Los Angeles Lakers"
    assert canonical_nba_team_name("GSW") == "Golden State Warriors"
    assert canonical_nba_team_name("GS") == "Golden State Warriors"
    assert canonical_nba_team_name("NOP") == "New Orleans Pelicans"
    assert canonical_nba_team_name("NO") == "New Orleans Pelicans"
    assert canonical_nba_team_name("NYK") == "New York Knicks"
    assert canonical_nba_team_name("NY") == "New York Knicks"
    assert canonical_nba_team_name("UTA") == "Utah Jazz"
    assert canonical_nba_team_name("UTAH") == "Utah Jazz"
    assert canonical_nba_team_name("WAS") == "Washington Wizards"
    assert canonical_nba_team_name("WSH") == "Washington Wizards"
    assert canonical_nba_team_name("BRK") == "Brooklyn Nets"
    assert canonical_nba_team_name("BKN") == "Brooklyn Nets"
    assert canonical_nba_team_name("CHO") == "Charlotte Hornets"
    assert canonical_nba_team_name("76ers") == "Philadelphia 76ers"

    assert canonical_nba_team_name("Team LeBron") is None
    assert canonical_nba_team_name("World") is None
    assert is_official_nba_team("World") is False
    assert is_official_nba_team("Denver Nuggets") is True

    den_meta = get_nba_team_meta("Denver Nuggets")
    assert den_meta["altitude_m"] == 1609
    assert den_meta["logo_url"] == "https://a.espncdn.com/i/teamlogos/nba/500/den.png"


def test_nba_historical_ingest_box_metrics_filtering_and_idempotency():
    session = _make_memory_session()

    # 1 partido Regular (season_type=2), 1 Pretemporada (season_type=1), 1 All-Star (Team LeBron vs World)
    df = pd.DataFrame(
        [
            {
                "game_id": 401909452,
                "season": 2027,
                "season_type": 2,
                "game_date": "2026-12-05",
                "game_date_time": "2026-12-05T19:30:00.000000-0500",
                "team_display_name": "Detroit Pistons",
                "team_home_away": "home",
                "team_score": 103,
                "field_goals_made": 40,
                "field_goals_attempted": 87,
                "three_point_field_goals_made": 13,
                "three_point_field_goals_attempted": 33,
                "free_throws_made": 10,
                "free_throws_attempted": 14,
                "offensive_rebounds": 8,
                "defensive_rebounds": 23,
                "total_rebounds": 31,
                "assists": 24,
                "steals": 12,
                "blocks": 5,
                "turnovers": 9,
                "total_turnovers": 9,
                "fouls": 18,
                "fast_break_points": float("nan"),  # NaN debe omitirse sin romper upsert
                "points_in_paint": 44,
                "turnover_points": 15,
            },
            {
                "game_id": 401909452,
                "season": 2027,
                "season_type": 2,
                "game_date": "2026-12-05",
                "game_date_time": "2026-12-05T19:30:00.000000-0500",
                "team_display_name": "Boston Celtics",
                "team_home_away": "away",
                "team_score": 117,
                "field_goals_made": 45,
                "field_goals_attempted": 84,
                "three_point_field_goals_made": 11,
                "three_point_field_goals_attempted": 29,
                "free_throws_made": 16,
                "free_throws_attempted": 21,
                "offensive_rebounds": 11,
                "defensive_rebounds": 35,
                "total_rebounds": 46,
                "assists": 27,
                "steals": 6,
                "blocks": 6,
                "turnovers": 14,
                "total_turnovers": 17,
                "fouls": 14,
                "fast_break_points": 12,
                "points_in_paint": 50,
                "turnover_points": 18,
            },
            # Pretemporada -> ignorar
            {
                "game_id": 401900001,
                "season": 2027,
                "season_type": 1,
                "game_date": "2026-10-05",
                "game_date_time": "2026-10-05T19:00:00-0400",
                "team_display_name": "Miami Heat",
                "team_home_away": "home",
                "team_score": 98,
                "field_goals_made": 35,
                "field_goals_attempted": 80,
                "three_point_field_goals_made": 10,
                "three_point_field_goals_attempted": 30,
                "free_throws_made": 18,
                "free_throws_attempted": 22,
                "offensive_rebounds": 9,
                "defensive_rebounds": 30,
                "total_rebounds": 39,
                "total_turnovers": 12,
            },
            {
                "game_id": 401900001,
                "season": 2027,
                "season_type": 1,
                "game_date": "2026-10-05",
                "game_date_time": "2026-10-05T19:00:00-0400",
                "team_display_name": "Atlanta Hawks",
                "team_home_away": "away",
                "team_score": 92,
                "field_goals_made": 34,
                "field_goals_attempted": 82,
                "three_point_field_goals_made": 9,
                "three_point_field_goals_attempted": 28,
                "free_throws_made": 15,
                "free_throws_attempted": 20,
                "offensive_rebounds": 8,
                "defensive_rebounds": 29,
                "total_rebounds": 37,
                "total_turnovers": 14,
            },
            # All-Star -> ignorar
            {
                "game_id": 401909999,
                "season": 2027,
                "season_type": 2,
                "game_date": "2026-02-15",
                "game_date_time": "2026-02-15T20:00:00-0500",
                "team_display_name": "Team LeBron",
                "team_home_away": "home",
                "team_score": 150,
            },
            {
                "game_id": 401909999,
                "season": 2027,
                "season_type": 2,
                "game_date": "2026-02-15",
                "game_date_time": "2026-02-15T20:00:00-0500",
                "team_display_name": "World",
                "team_home_away": "away",
                "team_score": 145,
            },
        ]
    )

    loader = lambda y: df if y == 2027 else None
    res1 = ingest_nba_historical_sportsdataverse(session, start_year=2027, end_year=2027, csv_loader=loader)
    assert res1["events_inserted"] == 1
    assert res1["skipped_games"] == 1  # All-Star; pretemporada se filtró antes por season_type

    events = session.scalars(select(Event)).all()
    assert len(events) == 1
    ev = events[0]
    assert ev.season == "2026-27"
    assert ev.home_score == 103
    assert ev.away_score == 117
    assert ev.status == "finished"

    # Verificar fórmulas Dean Oliver sobre el box score
    poss_h = 87 + 0.44 * 14 - 8 + 9
    poss_a = 84 + 0.44 * 21 - 11 + 17
    exp_poss = round(0.5 * (poss_h + poss_a), 2)
    exp_ortg_h = round(100.0 * 103 / (0.5 * (poss_h + poss_a)), 3)
    exp_drtg_h = round(100.0 * 117 / (0.5 * (poss_h + poss_a)), 3)
    exp_efg_h = round((40 + 0.5 * 13) / 87, 4)
    exp_tov_h = round(9 / (87 + 0.44 * 14 + 9), 4)
    exp_oreb_h = round(8 / (8 + 35), 4)
    exp_ftr_h = round(14 / 87, 4)

    home_stats = {
        s.metric_name: s.metric_value
        for s in session.scalars(
            select(EventStat).where(EventStat.event_id == ev.id, EventStat.side == "home")
        )
    }
    assert home_stats["possessions"] == pytest.approx(exp_poss, abs=1e-2)
    assert home_stats["ortg"] == pytest.approx(exp_ortg_h, abs=1e-3)
    assert home_stats["drtg"] == pytest.approx(exp_drtg_h, abs=1e-3)
    assert home_stats["efg_pct"] == pytest.approx(exp_efg_h, abs=1e-4)
    assert home_stats["tov_pct"] == pytest.approx(exp_tov_h, abs=1e-4)
    assert home_stats["oreb_pct"] == pytest.approx(exp_oreb_h, abs=1e-4)
    assert home_stats["ftr"] == pytest.approx(exp_ftr_h, abs=1e-4)
    assert "fast_break_pts" not in home_stats  # NaN filtrado

    # Idempotencia al ejecutar una segunda vez
    res2 = ingest_nba_historical_sportsdataverse(session, start_year=2027, end_year=2027, csv_loader=loader)
    assert res2["events_inserted"] == 0
    assert res2["events_updated"] == 1
    assert session.query(Event).count() == 1


def test_nba_elo_chronological_zero_leakage_and_season_carryover():
    session = _make_memory_session()
    sp = Sport(code="nba", name="Basketball (NBA)")
    session.add(sp)
    session.flush()
    lg = League(sport_id=sp.id, code="USA-NBA", name="NBA", country="USA")
    session.add(lg)
    session.flush()
    bos = Participant(sport_id=sp.id, canonical_name="Boston Celtics")
    lal = Participant(sport_id=sp.id, canonical_name="Los Angeles Lakers")
    session.add_all([bos, lal])
    session.flush()

    ev1 = Event(
        sport_id=sp.id,
        league_id=lg.id,
        season="2025-26",
        event_date=date(2026, 3, 1),
        event_datetime_utc=datetime(2026, 3, 2, 0, 30, tzinfo=timezone.utc),
        home_id=bos.id,
        away_id=lal.id,
        status="finished",
        home_score=120,
        away_score=100,
    )
    ev2 = Event(
        sport_id=sp.id,
        league_id=lg.id,
        season="2026-27",
        event_date=date(2026, 10, 22),
        event_datetime_utc=datetime(2026, 10, 23, 0, 0, tzinfo=timezone.utc),
        home_id=lal.id,
        away_id=bos.id,
        status="finished",
        home_score=110,
        away_score=105,
    )
    ev3 = Event(
        sport_id=sp.id,
        league_id=lg.id,
        season="2026-27",
        event_date=date(2026, 10, 25),
        event_datetime_utc=datetime(2026, 10, 26, 0, 0, tzinfo=timezone.utc),
        home_id=bos.id,
        away_id=lal.id,
        status="scheduled",
    )
    session.add_all([ev1, ev2, ev3])
    session.commit()

    res = compute_and_store_nba_elo(session, k_factor=20.0, hca=70.0, season_carryover=0.75)
    assert res["finished_processed"] == 2
    assert res["scheduled_assigned"] == 1

    def _elo_map(ev_id: int) -> dict[str, float]:
        return {
            r.side: r.metric_value
            for r in session.scalars(
                select(EventStat).where(EventStat.event_id == ev_id, EventStat.metric_name == "elo_pre")
            )
        }

    # Partido 1: ambos arrancan en 1500
    e1 = _elo_map(ev1.id)
    assert e1["home"] == 1500.0
    assert e1["away"] == 1500.0

    # Cálculo esperado tras partido 1 + carryover 0.75 hacia temporada 2026-27
    diff_1 = 70.0
    exp_1 = 1.0 / (1.0 + 10.0 ** (-diff_1 / 400.0))
    mov_1 = ((20 + 3.0) ** 0.8) / (7.5 + 0.006 * diff_1)
    delta_1 = 20.0 * mov_1 * (1.0 - exp_1)
    bos_s2_expected = round(0.75 * (1500.0 + delta_1) + 0.25 * 1500.0, 2)
    lal_s2_expected = round(0.75 * (1500.0 - delta_1) + 0.25 * 1500.0, 2)

    e2 = _elo_map(ev2.id)
    assert e2["home"] == pytest.approx(lal_s2_expected, abs=0.02)
    assert e2["away"] == pytest.approx(bos_s2_expected, abs=0.02)

    # Partido 3 (scheduled): recibe el rating actualizado tras partido 2 sin alterarlo
    e3 = _elo_map(ev3.id)
    assert e3["home"] < e2["away"]  # Boston perdió partido 2, bajó su Elo
    assert e3["away"] > e2["home"]  # Lakers ganaron partido 2, subió su Elo

    # Verificar nuevos defaults recalibrados (hca=50.0, season_carryover=0.55)
    res_def = compute_and_store_nba_elo(session)
    assert res_def["finished_processed"] == 2
    diff_def = 50.0
    exp_def = 1.0 / (1.0 + 10.0 ** (-diff_def / 400.0))
    mov_def = ((20 + 3.0) ** 0.8) / (7.5 + 0.006 * diff_def)
    delta_def = 20.0 * mov_def * (1.0 - exp_def)
    bos_s2_def = round(0.55 * (1500.0 + delta_def) + 0.45 * 1500.0, 2)
    e2_def = _elo_map(ev2.id)
    assert e2_def["away"] == pytest.approx(bos_s2_def, abs=0.02)


def test_nba_espn_fixtures_and_recent_boxscore_sync():
    session = _make_memory_session()
    ref_day = date(2026, 12, 5)

    scoreboard_finished = {
        "events": [
            {
                "id": "401909452",
                "date": "2026-12-06T00:30Z",  # 2026-12-05 19:30 ET
                "season": {"year": 2027, "type": 2},
                "competitions": [
                    {
                        "status": {"type": {"state": "post", "completed": True}},
                        "competitors": [
                            {
                                "homeAway": "home",
                                "score": "103",
                                "linescores": [{"value": 25}, {"value": 26}, {"value": 26}, {"value": 26}],
                                "team": {"displayName": "Detroit Pistons"},
                            },
                            {
                                "homeAway": "away",
                                "score": "117",
                                "linescores": [{"value": 30}, {"value": 29}, {"value": 28}, {"value": 30}],
                                "team": {"displayName": "Boston Celtics"},
                            },
                        ],
                    }
                ],
            }
        ]
    }
    summary_finished = {
        "boxscore": {
            "teams": [
                {
                    "homeAway": "home",
                    "statistics": [
                        {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "40-87"},
                        {"name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "displayValue": "13-33"},
                        {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "10-14"},
                        {"name": "offensiveRebounds", "displayValue": "8"},
                        {"name": "defensiveRebounds", "displayValue": "23"},
                        {"name": "totalRebounds", "displayValue": "31"},
                        {"name": "assists", "displayValue": "24"},
                        {"name": "steals", "displayValue": "12"},
                        {"name": "blocks", "displayValue": "5"},
                        {"name": "totalTurnovers", "displayValue": "9"},
                        {"name": "fouls", "displayValue": "18"},
                    ],
                },
                {
                    "homeAway": "away",
                    "statistics": [
                        {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "45-84"},
                        {"name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "displayValue": "11-29"},
                        {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "16-21"},
                        {"name": "offensiveRebounds", "displayValue": "11"},
                        {"name": "defensiveRebounds", "displayValue": "35"},
                        {"name": "totalRebounds", "displayValue": "46"},
                        {"name": "assists", "displayValue": "27"},
                        {"name": "steals", "displayValue": "6"},
                        {"name": "blocks", "displayValue": "6"},
                        {"name": "totalTurnovers", "displayValue": "17"},
                        {"name": "fouls", "displayValue": "14"},
                    ],
                },
            ]
        }
    }
    scoreboard_upcoming = {
        "events": [
            {
                "id": "401909460",
                "date": "2026-12-07T01:00Z",  # 2026-12-06 20:00 ET
                "season": {"year": 2027, "type": 2},
                "competitions": [
                    {
                        "status": {"type": {"state": "pre", "completed": False}},
                        "competitors": [
                            {"homeAway": "home", "team": {"displayName": "Los Angeles Lakers"}},
                            {"homeAway": "away", "team": {"displayName": "Denver Nuggets"}},
                        ],
                    }
                ],
            }
        ]
    }

    class _FakeResp:
        def __init__(self, payload: dict):
            self.status_code = 200
            self._payload = payload

        def json(self):
            return self._payload

    class _FakeHttp:
        def get(self, url, params=None, timeout=15):
            params = params or {}
            if "summary" in url:
                return _FakeResp(summary_finished)
            if params.get("dates") == "20261205":
                return _FakeResp(scoreboard_finished)
            if params.get("dates") == "20261206":
                return _FakeResp(scoreboard_upcoming)
            return _FakeResp({"events": []})

    http = _FakeHttp()
    res_rec = sync_recent_finished_nba_espn(session, days_back=0, today=ref_day, http_session=http)
    assert res_rec["events_closed"] == 1
    assert res_rec["boxscores_synced"] == 1

    ev_fin = session.scalar(select(Event).where(Event.status == "finished"))
    assert ev_fin is not None
    assert ev_fin.home_score == 103
    assert ev_fin.away_score == 117
    stats_away = {
        s.metric_name: s.metric_value
        for s in session.scalars(
            select(EventStat).where(EventStat.event_id == ev_fin.id, EventStat.side == "away")
        )
    }
    assert stats_away["fgm"] == 45.0
    assert stats_away["fga"] == 84.0
    assert "possessions" in stats_away and "ortg" in stats_away and "drtg" in stats_away

    res_up = ingest_upcoming_fixtures_nba_espn(
        session, days_ahead=1, today=date(2026, 12, 6), http_session=http
    )
    assert res_up["fixtures_inserted"] == 1
    ev_sched = session.scalar(select(Event).where(Event.status == "scheduled"))
    assert ev_sched is not None
    assert ev_sched.event_date == date(2026, 12, 6)

    # Verificar que no sobrescribe partidos ya finalizados si reaparecieran
    res_up_again = ingest_upcoming_fixtures_nba_espn(
        session, days_ahead=1, today=date(2026, 12, 5), http_session=http
    )
    assert res_up_again["fixtures_inserted"] == 0
    assert session.scalar(select(Event).where(Event.status == "finished")).home_score == 103


def test_nba_player_boxscore_historical_and_espn_daily_ingest_idempotent():
    """Verifica ingesta histórica SportsDataverse y diaria ESPN `/summary` de jugadores NBA (Bloque 3)."""
    from src.core.db.models import Player, PlayerAppearance
    from src.sports.nba.ingest import (
        audit_nba_database,
        ingest_nba_player_boxscores_sportsdataverse,
    )

    session = _make_memory_session()
    # Primero cargar 1 partido finalizado histórico (game_id=401909452)
    team_df = pd.DataFrame(
        [
            {
                "game_id": 401909452,
                "season": 2027,
                "season_type": 2,
                "game_date": "2026-12-05",
                "game_date_time": "2026-12-05T19:30:00-0500",
                "team_display_name": "Detroit Pistons",
                "team_home_away": "home",
                "team_score": 103,
                "field_goals_made": 40,
                "field_goals_attempted": 87,
                "three_point_field_goals_made": 13,
                "three_point_field_goals_attempted": 33,
                "free_throws_made": 10,
                "free_throws_attempted": 14,
                "offensive_rebounds": 8,
                "defensive_rebounds": 23,
                "total_turnovers": 9,
            },
            {
                "game_id": 401909452,
                "season": 2027,
                "season_type": 2,
                "game_date": "2026-12-05",
                "game_date_time": "2026-12-05T19:30:00-0500",
                "team_display_name": "Boston Celtics",
                "team_home_away": "away",
                "team_score": 117,
                "field_goals_made": 45,
                "field_goals_attempted": 84,
                "three_point_field_goals_made": 11,
                "three_point_field_goals_attempted": 29,
                "free_throws_made": 16,
                "free_throws_attempted": 21,
                "offensive_rebounds": 11,
                "defensive_rebounds": 35,
                "total_turnovers": 17,
            },
        ]
    )
    ingest_nba_historical_sportsdataverse(
        session, start_year=2027, end_year=2027, csv_loader=lambda y: team_df if y == 2027 else None
    )

    player_df = pd.DataFrame(
        [
            {
                "game_id": 401909452,
                "season_type": 2,
                "athlete_id": 4432166,
                "athlete_display_name": "Cade Cunningham",
                "athlete_position_abbreviation": "PG",
                "team_display_name": "Detroit Pistons",
                "home_away": "home",
                "minutes": 36.0,
                "starter": True,
                "points": 28,
                "field_goals_made": 10,
                "field_goals_attempted": 20,
                "free_throws_made": 5,
                "free_throws_attempted": 6,
                "offensive_rebounds": 1,
                "defensive_rebounds": 6,
                "assists": 9,
                "steals": 2,
                "blocks": 1,
                "turnovers": 3,
                "fouls": 2,
                "plus_minus": -6,
            },
            {
                "game_id": 401909452,
                "season_type": 2,
                "athlete_id": 4065648,
                "athlete_display_name": "Jayson Tatum",
                "athlete_position_abbreviation": "SF",
                "team_display_name": "Boston Celtics",
                "home_away": "away",
                "minutes": 35.0,
                "starter": True,
                "points": 32,
                "field_goals_made": 12,
                "field_goals_attempted": 21,
                "free_throws_made": 5,
                "free_throws_attempted": 5,
                "offensive_rebounds": 2,
                "defensive_rebounds": 8,
                "assists": 6,
                "steals": 1,
                "blocks": 1,
                "turnovers": 2,
                "fouls": 2,
                "plus_minus": 15,
            },
            # Jugador con 0 minutos (DNP) -> NO debe almacenarse
            {
                "game_id": 401909452,
                "season_type": 2,
                "athlete_id": 999999,
                "athlete_display_name": "Bench DNP",
                "team_display_name": "Boston Celtics",
                "home_away": "away",
                "minutes": 0.0,
                "starter": False,
                "points": 0,
            },
        ]
    )
    res1 = ingest_nba_player_boxscores_sportsdataverse(
        session, start_year=2027, end_year=2027, csv_loader=lambda y: player_df if y == 2027 else None
    )
    assert res1["appearances_written"] == 2
    assert session.query(Player).count() == 2
    assert session.query(PlayerAppearance).count() == 2

    # Idempotencia al re-ejecutar
    res2 = ingest_nba_player_boxscores_sportsdataverse(
        session, start_year=2027, end_year=2027, csv_loader=lambda y: player_df if y == 2027 else None
    )
    assert res2["appearances_written"] == 2
    assert session.query(PlayerAppearance).count() == 2

    aud = audit_nba_database(session)
    assert aud["total_players"] == 2
    assert aud["player_box_coverage_pct"] == 100.0

    # Verificar extracción diaria desde ESPN `/summary` (boxscore.players)
    scoreboard_2 = {
        "events": [
            {
                "id": "401909500",
                "date": "2026-12-07T01:00Z",
                "season": {"year": 2027, "type": 2},
                "competitions": [
                    {
                        "status": {"type": {"state": "post", "completed": True}},
                        "competitors": [
                            {"homeAway": "home", "score": "112", "linescores": [{}] * 4, "team": {"displayName": "Boston Celtics"}},
                            {"homeAway": "away", "score": "104", "linescores": [{}] * 4, "team": {"displayName": "Detroit Pistons"}},
                        ],
                    }
                ],
            }
        ]
    }
    summary_2 = {
        "boxscore": {
            "teams": [
                {"homeAway": "home", "statistics": [{"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "42-85"}, {"name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "displayValue": "14-35"}, {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "14-18"}, {"name": "offensiveRebounds", "displayValue": "9"}, {"name": "defensiveRebounds", "displayValue": "32"}, {"name": "totalTurnovers", "displayValue": "11"}]},
                {"homeAway": "away", "statistics": [{"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "38-86"}, {"name": "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "displayValue": "10-30"}, {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "18-22"}, {"name": "offensiveRebounds", "displayValue": "10"}, {"name": "defensiveRebounds", "displayValue": "28"}, {"name": "totalTurnovers", "displayValue": "14"}]},
            ],
            "players": [
                {
                    "team": {"displayName": "Boston Celtics"},
                    "statistics": [
                        {
                            "keys": ["minutes", "points", "fieldGoalsMade-fieldGoalsAttempted", "freeThrowsMade-freeThrowsAttempted", "offensiveRebounds", "defensiveRebounds", "assists", "steals", "blocks", "turnovers", "fouls", "plusMinus"],
                            "athletes": [
                                {"athlete": {"id": "4065648", "displayName": "Jayson Tatum"}, "starter": True, "didNotPlay": False, "stats": ["37", "30", "11-22", "5-6", "2", "7", "5", "1", "1", "2", "2", "+11"]},
                                {"athlete": {"id": "999998", "displayName": "Unused Sub"}, "starter": False, "didNotPlay": True, "stats": []},
                            ],
                        }
                    ],
                }
            ],
        }
    }

    class _Resp:
        def __init__(self, p):
            self.status_code = 200
            self._p = p
        def json(self):
            return self._p

    class _Http:
        def get(self, url, params=None, timeout=15):
            if "summary" in url:
                return _Resp(summary_2)
            return _Resp(scoreboard_2)

    sync_res = sync_recent_finished_nba_espn(session, days_back=0, today=date(2026, 12, 6), http_session=_Http())
    assert sync_res["player_appearances_written"] == 1
    assert session.query(PlayerAppearance).count() == 3
