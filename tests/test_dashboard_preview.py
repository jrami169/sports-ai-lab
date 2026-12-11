"""Pruebas unitarias y de aislamiento para el Preview Benchmark UX y Salud de Datos."""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.core.dashboard.preview_benchmark import (
    collect_data_health_audit,
    compute_h2h,
    compute_league_standings,
    compute_soccerstats_splits,
    compute_team_streaks,
    render_preview_benchmark_html,
)
from src.core.db.models import (
    Base,
    Event,
    EventStat,
    League,
    ModelRun,
    Participant,
    Prediction,
    Sport,
)


def _make_memory_session():
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    return SessionLocal()


def _seed_world(session, *, malicious_name: bool = False):
    sport = Sport(code="football", name="Football")
    session.add(sport)
    session.flush()
    league = League(sport_id=sport.id, code="ESP-La Liga", name="LaLiga", country="Spain")
    session.add(league)
    session.flush()
    home_name = "<script>alert(1)</script> FC" if malicious_name else "Team Alpha"
    p1 = Participant(sport_id=sport.id, canonical_name=home_name, country="Spain")
    p2 = Participant(sport_id=sport.id, canonical_name="Team Beta", country="Spain")
    p3 = Participant(sport_id=sport.id, canonical_name="Team Gamma", country="Spain")
    session.add_all([p1, p2, p3])
    session.flush()
    return sport, league, p1, p2, p3


def test_causal_splits_h2h_standings_and_streaks():
    participants_by_id = {
        1: {"id": 1, "name": "Alpha", "logo": None, "monogram": "ALP", "hue": 10},
        2: {"id": 2, "name": "Beta", "logo": None, "monogram": "BET", "hue": 120},
        3: {"id": 3, "name": "Gamma", "logo": None, "monogram": "GAM", "hue": 240},
    }
    finished_events = [
        # Alpha casa vs Beta: 2-0 (HT 1-0) -> Win, CS, HT goal
        {
            "id": 1, "league_id": 10, "season": "2026-27", "event_date": date(2026, 11, 1),
            "home_id": 1, "away_id": 2, "home_score": 2, "away_score": 0,
            "ht_home_score": 1, "ht_away_score": 0,
        },
        # Alpha casa vs Gamma: 3-1 (HT 2-0) -> Win, BTTS, O2.5, O3.5
        {
            "id": 2, "league_id": 10, "season": "2026-27", "event_date": date(2026, 11, 8),
            "home_id": 1, "away_id": 3, "home_score": 3, "away_score": 1,
            "ht_home_score": 2, "ht_away_score": 0,
        },
        # Beta casa vs Alpha: 1-1 (HT 0-0) -> Draw, BTTS
        {
            "id": 3, "league_id": 10, "season": "2026-27", "event_date": date(2026, 11, 15),
            "home_id": 2, "away_id": 1, "home_score": 1, "away_score": 1,
            "ht_home_score": 0, "ht_away_score": 0,
        },
        # Alpha casa vs Gamma: 1-0 (HT 0-0) -> Win, CS
        {
            "id": 4, "league_id": 10, "season": "2026-27", "event_date": date(2026, 11, 22),
            "home_id": 1, "away_id": 3, "home_score": 1, "away_score": 0,
            "ht_home_score": 0, "ht_away_score": 0,
        },
        # Alpha casa vs Beta (4to partido en casa de Alpha): 4-0
        {
            "id": 5, "league_id": 10, "season": "2026-27", "event_date": date(2026, 11, 29),
            "home_id": 1, "away_id": 2, "home_score": 4, "away_score": 0,
            "ht_home_score": 2, "ht_away_score": 0,
        },
        # Partido FUTURO (>= before_date) que NO debe contaminar nada
        {
            "id": 6, "league_id": 10, "season": "2026-27", "event_date": date(2026, 12, 7),
            "home_id": 1, "away_id": 2, "home_score": 0, "away_score": 9,
            "ht_home_score": 0, "ht_away_score": 5,
        },
    ]

    cutoff = date(2026, 12, 7)
    splits_home = compute_soccerstats_splits(1, finished_events, cutoff, "2026-27", venue="home")
    assert splits_home["n"] == 4
    assert splits_home["ppg"] == 3.0
    assert splits_home["cs_pct"] == 75.0
    assert splits_home["fts_pct"] == 0.0
    assert splits_home["btts_pct"] == 25.0
    assert splits_home["o25_pct"] == 50.0
    # HT: GF=(1+2+0+2)=5 /4 = 1.25; FT GF=(2+3+1+4)=10 -> 2T GF=(1+1+1+2)=5 /4 = 1.25
    assert splits_home["ht_gf_avg"] == 1.25
    assert splits_home["sh_gf_avg"] == 1.25

    h2h = compute_h2h(1, 2, finished_events, participants_by_id, cutoff)
    assert h2h["all"]["summary"]["n"] == 3
    assert h2h["all"]["summary"]["home_wins"] == 2
    assert h2h["all"]["summary"]["draws"] == 1
    assert h2h["all"]["summary"]["away_wins"] == 0
    assert h2h["same_venue"]["summary"]["n"] == 2
    assert h2h["same_venue"]["summary"]["home_wins"] == 2

    standings = compute_league_standings(finished_events, participants_by_id, 10, "2026-27", cutoff)
    assert standings["rows"][0]["team_id"] == 1
    assert standings["rows"][0]["pj"] == 5
    assert standings["rows"][0]["pts"] == 13

    streaks = compute_team_streaks("Alpha", 1, finished_events, cutoff, venue_role="home")
    assert any("victorias seguidas" in s["text"] or "triunfos seguidos en casa" in s["text"] or "invicto" in s["text"] for s in streaks)
    assert all("9" not in s["text"] for s in streaks)


def test_render_preview_isolated_and_xss_safe(tmp_path: Path):
    session = _make_memory_session()
    sport, league, p1, p2, _ = _seed_world(session, malicious_name=True)

    run = ModelRun(
        sport_id=sport.id,
        model_name="ensemble_hybrid_prod",
        model_version="v1",
        run_type="production",
        train_window_desc="test",
    )
    session.add(run)
    session.flush()

    ev_past = Event(
        sport_id=sport.id,
        league_id=league.id,
        season="2026-27",
        event_date=date(2026, 12, 1),
        event_datetime_utc=datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc),
        home_id=p1.id,
        away_id=p2.id,
        status="finished",
        home_score=2,
        away_score=1,
        ht_home_score=1,
        ht_away_score=0,
    )
    ev_future = Event(
        sport_id=sport.id,
        league_id=league.id,
        season="2026-27",
        event_date=date(2026, 12, 8),
        event_datetime_utc=datetime(2026, 12, 8, 20, 0, tzinfo=timezone.utc),
        home_id=p1.id,
        away_id=p2.id,
        status="scheduled",
    )
    session.add_all([ev_past, ev_future])
    session.flush()

    session.add(
        Prediction(
            event_id=ev_future.id,
            model_run_id=run.id,
            market="1x2",
            prediction_json={"home": 0.55, "draw": 0.25, "away": 0.20},
        )
    )
    session.add_all([
        EventStat(event_id=ev_future.id, side="home", category="odds", metric_name="odds_1x2_home", metric_value=1.90, source="oddspapi_pinnacle"),
        EventStat(event_id=ev_future.id, side="match", category="odds", metric_name="odds_1x2_draw", metric_value=3.40, source="oddspapi_pinnacle"),
        EventStat(event_id=ev_future.id, side="away", category="odds", metric_name="odds_1x2_away", metric_value=4.10, source="oddspapi_pinnacle"),
    ])
    session.commit()

    out_file = tmp_path / "preview_test.html"
    rendered_path, data = render_preview_benchmark_html(
        session,
        output_path=out_file,
        days_ahead=7,
        today=date(2026, 12, 7),
    )

    assert rendered_path.exists()
    html = rendered_path.read_text(encoding="utf-8")
    assert "VERSIÓN DE PRUEBA (AISLADA)" in html
    assert "Partidos (UX Benchmark)" in html
    assert "Screener de Picks (Betmines)" in html
    assert "Salud de Datos y Cuotas" in html
    assert "Módulos Adoptables (M1–M8)" in html
    # XSS: el payload crudo <script>alert(1)</script> NO debe aparecer ejecutable en HTML
    assert "<script>alert(1)</script>" not in html
    # Extraer JSON embebido y validar sintaxis
    match_json = re.search(r'<script id="preview-data" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert match_json is not None
    parsed = json.loads(match_json.group(1))
    assert len(parsed["matches"]) == 1
    assert parsed["matches"][0]["multi_odds"]["markets"][0]["key"] == "1x2"
    assert len(data["preview_matches"]) == 1


def test_data_health_audit_detects_missing_stats_and_odds():
    session = _make_memory_session()
    sport, league, p1, p2, p3 = _seed_world(session)

    # 2 partidos finalizados en 2026-27: 1 completo, 1 sin HT ni tiros/córners ni xG
    ev1 = Event(
        sport_id=sport.id, league_id=league.id, season="2026-27",
        event_date=date(2026, 11, 20), home_id=p1.id, away_id=p2.id,
        status="finished", home_score=2, away_score=1, ht_home_score=1, ht_away_score=0,
    )
    ev2 = Event(
        sport_id=sport.id, league_id=league.id, season="2026-27",
        event_date=date(2026, 11, 25), home_id=p2.id, away_id=p3.id,
        status="finished", home_score=0, away_score=0, ht_home_score=None, ht_away_score=None,
    )
    ev_sched = Event(
        sport_id=sport.id, league_id=league.id, season="2026-27",
        event_date=date(2026, 12, 8), home_id=p1.id, away_id=p3.id,
        status="scheduled",
    )
    session.add_all([ev1, ev2, ev_sched])
    session.flush()

    session.add_all([
        EventStat(event_id=ev1.id, side="home", category="match_stat", metric_name="shots", metric_value=14, source="datahub"),
        EventStat(event_id=ev1.id, side="home", category="match_stat", metric_name="shots_on_target", metric_value=6, source="datahub"),
        EventStat(event_id=ev1.id, side="home", category="match_stat", metric_name="corners", metric_value=5, source="datahub"),
        EventStat(event_id=ev1.id, side="home", category="rating", metric_name="elo_pre", metric_value=1700, source="local_elo"),
        EventStat(event_id=ev2.id, side="home", category="rating", metric_name="elo_pre", metric_value=1650, source="local_elo"),
        EventStat(event_id=ev_sched.id, side="home", category="odds", metric_name="odds_1x2_home", metric_value=1.80, source="oddspapi_pinnacle"),
        EventStat(event_id=ev_sched.id, side="match", category="odds", metric_name="odds_1x2_draw", metric_value=3.50, source="oddspapi_pinnacle"),
        EventStat(event_id=ev_sched.id, side="away", category="odds", metric_name="odds_1x2_away", metric_value=4.20, source="oddspapi_pinnacle"),
    ])
    session.commit()

    health = collect_data_health_audit(session, sport_code="football")
    assert health["kpis"]["cur_season_total"] == 2
    assert health["kpis"]["cur_season_missing_ht"] == 1
    assert health["kpis"]["cur_season_missing_shots"] == 1
    assert health["kpis"]["cur_season_xg"] == 0
    assert health["kpis"]["scheduled_total"] == 1
    assert health["kpis"]["with_odds"] == 1

    m_1x2 = next(m for m in health["odds_market_matrix"] if m["key"] == "1x2")
    assert m_1x2["pinnacle"] == 1
    assert m_1x2["bet365"] == 0
    assert m_1x2["any_book"] == 1
    assert len(health["critical_findings"]) == 4


def test_oddspapi_parses_double_chance_target_sum_2():
    from src.sports.football.odds import _parse_oddspapi_fixture_markets

    ev = {"event_id": 101, "home_id": 1, "away_id": 2}
    markets_dict = {
        "101902": {
            "marketActive": True,
            "outcomes": {
                "101902": {"players": {"0": {"active": True, "price": 1.35}}},
                "101903": {"players": {"0": {"active": True, "price": 1.28}}},
                "101904": {"players": {"0": {"active": True, "price": 1.75}}},
            },
        }
    }
    rows = _parse_oddspapi_fixture_markets(ev, markets_dict, "oddspapi_pinnacle")
    metrics = {r["metric_name"]: r["metric_value"] for r in rows}
    assert metrics == {"odds_dc_1x": 1.35, "odds_dc_12": 1.28, "odds_dc_2x": 1.75}


def test_production_dashboard_multibook_average_dc_and_ux_updates(tmp_path: Path):
    from src.core.dashboard.generator import render_dashboard_html

    session = _make_memory_session()
    sport, league, p1, p2, _ = _seed_world(session)
    run = ModelRun(
        sport_id=sport.id,
        model_name="ensemble_hybrid_prod",
        model_version="v1",
        run_type="production",
        train_window_desc="test",
    )
    session.add(run)
    session.flush()

    ev_past = Event(
        sport_id=sport.id, league_id=league.id, season="2026-27",
        event_date=date(2026, 12, 1),
        event_datetime_utc=datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc),
        home_id=p1.id, away_id=p2.id, status="finished",
        home_score=3, away_score=1, ht_home_score=1, ht_away_score=0,
    )
    ev_future = Event(
        sport_id=sport.id, league_id=league.id, season="2026-27",
        event_date=date(2026, 12, 8),
        event_datetime_utc=datetime(2026, 12, 8, 20, 0, tzinfo=timezone.utc),
        home_id=p1.id, away_id=p2.id, status="scheduled",
    )
    session.add_all([ev_past, ev_future])
    session.flush()

    odds_ts = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
    session.add_all([
        Prediction(event_id=ev_future.id, model_run_id=run.id, market="1x2", prediction_json={"home": 0.55, "draw": 0.25, "away": 0.20}),
        Prediction(event_id=ev_future.id, model_run_id=run.id, market="double_chance", prediction_json={"1x": 0.80, "12": 0.75, "2x": 0.45}),
        # 1X2 en dos casas (Pinnacle 1.80 y Bet365 2.00 -> promedio 1.90)
        EventStat(event_id=ev_future.id, side="home", category="odds", metric_name="odds_1x2_home", metric_value=1.80, source="oddspapi_pinnacle", recorded_at_utc=odds_ts),
        EventStat(event_id=ev_future.id, side="match", category="odds", metric_name="odds_1x2_draw", metric_value=3.40, source="oddspapi_pinnacle", recorded_at_utc=odds_ts),
        EventStat(event_id=ev_future.id, side="away", category="odds", metric_name="odds_1x2_away", metric_value=4.20, source="oddspapi_pinnacle", recorded_at_utc=odds_ts),
        EventStat(event_id=ev_future.id, side="home", category="odds", metric_name="odds_1x2_home", metric_value=2.00, source="oddspapi_bet365", recorded_at_utc=odds_ts),
        EventStat(event_id=ev_future.id, side="match", category="odds", metric_name="odds_1x2_draw", metric_value=3.60, source="oddspapi_bet365", recorded_at_utc=odds_ts),
        EventStat(event_id=ev_future.id, side="away", category="odds", metric_name="odds_1x2_away", metric_value=4.00, source="oddspapi_bet365", recorded_at_utc=odds_ts),
        # Doble oportunidad en dos casas (1X: 1.30 y 1.40 -> promedio 1.35)
        EventStat(event_id=ev_future.id, side="home", category="odds", metric_name="odds_dc_1x", metric_value=1.30, source="oddspapi_pinnacle", recorded_at_utc=odds_ts),
        EventStat(event_id=ev_future.id, side="match", category="odds", metric_name="odds_dc_12", metric_value=1.28, source="oddspapi_pinnacle", recorded_at_utc=odds_ts),
        EventStat(event_id=ev_future.id, side="away", category="odds", metric_name="odds_dc_2x", metric_value=1.80, source="oddspapi_pinnacle", recorded_at_utc=odds_ts),
        EventStat(event_id=ev_future.id, side="home", category="odds", metric_name="odds_dc_1x", metric_value=1.40, source="oddspapi_bet365", recorded_at_utc=odds_ts),
        EventStat(event_id=ev_future.id, side="match", category="odds", metric_name="odds_dc_12", metric_value=1.32, source="oddspapi_bet365", recorded_at_utc=odds_ts),
        EventStat(event_id=ev_future.id, side="away", category="odds", metric_name="odds_dc_2x", metric_value=1.70, source="oddspapi_bet365", recorded_at_utc=odds_ts),
    ])
    session.commit()

    out_path, data = render_dashboard_html(
        session,
        output_path=tmp_path / "index.html",
        sport_code="football",
        days_ahead=7,
        today=date(2026, 12, 7),
    )
    m = data["matches"][0]
    assert m["odds_map"]["odds_1x2_home"] == 1.9
    assert m["odds_map"]["odds_dc_1x"] == 1.35
    dc_rows = m["value_tables"]["double_chance"]["rows"]
    assert dc_rows[0]["market_odds"] == 1.35
    assert dc_rows[0]["source"] == "consensus_2books"

    html = out_path.read_text(encoding="utf-8")
    # Sub-pestañas limpias sin números ni badges
    assert '>Resumen</button>' in html
    assert '>Mercados</button>' in html
    assert '>H2H</button>' in html
    assert '>Clasificación</button>' in html
    assert '>Novedades</button>' in html
    assert '6 Mercados' not in html
    assert 'Ver 6 Mercados' not in html
    assert '(Sofascore)' not in html
    assert 'Comparativa pre-partido' in html
    assert 'Solo Localía' in html
    assert 'Solo en este estadio' in html

