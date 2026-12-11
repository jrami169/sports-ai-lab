"""Pruebas de Dashboard minimalista NBA (`nba.html`), navegación multi-deporte y workflow cloud (Hito 2.5)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml
from sqlalchemy import create_engine, event as sa_event
from sqlalchemy.orm import sessionmaker

from src.core.dashboard.generator import render_dashboard_html
from src.core.db.models import (
    Base,
    ContextSignal,
    Event,
    EventStat,
    League,
    ModelRun,
    PaperPick,
    Participant,
    Prediction,
    Sport,
)
from src.core.evals.points_dist import BivariatePointsDist

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_memory_session():
    engine = create_engine("sqlite:///:memory:", future=True)

    @sa_event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _rec):
        dbapi_conn.execute("PRAGMA foreign_keys=ON;")

    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    return SessionLocal()


def test_nba_and_football_dashboards_render_with_switcher_and_separate_bankroll(tmp_path: Path):
    session = _make_memory_session()
    now_utc = datetime.now(timezone.utc)

    sp_fb = Sport(code="football", name="Football")
    sp_nba = Sport(code="nba", name="Basketball")
    session.add_all([sp_fb, sp_nba])
    session.flush()

    lg_fb = League(sport_id=sp_fb.id, code="ENG-Premier League", name="Premier League", country="ENG")
    lg_nba = League(sport_id=sp_nba.id, code="USA-NBA", name="NBA", country="USA")
    session.add_all([lg_fb, lg_nba])
    session.flush()

    fb_h = Participant(sport_id=sp_fb.id, canonical_name="Arsenal")
    fb_a = Participant(sport_id=sp_fb.id, canonical_name="Chelsea")
    nba_h = Participant(
        sport_id=sp_nba.id,
        canonical_name="Denver Nuggets",
        metadata_json={"abbr": "DEN", "logo_url": "https://a.espncdn.com/i/teamlogos/nba/500/den.png"},
    )
    nba_a = Participant(
        sport_id=sp_nba.id,
        canonical_name="Sacramento Kings",
        metadata_json={"abbr": "SAC", "logo_url": "https://a.espncdn.com/i/teamlogos/nba/500/sac.png"},
    )
    session.add_all([fb_h, fb_a, nba_h, nba_a])
    session.flush()

    run_fb = ModelRun(sport_id=sp_fb.id, model_name="ensemble_hybrid_prod", model_version="v1", run_type="production")
    run_nba = ModelRun(
        sport_id=sp_nba.id,
        model_name="ensemble_nba_prod",
        model_version="ensemble_nba_v2_optuna",
        run_type="production",
    )
    session.add_all([run_fb, run_nba])
    session.flush()

    # Fútbol con +25 u de ganancia -> bankroll Fútbol = 125.00 u
    ev_fb = Event(
        sport_id=sp_fb.id,
        league_id=lg_fb.id,
        season="2026-27",
        event_date=(now_utc - timedelta(days=1)).date(),
        event_datetime_utc=now_utc - timedelta(days=1),
        home_id=fb_h.id,
        away_id=fb_a.id,
        status="finished",
        home_score=2,
        away_score=0,
    )
    session.add(ev_fb)
    session.flush()
    session.add(
        PaperPick(
            event_id=ev_fb.id,
            model_run_id=run_fb.id,
            market="1x2",
            selection="home",
            selection_label="Gana Arsenal",
            odds_key="odds_1x2_home",
            odds_source="oddspapi_pinnacle",
            model_prob=0.65,
            market_odds=2.0,
            market_fair_prob=0.50,
            edge=0.15,
            ev=0.30,
            stake_kelly=25.0,
            stake_flat=1.0,
            bankroll_at_pick=100.0,
            status="won",
            pnl_kelly=25.0,
            pnl_flat=1.0,
            created_at_utc=now_utc - timedelta(days=2),
            settled_at_utc=now_utc - timedelta(hours=12),
        )
    )

    # Partido NBA próximo con predicción, cuotas, parte médico y pick pendiente
    ko_nba = now_utc + timedelta(hours=4)
    ev_nba = Event(
        sport_id=sp_nba.id,
        league_id=lg_nba.id,
        season="2026-27",
        event_date=ko_nba.date(),
        event_datetime_utc=ko_nba,
        home_id=nba_h.id,
        away_id=nba_a.id,
        status="scheduled",
        external_ids_json={"espn_id": "401999999"},
    )
    session.add(ev_nba)
    session.flush()

    dist = BivariatePointsDist(mu_home=121.0, mu_away=109.5, sigma_home=12.1, sigma_away=11.8, rho=0.256)
    session.add(
        Prediction(
            event_id=ev_nba.id,
            model_run_id=run_nba.id,
            market="points_dist",
            prediction_json=dist.to_dict(),
            created_at_utc=now_utc - timedelta(minutes=20),
        )
    )
    for mn, mv, sd in (
        ("odds_winner_home", 1.28, "home"),
        ("odds_winner_away", 3.80, "away"),
        ("odds_spread_line", -8.5, "match"),
        ("odds_spread_home", 1.92, "home"),
        ("odds_spread_away", 1.92, "away"),
        ("odds_total_line", 227.5, "match"),
        ("odds_total_over", 1.91, "match"),
        ("odds_total_under", 1.91, "match"),
    ):
        session.add(
            EventStat(
                event_id=ev_nba.id,
                side=sd,
                category="odds",
                metric_name=mn,
                metric_value=mv,
                source="oddspapi_pinnacle",
            )
        )
    session.add(
        ContextSignal(
            event_id=ev_nba.id,
            participant_id=nba_h.id,
            signal_type="injury",
            impact_level="medium",
            summary="Parte médico NBA ESPN (Denver Nuggets): Aaron Gordon (Questionable)",
            raw_json={"extraction_tier": "A_deterministic", "source": "espn_nba_injuries", "side": "home"},
        )
    )
    session.add(
        PaperPick(
            event_id=ev_nba.id,
            model_run_id=run_nba.id,
            market="spread",
            selection="home_-8.5",
            selection_label="Denver Nuggets -8.5",
            odds_key="odds_spread_home",
            odds_source="oddspapi_pinnacle",
            model_prob=0.585,
            market_odds=1.92,
            market_fair_prob=0.50,
            edge=0.085,
            ev=0.123,
            stake_kelly=3.0,
            stake_flat=1.0,
            bankroll_at_pick=100.0,
            status="pending",
            created_at_utc=now_utc - timedelta(minutes=15),
        )
    )
    session.commit()

    fb_out = tmp_path / "index.html"
    nba_out = tmp_path / "nba.html"
    render_dashboard_html(session, output_path=fb_out, sport_code="football", days_ahead=7)
    render_dashboard_html(session, output_path=nba_out, sport_code="nba", days_ahead=7)

    fb_html = fb_out.read_text(encoding="utf-8")
    nba_html = nba_out.read_text(encoding="utf-8")

    # Enlaces bidireccionales en cabecera
    assert 'href="nba.html"' in fb_html
    assert 'href="index.html"' in nba_html

    # Contenido clave NBA y experiencia minimalista de usuario final
    assert "Denver Nuggets" in nba_html
    assert "Sacramento Kings" in nba_html
    assert "Ganador (Moneyline)" in nba_html
    assert "Hándicap (Spread)" in nba_html
    assert "Puntos Totales" in nba_html
    assert "Puntos por Equipo" in nba_html
    assert "Stake 3" in nba_html
    assert "Pendiente" in nba_html
    assert "sports/basketball/nba/scoreboard" in nba_html
    assert "100.00 u" in nba_html  # Bankroll NBA separado de los 125 u de Fútbol
    assert "tab-models" not in nba_html
    assert "CLV" not in nba_html
    # P0-3: XSS hardening en JS y DOM seguro para scoreboard Sofascore por cuartos en vivo
    assert "function escapeHtml(" in nba_html
    assert "el.textContent = clockText;" in nba_html
    assert "sofa-boxscore" in nba_html


def test_daily_nba_github_workflow_yaml_and_schedule():
    wf_path = PROJECT_ROOT / ".github" / "workflows" / "daily_nba.yml"
    assert wf_path.exists()
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    # PyYAML interpreta la clave `on` como True en YAML 1.1
    on_block = wf.get("on") or wf.get(True)
    assert isinstance(on_block, dict)
    crons = [item["cron"] for item in on_block["schedule"]]
    assert "15 22 * * 1-5" in crons  # 17:15 ET L-V (15 min tras Injury Report oficial de las 17:00 ET)
    assert "30 16 * * 6,0" in crons  # 11:30 ET S-D (jornadas matinée de fin de semana)
    assert wf["concurrency"]["group"] == "daily-sports-ai-pipeline"
    assert wf["concurrency"]["cancel-in-progress"] is False

    # P1-4 + Bloque 3: ingest -> audit (--skip-sync), y enrich_nba_context ANTES de predict_nba
    pipe_src = (PROJECT_ROOT / "scripts" / "run_daily_nba_pipeline.py").read_text(encoding="utf-8")
    assert pipe_src.index('"ingest_nba_daily"') < pipe_src.index('"audit_nba"')
    assert pipe_src.index('"enrich_nba_context"') < pipe_src.index('"predict_nba"')
    assert '"--skip-historical"' in pipe_src
    assert '"--mode"' not in pipe_src
    assert '"--skip-sync"' in pipe_src
    assert "--picks-days-ahead" in pipe_src


def test_nba_dashboard_archived_fallback_and_unpredicted_games(tmp_path: Path):
    """Regresión: partidos con predicción en corrida archived o sin predicción previa no deben desaparecer."""
    session = _make_memory_session()
    now_utc = datetime.now(timezone.utc)
    today = now_utc.date()

    sp_nba = Sport(code="nba", name="Basketball")
    session.add(sp_nba)
    session.flush()
    lg_nba = League(sport_id=sp_nba.id, code="USA-NBA", name="NBA", country="USA")
    session.add(lg_nba)
    session.flush()

    t1 = Participant(sport_id=sp_nba.id, canonical_name="Houston Rockets", metadata_json={"abbr": "HOU"})
    t2 = Participant(sport_id=sp_nba.id, canonical_name="Phoenix Suns", metadata_json={"abbr": "PHX"})
    t3 = Participant(sport_id=sp_nba.id, canonical_name="Cleveland Cavaliers", metadata_json={"abbr": "CLE"})
    t4 = Participant(sport_id=sp_nba.id, canonical_name="Orlando Magic", metadata_json={"abbr": "ORL"})
    session.add_all([t1, t2, t3, t4])
    session.flush()

    run_old = ModelRun(
        sport_id=sp_nba.id,
        model_name="ensemble_nba_prod",
        model_version="ensemble_nba_v1",
        run_type="archived",
    )
    run_new = ModelRun(
        sport_id=sp_nba.id,
        model_name="ensemble_nba_prod",
        model_version="ensemble_nba_v2_optuna",
        run_type="production",
    )
    session.add_all([run_old, run_new])
    session.flush()

    # Evento 1: hoy, sin predicción (inició antes de la primera corrida)
    ev_no_pred = Event(
        sport_id=sp_nba.id,
        league_id=lg_nba.id,
        season="2026-27",
        event_date=today,
        event_datetime_utc=now_utc - timedelta(hours=2),
        home_id=t1.id,
        away_id=t2.id,
        status="scheduled",
    )
    # Evento 2: hoy, solo tiene predicción sellada en la corrida archived (v1)
    ev_archived_pred = Event(
        sport_id=sp_nba.id,
        league_id=lg_nba.id,
        season="2026-27",
        event_date=today,
        event_datetime_utc=now_utc - timedelta(minutes=30),
        home_id=t3.id,
        away_id=t4.id,
        status="scheduled",
    )
    session.add_all([ev_no_pred, ev_archived_pred])
    session.flush()

    dist_v1 = BivariatePointsDist(mu_home=114.0, mu_away=108.0, sigma_home=11.5, sigma_away=11.5, rho=0.25)
    session.add(
        Prediction(
            event_id=ev_archived_pred.id,
            model_run_id=run_old.id,
            market="points_dist",
            prediction_json=dist_v1.to_dict(),
            created_at_utc=now_utc - timedelta(hours=3),
        )
    )
    session.commit()

    from src.core.dashboard.nba_generator import collect_nba_dashboard_data

    ctx = collect_nba_dashboard_data(session, days_ahead=7, today=today)
    assert ctx["kpis"]["today_matches"] == 2
    by_id = {m["event_id"]: m for m in ctx["matches"]}
    assert by_id[ev_no_pred.id]["has_prediction"] is False
    assert by_id[ev_archived_pred.id]["has_prediction"] is True
    assert by_id[ev_archived_pred.id]["home_points"]["expected"] == 114.0

    # El Combinador solo incluye partidos con predicción
    assert f'"event_id": {ev_archived_pred.id}' in ctx["combo_matches_json"]
    assert f'"event_id": {ev_no_pred.id}' not in ctx["combo_matches_json"]

    # Renderiza sin errores Jinja y muestra ambos partidos
    out = tmp_path / "nba.html"
    render_dashboard_html(session, output_path=out, sport_code="nba", days_ahead=7, today=today)
    html = out.read_text(encoding="utf-8")
    assert "Houston Rockets" in html
    assert "Cleveland Cavaliers" in html
    assert "Sin proyección previa" in html

