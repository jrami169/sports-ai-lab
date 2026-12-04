"""Pruebas unitarias para Fact-Sheet determinista, contrato PickAnalysisCard y análisis opcional del pick."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from src.core.contracts.schemas import PickAnalysisCard
from src.core.db.models import (
    Base,
    ContextSignal,
    Event,
    League,
    ModelRun,
    PaperPick,
    Participant,
    Prediction,
    Sport,
)
from src.core.evals.pick_narrative import (
    build_deterministic_pick_analysis,
    build_pick_factsheet,
    build_team_recent_form,
    enrich_today_picks_with_llm_analysis,
)
from src.core.evals.score_matrix import calibrate_score_matrix_ipf


def test_pick_analysis_card_contract_strict():
    card = PickAnalysisCard(
        momento_local="Alavés acumula 4 victorias seguidas con 8 goles a favor.",
        momento_visitante="Espanyol suma 3 porterías a cero consecutivas pero solo 2 goles marcados.",
        tesis_del_pick="El 1X proyecta 74% y ofrece +7.5% EV frente a la cuota de mercado.",
        riesgo_principal="Los marcadores 0-1 y 0-2 concentran el 18% de riesgo.",
        veredicto_resumido="Alavés o Empate (1X) — Stake 3 u",
    )
    assert "Alavés" in card.momento_local
    with pytest.raises(ValidationError):
        PickAnalysisCard(
            momento_local="Alavés acumula 4 victorias seguidas.",
            momento_visitante="Espanyol suma 3 vallas invictas.",
            tesis_del_pick="Valor positivo en 1X.",
            riesgo_principal="Riesgo 0-1.",
            veredicto_resumido="1X Stake 3 u",
            extra_inventado="no permitido",  # type: ignore[call-arg]
        )


def test_team_recent_form_zero_leakage_and_deterministic_analysis(tmp_path: Path):
    """Verifica racha real sin fuga temporal, generación determinista y persistencia en ContextSignal."""
    db_file = tmp_path / "narrative_test.db"
    engine = create_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    today = datetime.now(timezone.utc).date()
    ko = datetime.now(timezone.utc) + timedelta(hours=3)

    with Session() as s:
        sp = Sport(code="football", name="Football")
        lg = League(sport=sp, code="ESP-La Liga", name="LaLiga", country="Spain")
        h = Participant(sport=sp, canonical_name="Alaves")
        a = Participant(sport=sp, canonical_name="Espanyol")
        r1 = Participant(sport=sp, canonical_name="Real Madrid")
        r2 = Participant(sport=sp, canonical_name="Sevilla")
        s.add_all([sp, lg, h, a, r1, r2])
        s.flush()

        # 3 victorias seguidas de Alavés antes de hoy (incluye 2-1 ante Real Madrid)
        past_events = [
            Event(sport_id=sp.id, league_id=lg.id, season="2026-27", event_date=today - timedelta(days=15), home_id=h.id, away_id=r2.id, status="finished", home_score=2, away_score=0),
            Event(sport_id=sp.id, league_id=lg.id, season="2026-27", event_date=today - timedelta(days=10), home_id=r1.id, away_id=h.id, status="finished", home_score=1, away_score=2),
            Event(sport_id=sp.id, league_id=lg.id, season="2026-27", event_date=today - timedelta(days=5), home_id=h.id, away_id=r1.id, status="finished", home_score=1, away_score=0),
            # 2 vallas invictas de Espanyol (0-0, 1-0)
            Event(sport_id=sp.id, league_id=lg.id, season="2026-27", event_date=today - timedelta(days=12), home_id=a.id, away_id=r2.id, status="finished", home_score=0, away_score=0),
            Event(sport_id=sp.id, league_id=lg.id, season="2026-27", event_date=today - timedelta(days=6), home_id=r2.id, away_id=a.id, status="finished", home_score=0, away_score=1),
            # Partido futuro (NO debe entrar por Zero Data Leakage)
            Event(sport_id=sp.id, league_id=lg.id, season="2026-27", event_date=today + timedelta(days=2), home_id=h.id, away_id=r2.id, status="finished", home_score=0, away_score=5),
        ]
        s.add_all(past_events)

        target_ev = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=today, event_datetime_utc=ko,
            home_id=h.id, away_id=a.id, status="scheduled",
        )
        run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
        s.add_all([target_ev, run])
        s.flush()

        s.add(
            Prediction(
                event_id=target_ev.id, model_run_id=run.id, market="1x2",
                prediction_json={"home": 0.48, "draw": 0.28, "away": 0.24},
                created_at_utc=datetime.now(timezone.utc) - timedelta(hours=1),
            )
        )
        s.add(
            PaperPick(
                event_id=target_ev.id, model_run_id=run.id, market="double_chance", selection="1x",
                selection_label="Alaves o Empate (1X)", odds_key="odds_dc_1x", odds_source="oddspapi_pinnacle",
                model_prob=0.76, market_odds=1.45, market_fair_prob=0.69, edge=0.07, ev=0.102,
                stake_kelly=3.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending",
                created_at_utc=datetime.now(timezone.utc) - timedelta(minutes=30),
            )
        )
        s.commit()

        hf = build_team_recent_form(s, h.id, before_date=today, last_n=5)
        af = build_team_recent_form(s, a.id, before_date=today, last_n=5)
        assert hf["n"] == 3  # excluyó el partido futuro 0-5
        assert hf["win_streak"] == 3
        assert af["clean_sheet_streak"] == 2

        sm = calibrate_score_matrix_ipf(exp_home=1.4, exp_away=0.9, p_1x2=(0.48, 0.28, 0.24), p_btts=0.45)
        fs = build_pick_factsheet(
            league_code="ESP-La Liga", league_name="LaLiga", home_name="Alaves", away_name="Espanyol",
            event_date_str=today.isoformat(), selection_label="Alaves o Empate (1X)",
            market="double_chance", selection="1x", model_prob=0.76, market_odds=1.45,
            fair_odds=1.32, ev=0.102, edge=0.07, stake_kelly=3.0,
            home_form=hf, away_form=af, home_venue_form=hf, away_venue_form=af, score_matrix=sm,
        )
        card = build_deterministic_pick_analysis(fs)
        assert "3 victorias seguidas" in card["momento_local"]
        assert "2 porterías a cero" in card["momento_visitante"]
        assert "LALIGA 🇪🇸" in card["share_text"]
        assert len(card["win_scores"]) >= 3

        # Flujo completo no-LLM con persistencia en ContextSignal
        res = enrich_today_picks_with_llm_analysis(s, sport_code="football", days_ahead=0, no_llm=True)
        assert res["status"] == "ok"
        assert res["generated"] == 1
        sig = s.scalar(select(ContextSignal).where(ContextSignal.signal_type == "pick_analysis"))
        assert sig is not None and sig.raw_json["share_text"]
