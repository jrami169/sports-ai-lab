"""Pruebas unitarias para el Hito 1.4 (Dashboard HTML, auditoría día siguiente, purga TTL y n8n)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from src.core.config import PROJECT_ROOT
from src.core.dashboard.generator import render_dashboard_html
from src.core.db.models import (
    Base,
    ContextSignal,
    EvalMetric,
    Event,
    League,
    ModelRun,
    Participant,
    Prediction,
    Sport,
)
from src.core.evals.audit import (
    audit_sealed_production_predictions,
    purge_expired_context_signals,
)
from src.core.evals.value import (
    american_to_decimal,
    evaluate_selection_value,
    remove_vig_proportional,
)


def _make_memory_session():
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    return SessionLocal()


def _seed_minimal_world(session):
    sport = Sport(code="football", name="Football")
    session.add(sport)
    session.flush()
    league = League(sport_id=sport.id, code="ESP-La Liga", name="LaLiga", country="Spain")
    session.add(league)
    session.flush()
    p1 = Participant(sport_id=sport.id, canonical_name="Barcelona", country="Spain")
    p2 = Participant(sport_id=sport.id, canonical_name="Atletico Madrid", country="Spain")
    session.add_all([p1, p2])
    session.flush()
    return sport, league, p1, p2


def test_audit_settles_sealed_predictions_and_rejects_post_kickoff_leakage():
    session = _make_memory_session()
    sport, league, p1, p2 = _seed_minimal_world(session)

    run = ModelRun(
        sport_id=sport.id,
        model_name="ensemble_hybrid_prod",
        model_version="v1",
        run_type="production",
        train_window_desc="test",
    )
    session.add(run)
    session.flush()

    kickoff_ok = datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc)
    ev_valid = Event(
        sport_id=sport.id,
        league_id=league.id,
        season="2026-27",
        event_date=date(2026, 12, 1),
        event_datetime_utc=kickoff_ok,
        home_id=p1.id,
        away_id=p2.id,
        status="finished",
        home_score=2,
        away_score=1,
    )
    ev_leaked = Event(
        sport_id=sport.id,
        league_id=league.id,
        season="2026-27",
        event_date=date(2026, 11, 30),
        event_datetime_utc=datetime(2026, 11, 30, 20, 0, tzinfo=timezone.utc),
        home_id=p2.id,
        away_id=p1.id,
        status="finished",
        home_score=0,
        away_score=1,
    )
    session.add_all([ev_valid, ev_leaked])
    session.flush()

    # Predicciones válidas selladas 2h ANTES del partido
    valid_preds = {
        "1x2": {"home": 0.65, "draw": 0.20, "away": 0.15},
        "dnb": {"home": 0.8125, "away": 0.1875},
        "btts": {"yes": 0.60, "no": 0.40},
        "total_goals": {"expected": 2.9, "over_15": 0.80, "over_25": 0.58, "over_35": 0.34},
        "home_goals": {"expected": 1.9, "over_05": 0.86, "over_15": 0.56, "over_25": 0.28},
        "away_goals": {"expected": 1.0, "over_05": 0.62, "over_15": 0.25, "over_25": 0.08},
    }
    for mkt, payload in valid_preds.items():
        session.add(
            Prediction(
                event_id=ev_valid.id,
                model_run_id=run.id,
                market=mkt,
                prediction_json=payload,
                created_at_utc=kickoff_ok - timedelta(hours=2),
            )
        )

    # Predicción con FUGA TEMPORAL (creada DESPUÉS del partido) -> debe ser rechazada
    session.add(
        Prediction(
            event_id=ev_leaked.id,
            model_run_id=run.id,
            market="1x2",
            prediction_json={"home": 0.05, "draw": 0.05, "away": 0.90},
            created_at_utc=datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
        )
    )
    session.commit()

    res = audit_sealed_production_predictions(session, sport_code="football")
    assert res["runs_audited"] == 1
    assert res["settled_events"] == 1
    assert res["runs"][0]["rejected_leakage"] == 1
    assert res["metrics_written"] > 0

    # Idempotencia al re-ejecutar
    count_before = len(session.scalars(select(EvalMetric)).all())
    audit_sealed_production_predictions(session, sport_code="football")
    count_after = len(session.scalars(select(EvalMetric)).all())
    assert count_before == count_after


def test_purge_expired_context_signals_keeps_fresh_records():
    session = _make_memory_session()
    sport, league, p1, p2 = _seed_minimal_world(session)
    ev = Event(
        sport_id=sport.id,
        league_id=league.id,
        season="2026-27",
        event_date=date(2026, 12, 2),
        home_id=p1.id,
        away_id=p2.id,
        status="scheduled",
    )
    session.add(ev)
    session.flush()

    now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    old_sig = ContextSignal(
        event_id=ev.id,
        signal_type="injury",
        impact_level="low",
        summary="Vencida hace 45 días",
        extracted_at_utc=now - timedelta(days=48),
        expires_at_utc=now - timedelta(days=45),
    )
    fresh_sig = ContextSignal(
        event_id=ev.id,
        signal_type="injury",
        impact_level="high",
        summary="Vigente hoy",
        extracted_at_utc=now,
        expires_at_utc=now + timedelta(hours=24),
    )
    session.add_all([old_sig, fresh_sig])
    session.commit()

    purged = purge_expired_context_signals(session, retention_days=30, now_utc=now)
    assert purged == 1
    remaining = session.scalars(select(ContextSignal)).all()
    assert len(remaining) == 1
    assert remaining[0].summary == "Vigente hoy"


def test_dashboard_html_renders_and_escapes_xss(tmp_path: Path):
    session = _make_memory_session()
    sport, league, p1, p2 = _seed_minimal_world(session)
    run = ModelRun(
        sport_id=sport.id,
        model_name="ensemble_hybrid_prod",
        model_version="v1",
        run_type="production",
        train_window_desc="expanding",
    )
    session.add(run)
    session.flush()

    today = date(2026, 12, 2)
    ev = Event(
        sport_id=sport.id,
        league_id=league.id,
        season="2026-27",
        event_date=today,
        event_datetime_utc=datetime(2026, 12, 2, 20, 0, tzinfo=timezone.utc),
        home_id=p1.id,
        away_id=p2.id,
        status="scheduled",
    )
    session.add(ev)
    session.flush()

    session.add(
        Prediction(
            event_id=ev.id,
            model_run_id=run.id,
            market="1x2",
            prediction_json={"home": 0.69, "draw": 0.20, "away": 0.11},
        )
    )
    session.add(
        ContextSignal(
            event_id=ev.id,
            signal_type="prematch_brief",
            impact_level="low",
            summary="<script>alert('xss')</script> Brief seguro",
            raw_json={
                "extraction_tier": "C_rag_brief",
                "context_status": "OK",
                "headline": "<script>alert('xss')</script> Brief seguro",
                "key_factors": ["Baja confirmada de jugador clave"],
                "citations": [
                    {
                        "doc_id": "d1",
                        "source_name": "espn",
                        "source_url": "https://www.espn.com/test",
                        "excerpt": "Excerpt verificado",
                    }
                ],
                "provider": "groq",
            },
        )
    )
    session.commit()

    out_file, data = render_dashboard_html(
        session,
        output_path=tmp_path / "index.html",
        sport_code="football",
        days_ahead=7,
        today=today,
        write_dated_snapshot=True,
    )
    assert out_file.exists()
    assert (tmp_path / "dashboard_2026-12-02.html").exists()
    html = out_file.read_text(encoding="utf-8")
    assert "Barcelona" in html
    assert "Atletico Madrid" in html
    # Jinja2 autoescape bloquea XSS en texto no confiable
    assert "<script>alert('xss')</script>" not in html
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in html
    assert data["kpis"]["today_matches"] == 1


def test_n8n_portable_workflow_json_is_valid():
    wf_path = PROJECT_ROOT / "orchestration" / "n8n" / "sports_ai_lab_daily_workflow.json"
    assert wf_path.exists()
    wf = json.loads(wf_path.read_text(encoding="utf-8"))
    node_names = [n["name"] for n in wf["nodes"]]
    assert "Schedule 07:00 Daily" in node_names
    assert any("Audit" in n for n in node_names)
    assert any("Dashboard" in n for n in node_names)


def test_value_engine_american_conversion_vig_removal_and_ev_verdicts():
    # Conversión americana exacta
    assert american_to_decimal(-200) == 1.5
    assert american_to_decimal(+250) == 3.5
    assert american_to_decimal("EVEN") == 2.0

    # Remoción de vig (Barcelona vs Atletico Madrid real: -240, +450, +500)
    odds = [american_to_decimal(-240), american_to_decimal(450), american_to_decimal(500)]
    fair_probs, vig = remove_vig_proportional(odds)
    assert abs(sum(fair_probs) - 1.0) < 1e-5
    assert vig is not None and 0.05 < vig < 0.06

    # Empate: p_modelo=0.197 vs cuota 5.50 -> EV = +8.35%, Edge = +2.46% -> VALUE
    ev_draw = evaluate_selection_value(0.197, odds[1], fair_probs[1])
    assert ev_draw.verdict == "VALUE"
    assert ev_draw.ev is not None and ev_draw.ev > 0.08
    assert ev_draw.edge is not None and ev_draw.edge > 0.02

    # Local: p_modelo=0.694 vs cuota 1.4167 -> EV = -1.68% -> NO_VALUE aunque tenga edge positivo
    ev_home = evaluate_selection_value(0.694, odds[0], fair_probs[0])
    assert ev_home.verdict == "NO_VALUE"
    assert ev_home.ev is not None and ev_home.ev < 0


def test_ingest_oddspapi_parses_all_markets_and_respects_complete_groups(monkeypatch):
    from src.core.db.models import EventStat
    from src.sports.football.odds import ingest_oddspapi

    session = _make_memory_session()
    sport, league, p1, p2 = _seed_minimal_world(session)
    # _seed_minimal_world crea ESP-La Liga (tournamentId=8), Barcelona vs Atletico Madrid
    today = date(2026, 12, 2)
    ev = Event(
        sport_id=sport.id,
        league_id=league.id,
        season="2026-27",
        event_date=today,
        home_id=p1.id,
        away_id=p2.id,
        status="scheduled",
    )
    session.add(ev)
    session.commit()

    def _oc(price: float) -> dict:
        return {"players": {"0": {"price": price}}}

    fake_fixtures = [
        {
            "tournamentId": 8,
            "participant1Name": "FC Barcelona",
            "participant2Name": "Atletico Madrid",
            "bookmakerOdds": {
                "bet365": {
                    "markets": {
                        "101": {"outcomes": {"101": _oc(1.50), "102": _oc(4.50), "103": _oc(6.00)}},
                        "10214": {"outcomes": {"10214": _oc(1.22), "10215": _oc(4.20)}},
                        "104": {"outcomes": {"104": _oc(1.75), "105": _oc(2.05)}},
                        "1010": {"outcomes": {"1010": _oc(1.80), "1011": _oc(2.00)}},
                        # Grupo incompleto (solo Over 1.5, falta Under 1.5 -> debe ignorarse para no corromper No-Vig)
                        "108": {"outcomes": {"108": _oc(1.25)}},
                        "10226": {"outcomes": {"10226": _oc(1.65), "10227": _oc(2.20)}},
                        "10240": {"outcomes": {"10240": _oc(1.55), "10241": _oc(2.40)}},
                    }
                }
            },
        }
    ]

    class _FakeResp:
        status_code = 200
        text = "ok"

        def json(self):
            return fake_fixtures

    class _FakeHttp:
        def __init__(self):
            self.calls = 0

        def get(self, url, params=None, timeout=25):
            self.calls += 1
            return _FakeResp()

    monkeypatch.setenv("ODDSPAPI_API_KEY", "test_dummy_key_123456")
    fake_http = _FakeHttp()
    res = ingest_oddspapi(
        session,
        target_date=today,
        bookmakers=["bet365"],
        cooldown_seconds=0.0,
        _http_session=fake_http,
    )
    assert res["status"] == "ok"
    assert res["requests_made"] == 1
    assert res["events_matched"] == 1
    assert fake_http.calls == 1

    saved = {
        r.metric_name: r.metric_value
        for r in session.scalars(
            select(EventStat).where(EventStat.event_id == ev.id, EventStat.source == "oddspapi_bet365")
        ).all()
    }
    assert saved["odds_1x2_home"] == 1.50
    assert saved["odds_dnb_home"] == 1.22
    assert saved["odds_btts_yes"] == 1.75
    assert saved["odds_total_over_25"] == 1.80
    assert saved["odds_home_over_15"] == 1.65
    assert saved["odds_away_over_05"] == 1.55
    # Grupo incompleto (108 sin 109) NO debe guardarse
    assert "odds_total_over_15" not in saved


def test_pick_eligibility_kelly_cap_and_anti_longshot_filter():
    from src.core.evals.picks import compute_kelly_stake, evaluate_pick_eligibility

    # Rechaza longshot de baja probabilidad aunque tenga EV +20% (p=0.15, cuota=8.0)
    ok, reason, ev, _ = evaluate_pick_eligibility(0.15, 8.0, 0.12)
    assert not ok
    assert reason == "low_probability"
    assert ev is not None and ev > 0.15

    # Rechaza cuota fuera de rango razonable (> 3.50)
    ok2, reason2, _, _ = evaluate_pick_eligibility(0.42, 4.0, 0.24)
    assert not ok2
    assert reason2 == "odds_too_high"

    # Acepta pick sólido: p=0.55, cuota=2.10 -> EV=+15.5%, Edge=+9.5%
    ok3, reason3, ev3, edge3 = evaluate_pick_eligibility(0.55, 2.10, 0.455)
    assert ok3 and reason3 is None
    assert ev3 is not None and abs(ev3 - 0.155) < 1e-4
    assert edge3 is not None and edge3 > 0.09

    # Kelly Fraccional 0.25x: f* = (0.55*1.1 - 0.45)/1.1 = 0.1409 -> 0.25*f* = 3.52% -> 3.52 u sobre 100 u
    stake = compute_kelly_stake(0.55, 2.10, 100.0, kelly_fraction=0.25, max_stake_pct=0.05)
    assert 3.4 <= stake <= 3.6

    # Tope estricto 5%: con p=0.80, cuota=2.0 -> f*=0.60, 0.25*f*=15% -> acotado a 5.00 u
    stake_capped = compute_kelly_stake(0.80, 2.0, 100.0, kelly_fraction=0.25, max_stake_pct=0.05)
    assert stake_capped == 5.0


def test_paper_picks_seal_settlement_leakage_and_bankroll_summary():
    from src.core.db.models import PaperPick
    from src.core.evals.picks import settle_paper_picks, summarize_paper_trading

    session = _make_memory_session()
    sport, league, p1, p2 = _seed_minimal_world(session)
    run = ModelRun(
        sport_id=sport.id,
        model_name="ensemble_hybrid_prod",
        model_version="v1",
        run_type="production",
        train_window_desc="expanding",
    )
    session.add(run)
    session.flush()

    ko = datetime(2026, 12, 2, 20, 0, tzinfo=timezone.utc)
    ev = Event(
        sport_id=sport.id,
        league_id=league.id,
        season="2026-27",
        event_date=date(2026, 12, 2),
        event_datetime_utc=ko,
        home_id=p1.id,
        away_id=p2.id,
        status="finished",
        home_score=2,
        away_score=1,
    )
    session.add(ev)
    session.flush()

    # 1. Pick ganado pre-partido (1X2 home @ 2.00, closing 1.90 -> CLV +5.26%)
    pk_win = PaperPick(
        event_id=ev.id, model_run_id=run.id, market="1x2", selection="home",
        selection_label="Gana Barcelona", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
        model_prob=0.60, market_odds=2.00, market_fair_prob=0.50, edge=0.10, ev=0.20,
        stake_kelly=4.0, stake_flat=1.0, bankroll_at_pick=100.0, closing_odds=1.90,
        status="pending", created_at_utc=ko - timedelta(hours=3),
    )
    # 2. Pick perdido pre-partido (BTTS no @ 2.20, resultado 2-1 -> perdió)
    pk_loss = PaperPick(
        event_id=ev.id, model_run_id=run.id, market="btts", selection="no",
        selection_label="Ambos anotan: No", odds_key="odds_btts_no", odds_source="oddspapi_bet365",
        model_prob=0.50, market_odds=2.20, market_fair_prob=0.45, edge=0.05, ev=0.10,
        stake_kelly=2.0, stake_flat=1.0, bankroll_at_pick=100.0, closing_odds=2.20,
        status="pending", created_at_utc=ko - timedelta(hours=3),
    )
    # 3. Pick con fuga temporal (creado DESPUÉS del pitazo -> debe quedar void_leakage)
    pk_leak = PaperPick(
        event_id=ev.id, model_run_id=run.id, market="total_goals", selection="over_25",
        selection_label="Total + 2.5 goles", odds_key="odds_total_over_25", odds_source="oddspapi_pinnacle",
        model_prob=0.65, market_odds=1.80, market_fair_prob=0.55, edge=0.10, ev=0.17,
        stake_kelly=3.0, stake_flat=1.0, bankroll_at_pick=100.0, closing_odds=1.80,
        status="pending", created_at_utc=ko + timedelta(minutes=10),
    )
    session.add_all([pk_win, pk_loss, pk_leak])
    session.commit()

    res = settle_paper_picks(session, sport_code="football")
    assert res["settled"] == 2
    assert res["won"] == 1
    assert res["lost"] == 1
    assert res["rejected_leakage"] == 1

    summary = summarize_paper_trading(session, sport_code="football")
    # PnL Kelly = +4.0 - 2.0 = +2.0 u -> Bankroll 102.0 u
    # PnL Flat  = +1.0 - 1.0 =  0.0 u -> Bankroll 100.0 u
    assert summary["bankroll_kelly"] == 102.0
    assert summary["bankroll_flat"] == 100.0
    assert summary["win_rate"] == 0.5
    assert summary["avg_clv_pct"] is not None and summary["avg_clv_pct"] > 0.02
    assert len(summary["equity_curve"]) == 3


def test_db_state_sync_pack_and_unpack_roundtrip(tmp_path: Path):
    import sqlite3
    from scripts.db_state_sync import pack_state, unpack_state

    src_db = tmp_path / "src.db"
    conn = sqlite3.connect(str(src_db))
    conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, name TEXT)")
    conn.execute("INSERT INTO events (name) VALUES ('Barca vs Madrid')")
    conn.commit()
    conn.close()

    rag_src = tmp_path / "rag_src"
    rag_src.mkdir()
    (rag_src / "documents.json").write_text('[{"id":"d1"}]', encoding="utf-8")

    state_dir = tmp_path / "state"
    pack_res = pack_state(src_db, rag_src, state_dir)
    assert (state_dir / "sports_ai_lab.db.gz").exists()
    assert (state_dir / "rag_store.tar.gz").exists()
    assert "events" in pack_res["counts"]

    dst_db = tmp_path / "dst.db"
    rag_dst = tmp_path / "rag_dst"
    unpack_res = unpack_state(state_dir, dst_db, rag_dst)
    assert dst_db.exists()
    assert (rag_dst / "documents.json").exists()
    assert "'events': 1" in unpack_res["counts"]


def test_github_actions_daily_workflow_yaml_is_valid():
    import yaml

    wf_path = PROJECT_ROOT / ".github" / "workflows" / "daily_sports_ai.yml"
    assert wf_path.exists()
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    # PyYAML parses top-level `on` as True in YAML 1.1
    triggers = wf.get("on") or wf.get(True)
    assert triggers is not None
    assert "schedule" in triggers and "workflow_dispatch" in triggers
    assert "run-pipeline" in wf["jobs"] and "deploy-pages" in wf["jobs"]
    assert wf["concurrency"]["group"] == "daily-sports-ai-pipeline"




