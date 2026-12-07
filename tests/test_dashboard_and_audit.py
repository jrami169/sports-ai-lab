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

    # Unidades absolutas enteras (Stake 1 = 1% del bank): f* = 0.1409 -> 0.25*f* = 3.52% -> Stake 4 (sin decimales)
    stake = compute_kelly_stake(0.55, 2.10, 100.0, kelly_fraction=0.25, max_stake_pct=0.05)
    assert stake == 4.0 and stake.is_integer()

    # Tope estricto 5%: con p=0.80, cuota=2.0 -> f*=0.60, 0.25*f*=15% -> acotado a Stake 5 (5% del bank)
    stake_capped = compute_kelly_stake(0.80, 2.0, 120.0, kelly_fraction=0.25, max_stake_pct=0.05)
    assert stake_capped == 5.0 and stake_capped.is_integer()

    # Tope de EV efectivo para Kelly (max_ev_for_kelly=0.18): frena sobre-stake en EV extremos (+40% @2.82)
    # Sin cap: f*=0.39/1.82=21.4% -> 0.25*f*=5.36% -> Stake 5; con cap 0.18: 0.25*(0.18/1.82)=2.47% -> Stake 2
    stake_uncapped_hi = compute_kelly_stake(0.493, 2.82, 100.0, kelly_fraction=0.25, max_stake_pct=0.05)
    stake_ev_capped = compute_kelly_stake(
        0.493, 2.82, 100.0, kelly_fraction=0.25, max_stake_pct=0.05, max_ev_for_kelly=0.18
    )
    assert stake_uncapped_hi == 5.0
    assert stake_ev_capped == 2.0
    # Picks normales (EV <= 18%) no se alteran
    assert (
        compute_kelly_stake(0.55, 2.10, 100.0, kelly_fraction=0.25, max_stake_pct=0.05, max_ev_for_kelly=0.18)
        == stake
    )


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


def test_paper_picks_deduplicate_across_runs_and_sqlite_migration_enforces_unique(tmp_path: Path):
    from sqlalchemy import create_engine, inspect, select
    from sqlalchemy.orm import sessionmaker
    from src.core.db.models import Base, Event, EventStat, League, ModelRun, PaperPick, Participant, Prediction, Sport
    from src.core.db.session import _run_sqlite_migrations
    from src.core.evals.picks import generate_and_seal_paper_picks

    db_path = tmp_path / "mig_test.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}", future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)

    now_utc = datetime.now(timezone.utc)
    ko = now_utc + timedelta(hours=6)

    with Session() as s:
        sp = Sport(code="football", name="Football")
        lg = League(sport=sp, code="ESP-La Liga", name="LaLiga", country="Spain")
        h = Participant(sport=sp, canonical_name="Barcelona")
        a = Participant(sport=sp, canonical_name="Valencia")
        s.add_all([sp, lg, h, a])
        s.flush()
        ev = Event(
            sport_id=sp.id,
            league_id=lg.id,
            season="2026-27",
            event_date=ko.date(),
            event_datetime_utc=ko,
            home_id=h.id,
            away_id=a.id,
            status="scheduled",
        )
        r1 = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
        r2 = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v2")
        s.add_all([ev, r1, r2])
        s.flush()
        for r in (r1, r2):
            s.add(
                Prediction(
                    event_id=ev.id,
                    model_run_id=r.id,
                    market="btts",
                    prediction_json={"yes": 0.62, "no": 0.38},
                    created_at_utc=now_utc - timedelta(hours=1),
                )
            )
        s.add_all(
            [
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_btts_yes", metric_value=1.95, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_btts_no", metric_value=1.95, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
            ]
        )
        s.commit()

        # Primera corrida sella el pick bajo r2 (latest_prod); segunda llamada no debe duplicar
        out1 = generate_and_seal_paper_picks(s, sport_code="football", days_ahead=2, today=ko.date())
        assert out1["picks_created"] == 1
        out2 = generate_and_seal_paper_picks(s, sport_code="football", days_ahead=2, today=ko.date())
        assert out2["picks_created"] == 0

        # Simular duplicado legado en SQLite bajo r1 y ejecutar migración idempotente
        dup = PaperPick(
            event_id=ev.id,
            model_run_id=r1.id,
            market="btts",
            selection="yes",
            selection_label="Ambos anotan: Sí",
            odds_key="odds_btts_yes",
            odds_source="oddspapi_pinnacle",
            model_prob=0.62,
            market_odds=1.95,
            market_fair_prob=0.50,
            edge=0.12,
            ev=0.209,
            stake_kelly=5.0,
            stake_flat=1.0,
            bankroll_at_pick=100.0,
            status="pending",
            created_at_utc=now_utc,
        )
        s.add(dup)
        s.commit()

    _run_sqlite_migrations(engine)

    with Session() as s:
        active = s.scalars(select(PaperPick).where(PaperPick.status != "void_leakage")).all()
        assert len(active) == 1
        idxs = inspect(engine).get_indexes("paper_picks")
        assert any(ix["name"] == "uq_paper_pick_active_ems" for ix in idxs)


def test_kelly_floor_fair_prob_guard_and_value_overround_guards():
    from src.core.evals.picks import compute_kelly_stake, evaluate_pick_eligibility
    from src.core.evals.value import remove_vig_proportional

    # Stake entero mínimo (1 u = 1% del bank): 1.0% -> Stake 1; 0.25% (< 0.5%) -> 0 sin inflar
    assert compute_kelly_stake(0.52, 2.00, 100.0, kelly_fraction=0.25, min_stake_units=1.0) == 1.0
    assert compute_kelly_stake(0.505, 2.00, 100.0, kelly_fraction=0.25, min_stake_units=1.0) == 0.0

    # Sin market_fair_prob se rechaza pick
    ok, reason, _, _ = evaluate_pick_eligibility(0.60, 2.00, None)
    assert ok is False and reason == "missing_market_fair_prob"

    # Overround corrupto / invertido o <= 1.01 se rechaza en remove_vig_proportional
    probs_low_sum, vig_low = remove_vig_proportional([2.50, 2.50])  # sum=0.80 < 0.985
    assert all(p is None for p in probs_low_sum) and vig_low is None
    probs_high_vig, vig_high = remove_vig_proportional([1.15, 1.15])  # sum=1.739 > 1.35
    assert all(p is None for p in probs_high_vig) and vig_high is None


def test_dashboard_tab3_uses_metric_accuracy_and_filters_post_kickoff_odds():
    import pytest
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.core.dashboard.generator import collect_dashboard_data
    from src.core.db.models import Base, EvalMetric, Event, EventStat, League, ModelRun, Participant, Prediction, Sport
    from src.core.evals.metrics import evaluate_all_football_markets

    # Verificar que count_metrics emite ambas claves o{tag}_accuracy y o{tag}_acc
    eval_out = evaluate_all_football_markets(
        y_home=[2, 0],
        y_away=[1, 0],
        preds={
            "p_1x2": [[0.6, 0.2, 0.2], [0.3, 0.4, 0.3]],
            "p_btts": [0.55, 0.30],
            "exp_total_goals": [2.7, 1.8],
            "p_over_25": [0.58, 0.35],
            "exp_home_goals": [1.7, 0.9],
            "p_home_over_15": [0.55, 0.25],
            "exp_away_goals": [1.0, 0.9],
            "p_away_over_15": [0.30, 0.25],
        },
    )
    assert "o25_accuracy" in eval_out["total_goals"] and "o25_acc" in eval_out["total_goals"]

    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    now_utc = datetime.now(timezone.utc)
    ko = now_utc + timedelta(hours=3)

    with Session() as s:
        sp = Sport(code="football", name="Football")
        lg = League(sport=sp, code="ENG-Premier League", name="Premier League", country="England")
        h = Participant(sport=sp, canonical_name="Arsenal")
        a = Participant(sport=sp, canonical_name="Everton")
        s.add_all([sp, lg, h, a])
        s.flush()
        ev = Event(
            sport_id=sp.id,
            league_id=lg.id,
            season="2026-27",
            event_date=ko.date(),
            event_datetime_utc=ko,
            home_id=h.id,
            away_id=a.id,
            status="scheduled",
        )
        run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
        s.add_all([ev, run])
        s.flush()
        s.add(Prediction(event_id=ev.id, model_run_id=run.id, market="btts", prediction_json={"yes": 0.60, "no": 0.40}, created_at_utc=now_utc))
        # Cuota legítima pre-kickoff vs cuota contaminada post-kickoff (recorded > ko)
        s.add_all(
            [
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_btts_yes", metric_value=1.80, source="espn_draftkings", recorded_at_utc=now_utc),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_btts_no", metric_value=2.00, source="espn_draftkings", recorded_at_utc=now_utc),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_btts_yes", metric_value=3.50, source="the_odds_api", recorded_at_utc=ko + timedelta(minutes=20)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_btts_no", metric_value=1.30, source="the_odds_api", recorded_at_utc=ko + timedelta(minutes=20)),
                EvalMetric(model_run_id=run.id, league_id=None, market="1x2", metric_name="accuracy", metric_value=0.55, n_samples=10),
                EvalMetric(model_run_id=run.id, league_id=None, market="dnb", metric_name="accuracy", metric_value=0.70, n_samples=7),
                EvalMetric(model_run_id=run.id, league_id=None, market="total_goals", metric_name="o25_accuracy", metric_value=0.60, n_samples=10),
            ]
        )
        s.commit()

        data = collect_dashboard_data(s, sport_code="football", days_ahead=2, today=ko.date())
        # Post-kickoff 3.50 debe haber sido ignorada en favor de 1.80 pre-kickoff
        btts_rows = data["matches"][0]["value_tables"]["btts"]["rows"]
        assert btts_rows[0]["market_odds"] == pytest.approx(1.80)

        # Tab 3 debe mostrar 60% en O/U 2.5 y n_samples=7 en DNB
        mv = {r["market"]: r for r in data["market_validation_rows"]}
        assert mv["2. Sin Empate (DNB)"]["n_samples"] == 7
        assert mv["4. Goles Totales (O/U 2.5)"]["accuracy"] == pytest.approx(0.60)


def test_dashboard_redesign_pick_tiers_balance_dropdown_and_models_tab(tmp_path: Path):
    import pytest
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from src.core.dashboard.generator import render_dashboard_html
    from src.core.db.models import Base, Event, League, ModelRun, PaperPick, Participant, Prediction, Sport
    from src.core.evals.picks import summarize_paper_trading

    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    now_utc = datetime.now(timezone.utc)
    ko_past = now_utc - timedelta(hours=3)
    ko_fut = now_utc + timedelta(hours=4)

    with Session() as s:
        sp = Sport(code="football", name="Football")
        lg = League(sport=sp, code="ENG-Premier League", name="Premier League", country="England")
        h = Participant(sport=sp, canonical_name="Arsenal")
        a = Participant(sport=sp, canonical_name="Chelsea")
        s.add_all([sp, lg, h, a])
        s.flush()
        ev_done = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=ko_past.date(), event_datetime_utc=ko_past,
            home_id=h.id, away_id=a.id, home_score=2, away_score=0, status="finished",
        )
        ev_next = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=ko_fut.date(), event_datetime_utc=ko_fut,
            home_id=a.id, away_id=h.id, status="scheduled",
        )
        run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
        s.add_all([ev_done, ev_next, run])
        s.flush()
        s.add(Prediction(event_id=ev_next.id, model_run_id=run.id, market="1x2", prediction_json={"home": 0.5, "draw": 0.25, "away": 0.25}, created_at_utc=now_utc))
        # Partido cerrado: 1 Principal (stake 4.0 -> ganado +4.0u) y 1 Secundario (stake 1.5 -> perdido -1.5u)
        s.add_all(
            [
                PaperPick(
                    event_id=ev_done.id, model_run_id=run.id, market="1x2", selection="home",
                    selection_label="Gana Arsenal", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
                    model_prob=0.60, market_odds=2.00, market_fair_prob=0.50, edge=0.10, ev=0.20,
                    stake_kelly=4.0, stake_flat=1.0, bankroll_at_pick=100.0,
                    status="won", pnl_kelly=4.0, pnl_flat=1.0, created_at_utc=ko_past - timedelta(hours=2),
                ),
                PaperPick(
                    event_id=ev_done.id, model_run_id=run.id, market="btts", selection="yes",
                    selection_label="Ambos anotan: Sí", odds_key="odds_btts_yes", odds_source="oddspapi_pinnacle",
                    model_prob=0.55, market_odds=1.95, market_fair_prob=0.50, edge=0.05, ev=0.0725,
                    stake_kelly=1.5, stake_flat=1.0, bankroll_at_pick=100.0,
                    status="lost", pnl_kelly=-1.5, pnl_flat=-1.0, created_at_utc=ko_past - timedelta(hours=2),
                ),
                # Partido próximo: 1 Principal (3.8 u) y 1 Secundario (1.2 u)
                PaperPick(
                    event_id=ev_next.id, model_run_id=run.id, market="1x2", selection="home",
                    selection_label="Gana Chelsea", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
                    model_prob=0.58, market_odds=2.10, market_fair_prob=0.49, edge=0.09, ev=0.218,
                    stake_kelly=3.8, stake_flat=1.0, bankroll_at_pick=102.5,
                    status="pending", created_at_utc=now_utc,
                ),
                PaperPick(
                    event_id=ev_next.id, model_run_id=run.id, market="total_goals", selection="under_25",
                    selection_label="Total - 2.5 goles", odds_key="odds_total_under_25", odds_source="oddspapi_pinnacle",
                    model_prob=0.54, market_odds=1.98, market_fair_prob=0.50, edge=0.04, ev=0.0692,
                    stake_kelly=1.2, stake_flat=1.0, bankroll_at_pick=102.5,
                    status="pending", created_at_utc=now_utc,
                ),
            ]
        )
        s.commit()

        summary = summarize_paper_trading(s, sport_code="football")
        assert summary["by_tier"]["global"]["pnl_kelly"] == pytest.approx(2.5)
        assert summary["by_tier"]["principal"]["pnl_kelly"] == pytest.approx(4.0)
        assert summary["by_tier"]["secundario"]["pnl_kelly"] == pytest.approx(-1.5)
        assert len(summary["by_league"]) == 1
        assert len(summary["by_odds_band"]) >= 1
        assert len(summary["by_confidence"]) >= 1

        out_html = tmp_path / "dash.html"
        render_dashboard_html(s, output_path=out_html, days_ahead=2, today=ko_fut.date())
        html = out_html.read_text(encoding="utf-8")
        # Elementos eliminados según especificación
        assert 'class="kpi-grid"' not in html
        assert "Solo con Picks" not in html
        assert "Solo con VALOR" not in html
        assert "Tabla Comparativa" not in html
        assert "Últimos Picks Liquidados Post-Partido" not in html
        # Elementos técnicos eliminados para experiencia de usuario final
        assert 'id="league-select"' in html
        assert 'id="tab-models"' not in html
        assert "Comparación de Modelos" not in html
        assert 'data-perf-tab="calibration"' not in html
        assert 'class="tab-count"' not in html
        assert "★ PICK PRINCIPAL" in html
        assert "Secundario #2" in html
        assert "Picks Principales (#1 por partido)" in html
        assert "Picks Secundarios (#2+ por partido)" in html


def test_context_stake_modulator_option_a_adjusts_stake_and_directionality():
    import pytest
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker
    from src.core.db.models import Base, ContextSignal, Event, EventStat, League, ModelRun, PaperPick, Participant, Prediction, Sport
    from src.core.evals.picks import generate_and_seal_paper_picks

    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    now_utc = datetime.now(timezone.utc)
    ko = now_utc + timedelta(hours=5)

    with Session() as s:
        sp = Sport(code="football", name="Football")
        lg = League(sport=sp, code="ENG-Premier League", name="Premier League", country="England")
        h = Participant(sport=sp, canonical_name="Arsenal")
        a = Participant(sport=sp, canonical_name="Everton")
        s.add_all([sp, lg, h, a])
        s.flush()
        ev = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=ko.date(), event_datetime_utc=ko,
            home_id=h.id, away_id=a.id, status="scheduled",
        )
        run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
        s.add_all([ev, run])
        s.flush()
        s.add_all(
            [
                Prediction(event_id=ev.id, model_run_id=run.id, market="1x2", prediction_json={"home": 0.60, "draw": 0.22, "away": 0.18}, created_at_utc=now_utc - timedelta(hours=1)),
                Prediction(event_id=ev.id, model_run_id=run.id, market="btts", prediction_json={"yes": 0.40, "no": 0.60}, created_at_utc=now_utc - timedelta(hours=1)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_1x2_home", metric_value=1.90, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=20)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_1x2_draw", metric_value=3.60, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=20)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_1x2_away", metric_value=4.50, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=20)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_btts_yes", metric_value=2.05, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=20)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_btts_no", metric_value=1.90, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=20)),
                # Baja HIGH confirmada en Arsenal (Local) pre-partido
                ContextSignal(
                    event_id=ev.id, participant_id=h.id, signal_type="injury", impact_level="high",
                    summary="FPL oficial (Arsenal): Saka out", source_url="https://fpl.test/1",
                    extracted_at_utc=now_utc - timedelta(minutes=10), expires_at_utc=now_utc + timedelta(hours=24),
                    raw_json={"source": "fpl_api", "side": "home", "extraction_tier": "A_deterministic"},
                ),
                # Señal post-kickoff sobre Everton (debe ignorarse por Zero Data Leakage)
                ContextSignal(
                    event_id=ev.id, participant_id=a.id, signal_type="injury", impact_level="critical",
                    summary="Post-kickoff leaked signal", source_url="https://fpl.test/2",
                    extracted_at_utc=ko + timedelta(minutes=10), expires_at_utc=ko + timedelta(hours=24),
                    raw_json={"source": "fpl_api", "side": "away", "extraction_tier": "A_deterministic"},
                ),
            ]
        )
        s.commit()

        res = generate_and_seal_paper_picks(s, sport_code="football", days_ahead=2, today=ko.date())
        assert res["picks_created"] == 2
        assert res["context_adjusted"] == 1

        picks = { (p.market, p.selection): p for p in s.scalars(select(PaperPick)).all() }
        pk_home = picks[("1x2", "home")]
        pk_btts_no = picks[("btts", "no")]

        # 1X2 Home sufre -25% por baja HIGH en Arsenal -> pasa a ser MENOR que BTTS No (que queda intacto 1.0x)
        assert pk_home.context_multiplier == pytest.approx(0.75)
        assert pk_home.context_note is not None and "Arsenal" in pk_home.context_note
        assert pk_btts_no.context_multiplier == pytest.approx(1.0)
        assert pk_btts_no.context_note is None
        assert pk_home.stake_kelly < pk_btts_no.stake_kelly


def test_refresh_closing_odds_pre_kickoff_and_clv_settlement(tmp_path: Path):
    """Verifica captura pura de cierre pre-kickoff (CLV real), ventana temporal y cero fuga."""
    import pytest
    from src.core.db.models import Base, Event, EventStat, League, ModelRun, PaperPick, Participant, Sport
    from src.core.evals.picks import (
        find_imminent_pending_pick_events,
        refresh_closing_odds_for_pending_picks,
        settle_paper_picks,
    )

    db_file = tmp_path / "clv_test.db"
    engine = create_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    now_utc = datetime(2026, 12, 5, 13, 45, tzinfo=timezone.utc)
    ko_imminent = now_utc + timedelta(minutes=45)   # dentro de ventana 180 min
    ko_later = now_utc + timedelta(hours=8)         # fuera de ventana 180 min
    ko_started = now_utc - timedelta(minutes=15)    # ya iniciado (prohibido tocar)

    with Session() as s:
        sp = Sport(code="football", name="Football")
        lg = League(sport=sp, code="ENG-Premier League", name="Premier League", country="England")
        t1 = Participant(sport=sp, canonical_name="Liverpool")
        t2 = Participant(sport=sp, canonical_name="Chelsea")
        t3 = Participant(sport=sp, canonical_name="Arsenal")
        t4 = Participant(sport=sp, canonical_name="Tottenham")
        s.add_all([sp, lg, t1, t2, t3, t4])
        s.flush()
        run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
        s.add(run)
        s.flush()

        ev_imm = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=ko_imminent.date(), event_datetime_utc=ko_imminent,
            home_id=t1.id, away_id=t2.id, status="scheduled",
        )
        ev_lat = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=ko_later.date(), event_datetime_utc=ko_later,
            home_id=t3.id, away_id=t4.id, status="scheduled",
        )
        ev_sta = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=ko_started.date(), event_datetime_utc=ko_started,
            home_id=t2.id, away_id=t3.id, status="scheduled",
        )
        s.add_all([ev_imm, ev_lat, ev_sta])
        s.flush()

        # Picks sellados temprano (cuota apertura 2.15)
        pk_imm = PaperPick(
            event_id=ev_imm.id, model_run_id=run.id, market="1x2", selection="home",
            selection_label="Gana Liverpool", odds_key="odds_1x2_home", odds_source="oddspapi_bet365",
            model_prob=0.55, market_odds=2.15, market_fair_prob=0.455, edge=0.095, ev=0.1825,
            stake_kelly=3.0, stake_flat=1.0, bankroll_at_pick=100.0,
            closing_odds=2.15, closing_fair_prob=0.455, closing_odds_source="oddspapi_bet365",
            status="pending", created_at_utc=now_utc - timedelta(hours=4),
        )
        pk_lat = PaperPick(
            event_id=ev_lat.id, model_run_id=run.id, market="1x2", selection="home",
            selection_label="Gana Arsenal", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
            model_prob=0.55, market_odds=2.05, market_fair_prob=0.48, edge=0.07, ev=0.1275,
            stake_kelly=2.0, stake_flat=1.0, bankroll_at_pick=100.0,
            closing_odds=2.05, closing_fair_prob=0.48, closing_odds_source="oddspapi_pinnacle",
            status="pending", created_at_utc=now_utc - timedelta(hours=4),
        )
        pk_sta = PaperPick(
            event_id=ev_sta.id, model_run_id=run.id, market="1x2", selection="home",
            selection_label="Gana Chelsea", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
            model_prob=0.52, market_odds=2.10, market_fair_prob=0.465, edge=0.055, ev=0.092,
            stake_kelly=2.0, stake_flat=1.0, bankroll_at_pick=100.0,
            closing_odds=2.10, closing_fair_prob=0.465, closing_odds_source="oddspapi_pinnacle",
            status="pending", created_at_utc=ko_started - timedelta(hours=2),
        )
        s.add_all([pk_imm, pk_lat, pk_sta])

        # Cuotas nuevas de cierre Pinnacle (Liverpool bajó fuerte a 1.85 -> gran CLV positivo)
        s.add_all(
            [
                EventStat(event_id=ev_imm.id, side="match", category="odds", metric_name="odds_1x2_home", metric_value=1.85, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=2)),
                EventStat(event_id=ev_imm.id, side="match", category="odds", metric_name="odds_1x2_draw", metric_value=3.70, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=2)),
                EventStat(event_id=ev_imm.id, side="match", category="odds", metric_name="odds_1x2_away", metric_value=4.50, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=2)),
                # Cuotas nuevas para el partido lejano y el ya iniciado
                EventStat(event_id=ev_lat.id, side="match", category="odds", metric_name="odds_1x2_home", metric_value=1.90, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=2)),
                EventStat(event_id=ev_lat.id, side="match", category="odds", metric_name="odds_1x2_draw", metric_value=3.60, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=2)),
                EventStat(event_id=ev_lat.id, side="match", category="odds", metric_name="odds_1x2_away", metric_value=4.20, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=2)),
                EventStat(event_id=ev_sta.id, side="match", category="odds", metric_name="odds_1x2_home", metric_value=1.50, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=2)),
                EventStat(event_id=ev_sta.id, side="match", category="odds", metric_name="odds_1x2_draw", metric_value=4.20, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=2)),
                EventStat(event_id=ev_sta.id, side="match", category="odds", metric_name="odds_1x2_away", metric_value=6.50, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=2)),
            ]
        )
        s.commit()

        # 1. Solo ev_imm debe aparecer como inminente en ventana 180 min
        imm_list = find_imminent_pending_pick_events(s, sport_code="football", window_minutes=180, now_utc=now_utc)
        assert [x["event_id"] for x in imm_list] == [ev_imm.id]

        # 2. Refrescar cierre: solo actualiza pk_imm, preserva market_odds y respeta zero-leakage
        res = refresh_closing_odds_for_pending_picks(s, sport_code="football", window_minutes=180, now_utc=now_utc)
        assert res["status"] == "ok"
        assert res["events_checked"] == 1
        assert res["closing_updated"] == 1

        s.refresh(pk_imm)
        s.refresh(pk_lat)
        s.refresh(pk_sta)

        assert pk_imm.market_odds == pytest.approx(2.15)  # apertura inmutable
        assert pk_imm.closing_odds == pytest.approx(1.85)
        assert pk_imm.closing_odds_source == "oddspapi_pinnacle"
        assert pk_imm.closing_fair_prob is not None and pk_imm.closing_fair_prob > 0.51
        # Fuera de ventana y partido ya iniciado quedan intactos
        assert pk_lat.closing_odds == pytest.approx(2.05)
        assert pk_sta.closing_odds == pytest.approx(2.10)

        # 3. Liquidar ev_imm y comprobar CLV real positivo (> +10%)
        ev_imm.status = "finished"
        ev_imm.home_score = 2
        ev_imm.away_score = 0
        s.commit()

        settle_res = settle_paper_picks(s, sport_code="football")
        assert settle_res["settled"] == 1
        s.refresh(pk_imm)
        assert pk_imm.status == "won"
        assert pk_imm.clv_pct is not None and pk_imm.clv_pct > 0.10


def test_double_chance_no_vig_picks_and_settlement(tmp_path: Path):
    """Verifica Doble Oportunidad (1X/12/X2): no-vig suma 2.0, sellado de pick, CLV y liquidación."""
    import pytest
    from src.core.db.models import Base, Event, EventStat, League, ModelRun, PaperPick, Participant, Prediction, Sport
    from src.core.evals.picks import (
        generate_and_seal_paper_picks,
        refresh_closing_odds_for_pending_picks,
        settle_outcome_football,
        settle_paper_picks,
    )
    from src.core.evals.value import remove_vig_proportional

    # 1. No-vig proporcional con target_sum=2.0 (ejemplo exacto 50%/25%/25% con 5% vig -> 1X=75%, 12=75%, 2X=50%)
    fps, vig = remove_vig_proportional([1 / (0.75 * 1.05), 1 / (0.75 * 1.05), 1 / (0.50 * 1.05)], target_sum=2.0)
    assert vig == pytest.approx(0.05, abs=1e-4)
    assert fps[0] == pytest.approx(0.75, abs=1e-4)
    assert fps[1] == pytest.approx(0.75, abs=1e-4)
    assert fps[2] == pytest.approx(0.50, abs=1e-4)

    # 2. Reglas de liquidación exactas
    assert settle_outcome_football("double_chance", "1x", 1, 1) == "won"
    assert settle_outcome_football("double_chance", "1x", 2, 0) == "won"
    assert settle_outcome_football("double_chance", "1x", 0, 1) == "lost"
    assert settle_outcome_football("double_chance", "2x", 1, 1) == "won"
    assert settle_outcome_football("double_chance", "2x", 0, 2) == "won"
    assert settle_outcome_football("double_chance", "2x", 1, 0) == "lost"
    assert settle_outcome_football("double_chance", "12", 2, 1) == "won"
    assert settle_outcome_football("double_chance", "12", 1, 1) == "lost"

    # 3. End-to-end: predicción + cuotas DC Pinnacle -> sellado pick 1X -> cierre -> liquidación en empate 1-1
    db_file = tmp_path / "dc_test.db"
    engine = create_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    now_utc = datetime.now(timezone.utc)
    ko = now_utc + timedelta(hours=1)

    with Session() as s:
        sp = Sport(code="football", name="Football")
        lg = League(sport=sp, code="ESP-La Liga", name="LaLiga", country="Spain")
        h = Participant(sport=sp, canonical_name="Alaves")
        a = Participant(sport=sp, canonical_name="Espanyol")
        s.add_all([sp, lg, h, a])
        s.flush()
        run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
        ev = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=ko.date(), event_datetime_utc=ko,
            home_id=h.id, away_id=a.id, status="scheduled",
        )
        s.add_all([run, ev])
        s.flush()
        s.add_all(
            [
                Prediction(
                    event_id=ev.id, model_run_id=run.id, market="double_chance",
                    prediction_json={"1x": 0.78, "12": 0.72, "2x": 0.50},
                    created_at_utc=now_utc - timedelta(minutes=30),
                ),
                # Cuotas Pinnacle con valor claro en 1X (1.42 * 0.78 - 1 = +10.76% EV)
                EventStat(event_id=ev.id, side="home", category="odds", metric_name="odds_dc_1x", metric_value=1.42, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=15)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_dc_12", metric_value=1.35, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=15)),
                EventStat(event_id=ev.id, side="away", category="odds", metric_name="odds_dc_2x", metric_value=1.70, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=15)),
            ]
        )
        s.commit()

        res = generate_and_seal_paper_picks(s, sport_code="football", days_ahead=2, today=ko.date())
        assert res["picks_created"] >= 1
        pk = s.scalar(select(PaperPick).where(PaperPick.market == "double_chance", PaperPick.selection == "1x"))
        assert pk is not None
        assert pk.market_odds == pytest.approx(1.42)

        # Movimiento de cierre a 1.32 en 1X -> refresh_closing_odds debe capturar cierre
        st_1x = s.scalar(select(EventStat).where(EventStat.event_id == ev.id, EventStat.metric_name == "odds_dc_1x"))
        st_1x.metric_value = 1.32
        s.commit()
        ref = refresh_closing_odds_for_pending_picks(s, sport_code="football", window_minutes=180, now_utc=now_utc)
        assert ref["closing_updated"] == 1

        # Empate 1-1 -> 1X gana y CLV > 0
        ev.status = "finished"
        ev.home_score = 1
        ev.away_score = 1
        s.commit()
        st = settle_paper_picks(s, sport_code="football")
        assert st["won"] >= 1
        s.refresh(pk)
        assert pk.status == "won"
        assert pk.clv_pct is not None and pk.clv_pct > 0.0


def test_non_overlapping_picks_max_1_plus_3_and_prune_pending(tmp_path: Path):
    """Verifica 1 principal + máx. 3 secundarios sin mercados sobrepuestos (-1.5 vs -2.5, 1X2 vs DNB, subconjuntos)."""
    import pytest
    from src.core.db.models import Base, Event, EventStat, League, ModelRun, PaperPick, Participant, Prediction, Sport
    from src.core.evals.picks import (
        generate_and_seal_paper_picks,
        picks_overlap,
        prune_redundant_pending_picks,
    )

    # 1. Detector de sobreposición
    assert picks_overlap("total_goals", "under_15", "total_goals", "under_25") is True
    assert picks_overlap("total_goals", "under_25", "total_goals", "under_35") is True
    assert picks_overlap("home_goals", "over_15", "home_goals", "over_25") is True
    assert picks_overlap("1x2", "home", "dnb", "home") is True
    assert picks_overlap("1x2", "home", "double_chance", "1x") is True
    assert picks_overlap("btts", "no", "home_goals", "under_05") is True
    assert picks_overlap("btts", "yes", "total_goals", "over_15") is True
    assert picks_overlap("btts", "yes", "total_goals", "under_15") is True  # contradictorio
    # Mercados genuinamente complementarios NO deben bloquearse
    assert picks_overlap("1x2", "home", "btts", "no") is False
    assert picks_overlap("dnb", "home", "total_goals", "under_35") is False
    assert picks_overlap("btts", "yes", "total_goals", "over_25") is False

    # 2. Generación con 6+ mercados elegibles (incluyendo -2.5/-3.5 y 1X2/DNB) -> máx 4 sin sobreposición
    db_file = tmp_path / "non_overlap.db"
    engine = create_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    now_utc = datetime.now(timezone.utc)
    ko = now_utc + timedelta(hours=6)

    with Session() as s:
        sp = Sport(code="football", name="Football")
        lg = League(sport=sp, code="ENG-Premier League", name="Premier League", country="England")
        h = Participant(sport=sp, canonical_name="Arsenal")
        a = Participant(sport=sp, canonical_name="Fulham")
        s.add_all([sp, lg, h, a])
        s.flush()
        run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
        ev = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=ko.date(), event_datetime_utc=ko,
            home_id=h.id, away_id=a.id, status="scheduled",
        )
        s.add_all([run, ev])
        s.flush()
        s.add_all(
            [
                Prediction(event_id=ev.id, model_run_id=run.id, market="1x2", prediction_json={"home": 0.62, "draw": 0.22, "away": 0.16}, created_at_utc=now_utc - timedelta(hours=1)),
                Prediction(event_id=ev.id, model_run_id=run.id, market="dnb", prediction_json={"home": 0.79, "away": 0.21}, created_at_utc=now_utc - timedelta(hours=1)),
                Prediction(event_id=ev.id, model_run_id=run.id, market="btts", prediction_json={"yes": 0.42, "no": 0.58}, created_at_utc=now_utc - timedelta(hours=1)),
                Prediction(event_id=ev.id, model_run_id=run.id, market="total_goals", prediction_json={"expected": 2.3, "over_15": 0.70, "over_25": 0.44, "over_35": 0.24}, created_at_utc=now_utc - timedelta(hours=1)),
                Prediction(event_id=ev.id, model_run_id=run.id, market="home_goals", prediction_json={"expected": 1.6, "over_05": 0.80, "over_15": 0.45, "over_25": 0.20}, created_at_utc=now_utc - timedelta(hours=1)),
                Prediction(event_id=ev.id, model_run_id=run.id, market="away_goals", prediction_json={"expected": 0.7, "over_05": 0.48, "over_15": 0.24, "over_25": 0.08}, created_at_utc=now_utc - timedelta(hours=1)),
                # Cuotas con valor en: 1X2 home, DNB home, BTTS no, Total -2.5, Total -3.5, Home -1.5, Home -2.5, Away -1.5
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_1x2_home", metric_value=1.95, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_1x2_draw", metric_value=3.70, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_1x2_away", metric_value=4.20, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_dnb_home", metric_value=1.55, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_dnb_away", metric_value=2.70, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_btts_yes", metric_value=2.00, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_btts_no", metric_value=2.10, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_total_over_25", metric_value=1.85, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_total_under_25", metric_value=2.15, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_total_over_35", metric_value=2.55, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="match", category="odds", metric_name="odds_total_under_35", metric_value=1.60, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="home", category="odds", metric_name="odds_home_over_15", metric_value=1.85, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="home", category="odds", metric_name="odds_home_under_15", metric_value=2.15, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="home", category="odds", metric_name="odds_home_over_25", metric_value=2.90, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="home", category="odds", metric_name="odds_home_under_25", metric_value=1.45, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="away", category="odds", metric_name="odds_away_over_15", metric_value=2.55, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
                EventStat(event_id=ev.id, side="away", category="odds", metric_name="odds_away_under_15", metric_value=1.60, source="oddspapi_pinnacle", recorded_at_utc=now_utc - timedelta(minutes=10)),
            ]
        )
        s.commit()

        res = generate_and_seal_paper_picks(s, sport_code="football", days_ahead=2, today=ko.date())
        sealed = s.scalars(select(PaperPick).where(PaperPick.event_id == ev.id)).all()
        assert res["picks_created"] == len(sealed)
        assert 1 <= len(sealed) <= 4  # 1 principal + máx 3 secundarios
        # Ningún par de picks sellados en el mismo partido puede sobreponerse
        for i in range(len(sealed)):
            for j in range(i + 1, len(sealed)):
                assert not picks_overlap(sealed[i].market, sealed[i].selection, sealed[j].market, sealed[j].selection)

        # 3. Simular legado con pick sobrepuesto en pending y verificar prune_redundant_pending_picks
        extra_overlap = PaperPick(
            event_id=ev.id, model_run_id=run.id, market="total_goals", selection="under_15",
            selection_label="Total - 1.5 goles", odds_key="odds_total_under_15", odds_source="oddspapi_pinnacle",
            model_prob=0.41, market_odds=2.80, market_fair_prob=0.35, edge=0.06, ev=0.148,
            stake_kelly=1.0, stake_flat=1.0, bankroll_at_pick=100.0,
            status="pending", created_at_utc=now_utc,
        )
        s.add(extra_overlap)
        s.commit()
        prune_out = prune_redundant_pending_picks(s, sport_code="football", now_utc=now_utc)
        assert prune_out["picks_removed"] >= 1
        after = s.scalars(select(PaperPick).where(PaperPick.event_id == ev.id)).all()
        assert len(after) <= 4
        assert sum(1 for p in after if p.market == "total_goals") <= 1


def test_dashboard_picks_league_grouping_ordering_suggested_parlays_and_ux(tmp_path: Path):
    """Verifica agrupación de picks por liga (stake desc -> hora asc), combinadas sugeridas y mejoras UX."""
    import pytest
    from src.core.dashboard.generator import render_dashboard_html
    from src.core.db.models import Base, Event, League, ModelRun, PaperPick, Participant, Prediction, Sport

    session = _make_memory_session()
    sp = Sport(code="football", name="Football")
    session.add(sp)
    session.flush()
    lg_eng = League(sport_id=sp.id, code="ENG-Premier League", name="Premier League", country="England")
    lg_esp = League(sport_id=sp.id, code="ESP-La Liga", name="LaLiga", country="Spain")
    session.add_all([lg_eng, lg_esp])
    session.flush()
    teams = [Participant(sport_id=sp.id, canonical_name=n) for n in ("Arsenal", "Chelsea", "Liverpool", "Everton", "Barcelona", "Sevilla")]
    session.add_all(teams)
    session.flush()
    run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
    session.add(run)
    session.flush()

    today = date(2026, 12, 5)
    ev_eng_late = Event(
        sport_id=sp.id, league_id=lg_eng.id, season="2026-27",
        event_date=today, event_datetime_utc=datetime(2026, 12, 5, 20, 0, tzinfo=timezone.utc),
        home_id=teams[0].id, away_id=teams[1].id, status="scheduled",
    )
    ev_eng_early = Event(
        sport_id=sp.id, league_id=lg_eng.id, season="2026-27",
        event_date=today, event_datetime_utc=datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc),
        home_id=teams[2].id, away_id=teams[3].id, status="scheduled",
        external_ids_json={"espn_id": "401878749"},
    )
    ev_esp = Event(
        sport_id=sp.id, league_id=lg_esp.id, season="2026-27",
        event_date=today, event_datetime_utc=datetime(2026, 12, 5, 17, 0, tzinfo=timezone.utc),
        home_id=teams[4].id, away_id=teams[5].id, status="scheduled",
    )
    session.add_all([ev_eng_late, ev_eng_early, ev_esp])
    session.flush()

    for ev in (ev_eng_late, ev_eng_early, ev_esp):
        session.add(Prediction(event_id=ev.id, model_run_id=run.id, market="1x2", prediction_json={"home": 0.65, "draw": 0.20, "away": 0.15}))
        session.add(Prediction(event_id=ev.id, model_run_id=run.id, market="total_goals", prediction_json={"expected": 2.4, "over_15": 0.72, "over_25": 0.45, "over_35": 0.24}))

    # En Premier League: dos picks de Stake 4 a distintas horas (14:00 vs 20:00) y uno de Stake 5 a las 20:00
    # Orden esperado dentro de Premier League: Stake 5 (20:00) -> Stake 4 (14:00) -> Stake 4 (20:00)
    session.add_all(
        [
            PaperPick(
                event_id=ev_eng_late.id, model_run_id=run.id, market="total_goals", selection="under_35",
                selection_label="Total - 3.5 goles", odds_key="odds_total_under_35", odds_source="oddspapi_pinnacle",
                model_prob=0.76, market_odds=1.52, market_fair_prob=0.65, edge=0.11, ev=0.155,
                stake_kelly=5.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending",
            ),
            PaperPick(
                event_id=ev_eng_late.id, model_run_id=run.id, market="1x2", selection="home",
                selection_label="Gana Arsenal", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
                model_prob=0.65, market_odds=1.78, market_fair_prob=0.56, edge=0.09, ev=0.157,
                stake_kelly=4.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending",
            ),
            PaperPick(
                event_id=ev_eng_early.id, model_run_id=run.id, market="1x2", selection="home",
                selection_label="Gana Liverpool", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
                model_prob=0.70, market_odds=1.65, market_fair_prob=0.60, edge=0.10, ev=0.155,
                stake_kelly=4.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending",
            ),
            PaperPick(
                event_id=ev_esp.id, model_run_id=run.id, market="1x2", selection="home",
                selection_label="Gana Barcelona", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
                model_prob=0.72, market_odds=1.58, market_fair_prob=0.62, edge=0.10, ev=0.1376,
                stake_kelly=4.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending",
            ),
        ]
    )
    session.commit()

    out_html = tmp_path / "dash_ux.html"
    _, data = render_dashboard_html(session, output_path=out_html, days_ahead=3, today=today)
    html = out_html.read_text(encoding="utf-8")

    # 1. Agrupación por partido y orden estricto: Hora ↑ → Partido → Stake ↓
    # Partidos: Liverpool vs Everton (14:00), Barcelona vs Sevilla (17:00), Arsenal vs Chelsea (20:00)
    match_cards = data["active_picks_by_match"]
    assert [mc["match"] for mc in match_cards] == [
        "Liverpool vs Everton",   # 14:00 UTC
        "Barcelona vs Sevilla",   # 17:00 UTC
        "Arsenal vs Chelsea",     # 20:00 UTC
    ]
    # Dentro de Arsenal vs Chelsea (20:00), los picks deben ordenarse por Stake ↓ (5 -> 4)
    ars_card = match_cards[2]
    assert [p["selection_label"] for p in ars_card["picks"]] == [
        "Total - 3.5 goles",  # Stake 5
        "Gana Arsenal",       # Stake 4
    ]
    # Agrupación por día y lista plana también respetan Hora ↑ → Partido → Stake ↓
    assert len(data["active_picks_by_day"]) == 1
    assert [p["selection_label"] for p in data["active_picks"]] == [
        "Gana Liverpool",     # 14:00 UTC · Stake 4
        "Gana Barcelona",     # 17:00 UTC · Stake 4
        "Total - 3.5 goles",  # 20:00 UTC · Stake 5
        "Gana Arsenal",       # 20:00 UTC · Stake 4
    ]

    # 2. Combinadas sugeridas generadas sobre partidos distintos con probabilidad y EV verificables
    today_parlays = data["suggested_parlays"]["today"]
    assert len(today_parlays) >= 2
    for cb in today_parlays:
        assert len(set(cb["event_ids"])) == cb["n_legs"]
        assert cb["ev"] > 0.05
        assert cb["joint_prob"] == pytest.approx(
            float(cb["legs"][0]["model_prob"]) * float(cb["legs"][1]["model_prob"])
            * (float(cb["legs"][2]["model_prob"]) if cb["n_legs"] == 3 else 1.0),
            abs=1e-3,
        )

    # 3. Mejoras UX presentes en HTML (agrupador por liga + tarjetas por partido ordenadas por hora/partido/stake)
    eng_grp = next(g for g in data["active_picks_by_league"] if g["name"] == "Premier League")
    assert [mc["match"] for mc in eng_grp["matches"]] == [
        "Liverpool vs Everton",   # 14:00 UTC
        "Arsenal vs Chelsea",     # 20:00 UTC
    ]
    assert [p["selection_label"] for p in eng_grp["matches"][1]["picks"]] == [
        "Total - 3.5 goles",  # Stake 5
        "Gana Arsenal",       # Stake 4
    ]
    assert 'data-radar-league-group="Premier League"' in html
    assert 'data-radar-league-group="LaLiga"' in html
    assert 'id="detail-expand-btn"' in html
    assert 'id="detail-close-btn"' in html
    assert f'data-picks-match-card="{ev_eng_early.id}"' in html
    assert f'data-picks-match-card="{ev_esp.id}"' in html
    assert f'data-picks-match-card="{ev_eng_late.id}"' in html
    assert html.index('data-radar-league-group="Premier League"') < html.index('data-radar-league-group="LaLiga"')
    assert html.index(f'data-picks-match-card="{ev_eng_early.id}"') < html.index(f'data-picks-match-card="{ev_eng_late.id}"')
    assert html.index(f'data-picks-match-card="{ev_eng_late.id}"') < html.index(f'data-picks-match-card="{ev_esp.id}"')
    assert html.index("Total - 3.5 goles") < html.index("Gana Arsenal")
    assert 'id="radar-rail-date-filters"' in html
    assert 'id="radar-stake-filters"' not in html
    assert 'class="picks-rail"' not in html
    assert 'Explorar señales EV+ brutas' not in html
    assert 'id="suggested-parlays-section"' in html
    assert 'id="combo-match-list"' in html
    assert 'id="combo-match-search"' in html
    assert 'id="parlay-verdict-box"' in html
    assert 'id="combo-match-select"' not in html

    # 4. Mejoras #2 (Cuota Justa + Semáforo), #3 (Tesis + Bajas inline) y #7 (Temporal + ESPN en vivo)
    liv_card = match_cards[0]
    assert liv_card["espn_id"] == "401878749"
    assert liv_card["espn_slug"] == "eng.1"
    assert liv_card["kickoff_iso_utc"] == "2026-12-05T14:00:00Z"
    assert liv_card["has_context_preview"] is True
    assert liv_card["principal_analysis"] is not None
    assert liv_card["picks"][0]["prob_tone"] == "high"
    assert liv_card["picks"][0]["fair_odds"] == pytest.approx(round(1.0 / 0.70, 2))
    assert "eng.1" in data["espn_live_config_json"]

    assert "odds-compare-chip" in html
    assert "Justa @" in html
    assert "pm-context-drawer" in html
    assert "Tesis del Pick Principal" in html
    assert 'id="radar-live-filter-btn"' in html
    assert 'id="radar-upcoming-only-btn"' not in html
    assert 'id="radar-rail-league-filters"' in html
    assert 'id="radar-tier-cards"' not in html
    assert 'pm-db-status-badge' not in html
    assert 'pm-ctx-warn' not in html
    assert 'pm-m-ev' not in html
    assert 'Stake 5' in html
    assert 'pm-status-label is-pending">Pendiente<' in html
    assert 'pm-check-btn' not in html
    assert 'data-espn-id="401878749"' in html
    assert "evaluatePickLiveStatus" in html
    assert "evaluateSgpLiveStatus" in html


def test_suggested_parlays_strictly_doubles_and_many_plus_match_sgp_rendering(tmp_path: Path):
    """Verifica máximo 2 partidos y >3 sugerencias en combinadas multi-partido + SGP por partido en el dashboard."""
    from src.core.dashboard.generator import render_dashboard_html
    from src.core.db.models import Event, EventStat, League, ModelRun, Participant, Prediction, Sport
    from src.core.evals.picks import build_suggested_parlays

    # 1. Combinadas multi-partido: 6 partidos con valor => >3 sugerencias y estrictamente n_legs == 2
    synthetic_picks = [
        {
            "event_id": i,
            "status": "pending",
            "market": "1x2",
            "market_label": "1X2",
            "selection": "home",
            "selection_label": f"Gana Equipo {i}",
            "match": f"Equipo {i} vs Rival {i}",
            "model_prob": 0.68 + (i % 3) * 0.03,
            "market_odds": 1.65 + (i % 2) * 0.12,
            "ev": 0.14 + (i % 3) * 0.03,
            "stake_kelly": 4.0,
            "context_multiplier": 1.0,
            "league_name": "Premier League",
            "league_badge": "ENG",
            "league_hue": 210,
            "is_today": True,
            "kickoff_cot": "14:00",
            "date_short_es": "05 Dic",
        }
        for i in range(1, 7)
    ]
    combos = build_suggested_parlays(synthetic_picks)
    assert len(combos) > 3
    assert len(combos) <= 15
    for cb in combos:
        assert cb["n_legs"] == 2
        assert len(cb["legs"]) == 2
        assert len(set(cb["event_ids"])) == 2
        assert cb["ev"] >= 0.08

    # 2. Dashboard con evento + cuotas reales: genera best_sgp_pick por partido y lo renderiza en HTML
    session = _make_memory_session()
    sp = Sport(code="football", name="Football")
    session.add(sp)
    session.flush()
    lg = League(sport_id=sp.id, code="ENG-Premier League", name="Premier League", country="England")
    session.add(lg)
    session.flush()
    t1 = Participant(sport_id=sp.id, canonical_name="Arsenal")
    t2 = Participant(sport_id=sp.id, canonical_name="Everton")
    session.add_all([t1, t2])
    session.flush()
    run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
    session.add(run)
    session.flush()

    today = date(2026, 12, 5)
    ev = Event(
        sport_id=sp.id, league_id=lg.id, season="2026-27",
        event_date=today, event_datetime_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc),
        home_id=t1.id, away_id=t2.id, status="scheduled",
    )
    session.add(ev)
    session.flush()

    session.add_all([
        Prediction(event_id=ev.id, model_run_id=run.id, market="1x2", prediction_json={"home": 0.60, "draw": 0.23, "away": 0.17}),
        Prediction(event_id=ev.id, model_run_id=run.id, market="btts", prediction_json={"yes": 0.50, "no": 0.50}),
        Prediction(event_id=ev.id, model_run_id=run.id, market="total_goals", prediction_json={"expected": 2.75, "over_15": 0.80, "over_25": 0.54, "over_35": 0.29}),
        Prediction(event_id=ev.id, model_run_id=run.id, market="home_goals", prediction_json={"expected": 1.80, "over_05": 0.84, "over_15": 0.55, "over_25": 0.26}),
        Prediction(event_id=ev.id, model_run_id=run.id, market="away_goals", prediction_json={"expected": 0.95, "over_05": 0.60, "over_15": 0.24, "over_25": 0.07}),
    ])
    pre_ts = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    odds_rows = [
        ("odds_1x2_home", 2.05), ("odds_1x2_draw", 3.55), ("odds_1x2_away", 3.70),
        ("odds_btts_yes", 1.92), ("odds_btts_no", 1.92),
        ("odds_total_over_15", 1.38), ("odds_total_under_15", 3.10),
        ("odds_total_over_25", 2.02), ("odds_total_under_25", 1.84),
        ("odds_total_over_35", 3.60), ("odds_total_under_35", 1.30),
    ]
    for k, v in odds_rows:
        session.add(EventStat(event_id=ev.id, side="match", category="odds", metric_name=k, metric_value=v, source="oddspapi_pinnacle", recorded_at_utc=pre_ts))
    session.commit()

    out_html = tmp_path / "dash_sgp.html"
    _, data = render_dashboard_html(session, output_path=out_html, days_ahead=3, today=today)
    html = out_html.read_text(encoding="utf-8")

    sgp_pick = data["matches"][0]["best_sgp_pick"]
    assert sgp_pick is not None
    assert 0.54 <= sgp_pick["joint_prob"] <= 0.78
    assert sgp_pick["edge"] >= 0.05
    assert sgp_pick["fair_ev"] >= 0.09
    # Integrada como pick sugerido dentro de active_picks_by_league y en el detalle del partido (no sección aparte)
    sgp_in_picks = [p for p in data["active_picks"] if p.get("is_sgp")]
    assert len(sgp_in_picks) == 1
    assert sgp_in_picks[0]["tier"] == "sgp"
    assert "PICK COMBINADO" in html
    assert "⚡ Combinada Partido" in html
    assert 'data-rtier="sgp"' in html
    assert "open-sgp-combo-btn" in html
    assert 'id="suggested-parlays-more-btn"' in html
    assert 'id="suggested-parlays-mode"' not in html
    assert "window.__loadSingleMatchSgp" in html


def test_team_crests_paper_combos_in_performance_and_monthly_balances(tmp_path: Path):
    """Verifica escudos ESPN seguros, combinadas incluidas en rendimiento general y balances totalizados/mensuales."""
    import pytest
    from src.core.dashboard.generator import render_dashboard_html
    from src.core.db.models import Event, League, ModelRun, PaperCombo, PaperPick, Participant, Prediction, Sport
    from src.core.evals.picks import (
        generate_and_seal_paper_combos,
        settle_paper_picks,
        summarize_paper_trading,
    )

    session = _make_memory_session()
    sp = Sport(code="football", name="Football")
    session.add(sp)
    session.flush()
    lg = League(sport_id=sp.id, code="ENG-Premier League", name="Premier League", country="England")
    session.add(lg)
    session.flush()

    ars = Participant(
        sport_id=sp.id,
        canonical_name="Arsenal",
        metadata_json={"logo_url": "https://a.espncdn.com/i/teamlogos/soccer/500/359.png"},
    )
    che = Participant(
        sport_id=sp.id,
        canonical_name="Chelsea",
        metadata_json={"logo_url": "https://evil.example.com/fake.png"},  # debe rechazarse por seguridad
    )
    liv = Participant(
        sport_id=sp.id,
        canonical_name="Liverpool",
        metadata_json={"logo_url": "https://a.espncdn.com/i/teamlogos/soccer/500/364.png"},
    )
    eve = Participant(sport_id=sp.id, canonical_name="Everton")
    session.add_all([ars, che, liv, eve])
    session.flush()

    run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v1")
    session.add(run)
    session.flush()

    # 2 eventos finalizados en Noviembre 2026 + 1 evento futuro en Diciembre 2026
    ev_nov1 = Event(
        sport_id=sp.id, league_id=lg.id, season="2026-27",
        event_date=date(2026, 11, 20), event_datetime_utc=datetime(2026, 11, 20, 19, 0, tzinfo=timezone.utc),
        home_id=ars.id, away_id=che.id, status="finished", home_score=2, away_score=1,
    )
    ev_nov2 = Event(
        sport_id=sp.id, league_id=lg.id, season="2026-27",
        event_date=date(2026, 11, 20), event_datetime_utc=datetime(2026, 11, 20, 20, 0, tzinfo=timezone.utc),
        home_id=liv.id, away_id=eve.id, status="finished", home_score=1, away_score=1,
    )
    ev_dec = Event(
        sport_id=sp.id, league_id=lg.id, season="2026-27",
        event_date=date(2026, 12, 5), event_datetime_utc=datetime(2026, 12, 5, 19, 0, tzinfo=timezone.utc),
        home_id=ars.id, away_id=liv.id, status="scheduled",
    )
    session.add_all([ev_nov1, ev_nov2, ev_dec])
    session.flush()

    # Picks simples de Noviembre (creados pre-partido) y uno ya liquidado en Diciembre
    nov_ts = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    dec_ts = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    p_nov1 = PaperPick(
        event_id=ev_nov1.id, model_run_id=run.id, market="1x2", selection="home",
        selection_label="Gana Arsenal", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
        model_prob=0.68, market_odds=1.80, market_fair_prob=0.55, edge=0.13, ev=0.224,
        stake_kelly=4.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending", created_at_utc=nov_ts,
    )
    p_nov2 = PaperPick(
        event_id=ev_nov2.id, model_run_id=run.id, market="dnb", selection="home",
        selection_label="Liverpool (DNB)", odds_key="odds_dnb_home", odds_source="oddspapi_pinnacle",
        model_prob=0.66, market_odds=1.65, market_fair_prob=0.58, edge=0.08, ev=0.089,
        stake_kelly=3.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending", created_at_utc=nov_ts,
    )
    # Evento finalizado en Diciembre para probar 2 meses distintos con PnL
    ev_dec_fin = Event(
        sport_id=sp.id, league_id=lg.id, season="2026-27",
        event_date=date(2026, 12, 4), event_datetime_utc=datetime(2026, 12, 4, 19, 0, tzinfo=timezone.utc),
        home_id=che.id, away_id=eve.id, status="finished", home_score=0, away_score=2,
    )
    session.add(ev_dec_fin)
    session.flush()
    p_dec_lost = PaperPick(
        event_id=ev_dec_fin.id, model_run_id=run.id, market="1x2", selection="home",
        selection_label="Gana Chelsea", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
        model_prob=0.62, market_odds=1.75, market_fair_prob=0.54, edge=0.08, ev=0.085,
        stake_kelly=2.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending", created_at_utc=dec_ts,
    )
    session.add_all([p_nov1, p_nov2, p_dec_lost])
    session.add(Prediction(event_id=ev_dec.id, model_run_id=run.id, market="1x2", prediction_json={"home": 0.52, "draw": 0.25, "away": 0.23}))
    session.flush()

    # Sellar combinada doble pre-partido sobre ev_nov1 (gana 2-1 @1.80) + ev_nov2 (DNB empata 1-1 => void a @1.00)
    cb_nov = PaperCombo(
        sport_id=sp.id,
        model_run_id=run.id,
        combo_type="parlay_2",
        combo_key=f"parlay_2:{ev_nov1.id}:1x2:home|{ev_nov2.id}:dnb:home",
        event_date=date(2026, 11, 20),
        earliest_kickoff_utc=datetime(2026, 11, 20, 19, 0, tzinfo=timezone.utc),
        profile="Doble Segura",
        label="Arsenal vs Chelsea (Gana Arsenal) + Liverpool vs Everton (Liverpool (DNB))",
        legs_json=[
            {"event_id": ev_nov1.id, "league_name": "Premier League", "match": "Arsenal vs Chelsea", "market": "1x2", "selection": "home", "selection_label": "Gana Arsenal", "model_prob": 0.68, "market_odds": 1.80},
            {"event_id": ev_nov2.id, "league_name": "Premier League", "match": "Liverpool vs Everton", "market": "dnb", "selection": "home", "selection_label": "Liverpool (DNB)", "model_prob": 0.66, "market_odds": 1.65},
        ],
        joint_prob=0.4488,
        combined_odds=2.97,
        fair_odds=2.23,
        ev=0.3329,
        edge=0.112,
        stake_kelly=2.0,
        stake_flat=1.0,
        bankroll_at_pick=100.0,
        status="pending",
        created_at_utc=nov_ts,
    )
    session.add(cb_nov)
    session.commit()

    # Liquidar simples y combinadas:
    # - p_nov1 gana: +4 * 0.80 = +3.20 u
    # - p_nov2 DNB empate: void = 0.00 u
    # - cb_nov: leg1 gana (@1.80), leg2 DNB void (@1.00) => gana con cuota efectiva 1.80 => +2 * 0.80 = +1.60 u
    # - p_dec_lost pierde: -2.00 u
    settle_res = settle_paper_picks(session, sport_code="football")
    assert settle_res["settled"] == 3
    assert settle_res["combos_settled"] == 1
    assert settle_res["combos_won"] == 1

    summary = summarize_paper_trading(session, sport_code="football")
    # Global incluye la combinada: +3.20 + 0.00 + 1.60 - 2.00 = +2.80 u
    assert summary["pnl_kelly"] == pytest.approx(2.80, abs=1e-2)
    assert summary["by_tier"]["combinada"]["won"] == 1
    assert summary["by_tier"]["combinada"]["pnl_kelly"] == pytest.approx(1.60, abs=1e-2)

    # Periodos mensuales separados y totalizado
    month_keys = [m["key"] for m in summary["available_months"]]
    assert month_keys == ["2026-12", "2026-11"]
    assert summary["by_period"]["2026-11"]["pnl_kelly"] == pytest.approx(4.80, abs=1e-2)
    assert summary["by_period"]["2026-12"]["pnl_kelly"] == pytest.approx(-2.00, abs=1e-2)
    assert summary["by_period"]["all"]["pnl_kelly"] == pytest.approx(2.80, abs=1e-2)

    # Dashboard HTML: escudos ESPN válidos, rechazo de URL externa no ESPN, selector mensual/totalizado y combinadas
    out_html = tmp_path / "dash_crests_perf.html"
    _, data = render_dashboard_html(session, output_path=out_html, days_ahead=3, today=date(2026, 12, 5))
    html = out_html.read_text(encoding="utf-8")

    assert "https://a.espncdn.com/i/teamlogos/soccer/500/359.png" in html
    assert "https://a.espncdn.com/i/teamlogos/soccer/500/364.png" in html
    assert "evil.example.com" not in html
    # Iconos oficiales de liga (Light/Dark) desde sports_config.yaml propagados a todo el dashboard
    assert data["league_logos"]["Premier League"]["logo"].startswith("https://a.espncdn.com/i/leaguelogos/soccer/500/")
    assert data["league_logos"]["Premier League"]["logo_dark"].startswith("https://a.espncdn.com/i/leaguelogos/soccer/500-dark/")
    assert "league-logo-img" in html
    assert "https://a.espncdn.com/i/leaguelogos/soccer/500/23.png" in html
    assert "https://a.espncdn.com/i/leaguelogos/soccer/500-dark/23.png" in html
    assert "LEAGUE_LOGOS" in html
    assert 'id="perf-period-bar"' in html
    assert 'data-perf-period="all"' in html
    assert 'data-perf-period="2026-11"' in html
    assert 'data-perf-period="2026-12"' in html
    assert "PERF_PERIODS" in html
    assert "Combinadas (Dobles 2 Partidos)" in html

    # También comprobar que generate_and_seal_paper_combos es idempotente sin duplicar claves existentes
    res_dup = generate_and_seal_paper_combos(session, sport_code="football", days_ahead=3, today=date(2026, 12, 5))
    assert res_dup["combos_created"] == 0

    # Verificar campos y componentes del Quant Performance Studio (Alternativa 3)
    assert len(summary["daily_series"]) >= 2
    assert len(summary["calibration_bins"]) >= 1
    assert summary["heatmap_matrix"]["rows"]
    assert "pnl_ex_top3_kelly" in summary
    assert "profit_factor_kelly" in summary
    assert summary["current_streak"]["count"] >= 1
    assert summary["sample_tier"] in ("initial", "validating", "solid")
    for token in (
        'id="qs-chart-mode"',
        'id="qs-cal-grid"',
        'id="qs-calplot-stage"',
        'id="qs-matrix-host"',
        'id="qs-hist-filters"',
        'data-perf-tab="quant"',
        'class="qs-tip',
    ):
        assert token in html
    assert 'data-perf-tab="calibration"' not in html
    assert "Sin Top 3" not in html
    assert "Stake Fijo" not in html
    assert "Salud del Modelo" not in html
    assert "Caída Máx." not in html


def test_motor_v2_bayesian_shrinkage_b_floor_event_cap_and_recalibrate_zero_leakage(tmp_path: Path):
    """Verifica todas las invariantes del Motor v2: encogimiento bayesiano, b_floor, pasos 0.5u,
    tope correlacionado por partido (<=6u y dinámico por bankroll), narrativa 0.5u y recalibración pre-kickoff."""
    import pytest
    from src.core.db.models import Base, Event, EventStat, League, ModelRun, PaperCombo, PaperPick, Participant, Prediction, Sport
    from src.core.evals.pick_narrative import build_deterministic_pick_analysis, build_pick_factsheet
    from src.core.evals.picks import (
        apply_event_stake_cap,
        apply_integer_context_stake,
        build_suggested_parlays,
        compute_effective_event_stake_cap,
        compute_kelly_stake,
        compute_posterior_ev,
        evaluate_pick_eligibility,
        format_stake_units,
        generate_and_seal_paper_picks,
        recalibrate_pending_picks_v2,
    )

    # 1. Identidad bayesiana y rechazo de picks marginales absorbidos por el vig (Optimizer's Curse)
    ok_weak, reason_weak, ev_weak, _ = evaluate_pick_eligibility(
        0.54, 1.92, 0.50,
        bayesian_model_weight=0.55, min_ev_post=0.005,
    )
    assert ev_weak is not None and ev_weak > 0.03
    assert ok_weak is False and reason_weak == "posterior_ev_below_threshold"

    ok_strong, reason_strong, _, _ = evaluate_pick_eligibility(
        0.62, 1.92, 0.50,
        bayesian_model_weight=0.55, min_ev_post=0.005,
    )
    assert ok_strong is True and reason_strong is None
    assert compute_posterior_ev(0.62, 1.92, 0.50, model_weight=0.55) == pytest.approx(0.08672, abs=1e-4)

    # 2. Piso odds_b_floor=0.65 frena explosión en cuotas cortas y pasos 0.5u funcionan sin redondeo bancario
    s_no_floor = compute_kelly_stake(
        0.81, 1.35, 100.0,
        kelly_fraction=0.35, max_stake_pct=0.04, min_stake_units=0.5,
        stake_step=0.5, market_fair_prob=0.71, bayesian_model_weight=0.55,
    )
    s_with_floor = compute_kelly_stake(
        0.81, 1.35, 100.0,
        kelly_fraction=0.35, max_stake_pct=0.04, min_stake_units=0.5,
        stake_step=0.5, odds_b_floor=0.65, market_fair_prob=0.71, bayesian_model_weight=0.55,
    )
    assert s_with_floor < s_no_floor and s_with_floor <= 4.0
    assert format_stake_units(0.5) == "0.5"
    assert format_stake_units(1.5) == "1.5"
    assert format_stake_units(2.0) == "2"
    assert apply_integer_context_stake(2.5, 0.75, min_stake_units=0.5, stake_step=0.5) == 2.0

    # 3. Presupuesto correlacionado dinámico por bankroll y prorrateo estricto
    assert compute_effective_event_stake_cap(138.0, max_event_stake_units=6.0, max_event_stake_pct=0.06) == 6.0
    assert compute_effective_event_stake_cap(50.0, max_event_stake_units=6.0, max_event_stake_pct=0.06) == 3.0
    capped = apply_event_stake_cap([("a", 4.0), ("b", 3.5), ("c", 2.5)], cap_units=6.0, stake_step=0.5, min_stake_units=0.5)
    assert sum(capped.values()) <= 6.0 + 1e-6
    assert capped["a"] >= capped["b"] >= capped["c"] >= 0.5

    # 4. Narrativa preserva Stake 0.5 u (sin desaparecer por round(0.5) == 0)
    db_file = tmp_path / "motor_v2.db"
    engine = create_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    now_utc = datetime.now(timezone.utc)
    ko_future = now_utc + timedelta(hours=8)
    ko_started = now_utc - timedelta(hours=1)

    with Session() as s:
        sp = Sport(code="football", name="Football")
        lg = League(sport=sp, code="ENG-Premier League", name="Premier League", country="England")
        t1 = Participant(sport=sp, canonical_name="Arsenal")
        t2 = Participant(sport=sp, canonical_name="Brighton")
        t3 = Participant(sport=sp, canonical_name="Liverpool")
        t4 = Participant(sport=sp, canonical_name="Everton")
        s.add_all([sp, lg, t1, t2, t3, t4])
        s.flush()
        run = ModelRun(sport_id=sp.id, run_type="production", model_name="ensemble_hybrid_prod", model_version="v2")
        ev_fut = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=ko_future.date(), event_datetime_utc=ko_future,
            home_id=t1.id, away_id=t2.id, status="scheduled",
        )
        ev_old = Event(
            sport_id=sp.id, league_id=lg.id, season="2026-27",
            event_date=ko_started.date(), event_datetime_utc=ko_started,
            home_id=t3.id, away_id=t4.id, status="scheduled",
        )
        s.add_all([run, ev_fut, ev_old])
        s.flush()

        empty_form = {"n": 0, "wins": 0, "draws": 0, "losses": 0, "gf": 0, "ga": 0, "clean_sheets": 0, "clean_sheet_streak": 0, "results": []}
        fs = build_pick_factsheet(
            league_code="ENG-Premier League", league_name="Premier League",
            home_name="Arsenal", away_name="Brighton",
            event_date_str=ko_future.date().isoformat(),
            market="total_goals", selection="under_25", selection_label="Total - 2.5 goles",
            model_prob=0.55, fair_odds=1.82, market_odds=2.05, ev=0.1275, edge=0.07,
            stake_kelly=0.5,
            home_form=empty_form, away_form=empty_form,
            home_venue_form=empty_form, away_venue_form=empty_form,
            score_matrix=None,
        )
        card = build_deterministic_pick_analysis(fs)
        assert fs["stake_kelly"] == 0.5
        assert "Stake: 0.5 u" in card["share_text"]
        assert "Stake 0.5 u" in card["veredicto_resumido"]

        # 5. Recalibración v2: respeta cero fuga (no toca partido ya iniciado ni liquidados) y acota futuro a <=3 picks & <=6.0u
        # Partido ya iniciado con 5u legacy: debe quedar 100% intacto
        pk_started = PaperPick(
            event_id=ev_old.id, model_run_id=run.id, market="1x2", selection="home",
            selection_label="Gana Liverpool", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
            model_prob=0.54, market_odds=1.92, market_fair_prob=0.50, edge=0.04, ev=0.0368,
            stake_kelly=5.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending", created_at_utc=ko_started - timedelta(hours=2),
        )
        # Partido futuro con 5 picks legacy (1 solapado, 1 marginal EV_post<0, suma = 19u!)
        legacy_future = [
            PaperPick(
                event_id=ev_fut.id, model_run_id=run.id, market="1x2", selection="home",
                selection_label="Gana Arsenal", odds_key="odds_1x2_home", odds_source="oddspapi_pinnacle",
                model_prob=0.68, market_odds=1.90, market_fair_prob=0.50, edge=0.18, ev=0.292,
                stake_kelly=5.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending", created_at_utc=now_utc - timedelta(hours=1),
            ),
            PaperPick(
                event_id=ev_fut.id, model_run_id=run.id, market="dnb", selection="home",
                selection_label="Arsenal (DNB)", odds_key="odds_dnb_home", odds_source="oddspapi_pinnacle",
                model_prob=0.80, market_odds=1.55, market_fair_prob=0.62, edge=0.18, ev=0.240,
                stake_kelly=5.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending", created_at_utc=now_utc - timedelta(hours=1),
            ),
            PaperPick(
                event_id=ev_fut.id, model_run_id=run.id, market="total_goals", selection="under_35",
                selection_label="Total - 3.5 goles", odds_key="odds_total_under_35", odds_source="oddspapi_pinnacle",
                model_prob=0.72, market_odds=1.80, market_fair_prob=0.53, edge=0.19, ev=0.296,
                stake_kelly=5.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending", created_at_utc=now_utc - timedelta(hours=1),
            ),
            PaperPick(
                event_id=ev_fut.id, model_run_id=run.id, market="btts", selection="no",
                selection_label="Ambos anotan: No", odds_key="odds_btts_no", odds_source="oddspapi_pinnacle",
                model_prob=0.62, market_odds=2.10, market_fair_prob=0.45, edge=0.17, ev=0.302,
                stake_kelly=3.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending", created_at_utc=now_utc - timedelta(hours=1),
            ),
            PaperPick(
                event_id=ev_fut.id, model_run_id=run.id, market="away_goals", selection="over_05",
                selection_label="Brighton + 0.5 goles", odds_key="odds_away_over_05", odds_source="oddspapi_pinnacle",
                model_prob=0.54, market_odds=1.92, market_fair_prob=0.50, edge=0.04, ev=0.0368,
                stake_kelly=1.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending", created_at_utc=now_utc - timedelta(hours=1),
            ),
        ]
        s.add(pk_started)
        s.add_all(legacy_future)
        s.commit()

        rec = recalibrate_pending_picks_v2(s, sport_code="football", now_utc=now_utc)
        assert rec["skipped_started_picks"] == 1
        assert rec["picks_removed"] >= 2
        assert rec["stake_after"] <= 6.0 + 1e-6

        # Partido iniciado intacto
        still_started = s.scalars(select(PaperPick).where(PaperPick.event_id == ev_old.id)).all()
        assert len(still_started) == 1 and still_started[0].stake_kelly == 5.0

        # Partido futuro limpio (<=3 picks, <=6.0u, sin solape 1x2/dnb)
        fut_after = s.scalars(select(PaperPick).where(PaperPick.event_id == ev_fut.id)).all()
        assert 1 <= len(fut_after) <= 3
        assert sum(p.stake_kelly for p in fut_after) <= 6.0 + 1e-6
        assert all(p.stake_kelly <= 4.0 for p in fut_after)
        assert sum(1 for p in fut_after if p.market in ("1x2", "dnb")) <= 1

        # 6. Combinadas bayesianas respetan tope <= 2.0u
        parlays = build_suggested_parlays(
            [
                {
                    "event_id": 101, "status": "pending", "market": "total_goals", "selection": "under_35",
                    "selection_label": "Total - 3.5", "model_prob": 0.72, "market_fair_prob": 0.56,
                    "market_odds": 1.72, "ev": 0.238, "stake_kelly": 3.0, "context_multiplier": 1.0,
                },
                {
                    "event_id": 102, "status": "pending", "market": "1x2", "selection": "home",
                    "selection_label": "Gana Local", "model_prob": 0.68, "market_fair_prob": 0.53,
                    "market_odds": 1.82, "ev": 0.238, "stake_kelly": 3.0, "context_multiplier": 1.0,
                },
            ],
            kelly_fraction=0.35,
        )
        assert len(parlays) == 1
        assert 0.5 <= parlays[0]["stake_units"] <= 2.0
        assert parlays[0]["ev_post"] < parlays[0]["ev"]











