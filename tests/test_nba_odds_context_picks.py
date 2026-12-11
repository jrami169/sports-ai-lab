"""Pruebas unitarias y de integración para Hito 2.4 (Cuotas $0, Contexto, Picks y Auditoría NBA)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine, event as sa_event, select
from sqlalchemy.orm import sessionmaker

from src.core.db.models import (
    Base,
    ContextSignal,
    EvalMetric,
    Event,
    EventStat,
    League,
    ModelRun,
    PaperPick,
    Participant,
    Prediction,
    Sport,
)
from src.core.evals.audit import audit_sealed_production_predictions
from src.core.evals.picks import (
    generate_and_seal_paper_picks,
    picks_overlap,
    refresh_closing_odds_for_pending_picks,
    settle_outcome_nba,
    settle_paper_picks,
    summarize_paper_trading,
)
from src.core.evals.points_dist import BivariatePointsDist
from src.core.rag.store import LocalRagStore
from src.sports.nba.context import (
    _load_upcoming_nba_events,
    detect_mentioned_nba_teams,
    enrich_upcoming_nba_context,
    parse_espn_nba_injuries_payload,
)
from src.sports.nba.odds import (
    _load_scheduled_nba_events,
    build_nba_market_catalog_index,
    parse_espn_nba_pickcenter,
    parse_oddspapi_nba_fixture_markets,
)


def _make_memory_session():
    engine = create_engine("sqlite:///:memory:", future=True)

    @sa_event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _rec):
        dbapi_conn.execute("PRAGMA foreign_keys=ON;")

    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    return SessionLocal()


def test_nba_odds_parsers_oddspapi_and_espn_pickcenter():
    raw_catalog = [
        {
            "marketId": 111,
            "period": "result",
            "marketName": "Winner (incl. overtime)",
            "handicap": 0.0,
            "outcomes": [{"outcomeId": 111, "outcomeName": "1"}, {"outcomeId": 112, "outcomeName": "2"}],
        },
        {
            "marketId": 11430,
            "period": "result",
            "marketName": "Handicap (incl. overtime)",
            "handicap": -6.5,
            "outcomes": [{"outcomeId": 11430, "outcomeName": "1"}, {"outcomeId": 11431, "outcomeName": "2"}],
        },
        {
            "marketId": 11436,
            "period": "result",
            "marketName": "Handicap (incl. overtime)",
            "handicap": -5.5,
            "outcomes": [{"outcomeId": 11436, "outcomeName": "1"}, {"outcomeId": 11437, "outcomeName": "2"}],
        },
        {
            "marketId": 11244,
            "period": "result",
            "marketName": "Over Under (incl. overtime)",
            "handicap": 219.5,
            "outcomes": [{"outcomeId": 11244, "outcomeName": "Over"}, {"outcomeId": 11245, "outcomeName": "Under"}],
        },
        {
            "marketId": 111462,
            "period": "result",
            "marketName": "Over Under Team 1 (incl. overtime)",
            "handicap": 112.5,
            "outcomes": [{"outcomeId": 111462, "outcomeName": "Over"}, {"outcomeId": 111463, "outcomeName": "Under"}],
        },
        {
            "marketId": 111634,
            "period": "result",
            "marketName": "Over Under Team 2 (incl. overtime)",
            "handicap": 107.5,
            "outcomes": [{"outcomeId": 111634, "outcomeName": "Over"}, {"outcomeId": 111635, "outcomeName": "Under"}],
        },
    ]
    cat = build_nba_market_catalog_index(raw_catalog)
    assert len(cat) == 6

    ev_meta = {"event_id": 101, "home_id": 1, "away_id": 2}
    # -5.5 es más balanceada (1.92 vs 1.91) que -6.5 (2.15 vs 1.75) -> debe elegir -5.5
    markets_dict = {
        "111": {
            "outcomes": {
                "111": {"players": {"0": {"price": 1.45, "active": True}}},
                "112": {"players": {"0": {"price": 2.90, "active": True}}},
            }
        },
        "11430": {
            "outcomes": {
                "11430": {"players": {"0": {"price": 2.15, "active": True}}},
                "11431": {"players": {"0": {"price": 1.75, "active": True}}},
            }
        },
        "11436": {
            "outcomes": {
                "11436": {"players": {"0": {"price": 1.92, "active": True}}},
                "11437": {"players": {"0": {"price": 1.91, "active": True}}},
            }
        },
        "11244": {
            "outcomes": {
                "11244": {"players": {"0": {"price": 1.94, "active": True}}},
                "11245": {"players": {"0": {"price": 1.90, "active": True}}},
            }
        },
        "111462": {
            "outcomes": {
                "111462": {"players": {"0": {"price": 1.89, "active": True}}},
                "111463": {"players": {"0": {"price": 1.95, "active": True}}},
            }
        },
        "111634": {
            "outcomes": {
                "111634": {"players": {"0": {"price": 1.91, "active": True}}},
                "111635": {"players": {"0": {"price": 1.91, "active": True}}},
            }
        },
    }
    rows = parse_oddspapi_nba_fixture_markets(ev_meta, markets_dict, cat, "oddspapi_pinnacle")
    by_m = {r["metric_name"]: r["metric_value"] for r in rows}
    assert by_m["odds_winner_home"] == 1.45
    assert by_m["odds_spread_line"] == -5.5
    assert by_m["odds_spread_home"] == 1.92
    assert by_m["odds_total_line"] == 219.5
    assert by_m["odds_home_pts_line"] == 112.5
    assert by_m["odds_away_pts_line"] == 107.5

    # ESPN Pickcenter DraftKings
    pc = {
        "spread": -9.5,
        "overUnder": 224.5,
        "overOdds": -110,
        "underOdds": -110,
        "homeTeamOdds": {"moneyLine": -400, "spreadOdds": -112},
        "awayTeamOdds": {"moneyLine": 310, "spreadOdds": -108},
    }
    espn_rows = parse_espn_nba_pickcenter(ev_meta, pc)
    espn_m = {r["metric_name"]: r["metric_value"] for r in espn_rows}
    assert espn_m["odds_winner_home"] == 1.25
    assert espn_m["odds_winner_away"] == 4.10
    assert espn_m["odds_spread_line"] == -9.5
    assert espn_m["odds_total_line"] == 224.5


def test_nba_context_injuries_and_team_detection():
    # Palabras genéricas en inglés NO deben disparar falsos positivos
    assert detect_mentioned_nba_teams("The summer heat and jazz festival brought magic to the nets.") == []
    found = detect_mentioned_nba_teams("Miami Heat host the Lakers while Sixers rest starters.")
    assert set(found) == {"Miami Heat", "Los Angeles Lakers", "Philadelphia 76ers"}

    payload = {
        "injuries": [
            {
                "displayName": "Boston Celtics",
                "injuries": [
                    {
                        "status": "Out",
                        "shortComment": "Tatum (ankle) ruled out tonight.",
                        "longComment": "Will miss Friday's game.",
                        "date": "2026-12-06T12:00Z",
                        "athlete": {"displayName": "Jayson Tatum"},
                        "details": {"type": "Ankle"},
                    },
                    {
                        "status": "Probable",
                        "shortComment": "Expected to play.",
                        "longComment": "",
                        "date": "2026-12-06T12:00Z",
                        "athlete": {"displayName": "Derrick White"},
                        "details": {"type": "Rest"},
                    },
                ],
            }
        ]
    }
    by_team, docs = parse_espn_nba_injuries_payload(payload, ttl_hours=24)
    assert "Boston Celtics" in by_team
    assert len(by_team["Boston Celtics"]) == 1  # Probable filtrado
    assert by_team["Boston Celtics"][0].player_name == "Jayson Tatum"
    assert by_team["Boston Celtics"][0].status_norm == "out"
    assert len(docs) == 1
    assert docs[0].sport_code == "nba"
    assert docs[0].metadata.get("structured") is True


def test_nba_picks_separate_bankroll_push_settlement_and_audit():
    # Reglas unitarias de liquidación NBA incluyendo push exacto -> void
    assert settle_outcome_nba("winner", "home", 118, 110) == "won"
    assert settle_outcome_nba("winner", "away", 118, 110) == "lost"
    assert settle_outcome_nba("spread", "home_-5.0", 115, 110) == "void"
    assert settle_outcome_nba("spread", "away_+5.0", 115, 110) == "void"
    assert settle_outcome_nba("spread", "home_-5.5", 116, 110) == "won"
    assert settle_outcome_nba("spread", "home_-5.5", 115, 110) == "lost"
    assert settle_outcome_nba("total_points", "over_225.0", 115, 110) == "void"
    assert settle_outcome_nba("total_points", "over_224.5", 115, 110) == "won"
    assert settle_outcome_nba("home_points", "under_114.5", 114, 110) == "won"
    assert settle_outcome_nba("away_points", "over_110.0", 115, 110) == "void"

    # Anti-sobreposición: winner y spread pertenecen a la misma familia nba_match_result
    assert picks_overlap("winner", "home", "spread", "home_-5.5") is True
    assert picks_overlap("spread", "home_-5.5", "total_points", "over_224.5") is False

    session = _make_memory_session()
    now_utc = datetime.now(timezone.utc)

    # Crear ambos deportes para probar bankroll estrictamente independiente
    sp_fb = Sport(code="football", name="Football")
    sp_nba = Sport(code="nba", name="Basketball")
    session.add_all([sp_fb, sp_nba])
    session.flush()

    lg_fb = League(sport_id=sp_fb.id, code="ENG-PL", name="Premier League", country="ENG")
    lg_nba = League(sport_id=sp_nba.id, code="USA-NBA", name="NBA", country="USA")
    session.add_all([lg_fb, lg_nba])
    session.flush()

    fb_h = Participant(sport_id=sp_fb.id, canonical_name="Arsenal")
    fb_a = Participant(sport_id=sp_fb.id, canonical_name="Chelsea")
    nba_h = Participant(sport_id=sp_nba.id, canonical_name="Boston Celtics")
    nba_a = Participant(sport_id=sp_nba.id, canonical_name="Miami Heat")
    session.add_all([fb_h, fb_a, nba_h, nba_a])
    session.flush()

    run_fb = ModelRun(sport_id=sp_fb.id, model_name="ensemble_hybrid_prod", model_version="v1", run_type="production")
    run_nba = ModelRun(sport_id=sp_nba.id, model_name="ensemble_nba_prod", model_version="v2", run_type="production")
    session.add_all([run_fb, run_nba])
    session.flush()

    # Evento de fútbol liquidado con +25 u de ganancia -> bankroll Fútbol = 125 u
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
            model_prob=0.65,
            market_odds=2.0,
            market_fair_prob=0.50,
            odds_source="oddspapi_pinnacle",
            ev=0.30,
            edge=0.15,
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

    # Evento NBA futuro (en 2 horas) con distribución fuertemente a favor de Boston y Over
    ko_nba = now_utc + timedelta(hours=2)
    ev_nba = Event(
        sport_id=sp_nba.id,
        league_id=lg_nba.id,
        season="2026-27",
        event_date=ko_nba.date(),
        event_datetime_utc=ko_nba,
        home_id=nba_h.id,
        away_id=nba_a.id,
        status="scheduled",
    )
    session.add(ev_nba)
    session.flush()

    dist = BivariatePointsDist(
        mu_home=116.5,
        mu_away=108.5,
        sigma_home=11.8,
        sigma_away=11.8,
        rho=0.25,
        p_home_win_override=0.71,
    )
    seal_ts = now_utc - timedelta(minutes=10)
    session.add_all(
        [
            Prediction(
                event_id=ev_nba.id,
                model_run_id=run_nba.id,
                market="winner",
                prediction_json={"home": 0.71, "away": 0.29},
                created_at_utc=seal_ts,
            ),
            Prediction(
                event_id=ev_nba.id,
                model_run_id=run_nba.id,
                market="points_dist",
                prediction_json=dist.to_dict(),
                created_at_utc=seal_ts,
            ),
        ]
    )

    # Cuotas con valor calibrado (Edge ~8-9 pp, dentro del techo NBA <= 11 pp) en Spread (-5.0 entero!) y Total (221.5)
    odds_items = [
        ("odds_winner_home", 1.56, "home", nba_h.id),
        ("odds_winner_away", 2.60, "away", nba_a.id),
        ("odds_spread_line", -5.0, "match", None),
        ("odds_spread_home", 1.98, "home", nba_h.id),
        ("odds_spread_away", 1.94, "away", nba_a.id),
        ("odds_total_line", 221.5, "match", None),
        ("odds_total_over", 1.98, "match", None),
        ("odds_total_under", 1.94, "match", None),
    ]
    for mn, mv, sd, pid in odds_items:
        session.add(
            EventStat(
                event_id=ev_nba.id,
                participant_id=pid,
                side=sd,
                category="odds",
                metric_name=mn,
                metric_value=mv,
                source="oddspapi_pinnacle",
                recorded_at_utc=seal_ts,
            )
        )

    # Señal de lesión MEDIUM en Boston para verificar modulación contextual (-10% sin veto HIGH)
    session.add(
        ContextSignal(
            event_id=ev_nba.id,
            participant_id=nba_h.id,
            signal_type="injury",
            impact_level="medium",
            summary="Parte médico NBA ESPN (Boston Celtics): 1 titular Out",
            extracted_at_utc=seal_ts,
            expires_at_utc=now_utc + timedelta(hours=24),
            raw_json={"extraction_tier": "A_deterministic", "source": "espn_nba_injuries", "side": "home"},
        )
    )
    session.commit()

    # Generar picks NBA: bankroll debe ser 100.0 (NO 125.0 de Fútbol!)
    gen_res = generate_and_seal_paper_picks(session, sport_code="nba", days_ahead=3)
    assert gen_res["picks_created"] == 2
    assert gen_res["combos_created"] == 0  # Combinadas NBA pausadas (seal_combos_enabled=false)

    nba_picks = session.scalars(select(PaperPick).where(PaperPick.event_id == ev_nba.id)).all()
    markets_picked = {p.market for p in nba_picks}
    # No debe incluir simultáneamente winner y spread (misma familia)
    assert not ({"winner", "spread"}.issubset(markets_picked))
    assert "total_points" in markets_picked
    for p in nba_picks:
        assert p.bankroll_at_pick == 100.0
        assert p.context_multiplier < 1.0  # Modulado por lesión MEDIUM en home
        assert p.stake_kelly <= 2.5  # Tope individual NBA 2.5 u
    assert sum(p.stake_kelly for p in nba_picks) <= 3.5  # Tope correlacionado NBA 3.5 u

    # Verificar actualización de closing odds respetando línea
    clv_res = refresh_closing_odds_for_pending_picks(session, sport_code="nba", window_minutes=180)
    assert clv_res["picks_checked"] == len(nba_picks)

    # Finalizar el partido con 115-110 (total=225 -> Over 220.5 WON; si se eligió spread -5.0 -> VOID!)
    ev_nba.status = "finished"
    ev_nba.home_score = 115
    ev_nba.away_score = 110
    session.commit()

    settle_res = settle_paper_picks(session, sport_code="nba")
    assert settle_res["settled"] == len(nba_picks)
    assert settle_res["rejected_leakage"] == 0

    tot_pick = next(p for p in nba_picks if p.market == "total_points")
    assert tot_pick.status == "won"
    assert tot_pick.pnl_kelly > 0

    sp_pick = next((p for p in nba_picks if p.market == "spread"), None)
    if sp_pick is not None and sp_pick.selection == "home_-5.0":
        assert sp_pick.status == "void"
        assert sp_pick.pnl_kelly == 0.0

    # Verificar que los resúmenes de paper trading son 100% independientes entre deportes
    sum_fb = summarize_paper_trading(session, sport_code="football")
    sum_nba = summarize_paper_trading(session, sport_code="nba")
    assert sum_fb["bankroll_kelly"] == 125.0
    assert sum_nba["bankroll_kelly"] != 125.0
    assert sum_nba["settled_picks"] == len(nba_picks)

    # Auditoría de predicciones selladas de NBA escribe métricas propias en eval_metrics
    aud_res = audit_sealed_production_predictions(session, sport_code="nba")
    assert aud_res["runs_audited"] == 1
    assert aud_res["settled_events"] == 1
    nba_eval_mkts = {
        m.market
        for m in session.scalars(select(EvalMetric).where(EvalMetric.model_run_id == run_nba.id)).all()
    }
    assert {"winner", "spread", "total_points", "home_points", "away_points", "team_points"}.issubset(
        nba_eval_mkts
    )


def test_nba_overnight_utc_timezone_window_and_rag_store_persistence(tmp_path):
    """Regresión P0-1 y P0-2: juegos nocturnos NBA (event_date=ayer UTC, tipoff futuro) y store.save()."""
    session = _make_memory_session()
    now_utc = datetime.now(timezone.utc)

    sp = Sport(code="nba", name="Basketball")
    session.add(sp)
    session.flush()
    lg = League(sport_id=sp.id, code="USA-NBA", name="NBA", country="USA")
    session.add(lg)
    session.flush()
    h = Participant(sport_id=sp.id, canonical_name="Los Angeles Lakers")
    a = Participant(sport_id=sp.id, canonical_name="Phoenix Suns")
    session.add_all([h, a])
    session.flush()
    run = ModelRun(sport_id=sp.id, model_name="ensemble_nba_prod", model_version="v2", run_type="production")
    session.add(run)
    session.flush()

    # Simular juego nocturno US/COT: event_date ayer UTC, pero event_datetime_utc en +2 horas
    ev_night = Event(
        sport_id=sp.id,
        league_id=lg.id,
        season="2026-27",
        event_date=(now_utc - timedelta(days=1)).date(),
        event_datetime_utc=now_utc + timedelta(hours=2),
        home_id=h.id,
        away_id=a.id,
        status="scheduled",
    )
    session.add(ev_night)
    session.flush()

    dist = BivariatePointsDist(mu_home=118.0, mu_away=111.0, sigma_home=12.0, sigma_away=11.8, rho=0.25)
    session.add(
        Prediction(
            event_id=ev_night.id,
            model_run_id=run.id,
            market="points_dist",
            prediction_json=dist.to_dict(),
            created_at_utc=now_utc - timedelta(minutes=10),
        )
    )
    for mn, mv, sd in (
        ("odds_winner_home", 1.62, "home"),
        ("odds_winner_away", 2.38, "away"),
    ):
        session.add(
            EventStat(
                event_id=ev_night.id,
                side=sd,
                category="odds",
                metric_name=mn,
                metric_value=mv,
                source="oddspapi_pinnacle",
            )
        )
    session.commit()

    # P0-1: Tanto odds, context como picks deben incluir el partido nocturno sin fuga
    assert len(_load_scheduled_nba_events(session, days_ahead=3)) == 1
    assert len(_load_upcoming_nba_events(session, days_ahead=3)) == 1
    pk_res = generate_and_seal_paper_picks(session, sport_code="nba", days_ahead=3)
    assert pk_res["picks_created"] >= 1

    # P0-2: Verificar que enrich_upcoming_nba_context llama store.save() en disco
    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.content = b"<rss><channel></channel></rss>"

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    class _FakeHttp:
        def get(self, url, **_kwargs):
            if "injuries" in url:
                return _FakeResp(
                    200,
                    {
                        "injuries": [
                            {
                                "displayName": "Los Angeles Lakers",
                                "injuries": [
                                    {
                                        "status": "Out",
                                        "shortComment": "Test player out",
                                        "athlete": {"displayName": "Test Star"},
                                        "details": {"type": "Knee"},
                                    }
                                ],
                            }
                        ]
                    },
                )
            return _FakeResp(200, {"articles": []})

    rag_dir = tmp_path / "rag"
    store = LocalRagStore(store_dir=rag_dir)
    ctx_res = enrich_upcoming_nba_context(
        session,
        days_ahead=3,
        use_llm=False,
        rag_store=store,
        _http_session=_FakeHttp(),
    )
    assert ctx_res["rag_index"]["added"] == 1
    reloaded = LocalRagStore(store_dir=rag_dir)
    assert reloaded.load() == 1


def test_nba_closing_odds_line_movement_projection_and_capture_finops_guard():
    """Verifica CLV NBA cuando Pinnacle mueve la línea en puntos + guarda FinOps en capture_closing_odds."""
    from pathlib import Path
    import yaml
    from scripts.capture_closing_odds import capture_sport_closing_odds
    from src.core.db.models import PaperPick
    from src.core.evals.picks import settle_paper_picks

    session = _make_memory_session()
    now_utc = datetime.now(timezone.utc)
    tipoff = now_utc + timedelta(minutes=90)

    sp_fb = Sport(code="football", name="Football")
    sp_nba = Sport(code="nba", name="Basketball")
    session.add_all([sp_fb, sp_nba])
    session.flush()
    lg_nba = League(sport_id=sp_nba.id, code="USA-NBA", name="NBA", country="USA")
    session.add(lg_nba)
    session.flush()
    h = Participant(sport_id=sp_nba.id, canonical_name="Minnesota Timberwolves")
    a = Participant(sport_id=sp_nba.id, canonical_name="LA Clippers")
    session.add_all([h, a])
    session.flush()

    ev = Event(
        sport_id=sp_nba.id,
        league_id=lg_nba.id,
        season="2026-27",
        event_date=tipoff.date(),
        event_datetime_utc=tipoff,
        home_id=h.id,
        away_id=a.id,
        status="scheduled",
    )
    run = ModelRun(
        sport_id=sp_nba.id,
        model_name="ensemble_nba_prod",
        model_version="v2",
        run_type="production",
        train_window_desc="expanding",
    )
    session.add_all([ev, run])
    session.flush()

    session.add(
        Prediction(
            event_id=ev.id,
            model_run_id=run.id,
            market="points_dist",
            prediction_json={
                "mu_home": 116.0,
                "mu_away": 107.0,
                "sigma_home": 12.1,
                "sigma_away": 11.8,
                "rho": 0.25,
            },
            created_at_utc=now_utc - timedelta(hours=4),
        )
    )

    # Pick sellado en apertura: MIN -5.5 @1.95 (fair 0.50) y Total Over 220.5 @1.95 (fair 0.50)
    pk_sp = PaperPick(
        event_id=ev.id,
        model_run_id=run.id,
        market="spread",
        selection="home_-5.5",
        selection_label="Minnesota Timberwolves -5.5",
        odds_key="odds_spread_home",
        odds_source="oddspapi_pinnacle",
        model_prob=0.58,
        market_odds=1.95,
        market_fair_prob=0.50,
        edge=0.08,
        ev=0.131,
        stake_kelly=3.0,
        stake_flat=1.0,
        bankroll_at_pick=100.0,
        closing_odds=1.95,
        closing_fair_prob=0.50,
        closing_odds_source="oddspapi_pinnacle",
        status="pending",
        created_at_utc=now_utc - timedelta(hours=3),
    )
    pk_tot = PaperPick(
        event_id=ev.id,
        model_run_id=run.id,
        market="total_points",
        selection="over_220.5",
        selection_label="Más de 220.5 pts",
        odds_key="odds_total_over",
        odds_source="oddspapi_pinnacle",
        model_prob=0.58,
        market_odds=1.95,
        market_fair_prob=0.50,
        edge=0.08,
        ev=0.131,
        stake_kelly=3.0,
        stake_flat=1.0,
        bankroll_at_pick=100.0,
        closing_odds=1.95,
        closing_fair_prob=0.50,
        closing_odds_source="oddspapi_pinnacle",
        status="pending",
        created_at_utc=now_utc - timedelta(hours=3),
    )
    session.add_all([pk_sp, pk_tot])

    # Cierre Pinnacle movido EN PUNTOS: spread a -7.5 (a favor de nuestro -5.5!) y total a 218.5 (en contra de Over 220.5!)
    rec_ts = now_utc - timedelta(minutes=10)
    for k, v in [
        ("odds_spread_line", -7.5),
        ("odds_spread_home", 1.94),
        ("odds_spread_away", 1.94),
        ("odds_total_line", 218.5),
        ("odds_total_over", 1.94),
        ("odds_total_under", 1.94),
    ]:
        session.add(
            EventStat(
                event_id=ev.id,
                side="match",
                category="odds",
                metric_name=k,
                metric_value=v,
                source="oddspapi_pinnacle",
                recorded_at_utc=rec_ts,
            )
        )
    session.commit()

    # 1. Guarda FinOps independiente: football no tiene picks -> 0 requests; nba sí tiene picks
    res_fb = capture_sport_closing_odds(
        session, sport_code="football", window_minutes=240, bookmakers=["pinnacle"], skip_oddspapi=True, skip_espn=True
    )
    assert res_fb["status"] == "skipped_no_imminent_picks"
    assert res_fb["oddspapi_requests"] == 0

    res_nba = capture_sport_closing_odds(
        session, sport_code="nba", window_minutes=240, bookmakers=["pinnacle"], skip_oddspapi=True, skip_espn=True
    )
    assert res_nba["status"] == "ok"
    assert res_nba["closing_updated"] == 2

    session.refresh(pk_sp)
    session.refresh(pk_tot)
    assert pk_sp.closing_odds_source == "oddspapi_pinnacle_line_adj"
    assert pk_tot.closing_odds_source == "oddspapi_pinnacle_line_adj"
    # Spread se movió 2 pts a favor (-5.5 -> -7.5): closing_fair_prob en -5.5 debe subir (> 0.54)
    assert pk_sp.closing_fair_prob is not None and pk_sp.closing_fair_prob > 0.54
    # Total se movió 2 pts en contra (220.5 -> 218.5): closing_fair_prob de Over 220.5 debe bajar (< 0.47)
    assert pk_tot.closing_fair_prob is not None and pk_tot.closing_fair_prob < 0.47

    # Liquidar y confirmar signo de CLV
    ev.status = "finished"
    ev.home_score = 115
    ev.away_score = 105
    session.commit()
    settle_paper_picks(session, sport_code="nba")
    session.refresh(pk_sp)
    session.refresh(pk_tot)
    assert pk_sp.clv_pct is not None and pk_sp.clv_pct > 0.03
    assert pk_tot.clv_pct is not None and pk_tot.clv_pct < -0.05

    # 2. Verificar workflow YAML incluye ventana nocturna NBA y --sport
    wf_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "closing_odds_clv.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    on_block = wf.get("on") or wf.get(True)
    crons = [item["cron"] for item in on_block["schedule"]]
    assert "30 23 * * *" in crons


def test_nba_block1_guardrails_overlap_injury_veto_edge_cap_and_window():
    """Verifica todos los guardarraíles NBA Bloque 1 sin alterar las reglas base de Fútbol."""
    from src.core.db.models import PaperCombo
    from src.core.evals.picks import (
        build_suggested_parlays,
        evaluate_pick_eligibility,
        get_staking_config,
        is_pick_blocked_by_context,
        recalibrate_pending_picks_v2,
    )

    # 1. Aislamiento estricto: Fútbol conserva sus parámetros base intactos; NBA aplica sport_overrides
    cfg_fb = get_staking_config("football")
    cfg_nba = get_staking_config("nba")
    assert cfg_fb["bayesian_model_weight"] == 0.55
    assert cfg_fb["max_edge"] is None
    assert cfg_fb["include_alt_lines"] is True
    assert cfg_fb["block_high_injury_sides"] is False
    assert cfg_fb["seal_combos_enabled"] is True
    assert cfg_fb["max_picks_per_event"] == 3

    assert cfg_nba["bayesian_model_weight"] == 0.35
    assert cfg_nba["max_edge"] == 0.11
    assert cfg_nba["include_alt_lines"] is False
    assert cfg_nba["block_high_injury_sides"] is True
    assert cfg_nba["seal_combos_enabled"] is False
    assert cfg_nba["max_picks_per_event"] == 2
    assert cfg_nba["max_hours_before_kickoff"] == 16.0

    # 2. Anti-sobreposición NBA: solo winner/spread + total_points son ortogonales
    assert picks_overlap("spread", "home_-4.5", "home_points", "over_114.5") is True
    assert picks_overlap("spread", "home_-4.5", "away_points", "under_108.5") is True
    assert picks_overlap("total_points", "over_224.5", "home_points", "over_114.5") is True
    assert picks_overlap("total_points", "over_224.5", "away_points", "over_109.5") is True
    assert picks_overlap("home_points", "over_114.5", "away_points", "over_109.5") is True
    assert picks_overlap("winner", "home", "home_points", "over_114.5") is True
    assert picks_overlap("spread", "home_-4.5", "total_points", "over_224.5") is False
    assert picks_overlap("winner", "home", "total_points", "under_224.5") is False

    # 3. Techo anti-anomalía max_edge=0.11
    ok_hi, reason_hi, _, _ = evaluate_pick_eligibility(
        0.65, 1.95, 0.50, max_edge=0.11, bayesian_model_weight=0.35, min_ev_post=0.005
    )
    assert ok_hi is False and reason_hi == "edge_above_anomaly_cap"

    ok_good, reason_good, _, _ = evaluate_pick_eligibility(
        0.59, 1.96, 0.50, max_edge=0.11, bayesian_model_weight=0.35, min_ev_post=0.005
    )
    assert ok_good is True and reason_good is None

    # 4. Veto por lesiones HIGH en el lado relevante
    ev_risk = {"home": ("high", "3 bajas Out en Boston")}
    assert is_pick_blocked_by_context("spread", "home_-4.5", ev_risk, cfg_nba)[0] is True
    assert is_pick_blocked_by_context("winner", "home", ev_risk, cfg_nba)[0] is True
    assert is_pick_blocked_by_context("home_points", "over_114.5", ev_risk, cfg_nba)[0] is True
    assert is_pick_blocked_by_context("total_points", "over_220.5", ev_risk, cfg_nba)[0] is True
    # Apostar en contra del equipo lesionado (away) no depende de salud del local
    assert is_pick_blocked_by_context("spread", "away_+4.5", ev_risk, cfg_nba)[0] is False
    # En Fútbol el veto HIGH está apagado (solo modula stake)
    assert is_pick_blocked_by_context("1x2", "home", ev_risk, cfg_fb)[0] is False

    # 5. Integración en BD: ventana <= 16h, bloqueo de alt lines, veto HIGH y recalibración v2
    session = _make_memory_session()
    now_utc = datetime.now(timezone.utc)
    sp = Sport(code="nba", name="Basketball")
    session.add(sp)
    session.flush()
    lg = League(sport_id=sp.id, code="USA-NBA", name="NBA", country="USA")
    session.add(lg)
    session.flush()
    t1 = Participant(sport_id=sp.id, canonical_name="Boston Celtics")
    t2 = Participant(sport_id=sp.id, canonical_name="Miami Heat")
    t3 = Participant(sport_id=sp.id, canonical_name="Denver Nuggets")
    t4 = Participant(sport_id=sp.id, canonical_name="Utah Jazz")
    session.add_all([t1, t2, t3, t4])
    session.flush()
    run = ModelRun(sport_id=sp.id, model_name="ensemble_nba_prod", model_version="v2", run_type="production")
    session.add(run)
    session.flush()

    # Evento A: dentro de 4h (válido), pero tiene lesión HIGH en local (t1) + línea alternativa
    ev_near = Event(
        sport_id=sp.id, league_id=lg.id, season="2026-27",
        event_date=(now_utc + timedelta(hours=4)).date(),
        event_datetime_utc=now_utc + timedelta(hours=4),
        home_id=t1.id, away_id=t2.id, status="scheduled",
    )
    # Evento B: dentro de 30h (fuera de ventana <= 16h -> NO debe sellar picks)
    ev_far = Event(
        sport_id=sp.id, league_id=lg.id, season="2026-27",
        event_date=(now_utc + timedelta(hours=30)).date(),
        event_datetime_utc=now_utc + timedelta(hours=30),
        home_id=t3.id, away_id=t4.id, status="scheduled",
    )
    session.add_all([ev_near, ev_far])
    session.flush()

    dist_near = BivariatePointsDist(mu_home=116.5, mu_away=108.5, sigma_home=11.8, sigma_away=11.8, rho=0.25)
    dist_far = BivariatePointsDist(mu_home=117.0, mu_away=108.0, sigma_home=11.8, sigma_away=11.8, rho=0.25)
    seal_ts = now_utc - timedelta(minutes=15)
    session.add_all([
        Prediction(event_id=ev_near.id, model_run_id=run.id, market="points_dist", prediction_json=dist_near.to_dict(), created_at_utc=seal_ts),
        Prediction(event_id=ev_far.id, model_run_id=run.id, market="points_dist", prediction_json=dist_far.to_dict(), created_at_utc=seal_ts),
    ])
    for ev_obj in (ev_near, ev_far):
        for mn, mv, sd in (
            ("odds_spread_line", -5.5, "match"),
            ("odds_spread_home", 1.98, "home"),
            ("odds_spread_away", 1.94, "away"),
            ("odds_spread_alt_m8_5_home", 2.55, "home"),
            ("odds_spread_alt_m8_5_away", 1.56, "away"),
            ("odds_total_line", 221.5, "match"),
            ("odds_total_over", 1.98, "match"),
            ("odds_total_under", 1.94, "match"),
            ("odds_home_pts_line", 112.5, "home"),
            ("odds_home_pts_over", 1.98, "home"),
            ("odds_home_pts_under", 1.94, "home"),
        ):
            session.add(EventStat(
                event_id=ev_obj.id, side=sd, category="odds", metric_name=mn,
                metric_value=mv, source="oddspapi_pinnacle", recorded_at_utc=seal_ts,
            ))

    # Lesión HIGH en t1 (local de ev_near) -> debe vetar todos los picks dependientes de Boston
    session.add(ContextSignal(
        event_id=ev_near.id, participant_id=t1.id, signal_type="injury", impact_level="high",
        summary="3 bajas clave en Boston", extracted_at_utc=seal_ts,
        expires_at_utc=now_utc + timedelta(hours=24), raw_json={"side": "home"},
    ))
    session.commit()

    res_blocked = generate_and_seal_paper_picks(session, sport_code="nba", days_ahead=3)
    assert res_blocked["picks_created"] == 0  # ev_near vetado por HIGH, ev_far bloqueado por >16h

    # Si bajamos la lesión a LOW en ev_near, sella SOLO líneas principales (sin _alt_ y sin solape home_points)
    sig = session.scalar(select(ContextSignal).where(ContextSignal.event_id == ev_near.id))
    sig.impact_level = "low"
    session.commit()

    res_ok = generate_and_seal_paper_picks(session, sport_code="nba", days_ahead=3)
    assert res_ok["picks_created"] == 2  # spread + total_points (NO home_points ni _alt_)
    assert res_ok["combos_created"] == 0
    near_pks = session.scalars(select(PaperPick).where(PaperPick.event_id == ev_near.id)).all()
    assert all("_alt_" not in (p.odds_key or "") for p in near_pks)
    assert {p.market for p in near_pks} == {"spread", "total_points"}
    assert session.scalars(select(PaperPick).where(PaperPick.event_id == ev_far.id)).all() == []

    # 6. recalibrate_pending_picks_v2 elimina picks _alt_, edge > 11pp y combos NBA pre-kickoff
    session.add(PaperPick(
        event_id=ev_far.id, model_run_id=run.id, market="spread", selection="home_-8.5",
        selection_label="Denver -8.5", odds_key="odds_spread_alt_m8_5_home", odds_source="oddspapi_pinnacle",
        model_prob=0.52, market_odds=2.40, market_fair_prob=0.44, edge=0.08, ev=0.248,
        stake_kelly=2.0, stake_flat=1.0, bankroll_at_pick=100.0, status="pending", created_at_utc=seal_ts,
    ))
    session.add(PaperCombo(
        sport_id=sp.id, model_run_id=run.id, combo_type="parlay_2",
        combo_key=f"parlay_2:{ev_near.id}:spread:home_-5.5|{ev_far.id}:spread:home_-8.5",
        event_date=ev_far.event_date, earliest_kickoff_utc=ev_near.event_datetime_utc,
        profile="Doble Valor", label="Test NBA combo",
        legs_json=[
            {"event_id": ev_near.id, "market": "spread", "selection": "home_-5.5", "model_prob": 0.58, "market_odds": 1.98},
            {"event_id": ev_far.id, "market": "spread", "selection": "home_-8.5", "model_prob": 0.52, "market_odds": 2.40},
        ],
        joint_prob=0.30, combined_odds=4.75, ev=0.42, stake_kelly=1.0, stake_flat=1.0,
        bankroll_at_pick=100.0, status="pending", created_at_utc=seal_ts,
    ))
    session.commit()

    rec_res = recalibrate_pending_picks_v2(session, sport_code="nba")
    assert rec_res["picks_removed"] >= 1
    assert rec_res["combos_removed"] == 1

    # 7. build_suggested_parlays rankea por calidad posterior (no por EV crudo inflado de longshot)
    parlays = build_suggested_parlays(
        [
            {"event_id": 1, "market": "spread", "selection": "home_-4.5", "model_prob": 0.62, "market_odds": 1.85, "market_fair_prob": 0.56, "ev": 0.147, "stake_kelly": 2.0, "status": "pending"},
            {"event_id": 1, "market": "total_points", "selection": "over_220.5", "model_prob": 0.51, "market_odds": 2.60, "market_fair_prob": 0.37, "ev": 0.326, "stake_kelly": 1.0, "status": "pending"},
            {"event_id": 2, "market": "winner", "selection": "home", "model_prob": 0.68, "market_odds": 1.65, "market_fair_prob": 0.60, "ev": 0.122, "stake_kelly": 2.0, "status": "pending"},
        ],
        sport_code="nba",
    )
    assert len(parlays) == 1
    leg_ev1 = next(lg for lg in parlays[0]["legs"] if lg["event_id"] == 1)
    assert leg_ev1["market"] == "spread"  # Mayor calidad posterior vence al longshot @2.60 con EV crudo inflado


def test_nba_block3_context_impact_weighted_injury_severity():
    """Verifica que context.py pondere severidad de bajas por VORP causal (estrella Out = HIGH, reservas = LOW)."""
    from src.sports.nba.context import NbaInjuryEntry, _save_nba_injury_signals_for_event

    session = _make_memory_session()
    now_utc = datetime.now(timezone.utc)
    sp = Sport(code="nba", name="Basketball")
    session.add(sp)
    session.flush()
    lg = League(sport_id=sp.id, code="USA-NBA", name="NBA", country="USA")
    session.add(lg)
    session.flush()
    den = Participant(sport_id=sp.id, canonical_name="Denver Nuggets")
    mia = Participant(sport_id=sp.id, canonical_name="Miami Heat")
    session.add_all([den, mia])
    session.flush()
    ev = Event(
        sport_id=sp.id, league_id=lg.id, season="2026-27",
        event_date=(now_utc + timedelta(hours=5)).date(),
        event_datetime_utc=now_utc + timedelta(hours=5),
        home_id=den.id, away_id=mia.id, status="scheduled",
    )
    session.add(ev)
    session.flush()

    inj_map = {
        "Denver Nuggets": [
            NbaInjuryEntry("Denver Nuggets", "Nikola Jokic", "Out", "Knee", "", "", now_utc.isoformat(), athlete_id="3112335"),
        ],
        "Miami Heat": [
            NbaInjuryEntry("Miami Heat", "Deep Bench A", "Out", "Ankle", "", "", now_utc.isoformat(), athlete_id="9001"),
            NbaInjuryEntry("Miami Heat", "Deep Bench B", "Out", "Illness", "", "", now_utc.isoformat(), athlete_id="9002"),
        ],
    }
    ratings_by_id = {
        "3112335": {"athlete_id": "3112335", "name": "Nikola Jokic", "vorp_game": 7.8},
        "9001": {"athlete_id": "9001", "name": "Deep Bench A", "vorp_game": 0.2},
        "9002": {"athlete_id": "9002", "name": "Deep Bench B", "vorp_game": 0.1},
    }
    n_ins = _save_nba_injury_signals_for_event(
        session,
        {"event_id": ev.id, "home_name": "Denver Nuggets", "away_name": "Miami Heat", "home_id": den.id, "away_id": mia.id},
        inj_map,
        now_utc=now_utc,
        player_ratings_by_id=ratings_by_id,
    )
    session.commit()
    assert n_ins == 2

    sigs = {
        s.participant_id: s
        for s in session.scalars(select(ContextSignal).where(ContextSignal.event_id == ev.id)).all()
    }
    # 1 superestrella (VORP 7.8) Out => HIGH; 2 suplentes profundos (VORP 0.3 total) Out => LOW!
    assert sigs[den.id].impact_level == "high"
    assert sigs[den.id].raw_json["missing_vorp_total"] == 7.8
    assert sigs[mia.id].impact_level == "low"
    assert sigs[mia.id].raw_json["missing_vorp_total"] == 0.3


