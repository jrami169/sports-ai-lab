"""Motor de Fact-Sheet Determinista y Análisis Editorial Opcional del Pick (Pilares 1, 2 y 6).

Separa estrictamente los hechos cuantitativos de la redacción:
- Escalón A (100% determinista, $0, 0 alucinaciones): extrae desde SQLite la racha real de los
  últimos 5 partidos, split local/visitante, vallas invictas, goles, bajas médicas confirmadas
  y los marcadores ganadores/de riesgo exactos de la matriz IPF 7x7.
- Escalón B (LLM opcional con contrato `PickAnalysisCard`, temperature=0): pule la redacción
  editorial usando ÚNICAMENTE el Fact-Sheet verificado, con fallback determinista inmediato.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.orm import Session, aliased

from src.core.contracts.schemas import PickAnalysisCard
from src.core.db.models import (
    ContextSignal,
    Event,
    League,
    PaperPick,
    Participant,
    Prediction,
    Sport,
)
from src.core.evals.picks import MARKET_LABELS, format_stake_units, rank_event_picks
from src.core.evals.score_matrix import evaluate_sgp_combo, matrix_from_predictions_dict

logger = logging.getLogger(__name__)

LEAGUE_FLAGS: dict[str, str] = {
    "ENG-Premier League": "🏴󠁧󠁢󠁥󠁮󠁧󠁿",
    "ESP-La Liga": "🇪🇸",
    "GER-Bundesliga": "🇩🇪",
    "ITA-Serie A": "🇮🇹",
}


def build_team_recent_form(
    session: Session,
    participant_id: int,
    *,
    before_date: date,
    last_n: int = 5,
    side_filter: str | None = None,
) -> dict[str, Any]:
    """Extrae la forma reciente verificada desde SQLite (estrictamente `event_date < before_date`)."""
    home_p = aliased(Participant)
    away_p = aliased(Participant)

    cond = (
        (Event.home_id == participant_id)
        if side_filter == "home"
        else (
            (Event.away_id == participant_id)
            if side_filter == "away"
            else or_(Event.home_id == participant_id, Event.away_id == participant_id)
        )
    )
    rows = session.execute(
        select(
            Event.event_date,
            Event.home_id,
            Event.away_id,
            Event.home_score,
            Event.away_score,
            home_p.canonical_name.label("home_name"),
            away_p.canonical_name.label("away_name"),
        )
        .join(home_p, home_p.id == Event.home_id)
        .join(away_p, away_p.id == Event.away_id)
        .where(
            cond,
            Event.status == "finished",
            Event.event_date < before_date,
            Event.home_score.is_not(None),
            Event.away_score.is_not(None),
        )
        .order_by(Event.event_date.desc(), Event.id.desc())
        .limit(last_n)
    ).mappings().all()

    if not rows:
        return {
            "n": 0,
            "wdl": "",
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "gf": 0,
            "ga": 0,
            "clean_sheets": 0,
            "win_streak": 0,
            "unbeaten_streak": 0,
            "clean_sheet_streak": 0,
            "recent_matches": [],
            "highlight": None,
        }

    wdl_chars: list[str] = []
    wins = draws = losses = gf_tot = ga_tot = cs_tot = 0
    recent: list[dict[str, Any]] = []

    for r in rows:
        is_home = int(r["home_id"]) == int(participant_id)
        gf = int(r["home_score"]) if is_home else int(r["away_score"])
        ga = int(r["away_score"]) if is_home else int(r["home_score"])
        opp = str(r["away_name"]) if is_home else str(r["home_name"])
        if gf > ga:
            res_c = "W"
            wins += 1
        elif gf == ga:
            res_c = "D"
            draws += 1
        else:
            res_c = "L"
            losses += 1
        gf_tot += gf
        ga_tot += ga
        if ga == 0:
            cs_tot += 1
        wdl_chars.append(res_c)
        recent.append(
            {
                "date": str(r["event_date"]),
                "side": "L" if is_home else "V",
                "opponent": opp,
                "score": f"{gf}-{ga}",
                "result": res_c,
                "gf": gf,
                "ga": ga,
            }
        )

    # Rachas consecutivas desde el partido más reciente (índice 0)
    win_streak = 0
    for c in wdl_chars:
        if c == "W":
            win_streak += 1
        else:
            break
    unbeaten_streak = 0
    for c in wdl_chars:
        if c in ("W", "D"):
            unbeaten_streak += 1
        else:
            break
    cs_streak = 0
    for m in recent:
        if m["ga"] == 0:
            cs_streak += 1
        else:
            break

    # Resultado destacado (última victoria con mayor diferencia de goles o más reciente)
    win_games = [m for m in recent if m["result"] == "W"]
    highlight = None
    if win_games:
        best_w = max(win_games, key=lambda x: (x["gf"] - x["ga"], x["gf"]))
        loc_txt = "en casa" if best_w["side"] == "L" else "de visita"
        highlight = f"{best_w['score']} ante {best_w['opponent']} ({loc_txt})"

    return {
        "n": len(recent),
        "wdl": "-".join(wdl_chars),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "gf": gf_tot,
        "ga": ga_tot,
        "clean_sheets": cs_tot,
        "win_streak": win_streak,
        "unbeaten_streak": unbeaten_streak,
        "clean_sheet_streak": cs_streak,
        "recent_matches": recent,
        "highlight": highlight,
    }


def _describe_team_form(team_name: str, form: dict[str, Any], venue_form: dict[str, Any], is_home: bool) -> str:
    n = int(form.get("n") or 0)
    if n == 0:
        return f"{team_name} no registra historial reciente finalizado en SQLite para esta muestra."

    parts: list[str] = []
    ws = int(form.get("win_streak") or 0)
    us = int(form.get("unbeaten_streak") or 0)
    css = int(form.get("clean_sheet_streak") or 0)
    w, d, l = int(form["wins"]), int(form["draws"]), int(form["losses"])
    gf, ga = int(form["gf"]), int(form["ga"])

    if ws >= 3:
        parts.append(f"{team_name} llega en gran momento con {ws} victorias seguidas")
    elif us >= 4:
        parts.append(f"{team_name} acumula {us} partidos invicto ({w}G-{d}E-{l}P en los últimos {n})")
    elif l >= 3:
        parts.append(f"{team_name} atraviesa una racha irregular ({w}G-{d}E-{l}P en sus últimos {n})")
    else:
        parts.append(f"{team_name} suma {w}G-{d}E-{l}P en sus últimos {n} partidos")

    if form.get("highlight") and ws >= 2:
        parts[-1] += f", destacando el {form['highlight']}"
    parts[-1] += "."

    if css >= 2:
        parts.append(f"Mantiene {css} porterías a cero consecutivas, con {gf} goles a favor y {ga} en contra en los últimos {n}.")
    else:
        parts.append(f"Registra {gf} goles a favor y {ga} en contra en ese tramo ({form['clean_sheets']} vallas invictas).")

    vn = int(venue_form.get("n") or 0)
    if vn >= 3:
        place = "en casa" if is_home else "como visitante"
        parts.append(
            f"Jugando {place} lleva {venue_form['wins']}G-{venue_form['draws']}E-{venue_form['losses']}P "
            f"({venue_form['gf']} GF / {venue_form['ga']} GC en los últimos {vn})."
        )
    return " ".join(parts)


def build_pick_factsheet(
    *,
    league_code: str,
    league_name: str,
    home_name: str,
    away_name: str,
    event_date_str: str,
    selection_label: str,
    market: str,
    selection: str,
    model_prob: float,
    market_odds: float | None,
    fair_odds: float | None,
    ev: float | None,
    edge: float | None,
    stake_kelly: float | None,
    home_form: dict[str, Any],
    away_form: dict[str, Any],
    home_venue_form: dict[str, Any],
    away_venue_form: dict[str, Any],
    score_matrix: np.ndarray | None,
    injuries_note: list[str] | None = None,
) -> dict[str, Any]:
    """Construye el Fact-Sheet estructurado (Escalón A) para un pick individual o combo."""
    win_scores: list[dict[str, Any]] = []
    lose_scores: list[dict[str, Any]] = []
    if score_matrix is not None and market != "dnb":
        try:
            sgp = evaluate_sgp_combo(score_matrix, [(market, selection)])
            win_scores = sgp["top_winning_scores"][:4]
            lose_scores = sgp["top_losing_scores"][:3]
        except ValueError:
            pass
    elif score_matrix is not None and market == "dnb":
        # Para DNB, ganadores son victoria del lado elegido y riesgo real es derrota del lado elegido
        win_m = ("1x2", "home" if selection == "home" else "away")
        lose_m = ("1x2", "away" if selection == "home" else "home")
        win_scores = evaluate_sgp_combo(score_matrix, [win_m])["top_winning_scores"][:4]
        lose_scores = evaluate_sgp_combo(score_matrix, [lose_m])["top_winning_scores"][:3]

    return {
        "league_code": league_code,
        "league_name": league_name,
        "league_flag": LEAGUE_FLAGS.get(league_code, "⚽"),
        "home_name": home_name,
        "away_name": away_name,
        "event_date": event_date_str,
        "market": market,
        "market_label": MARKET_LABELS.get(market, market),
        "selection": selection,
        "selection_label": selection_label,
        "model_prob": round(float(model_prob), 4),
        "fair_odds": round(float(fair_odds), 2) if fair_odds else (round(1.0 / max(model_prob, 1e-4), 2)),
        "market_odds": round(float(market_odds), 2) if market_odds else None,
        "ev": round(float(ev), 4) if ev is not None else None,
        "edge": round(float(edge), 4) if edge is not None else None,
        "stake_kelly": round(float(stake_kelly), 2) if stake_kelly is not None else None,
        "stake_display": format_stake_units(float(stake_kelly)) if stake_kelly is not None else None,
        "home_form": home_form,
        "away_form": away_form,
        "home_venue_form": home_venue_form,
        "away_venue_form": away_venue_form,
        "win_scores": win_scores,
        "lose_scores": lose_scores,
        "injuries": list(injuries_note or [])[:4],
    }


def format_share_text(factsheet: dict[str, Any], card: dict[str, Any]) -> str:
    """Genera texto limpio y listo para copiar y compartir (Telegram / WhatsApp)."""
    flag = factsheet.get("league_flag") or "⚽"
    lg = str(factsheet.get("league_name") or "").upper()
    home = str(factsheet.get("home_name") or "").upper()
    away = str(factsheet.get("away_name") or "").upper()
    stake = factsheet.get("stake_kelly")
    odds = factsheet.get("market_odds")
    ev = factsheet.get("ev")
    prob = float(factsheet.get("model_prob") or 0.0) * 100.0

    win_str = ", ".join(f"{s['score']} ({s['prob']*100:.0f}%)" for s in factsheet.get("win_scores", [])[:4])
    meta_line = f"Prob. modelo: {prob:.1f}%"
    if odds:
        meta_line += f" | Cuota: @{odds:.2f}"
    if ev is not None:
        meta_line += f" | EV: {ev*100:+.1f}%"
    if stake is not None and float(stake) > 0:
        stake_str = factsheet.get("stake_display") or format_stake_units(float(stake))
        meta_line += f" | Stake: {stake_str} u"

    lines = [
        f"{lg} {flag}",
        f"{home} - {away}",
        "",
        card["momento_local"],
        "",
        card["momento_visitante"],
        "",
        card["tesis_del_pick"],
    ]
    if win_str:
        lines.append(f"Marcadores más probables que cumplen: {win_str}.")
    lines.extend(
        [
            "",
            f"Riesgo principal: {card['riesgo_principal']}",
            "",
            f"Predicción: {card['veredicto_resumido']}",
            f"({meta_line})",
        ]
    )
    return "\n".join(lines)


def build_deterministic_pick_analysis(factsheet: dict[str, Any]) -> dict[str, Any]:
    """Construye la tarjeta editorial 100% determinista desde el Fact-Sheet (Escalón A, $0)."""
    home = factsheet["home_name"]
    away = factsheet["away_name"]
    prob_pct = float(factsheet["model_prob"]) * 100.0
    fair_o = factsheet.get("fair_odds")
    mkt_o = factsheet.get("market_odds")
    ev = factsheet.get("ev")
    edge = factsheet.get("edge")
    stake = factsheet.get("stake_kelly")

    momento_local = _describe_team_form(home, factsheet["home_form"], factsheet["home_venue_form"], is_home=True)
    momento_visitante = _describe_team_form(away, factsheet["away_form"], factsheet["away_venue_form"], is_home=False)

    tesis = f"El modelo proyecta {prob_pct:.1f}% de probabilidad para {factsheet['selection_label']} (cuota justa @{fair_o:.2f})."
    if mkt_o and ev is not None and edge is not None:
        tesis += f" Frente a la cuota de mercado @{mkt_o:.2f} ofrece un valor esperado de {ev*100:+.1f}% (Edge {edge*100:+.1f}%)."

    lose_scores = factsheet.get("lose_scores") or []
    risk_parts: list[str] = []
    if lose_scores:
        ls_txt = ", ".join(f"{s['score']} ({s['prob']*100:.0f}%)" for s in lose_scores[:3])
        risk_sum = sum(float(s["prob"]) for s in lose_scores[:3]) * 100.0
        risk_parts.append(f"los marcadores adversos más probables son {ls_txt} ({risk_sum:.0f}% acumulado)")
    injuries = factsheet.get("injuries") or []
    if injuries:
        risk_parts.append(f"atención a novedades médicas: {'; '.join(injuries[:2])}")
    riesgo = (
        "; ".join(risk_parts).capitalize() + "."
        if risk_parts
        else "Varianza natural de partido único; respetar estrictamente la gestión de stake."
    )

    veredicto = f"{factsheet['selection_label']}"
    if stake is not None and float(stake) > 0:
        stake_str = factsheet.get("stake_display") or format_stake_units(float(stake))
        veredicto += f" — Stake {stake_str} u"

    card = {
        "source_tier": "A_deterministic",
        "momento_local": momento_local,
        "momento_visitante": momento_visitante,
        "tesis_del_pick": tesis,
        "riesgo_principal": riesgo,
        "veredicto_resumido": veredicto,
        "win_scores": factsheet.get("win_scores", [])[:4],
        "lose_scores": lose_scores[:3],
    }
    card["share_text"] = format_share_text(factsheet, card)
    return card


def enrich_today_picks_with_llm_analysis(
    session: Session,
    *,
    sport_code: str = "football",
    days_ahead: int = 0,
    max_picks: int = 8,
    no_llm: bool = False,
) -> dict[str, Any]:
    """Genera análisis editoriales opcionales (Pydantic + Router $0) solo para los picks principales próximos.

    Guarda el resultado validado en `ContextSignal(signal_type='pick_analysis')` para que
    `generator.py` lo cargue de forma determinista al renderizar el Dashboard HTML.
    """
    from src.core.llm.router import FinOpsLlmRouter

    sport = session.scalar(select(Sport).where(Sport.code == sport_code))
    if sport is None:
        return {"status": "sport_not_found", "generated": 0, "llm_ok": 0, "deterministic_fallback": 0}

    now_utc = datetime.now(timezone.utc)
    today = now_utc.date()
    max_date = today + timedelta(days=days_ahead)

    home_p = aliased(Participant)
    away_p = aliased(Participant)
    pick_rows = session.execute(
        select(
            PaperPick,
            Event.event_date,
            Event.event_datetime_utc,
            Event.home_id,
            Event.away_id,
            League.code.label("league_code"),
            League.name.label("league_name"),
            home_p.canonical_name.label("home_name"),
            away_p.canonical_name.label("away_name"),
        )
        .join(Event, Event.id == PaperPick.event_id)
        .join(League, League.id == Event.league_id)
        .join(home_p, home_p.id == Event.home_id)
        .join(away_p, away_p.id == Event.away_id)
        .where(
            Event.sport_id == sport.id,
            Event.status == "scheduled",
            Event.event_date >= today,
            Event.event_date <= max_date,
            PaperPick.status == "pending",
        )
        .order_by(Event.event_date, PaperPick.stake_kelly.desc(), PaperPick.ev.desc())
    ).all()

    if not pick_rows:
        return {"status": "no_pending_picks_in_window", "generated": 0, "llm_ok": 0, "deterministic_fallback": 0}

    all_picks = [r[0] for r in pick_rows]
    ranks = rank_event_picks(all_picks)
    # Solo los picks principales (rango 1 por partido) para cuidar cuotas FinOps $0
    principal_rows = [r for r in pick_rows if ranks.get(int(r[0].id)) == 1][:max_picks]

    router = None if no_llm else FinOpsLlmRouter()
    system_prompt = (
        "Eres un analista cuantitativo deportivo que redacta tarjetas breves y claras en español "
        "para explicar un pick estadístico. REGLAS INQUEBRANTABLES:\n"
        "1. Usa EXCLUSIVAMENTE los datos, rachas, marcadores, probabilidades, cuotas y bajas presentes en el FACT_SHEET JSON.\n"
        "2. PROHIBIDO inventar entrenadores, jugadores, estadios, récords históricos o cifras que no estén en el JSON.\n"
        "3. Tono directo, claro y sobrio (estilo editorial deportivo profesional, sin promesas ni humo).\n"
        "4. Devuelve únicamente JSON estricto cumpliendo el esquema PickAnalysisCard."
    )

    generated = 0
    llm_ok = 0
    fallback_cnt = 0

    for pk, ev_date, ev_dt, h_id, a_id, lg_code, lg_name, h_name, a_name in principal_rows:
        eid = int(pk.event_id)
        # Cargar predicciones del evento para obtener score_matrix IPF
        preds_q = session.scalars(
            select(Prediction).where(
                Prediction.event_id == eid,
                Prediction.model_run_id == pk.model_run_id,
            )
        ).all()
        m_preds = {p.market: dict(p.prediction_json) for p in preds_q}
        sm = matrix_from_predictions_dict(m_preds)

        # Cargar bajas reales pre-partido (si existen)
        inj_sigs = session.scalars(
            select(ContextSignal).where(
                ContextSignal.event_id == eid,
                ContextSignal.signal_type.in_(("injury", "suspension")),
                ContextSignal.impact_level.in_(("medium", "high", "critical")),
            )
        ).all()
        injuries = [str(s.summary) for s in inj_sigs[:3]]

        factsheet = build_pick_factsheet(
            league_code=str(lg_code),
            league_name=str(lg_name),
            home_name=str(h_name),
            away_name=str(a_name),
            event_date_str=ev_date.isoformat(),
            selection_label=str(pk.selection_label),
            market=str(pk.market),
            selection=str(pk.selection),
            model_prob=float(pk.model_prob),
            market_odds=float(pk.market_odds),
            fair_odds=round(1.0 / max(float(pk.model_prob), 1e-4), 2),
            ev=float(pk.ev),
            edge=float(pk.edge) if pk.edge is not None else None,
            stake_kelly=float(pk.stake_kelly),
            home_form=build_team_recent_form(session, int(h_id), before_date=ev_date, last_n=5),
            away_form=build_team_recent_form(session, int(a_id), before_date=ev_date, last_n=5),
            home_venue_form=build_team_recent_form(session, int(h_id), before_date=ev_date, last_n=5, side_filter="home"),
            away_venue_form=build_team_recent_form(session, int(a_id), before_date=ev_date, last_n=5, side_filter="away"),
            score_matrix=sm,
            injuries_note=injuries,
        )

        card = build_deterministic_pick_analysis(factsheet)
        if router is not None:
            user_prompt = (
                "Redacta la tarjeta editorial PickAnalysisCard en español basándote únicamente en este FACT_SHEET:\n"
                + json.dumps(factsheet, ensure_ascii=False)
            )
            res = router.call_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema_cls=PickAnalysisCard,
                event_id=eid,
                priority=False,
                session=session,
            )
            if res.data is not None and isinstance(res.data, PickAnalysisCard):
                card = {
                    "source_tier": f"B_llm_{res.provider}",
                    "provider": res.provider,
                    "model_name": res.model_name,
                    "momento_local": res.data.momento_local,
                    "momento_visitante": res.data.momento_visitante,
                    "tesis_del_pick": res.data.tesis_del_pick,
                    "riesgo_principal": res.data.riesgo_principal,
                    "veredicto_resumido": res.data.veredicto_resumido,
                    "win_scores": factsheet.get("win_scores", [])[:4],
                    "lose_scores": factsheet.get("lose_scores", [])[:3],
                }
                card["share_text"] = format_share_text(factsheet, card)
                llm_ok += 1
            else:
                fallback_cnt += 1
        else:
            fallback_cnt += 1

        # Guardar/actualizar en ContextSignal (signal_type='pick_analysis') con expiración al kickoff + 6h
        exp_dt = (
            (ev_dt.replace(tzinfo=timezone.utc) if ev_dt.tzinfo is None else ev_dt.astimezone(timezone.utc))
            + timedelta(hours=6)
            if ev_dt is not None
            else now_utc + timedelta(hours=36)
        )
        existing_sig = session.scalar(
            select(ContextSignal).where(
                ContextSignal.event_id == eid,
                ContextSignal.signal_type == "pick_analysis",
            )
        )
        payload = {"pick_id": int(pk.id), "market": pk.market, "selection": pk.selection, **card}
        if existing_sig is None:
            session.add(
                ContextSignal(
                    event_id=eid,
                    signal_type="pick_analysis",
                    impact_level="low",
                    summary=card["veredicto_resumido"][:240],
                    extracted_at_utc=now_utc,
                    expires_at_utc=exp_dt,
                    raw_json=payload,
                )
            )
        else:
            existing_sig.summary = card["veredicto_resumido"][:240]
            existing_sig.extracted_at_utc = now_utc
            existing_sig.expires_at_utc = exp_dt
            existing_sig.raw_json = payload
        generated += 1

    session.commit()
    return {
        "status": "ok",
        "generated": generated,
        "llm_ok": llm_ok,
        "deterministic_fallback": fallback_cnt,
    }
