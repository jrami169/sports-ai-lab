"""Motor causal de impacto por jugador y disponibilidad pre-partido para NBA (Bloque 3 — $0).

Calcula ratings individuales estilo BPM/GameScore por 36 minutos con:
- Centrado dinámico respecto a la media móvil de la liga (invariante a cambios de era 2016 vs 2026).
- Encogimiento Empirical Bayes hacia nivel de reemplazo (`PRIOR_MIN=360`, `REPL_NET=-2.0`).
- Decaimiento exponencial por partido jugado (`gamma=0.985`) y regresión entre temporadas (`0.70`).
- Aislamiento estricto del mismo día (Zero Same-Day Leakage) y soporte limpio para eventos `scheduled`
  combinados con el parte médico oficial pre-partido de ESPN (`context_signals`).
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session

from src.core.db.models import Event, Player, PlayerAppearance, Sport

# Constantes calibradas en walk-forward 2023-24..2026-27 (Holdout n=1,671)
REPL_NET: float = -2.0
REPL_OFF: float = -1.2
REPL_DEF: float = -0.8
PRIOR_MIN: float = 360.0
GAME_DECAY_GAMMA: float = 0.985
SEASON_WEIGHT_CARRYOVER: float = 0.70

STATUS_MISS_PROB: dict[str, float] = {
    "out": 1.00,
    "suspension": 1.00,
    "doubtful": 0.85,
    "questionable": 0.45,
}

NBA_PLAYER_P1_COLS: list[str] = [
    "roster_imp_h",
    "roster_imp_a",
    "roster_imp_diff",
    "roster_off_h",
    "roster_off_a",
    "roster_def_h",
    "roster_def_a",
    "roster_star_h",
    "roster_star_a",
    "roster_star_diff",
    "elo_vs_roster_h",
    "elo_vs_roster_a",
]

NBA_PLAYER_P2_COLS: list[str] = [
    "avail_imp_h",
    "avail_imp_a",
    "avail_imp_diff",
    "delta_lineup_h",
    "delta_lineup_a",
    "delta_lineup_diff",
    "delta_off_h",
    "delta_off_a",
    "delta_def_h",
    "delta_def_a",
    "acute_miss_h",
    "acute_miss_a",
    "acute_miss_diff",
    "return_imp_h",
    "return_imp_a",
    "avail_off_sum",
]

NBA_PLAYER_FEATURE_COLS: list[str] = NBA_PLAYER_P1_COLS + NBA_PLAYER_P2_COLS

_ESPN_ID_RE = re.compile(r"/id/(\d+)")
_NAME_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_NAME_SUFFIX_RE = re.compile(r"\b(?:jr|sr|ii|iii|iv|v)\b$")


def normalize_player_name(name: str | None) -> str:
    """Normaliza nombres de jugadores NBA (sin tildes, puntuación ni sufijos Jr./III)."""
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("-", " ").replace("'", "").replace(".", "")
    s = _NAME_PUNCT_RE.sub(" ", s)
    s = " ".join(s.split())
    s = _NAME_SUFFIX_RE.sub("", s).strip()
    return s


def extract_espn_athlete_id(athlete_dict: dict[str, Any] | None) -> str | None:
    """Extrae el ID numérico de atleta ESPN desde `athlete.id` o `athlete.links[].href`."""
    if not isinstance(athlete_dict, dict):
        return None
    raw_id = athlete_dict.get("id")
    if raw_id is not None and str(raw_id).strip().isdigit():
        return str(raw_id).strip()
    for link in athlete_dict.get("links") or []:
        href = str((link or {}).get("href") or "")
        m = _ESPN_ID_RE.search(href)
        if m:
            return m.group(1)
    return None


def compute_box_off_def_raw(
    *,
    pts: float = 0.0,
    fgm: float = 0.0,
    fga: float = 0.0,
    ftm: float = 0.0,
    fta: float = 0.0,
    oreb: float = 0.0,
    dreb: float = 0.0,
    ast: float = 0.0,
    stl: float = 0.0,
    blk: float = 0.0,
    tov: float = 0.0,
    pf: float = 0.0,
) -> tuple[float, float]:
    """Descompone el GameScore de Hollinger en contribución ofensiva y defensiva brutas."""
    gm_off = pts + 0.4 * fgm - 0.7 * fga - 0.4 * (fta - ftm) + 0.7 * oreb + 0.7 * ast - tov
    gm_def = 0.3 * dreb + stl + 0.7 * blk - 0.4 * pf
    return round(float(gm_off), 4), round(float(gm_def), 4)


def load_nba_player_appearances(engine: Engine) -> pd.DataFrame:
    """Carga apariciones activas de jugadores NBA desde SQLite (consulta compacta y rápida)."""
    query = text(
        """
        SELECT
            pa.event_id,
            pa.participant_id,
            pa.side,
            pl.external_id AS athlete_id,
            pl.full_name AS athlete_name,
            pl.normalized_name AS normalized_name,
            pa.minutes,
            pa.starter,
            pa.off_box_raw,
            pa.def_box_raw,
            pa.plus_minus
        FROM player_appearances pa
        JOIN players pl ON pl.id = pa.player_id
        JOIN sports sp ON sp.id = pl.sport_id
        WHERE sp.code = 'nba' AND pa.minutes > 0
        """
    )
    try:
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
    except Exception:  # noqa: BLE001
        return pd.DataFrame(
            columns=[
                "event_id",
                "participant_id",
                "side",
                "athlete_id",
                "athlete_name",
                "normalized_name",
                "minutes",
                "starter",
                "off_box_raw",
                "def_box_raw",
                "plus_minus",
            ]
        )
    return df


def load_nba_prematch_injury_probs(
    engine: Engine,
    event_ids: list[int] | None = None,
) -> dict[int, dict[str, dict[str, float]]]:
    """Carga probabilidades pre-partido de ausencia desde `context_signals` (estrictamente pre-kickoff).

    Retorna `{event_id: {"home": {athlete_id_or_norm_name: p_miss}, "away": {...}}}`.
    """
    where_ev = ""
    params: dict[str, Any] = {}
    if event_ids is not None:
        if not event_ids:
            return {}
        # Lista de enteros validados
        id_csv = ",".join(str(int(eid)) for eid in event_ids)
        where_ev = f"AND cs.event_id IN ({id_csv})"

    query = text(
        f"""
        SELECT
            cs.event_id,
            cs.extracted_at_utc,
            cs.raw_json,
            e.event_datetime_utc
        FROM context_signals cs
        JOIN events e ON e.id = cs.event_id
        JOIN sports sp ON sp.id = e.sport_id
        WHERE sp.code = 'nba'
          AND cs.signal_type IN ('injury', 'suspension')
          {where_ev}
        ORDER BY cs.extracted_at_utc ASC, cs.id ASC
        """
    )
    out: dict[int, dict[str, dict[str, float]]] = {}
    try:
        with engine.connect() as conn:
            rows = conn.execute(query, params).fetchall()
    except Exception:  # noqa: BLE001
        return {}

    for eid_raw, ext_at, rj_raw, ko_dt in rows:
        # Filtro anti-fuga temporal: ignorar señales registradas después del salto inicial
        if ko_dt is not None and ext_at is not None:
            ko_ts = pd.to_datetime(ko_dt, utc=True, errors="coerce")
            ext_ts = pd.to_datetime(ext_at, utc=True, errors="coerce")
            if pd.notna(ko_ts) and pd.notna(ext_ts) and ext_ts > ko_ts:
                continue

        rj = json.loads(rj_raw) if isinstance(rj_raw, str) else (rj_raw or {})
        if not isinstance(rj, dict):
            continue
        side = str(rj.get("side") or "").strip().lower()
        if side not in ("home", "away"):
            continue
        eid = int(eid_raw)
        side_map = out.setdefault(eid, {}).setdefault(side, {})
        for it in rj.get("items") or []:
            if not isinstance(it, dict):
                continue
            st_norm = str(it.get("status_norm") or "questionable").strip().lower()
            p_miss = STATUS_MISS_PROB.get(st_norm, 0.0)
            if p_miss <= 0.0:
                continue
            aid = str(it.get("athlete_id") or "").strip()
            if aid:
                side_map[f"id:{aid}"] = max(p_miss, side_map.get(f"id:{aid}", 0.0))
            norm_nm = normalize_player_name(it.get("player"))
            if norm_nm:
                side_map[f"nm:{norm_nm}"] = max(p_miss, side_map.get(f"nm:{norm_nm}", 0.0))
    return out


def build_nba_player_feature_block(
    meta_df: pd.DataFrame,
    appearances_df: pd.DataFrame | None,
    *,
    live_injuries_by_event: dict[int, dict[str, dict[str, float]]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Construye las 28 features causales de jugadores (P1 Blind Roster + P2 Pre-Game Availability).

    Garantías:
    - Cero fuga del mismo día: ninguna aparición del día D actualiza ratings ni rotaciones hasta día > D.
    - Eventos `scheduled` nunca corrompen el historial de jugadores ni usan box scores futuros;
      consumen únicamente `live_injuries_by_event` (parte médico oficial pre-partido).
    - Si `appearances_df` está vacío o es `None`, retorna un DataFrame `NaN` con las 28 columnas exactas.
    """
    if meta_df.empty:
        return pd.DataFrame(columns=NBA_PLAYER_FEATURE_COLS, dtype=float), {}

    if appearances_df is None or appearances_df.empty:
        nan_df = pd.DataFrame(
            np.nan,
            index=meta_df.index,
            columns=NBA_PLAYER_FEATURE_COLS,
            dtype=float,
        )
        return nan_df, {}

    # Preparar tabla de apariciones agrupada por (event_id, side)
    app = appearances_df
    ev_ids_a = app["event_id"].to_numpy(dtype=np.int64, copy=False)
    sides_a = app["side"].astype(str).str.lower().tolist()
    aids_a = app["athlete_id"].astype(str).tolist()
    names_a = app["athlete_name"].fillna("").astype(str).tolist()
    norm_a = (
        app["normalized_name"].fillna("").astype(str).tolist()
        if "normalized_name" in app.columns
        else [normalize_player_name(n) for n in names_a]
    )
    mins_a = pd.to_numeric(app["minutes"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    off_raw_a = pd.to_numeric(app["off_box_raw"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    def_raw_a = pd.to_numeric(app["def_box_raw"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pm_a = pd.to_numeric(app["plus_minus"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    valid_m = np.maximum(mins_a, 1.0)
    off36_a = np.clip(36.0 * off_raw_a / valid_m, -18.0, 42.0)
    def36_a = np.clip(36.0 * def_raw_a / valid_m, -6.0, 18.0)
    pm36_a = np.clip(36.0 * pm_a / valid_m, -32.0, 32.0)

    # (aid, full_name, norm_name, minutes, off36, def36, pm36)
    game_players: dict[tuple[int, str], list[tuple[str, str, str, float, float, float, float]]] = defaultdict(list)
    for eid_i, sd, aid, nm, nnm, mv, o36, d36, p36 in zip(
        ev_ids_a, sides_a, aids_a, names_a, norm_a, mins_a, off36_a, def36_a, pm36_a
    ):
        if mv > 0.0:
            game_players[(int(eid_i), sd)].append((aid, nm, nnm, float(mv), float(o36), float(d36), float(p36)))

    # Estado causal por jugador
    p_w: dict[str, float] = defaultdict(float)
    p_net: dict[str, float] = defaultdict(float)
    p_off: dict[str, float] = defaultdict(float)
    p_def: dict[str, float] = defaultdict(float)
    p_emin: dict[str, float] = {}
    p_name: dict[str, str] = {}
    p_norm: dict[str, str] = {}
    p_team: dict[str, int] = {}
    p_last_ord: dict[str, int] = {}
    p_last_seas: dict[str, str] = {}

    team_recent_games: dict[int, deque[dict[str, float]]] = defaultdict(lambda: deque(maxlen=12))
    team_played_imp_hist: dict[int, deque[tuple[float, float, float]]] = defaultdict(lambda: deque(maxlen=10))

    # Media móvil causal de liga por 36 min (invariante a era)
    lg_off36_q: deque[tuple[float, float]] = deque(maxlen=2500)
    lg_def36_q: deque[tuple[float, float]] = deque(maxlen=2500)
    lg_off36_num, lg_off36_den = 0.0, 0.0
    lg_def36_num, lg_def36_den = 0.0, 0.0

    def _get_player_ratings(aid: str) -> tuple[float, float, float]:
        w = p_w.get(aid, 0.0)
        if w <= 0.0:
            return REPL_NET, REPL_OFF, REPL_DEF
        r_net = (p_net[aid] + PRIOR_MIN * REPL_NET) / (w + PRIOR_MIN)
        r_off = (p_off[aid] + PRIOR_MIN * REPL_OFF) / (w + PRIOR_MIN)
        r_def = (p_def[aid] + PRIOR_MIN * REPL_DEF) / (w + PRIOR_MIN)
        return r_net, r_off, r_def

    def _allocate_lineup_impact(
        roster_weights: list[tuple[str, float]],
    ) -> tuple[float, float, float]:
        active = [(aid, min(w, 38.0)) for aid, w in roster_weights if w > 0.5]
        if not active:
            return 5.0 * REPL_NET, 5.0 * REPL_OFF, 5.0 * REPL_DEF
        tot_w = sum(w for _, w in active)
        if tot_w > 240.0:
            scale = 240.0 / tot_w
            alloc = [(aid, w * scale) for aid, w in active]
            repl_m = 0.0
        else:
            gap = 240.0 - tot_w
            max_extra = sum(max(0.0, min(38.0, w * 1.25) - w) for _, w in active)
            absorb = min(gap * 0.55, max_extra)
            alloc = []
            for aid, w in active:
                cap_inc = max(0.0, min(38.0, w * 1.25) - w)
                add = absorb * (cap_inc / max_extra) if max_extra > 1e-6 else 0.0
                alloc.append((aid, w + add))
            repl_m = max(0.0, 240.0 - sum(m for _, m in alloc))

        net_s = repl_m * REPL_NET
        off_s = repl_m * REPL_OFF
        def_s = repl_m * REPL_DEF
        for aid, m in alloc:
            rn, ro, rd = _get_player_ratings(aid)
            net_s += m * rn
            off_s += m * ro
            def_s += m * rd
        factor = 5.0 / 240.0
        return net_s * factor, off_s * factor, def_s * factor

    def _lookup_live_pmiss(aid: str, side_inj: dict[str, float]) -> float:
        if not side_inj:
            return 0.0
        v_id = side_inj.get(f"id:{aid}", 0.0)
        nm_k = p_norm.get(aid, "")
        v_nm = side_inj.get(f"nm:{nm_k}", 0.0) if nm_k else 0.0
        # Compatibilidad con claves planas (sin prefijo) si se inyectan directamente en pruebas
        v_raw = side_inj.get(nm_k, 0.0) if nm_k else 0.0
        return max(v_id, v_nm, v_raw)

    def _compute_team_pregame(
        team_id: int,
        event_id: int,
        side: str,
        is_finished: bool,
        dt_ord: int,
        seas: str,
    ) -> dict[str, float]:
        rec_games = list(team_recent_games[team_id])
        n_rec = len(rec_games)

        if n_rec == 0 and not any(tid == team_id for tid in p_team.values()):
            return {
                k: math.nan
                for k in (
                    "roster_imp",
                    "roster_off",
                    "roster_def",
                    "roster_star",
                    "avail_imp",
                    "avail_off",
                    "avail_def",
                    "delta_lineup",
                    "delta_off",
                    "delta_def",
                    "acute_miss",
                    "return_imp",
                )
            }

        play_cnt: dict[str, int] = defaultdict(int)
        play_min_sum: dict[str, float] = defaultdict(float)
        for gmap in rec_games:
            for aid, mv in gmap.items():
                if mv > 0.0:
                    play_cnt[aid] += 1
                    play_min_sum[aid] += mv

        roster_aids = set(play_cnt.keys())
        for aid, tid in p_team.items():
            if tid == team_id and p_emin.get(aid, 0.0) >= 18.0 and p_w.get(aid, 0.0) >= 200.0:
                roster_aids.add(aid)

        # P1: Blind Roster Strength (100% ciego al partido t)
        blind_weights: list[tuple[str, float]] = []
        star_vals: list[float] = []
        for aid in play_cnt:
            avg_m = play_min_sum[aid] / max(n_rec, 1)
            blind_weights.append((aid, avg_m))
            rn, _, _ = _get_player_ratings(aid)
            if avg_m >= 12.0:
                star_vals.append(max(rn - REPL_NET, 0.0) * (avg_m / 36.0))
        star_vals.sort(reverse=True)
        r_imp, r_off, r_def = _allocate_lineup_impact(blind_weights)
        r_star = sum(star_vals[:2])

        hist_imp = team_played_imp_hist[team_id]
        if hist_imp:
            rec_imp = float(np.mean([x[0] for x in hist_imp]))
            rec_off = float(np.mean([x[1] for x in hist_imp]))
            rec_def = float(np.mean([x[2] for x in hist_imp]))
        else:
            rec_imp, rec_off, rec_def = r_imp, r_off, r_def

        # P2: Disponibilidad pre-partido
        avail_weights: list[tuple[str, float]] = []
        acute_miss = 0.0
        ret_imp = 0.0

        use_live_mode = (not is_finished) or (
            live_injuries_by_event is not None and event_id in live_injuries_by_event
        )
        if use_live_mode:
            side_inj = (live_injuries_by_event or {}).get(event_id, {}).get(side, {})
            for aid in roster_aids:
                p_miss = _lookup_live_pmiss(aid, side_inj)
                rate = play_cnt.get(aid, 0) / max(n_rec, 1)
                em = p_emin.get(aid, 0.0)
                rn, _, _ = _get_player_ratings(aid)
                vorp_g = max(rn - REPL_NET, 0.0) * (em / 36.0)

                if aid in play_cnt:
                    avg_m_active = play_min_sum[aid] / max(play_cnt[aid], 1)
                    avg_m_all = play_min_sum[aid] / max(n_rec, 1)
                    is_core = (avg_m_active >= 15.0) and (rate >= 0.40)
                    if p_miss > 0.0:
                        exp_m_healthy = avg_m_active if is_core else avg_m_all
                        avail_m = (1.0 - p_miss) * exp_m_healthy
                        if avail_m > 0.5:
                            avail_weights.append((aid, avail_m))
                        if rate > 0.0 and em >= 12.0:
                            acute_miss += p_miss * rate * vorp_g
                    else:
                        # No aparece en parte médico hoy
                        days_since = dt_ord - p_last_ord.get(aid, dt_ord - 999)
                        if em >= 18.0 and rate < 0.50 and days_since <= 25:
                            avail_weights.append((aid, avg_m_active))
                            ret_imp += (1.0 - rate) * vorp_g
                        else:
                            avail_weights.append((aid, avg_m_active if is_core else avg_m_all))
                else:
                    # Jugador que no actuó en los últimos 12 partidos del equipo:
                    # solo considerar retorno si jugó esta temporada hace <= 40 días y no figura lesionado
                    days_since = dt_ord - p_last_ord.get(aid, dt_ord - 999)
                    if (
                        p_miss == 0.0
                        and em >= 18.0
                        and p_last_seas.get(aid) == seas
                        and 0 < days_since <= 40
                    ):
                        avail_weights.append((aid, em * 0.85))
                        ret_imp += vorp_g * 0.85
        else:
            # Modo histórico de entrenamiento/backtest: bajas de rotación central (>=15 mpg, >=40% últimos 12) + retornos
            today_rows = game_players.get((event_id, side), [])
            played_today = {row[0] for row in today_rows}

            if not played_today:
                # Si falta box score de jugadores para este partido histórico, degradar limpio a Blind Roster
                return {
                    "roster_imp": r_imp,
                    "roster_off": r_off,
                    "roster_def": r_def,
                    "roster_star": r_star,
                    "avail_imp": r_imp,
                    "avail_off": r_off,
                    "avail_def": r_def,
                    "delta_lineup": 0.0,
                    "delta_off": 0.0,
                    "delta_def": 0.0,
                    "acute_miss": 0.0,
                    "return_imp": 0.0,
                }

            for aid in roster_aids:
                rate = play_cnt.get(aid, 0) / max(n_rec, 1)
                em = p_emin.get(aid, 0.0)
                rn, _, _ = _get_player_ratings(aid)
                vorp_g = max(rn - REPL_NET, 0.0) * (em / 36.0)

                if aid in play_cnt:
                    avg_m_active = play_min_sum[aid] / max(play_cnt[aid], 1)
                    avg_m_all = play_min_sum[aid] / max(n_rec, 1)
                    is_core = (avg_m_active >= 15.0) and (rate >= 0.40)
                    if is_core and (aid not in played_today):
                        acute_miss += rate * vorp_g
                        continue
                    if em >= 18.0 and rate < 0.50 and (aid in played_today):
                        avail_weights.append((aid, avg_m_active))
                        ret_imp += (1.0 - rate) * vorp_g
                    else:
                        avail_weights.append((aid, avg_m_active if is_core else avg_m_all))
                else:
                    if em >= 18.0 and (aid in played_today):
                        avail_weights.append((aid, em * 0.85))
                        ret_imp += vorp_g * 0.85

            # Jugadores traspasados/debutantes hoy con historial previo sólido (>= 200 min, >= 18 mpg)
            for row in today_rows:
                aid = row[0]
                if aid not in roster_aids and p_w.get(aid, 0.0) >= 200.0 and p_emin.get(aid, 0.0) >= 18.0:
                    em = p_emin[aid]
                    rn, _, _ = _get_player_ratings(aid)
                    avail_weights.append((aid, em * 0.85))
                    ret_imp += max(rn - REPL_NET, 0.0) * (em * 0.85 / 36.0)

        a_imp, a_off, a_def = _allocate_lineup_impact(avail_weights) if avail_weights else (r_imp, r_off, r_def)
        return {
            "roster_imp": r_imp,
            "roster_off": r_off,
            "roster_def": r_def,
            "roster_star": r_star,
            "avail_imp": a_imp,
            "avail_off": a_off,
            "avail_def": a_def,
            "delta_lineup": a_imp - rec_imp,
            "delta_off": a_off - rec_off,
            "delta_def": a_def - rec_def,
            "acute_miss": acute_miss,
            "return_imp": ret_imp,
        }

    pending_ord: int | None = None
    pending_flush: list[tuple[int, int, int, int, str]] = []  # (event_id, home_id, away_id, dt_ord, season)
    last_season: str | None = None

    def _flush() -> None:
        nonlocal pending_flush, lg_off36_num, lg_off36_den, lg_def36_num, lg_def36_den
        cur_lg_off = (lg_off36_num / lg_off36_den) if lg_off36_den > 100.0 else 11.5
        cur_lg_def = (lg_def36_num / lg_def36_den) if lg_def36_den > 100.0 else 3.2

        for eid_f, h_id, a_id, d_ord_f, seas_f in pending_flush:
            for tid, side in ((h_id, "home"), (a_id, "away")):
                rows_p = game_players.get((eid_f, side), [])
                if not rows_p:
                    continue
                gmap: dict[str, float] = {}
                played_net_s, played_off_s, played_def_s, tot_m = 0.0, 0.0, 0.0, 0.0
                for aid, _nm, _nnm, mv, _o36, _d36, _p36 in rows_p:
                    gmap[aid] = mv
                    rn, ro, rd = _get_player_ratings(aid)
                    played_net_s += mv * rn
                    played_off_s += mv * ro
                    played_def_s += mv * rd
                    tot_m += mv
                if tot_m > 0.0:
                    f = 5.0 / tot_m
                    team_played_imp_hist[tid].append((played_net_s * f, played_off_s * f, played_def_s * f))
                    team_recent_games[tid].append(gmap)

                for aid, nm, nnm, mv, o36, d36, p36 in rows_p:
                    if nm:
                        p_name[aid] = nm
                    if nnm:
                        p_norm[aid] = nnm
                    p_team[aid] = tid
                    p_last_ord[aid] = d_ord_f
                    p_last_seas[aid] = seas_f

                    if len(lg_off36_q) == lg_off36_q.maxlen:
                        old_n, old_d = lg_off36_q[0]
                        lg_off36_num -= old_n
                        lg_off36_den -= old_d
                    lg_off36_q.append((mv * o36, mv))
                    lg_off36_num += mv * o36
                    lg_off36_den += mv

                    if len(lg_def36_q) == lg_def36_q.maxlen:
                        old_n, old_d = lg_def36_q[0]
                        lg_def36_num -= old_n
                        lg_def36_den -= old_d
                    lg_def36_q.append((mv * d36, mv))
                    lg_def36_num += mv * d36
                    lg_def36_den += mv

                    val_off = 0.55 * (o36 - cur_lg_off) + 0.08 * p36
                    val_def = 0.65 * (d36 - cur_lg_def) + 0.10 * p36
                    val_net = val_off + val_def

                    p_w[aid] = p_w[aid] * GAME_DECAY_GAMMA + mv
                    p_net[aid] = p_net[aid] * GAME_DECAY_GAMMA + mv * val_net
                    p_off[aid] = p_off[aid] * GAME_DECAY_GAMMA + mv * val_off
                    p_def[aid] = p_def[aid] * GAME_DECAY_GAMMA + mv * val_def
                    prev_em = p_emin.get(aid)
                    p_emin[aid] = mv if prev_em is None else (0.22 * mv + 0.78 * prev_em)
        pending_flush = []

    out_rows: list[dict[str, float]] = []
    dates_ord = [d.toordinal() for d in pd.to_datetime(meta_df["event_date"]).tolist()]
    seasons = ["" if pd.isna(v) else str(v) for v in meta_df["season"].tolist()] if "season" in meta_df.columns else [""] * len(meta_df)
    h_ids = [int(v) for v in meta_df["home_id"].tolist()]
    a_ids = [int(v) for v in meta_df["away_id"].tolist()]
    eids = [int(v) for v in meta_df["event_id"].tolist()] if "event_id" in meta_df.columns else list(range(len(meta_df)))
    h_sc_arr = meta_df["home_score"].to_numpy(dtype=float, copy=False) if "home_score" in meta_df.columns else np.full(len(meta_df), np.nan)
    a_sc_arr = meta_df["away_score"].to_numpy(dtype=float, copy=False) if "away_score" in meta_df.columns else np.full(len(meta_df), np.nan)
    elo_h_arr = meta_df["elo_home"].fillna(1500.0).to_numpy(dtype=float) if "elo_home" in meta_df.columns else np.full(len(meta_df), 1500.0)
    elo_a_arr = meta_df["elo_away"].fillna(1500.0).to_numpy(dtype=float) if "elo_away" in meta_df.columns else np.full(len(meta_df), 1500.0)

    def _sdiff(x: float, y: float) -> float:
        return math.nan if (math.isnan(x) or math.isnan(y)) else (x - y)

    for i in range(len(meta_df)):
        d_ord = dates_ord[i]
        seas = seasons[i]
        if pending_ord is not None and d_ord != pending_ord:
            _flush()
        pending_ord = d_ord

        if last_season is not None and seas and seas != last_season:
            _flush()
            for aid in list(p_w.keys()):
                p_w[aid] *= SEASON_WEIGHT_CARRYOVER
                p_net[aid] *= SEASON_WEIGHT_CARRYOVER
                p_off[aid] *= SEASON_WEIGHT_CARRYOVER
                p_def[aid] *= SEASON_WEIGHT_CARRYOVER
        if seas:
            last_season = seas

        is_fin = (not math.isnan(h_sc_arr[i])) and (not math.isnan(a_sc_arr[i]))
        th = _compute_team_pregame(h_ids[i], eids[i], "home", is_fin, d_ord, seas)
        ta = _compute_team_pregame(a_ids[i], eids[i], "away", is_fin, d_ord, seas)

        elo_pts_h = (elo_h_arr[i] - 1500.0) / 25.0
        elo_pts_a = (elo_a_arr[i] - 1500.0) / 25.0
        avail_off_sum = (
            math.nan
            if any(math.isnan(v) for v in (th["avail_off"], ta["avail_off"], th["avail_def"], ta["avail_def"]))
            else (th["avail_off"] + ta["avail_off"] - (th["avail_def"] + ta["avail_def"]))
        )

        out_rows.append(
            {
                "roster_imp_h": th["roster_imp"],
                "roster_imp_a": ta["roster_imp"],
                "roster_imp_diff": _sdiff(th["roster_imp"], ta["roster_imp"]),
                "roster_off_h": th["roster_off"],
                "roster_off_a": ta["roster_off"],
                "roster_def_h": th["roster_def"],
                "roster_def_a": ta["roster_def"],
                "roster_star_h": th["roster_star"],
                "roster_star_a": ta["roster_star"],
                "roster_star_diff": _sdiff(th["roster_star"], ta["roster_star"]),
                "elo_vs_roster_h": _sdiff(th["roster_imp"], elo_pts_h),
                "elo_vs_roster_a": _sdiff(ta["roster_imp"], elo_pts_a),
                "avail_imp_h": th["avail_imp"],
                "avail_imp_a": ta["avail_imp"],
                "avail_imp_diff": _sdiff(th["avail_imp"], ta["avail_imp"]),
                "delta_lineup_h": th["delta_lineup"],
                "delta_lineup_a": ta["delta_lineup"],
                "delta_lineup_diff": _sdiff(th["delta_lineup"], ta["delta_lineup"]),
                "delta_off_h": th["delta_off"],
                "delta_off_a": ta["delta_off"],
                "delta_def_h": th["delta_def"],
                "delta_def_a": ta["delta_def"],
                "acute_miss_h": th["acute_miss"],
                "acute_miss_a": ta["acute_miss"],
                "acute_miss_diff": _sdiff(th["acute_miss"], ta["acute_miss"]),
                "return_imp_h": th["return_imp"],
                "return_imp_a": ta["return_imp"],
                "avail_off_sum": avail_off_sum,
            }
        )

        if is_fin:
            pending_flush.append((eids[i], h_ids[i], a_ids[i], d_ord, seas))

    _flush()

    latest_state: dict[str, dict[str, Any]] = {}
    for aid, w in p_w.items():
        if w <= 0.0:
            continue
        rn, ro, rd = _get_player_ratings(aid)
        em = p_emin.get(aid, 0.0)
        latest_state[aid] = {
            "athlete_id": aid,
            "name": p_name.get(aid, aid),
            "normalized_name": p_norm.get(aid, ""),
            "team_id": p_team.get(aid),
            "w_min": round(w, 1),
            "exp_min": round(em, 1),
            "net36": round(rn, 2),
            "off36": round(ro, 2),
            "def36": round(rd, 2),
            "vorp_game": round(max(rn - REPL_NET, 0.0) * (em / 36.0), 2),
        }

    p_df = pd.DataFrame(out_rows, columns=NBA_PLAYER_FEATURE_COLS, index=meta_df.index, dtype=float)
    p_df = p_df.replace([np.inf, -np.inf], np.nan)
    return p_df, latest_state


def get_latest_nba_player_ratings(
    session: Session,
    *,
    recent_seasons: int = 3,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Calcula el catálogo causal vigente de ratings de jugadores NBA (indexado por `athlete_id` y `normalized_name`).

    Usa únicamente partidos ya finalizados en SQLite (cero fuga) para ponderar severidad de bajas en `context.py`.
    """
    sport = session.scalar(select(Sport).where(Sport.code == "nba"))
    if sport is None:
        return {}, {}

    # Verificar rápidamente si existen apariciones antes de consultar historial
    has_any = session.scalar(
        select(PlayerAppearance.id)
        .join(Player, Player.id == PlayerAppearance.player_id)
        .where(Player.sport_id == sport.id)
        .limit(1)
    )
    if has_any is None:
        return {}, {}

    # Seleccionar las últimas `recent_seasons` temporadas finalizadas (rápido: < 1s)
    seasons_all = list(
        session.scalars(
            select(Event.season)
            .where(Event.sport_id == sport.id, Event.status == "finished")
            .distinct()
            .order_by(Event.season.desc())
            .limit(max(recent_seasons, 1))
        ).all()
    )
    if not seasons_all:
        return {}, {}

    eng = session.get_bind()
    seas_csv = ",".join(f"'{str(s)}'" for s in seasons_all)
    ev_q = text(
        f"""
        SELECT id AS event_id, season, event_date, event_datetime_utc,
               home_id, away_id, home_score, away_score
        FROM events
        WHERE sport_id = :sid
          AND status = 'finished'
          AND home_score IS NOT NULL AND away_score IS NOT NULL
          AND season IN ({seas_csv})
        ORDER BY event_date, event_datetime_utc, id
        """
    )
    app_q = text(
        f"""
        SELECT
            pa.event_id, pa.participant_id, pa.side,
            pl.external_id AS athlete_id,
            pl.full_name AS athlete_name,
            pl.normalized_name AS normalized_name,
            pa.minutes, pa.starter, pa.off_box_raw, pa.def_box_raw, pa.plus_minus
        FROM player_appearances pa
        JOIN players pl ON pl.id = pa.player_id
        JOIN events e ON e.id = pa.event_id
        WHERE pl.sport_id = :sid
          AND e.status = 'finished'
          AND e.season IN ({seas_csv})
          AND pa.minutes > 0
        """
    )
    with eng.connect() as conn:
        meta_df = pd.read_sql(ev_q, conn, params={"sid": sport.id})
        app_df = pd.read_sql(app_q, conn, params={"sid": sport.id})

    if meta_df.empty or app_df.empty:
        return {}, {}

    _, latest = build_nba_player_feature_block(meta_df, app_df)
    by_id: dict[str, dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for aid, info in latest.items():
        by_id[str(aid)] = info
        nk = str(info.get("normalized_name") or "")
        if nk:
            prev = by_name.get(nk)
            if prev is None or float(info.get("w_min", 0.0)) > float(prev.get("w_min", 0.0)):
                by_name[nk] = info
    return by_id, by_name
