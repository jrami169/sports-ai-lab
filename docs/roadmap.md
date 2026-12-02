# Roadmap de Construcción — Sports AI Lab

Avanzaremos **en orden estricto**: primero cerramos el corte vertical completo en **Fútbol (4 ligas)** atravesando los **7 Pilares de IA Corporativa**, y una vez validado y auditado enchufamos **NBA** y **Tenis** reutilizando el mismo núcleo.

---

## Fase 0 — Fundación y Orden (COMPLETADA)
- [x] Definición de requerimientos (`docs/requisitos.md`)
- [x] Deep Research multi-deporte y Deep Research profundo de Fútbol MVP (`docs/deep_research_modelos.md`, `docs/deep_research_futbol_mvp.md`)
- [x] Nivelación de arquitectura híbrida — Escalera A → B → C → D (`docs/arquitectura.md`)
- [x] Estructura modular de carpetas, `AGENTS.md`, `config/sports_config.yaml` (5 mercados: `1x2`, `dnb`, `btts`, `total_goals`, `team_goals`) y `.env.example`

---

## Fase 1 — MVP End-to-End: Fútbol (Premier, LaLiga, Bundesliga, Serie A)

### Hito 1.1 — Base de Datos SQLite + Primera Ingesta Histórica Real *(COMPLETADO)*
- [x] Configurar entorno virtual `.venv` e instalar dependencias base (`penaltyblog`, `understatapi`, `catboost`, `lightgbm`, `xgboost`, `sqlalchemy`, etc.).
- [x] Implementar esquema SQLite multi-deporte en `src/core/db/` (SQLAlchemy 2.0 WAL + FK ON, 10 tablas limpias) y script `scripts/init_db.py`.
- [x] Construir ingesta histórica de Fútbol desde `2014/15` hasta `2026/27` en `src/sports/football/ingest.py` (`17.840` partidos en SQLite):
  - `DataHub (datasets/football-datasets)` + `Open-Matchday` (resultados FT/HT, tiros, tiros al arco, faltas, córners, tarjetas en las 4 ligas; reemplazo legal de `football-data.co.uk` por bloqueo ISP Coljuegos).
  - `Understat` con fallback automático al espejo abierto de Hugging Face (`ganendraditya/understat-data`: `xG`, `npxG`, `PPDA`, `deep`, `xPTS`, ~89 % en EPL/LaLiga/Serie A; pendiente re-ejecutar cuando `understat.com` salga de mantenimiento para completar Bundesliga y `2025/26–2026/27`).
  - `Elo local determinista` pre-partido (`100 %` cobertura en las 4 ligas, con fallback desde `ClubElo`).
- [x] Normalizar alias de equipos entre fuentes (`0` equipos sin mapear, `136` clubes) y validar integridad + pruebas unitarias (`6 passed`).

### Hito 1.2 — Features sin Fuga Temporal, Laboratorio de Experimentos y Ensemble *(COMPLETADO — Pilar 1 y 3)*
- [x] Construir `src/sports/football/features.py` (160 features *leakage-safe* en 9 familias + perfiles por mercado `MARKET_FEATURE_SETS` + `proxy_xG` causal) con pruebas estrictas anti-*data leakage* (`tests/test_features_and_evals.py`, `9/9 passed`).
- [x] Implementar motor de *walk-forward backtesting* en `src/core/evals/` (`metrics.py` y `walk_forward.py`: **RPS**, Brier Score, Log-Loss, Accuracy, MAE, RMSE, Deviance Poisson, ECE y persistencia en `model_runs`/`eval_metrics`).
- [x] Ejecutar laboratorio comparativo en `scripts/run_experiments.py` (`Test Walk-Forward 2023-24..2025-26`, `N = 4.338` partidos, validación de pesos en `2022-23`):
  - **Ventana histórica ganadora**: **Expansiva completa desde `2015-16`** (superó a ventanas deslizantes de `2`, `3` y `5` años y a *time-decay* en los 7 indicadores).
  - **Global vs. Por Liga**: ML `per_league` puro pierde por varianza frente a `global`; la fórmula ganadora es **Modelos Estadísticos por Liga** (`Bivariate Poisson`, `Dixon-Coles`, `Weibull-Copula`) + **ML Global/Blend** (`CatBoost`, `LightGBM`, `XGBoost`) combinados en **Ensemble Híbrido** con pesos optimizados por mercado/liga.
  - **Resultado Ensemble Híbrido (`ensemble_hybrid_per_league_w` / `global_w`)**: venció a todos los modelos individuales y al baseline Poisson en **todos los 5 mercados** (`1X2 RPS = 0.19503`, `DNB LL = 0.55236`, `BTTS LL = 0.68183`, `O2.5 LL = 0.67125`, `TotG MAE = 1.28519`, `HomeG MAE = 0.93443`, `AwayG MAE = 0.84351`). Resultados guardados en SQLite.
- [x] **Motor de predicción diario operativo (`Ruta B`)**: ingesta de próximos partidos (`status='scheduled'`) vía ESPN Public API (`ingest_upcoming_fixtures_espn`), soporte `include_scheduled` en `features.py`, y CLI `scripts/predict_football.py` que entrena el Ensemble Híbrido con todo el historial hasta hoy y sella predicciones inmutables en `predictions` (`50` partidos próximos sellados en `model_run_id=11`, `10/10` tests en verde).

### Hito 1.3 — Capa de IA Corporativa (Pilares 2, 4, 5 y 6) *(COMPLETADO — Etapa 1 verificada en la nube \$0)*
- [x] **Pilar 2 (Contratos JSON)**: esquemas Pydantic v2 estrictos (`extra='forbid'`) en `src/core/contracts/schemas.py` (`ContextExtractionResult`, `PreMatchContextBrief`, citas obligatorias y fallbacks deterministas `UNAVAILABLE`/`ABSTAINED_NO_EVIDENCE`).
- [x] **Pilar 5 (Seguridad)**: sanitizador HTML/Unicode, delimitadores `<untrusted_data>`, cuarentena anti-*Prompt Injection* (EN/ES) y validador de URLs en salida en `src/core/security/guardrails.py`.
- [x] **Pilar 6 (FinOps & Routing Cloud-First \$0)**: router multi-proveedor en `src/core/llm/router.py` con cascada `Groq Free (openai/gpt-oss-20b) -> Google AI Studio Free (gemini-3.5-flash-lite) -> OpenRouter (google/gemma-4-26b-a4b-it:free obligatorio) -> Ollama local`, cuotas diarias por proveedor en `llm_usage_logs`, pacing RPM y failover automático ante `429`.
- [x] **Pilar 4 (RAG local con citas y TTL)**: almacén vectorial local (`scikit-learn` + `NumPy` coseno exacto sin DLLs bloqueadas por Windows Smart App Control; compatible con FAISS en Linux) en `src/core/rag/store.py` + ingesta real `FPL API + ESPN News + RSS BBC/ESPN` en `src/sports/football/context.py` y CLI `scripts/enrich_football_context.py` (`77` docs vigentes, `21/21` tests en verde).
- [x] **Prueba en vivo Etapa 1 (`2026-12-02`, 10 partidos reales)**: `15` señales médicas FPL (Escalón A), `2` señales de alto impacto extraídas por LLM (Frenkie de Jong y Jude Bellingham), `7` briefs citados `OK`, `1` `ABSTAINED_NO_EVIDENCE`, `2` fallbacks `UNAVAILABLE`, con failover real en vivo `Groq (429 TPM) -> Google AI Studio (11 OK)` auditado en `llm_usage_logs`.

### Hito 1.4 — Dashboard HTML Interactivo + Operación Diaria Portable (Pilar 7 — Etapa 2 COMPLETADA)
- [x] **Etapa 2 (Motor de Valor, Cuotas \$0 y Dashboard HTML determinista)**: implementado motor matemático multi-deporte de remoción de *vig*, Cuota Justa, *Edge* y *EV* (`src/core/evals/value.py`), ingesta de cuotas \$0 híbrida (`ESPN DraftKings` ilimitado + `The Odds API Free` 500 créd/mes opcional en `src/sports/football/odds.py` y `scripts/ingest_football_odds.py`), y Dashboard interactivo (`src/core/dashboard/`, `output/dashboard/index.html`) con Radar de Valor, 5 mercados completos (11 líneas) y calculadora EV editable en vivo.
- [x] **Etapa 2 (Auditoría día siguiente + TTL)**: implementado `src/core/evals/audit.py` + `sync_finished_scores_espn()` + CLI `scripts/audit_daily.py` (liquida predicciones selladas antes del inicio con verificación anti-*leakage* y purga `context_signals` >30 días post-TTL).
- [x] **Etapa 2 (Orquestación portable `n8n` + Respaldo `Nod`)**: creado orquestador maestro `scripts/run_daily_pipeline.py`, workflow importable `orchestration/n8n/sports_ai_lab_daily_workflow.json` (`README.md`) y guía/plantilla sandbox Escalón D `orchestration/nod/`.
- [x] **Etapa 2B (Cuotas \$0 Sostenibles + Motor de Picks, Gestión de Stake y Validación Post-Partido)**:
  - Integrado **OddsPapi v4** (`GET /v4/odds-by-tournaments?verbosity=3`) como Tier 1 Principal (`pinnacle` + `bet365`, 4 ligas en 1 petición/casa, ~36–50 req/mes de 250 gratis sin tarjeta) con respaldo Tier 2 ESPN y Tier 3 The Odds API en reserva (`100 %` cobertura en partidos pre-partido en las 4 ligas).
  - Implementado motor de **Paper Trading y Gestión de Stake** (`PaperPick` en SQLite, `src/core/evals/picks.py`, `scripts/generate_picks.py`): filtro anti-longshot de 4 compuertas (`EV ≥ +3 %`, `Edge ≥ +2 %`, `Prob ≥ 40 %`, cuota `[1.25–3.50]`), **Kelly Fraccional 0.25x (tope 5 %)** + auditoría paralela **Flat 1.0 u** sobre bankroll abstracto `100 u`, liquidación automática post-partido (`won`/`lost`/`void`/`void_leakage`), CLV, curva SVG de bankroll y tabla de validación por los 5 mercados (`29/29` tests en verde).
- [x] **Etapa 3 (Despliegue Cloud 24/7 \$0 — EN PRODUCCIÓN)**: repositorio público `jrami169/sports-ai-lab`, 5 Secrets cargados, Release móvil `db-latest` activo, workflow `.github/workflows/daily_sports_ai.yml` (`cron 07:00 AM COT`) verificado en verde (`runs/46975153359`, `4m43s` + `deploy-pages` `12s`) y Dashboard público en vivo en `https://jrami169.github.io/sports-ai-lab/` (`31/31` tests en verde).
- [x] **Auditoría 360° y Sprint de Remediación Integral**:
  - **ML / Zero Leakage / Velocidad**: corregido sesgo de truncamiento en expectativas de grilla `penaltyblog` (`np.dot`), calibración por `poisson_deviance` en conteos, preservación de `HT=NaN`, causalidad de `proxy_xG` (solo sobre `has_real_xg == 1`) y descansos/deques multi-jornada en `features.py`, poda de fits GBDT a mercados activos y consolidación de una única corrida `ModelRun` estacional en producción (`ensemble_hybrid_prod`).
  - **Cuotas, Picks y Contabilidad**: rechazo estricto de cuotas inactivas (`<= 1.01`, `active=False`), filtro pre-kickoff obligatorio en `odds.py`/`picks.py`/`generator.py`, deduplicación global de `paper_picks` por `(event_id, market, selection)` respaldada por índice único parcial `uq_paper_pick_active_ems` + migración `user_version=2`, piso real en `min_stake_units`, `market_fair_prob` obligatorio y CLV no-vig contra Pinnacle. Política explícita: Kelly por pick mide confianza y se permite exposición simultánea >100 u entre partidos.
  - **Seguridad IA / RAG / FinOps / UI / CI-CD**: cuarentena ampliada y escape XML de atributos en `<untrusted_data>`, validación `allowed_docs` (`doc_id` + `source_url`), recuperación RAG separada para fuentes médicas estructuradas (`structured_only`), validación HTTP 200 JSON error y `bulk_provider_order` en `FinOpsLlmRouter`, corrección de claves `o25_accuracy`/`o15_accuracy` en Tab 3 y `recalcTable` JS, sanitización de `inputs.days_ahead` + snapshot backup en GitHub Actions y extracción segura `tarfile(filter="data")`. Verificado con `39/39` pruebas `pytest` y limpieza completa de SQLite + `db-latest`.

---

## Fase 2 — Módulo Baloncesto (NBA)
- [ ] Activar `nba.enabled: true` en `config/sports_config.yaml`.
- [ ] Implementar `src/sports/nba/` (`nba_api`, Elo dinámico + Pace + Offensive/Defensive Ratings, XGBoost para ganador, puntos por equipo y totales).
- [ ] Conectar reportes diarios de lesiones NBA al mismo motor LLM/RAG y Dashboard HTML.

---

## Fase 3 — Módulo Tenis (ATP, WTA y Challenger)
- [ ] Activar `tennis.enabled: true` en `config/sports_config.yaml`.
- [ ] Implementar `src/sports/tennis/` (datasets de Jeff Sackmann, Elo/Glicko por superficie, XGBoost + simulación Monte Carlo para ganador, sets, total de games y hándicap de games).
- [ ] Integrar al mismo Dashboard HTML y motor de evaluación diaria.
