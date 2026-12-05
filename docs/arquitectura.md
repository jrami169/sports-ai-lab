# Informe Completo de Arquitectura — Sports AI Lab

> **Estado:** Producción activa (Fase 1 Fútbol MVP · 4 Ligas Europeas)  
> **Presupuesto operativo:** \$0 (fuentes abiertas, SQLite local, GitHub Actions + Releases + Pages, LLM Cloud Free Tier + Ollama local)  
> **Verificación automatizada:** 56 pruebas unitarias y de integración (`pytest`)  
> **URL pública (Dashboard):** `https://jrami169.github.io/sports-ai-lab/`

Este documento describe la arquitectura completa y vigente de **Sports AI Lab**: separación núcleo multi-deporte vs. módulos deportivos, los **7 Pilares de Ingeniería de IA Corporativa**, esquema SQLite de **13 tablas**, motor de ML y calibración IPF `7×7`, motor de valor/picks/combinadas, capa contextual LLM/RAG segura, arquitectura del Dashboard HTML autónomo y despliegue automatizado `$0` en la nube.

---

## 1. Principios e Invariantes de Arquitectura

1. **Multi-deporte desde el día 1 (`src/core/` vs. `src/sports/`)**: `src/core/` **nunca** importa módulos específicos de un deporte. Toda la infraestructura (base de datos, contratos JSON, router FinOps, RAG, guardrails, motor de valor/picks/combinadas, auditoría y dashboard) opera sobre abstracciones genéricas (`Sport`, `League`, `Participant`, `Event`, `Prediction`, `PaperPick`, `PaperCombo`).
2. **Separación estricta ML vs. LLM (Pilar 1)**: las probabilidades, cuotas justas, *Edge*, *EV*, stakes Kelly y matriz correlacionada `7×7` provienen **exclusivamente** de modelos estadísticos y de Machine Learning (**Escalón A**). Ningún LLM genera ni modifica probabilidades.
3. **Escalera de complejidad (`A → B → C → D`)**: código determinista/ML (**A**) → extracción JSON con Pydantic (**B**) → RAG local citado con TTL (**C**) → agente de navegador en sandbox solo como respaldo controlado (**D**).
4. **Cero fuga temporal (*Zero Data Leakage*)**:
   - Features estrictamente causales (`before_date` / `shift`), prohibido `train_test_split` aleatorio.
   - Cuotas filtradas pre-kickoff (`recorded_at_utc <= event_datetime_utc`).
   - Predicciones, picks simples (`paper_picks`) y combinadas (`paper_combos`) inmutables antes del pitazo inicial; cualquier registro con timestamp posterior al inicio se marca `void_leakage` (PnL `0.00 u`).
5. **Presupuesto \$0 sostenible**: cero servicios pagos, cero tarjetas de crédito, control explícito de cuotas diarias de APIs y degradación controlada si un proveedor externo falla.

---

## 2. Arquitectura General del Sistema

```mermaid
flowchart TB
    subgraph SRC["Fuentes de Datos Gratuitas ($0)"]
        D1["Resultados y Stats\nDataHub + Open-Matchday + Understat/HF"]
        D2["Fixtures, Marcadores y Escudos 500px\nESPN Public API"]
        D3["Cuotas Pre-Partido y Cierre CLV\nOddsPapi v4 (Pinnacle/Bet365) + ESPN DK"]
        D4["Contexto y Bajas\nFPL API + ESPN News + RSS BBC/ESPN"]
    end

    subgraph PIPE["Pipeline Diario Determinista y Capa IA"]
        P1["1. Auditoría Post-Partido\nscripts/audit_daily.py\n[Escalón A]"]
        P2["2. Ingesta Fixtures + Escudos + Elo\nscripts/ingest_football.py\n[Escalón A]"]
        P3["3. Ingesta Cuotas Pre-Kickoff\nscripts/ingest_football_odds.py\n[Escalón A]"]
        P4["4. Ensemble Híbrido + Matriz IPF 7x7\nscripts/predict_football.py\n[Escalón A]"]
        P5["5. Guardrails + RAG TTL + LLM JSON\nscripts/enrich_football_context.py\n[Escalones A/B/C · Pilares 2, 4, 5, 6]"]
        P6["6. Motor Picks 1+3 y Combinadas Dobles\nscripts/generate_picks.py\n[Escalón A]"]
        P7["7. Análisis Editorial Opcional\nscripts/generate_pick_analyses.py\n[Escalón A + B opcional]"]
        P8["8. Generador Dashboard HTML Autónomo\nscripts/build_dashboard.py\n[Escalón A]"]
    end

    DB[("SQLite WAL\ndata/db/sports_ai_lab.db\n13 tablas")]
    RAG[("RAG Vector Store Local\ndata/rag_store/\nTF-IDF/Hashing + Coseno + TTL")]
    GH["GitHub Actions + Release db-latest\n+ GitHub Pages (24/7 $0)"]
    UI["Dashboard HTML Interactivo\noutput/dashboard/index.html"]

    D1 --> P2
    D2 --> P1
    D2 --> P2
    D3 --> P3
    D4 --> P5

    P1 --> DB
    P2 --> DB
    P3 --> DB
    DB --> P4 --> DB
    P5 --> RAG --> P5 --> DB
    DB --> P6 --> DB
    DB --> P7 --> DB
    DB --> P8 --> UI
    DB <--> GH
    UI --> GH
```

---

## 3. Mapa de Carpetas y Módulos del Repositorio

```text
sports_ai_lab/
├── AGENTS.md                                  # Reglas permanentes de ingeniería para sesiones IA
├── README.md                                  # Introducción y mapa documental
├── requirements.txt                           # Dependencias Python ($0)
├── config/
│   └── sports_config.yaml                     # Configuración declarativa: ligas, mercados, LLM, RAG, cuotas y staking
├── .github/workflows/
│   ├── daily_sports_ai.yml                    # Pipeline diario automático (12:00 UTC / 07:00 COT) + Pages
│   └── closing_odds_clv.yml                   # Captura CLV pre-kickoff (4 ventanas europeas con FinOps guard)
├── docs/
│   ├── arquitectura.md                        # Este informe completo de arquitectura
│   ├── requisitos.md                          # Especificación SRS v1.0
│   ├── roadmap.md                             # Historial vivo de hitos y estado de producción
│   ├── despliegue_cloud_github.md             # Guía operativa de GitHub Actions, Releases y Pages
│   ├── deep_research_modelos.md               # Investigación multi-deporte (Fútbol, NBA, Tenis)
│   └── deep_research_futbol_mvp.md            # Investigación de mercados y variables de Fútbol MVP
├── src/
│   ├── core/                                  # NÚCLEO MULTI-DEPORTE (0 imports de src/sports/)
│   │   ├── config.py                          # Carga YAML + variables de entorno (.env)
│   │   ├── db/
│   │   │   ├── models.py                      # 13 modelos ORM SQLAlchemy 2.0
│   │   │   ├── session.py                     # Motor SQLite WAL, FK ON y migraciones idempotentes (user_version=3)
│   │   │   └── repository.py                  # Seed de catálogo, resolución de participantes y upsert masivo
│   │   ├── contracts/
│   │   │   └── schemas.py                     # Contratos Pydantic v2 estrictos (extra='forbid') y fallbacks
│   │   ├── llm/
│   │   │   └── router.py                      # Router FinOps Cloud-First $0 (Groq -> Gemini -> OpenRouter -> Ollama)
│   │   ├── rag/
│   │   │   └── store.py                       # Vector store local con citas obligatorias y purga TTL (72h)
│   │   ├── security/
│   │   │   └── guardrails.py                  # Sanitización HTML/Unicode, <untrusted_data> y anti-Prompt Injection
│   │   ├── evals/
│   │   │   ├── metrics.py                     # RPS, Brier, Log-Loss, Accuracy, MAE, RMSE, Deviance Poisson, ECE
│   │   │   ├── walk_forward.py                # Motor genérico de backtesting cronológico walk-forward
│   │   │   ├── value.py                       # Remoción proporcional de vig, Cuota Justa, Edge y EV
│   │   │   ├── score_matrix.py                # Matriz IPF 7x7, evaluador SGP correlacionado y optimizador SGP por partido
│   │   │   ├── picks.py                       # Filtro 4 compuertas, Kelly 1..5 u, picks 1+3 sin solape, PaperCombo y rendimiento
│   │   │   ├── pick_narrative.py              # Fact-Sheet determinista + análisis editorial opcional del pick
│   │   │   └── audit.py                       # Auditoría post-partido de predicciones selladas y purga de señales
│   │   └── dashboard/
│   │       ├── generator.py                   # Agregador determinista SQLite -> contexto Jinja2 + JSON seguro
│   │       └── templates/dashboard.html.j2    # App HTML/CSS/JS autónoma (tema oscuro/claro, escudos, combinador, rendimiento)
│   └── sports/
│       ├── football/                          # FASE 1 (ACTIVA EN PRODUCCIÓN)
│       │   ├── team_mapping.py                # Catálogo canónico de clubes y alias entre fuentes
│       │   ├── ingest.py                      # DataHub, Open-Matchday, Understat/HF, Elo local, ESPN fixtures y escudos 500px
│       │   ├── odds.py                        # OddsPapi v4 (Pinnacle/Bet365), ESPN DraftKings y The Odds API (reserva)
│       │   ├── features.py                    # 160 features leakage-safe en 9 familias + perfiles por mercado
│       │   ├── models.py                      # Modelos estadísticos (penaltyblog) + GBDT tuneados con Optuna
│       │   ├── predict.py                     # Entrenamiento producción Ensemble Híbrido + sellado matriz 7x7
│       │   └── context.py                     # Ingesta FPL API + ESPN News + RSS + extracción LLM/RAG
│       ├── nba/                               # FASE 2 (estructura preparada, enabled: false)
│       └── tennis/                            # FASE 3 (estructura preparada, enabled: false)
├── scripts/                                   # 14 CLIs modulares e idempotentes
├── orchestration/
│   ├── n8n/                                   # Workflow importable local (.json) + README
│   └── nod/                                   # Plantilla y sandbox controlado (Escalón D)
└── tests/                                     # 6 suites pytest (56 pruebas verificadas)
```

---

## 4. Base de Datos Relacional SQLite (13 Tablas)

Gestionada con **SQLAlchemy 2.0**, `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA synchronous=NORMAL` y migraciones idempotentes (`PRAGMA user_version = 3`) en `src/core/db/session.py`. El diseño está preparado para migrar a PostgreSQL cambiando únicamente `DATABASE_URL`.

```mermaid
erDiagram
    SPORTS ||--o{ LEAGUES : contains
    SPORTS ||--o{ PARTICIPANTS : has
    SPORTS ||--o{ MODEL_RUNS : trains
    SPORTS ||--o{ PAPER_COMBOS : seals
    PARTICIPANTS ||--o{ PARTICIPANT_ALIASES : mapped_by
    LEAGUES ||--o{ EVENTS : schedules
    PARTICIPANTS ||--o{ EVENTS : home_side
    PARTICIPANTS ||--o{ EVENTS : away_side
    EVENTS ||--o{ EVENT_STATS : records
    EVENTS ||--o{ CONTEXT_SIGNALS : enriches
    EVENTS ||--o{ PREDICTIONS : forecasts
    EVENTS ||--o{ PAPER_PICKS : evaluated_in
    EVENTS ||--o{ LLM_USAGE_LOGS : tracks
    MODEL_RUNS ||--o{ PREDICTIONS : produces
    MODEL_RUNS ||--o{ EVAL_METRICS : measured_by
    MODEL_RUNS ||--o{ PAPER_PICKS : generates
    MODEL_RUNS ||--o{ PAPER_COMBOS : generates
```

| # | Tabla | Propósito y garantías clave |
|---|---|---|
| 1 | `sports` | Catálogo maestro (`football`, `nba`, `tennis`). |
| 2 | `leagues` | Competiciones y slugs externos (`espn_slug`, `understat_name`, `datahub_slug`, etc.) en `metadata_json`. |
| 3 | `participants` | Equipos o jugadores con nombre canónico y `metadata_json` (`logo_url` 500×500 de ESPN, `espn_team_id`). |
| 4 | `participant_aliases` | Resolución única `(source, alias_name)` entre DataHub, Open-Matchday, Understat, ESPN y OddsPapi. |
| 5 | `events` | Partidos (`scheduled` / `finished`), fecha, `event_datetime_utc`, marcadores FT/HT e IDs externos. |
| 6 | `event_stats` | Métricas numéricas tipadas por `(event_id, side, metric_name, source)`: stats de partido, `xG`/`npxG`/`PPDA`/`deep`, `elo_pre` y cuotas `odds_*` con `recorded_at_utc` para filtro pre-kickoff. |
| 7 | `context_signals` | Señales médicas FPL (Escalón A), alertas LLM (Escalón B), briefs RAG (Escalón C) y análisis editoriales (`pick_analysis_card`) con `expires_at_utc` (TTL) y `source_url`. |
| 8 | `model_runs` | Trazabilidad de corridas `backtest` y `production` (versión, ventana histórica, hiperparámetros). |
| 9 | `predictions` | Pronósticos inmutables por `(event_id, model_run_id, market)`: `1x2`, `double_chance`, `dnb`, `btts`, `total_goals`, `home_goals`, `away_goals` y `score_matrix` (`7×7`). |
| 10 | `eval_metrics` | Auditoría post-partido y walk-forward (`rps`, `brier`, `log_loss`, `accuracy`, `mae`, `rmse`, `poisson_deviance`). |
| 11 | `llm_usage_logs` | Auditoría FinOps de cada llamada LLM (`provider`, `model_name`, tokens entrada/salida, latencia ms, estado). |
| 12 | `paper_picks` | Picks simples sellados pre-partido con índice único parcial `uq_paper_pick_active_ems` (`WHERE status != 'void_leakage'`), cuota de apertura, `closing_odds` + `closing_fair_prob` para CLV real, modulación contextual, stake Kelly/Flat y PnL liquidado. |
| 13 | `paper_combos` | Combinadas dobles selladas pre-partido (`parlay_2`, cuotas reales de mercado) con `combo_key` único, `earliest_kickoff_utc` anti-fuga, `legs_json`, stake Kelly/Flat y liquidación automática integrada al balance general. |

---

## 5. Motor Estadístico, Machine Learning y Calibración (Escalón A)

### 5.1 Ingeniería de Variables (`src/sports/football/features.py`)
- **160 features estrictamente causales** organizadas en 9 familias (forma general y por localía en ventanas rodantes, goles/tiros/xG, `proxy_xG` entrenado solo sobre `has_real_xg == 1`, diferenciales Elo pre-partido, descansos multi-jornada, H2H, disciplina/ritmo y contexto de liga).
- Selección por perfiles `MARKET_FEATURE_SETS` para evitar ruido en mercados de goles vs. resultado.

### 5.2 Ensemble Híbrido de Producción (`src/sports/football/models.py` y `predict.py`)
- **Ventana ganadora (validada en backtest walk-forward `N = 4.338` partidos)**: ventana expansiva histórica completa desde `2015-16` (superó a ventanas deslizantes de 2/3/5 años y *time-decay* puro).
- **Arquitectura híbrida**:
  - **Modelos estadísticos por liga (`penaltyblog`)**: `Bivariate Poisson` y `Dixon-Coles` (`xi = 0.0010`, `max_history_days = 1460`, con *shrinkage* bayesiano `min_team_matches = 20` para equipos recién ascendidos).
  - **Modelos GBDT (Global y Blend por liga)**: `LightGBM`, `CatBoost` y `XGBoost`, con hiperparámetros optimizados por **Optuna TPE + Early Stopping** en `scripts/tune_football_models.py` y promovidos solo tras validar mejora en holdout intocable (`2025-26..2026-27`, `N = 1.944`) y reducción de MAE contra Pinnacle.
- **Pesos de producción (`PRODUCTION_ENSEMBLE_WEIGHTS`)**:

| Mercado | Estadísticos por liga (`BP` / `DC`) | GBDT (`LGBM` / `CatBoost` / `XGBoost`) |
|---|---|---|
| `1x2` | `4.7 %` (`BP`) | `95.3 %` (`CB blend 37.8%`, `CB glob 32.3%`, `XGB 15.7%`, `LGBM 9.5%`) |
| `btts` | `33.6 %` (`DC`) | `66.4 %` (`LGBM glob 43.2%`, `LGBM blend 23.2%`) |
| `over_under` (`1.5 / 2.5 / 3.5`) | `31.5 %` (`BP 16.2%`, `DC 15.3%`) | `68.5 %` (`XGB 21.6%`, `LGBM 29.1%`, `CB 17.8%`) |
| `total_goals` (esperados) | `28.4 %` (`BP 17.7%`, `DC 10.7%`) | `71.6 %` (`CB 27.6%`, `LGBM 24.5%`, `XGB 19.5%`) |
| `home_goals` | `20.3 %` (`BP 12.7%`, `DC 7.6%`) | `79.7 %` (`CB 45.7%`, `LGBM 25.2%`, `XGB 8.8%`) |
| `away_goals` | `16.5 %` (`BP 11.9%`, `DC 4.6%`) | `83.5 %` (`LGBM 39.7%`, `CB 43.8%`) |

- **Mercados derivados coherentes**: `dnb` (`derive_dnb_from_1x2`) y `double_chance` (`1X`, `12`, `X2`).

### 5.3 Matriz de Marcadores IPF `7×7` y Combinador SGP (`src/core/evals/score_matrix.py`)
- `calibrate_score_matrix_ipf()` proyecta iterativamente la distribución bivariada base sobre las marginales exactas del Ensemble (`1X2`, `BTTS`, bandas disjuntas de goles totales `<=1`, `==2`, `==3`, `>=4`).
- `evaluate_sgp_combo()` calcula la **probabilidad conjunta exacta correlacionada** de cualquier combinación dentro del mismo partido (sin multiplicar probabilidades independientes de forma errónea), detecta contradicciones (`0%`) y redundancias lógicas, y entrega marcadores ganadores y de riesgo.
- `suggest_best_value_sgp_pick()` proyecta una segunda matriz IPF `7×7` sobre el consenso **sin vig** del mercado (con cotas exactas de Fréchet) para identificar la mejor combinada de 2 selecciones por partido optimizando `joint_prob^1.8 × fair_ev` dentro de la banda jugable `45 %–78 %` (`edge ≥ +3 %`, `fair_ev ≥ +5 %`). Devuelve `None` si no existe ventaja real.

---

## 6. Motor de Valor, Gestión de Stake, Picks y Rendimiento

### 6.1 Ingesta de Cuotas `$0` y CLV Pre-Kickoff (`src/sports/football/odds.py`, `src/core/evals/value.py`)
- **Tier 1 (Principal)**: **OddsPapi v4** (`pinnacle` + `bet365`, 4 ligas en 1 sola petición por casa, incluyendo `double_chance` vía `marketId 101902` sin costo adicional).
- **Tier 2 (Respaldo ilimitado)**: **ESPN DraftKings** (`1X2` + línea principal de goles).
- **Tier 3 (Reserva apagada por defecto)**: **The Odds API Free**.
- **Remoción de margen (*vig*)**: `remove_vig_proportional()` con `target_sum = 1.0` en mercados excluyentes y `target_sum = 2.0` en Doble Oportunidad (`1X/12/X2`).
- **CLV real**: el workflow `closing_odds_clv.yml` ejecuta `scripts/capture_closing_odds.py` en 4 ventanas europeas (`11:00`, `13:45`, `17:00`, `19:15 UTC`) con *FinOps guard* (`0` peticiones si no hay picks pendientes en los próximos 180 min) actualizando únicamente `closing_odds` y `closing_fair_prob` pre-kickoff.

### 6.2 Selección de Picks, Control de Sobreposición y Combinadas (`src/core/evals/picks.py`)
- **4 Compuertas Anti-Longshot**: `EV ≥ +3.0 %`, `Edge ≥ +2.0 %`, `Prob. Modelo ≥ 40.0 %` y cuota en `[1.25, 3.50]`.
- **Gestión de Stake Dual**:
  - **Stake Dinámico (Kelly Fraccional `0.25x`, tope `5 %`)**: expresado en unidades enteras `1..5 u` (`1 u = 1 %` del bankroll base `100 u`), modulado deterministamente a la baja (`-10 %`, `-25 %`, `-40 %`) ante bajas confirmadas `MEDIUM`/`HIGH`/`CRITICAL` en `context_signals`.
  - **Auditoría paralela Flat (`1.0 u`)**: mide calidad pura de selección independiente del tamaño de stake.
- **Regla `1 + 3` sin sobreposición (`select_non_overlapping_event_picks`)**: máximo `1` Pick Principal + `3` Secundarios (`max_picks_per_event: 4`), descartando familias duplicadas (ej. `-1.5` vs `-2.5`, `1X2` vs `DNB`) o contención lógica exacta en la matriz `7×7`, eligiendo el mejor por `stake_kelly` y `p^1.5 × EV × contexto`.
- **Combinadas Dobles Multi-Partido (`build_suggested_parlays` y `PaperCombo`)**:
  - Estrictamente **máximo 2 partidos** por combinada (`n_legs == 2`, eventos independientes), generando hasta `15` opciones diversificadas en el dashboard y sellando hasta `3` dobles óptimas por día en `paper_combos`.
  - **Liquidación e integración al balance**: `settle_paper_combos()` liquida cada doble al finalizar ambos partidos (tratando piernas DNB empatadas como cuota `1.00`), y `summarize_paper_trading()` integra simples + combinadas en el balance general, en las 4 clasificaciones (`Global`, `Principales`, `Secundarios`, `Combinadas`) y en cortes **Totalizado** y **Por Mes** (`by_period["all"]`, `by_period["YYYY-MM"]`).

---

## 7. Capa de IA Corporativa (Pilares 2, 4, 5 y 6)

| Pilar | Módulo | Implementación real en producción |
|---|---|---|
| **Pilar 2 — Contratos JSON** | `src/core/contracts/schemas.py` | Contratos Pydantic v2 con `extra='forbid'`, `temperature=0.0` y fallbacks deterministas (`OK`, `ABSTAINED_NO_EVIDENCE`, `UNAVAILABLE`, `REJECTED_SECURITY`): `ContextExtractionResult`, `PreMatchContextBrief` y `PickAnalysisCard`. |
| **Pilar 4 — RAG Local con TTL** | `src/core/rag/store.py` | Índice vectorial local (`sklearn_hashing_ngram` + `numpy_exact` coseno, 100 % portable en Windows/Linux sin DLLs bloqueadas), citas obligatorias verificadas contra `allowed_docs` (`doc_id` + `source_url`), recuperación separada para partes médicos estructurados (`structured_only`) y TTL de `72 h` con purga automática. |
| **Pilar 5 — Seguridad IA** | `src/core/security/guardrails.py` | Sanitización HTML/Unicode, aislamiento con `<untrusted_data>` y escape XML de atributos, cuarentena anti-*Prompt Injection* (ES/EN) y lista blanca de esquemas/dominios en URLs de salida y escudos. |
| **Pilar 6 — FinOps & Routing** | `src/core/llm/router.py` | Cascada **Cloud-First \$0**: `Groq (openai/gpt-oss-20b, 200/día)` → `Google AI Studio (gemini-3.5-flash-lite, 30/día)` → `OpenRouter (google/gemma-4-26b-a4b-it:free, 40/día)` → `Ollama local (gemma4:e4b)`, con pacing RPM (`2.0 s`), failover automático ante `429` o JSON de error HTTP 200 y bitácora completa en `llm_usage_logs`. |

---

## 8. Dashboard HTML Interactivo (`src/core/dashboard/`)

Renderizado de forma determinista desde SQLite mediante **Jinja2** (`autoescape=True` contra XSS) hacia un único archivo autónomo `output/dashboard/index.html` (funciona 100 % offline, con modo oscuro/claro persistente).

- **Vista 1 — Partidos (3 columnas tipo Sofascore)**:
  - Filtros de calendario, liga y búsqueda global (equipos, ligas y jugadores lesionados).
  - Escudos oficiales `500×500 PNG` de ESPN con fallback automático al monograma.
  - Panel de detalle con modos **Vista paralela / Ampliar / Cerrar**, tarjeta **Pick Principal + Secundarios**, acordeón opcional de análisis editorial (copiable para Telegram/WhatsApp), tarjeta **Combinada Sugerida del Partido (SGP)** con botón 1-clic al Combinador, calculadora editable en vivo de **6 mercados** y pestaña de **Novedades y Bajas**.
- **Vista 2 — Picks y Stake**:
  - 4 tarjetas superiores de balance (`Global`, `Principales`, `Secundarios`, `Combinadas`).
  - Panel **Combinadas Sugeridas** con selector de modo (**Dobles 2 Partidos** y **Por Partido · Bet Builder**) y expansión *Ver todas*.
  - Feed de picks agrupado por liga y ordenado por `Stake ↓ → Hora ↑`, más rail lateral de exposición por liga y nivel de confianza.
- **Vista 3 — Combinador (3 columnas)**:
  - Columna 1: selector visual filtrable/buscable de partidos con escudos y etiquetas (`★ Stake`, `⚡ SGP`, `✓ Boleto`).
  - Columna 2: armador interactivo con chip **`⚡ Óptima`** + `★ Pick`, cuotas/probabilidades en vivo, soporte DNB y evaluación correlacionada IPF `7×7` en JavaScript.
  - Columna 3: **Tu Boleto** con guía de 3 pasos, edición de cuotas por pierna o cuota total, veredicto claro en español (`VALOR` / `MARGINAL` / `SIN VALOR`), stake conservador y botón de copiado.
- **Vista 4 — Rendimiento y Validación**:
  - Selector de periodo **Totalizado / Por Mes** que recalcula al instante Scoreboard, gráfica SVG de bankroll (Stake Dinámico, Solo Principales y Stake Fijo 1u), desglose *Por Tipo y Liga* (incluyendo `Combinadas`), *Por Mercado*, *Confianza y Cuotas*, *Historial Liquidado* y *Calibración Estadística de los 5 mercados*.
- **Vista 5 — Comparación de Modelos**: tablas históricas del backtest *walk-forward* por liga y global + métricas FinOps LLM.

---

## 9. Orquestación y Operación 24/7 en Producción (`$0`)

```mermaid
sequenceDiagram
    participant CRON as GitHub Actions Cron
    participant REL as GitHub Release (db-latest)
    participant PIPE as run_daily_pipeline.py
    participant APIS as APIs $0 (ESPN/OddsPapi/FPL/LLM)
    participant PAGES as GitHub Pages

    CRON->>REL: Descarga sports_ai_lab.db.gz + rag_store.tar.gz
    Note over CRON,REL: Guarda copia sports_ai_lab.prev.db.gz (respaldo)
    CRON->>PIPE: 1. audit_daily (marcadores + liquidación picks/combos + purga TTL)
    PIPE->>APIS: 2. ingest_football (fixtures + escudos ESPN + Elo)
    PIPE->>APIS: 3. ingest_football_odds (OddsPapi Pinnacle/Bet365 + ESPN)
    PIPE->>PIPE: 4. predict_football (Ensemble Híbrido + matriz IPF 7x7)
    PIPE->>APIS: 5. enrich_football_context (FPL/RSS + RAG + LLM, no crítico)
    PIPE->>PIPE: 6. generate_picks (picks 1+3 sin solape + PaperCombo dobles)
    PIPE->>APIS: 7. generate_pick_analyses (editorial opcional, no crítico)
    PIPE->>PIPE: 8. build_dashboard (output/dashboard/index.html)
    CRON->>REL: Empaqueta y sube db.gz + prev.db.gz + rag_store.tar.gz
    CRON->>PAGES: Publica Dashboard HTML actualizado
```

- **Control de concurrencia**: tanto `daily_sports_ai.yml` como `closing_odds_clv.yml` comparten `concurrency.group: daily-sports-ai-pipeline` (`cancel-in-progress: false`), eliminando condiciones de carrera sobre el snapshot `db-latest`.
- **Portabilidad local**: el mismo orquestador `scripts/run_daily_pipeline.py` funciona en local por CLI o importando `orchestration/n8n/sports_ai_lab_daily_workflow.json` en **n8n**, con `orchestration/nod/` listo como respaldo Escalón D.

---

## 10. Matriz de Pruebas y Extensión a Fases 2 y 3

### Suite de Verificación (`56 passed`)
| Archivo de pruebas | Cobertura principal |
|---|---|
| `tests/test_db_and_ingest.py` | Esquema SQLite, normalización de alias, idempotencia de ingesta y Elo causal. |
| `tests/test_features_and_evals.py` | Cero fuga temporal en features, descansos multi-jornada, `proxy_xG`, métricas y *walk-forward*. |
| `tests/test_corporate_ai_pillars.py` | Contratos Pydantic, guardrails anti-*Prompt Injection*, RAG con citas/TTL y failover del router FinOps. |
| `tests/test_score_matrix_and_combos.py` | Calibración IPF `7×7`, correlación exacta SGP, contradicciones/redundancias y optimizador `suggest_best_value_sgp_pick`. |
| `tests/test_pick_narrative.py` | Fact-Sheet determinista sin fuga temporal, contrato `PickAnalysisCard` y fallback sin LLM. |
| `tests/test_dashboard_and_audit.py` | Auditoría post-partido, anti-leakage, CLV, picks `1+3` sin solape, dobles `n_legs=2`, `PaperCombo`, escudos seguros, balances mensuales/totalizados y render XSS-safe del Dashboard. |

### Cómo enchufar Fase 2 (NBA) y Fase 3 (Tenis)
1. Activar `enabled: true` en `config/sports_config.yaml` para `nba` o `tennis`.
2. Implementar el plugin bajo `src/sports/nba/` o `src/sports/tennis/` con la misma interfaz (`ingest.py`, `features.py`, `models.py`, `predict.py`, `odds.py`, `context.py`).
3. Reutilizar sin reescribir: las 13 tablas SQLite, `src/core/contracts/`, `src/core/llm/`, `src/core/rag/`, `src/core/security/`, `src/core/evals/` y el Dashboard HTML multi-deporte.
