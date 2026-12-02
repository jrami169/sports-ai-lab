# Arquitectura del Sistema — Sports AI Lab

Este documento define la estructura de carpetas, la separación entre **núcleo multi-deporte** y **módulos por deporte**, el mapa de los **7 Pilares de IA Corporativa (Escalera A → B → C → D)** y el diseño de la base de datos **SQLite** escalable.

---

## 1. Estructura de Carpetas

```text
sports_ai_lab/
├── AGENTS.md                        # Contexto y reglas permanentes para todos los chats
├── README.md                        # Guía principal del proyecto
├── .env.example                     # Plantilla de variables locales (copiar a .env)
├── .gitignore                       # Protege .env, SQLite, cachés y salidas locales
├── requirements.txt                 # Dependencias Python ($0) agrupadas por etapa
│
├── config/
│   └── sports_config.yaml           # Ligas habilitadas, mercados y reglas de routing LLM
│
├── docs/
│   ├── requisitos.md                # SRS v1.0 (alcance, RF, RNF y restricciones)
│   ├── deep_research_modelos.md     # Librerías y modelos base de GitHub (Fútbol, NBA, Tenis)
│   ├── arquitectura.md              # Este documento (carpetas, pilares y esquema SQL)
│   └── roadmap.md                   # Plan paso a paso con estado de cada hito
│
├── src/
│   ├── core/                        # NÚCLEO COMPARTIDO MULTI-DEPORTE
│   │   ├── db/                      # Esquema SQLAlchemy/SQLite, sesiones y repositorios
│   │   ├── contracts/               # Contratos Pydantic + JSON Schema (Pilar 2)
│   │   ├── llm/                     # Ollama local + Gemini Free Tier + FinOps Routing (Pilar 6)
│   │   ├── rag/                     # Embeddings locales, índice con TTL y citas (Pilar 4)
│   │   ├── security/                # Aislamiento untrusted data y anti Prompt Injection (Pilar 5)
│   │   ├── evals/                   # Walk-forward backtesting, Brier/Log-Loss/MAE (Pilar 3)
│   │   └── dashboard/               # Generador determinista del Dashboard HTML interactivo
│   │
│   └── sports/                      # PLUGINS POR DEPORTE (misma interfaz)
│       ├── football/                # Fase 1 (MVP): 4 ligas, 1X2, goles, xG, córners
│       ├── nba/                     # Fase 2: nba_api, Elo/Pace, ganador y puntos
│       └── tennis/                  # Fase 3: Sackmann ATP/WTA/Challenger, sets/games
│
├── orchestration/                   # Automatización diaria (Pilar 7)
│   ├── n8n/                         # Flujos exportados (.json)
│   └── nod/                         # Tareas controladas de navegador en sandbox
│
├── data/                            # Datos locales (excluidos de Git)
│   ├── raw/                         # Descargas crudas / cachés por fuente
│   ├── db/                          # Base SQLite (sports_ai_lab.db)
│   └── rag_store/                   # Índice vectorial local (FAISS/Chroma)
│
├── output/
│   └── dashboard/                   # Dashboard HTML interactivo diario
│
├── scripts/                         # Comandos CLI (init_db.py, ingest_football.py, etc.)
└── tests/                           # Pruebas unitarias, anti-fuga temporal y seguridad
```

### Regla de Oro de Escalabilidad Multi-Deporte
- **`src/core/` nunca importa nada específico de un deporte.** Solo habla de conceptos genéricos: `Sport`, `League`, `Participant` (equipo o jugador), `Event`, `Prediction`, `ContextSignal`, `EvalMetric`.
- **`src/sports/<deporte>/`** implementa siempre el mismo contrato de 4 responsabilidades:
  1. `ingest.py` — descarga resultados, fixtures y estadísticas crudas.
  2. `features.py` — construye variables históricas sin fuga temporal (*leakage-safe*).
  3. `models.py` — entrena/ejecuta los modelos base + ensamble del deporte.
  4. `context.py` — reglas de noticias/lesiones específicas del deporte.
- Así, cuando pasemos de **Fútbol** a **NBA** y **Tenis**, no se reescribe la base de datos, ni el motor de *evals*, ni el dashboard, ni n8n.

---

## 2. Flujo Diario y Escalera de Complejidad (Pilar 1)

```mermaid
flowchart TB
    S1["1. Ingesta diaria + SQLite + Features\n[A: Código Python]"] --> S2["2. Modelos Base + Ensemble\n(Dixon-Coles, XGBoost, NegBin)\n[A: Estadística / ML]"]
    S1 --> S3["3. Noticias y Partes Médicos\n(Extracción JSON estricto)\n[B: Prompt + Pydantic]"]
    S3 --> SEC["Guardia Untrusted Data\n(Anti Prompt Injection)\n[Pilar 5]"]
    SEC --> S4["4. Base Documental Local con TTL\n(Resumen previo con citas)\n[C: RAG]"]
    S5["5. Respaldo Web Dinámico\n(Solo si falla scraper)\n[D: Agente Nod]"] -.->|Fallback controlado| S3
    S2 --> DB[("SQLite Local\nsports_ai_lab.db")]
    S4 --> DB
    DB --> S6["6. Auditoría Día Siguiente\n(Brier, Log-Loss, MAE)\n[A: Evals Walk-Forward]"]
    DB --> S7["7. Dashboard HTML Local\n[A: Render Determinista]"]
```

---

## 3. Diseño Preliminar de Base de Datos SQLite (Multi-Deporte)

Usamos **SQLite** (en modo `WAL` con `PRAGMA foreign_keys = ON`) a través de **SQLAlchemy 2.0**, lo que da costo \$0, cero servidores, excelente velocidad local y migración directa a PostgreSQL si algún día escala a la nube.

```mermaid
erDiagram
    SPORTS ||--o{ LEAGUES : contains
    SPORTS ||--o{ PARTICIPANTS : has
    LEAGUES ||--o{ EVENTS : schedules
    PARTICIPANTS ||--o{ EVENTS : home_or_p1
    PARTICIPANTS ||--o{ EVENTS : away_or_p2
    EVENTS ||--o{ EVENT_STATS : records
    EVENTS ||--o{ CONTEXT_SIGNALS : enriches
    EVENTS ||--o{ PREDICTIONS : forecasts
    MODEL_RUNS ||--o{ PREDICTIONS : produces
    MODEL_RUNS ||--o{ EVAL_METRICS : evaluated_by
    EVENTS ||--o{ LLM_USAGE_LOGS : tracks
```

### Tablas Clave (10 tablas limpias)
| Tabla | Qué guarda | Por qué sirve para los 3 deportes |
|---|---|---|
| `sports` | `football`, `nba`, `tennis` | Catálogo maestro de deportes. |
| `leagues` | `Premier League`, `LaLiga`, `Bundesliga`, `Serie A`, `NBA`, `ATP`, `WTA`, `Challenger` | Ligas/circuitos con códigos externos (`E0`, `SP1`, etc.). |
| `participants` & `participant_aliases` | Equipos (Fútbol/NBA) o Jugadores (Tenis) + tabla de alias por fuente | Resuelve diferencias de nombres entre DataHub, Open-Matchday, Understat, etc. |
| `events` | Partido: `event_date`, `event_datetime_utc`, `season`, `home_id`, `away_id`, `status`, `home_score`, `away_score`, `ht_*`, `metadata_json` | Estructura común para todo enfrentamiento 1 vs 1 o equipo vs equipo. |
| `event_stats` | Métricas tipadas (`side`, `category`, `metric_name`, `metric_value`, `source`) — ej. `xg`, `npxg`, `ppda`, `deep`, `elo_pre`, `shots`, `pace`, `aces` | Modelo extensible llave-valor tipado: agregar métricas de NBA o Tenis no obliga a alterar columnas. |
| `context_signals` | Señales extraídas por LLM (`signal_type`, `impact_level`, `summary`, `source_url`, `extracted_at_utc`, `expires_at_utc`, `raw_json`) | Validadas con Pydantic + TTL para RAG y auditoría de fuentes. |
| `model_runs` | Versión del modelo, parámetros, ventana de entrenamiento, fecha de ejecución | Trazabilidad total para reproducibilidad y comparación entre versiones. |
| `predictions` | `event_id`, `model_run_id`, `market` (`1x2`, `dnb`, `btts`, `total_goals`, `team_goals`, etc.), `prediction_json`, `created_at_utc` | **Inmutable antes del inicio del partido** (regla anti-fuga temporal). |
| `eval_metrics` & `llm_usage_logs` | Métricas de desempeño real (RPS, Brier, Log-Loss, MAE) + registro FinOps (proveedor Ollama/Gemini, tokens, latencia, estado) | Alimentan directamente la auditoría del Dashboard HTML y el Pilar 6 (FinOps). |
