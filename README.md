# Sports AI Lab — Sistema Multi-Deporte de Predicción y Análisis Estadístico ($0)

Proyecto académico y estadístico independiente para diseñar y construir, bajo los **7 Pilares de Ingeniería de IA Corporativa**, un sistema diario multi-deporte de predicción y análisis contextual con presupuesto **$0**.

## Alcance por Fases
1. **Fase 1 (MVP End-to-End)**: **Fútbol** — Premier League, LaLiga, Bundesliga y Serie A (`1X2`, `DNB`, `BTTS`, goles totales y goles por equipo local/visitante).
2. **Fase 2**: **Baloncesto** — NBA (ganador, puntos por equipo, puntos totales).
3. **Fase 3**: **Tenis** — ATP, WTA y Challenger (ganador, sets, games totales, hándicap de games).

## Principios Clave
- **Arquitectura multi-deporte desde el día 1**: núcleo compartido en `src/core/` + módulos enchufables en `src/sports/`.
- **Base de datos SQL estructurada**: **SQLite** local (`data/db/sports_ai_lab.db`) gestionada con SQLAlchemy (bajo costo computacional, escalable a PostgreSQL).
- **Dashboard local HTML interactivo**: generado en `output/dashboard/` leyendo directamente desde SQLite.
- **Presupuesto $0**: fuentes abiertas (`soccerdata`, `penaltyblog`, `nba_api`, Jeff Sackmann) + **Ollama local** + **Google AI Studio Free Tier** + **n8n** + **Nod**.

## Mapa de Documentación
- Reglas para futuros chats: [`AGENTS.md`](AGENTS.md)
- Requerimientos (SRS v1.0): [`docs/requisitos.md`](docs/requisitos.md)
- Investigación de modelos (GitHub): [`docs/deep_research_modelos.md`](docs/deep_research_modelos.md)
- Deep Research Fútbol MVP (5 mercados, variables y fuentes \$0): [`docs/deep_research_futbol_mvp.md`](docs/deep_research_futbol_mvp.md)
- Arquitectura y esquema SQLite: [`docs/arquitectura.md`](docs/arquitectura.md)
- Plan paso a paso: [`docs/roadmap.md`](docs/roadmap.md)
