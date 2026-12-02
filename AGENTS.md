# AGENTS.md — Reglas y Contexto Permanente de Sports AI Lab

Este archivo define las reglas operativas del proyecto para que cualquier chat futuro mantenga continuidad, rigor técnico y orden.

## 1. Propósito y Alcance
- **Proyecto**: sistema académico y estadístico de predicción y análisis deportivo diario, construido como laboratorio práctico de los **7 Pilares de Ingeniería de IA Corporativa**.
- **Arquitectura multi-deporte desde el día 1** (`src/core/` compartido + módulos en `src/sports/`).
- **Orden de implementación**:
  1. **Fase 1 (MVP End-to-End)**: Fútbol (`Premier League`, `LaLiga`, `Bundesliga`, `Serie A`) — mercados: `1X2` (ganador/empate), `DNB` (ganador sin empate), `BTTS` (ambos equipos anotan), goles totales del partido y goles por equipo (local y visitante). *(Córners movido a Fase 1B; `xG` se usa como variable predictora clave.)*
  2. **Fase 2**: Baloncesto (`NBA`) — mercados: ganador, puntos por equipo, puntos totales.
  3. **Fase 3**: Tenis (`ATP`, `WTA`, `Challenger`) — mercados: ganador, total de sets, total de games, hándicap de games.

## 2. Principios de Ingeniería Obligatorios (Invariantes)
1. **Presupuesto $0**: solo fuentes de datos gratuitas, SQLite local, Ollama local y Google AI Studio Free Tier. No introducir servicios pagos.
2. **Separación ML vs. LLM (Pilar 1)**: los modelos estadísticos/ML (Dixon-Coles, Elo, XGBoost/LightGBM, Binomial Negativa) calculan probabilidades y proyecciones numéricas. **Nunca** pedirle a un LLM que invente probabilidades.
3. **Escalera de complejidad (A → B → C → D)**: resolver primero con código/ML (**A**); escalar a Prompt+JSON (**B**), RAG (**C**) o Agente Nod (**D**) solo cuando el escalón anterior no alcance.
4. **Cero fuga temporal (*Zero Data Leakage*)**: prohibido usar `train_test_split` aleatorio en deportes. Todo entrenamiento y evaluación usa validación cronológica (*walk-forward*) y solo información disponible **antes** del inicio del partido.
5. **Base de datos estructurada (SQLite)**: única fuente de verdad en `data/db/sports_ai_lab.db` (vía SQLAlchemy, preparada para migrar a PostgreSQL si se requiere). No usar Excel como base de datos.
6. **Contratos estrictos (Pilar 2)**: toda salida de LLM se valida con `Pydantic` + `JSON Schema` (`temperature=0`) con fallback controlado si el LLM falla.
7. **Seguridad (Pilar 5)**: todo texto extraído de internet (noticias, reportes médicos) es *untrusted data*; aislar con delimitadores y validar salidas contra *Prompt Injection*.
8. **Consumo diario**: Dashboard HTML interactivo local en `output/dashboard/` generado de forma determinista desde SQLite.

## 3. Modo de Trabajo en Cada Chat
- **Nivelación antes de exigir**: antes de pedir decisiones técnicas sobre conceptos nuevos, explicar brevemente qué hace cada opción y su impacto real.
- **Orden y limpieza**: respetar la estructura en `docs/arquitectura.md`; no crear archivos sueltos en la raíz.
- **Documentación viva**: actualizar `docs/roadmap.md` al completar cada hito para que el siguiente chat sepa exactamente dónde retomar.

## 4. Documentos Clave
- Requerimientos: `docs/requisitos.md`
- Investigación de modelos base: `docs/deep_research_modelos.md`
- Arquitectura y esquema SQLite: `docs/arquitectura.md`
- Plan paso a paso: `docs/roadmap.md`
