# Especificación de Requerimientos (SRS v1.0) — Sports AI Lab

**Propósito**: Sistema académico y estadístico de predicción y análisis de eventos deportivos, construido como laboratorio práctico de los **7 Pilares de Ingeniería de IA Corporativa** con presupuesto **$0 adicionales**.

---

## 1. Alcance y Estrategia de Despliegue

| Fase | Deporte / Cobertura | Mercados / Variables Objetivo |
|---|---|---|
| **Fase 1 (MVP End-to-End)** | **Fútbol**: Premier League (ING), LaLiga (ESP), Bundesliga (ALE), Serie A (ITA) | Resultado `1X2`, Ganador sin empate (`DNB`), Ambos equipos anotan (`BTTS`), Goles totales (esperado + O/U `1.5/2.5/3.5`), Goles Local y Visitante (esperado + O/U `0.5/1.5/2.5`). *(Córners diferido a Fase 1B; `xG/npxG` es variable predictora clave.)* |
| **Fase 2** | **Baloncesto**: NBA únicamente | Ganador (`Moneyline`), Puntos por equipo, Puntos totales |
| **Fase 3** | **Tenis**: ATP, WTA y Challenger | Ganador, Total de sets, Total de games, Hándicap de games |

> **Regla de arquitectura**: el modelo de datos SQL y los contratos del pipeline se diseñan **multi-deporte desde el día 1**, pero el flujo completo (los 7 pilares) se construye, valida y audita primero con el MVP de Fútbol antes de conectar NBA y Tenis.

---

## 2. Requerimientos Funcionales (RF)

- **RF-01 Ingesta diaria automatizada**: descargar diariamente calendario de partidos, resultados finales del día anterior, estadísticas históricas (goles, tiros, `xG/npxG`, `PPDA`, `deep`, ratings Elo) y texto no estructurado (reportes de lesiones, bajas, alineaciones probables, noticias previas).
- **RF-02 Base de datos SQL estructurada**: persistir todos los datos en una base relacional local (**SQLite** con modo WAL, llaves foráneas e índices, diseñada con SQLAlchemy para escalar sin fricción a PostgreSQL si se requiere). Sin dependencia de Excel como base de datos.
- **RF-03 Motor de modelos compuestos (Ensemble)**: soportar múltiples modelos base independientes (estadísticos clásicos + ML tabular + señales estructuradas extraídas por LLM) que puedan evaluarse por separado y combinarse (stacking / ponderación calibrada) para mejorar precisión y calibración.
- **RF-04 Extracción contextual con LLM (Contratos JSON)**: convertir noticias y partes de lesiones en señales estructuradas estrictas (`Pydantic` + `JSON Schema`, `temperature=0`), con verificación de fuentes y fallback determinista si el texto es insuficiente.
- **RF-05 RAG con trazabilidad y abstención**: indexar reportes tácticos, historial reciente y partes médicos locales; al generar el análisis de un partido, citar las fuentes exactas y abstenerse cuando no haya evidencia verificable.
- **RF-06 Evaluación continua y backtesting temporal (Evals)**:
  - Registrar cada predicción **antes** del inicio del evento (timestamp inmutable).
  - Cruzar automáticamente contra el resultado real al cierre de la jornada.
  - Calcular métricas por modelo y por mercado: **RPS (*Ranked Probability Score*)**, **Brier Score**, **Log-Loss**, **Accuracy**, **Calibración** (para probabilidades) y **MAE / RMSE / Deviance Poisson** (para goles totales, goles por equipo, puntos y games).
  - Validar empíricamente la **ventana histórica óptima** (descarga completa desde `2014/15` en SQLite vs. entrenamiento en ventanas deslizantes de 2, 3, 5 temporadas y pesos con decaimiento exponencial) para evitar degradación por cambios de plantillas y reglas.
  - **Regla anti-fuga (*Zero Data Leakage*)**: prohibido entrenar o evaluar usando información posterior a la fecha/hora del partido.
- **RF-07 Dashboard local HTML interactivo**: generar/servir localmente una interfaz HTML interactiva que muestre:
  - Predicciones del día por liga y mercado (probabilidades de cada modelo + ensamble).
  - Explicación contextual citada (lesiones, rachas, factores clave).
  - Panel de auditoría histórica (desempeño real de cada modelo a lo largo del tiempo).
- **RF-08 Operación diaria con n8n y Nod**: orquestar el flujo diario en **n8n local** (ingesta → cálculo → LLM → actualización SQL → generación de dashboard) con reintentos, logs de consumo y **Nod** (con Ollama local) para exploración controlada de fuentes web complejas.

---

## 3. Requerimientos No Funcionales (RNF) y Mapeo a los 7 Pilares

| Pilar Corporativo | Requerimiento Concreto en Sports AI Lab |
|---|---|
| **1. Arquitectura híbrida** | Cálculos numéricos y probabilidades en **Python (estadística/ML)**; nunca pedirle al LLM que invente probabilidades. LLM solo en lenguaje natural y síntesis. |
| **2. Contratos de datos y confiabilidad** | Todos los intercambios entre LLM y SQL pasan por **Pydantic + JSON Schema** con `Enum` cerrados, reintentos y degradación controlada (si falla el LLM, el modelo estadístico igual entrega predicción marcando `context_status = "UNAVAILABLE"`). |
| **3. Evals y regresión** | *Walk-forward backtesting* (validación temporal estricta) + comparación obligatoria contra línea base simple (p. ej. Elo / Poisson básico) antes de promover cualquier cambio de modelo o prompt. |
| **4. RAG y conocimiento** | Embeddings locales (`all-MiniLM-L6-v2` + FAISS/ChromaDB) sobre noticias/lesiones con expiración temporal (TTL) para no mezclar lesiones de hace 3 meses con el partido de hoy. |
| **5. Seguridad y gobierno** | Todo texto raspado de internet (noticias, foros, prensa deportiva) se trata como **entrada no confiable (*Untrusted Data*)** con delimitadores y validación de salida contra *Prompt Injection*. |
| **6. FinOps y observabilidad** | Presupuesto **$0**: **Ollama local** para volumen masivo diario + **Google AI Studio Free Tier** solo para partidos prioritarios/análisis profundos; registro en SQL de tokens, latencia y fallos por ejecución. |
| **7. Integración y operación** | Flujo reproducible diario en **n8n self-hosted** + agente **Nod** en sandbox + dashboard HTML interactivo local. |

---

## 4. Restricciones y Supuestos

- **Presupuesto**: **$0 USD** (solo APIs/datasets gratuitos, modelos locales en Ollama y Free Tier de Google AI Studio).
- **Bajo costo computacional**: ejecución fluida en el equipo local sin requerir GPU dedicada ni servidores cloud permanentes (SQLite local, modelos ligeros/medianos).
- **Uso estrictamente académico y estadístico**: el sistema no ejecuta apuestas ni se conecta a casas de apuestas; mide calibración estadística y desempeño predictivo.
- **Modo de trabajo**: aprendizaje activo (tú diseñas/implementas los módulos clave y recibes revisión técnica crítica en cada pilar).
