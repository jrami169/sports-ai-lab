# Deep Research: Modelos Open-Source y Líneas Base (GitHub y Literatura)

Investigación de librerías, repositorios verificados en GitHub y arquitecturas probadas a **$0** para construir la línea base y el sistema compuesto (*Ensemble*) de **Sports AI Lab**.

---

## 1. Fútbol (MVP: Premier League, LaLiga, Bundesliga, Serie A)

### Librerías Python de referencia (listas para producción local)
| Librería / Repo | Qué aporta | Por qué nos sirve ($0) |
|---|---|---|
| **`penaltyblog`** (`martineastwood/penaltyblog`) | Modelos **Poisson**, **Poisson Bivariado**, **Dixon-Coles** (Cython rápido), ratings **Elo / Massey / Colley / Pi**, y scrapers de **Understat**, **FBref**, **ClubElo** y **Football-Data.co.uk**. | Línea base estadística sólida en pocas líneas para `1X2` y goles. |
| **`soccerdata`** (`probberechts/soccerdata`) | Wrapper unificado con caché local y normalización de nombres de equipos para **Football-Data.co.uk** (goles, tiros, **córners**, cuotas), **Understat** (**xG** por tiro/partido), **FBref** y **ClubElo**. | Resuelve el mayor dolor de cabeza del deporte: cruzar nombres distintos entre fuentes (`Man Utd` vs `Manchester United`). |

### Repositorios de referencia para arquitectura *Ensemble* en Fútbol
- **`Reymes/football-match-prediction`**: arquitectura híbrida **Dixon-Coles + Poisson + Elo + LightGBM/XGBoost** con *feature engineering* sin fuga de datos (*leakage-safe*), *walk-forward backtesting* y calibración de probabilidades.
- **`callumfm/dixon-coles`**: implementación rápida de Dixon-Coles con **decaimiento temporal** (*time-decay*) y mezcla de **goles reales + xG** para reducir varianza en equipos con buena/mala suerte temporal.
- **`ITZ41/international-football-predictor`**: combinación calibrada de **XGBoost + Dixon-Coles + Elo + Monte Carlo**, optimizando pesos del ensamble sobre conjunto de validación.
- **`SantiagoDevRel/football-prediction-bot`**: ejemplo de cómo combinar fuentes gratuitas (`football-data.co.uk` + `Understat`) con **señales cualitativas extraídas por LLM**.

### Qué modelo funciona mejor por mercado en Fútbol (evidencia práctica)
| Mercado | Línea Base (Simple y Fuerte) | Modelo Compuesto (Objetivo) |
|---|---|---|
| **1X2 y Goles Totales** | **Dixon-Coles** con *time-decay* alimentado con goles + xG | **Ensemble**: Dixon-Coles + **XGBoost/LightGBM** (features: Elo, xG rolling 5/10, localía, descanso, señales LLM de lesiones) + calibración isotónica/Platt |
| **xG por equipo** | Promedio móvil ponderado de xG generado vs. xG concedido ajustado por fuerza del rival | **Regresión Gradient Boosting** (LightGBM/XGBoost) o modelo Poisson/Gamma sobre xG histórico + ausencias clave |
| **Córners totales** | **Binomial Negativa / Poisson** (los córners tienen sobredispersión frente a Poisson puro) | **LightGBM Regressor** con features de córners a favor/en contra rolling 5/10, posesión, tiros bloqueados y estilo del rival (`football-data.co.uk` trae córners históricos gratis) |

---

## 2. Baloncesto — NBA (Fase 2)

- **Fuente gratuita estándar**: **`nba_api`** (API oficial de NBA Stats en Python, sin API key) + calendario diario.
- **Repositorios de referencia en GitHub**:
  - **`kyleskom/NBA-Machine-Learning-Sports-Betting`**: Python + `nba_api` + **SQLite** + **XGBoost** + redes neuronales para **ganador (Moneyline)** y **totales de puntos (Over/Under)**.
  - **`Pirkn/NBA-Game-Outcome-Prediction`**: **Elo dinámico + XGBoost + Ridge** en ensamble.
  - **`Owenp25/NBA-Prediction-Project`**: ingeniería de *Offensive/Defensive Ratings* y *Pace* (ritmo de posesiones), que es la variable reina para predecir **puntos por equipo y totales**.
- **Clave de dominio**: en NBA las bajas de estrellas (*injury report* del mismo día) y los partidos *back-to-back* (jugar días seguidos) mueven drásticamente la probabilidad; ahí la capa **LLM + n8n/Nod** aporta muchísimo valor real.

---

## 3. Tenis — ATP, WTA y Challenger (Fase 3)

- **Fuente gratuita estándar**: repositorios de **Jeff Sackmann** (`JeffSackmann/tennis_atp` y `JeffSackmann/tennis_wta`), que incluyen niveles `G` (Grand Slam), `M` (Masters), `A` (ATP) y **`C` (Challenger)**.
- **Repositorios de referencia en GitHub**:
  - **`buildoak/tennis-xgboost-autoresearch`**: ~245k partidos ATP/WTA con **Elo específico por superficie** (arcilla, césped, dura), *shrinkage* bayesiano, splits temporales estrictos y **XGBoost**.
  - **`zimbakovtech/TennisPrediction`**: compara **XGBoost, CatBoost y LightGBM** usando Elo global/superficie, H2H y forma reciente.
  - **`VincentAuriau/Tennis-Prediction`**: usa submódulos directos a los CSV de Sackmann incluyendo **Challenger**.
- **Clave de dominio**: **Elo/Glicko-2 por superficie** + métricas de saque/devolución (*hold %*, *break %*). Para **sets, games totales y hándicap de games**, se combina regresión/distribución de games o simulación **Monte Carlo punto/game/set** a partir de la probabilidad estimada de ganar el saque.
- **Alerta de datos en Challenger**: el histórico de Sackmann es excelente para entrenar, pero el calendario diario y partes de lesiones en tiempo real de Challenger son escasos en fuentes gratuitas.

---

## 4. Patrón Común para Arquitectura Multi-Deporte + 7 Pilares

Todos los proyectos sólidos en GitHub convergen en **4 principios**:
1. **Base relacional local (SQLite)** como única fuente de verdad (eventos, estadísticas, predicciones selladas antes del partido y resultados reales).
2. **Validación temporal estricta (*Walk-Forward*)**: nunca usar `train_test_split` aleatorio en deportes (genera fuga temporal y métricas falsamente optimistas).
3. **Ensamble modular**: un modelo estadístico interpretable (Dixon-Coles / Elo) + un modelo ML tabular (LightGBM/XGBoost) + un meta-modelo o ponderación calibrada en validación.
4. **Diferenciador de IA Corporativa**: casi ningún repo de GitHub integra bien **extracción estructurada de noticias/lesiones con contratos JSON (Pilar 2)**, **RAG con TTL temporal y citas (Pilar 4)**, **defensa contra Prompt Injection (Pilar 5)** y **orquestación diaria con monitoreo FinOps en n8n/Nod (Pilares 6–7)**.
