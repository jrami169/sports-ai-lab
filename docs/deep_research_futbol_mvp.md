# Deep Research — Fútbol MVP (4 Ligas, 5 Mercados, Variables, Modelos y Fuentes \$0)

> **Alcance confirmado**: Fútbol en 4 ligas europeas (**Premier League**, **LaLiga**, **Bundesliga**, **Serie A**).  
> **Mercados objetivo (5 mercados)**: `1X2` (Local / Empate / Visitante), `DNB` (Ganador sin empate), `BTTS` (Ambos equipos anotan), `Goles Totales` (partido completo) y `Goles por Equipo` (Local y Visitante por separado).  
> **Restricción presupuestaria**: **\$0 USD** (fuentes abiertas/gratuitas, librerías open-source y ejecución local).  
> **Criterio de rigor**: Se distingue entre evidencia **Verificada** (literatura, paquetes y repositorios comprobados) y **Criterio de diseño** (decisiones propuestas para experimentar en el laboratorio).

---

## 1. Mapa de Mercados y Coherencia Matemática

Los 5 mercados del MVP no son problemas aislados; están acoplados por la distribución conjunta de goles del partido $(G_H, G_A)$:

| Mercado | Qué predice exactamente | Salida estadística recomendada | Métrica principal de evaluación (Evals) |
| :--- | :--- | :--- | :--- |
| **1. `1X2` (Resultado)** | Ganador Local (`H`), Empate (`D`) o Visitante (`A`) | Vector de probabilidades $[P(H), P(D), P(A)]$ calibrado | **RPS** (*Ranked Probability Score*, estándar ordinal) + Log-Loss + Brier Score |
| **2. `DNB` (Apuesta sin empate)** | Ganador excluyendo el empate (si empatan = nulo / *push*) | $[P(\text{DNB}_H), P(\text{DNB}_A)]$ derivado de `1X2` calibrado | **Brier Score** y **Log-Loss** evaluados solo en partidos sin empate |
| **3. `BTTS` (Ambos anotan)** | Si tanto el local como el visitante marcan $\ge 1$ gol (`Sí` / `No`) | $P(\text{BTTS} = \text{Sí})$ y $P(\text{BTTS} = \text{No})$ | **Log-Loss**, **Brier Score** y curva de calibración binaria |
| **4. `Goles Totales`** | Cantidad total de goles del partido ($G_T = G_H + G_A$) | Conteo esperado $\mathbb{E}[G_T]$ + probabilidades `Over/Under` (`1.5`, `2.5`, `3.5`) | **Log-Loss / Brier** (en líneas O/U) + **MAE / RMSE / Deviance Poisson** (en conteo) |
| **5. `Goles Local / Visitante`** | Cantidad de goles de cada equipo por separado ($G_H$ y $G_A$) | Conteos esperados $(\lambda_H, \lambda_A)$ + probabilidades `Over/Under` (`0.5`, `1.5`, `2.5`) por equipo | **Log-Loss / Brier** (en líneas O/U por equipo) + **MAE / RMSE / Deviance Poisson** |

### Coherencia matemática de `DNB` y `BTTS` (Verificado)
- **`DNB`** equivale al Asian Handicap `0.0` y se deriva de probabilidades `1X2` bien calibradas:
  $$P(\text{DNB}_H) = \frac{P(H)}{1 - P(D)}, \qquad P(\text{DNB}_A) = \frac{P(A)}{1 - P(D)}$$
  Si el modelo calibra mal $P(D)$, arrastra el error hacia `DNB`. En el laboratorio compararemos `DNB` derivado vs. clasificador binario directo (excluyendo empates) para comprobar cuál logra menor Log-Loss/Brier.
- **`BTTS` (Ambos anotan)** se obtiene directamente de la matriz conjunta de marcadores $P(G_H = i, G_A = j)$:
  $$P(\text{BTTS = Sí}) = \sum_{i \ge 1, j \ge 1} P(G_H = i, G_A = j) = 1 - P(G_H = 0) - P(G_A = 0) + P(G_H = 0, G_A = 0)$$
  Aquí la corrección del `0-0` (**Dixon-Coles** $\rho$, **Weibull-Copula** y **ZIP**) es decisiva porque Poisson independiente subestima el `0-0` y distorsiona `BTTS`. Además entrenaremos clasificadores binarios dedicados (**CatBoost / LightGBM**) usando como features las tasas de portería a cero, gol marcado y $P_{\text{DC}}(\text{BTTS})$.

---

## 2. Qué Modelos Existen y Cuáles Tienen Resultados Positivos Comprobados

### 2.1 Familias de Modelos Estadísticos (Generan la matriz completa de marcadores)
Un modelo de conteo bivariado estima la probabilidad $P(G_H = i, G_A = j)$ para cada marcador exacto ($0\text{-}0, 1\text{-}0, 2\text{-}1\dots$), lo que produce de forma matemáticamente coherente **los 4 mercados a la vez**:

| Modelo | Referencia académica (Verificada) | Qué resuelve mejor | Limitación principal | Mercados fuertes |
| :--- | :--- | :--- | :--- | :--- |
| **Poisson Independiente** | Maher (1982) | Línea base simple y rápida ($\lambda_H, \lambda_A$ por ataque/defensa + localía) | Subestima empates bajos (`0-0`, `1-1`) y asume independencia total entre equipos | Línea base obligatoria (los 4 mercados) |
| **Dixon-Coles (con *time-decay*)** | Dixon & Coles (1997), *JRSS* | Corrige la dependencia en marcadores bajos (`0-0, 1-0, 0-1, 1-1`) con parámetro $\rho$ y pondera más los partidos recientes | Ajuste local rígido; no captura variables contextuales no lineales | `1X2`, `DNB`, `Goles Totales` y `Goles por Equipo` |
| **Bivariate Poisson** | Karlis & Ntzoufras (2003) | Añade un tercer componente Poisson compartido ($\lambda_3$) que modela correlación positiva global entre ambos equipos | Solo modela covarianza no negativa (no captura bien partidos donde si uno golea, el otro deja de atacar) | `Goles Totales`, `Goles por Equipo`, `1X2` |
| **Bivariate Weibull Count + Copula** | Boshnakov, Kharrat & McHale (2017), *Int. J. Forecasting* | Relaja el supuesto falso de Poisson de que la tasa de gol es constante minuto a minuto; reportó mejor ajuste estadístico y retornos positivos en **1X2** y **Over/Under 2.5** frente a Poisson clásico | Mayor costo computacional de estimación (ya resuelto en Cython dentro de `penaltyblog`) | **`Goles Totales (O/U 2.5)`**, `Goles por Equipo`, `1X2` |
| **Zero-Inflated Poisson (ZIP) / Negative Binomial** | Literatura de modelos de conteo con sobredispersión | Maneja exceso de ceros (equipos que se quedan en `0` goles más veces de lo que Poisson predice) y varianza > media | Menos enfocado en correlación conjunta de marcadores que Dixon-Coles/Weibull | **`Goles por Equipo` (especialmente Visitante / O/U 0.5)** |
| **Distribución Skellam** | Karlis & Ntzoufras (2009), *IMA J. Management Math* | Modela directamente la **diferencia de goles** ($G_H - G_A$), ideal para `1X2` y `DNB` sin estimar matriz bivariada completa | No entrega conteos individuales de goles ni totales O/U directamente | **`1X2`** y **`DNB`** (especializado) |
| **Modelo Jerárquico Bayesiano (BHM)** | Baio & Blangiardo (2010) | *Partial pooling*: regulariza equipos recién ascendidos o con pocos partidos reduciendo el sobreajuste | Más lento en *walk-forward* (MCMC); mejor para evaluación semanal o como componente de ensamble | `Goles por Equipo`, `Goles Totales`, `1X2` (inicio de temporada) |

### 2.2 Sistemas de Rating Dinámicos (Motores de Fuerza Relativa)
En fútbol, el **rating ajustado por rival** es consistentemente la variable #1 o #2 más potente:

| Sistema | Evidencia (Verificada) | Por qué importa |
| :--- | :--- | :--- |
| **Pi-Ratings** (Constantinou & Fenton, 2013) | Superó consistentemente a Elo tradicional en Premier League al incorporar margen de gol y desempeño separado local/visitante; base del modelo *Dolores* (2.º lugar en el *2017 Soccer Prediction Challenge*, RPS ~0.2083). | Captura dominio real por diferencia de goles y separa explícitamente fuerza en casa vs. fuera. |
| **Elo (ClubElo / propio ajustado por goles)** | Predictor de Nivel 1 en benchmarks 2024–2026; la brecha de Elo (`Home Elo - Away Elo`) suele liderar la importancia SHAP en GBDTs. | Estable a largo plazo, incluye historia inter-temporada y competiciones europeas (ClubElo). |
| **Dixon-Coles entrenado sobre `xG` (no solo goles)** | Evidencia práctica y literatura reciente: usar `xG` / `npxG` (o una mezcla `70% xG + 30% goles`) reduce drásticamente el ruido de rachas de suerte al finalizar. | Mejora estabilidad de $\lambda_H$ y $\lambda_A$ frente a rachas cortas engañosas. |

### 2.3 Modelos de Machine Learning Tabular Especializados por Mercado
En los benchmarks más sólidos (*2017 Soccer Prediction Challenge* ganado por Hubáček et al. con XGBoost + ingeniería relacional; benchmarks 2024–2026 con Pi-ratings + xG):

| Modelo ML | Mejor uso por mercado | Función objetivo (*Loss*) recomendada | Por qué funciona bien |
| :--- | :--- | :--- | :--- |
| **CatBoost** | `1X2` (multiclase), `Over/Under` (binario), `Goles por Equipo` (regresión Poisson) | `MultiClass`, `Logloss`, `Poisson` / `RMSE` | Maneja variables categóricas (liga, equipo, árbitro) con *ordered target encoding* evitando fuga temporal y sobreajuste. |
| **LightGBM** | `Goles Local`, `Goles Visitante`, `Goles Totales`, `Over/Under` | `poisson`, `tweedie`, `binary`, `multiclass` | Muy rápido en *walk-forward* con muchas ventanas móviles; excelente con interacciones no lineales (fatiga × presión × defensa rival). |
| **XGBoost** | `1X2` (ganador *Soccer Prediction Challenge*), *meta-learner* de ensamble | `multi:softprob`, `count:poisson`, `binary:logistic` | Gran desempeño en datos tabulares enriquecidos con Pi-ratings, Elo y salidas $\lambda$ de Dixon-Coles. |
| **Regresión Logística / GAM / Calibración (Platt / Isotónica)** | Capa final de **Stacking y Calibración** | `Log-Loss` / calibración multiclase | Los GBDT suelen sobre-confiar probabilidades extremas; la calibración corrige el RPS y Brier antes de derivar `DNB`. |

> **Realidad verificada del techo de eficiencia (2024–2026)**:
> Los benchmarks académicos recientes muestran que **sin cuotas de mercado**, los modelos puros de estadísticas/ML rondan **46–52 % de precisión** en `1X2` (RPS ~0.205–0.215), mientras que el consenso de casas eficientes como **Pinnacle** (sin margen / *devigged*) suele situarse en **51–53 %** (RPS ~0.195–0.205). Por eso nuestro laboratorio medirá **siempre** el desempeño frente a dos referencias: (1) línea base Poisson/Elo y (2) cuotas *devigged* de Pinnacle (como vara de calibración, no como truco).

---

## 3. Repositorios Open-Source y Librerías Python Verificadas

### 3.1 Librerías Python instalables (listas para producción local, $0)
| Paquete / Repo | Qué incluye (Verificado) | Rol en Sports AI Lab |
| :--- | :--- | :--- |
| **`penaltyblog`** ([martineastwood/penaltyblog](https://github.com/martineastwood/penaltyblog)) | Implementaciones en **Cython** de: Poisson, Bivariate Poisson, **Dixon-Coles (con time-decay)**, **Bivariate Weibull Count + Copula**, **Zero-Inflated Poisson**, **Negative Binomial**, **Bayesian Hierarchical (MCMC)**; ratings **Elo, Pi-Ratings, Massey, Colley**; utilidades de *devigging* de cuotas y métrica **RPS**. | **Motor estadístico central**: nos permite probar 6+ modelos de conteo y Pi-Ratings con una API uniforme y rapidísima. |
| **`soccerdata`** ([probberechts/soccerdata](https://github.com/probberechts/soccerdata)) | Wrappers unificados con caché local para **Football-Data.co.uk**, **Understat**, **ClubElo**, **FBref**, **ESPN**, **FotMob**, **SofaScore**. | Ingesta estandarizada (con cautela: evitar depender de FBref por bloqueos Cloudflare; usar `Football-Data.co.uk`, `Understat` y `ClubElo`). |
| **`understatapi`** ([collinb9/understatAPI](https://pypi.org/project/understatapi/)) | Cliente Python dedicado y liviano para **Understat** (`EPL`, `La_liga`, `Bundesliga`, `Serie_A`): resultados, `xG`, `npxG`, `xGA`, `npxGA`, **`PPDA`**, **`deep`**, `xPTS` y tiros con coordenadas. | Respaldo/alternativa limpia y estable para extraer `xG`, `npxG` y `PPDA` de nuestras 4 ligas exactas. |

### 3.2 Repositorios de Referencia en GitHub (para inspirar arquitectura y experimentos)
| Repositorio | Qué aporta (Verificado) | Qué tomar para nuestro laboratorio |
| :--- | :--- | :--- |
| **`Namainchick/bundesliga-prediction-model`** | Pipeline sin fuga temporal (*leakage-safe*) con **CatBoost + Elo/Pi-ratings + Dixon-Coles/Skellam**, *walk-forward* y optimización de Log-Loss / Closing Line Value. | Diseño de *walk-forward* y combinación de Skellam + Dixon-Coles + CatBoost. |
| **`callumfm/dixon-coles`** | Dixon-Coles modular en Python con decaimiento temporal, *shrinkage* entre temporadas y soporte para mezclar **goles reales + xG**. | Patrón de *shrinkage* al inicio de temporada (crucial para recién ascendidos) y mezcla `goles + xG`. |
| **`theorashid/probabilistic-programming-packages`** | Implementación exacta del modelo jerárquico bayesiano **Baio & Blangiardo** en PyMC, Stan y NumPyro sobre Premier League. | Referencia si incluimos un modelo bayesiano jerárquico en la batería de pruebas. |
| **`DOsinga/football_predictions`** | Traducción de ratings de fuerza (Elo) a goles esperados y líneas `Over/Under` vía distribución Poisson. | Esquema simple para convertir fuerzas relativas en distribuciones de goles. |
| **`inSileco/footBayes`** *(R/Stan — referencia conceptual)* | Benchmark académico completo de Double Poisson, Bivariate Poisson y Dixon-Coles dinámico. | Referencia metodológica de parametrizaciones y evaluación bayesiana. |

---

## 4. Variables Predictivas (Features) por Mercado y Dónde Obtenerlas ($0)

La literatura de importancia de variables (SHAP en GBDT + estudios de goles O/U 2.5) ordena las variables en **4 niveles de impacto**:

### 4.1 Matriz de Variables → Mercados → Fuentes Gratuitas

| Nivel de impacto | Familia de Variables | Variables concretas (calculadas estrictamente antes del partido) | Mercados donde más aporta | Fuente $0 verificada |
| :---: | :--- | :--- | :--- | :--- |
| **Nivel 1 (Crítico)** | **Fuerza Dinámica Ajustada por Rival** | • `Elo_Home`, `Elo_Away`, `Elo_Diff` (con ajuste de localía)<br>• `Pi_Home_AtHome`, `Pi_Away_AtAway`, `Pi_Diff`<br>• Tendencia Elo/Pi últimos 5 partidos | **`1X2`**, **`DNB`**, `Goles por Equipo` | **ClubElo API** (`api.clubelo.com`, CSV gratis sin clave) + cálculo propio con `penaltyblog` |
| **Nivel 1 (Crítico)** | **Calidad de Ocasiones (`xG` / `npxG`)** | • EWMA y Rolling (5, 10, 20 partidos) de **`npxG` a favor** y **`npxGA` en contra** (general + solo local / solo visitante)<br>• `xG` ajustado por fuerza del rival (*opponent-adjusted xG*)<br>• Brecha `Goles - xG` (detecta regresión a la media por suerte/mala suerte)<br>• `xPTS` rolling vs. puntos reales | **Los 4 mercados** (especialmente **`Goles Totales`** y **`Goles por Equipo`**) | **Understat** (`understatapi` / `soccerdata`) — cubre exactamente EPL, LaLiga, Bundesliga y Serie A desde 2014/15 |
| **Nivel 1 (Crítico)** | **Parámetros Latentes de Conteo (Meta-features)** | • Tasas esperadas $\lambda_H, \lambda_A$ de **Dixon-Coles** (entrenado con goles y otra variante con `npxG`)<br>• $\lambda_H, \lambda_A$ de **Weibull-Copula** y **Bivariate Poisson**<br>• Probabilidades previas $P_{DC}(H,D,A)$ y $P_{DC}(\text{O/U } 2.5)$ | **Los 4 mercados** (puente entre estadística y ML) | Calculadas internamente en Python (`penaltyblog`) solo con historial previo (*walk-forward*) |
| **Nivel 2 (Alto)** | **Volumen de Peligro y Eficiencia de Tiros** | • Tiros totales (`HS`, `AS`) y **Tiros al arco** (`HST`, `AST`) rolling 5/10<br>• **Tiros dentro del área** y calidad media por tiro (`npxG / tiro`)<br>• **Entradas profundas (`deep`, `deep_allowed`)**: pases completados a ≤ 20 yardas del arco<br>• Tasa de conversión y porcentaje de atajadas rival (proxy de forma del portero) | **`Goles Totales`**, **`Goles por Equipo`** | **Football-Data.co.uk** (tiros, tiros al arco) + **Understat** (`deep`, coordenadas de tiros para tiros en el área) |
| **Nivel 2 (Alto)** | **Estilo Táctico, Presión y Ritmo (Tempo)** | • **`PPDA` y `PPDA_allowed`** rolling 5/10 (intensidad de presión alta vs. bloque bajo)<br>• Interacción `PPDA_Home × PPDA_Away` (choque de presión alta dispara transiciones y goles)<br>• **Perfil estructural de la liga** (ej. Bundesliga promedia más goles/partido que Serie A/LaLiga; media móvil de goles de la liga)<br>• Localía específica por equipo y por liga | **`Goles Totales`**, **`Goles por Equipo`** | **Understat** (`ppda`, `ppda_allowed`) + cálculo propio por liga desde **Football-Data.co.uk** |
| **Nivel 2 (Alto — estructural)** | **Base Histórica y Prior de Inicio de Temporada** | • Goles reales marcados/concedidos rolling largo (10/20 partidos, local vs. visitante)<br>• Bandera de **equipo recién ascendido** + *shrinkage* hacia media de recién ascendidos<br>• Opcional: **Valor de plantilla** (Transfermarkt, actualización semestral) como prior al arranque de temporada | **`1X2`**, **`DNB`**, `Goles por Equipo` (jornadas 1–8) | **Football-Data.co.uk** (histórico 10+ temporadas) + opcional scraping ligero semestral de Transfermarkt |
| **Nivel 2 (Alto — Series de Tiempo y Momentum)** | **Tendencia, Aceleración y Fuerza Local/Visitante** | • **EWMA multiescala** (corto plazo `3–5`, medio `10–15` y temporada) de `npxG`, `npxGA`, goles marcados y goles concedidos<br>• **Pendiente de tendencia (*Momentum*)**: diferencia $\text{EWMA}_5 - \text{EWMA}_{15}$ y pendiente lineal últimos 6–8 partidos (mide si el equipo va al alza o a la baja)<br>• **Momentum ajustado por rival**: residuo acumulado $(xG_{\text{real}} - xG_{\text{esperado según Elo rival}})$ para no confundir buena racha con calendario fácil<br>• **Separación estricta Local vs. Visitante**: fuerza goleadora solo en casa / solo fuera, vulnerabilidad defensiva solo en casa / solo fuera<br>• **Tasas para `BTTS`**: % de partidos marcando $\ge 1$ gol (*scoring rate*) y % de portería a cero (*clean sheet rate*) rolling 5/10 separado Local/Visitante | **Los 5 mercados** (esencial en **`BTTS`**, **`Goles por Equipo`** y cambios de forma) | Calculadas en `src/sports/football/features.py` sobre **Understat** + **Football-Data.co.uk** |
| **Nivel 3 (Contextual / Local)** | **Calendario, Fatiga y Disciplina** | • **Días de descanso** desde el último partido (`rest_days_home`, `rest_days_away`, `rest_diff`)<br>• Congestión de calendario (partidos jugados en últimos 7 y 14 días; bandera de partido europeo entre semana)<br>• Tarjetas rojas recientes (sanciones automáticas) y faltas/tarjetas promedio<br>• **Fase de la temporada / motivación** (jornada del 1 al 38, pelea por título/descenso/Europa en últimas 8 fechas) | **`1X2`**, **`DNB`**, **`Goles Totales`** (upsets y partidos cerrados/abiertos) | Calculadas desde fechas en **Football-Data.co.uk** + **football-data.org** (free tier para calendario futuro + competiciones europeas) |
| **Nivel 3 (Capa IA — Pilares 2, 4 y 5)** | **Bajas, Lesiones, Alineaciones y Noticias** | • Bajas confirmadas de **goleador principal**, **portero titular** o **centrales clave** (JSON estricto Pydantic vía LLM)<br>• Cambio reciente de entrenador (*new manager bounce*) | **Ajuste de incertidumbre y alertas** en los 5 mercados (especialmente `Goles por Equipo`, `BTTS` y `1X2`) | **FPL API** gratis sin auth (Premier League) + noticias/partes médicos vía scraper/RSS + **Ollama local / Gemini Free Tier** (Pilar 2/4/5) |
| **Benchmark (Separado)** | **Consenso del Mercado (Solo evaluación y Track B)** | • Cuotas de cierre **Pinnacle** (`PSH/PSD/PSA`, `P>2.5/P<2.5`, `PAHH/PAHA`) y promedio de mercado (`AvgH/AvgD/AvgA`) convertidas a probabilidades *devigged* | **Vara obligatoria de evaluación** en `1X2`, `DNB` (vía AH 0.0 / 1X2) y `O/U 2.5` | **Football-Data.co.uk** (ya incluye Pinnacle, Bet365, Max y Avg gratis en CSV) |

---

## 5. Auditoría de Estabilidad de Fuentes Gratuitas ($0) en 2025/2026

No todas las fuentes "gratuitas" sobreviven en un pipeline diario automatizado. Este es el mapa verificado de confiabilidad:

| Fuente | Qué aporta | Costo | Estabilidad técnica (Verificada en entorno local) | Recomendación |
| :--- | :--- | :---: | :--- | :--- |
| **DataHub (`datasets/football-datasets`) + `oladeeayo/open-matchday`** (GitHub) | Resultados FT/HT, árbitro, tiros, tiros al arco, faltas, córners, amarillas y rojas desde `2014-15` hasta `2026-27` en las 4 ligas (`E0`, `SP1`, `D1`, `I1`). | \$0 | 🟢 **Muy alta** (repositorios open-data en GitHub, `200 OK` sin bloqueos regionales) | **Fuente primaria #1 (verificada en vivo)** |
| **Understat** (`understat.com` + espejo HF `ganendraditya/understat-data`) | `xG`, `npxG`, `xGA`, `npxGA`, `PPDA`, `deep`, `xPTS` partido a partido. El espejo abierto de Hugging Face cubre `2014/15`–`2024/25` en EPL, LaLiga y Serie A mientras `understat.com` esté en mantenimiento. | \$0 | 🟢 **Alta con fallback automático** (`understat_hf_fallback` si `understat.com` está caído) | **Fuente primaria #2** |
| **Elo Local Determinista (`local_elo`) + ClubElo API** | Elo diario estrictamente pre-partido (ventaja localía +65, ajuste por margen de gol, regresión 25 % inter-temporada). Si `api.clubelo.com` responde timeout, cae automáticamente a `local_elo`. | \$0 | 🟢 **100 % local y sin fallos** (`api.clubelo.com` dio timeout en red local) | **Fuente primaria #3** |
| **Football-Data.co.uk** | CSVs con cuotas históricas de cierre Pinnacle (`PSH/PSD/PSA`, `P>2.5/P<2.5`, `PAHH/PAHA`). | \$0 | 🔴 **Bloqueado por ISP en Colombia (Coljuegos)** — no se evade ni se usa como dependencia crítica | **Solo opcional si se importa CSV manualmente** |
| **Fantasy Premier League (FPL) API** | JSON oficial público sin autenticación con disponibilidad de jugadores, lesiones, probabilidad de jugar y sanciones (solo Premier League). | \$0 | 🟢 **Muy alta** (`200 OK` verificado en vivo) | **Fuente gratuita clave para bajas en EPL (Hito 1.3)** |
| **ESPN Public API** (`site.api.espn.com`) | Calendario diario y 28 métricas tácticas por partido (posesión, pases, atajadas, entradas, bloqueos). | \$0 | 🟢 **Alta** (`200 OK` verificado en vivo) | **Fuente secundaria de calendario y stats en vivo** |
| **FBref** (vía `soccerdata`) | Métricas Opta muy ricas (PSxG de porteros, acciones creadoras de tiro). | \$0 | 🔴 **Baja en automatización** (bloqueos agresivos de **Cloudflare 403** frecuentes en 2025–2026) | **NO usar como dependencia crítica** |
| **Transfermarkt / FotMob / SofaScore** | Lesiones en LaLiga/Bundesliga/Serie A, valor de plantilla, alineaciones probables. | \$0 | 🟡 **Media** (requiere headers cuidadosos, rate-limiting estricto o respaldo Nod en Pilar 7) | **Capa secundaria / Pilar 7 (Nod)** |

---

## 6. Estrategia de Ventana Histórica y Experimentación (Cómo Vamos a Probar)

### 6.1 Descarga completa vs. Ventana de entrenamiento (Principio Clave)
Un equipo de hace 10 años no tiene la misma plantilla ni el mismo entrenador, y además el fútbol cambió de régimen (VAR desde `2019/20`, 5 sustituciones desde `2020`, mayor tiempo añadido). Por eso separamos dos decisiones:

1. **En SQLite (almacenamiento)**: descargamos **todo el histórico disponible desde `2014/15`** (~11–12 temporadas, > 15.000 partidos). Ocupa pocos megabytes, se descarga una sola vez y nos da suficiente volumen para evaluar *walk-forward* sobre varias temporadas completas.
2. **En entrenamiento (experimento obligatorio)**: **no** asumimos que 11 temporadas entrenen mejor que 2–3. Probaremos sistemáticamente:
   - **Modelos paramétricos por equipo (Dixon-Coles, Weibull, Bivariate Poisson, ZIP)**: ajuste con **decaimiento temporal exponencial ($\xi$)** + *shrinkage* entre temporadas, comparando ventanas de entrenamiento de `1.5`, `2`, `3` y `5` temporadas.
   - **Modelos ML tabulares (CatBoost, LightGBM, XGBoost)**: sus variables son agnósticas al nombre del equipo (tendencias, ratings, xG, PPDA, descanso), pero pueden sufrir *concept drift* (cambio de reglas/estilo de la liga). Probaremos ventanas deslizantes de **`2`, `3`, `5` temporadas** frente a **ventana expansiva con pesos temporales** (`sample_weight` exponencial), y conservaremos la que logre menor RPS / Log-Loss en las últimas 3 temporadas *out-of-sample*.

### 6.2 Arquitectura Experimental (5 Mercados)

```mermaid
flowchart LR
    D["Datos Base \$0\nDataHub + Open-Matchday +\nUnderstat + Elo Local"] --> FE["Feature Engine (Zero Leakage)\nElo, Pi-Ratings, npxG/xGA EWMA,\nTendencia/Momentum, Local vs Visitante,\nPPDA, Deep, Tiros, Descanso"]
    FE --> M1["Bloque A: Modelos Estadísticos de Conteo\n1. Poisson (Baseline)\n2. Dixon-Coles (Goles y Goles+xG)\n3. Bivariate Poisson\n4. Bivariate Weibull + Copula\n5. ZIP / NegBin (Goles por equipo)\n6. Skellam (1X2 / DNB)"]
    FE --> M2["Bloque B: Modelos ML Especializados\n1. CatBoost (1X2, BTTS, O/U, Poisson)\n2. LightGBM (Poisson/Tweedie, BTTS, O/U)\n3. XGBoost (1X2, BTTS, O/U)"]
    M1 -->|"Meta-features (λ_H, λ_A, P_DC)"| M2
    M1 --> ENS["Bloque C: Ensemble + Calibración\nStacking ponderado por mercado\n+ Calibración Isotónica/Platt"]
    M2 --> ENS
    ENS --> OUT["Salidas Coherentes (5 Mercados)\n• 1X2 (calibrado)\n• DNB = P(H)/(1-P(D))\n• BTTS (Sí / No)\n• Goles Totales (E[G] + O/U 1.5/2.5/3.5)\n• Goles Local y Visitante (E[G] + O/U 0.5/1.5/2.5)"]
    OUT --> EV["Walk-Forward Evals + Ablación\nVentanas 2/3/5 años vs Expansiva\nRPS, Brier, Log-Loss, MAE"]
```

### Matriz de Pruebas (Experimentación en 2 Ejes)
1. **Eje 1 — Modelos Puros Deportivos**: comparar los 6 modelos estadísticos + 3 modelos ML + Ensembles híbridos en cada uno de los **5 mercados** y por liga.
2. **Eje 2 — Ventana histórica y Ablación de Variables**:
   - Experimento de ventana temporal (`2` vs. `3` vs. `5` años vs. expansiva con *time-decay*).
   - Ablación paso a paso: `Base (Goles+Elo)` → `+ Pi-Ratings` → `+ npxG/xGA` → `+ Tendencia/Momentum` → `+ PPDA/Deep/Tiros` → `+ Descanso`. Solo se conservan bloques que aporten ganancia real *out-of-sample*.

---

## 7. Referencias Principales Verificadas
1. **Dixon, M. J., & Coles, S. G. (1997).** *Modelling Association Football Scores and Inefficiencies in the Football Betting Market*. Journal of the Royal Statistical Society: Series C.
2. **Karlis, D., & Ntzoufras, I. (2003 / 2009).** *Analysis of sports data by using bivariate Poisson models* / *Bayesian modelling of football outcomes: using the Skellam's distribution for the goal difference* (IMA Journal of Management Mathematics).
3. **Baio, G., & Blangiardo, M. (2010).** *Bayesian hierarchical model for the prediction of football results*. Journal of Applied Statistics.
4. **Constantinou, A. C., & Fenton, N. E. (2013).** *Determining the level of ability of football teams by dynamic ratings based on the relative discrepancies in scores between adversaries* (Pi-Ratings). Journal of Quantitative Analysis in Sports.
5. **Boshnakov, G., Kharrat, T., & McHale, I. G. (2017).** *A bivariate Weibull count model for forecasting association football scores*. International Journal of Forecasting.
6. **Hubáček, O., Šourek, G., & Železný, F. (2019).** *Learning to predict soccer results from relational data with gradient boosted trees* (Ganador 2017 Soccer Prediction Challenge). Machine Learning (Springer).
7. **Eastwood, M.** `penaltyblog` — https://github.com/martineastwood/penaltyblog
8. **Robberechts, P.** `soccerdata` — https://github.com/probberechts/soccerdata
9. **ClubElo API** — http://api.clubelo.com/
10. **Football-Data.co.uk** — https://www.football-data.co.uk/
11. **Understat** — https://understat.com/ (espejo abierto HF: `ganendraditya/understat-data`)
