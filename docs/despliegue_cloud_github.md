# Guía de Despliegue 24/7 en la Nube a \$0 (GitHub Actions + GitHub Pages)

Esta guía activa la operación diaria automática de **Sports AI Lab** sin servidor propio, sin dejar tu portátil encendido y **sin tarjeta de crédito** (\$0 permanente).

---

## Arquitectura en la Nube (\$0)

1. **Horario automático**: todos los días a las **07:00 AM Colombia (`12:00 UTC`)**, horas antes de que inicie cualquier partido europeo (garantizando **100 % cobertura pre-partido** y cero fuga temporal).
2. **Persistencia de SQLite sin base paga**: al iniciar descarga `sports_ai_lab.db.gz` (~12.7 MB) y `rag_store.tar.gz` desde el Release móvil `db-latest`; al terminar vuelve a subirlos actualizados (`--clobber`).
3. **Dashboard público en línea**: despliega automáticamente `output/dashboard/index.html` en **GitHub Pages** (`https://<tu-usuario>.github.io/<tu-repo>/`) para consultarlo desde celular o PC.
4. **Seguridad de claves**: `.env` está en `.gitignore` y **nunca** se sube al repositorio. Todas las API keys viven cifradas en **GitHub Secrets**.

> **Nota importante sobre repositorio Público vs. Privado (\$0):**
> - **Repositorio Público (Recomendado para \$0 con web en vivo)**: minutos de GitHub Actions **ilimitados** y **GitHub Pages gratis**. Es seguro porque `.env` no se sube y el dashboard solo publica análisis deportivo y predicciones (cero datos personales).
> - **Repositorio Privado (Plan GitHub Free)**: tienes `2,000 min/mes` gratis (~90 min/mes reales usados), pero **GitHub Pages requiere GitHub Pro (\$4/mes)**; en repo privado tendrías que descargar el HTML como *Artifact* desde la pestaña Actions en lugar de verlo en URL pública.

---

## Paso a Paso (5 minutos, una sola vez)

### Paso 1 — Instalar Git (o GitHub Desktop) en tu Windows
Tu PC no tiene `git` en el PATH todavía. Elige una de estas dos opciones gratuitas:
- **Opción A (más visual, recomendada):** instala **GitHub Desktop** desde https://desktop.github.com e inicia sesión con tu cuenta de GitHub.
- **Opción B (consola):** instala **Git for Windows** desde https://git-scm.com/download/win.

### Paso 2 — Crear el repositorio y subir el código (sin `.env`)
1. Crea un repositorio nuevo en https://github.com/new (por ejemplo `sports-ai-lab`, visibilidad **Public**, sin marcar README ni `.gitignore`).
2. **Con GitHub Desktop**: *File → Add Local Repository* → selecciona `c:\Users\juane\.gemini\antigravity\scratch\sports_ai_lab` → *Create a repository* → verifica en la lista de cambios que **NO aparezca `.env`** ni `data/db/sports_ai_lab.db` → *Commit to main* → *Publish repository*.
3. **Con consola Git** (si elegiste Opción B):
   ```powershell
   cd c:\Users\juane\.gemini\antigravity\scratch\sports_ai_lab
   git init
   git branch -M main
   git status   # Confirma que .env NO aparece en la lista
   git add .
   git commit -m "Initial Sports AI Lab MVP + GitHub Actions"
   git remote add origin https://github.com/<TU_USUARIO>/sports-ai-lab.git
   git push -u origin main
   ```

### Paso 3 — Cargar tus API Keys en GitHub Secrets
En tu repositorio de GitHub ve a **Settings → Secrets and variables → Actions → New repository secret** y crea estos secretos copiando los valores de tu `.env` local:

| Nombre exacto del Secret | Obligatorio | Uso (\$0) |
| :--- | :---: | :--- |
| `ODDSPAPI_API_KEY` | **Sí** | Tier 1 cuotas pre-partido (`pinnacle` + `bet365`, 250 req/mes gratis) |
| `GROQ_API_KEY` | **Sí** | LLM principal gratuito (`openai/gpt-oss-20b`) |
| `GEMINI_API_KEY` | **Sí** | LLM respaldo 1 gratuito (`gemini-3.5-flash-lite`) |
| `OPENROUTER_API_KEY` | Opcional | LLM respaldo 2 (`:free`) |
| `THE_ODDS_API_KEY` | Opcional | Tier 3 reserva (apagado por defecto) |

### Paso 4 — Subir el snapshot inicial de SQLite (`db-latest`)
Ya generamos los dos archivos comprimidos listos en tu disco:
- `output/cloud_state/sports_ai_lab.db.gz`
- `output/cloud_state/rag_store.tar.gz`

Para subirlos (solo esta primera vez; después GitHub Actions los actualiza solo cada mañana):
1. En tu repositorio de GitHub ve a **Releases → Create a new release**.
2. En **Choose a tag**, escribe exactamente: **`db-latest`** (y selecciona *Create new tag: db-latest on publish*).
3. Título: `Sports AI Lab Rolling DB State`.
4. Arrastra ambos archivos (`sports_ai_lab.db.gz` y `rag_store.tar.gz`) a la zona **Attach binaries**.
5. Haz clic en **Publish release**.

### Paso 5 — Activar GitHub Pages y probar la primera corrida
1. Ve a **Settings → Pages → Build and deployment → Source** y selecciona **`GitHub Actions`**.
2. Ve a la pestaña **Actions → Sports AI Lab — Daily Pipeline & Dashboard (\$0 Cloud) → Run workflow**.
   - *(Tip: si quieres probar sin gastar cuotas de OddsPapi ni LLM en la prueba técnica, marca `skip_odds=true` y `skip_llm=true`.)*
3. Espera ~3–4 minutos a que `run-pipeline` y `deploy-pages` queden en verde.
4. Abre la URL que aparece debajo de `deploy-pages` (`https://<TU_USUARIO>.github.io/sports-ai-lab/`): **tu dashboard ya se actualizará solo todos los días a las 07:00 AM COT.**

---

## Cómo hacer una auditoría nocturna manual (0 tokens LLM y 0 req OddsPapi)
Si una noche terminaron los partidos europeos y quieres ver los resultados liquidados y la curva de bankroll sin esperar a las 07:00 AM del día siguiente:
1. Ve a **Actions → Sports AI Lab — Daily Pipeline & Dashboard → Run workflow**.
2. Marca **`skip_llm = true`** y **`skip_odds = true`** y pulsa **Run workflow**.
3. En 2 minutos liquidará los marcadores de ESPN, actualizará el Bankroll Virtual y republicará tu GitHub Pages gastando **0 créditos de API**.
