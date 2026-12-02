# Orquestación Diaria Portable con n8n (Pilar 7 — Costo $0)

## Regla de Mantenibilidad
`n8n` **solo orquesta** (cron 07:00, reintentos, degradación controlada y notificación). Toda la lógica estadística, contratos Pydantic y guardias de seguridad viven en Python bajo `src/` con pruebas `pytest`.

## Cómo importar el flujo
1. Abre tu instancia **n8n Community Edition (self-hosted)** (en Oracle Cloud Always Free Docker o local).
2. Menú **Workflows → Import from File** y selecciona:
   `orchestration/n8n/sports_ai_lab_daily_workflow.json`
3. Configura en el entorno del contenedor/host:
   - `SPORTS_AI_PYTHON`: ruta al intérprete del `.venv` (ej. `/opt/sports_ai_lab/.venv/bin/python` en Linux o `C:\Users\juane\.gemini\antigravity\scratch\sports_ai_lab\.venv\Scripts\python.exe` en Windows).
   - `N8N_WEBHOOK_URL` *(opcional)*: webhook de Discord/Slack/Telegram para recibir el resumen diario.
   - Variables de `.env` (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`) nunca versionadas en Git.

## Degradación Controlada (Pilar 2)
- El nodo **`4. Enrich Today Context`** tiene `continueOnFail: true` y corre exclusivamente sobre `--days-ahead 0` (partidos de hoy).
- Si todos los proveedores cloud fallan por cuota o red, el nodo **`5. Build HTML Dashboard`** igualmente regenera `output/dashboard/index.html` con las predicciones selladas del Ensemble ML y marca el contexto como `UNAVAILABLE`.

## Despliegue Cloud 24/7 ($0 — Etapa 3)
- **Opción A (Oracle Cloud Always Free)**: VM ARM gratuita (tope cuentas nuevas: `2 OCPUs / 12 GB RAM / 200 GB disco`) con Docker Compose (`n8n` + volumen montado al repositorio). **Obligatorio**: crear una **Budget Alert en $1 USD** antes de pasar a *Pay-As-You-Go* y programar respaldo diario de `data/db/sports_ai_lab.db`.
- **Opción B (Sin tarjeta — GitHub Actions)**: si no deseas registrar tarjeta de verificación en Oracle, ejecuta `python scripts/run_daily_pipeline.py` vía cron diario en GitHub Actions y publica `output/dashboard/index.html` en GitHub Pages.
