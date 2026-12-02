# Respaldo Web Controlado con Nod (`n8n-io/nod`) — Escalón D

## Principio de la Escalera (A → B → C → D)
**Nod NO se ejecuta en la rutina normal diaria.** Mientras nuestras fuentes gratuitas directas en Python (**Escalón A**: `ESPN API`, `FPL API`, `FútbolFantasy`, `LigaInsider`, `RSS BBC/ESPN`) respondan con HTTP 200, el costo y la fragilidad de abrir un navegador real son innecesarios.

Nod se reserva **estrictamente como Escalón D** cuando ocurra uno de estos eventos:
1. Un sitio médico crítico migre a renderizado 100 % JavaScript y devuelva HTML vacío a `requests`.
2. Se requiera verificar manualmente alineaciones de última hora en un portal sin API/RSS público.

## Guardias de Seguridad Obligatorias (Pilar 5)
- **Aislamiento**: ejecutar `n8n-io/nod` únicamente dentro de su sandbox Chromium aislado (en Windows 11 requiere **WSL 2** o contenedor Docker). Nunca compartir cookies personales ni montar el archivo `.env` completo dentro del workspace del navegador.
- **Sin evasión de controles**: prohibido usar Nod para resolver CAPTCHAs, eludir muros de pago o saltar bloqueos ISP. Si un sitio exige CAPTCHA, detenerse y reemplazar la fuente.
- **Contrato estricto**: cualquier texto recuperado por Nod entra al pipeline como *Untrusted Data*, pasa por `src/core/security/guardrails.py` (`sanitize_untrusted_text`) y se valida con `ContextExtractionResult` (Pydantic v2) antes de escribirse en SQLite.

## Plantilla de tarea
Ver `fallback_injury_check_prompt.md` en esta misma carpeta.
