"""Router FinOps multi-proveedor ($0) — Pilar 6.

Arquitectura de cascada resiliente (Cloud Free primero -> Local opcional):
1. Groq Free Tier (OpenAI-compatible, sin tarjeta, modo JSON estricto/objeto)
2. Google AI Studio Free Tier (google-genai Interactions API, gemini-3.5-flash-lite)
3. OpenRouter Free Tier (OpenAI-compatible, sin tarjeta; guardrail estricto exige ':free')
4. Ollama Local (opcional / respaldo offline, sin límites de cuota)

Controles FinOps y sostenibilidad integrados en código:
- Guardrail de costo $0: bloquea modelos pagos en OpenRouter si no terminan en ':free'.
- Cuota diaria configurable por proveedor verificada en SQLite (`llm_usage_logs`).
- Pacing automático (throttle suave entre llamadas cloud) para no disparar 429 por RPM.
- Failover inmediato ante 429 / timeout / error de esquema hacia el siguiente proveedor.
- Validación estricta Pydantic v2 (Pilar 2) + guardias anti-Prompt Injection (Pilar 5).
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, TypeVar

import requests
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.core.config import get_sports_config, load_env
from src.core.contracts.schemas import (
    ContractValidationError,
    get_clean_json_schema,
    parse_strict_json,
)
from src.core.db.models import LlmUsageLog
from src.core.security.guardrails import validate_llm_output_safety

T = TypeVar("T", bound=BaseModel)


@dataclass(slots=True)
class RawLlmResponse:
    text: str
    provider: str
    model_name: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: int


@dataclass(slots=True)
class RouterCallResult:
    data: Any | None
    provider: str
    model_name: str
    status: str  # ok | schema_error | security_rejected | provider_error | rate_limited | unavailable
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error_message: str | None = None


class ProviderRateLimitError(RuntimeError):
    """Error tipado cuando un proveedor cloud devuelve HTTP 429."""


class ZeroCostPolicyError(RuntimeError):
    """Error tipado cuando se intenta invocar un modelo no permitido bajo budget_mode=zero_cost."""


def _is_allowed_zero_cost_model(provider_name: str, model_name: str) -> bool:
    """Valida que un override de modelo respete políticas $0 por proveedor."""
    cleaned = (model_name or "").strip().lower()
    if not cleaned:
        return False
    if provider_name == "openrouter":
        return cleaned.endswith(":free")
    if provider_name == "google_ai_studio":
        return cleaned.startswith("gemini-") and "pro-preview" not in cleaned
    if provider_name == "groq":
        disallowed_prefixes = ("anthropic/", "openai/gpt-4", "claude-")
        return not cleaned.startswith(disallowed_prefixes)
    return True


def _extract_retry_after_seconds(message: str, default_seconds: float = 60.0) -> float:
    m = re.search(r"retry[-_\s]?after\s*[:=]\s*(\d+(?:\.\d+)?)", str(message or ""), re.IGNORECASE)
    if m:
        return max(1.0, min(300.0, float(m.group(1))))
    return default_seconds


class OpenAICompatibleFreeProvider:
    """Cliente HTTP ligero (requests) para APIs OpenAI-compatibles gratuitas (Groq / OpenRouter)."""

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key: str | None,
        model_name: str,
        timeout_seconds: int = 45,
        use_json_schema: bool = False,
        require_free_suffix: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or "").strip() or None
        self.model_name = model_name.strip()
        self.timeout_seconds = timeout_seconds
        self.use_json_schema = use_json_schema
        self.require_free_suffix = require_free_suffix
        self.extra_headers = extra_headers or {}

    def is_available(self) -> bool:
        if not (self.api_key and not self.api_key.startswith("your_")):
            return False
        if self.require_free_suffix and not self.model_name.endswith(":free"):
            return False
        return True

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[BaseModel],
        temperature: float = 0.0,
    ) -> RawLlmResponse:
        if self.require_free_suffix and not self.model_name.endswith(":free"):
            raise ZeroCostPolicyError(
                f"Bloqueado por política $0: {self.provider_name} exige sufijo ':free' "
                f"(recibido {self.model_name!r})."
            )
        if not self.api_key or self.api_key.startswith("your_"):
            raise RuntimeError(f"API key no configurada para {self.provider_name}")

        t0 = time.perf_counter()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }

        clean_schema = get_clean_json_schema(schema_cls)
        if self.use_json_schema:
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_cls.__name__,
                    "schema": clean_schema,
                },
            }
            schema_hint = ""
        else:
            import json as _json

            response_format = {"type": "json_object"}
            schema_hint = (
                f"\n\nDevuelve ÚNICAMENTE un objeto JSON de DATOS (NO repitas el esquema ni claves como 'properties'/'description') "
                f"que cumpla exactamente esta estructura:\n{_json.dumps(clean_schema, ensure_ascii=False)}"
            )

        payload = {
            "model": self.model_name,
            "temperature": temperature,
            "response_format": response_format,
            "messages": [
                {"role": "system", "content": system_prompt + schema_hint},
                {"role": "user", "content": user_prompt},
            ],
        }

        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout_seconds,
        )
        if resp.status_code == 429:
            retry_after = resp.headers.get("retry-after", "desconocido")
            raise ProviderRateLimitError(
                f"HTTP 429 en {self.provider_name} (retry-after={retry_after}s): {resp.text[:240]}"
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code} en {self.provider_name}: {resp.text[:300]}")

        body = resp.json()
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if isinstance(body, dict) and body.get("error"):
            err_payload = body["error"]
            err_str = str(err_payload)
            if "429" in err_str or "rate" in err_str.lower() or (
                isinstance(err_payload, dict) and err_payload.get("code") == 429
            ):
                raise ProviderRateLimitError(
                    f"Error rate-limit HTTP 200 en {self.provider_name}: {err_str[:240]}"
                )
            raise RuntimeError(f"Error en respuesta {self.provider_name}: {err_str[:300]}")

        choices = body.get("choices") or [] if isinstance(body, dict) else []
        if not choices:
            raise RuntimeError(f"Respuesta vacía sin choices en {self.provider_name}")
        content = str((choices[0].get("message") or {}).get("content") or "")
        usage = body.get("usage") or {}
        return RawLlmResponse(
            text=content,
            provider=self.provider_name,
            model_name=self.model_name,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency_ms,
        )


class OllamaProvider:
    """Cliente HTTP determinista para Ollama local (Structured Outputs + temperature=0)."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model_name: str = "gemma4:e4b",
        timeout_seconds: int = 90,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=2.5)
            resp.raise_for_status()
            return [m.get("name", "") for m in resp.json().get("models", [])]
        except requests.RequestException:
            return []

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[BaseModel],
        temperature: float = 0.0,
    ) -> RawLlmResponse:
        t0 = time.perf_counter()
        payload = {
            "model": self.model_name,
            "stream": False,
            "format": get_clean_json_schema(schema_cls),
            "options": {"temperature": temperature},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        body = resp.json()
        latency_ms = int((time.perf_counter() - t0) * 1000)
        message = body.get("message") or {}
        content = str(message.get("content") or "")
        return RawLlmResponse(
            text=content,
            provider=self.provider_name,
            model_name=self.model_name,
            prompt_tokens=body.get("prompt_eval_count"),
            completion_tokens=body.get("eval_count"),
            latency_ms=latency_ms,
        )


class GeminiFreeProvider:
    """Cliente oficial google-genai (Interactions API) para Google AI Studio Free Tier."""

    provider_name = "google_ai_studio"

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gemini-3.5-flash-lite",
        timeout_seconds: int = 60,
        enforce_zero_cost: bool = True,
    ) -> None:
        self.api_key = (api_key or "").strip() or None
        self.model_name = model_name.strip()
        self.timeout_seconds = timeout_seconds
        self.enforce_zero_cost = enforce_zero_cost
        self._client: Any = None

    def is_available(self) -> bool:
        if not (self.api_key and not self.api_key.startswith("your_")):
            return False
        if self.enforce_zero_cost and not _is_allowed_zero_cost_model(self.provider_name, self.model_name):
            return False
        return True

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            http_options = {"timeout": float(self.timeout_seconds)}
            try:
                self._client = genai.Client(api_key=self.api_key, http_options=http_options)
            except TypeError:
                self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[BaseModel],
        temperature: float = 0.0,
    ) -> RawLlmResponse:
        if self.enforce_zero_cost and not _is_allowed_zero_cost_model(self.provider_name, self.model_name):
            raise ZeroCostPolicyError(
                f"Bloqueado por política $0 en Google AI Studio: modelo no permitido {self.model_name!r}"
            )
        if not self.is_available():
            raise RuntimeError("GEMINI_API_KEY no configurada en .env")

        t0 = time.perf_counter()
        client = self._get_client()
        try:
            interaction = client.interactions.create(
                model=self.model_name,
                system_instruction=system_prompt,
                input=user_prompt,
                generation_config={"temperature": temperature},
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": get_clean_json_schema(schema_cls),
                },
                store=False,
            )
        except Exception as exc:  # noqa: BLE001
            err_up = str(exc).upper()
            if "429" in err_up or "RESOURCE_EXHAUSTED" in err_up or "RATE_LIMIT" in err_up:
                raise ProviderRateLimitError(str(exc)) from exc
            raise

        status_val = str(getattr(interaction, "status", "") or "").lower()
        if status_val in {"failed", "cancelled", "error"}:
            raise RuntimeError(f"Gemini interaction terminó con status={status_val}")

        latency_ms = int((time.perf_counter() - t0) * 1000)
        usage = getattr(interaction, "usage", None)
        prompt_tokens = getattr(usage, "total_input_tokens", None) if usage else None
        completion_tokens = getattr(usage, "total_output_tokens", None) if usage else None
        out_text = str(getattr(interaction, "output_text", "") or "")
        if not out_text.strip():
            raise RuntimeError("Gemini devolvió output_text vacío")
        return RawLlmResponse(
            text=out_text,
            provider=self.provider_name,
            model_name=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )


class FinOpsLlmRouter:
    """Enrutador multi-proveedor ($0) con cuotas diarias, pacing RPM, seguridad y failover."""

    def __init__(
        self,
        *,
        providers: dict[str, Any] | None = None,
        provider_order: list[str] | None = None,
        bulk_provider_order: list[str] | None = None,
        daily_limits: dict[str, int] | None = None,
        local_provider: Any | None = None,
        cloud_provider: Any | None = None,
        max_cloud_matches_per_day: int | None = None,
        temperature: float | None = None,
        cloud_min_interval_seconds: float | None = None,
    ) -> None:
        load_env()
        root_cfg = get_sports_config()
        cfg = root_cfg.get("llm_routing", {})
        zero_cost = root_cfg.get("project", {}).get("budget_mode", "zero_cost") == "zero_cost"
        timeout_sec = int(cfg.get("request_timeout_seconds", 60))

        self.temperature = (
            temperature if temperature is not None else float(cfg.get("temperature", 0.0))
        )
        self.cloud_min_interval_seconds = (
            cloud_min_interval_seconds
            if cloud_min_interval_seconds is not None
            else float(cfg.get("cloud_min_interval_seconds", 2.0))
        )
        self._last_call_ts: dict[str, float] = {}
        self._cooldown_until: dict[str, float] = {}
        self._pace_lock = threading.Lock()
        self.bulk_provider_order = bulk_provider_order or list(
            cfg.get("bulk_provider_order", ["ollama"])
        )

        # Compatibilidad con firma anterior (tests/inyectores directos local_provider + cloud_provider)
        if providers is not None:
            self.providers = dict(providers)
            self.provider_order = provider_order or list(self.providers.keys())
        elif local_provider is not None or cloud_provider is not None:
            self.providers = {}
            order: list[str] = []
            if cloud_provider is not None:
                self.providers[cloud_provider.provider_name] = cloud_provider
                order.append(cloud_provider.provider_name)
            if local_provider is not None:
                self.providers[local_provider.provider_name] = local_provider
                order.append(local_provider.provider_name)
            self.provider_order = provider_order or order
        else:
            groq_model = os.getenv("GROQ_MODEL") or cfg.get("groq_model", "llama-3.3-70b-versatile")
            gemini_model = os.getenv("GEMINI_MODEL") or cfg.get("cloud_free_model", "gemini-3.5-flash-lite")
            openrouter_model = os.getenv("OPENROUTER_MODEL") or cfg.get(
                "openrouter_model", "meta-llama/llama-3.3-70b-instruct:free"
            )
            ollama_url = os.getenv("OLLAMA_BASE_URL") or cfg.get("ollama_base_url", "http://127.0.0.1:11434")
            local_model = os.getenv("OLLAMA_MODEL") or cfg.get("local_model", "gemma4:e4b")

            if zero_cost:
                for pname, mname in (("groq", groq_model), ("google_ai_studio", gemini_model)):
                    if not _is_allowed_zero_cost_model(pname, str(mname)):
                        raise ZeroCostPolicyError(
                            f"Bloqueado por política $0: modelo no permitido para {pname}: {mname!r}"
                        )

            self.providers = {
                "groq": OpenAICompatibleFreeProvider(
                    provider_name="groq",
                    base_url="https://api.groq.com/openai/v1",
                    api_key=os.getenv("GROQ_API_KEY"),
                    model_name=groq_model,
                    timeout_seconds=timeout_sec,
                    use_json_schema=True,  # Structured Outputs nativo en Groq (openai/gpt-oss-20b)
                    require_free_suffix=False,
                ),
                "google_ai_studio": GeminiFreeProvider(
                    api_key=os.getenv("GEMINI_API_KEY"),
                    model_name=gemini_model,
                    timeout_seconds=timeout_sec,
                    enforce_zero_cost=zero_cost,
                ),
                "openrouter": OpenAICompatibleFreeProvider(
                    provider_name="openrouter",
                    base_url="https://openrouter.ai/api/v1",
                    api_key=os.getenv("OPENROUTER_API_KEY"),
                    model_name=openrouter_model,
                    timeout_seconds=timeout_sec,
                    use_json_schema=False,
                    require_free_suffix=zero_cost,
                    extra_headers={
                        "HTTP-Referer": "https://github.com/sports-ai-lab",
                        "X-Title": "Sports AI Lab",
                    },
                ),
                "ollama": OllamaProvider(
                    base_url=ollama_url,
                    model_name=local_model,
                    timeout_seconds=max(timeout_sec, 90),
                ),
            }
            self.provider_order = provider_order or list(
                cfg.get("provider_order", ["groq", "google_ai_studio", "openrouter", "ollama"])
            )

        cfg_limits = dict(cfg.get("daily_limits", {}))
        self.daily_limits: dict[str, int] = {
            "groq": int(cfg_limits.get("groq", 200)),
            "google_ai_studio": int(
                max_cloud_matches_per_day
                if max_cloud_matches_per_day is not None
                else os.getenv("MAX_CLOUD_MATCHES_PER_DAY")
                or cfg_limits.get("google_ai_studio", cfg.get("max_cloud_matches_per_day", 15))
            ),
            "openrouter": int(cfg_limits.get("openrouter", 40)),
            "ollama": int(cfg_limits.get("ollama", 10000)),
        }
        if daily_limits:
            self.daily_limits.update(daily_limits)

        # Exponer atributo de compatibilidad para código que lee max_cloud_matches_per_day
        self.max_cloud_matches_per_day = self.daily_limits.get("google_ai_studio", 15)
        self.local_provider = self.providers.get("ollama")
        self.cloud_provider = self.providers.get("google_ai_studio")

    def get_provider_usage_today(self, session: Session | None, provider_name: str) -> int:
        """Cuenta intentos remotos/activos de hoy (UTC) para proteger la cuota diaria."""
        if session is None:
            return 0
        start_of_day = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        count = session.scalar(
            select(func.count(LlmUsageLog.id)).where(
                LlmUsageLog.provider == provider_name,
                LlmUsageLog.status.in_(
                    ("ok", "schema_error", "security_rejected", "provider_error", "rate_limited")
                ),
                LlmUsageLog.created_at_utc >= start_of_day,
            )
        )
        return int(count or 0)

    def get_cloud_usage_today(self, session: Session | None) -> int:
        """Alias de compatibilidad para consultar el uso diario de google_ai_studio."""
        return self.get_provider_usage_today(session, "google_ai_studio")

    def _select_provider_chain(
        self,
        *,
        priority: bool,
        session: Session | None,
        force_provider: str | None = None,
    ) -> list[Any]:
        if force_provider:
            prov = self.providers.get(force_provider)
            return [prov] if prov is not None else []

        # Para llamadas no prioritarias (bulk), usar explícitamente bulk_provider_order si existe
        # al menos un proveedor configurado allí (p. ej. 'ollama'); en tests cloud-only conserva provider_order.
        order_to_scan = self.provider_order
        if not priority:
            bulk_candidates = [name for name in self.bulk_provider_order if name in self.providers]
            if bulk_candidates:
                order_to_scan = bulk_candidates

        now_mono = time.monotonic()
        chain: list[Any] = []
        for name in order_to_scan:
            prov = self.providers.get(name)
            if prov is None:
                continue
            if self._cooldown_until.get(name, 0.0) > now_mono:
                continue
            limit = self.daily_limits.get(name)
            if limit is not None and limit <= 0:
                continue
            used = self.get_provider_usage_today(session, name)
            if limit is not None and used >= limit:
                continue
            chain.append(prov)
        return chain

    def _apply_cloud_pacing(self, provider_name: str) -> None:
        if provider_name == "ollama" or self.cloud_min_interval_seconds <= 0:
            return
        with self._pace_lock:
            last_ts = self._last_call_ts.get(provider_name)
            if last_ts is not None:
                elapsed = time.monotonic() - last_ts
                remaining = self.cloud_min_interval_seconds - elapsed
                if remaining > 0:
                    time.sleep(remaining)
            self._last_call_ts[provider_name] = time.monotonic()

    @staticmethod
    def _record_usage(
        session: Session | None,
        *,
        event_id: int | None,
        provider: str,
        model_name: str,
        status: str,
        latency_ms: int,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        error_message: str | None = None,
    ) -> None:
        if session is None:
            return
        session.add(
            LlmUsageLog(
                event_id=event_id,
                provider=provider,
                model_name=model_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                status=status,
                error_message=error_message[:1000] if error_message else None,
            )
        )
        session.flush()

    def call_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
        event_id: int | None = None,
        priority: bool = False,
        session: Session | None = None,
        allowed_urls: set[str] | None = None,
        allowed_docs: dict[str, str | None] | None = None,
        force_provider: str | None = None,
    ) -> RouterCallResult:
        """Ejecuta una llamada estructurada con cascada multi-proveedor, seguridad y failover."""
        chain = self._select_provider_chain(
            priority=priority,
            session=session,
            force_provider=force_provider,
        )
        if not chain:
            msg = "No hay proveedores LLM habilitados o dentro de cuota diaria para esta solicitud."
            self._record_usage(
                session,
                event_id=event_id,
                provider="fallback",
                model_name="none",
                status="unavailable",
                latency_ms=0,
                error_message=msg,
            )
            return RouterCallResult(
                data=None,
                provider="fallback",
                model_name="none",
                status="unavailable",
                latency_ms=0,
                error_message=msg,
            )

        last_result: RouterCallResult | None = None

        for provider in chain:
            if not provider.is_available():
                err = f"Proveedor {provider.provider_name} no configurado o no disponible."
                self._record_usage(
                    session,
                    event_id=event_id,
                    provider=provider.provider_name,
                    model_name=provider.model_name,
                    status="unavailable",
                    latency_ms=0,
                    error_message=err,
                )
                last_result = RouterCallResult(
                    data=None,
                    provider=provider.provider_name,
                    model_name=provider.model_name,
                    status="unavailable",
                    latency_ms=0,
                    error_message=err,
                )
                continue

            self._apply_cloud_pacing(provider.provider_name)

            try:
                raw = provider.generate_structured(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema_cls=schema_cls,
                    temperature=self.temperature,
                )
            except ProviderRateLimitError as exc:
                err = f"Rate limit (429): {exc}"
                cooldown_sec = _extract_retry_after_seconds(str(exc), default_seconds=60.0)
                with self._pace_lock:
                    self._cooldown_until[provider.provider_name] = time.monotonic() + cooldown_sec
                self._record_usage(
                    session,
                    event_id=event_id,
                    provider=provider.provider_name,
                    model_name=provider.model_name,
                    status="rate_limited",
                    latency_ms=0,
                    error_message=err,
                )
                last_result = RouterCallResult(
                    data=None,
                    provider=provider.provider_name,
                    model_name=provider.model_name,
                    status="rate_limited",
                    latency_ms=0,
                    error_message=err,
                )
                continue
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                self._record_usage(
                    session,
                    event_id=event_id,
                    provider=provider.provider_name,
                    model_name=provider.model_name,
                    status="provider_error",
                    latency_ms=0,
                    error_message=err,
                )
                last_result = RouterCallResult(
                    data=None,
                    provider=provider.provider_name,
                    model_name=provider.model_name,
                    status="provider_error",
                    latency_ms=0,
                    error_message=err,
                )
                continue

            try:
                parsed = parse_strict_json(raw.text, schema_cls)
            except ContractValidationError as exc:
                err = str(exc)
                self._record_usage(
                    session,
                    event_id=event_id,
                    provider=raw.provider,
                    model_name=raw.model_name,
                    status="schema_error",
                    latency_ms=raw.latency_ms,
                    prompt_tokens=raw.prompt_tokens,
                    completion_tokens=raw.completion_tokens,
                    error_message=err,
                )
                last_result = RouterCallResult(
                    data=None,
                    provider=raw.provider,
                    model_name=raw.model_name,
                    status="schema_error",
                    latency_ms=raw.latency_ms,
                    prompt_tokens=raw.prompt_tokens,
                    completion_tokens=raw.completion_tokens,
                    error_message=err,
                )
                continue

            violations = validate_llm_output_safety(
                parsed,
                allowed_urls=allowed_urls,
                allowed_docs=allowed_docs,
            )
            if violations:
                err = f"Violaciones de seguridad en salida LLM: {', '.join(violations)}"
                self._record_usage(
                    session,
                    event_id=event_id,
                    provider=raw.provider,
                    model_name=raw.model_name,
                    status="security_rejected",
                    latency_ms=raw.latency_ms,
                    prompt_tokens=raw.prompt_tokens,
                    completion_tokens=raw.completion_tokens,
                    error_message=err,
                )
                return RouterCallResult(
                    data=None,
                    provider=raw.provider,
                    model_name=raw.model_name,
                    status="security_rejected",
                    latency_ms=raw.latency_ms,
                    prompt_tokens=raw.prompt_tokens,
                    completion_tokens=raw.completion_tokens,
                    error_message=err,
                )

            self._record_usage(
                session,
                event_id=event_id,
                provider=raw.provider,
                model_name=raw.model_name,
                status="ok",
                latency_ms=raw.latency_ms,
                prompt_tokens=raw.prompt_tokens,
                completion_tokens=raw.completion_tokens,
            )
            return RouterCallResult(
                data=parsed,
                provider=raw.provider,
                model_name=raw.model_name,
                status="ok",
                latency_ms=raw.latency_ms,
                prompt_tokens=raw.prompt_tokens,
                completion_tokens=raw.completion_tokens,
            )

        return last_result or RouterCallResult(
            data=None,
            provider="fallback",
            model_name="none",
            status="unavailable",
            latency_ms=0,
            error_message="Todos los proveedores LLM fallaron o no están disponibles.",
        )
