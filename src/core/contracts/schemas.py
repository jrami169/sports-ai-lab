"""Contratos estrictos Pydantic v2 + JSON Schema para salidas de LLM (Pilar 2).

Regla de arquitectura:
- src/core/ nunca importa lógica específica de un deporte.
- Todo contrato usa extra='forbid', Enums cerrados y fallbacks deterministas.
- Ningún contrato permite que el LLM genere o modifique probabilidades del modelo ML.
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Any, TypeVar
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

T = TypeVar("T", bound=BaseModel)


class ContractValidationError(ValueError):
    """Error tipado cuando una salida de LLM incumple el contrato Pydantic."""


class SignalType(str, Enum):
    INJURY = "injury"
    SUSPENSION = "suspension"
    LINEUP_ROTATION = "lineup_rotation"
    FATIGUE_SCHEDULE = "fatigue_schedule"
    COACH_CHANGE = "coach_change"
    MOTIVATION_CONTEXT = "motivation_context"
    TRANSFER_EXIT = "transfer_exit"
    OTHER = "other"


class ImpactLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ParticipantSide(str, Enum):
    HOME = "home"
    AWAY = "away"
    MATCH = "match"


class ContextStatus(str, Enum):
    OK = "OK"
    ABSTAINED_NO_EVIDENCE = "ABSTAINED_NO_EVIDENCE"
    UNAVAILABLE = "UNAVAILABLE"
    REJECTED_SECURITY = "REJECTED_SECURITY"


def _validate_safe_url(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"URL inválida o esquema no permitido: {cleaned!r}")
    return cleaned


def _truncate_text(value: Any, limit: int) -> Any:
    if not isinstance(value, str):
        return value
    cleaned = value.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


class ExtractedSignal(BaseModel):
    """Señal contextual atómica extraída de noticias o partes médicos."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    side: ParticipantSide
    participant_name: str = Field(..., min_length=1, max_length=120)
    signal_type: SignalType
    impact_level: ImpactLevel
    affected_players: list[str] = Field(default_factory=list, max_length=10)
    summary: str = Field(..., min_length=5, max_length=320)
    evidence_quote: str = Field(..., min_length=3, max_length=240)
    source_url: str | None = Field(default=None, max_length=512)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("summary", mode="before")
    @classmethod
    def cap_summary(cls, value: Any) -> Any:
        return _truncate_text(value, 320)

    @field_validator("evidence_quote", mode="before")
    @classmethod
    def cap_quote(cls, value: Any) -> Any:
        return _truncate_text(value, 240)

    @field_validator("source_url")
    @classmethod
    def check_url(cls, value: str | None) -> str | None:
        return _validate_safe_url(value)

    @field_validator("affected_players")
    @classmethod
    def clean_players(cls, players: list[str]) -> list[str]:
        cleaned = [p.strip()[:80] for p in players if p and p.strip()]
        return list(dict.fromkeys(cleaned))


class ContextExtractionResult(BaseModel):
    """Contrato principal de extracción estructurada para un evento deportivo."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    context_status: ContextStatus
    signals: list[ExtractedSignal] = Field(default_factory=list, max_length=12)
    abstain_reason: str | None = Field(default=None, max_length=240)

    @model_validator(mode="after")
    def validate_status_consistency(self) -> ContextExtractionResult:
        if self.context_status == ContextStatus.OK and not self.signals:
            self.context_status = ContextStatus.ABSTAINED_NO_EVIDENCE
            if not self.abstain_reason:
                self.abstain_reason = "No se encontraron señales verificables en las fuentes vigentes."
        elif self.context_status in {
            ContextStatus.ABSTAINED_NO_EVIDENCE,
            ContextStatus.UNAVAILABLE,
            ContextStatus.REJECTED_SECURITY,
        }:
            if self.signals:
                raise ValueError(
                    f"signals debe estar vacío cuando context_status={self.context_status.value}"
                )
        return self


class PreMatchBriefCitation(BaseModel):
    """Cita verificable de un documento vigente recuperado por RAG (Pilar 4)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    doc_id: str = Field(..., min_length=1, max_length=120)
    source_name: str = Field(..., min_length=1, max_length=80)
    source_url: str | None = Field(default=None, max_length=512)
    published_at_utc: str | None = Field(default=None, max_length=64)
    excerpt: str = Field(..., min_length=3, max_length=280)

    @field_validator("excerpt", mode="before")
    @classmethod
    def cap_excerpt(cls, value: Any) -> Any:
        return _truncate_text(value, 280)

    @field_validator("source_url")
    @classmethod
    def check_url(cls, value: str | None) -> str | None:
        return _validate_safe_url(value)


class PreMatchContextBrief(BaseModel):
    """Resumen previo al partido generado desde RAG con citas obligatorias o abstención."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    context_status: ContextStatus
    headline: str = Field(..., min_length=5, max_length=180)
    key_factors: list[str] = Field(default_factory=list, max_length=6)
    missing_data_note: str | None = Field(default=None, max_length=240)
    citations: list[PreMatchBriefCitation] = Field(default_factory=list, max_length=8)

    @field_validator("headline", mode="before")
    @classmethod
    def cap_headline(cls, value: Any) -> Any:
        return _truncate_text(value, 180)

    @field_validator("missing_data_note", mode="before")
    @classmethod
    def cap_missing_note(cls, value: Any) -> Any:
        return _truncate_text(value, 240)

    @model_validator(mode="after")
    def enforce_grounded_citations(self) -> PreMatchContextBrief:
        if self.context_status == ContextStatus.OK and not self.citations:
            raise ValueError("Un brief con context_status='OK' exige al menos una cita verificable.")
        if self.context_status in {
            ContextStatus.ABSTAINED_NO_EVIDENCE,
            ContextStatus.UNAVAILABLE,
            ContextStatus.REJECTED_SECURITY,
        } and self.key_factors:
            raise ValueError(
                f"key_factors debe estar vacío cuando context_status={self.context_status.value}"
            )
        return self


def make_unavailable_extraction(reason: str) -> ContextExtractionResult:
    """Fallback determinista si el proveedor LLM falla o devuelve JSON inválido."""
    return ContextExtractionResult(
        context_status=ContextStatus.UNAVAILABLE,
        signals=[],
        abstain_reason=reason[:240],
    )


def make_abstained_extraction(reason: str) -> ContextExtractionResult:
    """Abstención explícita cuando no existen documentos vigentes o relevantes."""
    return ContextExtractionResult(
        context_status=ContextStatus.ABSTAINED_NO_EVIDENCE,
        signals=[],
        abstain_reason=reason[:240],
    )


def make_rejected_extraction(reason: str) -> ContextExtractionResult:
    """Respuesta segura cuando todas las fuentes fueron cuarentenadas por seguridad."""
    return ContextExtractionResult(
        context_status=ContextStatus.REJECTED_SECURITY,
        signals=[],
        abstain_reason=reason[:240],
    )


def make_abstained_brief(reason: str) -> PreMatchContextBrief:
    """Abstención explícita del resumen RAG cuando falta evidencia vigente."""
    return PreMatchContextBrief(
        context_status=ContextStatus.ABSTAINED_NO_EVIDENCE,
        headline="Sin contexto verificado vigente para este partido",
        key_factors=[],
        missing_data_note=reason[:240],
        citations=[],
    )


def make_unavailable_brief(reason: str) -> PreMatchContextBrief:
    """Fallback determinista del brief cuando el LLM no está disponible."""
    return PreMatchContextBrief(
        context_status=ContextStatus.UNAVAILABLE,
        headline="Resumen contextual no disponible (fallback determinista)",
        key_factors=[],
        missing_data_note=reason[:240],
        citations=[],
    )


_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _extract_json_payload(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if not text:
        raise ContractValidationError("La respuesta del LLM está vacía.")
    fence_match = _JSON_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    if not (text.startswith("{") and text.endswith("}")):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return text


def parse_strict_json(raw_text: str, schema_cls: type[T]) -> T:
    """Parsea y valida estrictamente JSON contra un modelo Pydantic v2."""
    payload = _extract_json_payload(raw_text)
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ContractValidationError(f"JSON malformado devuelto por el LLM: {exc}") from exc
    try:
        return schema_cls.model_validate(parsed)
    except ValidationError as exc:
        raise ContractValidationError(f"Violación de contrato {schema_cls.__name__}: {exc}") from exc


_GRAMMAR_DROP_KEYS = {
    "$defs",
    "title",
    "default",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "additionalProperties",
}


def _resolve_refs(node: Any, defs: dict[str, Any]) -> Any:
    """Despliega $ref y simplifica restricciones que saturan compiladores de gramática LLM.

    Todas las restricciones estrictas (minLength, maxLength, extra='forbid', URLs, etc.)
    se validan siempre en Python con Pydantic v2 vía `parse_strict_json()`.
    """
    if isinstance(node, dict):
        if "$ref" in node:
            ref_name = node["$ref"].split("/")[-1]
            target = defs.get(ref_name, {})
            merged = _resolve_refs(target, defs)
            for k, v in node.items():
                if k != "$ref" and k not in _GRAMMAR_DROP_KEYS:
                    merged[k] = _resolve_refs(v, defs)
            return merged

        # Simplificar anyOf: [T, {"type": "null"}] -> T con nullable (evita explosión de estados en Gemini)
        if "anyOf" in node and isinstance(node["anyOf"], list):
            non_null = [opt for opt in node["anyOf"] if opt != {"type": "null"}]
            if len(non_null) == 1:
                resolved = _resolve_refs(non_null[0], defs)
                if isinstance(resolved, dict):
                    resolved["nullable"] = True
                return resolved

        return {
            k: _resolve_refs(v, defs)
            for k, v in node.items()
            if k not in _GRAMMAR_DROP_KEYS
        }
    if isinstance(node, list):
        return [_resolve_refs(item, defs) for item in node]
    return node


def get_clean_json_schema(schema_cls: type[BaseModel]) -> dict[str, Any]:
    """Exporta un JSON Schema compacto sin $defs/$ref para Structured Outputs en Gemini/Groq/Ollama."""
    raw_schema = schema_cls.model_json_schema()
    defs = raw_schema.get("$defs", {})
    return _resolve_refs(raw_schema, defs)
