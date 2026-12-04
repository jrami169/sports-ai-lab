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
    if any(ord(c) < 32 or ord(c) == 127 or c.isspace() or c in {'"', "'", "<", ">"} for c in cleaned):
        raise ValueError(f"URL contiene caracteres inseguros: {cleaned!r}")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or "@" in parsed.netloc:
        raise ValueError(f"URL inválida o esquema no permitido: {cleaned!r}")
    return cleaned


def _truncate_text(value: Any, limit: int) -> Any:
    if not isinstance(value, str):
        return value
    cleaned = re.sub(r"\s+", " ", value).strip()
    if len(cleaned) <= limit:
        return cleaned
    cutoff = cleaned[: limit - 1].rstrip()
    last_space = cutoff.rfind(" ")
    if last_space >= int(limit * 0.6):
        cutoff = cutoff[:last_space].rstrip()
    return cutoff + "…"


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

    @field_validator("affected_players", mode="before")
    @classmethod
    def clean_players(cls, players: Any) -> list[str]:
        if players is None:
            return []
        if not isinstance(players, (list, tuple)):
            return players  # type: ignore[return-value]
        cleaned = [
            str(_truncate_text(str(p), 80))
            for p in players
            if p is not None and str(p).strip()
        ]
        return list(dict.fromkeys(cleaned))[:12]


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

    @model_validator(mode="before")
    @classmethod
    def sanitize_and_cap_brief(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "headline" in out and out["headline"] is not None:
            out["headline"] = _truncate_text(str(out["headline"]), 180)
        if "missing_data_note" in out and out["missing_data_note"] is not None:
            out["missing_data_note"] = _truncate_text(str(out["missing_data_note"]), 240)
        kf = out.get("key_factors")
        if isinstance(kf, list):
            out["key_factors"] = [
                str(_truncate_text(str(item), 220))
                for item in kf[:6]
                if item is not None and str(item).strip()
            ]
        cits = out.get("citations")
        if isinstance(cits, list):
            capped_cits: list[Any] = []
            for cit in cits[:8]:
                if isinstance(cit, dict):
                    c = dict(cit)
                    if "doc_id" in c and c["doc_id"] is not None:
                        c["doc_id"] = _truncate_text(str(c["doc_id"]), 80)
                    if "source_name" in c and c["source_name"] is not None:
                        c["source_name"] = _truncate_text(str(c["source_name"]), 80)
                    if "excerpt" in c and c["excerpt"] is not None:
                        c["excerpt"] = _truncate_text(str(c["excerpt"]), 240)
                    capped_cits.append(c)
                else:
                    capped_cits.append(cit)
            out["citations"] = capped_cits
        return out

    @model_validator(mode="after")
    def enforce_grounded_citations(self) -> PreMatchContextBrief:
        if self.context_status == ContextStatus.OK:
            if not self.citations:
                raise ValueError("Un brief con context_status='OK' exige al menos una cita verificable.")
            if not self.key_factors:
                raise ValueError("Un brief con context_status='OK' exige al menos un factor clave.")
        if self.context_status in {
            ContextStatus.ABSTAINED_NO_EVIDENCE,
            ContextStatus.UNAVAILABLE,
            ContextStatus.REJECTED_SECURITY,
        }:
            if self.key_factors:
                raise ValueError(
                    f"key_factors debe estar vacío cuando context_status={self.context_status.value}"
                )
            if self.citations:
                raise ValueError(
                    f"citations debe estar vacío cuando context_status={self.context_status.value}"
                )
        return self


def make_unavailable_extraction(reason: str) -> ContextExtractionResult:
    """Fallback determinista si el proveedor LLM falla o devuelve JSON inválido."""
    return ContextExtractionResult(
        context_status=ContextStatus.UNAVAILABLE,
        signals=[],
        abstain_reason=str(_truncate_text(reason, 240)),
    )


def make_abstained_extraction(reason: str) -> ContextExtractionResult:
    """Abstención explícita cuando no existen documentos vigentes o relevantes."""
    return ContextExtractionResult(
        context_status=ContextStatus.ABSTAINED_NO_EVIDENCE,
        signals=[],
        abstain_reason=str(_truncate_text(reason, 240)),
    )


def make_rejected_extraction(reason: str) -> ContextExtractionResult:
    """Respuesta segura cuando todas las fuentes fueron cuarentenadas por seguridad."""
    return ContextExtractionResult(
        context_status=ContextStatus.REJECTED_SECURITY,
        signals=[],
        abstain_reason=str(_truncate_text(reason, 240)),
    )


def make_abstained_brief(reason: str) -> PreMatchContextBrief:
    """Abstención explícita del resumen RAG cuando falta evidencia vigente."""
    return PreMatchContextBrief(
        context_status=ContextStatus.ABSTAINED_NO_EVIDENCE,
        headline="Sin contexto verificado vigente para este partido",
        key_factors=[],
        missing_data_note=str(_truncate_text(reason, 240)),
        citations=[],
    )


def make_rejected_brief(reason: str) -> PreMatchContextBrief:
    """Respuesta segura cuando las fuentes o salida del brief fueron rechazadas por seguridad."""
    return PreMatchContextBrief(
        context_status=ContextStatus.REJECTED_SECURITY,
        headline="Contexto bloqueado por guardia de seguridad",
        key_factors=[],
        missing_data_note=str(_truncate_text(reason, 240)),
        citations=[],
    )


def make_unavailable_brief(reason: str) -> PreMatchContextBrief:
    """Fallback determinista del brief cuando el LLM no está disponible."""
    return PreMatchContextBrief(
        context_status=ContextStatus.UNAVAILABLE,
        headline="Resumen contextual no disponible (fallback determinista)",
        key_factors=[],
        missing_data_note=str(_truncate_text(reason, 240)),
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
    else:
        embedded_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
        if embedded_fence:
            text = embedded_fence.group(1).strip()
    start = text.find("{")
    if start != -1:
        decoder = json.JSONDecoder()
        try:
            _, end_idx = decoder.raw_decode(text, idx=start)
            return text[start:end_idx]
        except json.JSONDecodeError:
            end = text.rfind("}")
            if end > start:
                return text[start : end + 1]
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


class PickAnalysisCard(BaseModel):
    """Tarjeta editorial opcional de análisis de un pick, anclada al Fact-Sheet determinista."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    momento_local: str = Field(..., min_length=12, max_length=320)
    momento_visitante: str = Field(..., min_length=12, max_length=320)
    tesis_del_pick: str = Field(..., min_length=12, max_length=360)
    riesgo_principal: str = Field(..., min_length=10, max_length=280)
    veredicto_resumido: str = Field(..., min_length=6, max_length=160)

    @field_validator("momento_local", "momento_visitante", mode="before")
    @classmethod
    def cap_momento(cls, value: Any) -> Any:
        return _truncate_text(value, 320)

    @field_validator("tesis_del_pick", mode="before")
    @classmethod
    def cap_tesis(cls, value: Any) -> Any:
        return _truncate_text(value, 360)

    @field_validator("riesgo_principal", mode="before")
    @classmethod
    def cap_riesgo(cls, value: Any) -> Any:
        return _truncate_text(value, 280)

    @field_validator("veredicto_resumido", mode="before")
    @classmethod
    def cap_veredicto(cls, value: Any) -> Any:
        return _truncate_text(value, 160)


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

        # Simplificar anyOf: [T, {"type": "null"}] -> type: [T, "null"] (evita explosión de estados en Gemini)
        if "anyOf" in node and isinstance(node["anyOf"], list):
            non_null = [opt for opt in node["anyOf"] if opt != {"type": "null"}]
            if len(non_null) == 1:
                resolved = _resolve_refs(non_null[0], defs)
                if isinstance(resolved, dict):
                    base_type = resolved.get("type")
                    if isinstance(base_type, str):
                        resolved["type"] = [base_type, "null"]
                    elif isinstance(base_type, list) and "null" not in base_type:
                        resolved["type"] = [*base_type, "null"]
                    else:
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
