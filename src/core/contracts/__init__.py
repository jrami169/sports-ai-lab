"""Contratos estrictos Pydantic v2 + JSON Schema (Pilar 2)."""

from src.core.contracts.schemas import (
    ContextExtractionResult,
    ContextStatus,
    ContractValidationError,
    ExtractedSignal,
    ImpactLevel,
    ParticipantSide,
    PreMatchBriefCitation,
    PreMatchContextBrief,
    SignalType,
    get_clean_json_schema,
    make_abstained_brief,
    make_abstained_extraction,
    make_rejected_extraction,
    make_unavailable_brief,
    make_unavailable_extraction,
    parse_strict_json,
)

__all__ = [
    "ContextExtractionResult",
    "ContextStatus",
    "ContractValidationError",
    "ExtractedSignal",
    "ImpactLevel",
    "ParticipantSide",
    "PreMatchBriefCitation",
    "PreMatchContextBrief",
    "SignalType",
    "get_clean_json_schema",
    "make_abstained_brief",
    "make_abstained_extraction",
    "make_rejected_extraction",
    "make_unavailable_brief",
    "make_unavailable_extraction",
    "parse_strict_json",
]
