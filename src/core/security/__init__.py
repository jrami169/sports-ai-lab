"""Módulo de seguridad contra Prompt Injection y datos no confiables (Pilar 5)."""

from src.core.security.guardrails import (
    SECURITY_SYSTEM_PREAMBLE,
    SanitizationReport,
    sanitize_untrusted_text,
    strip_html_and_control_chars,
    validate_llm_output_safety,
    wrap_untrusted_documents,
)

__all__ = [
    "SECURITY_SYSTEM_PREAMBLE",
    "SanitizationReport",
    "sanitize_untrusted_text",
    "strip_html_and_control_chars",
    "validate_llm_output_safety",
    "wrap_untrusted_documents",
]
