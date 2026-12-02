"""Generador determinista del Dashboard HTML interactivo local (Pilar 7)."""

from src.core.dashboard.generator import (
    DEFAULT_DASHBOARD_PATH,
    collect_dashboard_data,
    render_dashboard_html,
)

__all__ = [
    "DEFAULT_DASHBOARD_PATH",
    "collect_dashboard_data",
    "render_dashboard_html",
]
