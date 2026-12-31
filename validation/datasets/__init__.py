"""Data registry and split contract for realism experiments."""

from .archive import archived_split_cases, historical_report
from .registry import load_registry, register, report

__all__ = ["archived_split_cases", "historical_report", "load_registry", "register", "report"]
