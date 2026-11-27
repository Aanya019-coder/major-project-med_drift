"""
MedDriftGuard Localizer Package.
Provides verified localization for English, Devanagari Hindi, and Roman Hinglish.
"""

from src.localizer.base import Localizer, get_localizer
from src.localizer.llm_localizer import LLMLocalizer
from src.localizer.offline_localizer import OfflineLocalizer
from src.localizer.safety import LocalizationSafetyValidator, format_safe_fallback

__all__ = [
    "Localizer",
    "get_localizer",
    "OfflineLocalizer",
    "LLMLocalizer",
    "LocalizationSafetyValidator",
    "format_safe_fallback",
]
