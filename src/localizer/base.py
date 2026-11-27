"""
Base protocol and factory for MedDriftGuard localizers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol
import yaml

from src.common.i18n import ScriptType
from src.common.schemas import StructuredAnswer
from src.localizer.llm_localizer import LLMLocalizer
from src.localizer.offline_localizer import OfflineLocalizer


class Localizer(Protocol):
    """Protocol for localization components."""

    def localize(
        self,
        answer: StructuredAnswer,
        target_script: str | ScriptType,
    ) -> StructuredAnswer:
        """Localize an English structured answer into target script."""
        ...


def get_localizer(config_path: Path | None = None) -> Localizer:
    """Construct configured localizer based on configs/models.yaml."""
    cfg_file = config_path or Path(__file__).resolve().parents[2] / "configs" / "models.yaml"
    cfg: dict[str, Any] = {}
    if cfg_file.is_file():
        with cfg_file.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    localizer_cfg = cfg.get("localizer", {})
    provider = localizer_cfg.get("provider", "offline").lower()

    if provider in {"ollama", "api"}:
        return LLMLocalizer(
            provider=provider,
            model_name=localizer_cfg.get("model_name", "Qwen/Qwen2.5-3B-Instruct"),
            base_url=localizer_cfg.get("base_url", "http://127.0.0.1:11434"),
            timeout=float(localizer_cfg.get("timeout", 30.0)),
            temperature=float(localizer_cfg.get("temperature", 0.1)),
            offline_fallback=bool(localizer_cfg.get("offline_fallback", True)),
        )

    return OfflineLocalizer()
