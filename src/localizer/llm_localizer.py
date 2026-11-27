"""
Live LLM-based localizer connecting to Ollama or API providers.
Enforces strict JSON schema validation, post-localization safety invariants,
and automatic fallback to the deterministic offline localizer.
"""

from __future__ import annotations

import json
import os
from typing import Any
import requests

from src.common.i18n import ScriptType, load_i18n_config, normalize_script_name
from src.common.logging import get_logger
from src.common.schemas import StructuredAnswer
from src.localizer.offline_localizer import OfflineLocalizer
from src.localizer.prompt import build_localization_prompts
from src.localizer.safety import LocalizationSafetyValidator, format_safe_fallback

logger = get_logger("localizer.llm")


class LLMLocalizer:
    """Localizer powered by Ollama or external LLM API with strict safety gating."""

    def __init__(
        self,
        provider: str = "ollama",
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 30.0,
        temperature: float = 0.1,
        api_key_env_var: str = "MEDDRIFT_API_KEY",
        offline_fallback: bool = True,
    ):
        self.provider = provider.lower()
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.api_key = os.environ.get(api_key_env_var, "")
        self.offline_fallback = offline_fallback
        self.fallback_localizer = OfflineLocalizer()

    def _call_ollama(self, system_prompt: str, user_prompt: str) -> str:
        endpoint = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model_name,
            "system": system_prompt,
            "prompt": user_prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature},
        }
        resp = requests.post(endpoint, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "")

    def _call_api(self, system_prompt: str, user_prompt: str) -> str:
        # Standard OpenAI/OpenAI-compatible endpoint
        endpoint = f"{self.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        resp = requests.post(endpoint, json=payload, headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def localize(
        self,
        answer: StructuredAnswer,
        target_script: str | ScriptType,
    ) -> StructuredAnswer:
        script = normalize_script_name(target_script)
        if script == "en":
            answer.target_script = "en"
            answer.english_original = answer.to_text()
            return answer

        # Load fixed reviewed i18n data
        i18n = load_i18n_config(script)
        fixed_disclaimer = i18n.get("disclaimer", "यह सामान्य स्वास्थ्य जानकारी है, निदान नहीं।")

        # Fixed text: Abstention does not need LLM translation
        if answer.abstained:
            abstention_msg = i18n.get("abstention", {}).get(
                "insufficient_evidence",
                answer.abstention_reason or "Insufficient evidence.",
            )
            return StructuredAnswer(
                short_answer=abstention_msg,
                general_information="",
                self_care="",
                when_to_see_doctor="",
                citations=[],
                disclaimer=fixed_disclaimer,
                abstained=True,
                abstention_reason=abstention_msg,
                target_script=script,
                english_original=answer.to_text(),
                fallback_used=False,
            )

        english_original = answer.to_text()
        system_prompt, user_prompt = build_localization_prompts(answer.model_dump(), script)

        raw_response = ""
        try:
            if self.provider == "api":
                raw_response = self._call_api(system_prompt, user_prompt)
            else:
                raw_response = self._call_ollama(system_prompt, user_prompt)

            parsed = json.loads(raw_response)

            candidate = StructuredAnswer(
                short_answer=parsed.get("short_answer", ""),
                general_information=parsed.get("general_information", ""),
                self_care=parsed.get("self_care", ""),
                when_to_see_doctor=parsed.get("when_to_see_doctor", ""),
                citations=parsed.get("citations", list(answer.citations)),
                # Fixed strings must NOT come from LLM
                disclaimer=fixed_disclaimer,
                abstained=bool(parsed.get("abstained", False)),
                abstention_reason=parsed.get("abstention_reason"),
                target_script=script,
                english_original=english_original,
                fallback_used=False,
            )

            # Safety verification check
            is_valid, violations = LocalizationSafetyValidator.validate(answer, candidate)
            if is_valid:
                return candidate

            logger.warning("LLM localization violated safety checks: %s", violations)
        except Exception as e:
            logger.info("LLM localizer unavailable or failed (%s). Triggering fallback.", type(e).__name__)

        # Fallback path if LLM fails or safety checks fail
        if self.offline_fallback:
            offline_result = self.fallback_localizer.localize(answer, script)
            offline_result.fallback_used = True
            return offline_result

        return format_safe_fallback(answer, script)
