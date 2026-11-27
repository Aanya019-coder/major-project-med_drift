"""
Script and language utilities for English, Hindi (Devanagari), and Hinglish (Roman Hindi).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal
import yaml

ScriptType = Literal["en", "devanagari", "roman_hindi", "unknown"]

DEVANAGARI_RANGE = re.compile(r"[\u0900-\u097F]")
DEVANAGARI_DIGITS = re.compile(r"[\u0966-\u096F]")

# High-signal single markers that unambiguously indicate Roman Hindi (Hinglish)
HIGH_SIGNAL_HINGLISH_WORDS = {
    "kya", "hai", "hain", "khansi", "bukhar", "dard", "nahi", "nhi", "nahin",
    "kyun", "kyu", "mujhe", "mera", "meri", "chahiye", "kaise", "karein", "karna",
    "gharelu", "upay", "jalan", "peena", "peeyun", "gale", "seene", "dawa", "dawai",
    "sirdard", "badhazmi", "aaram", "theek", "thik", "batayein", "batao", "samasya",
}

# Broader Hinglish vocabulary for code-mixed detection
HINGLISH_MARKERS = HIGH_SIGNAL_HINGLISH_WORDS | {
    "sar", "sir", "pet", "gala", "se", "ko", "ka", "ki", "ke", "ho", "raha",
    "rahi", "rahe", "tha", "thi", "the", "aur", "ya", "par", "bhi", "bahut",
    "sirf", "lekin", "kab", "kahan", "kuch", "kisko", "hum", "aap", "tum",
    "din", "raat", "subah", "shaam", "ghante", "paani", "garm", "thand", "thandi",
    "ulti", "dast", "chakkar", "kamzori", "thakan", "khana", "khayein", "lena",
    "goli", "chammach", "doctor", "hospital"
}


def normalize_script_name(name: str | None) -> ScriptType:
    """Normalize language or script aliases to canonical ScriptType."""
    if not name:
        return "en"
    cleaned = name.strip().lower()
    if cleaned in {"devanagari", "hi", "hindi", "हिन्दी"}:
        return "devanagari"
    if cleaned in {"roman_hindi", "hinglish", "roman", "roman-hindi"}:
        return "roman_hindi"
    if cleaned in {"en", "english", "eng"}:
        return "en"
    return "en"


def detect_script(text: str) -> ScriptType:
    """
    Detect whether the input text is written in Devanagari script,
    English, or Roman-script Hindi (Hinglish).
    Handles short queries, mixed words, and Devanagari digits.
    """
    if not text or not text.strip():
        return "unknown"

    # Check for Devanagari characters or Devanagari digits
    if DEVANAGARI_RANGE.search(text) or DEVANAGARI_DIGITS.search(text):
        return "devanagari"

    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    if not words:
        return "en"

    # Any high-signal marker triggers Roman Hindi immediately for short queries
    if any(w in HIGH_SIGNAL_HINGLISH_WORDS for w in words):
        return "roman_hindi"

    matches = sum(1 for w in words if w in HINGLISH_MARKERS)
    ratio = matches / len(words)

    # If at least 15% of words or 2+ distinct markers are Roman-Hindi keywords
    if ratio >= 0.15 or matches >= 2:
        return "roman_hindi"

    return "en"


def load_i18n_config(target_script: str | ScriptType, base_dir: Path | None = None) -> dict[str, Any]:
    """Load reviewed fixed strings YAML for the given script."""
    canonical = normalize_script_name(target_script)
    script_file_map = {
        "en": "en.yaml",
        "devanagari": "hi.yaml",
        "roman_hindi": "hinglish.yaml",
    }
    filename = script_file_map.get(canonical, "en.yaml")
    base = base_dir or Path(__file__).resolve().parents[2] / "configs" / "i18n"
    config_path = base / filename
    if not config_path.is_file():
        # Fallback to English if target YAML is missing
        config_path = base / "en.yaml"
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def load_medical_glossary(base_dir: Path | None = None) -> list[dict[str, str]]:
    """Load the medical glossary mapping English, Devanagari, and Roman Hindi terms."""
    base = base_dir or Path(__file__).resolve().parents[2] / "configs" / "i18n"
    glossary_path = base / "medical_glossary.yaml"
    if glossary_path.is_file():
        with glossary_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            return data.get("terms", [])
    return []

