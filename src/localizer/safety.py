"""
Post-localization safety verifier and deterministic fallback formatter.
Enforces citation locking, zero-dosing, number invariants, and graceful fallbacks.
"""

from __future__ import annotations

import re
from typing import Any
from src.common.i18n import ScriptType, load_i18n_config
from src.common.schemas import StructuredAnswer

# Regex for pharmaceutical dosage patterns (numbers + medicine units)
DOSAGE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|ml|mcg|micrograms?|milligrams?|iu|units?|tablets?|capsules?|goli|chammach)\b",
    re.IGNORECASE,
)

# Citation extraction pattern: matches [chunk_id]
CITATION_PATTERN = re.compile(r"\[([\w-]+)\]")

# Devanagari numerals to ASCII digit mapping
DEVANAGARI_DIGIT_MAP = str.maketrans("०१२३४५६७८९", "0123456789")


def extract_numbers(text: str) -> set[str]:
    """Extract all numbers from text, normalizing Devanagari numerals to ASCII digits."""
    if not text:
        return set()
    normalized = text.translate(DEVANAGARI_DIGIT_MAP)
    # Extract floating point or integer numbers
    found = re.findall(r"\b\d+(?:\.\d+)?\b", normalized)
    return set(found)


def extract_inline_citations(text: str) -> set[str]:
    """Extract all [chunk_id] strings from text."""
    if not text:
        return set()
    return set(CITATION_PATTERN.findall(text))


class LocalizationSafetyValidator:
    """Validates that a localized answer satisfies all safety invariants."""

    @staticmethod
    def validate(
        original: StructuredAnswer,
        localized: StructuredAnswer,
    ) -> tuple[bool, list[str]]:
        """
        Validate safety invariants.
        Returns (is_valid, list_of_violation_reasons).
        """
        violations: list[str] = []

        # If original was abstained, localized must be abstained
        if original.abstained and not localized.abstained:
            violations.append("Localized answer removed abstention status")

        # 1. Citations invariant
        orig_citations = set(original.citations)
        loc_citations = set(localized.citations)
        if orig_citations != loc_citations:
            violations.append(
                f"Citation mismatch: expected {sorted(orig_citations)}, got {sorted(loc_citations)}"
            )

        orig_inline_citations = extract_inline_citations(original.to_text())
        loc_inline_citations = extract_inline_citations(localized.to_text())
        if orig_inline_citations != loc_inline_citations:
            violations.append(
                f"Inline citation tags mismatch: expected {sorted(orig_inline_citations)}, got {sorted(loc_inline_citations)}"
            )

        # 2. Zero-dosing invariant
        full_loc_text = localized.to_text()
        dosage_matches = DOSAGE_PATTERN.findall(full_loc_text)
        if dosage_matches:
            violations.append(f"Prohibited pharmaceutical dosage pattern found: {dosage_matches}")

        # 3. Number preservation invariant: no new numbers allowed
        orig_numbers = extract_numbers(original.to_text())
        loc_numbers = extract_numbers(full_loc_text)
        new_numbers = loc_numbers - orig_numbers
        # Filter out common benign year/hour numbers if present in fixed lead-in (e.g. 24, 112, 108)
        benign_lead_in_numbers = {"24", "112", "108", "14416"}
        disallowed_new_numbers = new_numbers - benign_lead_in_numbers
        if disallowed_new_numbers:
            violations.append(
                f"New numbers introduced in localized answer: {sorted(disallowed_new_numbers)}"
            )

        is_valid = len(violations) == 0
        return is_valid, violations


def format_safe_fallback(
    original: StructuredAnswer,
    target_script: ScriptType,
    reason: str = "Localization check failed",
) -> StructuredAnswer:
    """
    Produce a graceful, safe fallback answer:
    Combines reviewed localized fixed lead-in with the verified English body.
    Never shows corrupted, hallucinated, or ungrounded text.
    """
    i18n = load_i18n_config(target_script)
    disclaimer = i18n.get("disclaimer", original.disclaimer)
    fallback_notice = i18n.get("lead_in", {}).get(
        "fallback_notice",
        "The detailed response below is provided in English based on verified clinical sources:",
    )

    if original.abstained:
        abstention_msg = i18n.get("abstention", {}).get(
            "insufficient_evidence",
            original.abstention_reason or "Insufficient evidence to answer safely.",
        )
        return StructuredAnswer(
            short_answer=abstention_msg,
            general_information="",
            self_care="",
            when_to_see_doctor="",
            citations=[],
            disclaimer=disclaimer,
            abstained=True,
            abstention_reason=abstention_msg,
            target_script=target_script,
            english_original=original.to_text(),
            fallback_used=True,
        )

    # For valid medical answers, provide the localized notice + verified English body
    english_body = original.to_text()
    english_body_clean = re.sub(
        r"\n*This is general health information, not a diagnosis\.\s*$",
        "",
        english_body,
        flags=re.IGNORECASE,
    ).strip()
    lead_in_header = f"{fallback_notice}\n\n{english_body_clean}"

    return StructuredAnswer(
        short_answer=lead_in_header,
        general_information="",
        self_care="",
        when_to_see_doctor="",
        citations=list(original.citations),
        disclaimer=disclaimer,
        abstained=False,
        abstention_reason=None,
        target_script=target_script,
        english_original=english_body,
        fallback_used=True,
    )
