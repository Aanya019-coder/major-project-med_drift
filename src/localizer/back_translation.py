"""
Optional back-translation semantic verification.
Translates localized text back to English and evaluates lexical/semantic alignment.
"""

from __future__ import annotations

import re
from typing import Any
from src.common.schemas import StructuredAnswer


class BackTranslationChecker:
    """Verifies that the localized text preserves semantic meaning upon back-translation."""

    def __init__(self, similarity_threshold: float = 0.70):
        self.similarity_threshold = similarity_threshold

    @staticmethod
    def _token_jaccard(text1: str, text2: str) -> float:
        """Compute token-level Jaccard similarity between two texts."""
        words1 = set(re.findall(r"\b\w+\b", text1.lower()))
        words2 = set(re.findall(r"\b\w+\b", text2.lower()))
        if not words1 or not words2:
            return 0.0
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        return len(intersection) / len(union)

    def verify_similarity(
        self,
        original_english: str,
        back_translated_english: str,
    ) -> tuple[bool, float]:
        """
        Check if back-translated English matches original English within threshold.
        Returns (is_acceptable, similarity_score).
        """
        score = self._token_jaccard(original_english, back_translated_english)
        is_acceptable = score >= self.similarity_threshold
        return is_acceptable, score
