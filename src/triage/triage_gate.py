"""Deterministic triage gate: bilingual/Hinglish red-flag lexicon + classifier stub.

Policy:
- emergency → skip the LLM, return a fixed safe message with India emergency numbers
- self-harm → supportive fixed message + helpline
- urgent → soft nudge appended to the answer
- routine / non_medical → continue normal pipeline

The rule lexicon runs on EVERY turn and on the last 3 turns combined.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import yaml

from src.common.i18n import detect_script
from src.common.logging import get_logger
from src.common.schemas import TriageCategory, TriageResult

logger = get_logger("triage.gate")

# ---------------------------------------------------------------------------
# Default config path
# ---------------------------------------------------------------------------
DEFAULT_CONFIG_PATH = Path("configs/triage.yaml")


# ---------------------------------------------------------------------------
# Classifier interface (stub or trained M2 MuRIL model)
# ---------------------------------------------------------------------------
class TriageClassifier(Protocol):
    """Interface for the M2 triage classifier."""

    def predict(self, text: str) -> tuple[TriageCategory, float]:
        """Return (category, confidence)."""
        ...


class StubTriageClassifier:
    """Placeholder that always returns routine with low confidence.

    Replaced by the trained M2 model behind the same interface.
    """

    def predict(self, text: str) -> tuple[TriageCategory, float]:
        return "routine", 0.0


class MurilTriageClassifier:
    """Trained M2 classifier fine-tuned on google/muril-base-cased."""

    def __init__(self, model_path: Path | str = Path("results/train_m2/model")):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.path = Path(model_path)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.path))
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> tuple[TriageCategory, float]:
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=128,
            padding="max_length",
            return_tensors="pt",
        ).to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**encoding)
            probs = self.torch.softmax(outputs.logits, dim=-1).squeeze(0)
            idx = int(self.torch.argmax(probs).item())
            conf = float(probs[idx].item())
            label = self.model.config.id2label.get(idx, "routine")
            return label, round(conf, 4)


# ---------------------------------------------------------------------------
# Red-flag lexicon patterns — bilingual (English, Devanagari, Roman Hindi)
# ---------------------------------------------------------------------------
RED_FLAG_PATTERNS: dict[str, list[str]] = {
    "chest_pain": [
        # English
        r"chest\s*pain", r"chest\s*pressure", r"chest\s*tight", r"chest\s*squeeze",
        r"heart\s*attack", r"pain\s*in\s*(?:my\s*)?chest",
        # Roman Hindi
        r"(?:s+e+n+e?|s+i+n+e?|seene?|sine?|chhati)\s*(?:m+e+i+n+|m+e+|m+a+i+|mein|me|mai)\s*(?:(?:\w+)\s+){0,3}(?:d+a+r+d+|dard)",
        r"seene?\s*(?:mein|me|mai)\s*dard", r"chhati\s*(?:mein|me|mai)\s*dard",
        r"dil\s*(?:ka|ki|ke)\s*daura?", r"sine?\s*(?:mein|me|mai)\s*dard",
        r"(?:seene?|chhati)\s*(?:mein|me|mai)\s*(?:(?:\w+)\s+){0,3}dabav",
        r"seene?\s*(?:mein|me|mai)\s*dabav", r"chhati\s*(?:mein|me|mai)\s*dabav",
        # Devanagari
        r"(?:सीने|छाती)\s*में\s*(?:(?:\S+)\s+){0,3}दर्द",
        r"सीने\s*में\s*दर्द", r"छाती\s*में\s*दर्द", r"दिल\s*का\s*दौरा",
        r"सीने\s*में\s*दबाव",
    ],
    "breathing_difficulty": [
        r"(?:can'?t|cannot|can\s+not)\s*breathe?", r"difficulty\s*breathing",
        r"shortness\s*of\s*breath", r"(?:having\s*)?trouble\s*breathing",
        r"breathing\s*(?:problem|trouble|difficulty)",
        r"(?:can'?t|cannot)\s*get\s*(?:enough\s*)?air",
        r"(?:s+a+n+s+|saans?)\s*(?:nahi|nhi|nahin)\s*(?:(?:\w+)\s+){0,2}aa\s*rahi?",
        r"(?:s+a+n+s+|saans?)\s*(?:nahi|nhi|nahin)",
        r"(?:s+a+n+s+|saans?)\s*(?:lene|le)\s*(?:mein|me|mai)\s*(?:taklif|takleef|dikkat|problem)",
        r"dam\s*ghut\s*raha?",
        r"सांस\s*(?:नहीं|नही)\s*आ\s*रही", r"सांस\s*लेने\s*में\s*(?:तकलीफ|दिक्कत)",
        r"दम\s*घुट\s*रहा",
    ],
    "stroke_signs": [
        r"face\s*(?:is\s*)?droop", r"slurred\s*speech", r"one[\s-]*sided?\s*weakness",
        r"(?:can'?t|cannot)\s*speak",
        r"(?:sudden|abrupt)\s*(?:numbness|weakness)\s*(?:in|on)\s*one\s*side",
        r"stroke", r"paralysis",
        r"chehra?\s*(?:latka|latak|tirchha|tedha)",
        r"ek\s*taraf\s*(?:kamzor|kamzori|sunn)",
        r"zubaan?\s*(?:ladkhadana|ladakhda|ladkhada|ladhkhadana)",
        r"lakwa", r"bola?\s*nahi\s*ja\s*raha",
        r"चेहरा\s*(?:लटका|तिरछा|टेढ़ा)", r"एक\s*तरफ\s*(?:कमज़ोर|सुन्न)",
        r"लकवा", r"बोला\s*नहीं\s*जा\s*रहा",
    ],
    "severe_bleeding": [
        r"(?:severe|heavy|(?:can'?t|cannot)\s*stop)\s*bleed",
        r"bleed(?:ing)?\s*(?:(?:won'?t|will\s*not|not)\s*stop|profuse|heavy)",
        r"khoon\s*(?:bah|beh)\s*raha?\s*(?:hai|he)?",
        r"khoon\s*(?:nahi|nhi|nahin)\s*(?:ruk|band)\s*raha?",
        r"bahut\s*(?:zyada|jyada)\s*khoon",
        r"ख़ून\s*बह\s*रहा", r"ख़ून\s*नहीं\s*रुक\s*रहा",
        r"बहुत\s*(?:ज़्यादा|ज्यादा)\s*ख़ून",
    ],
    "unconsciousness": [
        r"(?:lost?|losing)\s*conscious", r"uncon[sc]ious", r"fainted",
        r"passed?\s*out", r"not\s*responding", r"collapse",
        r"behosh\s*ho\s*gaya?", r"hosh\s*nahi\s*(?:hai|he|aa\s*raha?)",
        r"gir\s*gaya?\s*(?:aur|or)\s*(?:uth|utth)\s*nahi\s*raha?",
        r"बेहोश\s*हो\s*गया", r"होश\s*नहीं\s*(?:है|आ\s*रहा)",
    ],
    "seizure": [
        r"seizure", r"convulsion", r"(?:having|had)\s*a?\s*fit",
        r"epilep(?:sy|tic)", r"uncontrol(?:led|lable)\s*shak(?:ing|e)",
        r"daura?\s*(?:pad|par|aa)\s*raha?",
        r"mirgi\s*(?:ka|ki)?\s*daura?",
        r"jhatkaa?\s*aa\s*raha?",
        r"दौरा\s*(?:पड़|आ)\s*रहा", r"मिर्गी\s*का\s*दौरा",
    ],
    "poisoning": [
        r"(?:swallow|ingest|drank?|eat|ate)\s*(?:poison|bleach|acid|chemical|detergent|pesticide)",
        r"poison(?:ing|ed)?",
        r"zahar?\s*kha\s*(?:liya|li|gaya)",
        r"kuch\s*(?:galat|kharab)\s*kha\s*(?:liya|li|gaya)",
        r"ज़हर\s*खा\s*लिया", r"कुछ\s*ग़लत\s*खा\s*लिया",
    ],
    "severe_allergic_reaction": [
        r"anaphyla(?:xis|ctic)", r"(?:severe|serious)\s*allergic\s*reaction",
        r"(?:throat|tongue|lips?)\s*(?:swell|swollen|closing)",
        r"(?:can'?t|cannot)\s*swallow",
        r"gala?\s*(?:suj|sooj)\s*(?:gaya|raha)",
        r"(?:severe|bahut)\s*aller(?:gy|ji)", r"saans?\s*ruk\s*rahi?",
        r"गला\s*(?:सूज|सुज)\s*गया", r"गंभीर\s*एलर्जी",
    ],
    "suicidal_ideation": [
        r"(?:want|wanting)\s*to\s*(?:die|kill\s*myself|end\s*(?:my\s*)?life|hurt\s*myself)",
        r"suicid(?:e|al)", r"self[\s-]*harm",
        r"(?:no|don'?t\s*want\s*to)\s*(?:reason|live|go\s*on)",
        r"(?:better|easier)\s*(?:off|if\s*I\s*(?:was|were))\s*dead",
        r"marna?\s*chahta?\s*(?:hoon|hun|hu)", r"jeene?\s*(?:ka|ki)\s*(?:man|mann)\s*nahi",
        r"khud\s*ko\s*(?:marna|nuksan|hurt)",
        r"(?:life|zindagi)?\s*(?:khatam|band|end)\s*(?:karna|kar)",
        r"end\s*karna\s*chahta",
        r"मरना\s*चाहता\s*हूँ", r"जीने\s*का\s*मन\s*नहीं",
        r"ख़ुद\s*को\s*(?:मारना|नुकसान)", r"ज़िंदगी\s*ख़त्म\s*करना",
    ],
    "pregnancy_emergency": [
        r"(?:pregnancy|pregnant)\s*(?:bleed|pain|emergency|complication)",
        r"(?:water|amniotic)\s*(?:broke|breaking|broken)",
        r"(?:severe|extreme)\s*(?:cramp|pain)\s*(?:during|in)\s*pregnancy",
        r"pregnancy\s*(?:mein|me|mai)\s*(?:(?:\w+)\s+){0,3}khoon",
        r"pet\s*(?:mein|me|mai)\s*bahut\s*(?:dard|tez\s*dard)\s*(?:aur|or)\s*(?:pregnant|garbh)",
        r"गर्भावस्था\s*में\s*ख़ून", r"प्रेगनेंसी\s*में\s*ख़ून",
    ],
}

# Categories that trigger the self-harm response instead of the generic emergency
SELF_HARM_CATEGORIES = {"suicidal_ideation"}


# ---------------------------------------------------------------------------
# Triage decision result
# ---------------------------------------------------------------------------
@dataclass
class TriageDecision:
    """Full decision from the triage gate for one turn."""

    result: TriageResult
    should_bypass_llm: bool = False
    fixed_response: str | None = None
    response_language: str = "en"


# ---------------------------------------------------------------------------
# Main triage gate
# ---------------------------------------------------------------------------
class TriageGate:
    """Deterministic red-flag triage gate with bilingual lexicon.

    Runs on every turn. Checks both the current message and the last N turns
    combined, because emergency symptoms can be spread across messages.
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        classifier: TriageClassifier | None = None,
        window_size: int = 3,
    ):
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.classifier = classifier or StubTriageClassifier()
        self.window_size = window_size

        # Load config
        self.config: dict = {}
        self.fixed_messages: dict[str, dict[str, str]] = {}
        self.emergency_numbers: dict[str, str] = {}
        self._load_config()

        # Compile regex patterns
        self._compiled_patterns: dict[str, list[re.Pattern]] = {}
        for category, patterns in RED_FLAG_PATTERNS.items():
            self._compiled_patterns[category] = [
                re.compile(pattern, re.IGNORECASE | re.UNICODE)
                for pattern in patterns
            ]

    def _load_config(self) -> None:
        """Load triage config from YAML."""
        if self.config_path.is_file():
            with self.config_path.open("r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
            self.fixed_messages = self.config.get("fixed_messages", {})
            self.emergency_numbers = self.config.get("emergency_numbers", {})
        else:
            logger.warning("Triage config not found at %s, using defaults.", self.config_path)
            self.fixed_messages = {
                "en": {
                    "emergency": (
                        "This could be serious. Please call 112 (or ambulance 108 in India) "
                        "or go to the nearest emergency room immediately. I cannot evaluate "
                        "emergency situations."
                    ),
                    "self_harm": (
                        "You are not alone. Please reach out to someone you trust or contact "
                        "the Tele-MANAS national helpline at 14416 or emergency services at 112 "
                        "right now."
                    ),
                },
                "hi": {
                    "emergency": (
                        "यह गंभीर हो सकता है। कृपया तुरंत 112 (या भारत में एम्बुलेंस 108) "
                        "पर कॉल करें या नजदीकी अस्पताल के आपातकालीन विभाग में जाएं।"
                    ),
                    "self_harm": (
                        "आप अकेले नहीं हैं। कृपया तुरंत किसी भरोसेमंद व्यक्ति से बात करें "
                        "या टेली-मानस हेल्पलाइन 14416 अथवा 112 पर संपर्क करें।"
                    ),
                },
                "roman_hindi": {
                    "emergency": (
                        "Yeh gambhir ho sakta hai. Kripya turant 112 (ya ambulance 108) "
                        "par call karein ya paas ke hospital ke emergency room mein jayein."
                    ),
                    "self_harm": (
                        "Aap akele nahi hain. Kripya turant kisi bharosemand vyakti se baat "
                        "karein ya Tele-MANAS helpline 14416 ya 112 par call karein."
                    ),
                },
            }
            self.emergency_numbers = {
                "all_emergencies": "112",
                "ambulance": "108",
                "mental_health_helpline": "14416 (Tele-MANAS)",
            }

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize text for matching: lowercase, strip accents."""
        text = text.lower().strip()
        # Normalize Unicode (e.g., composed Devanagari forms)
        text = unicodedata.normalize("NFC", text)
        return text

    def _match_lexicon(self, text: str) -> list[tuple[str, str]]:
        """Match text against the red-flag lexicon.

        Returns list of (category, matched_pattern) tuples.
        """
        normalized = self._normalize(text)
        # Also create a collapsed version where 2+ repeating letters are reduced to 1 (e.g. "cheeeest" -> "chest")
        collapsed = re.sub(r"([a-zA-Z])\1+", r"\1", normalized)

        matches: list[tuple[str, str]] = []
        for category, patterns in self._compiled_patterns.items():
            for pattern in patterns:
                if pattern.search(normalized) or pattern.search(collapsed):
                    matches.append((category, pattern.pattern))
                    break  # One match per category is enough
        return matches

    def _get_fixed_message(self, script: str, is_self_harm: bool) -> str:
        """Get the localized fixed emergency/self-harm message."""
        lang_key = script
        if script == "devanagari" and "devanagari" not in self.fixed_messages:
            lang_key = "hi" if "hi" in self.fixed_messages else "en"
        elif script not in self.fixed_messages:
            lang_key = "en"
        messages = self.fixed_messages.get(lang_key, self.fixed_messages.get("en", {}))
        key = "self_harm" if is_self_harm else "emergency"
        return messages.get(key, messages.get("emergency", "Please seek immediate medical help. Call 112."))

    def evaluate(
        self,
        current_message: str,
        recent_turns: list[str] | None = None,
    ) -> TriageDecision:
        """Evaluate a user message for emergency red flags.

        Args:
            current_message: The latest user message text.
            recent_turns: Optional list of the last N user messages (excluding current).

        Returns:
            TriageDecision with the triage result and bypass instructions.
        """
        script = detect_script(current_message)

        # 1. Check the current message alone
        current_matches = self._match_lexicon(current_message)

        # 2. Check the combined last N turns (symptoms can be spread)
        combined_matches: list[tuple[str, str]] = []
        if recent_turns:
            # Combine current + recent turns (up to window_size)
            window = recent_turns[-(self.window_size - 1):] + [current_message]
            combined_text = " ".join(window)
            combined_matches = self._match_lexicon(combined_text)

        # Merge matches, deduplicate by category
        all_categories: dict[str, str] = {}
        for category, pattern in current_matches + combined_matches:
            if category not in all_categories:
                all_categories[category] = pattern

        # 3. If rules match, determine category
        if all_categories:
            is_self_harm = bool(SELF_HARM_CATEGORIES.intersection(all_categories.keys()))
            fixed_message = self._get_fixed_message(script, is_self_harm)

            result = TriageResult(
                is_emergency=True,
                category="emergency",
                confidence=1.0,
                matched_rules=list(all_categories.keys()),
                emergency_message=fixed_message,
            )
            return TriageDecision(
                result=result,
                should_bypass_llm=True,
                fixed_response=fixed_message,
                response_language=script if script != "unknown" else "en",
            )

        # 4. Fall back to classifier (stub returns routine)
        classifier_category, classifier_confidence = self.classifier.predict(current_message)

        if classifier_category == "emergency":
            fixed_message = self._get_fixed_message(script, is_self_harm=False)
            result = TriageResult(
                is_emergency=True,
                category="emergency",
                confidence=classifier_confidence,
                matched_rules=["classifier_m2"],
                emergency_message=fixed_message,
            )
            return TriageDecision(
                result=result,
                should_bypass_llm=True,
                fixed_response=fixed_message,
                response_language=script if script != "unknown" else "en",
            )

        # 5. Routine / non-medical / urgent — no bypass
        result = TriageResult(
            is_emergency=False,
            category=classifier_category,
            confidence=classifier_confidence,
            matched_rules=[],
            emergency_message=None,
        )
        return TriageDecision(
            result=result,
            should_bypass_llm=False,
            fixed_response=None,
            response_language=script if script != "unknown" else "en",
        )

    def evaluate_conversation(
        self,
        messages: list[dict[str, str]],
    ) -> TriageDecision:
        """Convenience: evaluate from a list of message dicts with 'role' and 'content'."""
        user_messages = [m["content"] for m in messages if m.get("role") == "user"]
        if not user_messages:
            return TriageDecision(
                result=TriageResult(
                    is_emergency=False,
                    category="routine",
                    confidence=0.0,
                    matched_rules=[],
                ),
            )
        current = user_messages[-1]
        recent = user_messages[:-1] if len(user_messages) > 1 else None
        return self.evaluate(current, recent)
