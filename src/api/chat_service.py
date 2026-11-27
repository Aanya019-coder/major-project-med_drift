"""Demo-mode chat orchestration shared by the API and presentation UI."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from demo import build_offline_demo_components, process_question
from src.common.i18n import detect_script
from src.ledger.patient_ledger import PatientLedger
from src.retriever.hybrid_retriever import HybridRetriever
from src.triage import TriageGate

DISCLAIMER = "This is general health information, not a diagnosis."
GREETING_TEXT = (
    "Hello — I can help with general health-information questions in English, Hindi, "
    "or Hinglish. Please tell me the symptom or health topic you would like to understand."
)
CLARIFICATION_TEXT = (
    "Please enter a meaningful health-information question or symptom so I can look for "
    "relevant evidence."
)
IRRELEVANT_EVIDENCE_TEXT = (
    "I do not have relevant evidence in the available sources to answer that safely. "
    "Please ask a general health-information question about a supported topic, or consult a clinician."
)
INSUFFICIENT_EVIDENCE_TEXT = (
    "I do not have enough relevant information in the available sources to answer safely."
)
RESPONSE_LANGUAGE_CODES = {"English": "en", "हिन्दी": "hi", "Hinglish": "hi"}
RESPONSE_SCRIPTS = {"English": "en", "हिन्दी": "devanagari", "Hinglish": "roman_hindi"}


def _localized_fixed_text(text: str, response_language: str) -> str:
    """Translate fixed demo guidance while preserving source-backed medical text."""
    localized = {
        "हिन्दी": {
            GREETING_TEXT: "नमस्कार — मैं अंग्रेज़ी, हिन्दी या Hinglish में सामान्य स्वास्थ्य जानकारी समझने में मदद कर सकता हूँ। कृपया लक्षण या स्वास्थ्य विषय बताइए।",
            CLARIFICATION_TEXT: "कृपया स्वास्थ्य विषय या लक्षण के बारे में स्पष्ट प्रश्न लिखें।",
            IRRELEVANT_EVIDENCE_TEXT: "उपलब्ध स्रोतों में इस प्रश्न का सुरक्षित उत्तर देने के लिए प्रासंगिक प्रमाण नहीं मिला। कृपया किसी उपलब्ध स्वास्थ्य विषय के बारे में पूछें या चिकित्सक से सलाह लें।",
            INSUFFICIENT_EVIDENCE_TEXT: "उपलब्ध स्रोतों में सुरक्षित उत्तर देने के लिए पर्याप्त जानकारी नहीं है। कृपया चिकित्सक से सलाह लें।",
        },
        "Hinglish": {
            GREETING_TEXT: "Namaste — main English, Hindi ya Hinglish mein general health information samajhne mein madad kar sakta hoon. Apna symptom ya health topic batayein.",
            CLARIFICATION_TEXT: "Kripya health topic ya symptom ke baare mein ek clear sawaal likhein.",
            IRRELEVANT_EVIDENCE_TEXT: "Available sources mein is sawaal ka safe jawab dene ke liye relevant evidence nahi mila. Kisi supported health topic ke baare mein poochhein ya clinician se salah lein.",
            INSUFFICIENT_EVIDENCE_TEXT: "Available sources mein safe jawab dene ke liye kaafi jaankari nahi hai. Kripya clinician se salah lein.",
        },
    }
    return localized.get(response_language, {}).get(text, text)


def _localize_verified_answer(
    answer: str,
    response_language: str,
    citations: list[str] | None = None,
    abstained: bool = False,
) -> str:
    """Localize response framing and medical body using the Localizer.
    Returns localized_text string.
    """
    if response_language == "English":
        return answer

    from src.common.schemas import StructuredAnswer
    from src.localizer import get_localizer

    target_script = RESPONSE_SCRIPTS.get(response_language, "devanagari")
    localizer = get_localizer()
    structured = StructuredAnswer(
        short_answer=answer,
        citations=citations or [],
        abstained=abstained,
    )
    localized = localizer.localize(structured, target_script=target_script)
    return localized.to_text()
_GREETING_PATTERN = re.compile(
    r"^(?:hi|hello|hey|namaste|namaskar|good\s+(?:morning|afternoon|evening))(?:\s+there)?[!,. ]*$",
    re.IGNORECASE,
)
_REPEATED_TEXT_PATTERN = re.compile(r"^(.)\1{2,}$", re.DOTALL)
_WORD_PATTERN = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
_QUERY_STOPWORDS = {
    "about",
    "and",
    "are",
    "can",
    "does",
    "for",
    "from",
    "have",
    "home",
    "how",
    "information",
    "is",
    "it",
    "management",
    "mentioned",
    "the",
    "this",
    "what",
    "when",
    "with",
}


def input_kind(message: str) -> str:
    """Classify only greetings and clearly non-meaningful input before retrieval."""
    compact = " ".join(message.split())
    if not compact:
        return "clarify"
    if _GREETING_PATTERN.fullmatch(compact):
        return "greeting"
    letters_only = "".join(character for character in compact if character.isalpha())
    if len(letters_only) < 2 or _REPEATED_TEXT_PATTERN.fullmatch(letters_only.casefold()):
        return "clarify"
    return "query"


def evidence_is_relevant(query: str, chunks: list[object]) -> bool:
    """Require at least one meaningful rewritten-query term in retrieved evidence.

    This lightweight guard is deliberately conservative: it does not diagnose or
    classify health topics, and it only rejects an answer when none of the useful
    query terms occur in any retrieved chunk's actual metadata or text.
    """
    terms = {
        term.casefold()
        for term in _WORD_PATTERN.findall(query)
        if term.casefold() not in _QUERY_STOPWORDS
    }
    if not terms or not chunks:
        return False
    evidence_text = " ".join(
        " ".join(
            str(getattr(chunk, field_name, "")) for field_name in ("topic", "section", "text")
        ).casefold()
        for chunk in chunks
    )
    return any(term in evidence_text for term in terms)


@dataclass
class DemoChatService:
    """Keep per-conversation ledgers while using the existing offline demo path.

    This deliberately uses the deterministic generator and verifier from
    ``demo.py``.  It is a presentation-safe adapter, not a live clinical model
    service.
    """

    retriever: object
    generator: object
    verifier: object
    triage_gate: TriageGate = field(default_factory=TriageGate)
    ledgers: dict[str, PatientLedger] = field(default_factory=dict)
    turn_counts: dict[str, int] = field(default_factory=dict)
    user_messages: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def create_default(cls) -> DemoChatService:
        generator, verifier = build_offline_demo_components()
        return cls(
            retriever=HybridRetriever(),
            generator=generator,
            verifier=verifier,
            triage_gate=TriageGate(),
        )

    def reply(
        self,
        message: str,
        conversation_id: str,
        response_language: str | None = None,
    ) -> dict:
        disposition = input_kind(message)
        script = detect_script(message)
        language = "hi" if script in {"devanagari", "roman_hindi"} else "en"
        selected_language = response_language or (
            "Hinglish" if script == "roman_hindi" else "हिन्दी" if script == "devanagari" else "English"
        )
        if disposition == "greeting":
            return self._safe_response(
                conversation_id, GREETING_TEXT, language, script, selected_language
            )
        if disposition == "clarify":
            return self._safe_response(
                conversation_id, CLARIFICATION_TEXT, language, script, selected_language
            )

        ledger = self.ledgers.setdefault(conversation_id, PatientLedger())
        turn_id = self.turn_counts.get(conversation_id, 0) + 1
        conv_messages = self.user_messages.setdefault(conversation_id, [])
        result = process_question(
            message,
            self.retriever,
            self.generator,
            self.verifier,
            ledger=ledger,
            turn_id=turn_id,
            response_language=RESPONSE_LANGUAGE_CODES[selected_language],
            response_script=RESPONSE_SCRIPTS[selected_language],
            triage_gate=self.triage_gate,
            recent_user_messages=conv_messages[-2:] if conv_messages else None,
        )
        self.turn_counts[conversation_id] = turn_id
        conv_messages.append(message)

        # --- Emergency triage: bypass normal answer flow ---
        if result.is_emergency:
            return {
                "conversation_id": conversation_id,
                "answer": result.verified_answer.final_text,
                "english_original": result.verified_answer.final_text,
                "citations": [],
                "sources": [],
                "abstained": True,
                "detected_language": result.detected_language,
                "detected_script": result.detected_script,
                "demo_mode": True,
                "mode_note": "EMERGENCY TRIAGE: immediate safe response, LLM bypassed.",
                "response_language": selected_language,
                "is_emergency": True,
                "triage_categories": result.triage_result.matched_rules if result.triage_result else [],
            }

        if not result.verified_answer.abstained and not evidence_is_relevant(
            result.standalone_query, result.chunks
        ):
            return self._safe_response(
                conversation_id,
                IRRELEVANT_EVIDENCE_TEXT,
                result.detected_language,
                result.detected_script,
                selected_language,
            )
        if result.verified_answer.abstained:
            return self._safe_response(
                conversation_id,
                INSUFFICIENT_EVIDENCE_TEXT,
                result.detected_language,
                result.detected_script,
                selected_language,
            )
        cited_ids = set(result.verified_answer.citations)
        sources = [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "source_id": chunk.source_id,
                "source_title": chunk.source_title,
                "document_id": chunk.document_id,
                "chunk_position": chunk.chunk_position,
                "url": chunk.url,
                "section": chunk.section,
                "page": chunk.page,
                "topic": chunk.topic,
                "license": chunk.license,
                "excerpt": chunk.text,
            }
            for chunk in result.chunks
            if chunk.chunk_id in cited_ids
        ]
        loc_ans = _localize_verified_answer(
            result.verified_answer.final_text,
            selected_language,
            citations=result.verified_answer.citations,
            abstained=result.verified_answer.abstained,
        )
        return {
            "conversation_id": conversation_id,
            "answer": loc_ans,
            "english_original": result.verified_answer.final_text,
            "citations": result.verified_answer.citations,
            "sources": sources,
            "abstained": result.verified_answer.abstained,
            "detected_language": result.detected_language,
            "detected_script": result.detected_script,
            "demo_mode": True,
            "mode_note": "DEMO/MOCK MODE: generation and verification are deterministic mocks; retrieval uses the local knowledge base.",
            "response_language": selected_language,
        }

    def forget_conversation(self, conversation_id: str) -> bool:
        """Remove one in-memory patient ledger, turn counter, and message history."""
        existed = conversation_id in self.ledgers or conversation_id in self.turn_counts
        self.ledgers.pop(conversation_id, None)
        self.turn_counts.pop(conversation_id, None)
        self.user_messages.pop(conversation_id, None)
        return existed

    @staticmethod
    def _safe_response(
        conversation_id: str,
        answer: str,
        language: str,
        script: str,
        response_language: str = "English",
    ) -> dict:
        """Return a no-evidence response without fabricated citations or sources."""
        disclaimer = {
            "English": DISCLAIMER,
            "हिन्दी": "यह सामान्य स्वास्थ्य जानकारी है, निदान नहीं।",
            "Hinglish": "Yeh general health information hai, diagnosis nahi.",
        }[response_language]
        return {
            "conversation_id": conversation_id,
            "answer": f"{_localized_fixed_text(answer, response_language)}\n\n{disclaimer}",
            "english_original": f"{answer}\n\n{DISCLAIMER}",
            "citations": [],
            "sources": [],
            "abstained": True,
            "detected_language": language,
            "detected_script": script,
            "demo_mode": True,
            "mode_note": "DEMO/MOCK MODE: generation and verification are deterministic mocks; retrieval uses the local knowledge base.",
            "response_language": response_language,
        }
