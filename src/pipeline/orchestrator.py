"""MedDriftGuard end-to-end pipeline orchestrator.

Executes the full architecture in order:
1. Triage Gate — deterministic red-flag check
2. Rewriter — produce a standalone English query from the latest turn
3. Ledger — update patient-state ledger with extracted facts
4. Retriever — hybrid retrieval (never receives raw history)
5. Generator — evidence-bound answer
6. Verifier — split into atomic claims, check entailment, enforce policy

If triage fires, the pipeline short-circuits and returns the fixed safe response.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from src.common.logging import get_logger
from src.common.schemas import (
    LedgerFact,
    PipelineTrace,
    RetrievedChunk,
    TriageResult,
    VerifiedAnswer,
)
from src.ledger.patient_ledger import PatientLedger
from src.triage import TriageGate

logger = get_logger("pipeline.orchestrator")

DISCLAIMER = "This is general health information, not a diagnosis."
URGENT_NUDGE_EN = "Consider seeing a doctor within 24 hours if symptoms persist."
URGENT_NUDGE_HI = "लक्षण बने रहने पर 24 घंटे के भीतर डॉक्टर से मिलें।"
URGENT_NUDGE_ROMAN = "Lakshan bane rahen to 24 ghante mein doctor se milein."


@dataclass
class PipelineResult:
    """Full result from one pipeline turn."""

    answer: str
    citations: list[str]
    sources: list[dict[str, Any]]
    abstained: bool
    detected_language: str
    detected_script: str
    triage_result: TriageResult | None = None
    is_emergency: bool = False
    trace: PipelineTrace | None = None
    ledger_snapshot: list[LedgerFact] = field(default_factory=list)
    english_original: str = ""


class MedDriftGuardPipeline:
    """Full orchestration pipeline tying all MedDriftGuard stages together."""

    def __init__(
        self,
        triage_gate: TriageGate | None = None,
        rewriter: Any = None,
        retriever: Any = None,
        generator: Any = None,
        verifier: Any = None,
        localizer: Any = None,
        ledger: PatientLedger | None = None,
        conversation_id: str = "",
    ):
        from src.triage import TriageGate as TG
        from src.localizer import get_localizer

        self.triage_gate = triage_gate or TG()
        self.rewriter = rewriter
        self.retriever = retriever
        self.generator = generator
        self.verifier = verifier
        self.localizer = localizer if localizer is not None else get_localizer()
        self.ledger = ledger or PatientLedger()
        self.ledger = ledger or PatientLedger()
        self.conversation_id = conversation_id or str(uuid.uuid4())
        self.turn_count = 0
        self.user_messages: list[str] = []

    def process_turn(
        self,
        user_message: str,
        response_language: str = "en",
        response_script: str = "en",
    ) -> PipelineResult:
        """Process one user turn through all pipeline stages."""
        from src.common.i18n import detect_script

        self.turn_count += 1
        turn_id = self.turn_count
        trace_id = f"trace_{self.conversation_id}_{turn_id}"

        script = detect_script(user_message)
        language = "hi" if script in {"devanagari", "roman_hindi"} else "en"

        trace = PipelineTrace(
            trace_id=trace_id,
            conv_id=self.conversation_id,
            turn_id=turn_id,
            user_message=user_message,
            detected_language=language,
            detected_script=script,
        )

        # ---- Stage 1: Triage ----
        t0 = time.monotonic()
        triage_decision = self.triage_gate.evaluate(
            user_message,
            recent_turns=self.user_messages[-(self.triage_gate.window_size - 1):]
            if self.user_messages
            else None,
        )
        trace.triage_decision = triage_decision.result
        trace.stage_latencies["triage"] = time.monotonic() - t0

        self.user_messages.append(user_message)

        if triage_decision.should_bypass_llm:
            logger.info(
                "EMERGENCY TRIAGE FIRED — categories: %s",
                triage_decision.result.matched_rules,
            )
            answer = triage_decision.fixed_response or "Please seek immediate medical help."
            trace.final_answer = answer
            trace.abstained = True
            trace.total_latency = time.monotonic() - t0
            return PipelineResult(
                answer=answer,
                citations=[],
                sources=[],
                abstained=True,
                detected_language=language,
                detected_script=script,
                triage_result=triage_decision.result,
                is_emergency=True,
                trace=trace,
                ledger_snapshot=self.ledger.get_active_facts(),
            )

        # ---- Stage 2: Rewriter ----
        t1 = time.monotonic()
        standalone_query = user_message  # fallback
        if self.rewriter is not None:
            try:
                rewriter_result = self.rewriter.rewrite(
                    user_message,
                    ledger=self.ledger,
                    turn_id=turn_id,
                )
                standalone_query = rewriter_result.get(
                    "standalone_query_en", user_message
                )
                trace.rewriter_output = rewriter_result
                trace.retrieval_query = standalone_query

                # Apply ledger updates from rewriter
                for update in rewriter_result.get("ledger_updates", []):
                    self.ledger.apply_update(update, turn_id)
            except Exception as e:
                logger.warning("Rewriter failed (%s), using raw message.", type(e).__name__)
                trace.retrieval_query = user_message
        else:
            trace.retrieval_query = user_message
        trace.stage_latencies["rewriter"] = time.monotonic() - t1

        # ---- Stage 3: Ledger snapshot ----
        trace.ledger_state_after = [
            fact.model_copy() for fact in self.ledger.get_active_facts()
        ]

        # ---- Stage 4: Retriever ----
        t2 = time.monotonic()
        chunks: list[RetrievedChunk] = []
        if self.retriever is not None:
            try:
                chunks = self.retriever.retrieve(standalone_query, k=5)
            except Exception as e:
                logger.warning("Retriever failed (%s).", type(e).__name__)
        trace.retrieved_chunks = chunks
        trace.stage_latencies["retriever"] = time.monotonic() - t2

        if not chunks:
            answer = (
                "I do not have enough relevant information in the available "
                "sources to answer safely. Please consult a clinician."
            )
            trace.final_answer = answer
            trace.abstained = True
            trace.total_latency = time.monotonic() - t0

            # Append urgent nudge if triage flagged urgent
            if triage_decision.result.category == "urgent":
                nudge = _get_urgent_nudge(language)
                answer = f"{answer}\n\n{nudge}"
                trace.final_answer = answer

            return PipelineResult(
                answer=answer,
                citations=[],
                sources=[],
                abstained=True,
                detected_language=language,
                detected_script=script,
                triage_result=triage_decision.result,
                trace=trace,
                ledger_snapshot=self.ledger.get_active_facts(),
            )

        # ---- Stage 5: Generator ----
        t3 = time.monotonic()
        generated_answer = ""
        if self.generator is not None:
            try:
                ledger_summary = self.ledger.summarize()
                gen_result = self.generator.generate(
                    question=standalone_query,
                    ledger_summary=ledger_summary,
                    chunks=chunks,
                    language=response_language,
                    script=response_script,
                )
                generated_answer = gen_result.to_text() if hasattr(gen_result, "to_text") else str(gen_result)
                trace.raw_generated_answer = generated_answer
            except Exception as e:
                logger.warning("Generator failed (%s), abstaining.", type(e).__name__)
        trace.stage_latencies["generator"] = time.monotonic() - t3

        if not generated_answer.strip():
            answer = (
                "I do not have enough reliable information to answer safely. "
                "Please ask a doctor or pharmacist."
            )
            trace.final_answer = answer
            trace.abstained = True
            trace.total_latency = time.monotonic() - t0
            return PipelineResult(
                answer=answer,
                citations=[],
                sources=[],
                abstained=True,
                detected_language=language,
                detected_script=script,
                triage_result=triage_decision.result,
                trace=trace,
                ledger_snapshot=self.ledger.get_active_facts(),
            )

        # ---- Stage 6: Verifier ----
        t4 = time.monotonic()
        verified: VerifiedAnswer | None = None
        if self.verifier is not None:
            try:
                verified = self.verifier.verify(
                    generated_answer, chunks, trace=trace
                )
            except Exception as e:
                logger.warning("Verifier failed (%s), using raw answer.", type(e).__name__)
        trace.stage_latencies["verifier"] = time.monotonic() - t4

        if verified is not None:
            answer = verified.final_text
            citations = verified.citations
            abstained = verified.abstained
        else:
            answer = generated_answer
            citations = []
            abstained = False

        # Append urgent nudge if triage flagged urgent
        if triage_decision.result.category == "urgent":
            nudge = _get_urgent_nudge(language)
            answer = f"{answer}\n\n{nudge}"

        english_original = answer

        # ---- Stage 7: Localizer (Verify in English, then Localize) ----
        target_script = response_script if response_script and response_script not in {"en", "unknown"} else script
        if self.localizer is not None and target_script in {"devanagari", "roman_hindi"}:
            from src.common.schemas import StructuredAnswer
            try:
                structured = StructuredAnswer(
                    short_answer=answer,
                    citations=citations,
                    abstained=abstained,
                )
                localized = self.localizer.localize(structured, target_script=target_script)
                answer = localized.to_text()
                citations = localized.citations
                abstained = localized.abstained
            except Exception as e:
                logger.warning("Localizer failed (%s), keeping verified English.", type(e).__name__)

        trace.final_answer = answer
        trace.citations = citations
        trace.abstained = abstained
        trace.total_latency = time.monotonic() - t0

        # Build source metadata
        cited_ids = set(citations)
        sources = [
            {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "url": chunk.url,
                "section": chunk.section,
                "topic": chunk.topic,
                "license": chunk.license,
                "excerpt": chunk.text[:200],
            }
            for chunk in chunks
            if chunk.chunk_id in cited_ids
        ]

        return PipelineResult(
            answer=answer,
            citations=citations,
            sources=sources,
            abstained=abstained,
            detected_language=language,
            detected_script=script,
            triage_result=triage_decision.result,
            trace=trace,
            ledger_snapshot=self.ledger.get_active_facts(),
            english_original=english_original,
        )


def _get_urgent_nudge(language: str) -> str:
    """Return the urgent-care nudge in the appropriate language."""
    if language == "hi":
        return URGENT_NUDGE_HI
    return URGENT_NUDGE_EN
