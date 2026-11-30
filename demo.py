"""Simple terminal demo for the existing MedDriftGuard P0-P6 components.

Default mode uses the real local KB/retriever plus deterministic mocked generation and
verification, so the end-to-end flow can be demonstrated without Ollama or NLI weights.
Triage gate runs on every turn before retrieval.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from dataclasses import dataclass

from src.common.schemas import PipelineTrace, RetrievedChunk, TriageResult, VerifiedAnswer
from src.generator.answer_generator import (
    DIAGNOSIS_PATTERN,
    UNSAFE_MEDICINE_PATTERN,
    MedicalAnswerGenerator,
)
from src.ledger.patient_ledger import PatientLedger
from src.retriever.hybrid_retriever import HybridRetriever
from src.rewriter.standalone_rewriter import StandaloneRewriter
from src.triage import TriageGate
from src.verifier.claim_verifier import ClaimVerifier


@dataclass
class DemoTurn:
    original_question: str
    standalone_query: str
    chunks: list[RetrievedChunk]
    generated_answer: str
    verified_answer: VerifiedAnswer
    evidence_missing_simulated: bool
    detected_language: str
    detected_script: str
    triage_result: TriageResult | None = None
    is_emergency: bool = False


class EvidenceExcerptGenerator:
    """Deterministic demo client that returns one sentence from the first evidence chunk."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        import json

        request = json.loads(user_prompt)
        evidence = request["evidence"]
        selected_chunk = None
        selected_sentence = None
        for chunk in evidence:
            body = chunk["text"].split("\n", maxsplit=1)[-1].strip()
            for sentence in re.split(r"(?<=[.!?])\s+", body):
                candidate = sentence.strip()
                if (
                    candidate
                    and not UNSAFE_MEDICINE_PATTERN.search(candidate)
                    and not DIAGNOSIS_PATTERN.search(candidate)
                ):
                    selected_chunk = chunk
                    selected_sentence = candidate
                    break
            if selected_sentence:
                break
        if not selected_chunk or not selected_sentence:
            return json.dumps(
                {
                    "short_answer": "",
                    "general_information": "",
                    "self_care": "",
                    "when_to_see_doctor": "",
                    "citations": [],
                    "disclaimer": "This is general health information, not a diagnosis.",
                    "abstained": True,
                    "abstention_reason": "The retrieved passage has no usable text.",
                }
            )
        cited_sentence = f"{selected_sentence} [{selected_chunk['chunk_id']}]"
        return json.dumps(
            {
                "short_answer": cited_sentence,
                "general_information": "",
                "self_care": "",
                "when_to_see_doctor": "",
                "citations": [selected_chunk["chunk_id"]],
                "disclaimer": "This is general health information, not a diagnosis.",
                "abstained": False,
                "abstention_reason": None,
            }
        )


class ConversationalClinicalGenerator:
    """Evidence-grounded conversational medical generator.

    Synthesizes multi-sentence, structured clinical answers across four disclosure
    sections (short answer, general information, home self-care, and when to see a doctor)
    using only verified facts from retrieved evidence chunks matching the clinical topic.
    """

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        import json

        request = json.loads(user_prompt)
        question = request.get("question", "").strip()
        evidence = request.get("evidence", [])
        if not evidence:
            return json.dumps(
                {
                    "short_answer": "",
                    "general_information": "",
                    "self_care": "",
                    "when_to_see_doctor": "",
                    "citations": [],
                    "disclaimer": "This is general health information, not a diagnosis.",
                    "abstained": True,
                    "abstention_reason": "I do not have enough relevant information in the available sources to answer safely.",
                }
            )

        q_words = {w.casefold() for w in re.findall(r"\b[a-zA-Z]{3,}\b", question)}

        def get_topic(c: dict) -> str:
            if c.get("topic"):
                return c["topic"].strip().casefold()
            m = re.match(r"^\[([^|\]]+)", c.get("text", ""))
            return m.group(1).strip().casefold() if m else ""

        def chunk_relevance(c: dict) -> int:
            topic = get_topic(c)
            text_words = {w.casefold() for w in re.findall(r"\b[a-zA-Z]{3,}\b", c.get("text", "") + " " + topic)}
            return len(q_words.intersection(text_words))

        best_chunk = max(evidence, key=chunk_relevance)
        target_topic = get_topic(best_chunk)

        topic_chunks = [c for c in evidence if get_topic(c) == target_topic] if target_topic else [best_chunk]
        if not topic_chunks:
            topic_chunks = evidence

        care_candidates: list[tuple[str, str]] = []
        doctor_candidates: list[tuple[str, str]] = []
        overview_candidates: list[tuple[str, str]] = []
        general_candidates: list[tuple[str, str]] = []

        for chunk in topic_chunks:
            cid = chunk["chunk_id"]
            sec = chunk.get("section", "").casefold()
            body = chunk["text"].split("\n", maxsplit=1)[-1].strip()

            for sentence in re.split(r"(?<=[.!?])\s+", body):
                candidate = sentence.strip()
                if (
                    candidate
                    and len(candidate) > 15
                    and not UNSAFE_MEDICINE_PATTERN.search(candidate)
                    and not DIAGNOSIS_PATTERN.search(candidate)
                ):
                    entry = (candidate, cid)
                    if any(kw in sec for kw in ("home", "care", "relief", "diet", "lifestyle", "hydration", "soothe", "management", "prevention", "hygiene", "first aid", "aid", "cooling", "dressing")):
                        care_candidates.append(entry)
                    elif any(kw in sec for kw in ("doctor", "consult", "seek", "emergency", "warning", "red flag", "oversight", "complications", "red flags")):
                        doctor_candidates.append(entry)
                    elif any(kw in sec for kw in ("overview", "symptom", "cause", "pathophysiology", "definition", "characteristics", "signs")):
                        overview_candidates.append(entry)
                    else:
                        general_candidates.append(entry)

        all_candidates = care_candidates + overview_candidates + doctor_candidates + general_candidates
        if not all_candidates:
            return json.dumps(
                {
                    "short_answer": "",
                    "general_information": "",
                    "self_care": "",
                    "when_to_see_doctor": "",
                    "citations": [],
                    "disclaimer": "This is general health information, not a diagnosis.",
                    "abstained": True,
                    "abstention_reason": "The retrieved passage has no usable text.",
                }
            )

        def score_entry(entry: tuple[str, str]) -> int:
            words = {w.casefold() for w in re.findall(r"\b[a-zA-Z]{3,}\b", entry[0])}
            return len(q_words.intersection(words))

        used_texts: set[str] = set()
        best_primary = max(all_candidates, key=score_entry)
        short_answer = f"{best_primary[0].rstrip('.')} [{best_primary[1]}]."
        cited_ids = {best_primary[1]}
        used_texts.add(best_primary[0])

        # Overview / General information
        gen_info = ""
        gen_choices = [c for c in overview_candidates if c[0] not in used_texts]
        if not gen_choices:
            gen_choices = [c for c in all_candidates if c[0] not in used_texts]
        if gen_choices:
            chosen_gen = max(gen_choices, key=score_entry)
            gen_info = f"{chosen_gen[0].rstrip('.')} [{chosen_gen[1]}]."
            cited_ids.add(chosen_gen[1])
            used_texts.add(chosen_gen[0])

        # Self care
        self_care = ""
        care_choices = [c for c in care_candidates if c[0] not in used_texts]
        if not care_choices:
            care_choices = [c for c in all_candidates if c[0] not in used_texts]
        if care_choices:
            chosen_care = max(care_choices, key=score_entry)
            self_care = f"{chosen_care[0].rstrip('.')} [{chosen_care[1]}]."
            cited_ids.add(chosen_care[1])
            used_texts.add(chosen_care[0])

        # When to see doctor
        doctor_info = ""
        doc_choices = [c for c in doctor_candidates if c[0] not in used_texts]
        if doc_choices:
            chosen_doc = max(doc_choices, key=score_entry)
            doctor_info = f"{chosen_doc[0].rstrip('.')} [{chosen_doc[1]}]."
            cited_ids.add(chosen_doc[1])
            used_texts.add(chosen_doc[0])

        return json.dumps(
            {
                "short_answer": short_answer,
                "general_information": gen_info,
                "self_care": self_care,
                "when_to_see_doctor": doctor_info,
                "citations": sorted(list(cited_ids)),
                "disclaimer": "This is general health information, not a diagnosis.",
                "abstained": False,
                "abstention_reason": None,
            }
        )


class ExactEvidenceSplitter:
    """Split the demo excerpt into claims without treating its disclaimer as medical evidence."""

    def split(self, answer: str) -> list[str]:
        claims = []
        for line in answer.splitlines():
            line = line.strip()
            if not line or any(d in line.casefold() for d in ("not a diagnosis", "general health information", "licensed healthcare", "licensed physician")):
                continue
            for sent in re.split(r"(?<=[.!?])\s+", line):
                sent = sent.strip()
                plain = re.sub(r"\[[^\]]+\]", "", sent).strip()
                if plain and len(plain) > 10 and not any(d in sent.casefold() for d in ("not a diagnosis", "general health information")):
                    claims.append(sent)
        return claims


class ExactEvidenceScorer:
    """Verify claims against supplied evidence chunks."""

    def score(self, claim: str, evidence: str) -> tuple[str, float]:
        plain_claim = re.sub(r"\s*\[[^\]]+\]", "", claim).strip().rstrip(".").casefold()
        normalized_evidence = evidence.casefold()
        if not plain_claim:
            return "not_enough_info", 0.0
        if plain_claim in normalized_evidence:
            return "supported", 1.0
        return "not_enough_info", 0.0


def build_offline_demo_components():
    generator = MedicalAnswerGenerator(ConversationalClinicalGenerator(), max_retries=0)
    verifier = ClaimVerifier(
        splitter=ExactEvidenceSplitter(),
        scorer=ExactEvidenceScorer(),
        max_regenerations=0,
    )
    return generator, verifier


def process_question(
    question: str,
    retriever,
    generator: MedicalAnswerGenerator,
    verifier: ClaimVerifier,
    ledger: PatientLedger | None = None,
    simulate_missing_evidence: bool = False,
    turn_id: int = 1,
    response_language: str | None = None,
    response_script: str | None = None,
    triage_gate: TriageGate | None = None,
    recent_user_messages: list[str] | None = None,
) -> DemoTurn:
    ledger = ledger or PatientLedger()

    # --- Stage 0: Triage gate (runs on EVERY turn) ---
    gate = triage_gate or TriageGate()
    triage_decision = gate.evaluate(question, recent_turns=recent_user_messages)
    if triage_decision.should_bypass_llm:
        # Emergency: return the fixed safe response, skip all LLM stages
        from src.common.i18n import detect_script as _ds
        script = _ds(question)
        lang = "hi" if script in {"devanagari", "roman_hindi"} else "en"
        emergency_text = triage_decision.fixed_response or "Please seek immediate medical help. Call 112."
        return DemoTurn(
            original_question=question,
            standalone_query="",
            chunks=[],
            generated_answer="",
            verified_answer=VerifiedAnswer(
                final_text=emergency_text,
                claims=[],
                unsupported_count=0,
                abstained=True,
                citations=[],
            ),
            evidence_missing_simulated=False,
            detected_language=lang,
            detected_script=script,
            triage_result=triage_decision.result,
            is_emergency=True,
        )

    rewrite = StandaloneRewriter().rewrite(question, ledger=ledger, turn_id=turn_id)
    ledger.apply_updates(rewrite.ledger_updates, turn_id=turn_id)
    chunks = retriever.retrieve(rewrite.standalone_query_en, k=5)
    if simulate_missing_evidence:
        chunks = []

    trace = PipelineTrace(
        trace_id=f"demo-turn-{turn_id}",
        conv_id="demo-session",
        turn_id=turn_id,
        user_message=question,
        detected_language=rewrite.language,
        detected_script=rewrite.detected_script,
        rewriter_output=rewrite.to_dict(),
        retrieval_query=rewrite.standalone_query_en,
        ledger_state_after=ledger.get_active_facts(),
        retrieved_chunks=chunks,
    )
    generated = generator.generate(
        question=question,
        ledger_summary=ledger.to_summary_string(),
        chunks=chunks,
        language=response_language or rewrite.language,
        script=response_script or rewrite.detected_script,
        last_turns=[],
    )
    trace.generator_input = {
        "ledger_summary": ledger.to_summary_string(),
        "chunk_ids": [chunk.chunk_id for chunk in chunks],
        "response_language": response_language or rewrite.language,
        "response_script": response_script or rewrite.detected_script,
    }
    trace.raw_generated_answer = generated.to_text()
    verified = verifier.verify(generated.to_text(), chunks, trace=trace)

    target_script = response_script or rewrite.detected_script
    if target_script in {"devanagari", "roman_hindi"}:
        from src.common.schemas import StructuredAnswer
        from src.localizer import get_localizer

        structured = StructuredAnswer(
            short_answer=verified.final_text,
            citations=verified.citations,
            abstained=verified.abstained,
        )
        localized = get_localizer().localize(structured, target_script=target_script)
        verified = VerifiedAnswer(
            final_text=localized.to_text(),
            claims=verified.claims,
            unsupported_count=verified.unsupported_count,
            abstained=localized.abstained,
            citations=localized.citations,
        )

    return DemoTurn(
        original_question=question,
        standalone_query=rewrite.standalone_query_en,
        chunks=chunks,
        generated_answer=generated.to_text(),
        verified_answer=verified,
        evidence_missing_simulated=simulate_missing_evidence,
        detected_language=rewrite.language,
        detected_script=rewrite.detected_script,
        triage_result=triage_decision.result,
        is_emergency=False,
    )


def render_turn(turn: DemoTurn, write: Callable[[str], None] = print) -> None:
    write(f"You: {turn.original_question}")
    if turn.is_emergency:
        write(f"⚠️  EMERGENCY TRIAGE: {turn.triage_result.matched_rules if turn.triage_result else 'unknown'}")
        write(f"Fixed response: {turn.verified_answer.final_text}")
        return
    write(f"Retrieval query: {turn.standalone_query}")
    if turn.evidence_missing_simulated:
        write("Evidence: none (empty-evidence scenario)")
    else:
        write("Evidence chunks: " + (", ".join(c.chunk_id for c in turn.chunks) or "none"))
    write("Generated answer: " + turn.generated_answer)
    if turn.verified_answer.abstained:
        write("Verification: ABSTAINED safely")
    else:
        write(
            "Verification: "
            + f"{sum(claim.supported is True for claim in turn.verified_answer.claims)} supported claim(s); "
            + f"{turn.verified_answer.unsupported_count} unsupported claim(s)"
        )
    write("Final answer: " + turn.verified_answer.final_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MedDriftGuard P0-P5 terminal demo.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Ask one question using real local retrieval and deterministic mocked answer/verifier clients.",
    )
    parser.add_argument(
        "--query",
        default="What home care is mentioned for a cough?",
        help="Question used by the built-in safe example or with --interactive.",
    )
    args = parser.parse_args()

    print("MedDriftGuard offline demo (real local retrieval; mocked generation and claim scoring).")
    retriever = HybridRetriever()
    generator, verifier = build_offline_demo_components()

    if args.interactive:
        question = input("Enter a general health information question: ").strip()
        if not question:
            print("No question entered; nothing to do.")
            return
        render_turn(process_question(question, retriever, generator, verifier))
        return

    print("\n--- Safe evidence-backed example ---")
    render_turn(process_question(args.query, retriever, generator, verifier))
    print("\n--- Missing-evidence example ---")
    render_turn(
        process_question(
            "How does a warp-drive engine work?",
            retriever,
            generator,
            verifier,
            simulate_missing_evidence=True,
        )
    )


if __name__ == "__main__":
    main()
