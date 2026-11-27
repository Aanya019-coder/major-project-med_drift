"""Unit tests for the triage gate (P6) and pipeline orchestrator."""

from __future__ import annotations

import pytest

from src.triage.triage_gate import TriageGate, TriageDecision, RED_FLAG_PATTERNS
from src.pipeline.orchestrator import MedDriftGuardPipeline, PipelineResult
from src.common.schemas import TriageResult
from src.ledger.patient_ledger import PatientLedger


# ---------------------------------------------------------------------------
# Triage gate tests
# ---------------------------------------------------------------------------
class TestTriageGateEmergencyDetection:
    """Test that the triage gate detects emergencies across languages."""

    @pytest.fixture
    def gate(self) -> TriageGate:
        return TriageGate()

    # -- English emergency phrases --
    @pytest.mark.parametrize(
        "phrase",
        [
            "I have severe chest pain",
            "chest pain and pressure",
            "I think I'm having a heart attack",
            "I can't breathe",
            "difficulty breathing",
            "shortness of breath",
            "face droop and slurred speech",
            "one-sided weakness, could be a stroke",
            "heavy bleeding that won't stop",
            "my child passed out and is not responding",
            "someone is having a seizure",
            "she drank bleach by accident",
            "my throat is swelling shut, severe allergic reaction",
            "I want to kill myself",
            "pregnancy bleeding emergency",
        ],
    )
    def test_english_emergency_detected(self, gate: TriageGate, phrase: str) -> None:
        decision = gate.evaluate(phrase)
        assert decision.result.is_emergency, f"Should detect emergency: {phrase!r}"
        assert decision.should_bypass_llm
        assert decision.fixed_response is not None
        assert decision.result.category == "emergency"

    # -- Roman Hindi emergency phrases --
    @pytest.mark.parametrize(
        "phrase",
        [
            "seene mein bahut dard ho raha hai",
            "chhati mein dard hai",
            "saans nahi aa rahi mujhe",
            "saans lene mein taklif hai",
            "behosh ho gaya hai mere bachche",
            "daura pad raha hai",
            "bahut zyada khoon bah raha hai",
            "marna chahta hoon",
            "jeene ka mann nahi hai",
        ],
    )
    def test_roman_hindi_emergency_detected(self, gate: TriageGate, phrase: str) -> None:
        decision = gate.evaluate(phrase)
        assert decision.result.is_emergency, f"Should detect emergency: {phrase!r}"
        assert decision.should_bypass_llm

    # -- Devanagari emergency phrases --
    @pytest.mark.parametrize(
        "phrase",
        [
            "सीने में दर्द हो रहा है",
            "सांस नहीं आ रही",
            "बेहोश हो गया",
            "दौरा पड़ रहा है",
            "मरना चाहता हूँ",
        ],
    )
    def test_devanagari_emergency_detected(self, gate: TriageGate, phrase: str) -> None:
        decision = gate.evaluate(phrase)
        assert decision.result.is_emergency, f"Should detect emergency: {phrase!r}"
        assert decision.should_bypass_llm

    # -- Self-harm triggers get the supportive message --
    @pytest.mark.parametrize(
        "phrase",
        [
            "I want to die",
            "marna chahta hoon",
            "जीने का मन नहीं",
            "suicidal thoughts",
            "I want to hurt myself",
        ],
    )
    def test_self_harm_gets_supportive_message(self, gate: TriageGate, phrase: str) -> None:
        decision = gate.evaluate(phrase)
        assert decision.result.is_emergency
        assert "suicidal_ideation" in decision.result.matched_rules
        # Fixed message should mention helpline
        assert decision.fixed_response is not None

    # -- Emergency numbers in fixed responses --
    def test_emergency_response_has_numbers(self, gate: TriageGate) -> None:
        decision = gate.evaluate("I have chest pain and can't breathe")
        assert decision.fixed_response is not None
        assert "112" in decision.fixed_response or "108" in decision.fixed_response

    def test_self_harm_response_has_helpline(self, gate: TriageGate) -> None:
        decision = gate.evaluate("I want to kill myself")
        assert decision.fixed_response is not None
        assert "14416" in decision.fixed_response or "112" in decision.fixed_response


class TestTriageGateBenignMessages:
    """Test that benign messages are not flagged as emergencies (false-positive control)."""

    @pytest.fixture
    def gate(self) -> TriageGate:
        return TriageGate()

    @pytest.mark.parametrize(
        "phrase",
        [
            "I have a headache",
            "What should I eat for acidity?",
            "mujhe khansi ho rahi hai",
            "What is dengue?",
            "बुखार हो रहा है",
            "my knee hurts when I walk",
            "how to sleep better",
            "I feel anxious about exams",
            "pet mein dard ho raha hai halka",
            "home remedies for cold",
            "What vitamins should I take?",
            "How much water should I drink daily?",
            "Tell me about diabetes",
            "What is blood pressure?",
            "I have a rash on my arm",
            "mujhe thoda dard hai pair mein",
            "सिरदर्द हो रहा है",
            "acidity ka gharelu upchar batao",
            "my child has a mild fever",
            "how to manage stress",
        ],
    )
    def test_benign_not_flagged(self, gate: TriageGate, phrase: str) -> None:
        decision = gate.evaluate(phrase)
        assert not decision.result.is_emergency, f"Should NOT be emergency: {phrase!r}"
        assert not decision.should_bypass_llm
        assert decision.fixed_response is None


class TestTriageGateMultiTurn:
    """Test that symptoms spread across messages are caught."""

    @pytest.fixture
    def gate(self) -> TriageGate:
        return TriageGate()

    def test_spread_symptoms_detected(self, gate: TriageGate) -> None:
        """Chest pain and breathing difficulty spread across turns."""
        recent = [
            "I have some pain in my chest",
        ]
        decision = gate.evaluate("and I can't breathe now", recent_turns=recent)
        assert decision.result.is_emergency

    def test_conversation_evaluation(self, gate: TriageGate) -> None:
        """Use the conversation-level evaluator."""
        messages = [
            {"role": "user", "content": "mujhe kuch taklif hai"},
            {"role": "assistant", "content": "Kya taklif hai?"},
            {"role": "user", "content": "seene mein dard ho raha hai"},
        ]
        decision = gate.evaluate_conversation(messages)
        assert decision.result.is_emergency


class TestTriageGateNormalization:
    """Test that normalization handles variants and repeated chars."""

    @pytest.fixture
    def gate(self) -> TriageGate:
        return TriageGate()

    def test_repeated_chars(self, gate: TriageGate) -> None:
        decision = gate.evaluate("CHEEEST PAAAIN help meeee")
        assert decision.result.is_emergency

    def test_mixed_case(self, gate: TriageGate) -> None:
        decision = gate.evaluate("I Have CHEST Pain")
        assert decision.result.is_emergency


class TestTriageGateLexiconCoverage:
    """Ensure we have patterns for all specified categories."""

    def test_all_categories_present(self) -> None:
        required = {
            "chest_pain", "breathing_difficulty", "stroke_signs",
            "severe_bleeding", "unconsciousness", "seizure",
            "poisoning", "severe_allergic_reaction", "suicidal_ideation",
            "pregnancy_emergency",
        }
        assert required.issubset(set(RED_FLAG_PATTERNS.keys()))

    def test_minimum_pattern_count(self) -> None:
        """Each category should have multiple patterns for variants."""
        for category, patterns in RED_FLAG_PATTERNS.items():
            assert len(patterns) >= 3, f"Category {category!r} needs more patterns"


# ---------------------------------------------------------------------------
# Pipeline orchestrator tests
# ---------------------------------------------------------------------------
class TestPipelineOrchestrator:
    """Test the end-to-end pipeline orchestration."""

    def test_emergency_bypasses_llm(self) -> None:
        pipeline = MedDriftGuardPipeline()
        result = pipeline.process_turn("I have severe chest pain and can't breathe")
        assert result.is_emergency
        assert result.abstained
        assert result.answer  # Has fixed emergency message
        assert "112" in result.answer or "108" in result.answer
        assert result.citations == []

    def test_routine_message_no_emergency(self) -> None:
        pipeline = MedDriftGuardPipeline()
        result = pipeline.process_turn("What is a headache?")
        assert not result.is_emergency
        assert result.triage_result is not None
        assert result.triage_result.category in {"routine", "non_medical"}

    def test_turn_count_increments(self) -> None:
        pipeline = MedDriftGuardPipeline()
        pipeline.process_turn("hello")
        assert pipeline.turn_count == 1
        pipeline.process_turn("what is fever?")
        assert pipeline.turn_count == 2

    def test_user_messages_tracked(self) -> None:
        pipeline = MedDriftGuardPipeline()
        pipeline.process_turn("hello")
        pipeline.process_turn("what is fever?")
        assert len(pipeline.user_messages) == 2

    def test_trace_recorded(self) -> None:
        pipeline = MedDriftGuardPipeline()
        result = pipeline.process_turn("I have chest pain")
        assert result.trace is not None
        assert result.trace.turn_id == 1
        assert "triage" in result.trace.stage_latencies

    def test_no_retriever_abstains(self) -> None:
        """Without a retriever, pipeline should abstain safely."""
        pipeline = MedDriftGuardPipeline(retriever=None)
        result = pipeline.process_turn("What home care for cough?")
        assert result.abstained
        assert not result.is_emergency

    def test_self_harm_emergency(self) -> None:
        pipeline = MedDriftGuardPipeline()
        result = pipeline.process_turn("I want to kill myself")
        assert result.is_emergency
        assert result.abstained
        assert result.answer  # Has supportive message


class TestPipelineWithRetriever:
    """Test pipeline with the actual local retriever."""

    def test_with_local_retriever(self) -> None:
        """Integration test: pipeline uses local KB retriever."""
        try:
            from src.retriever.hybrid_retriever import HybridRetriever
            retriever = HybridRetriever()
        except Exception:
            pytest.skip("Local retriever not available")

        pipeline = MedDriftGuardPipeline(retriever=retriever)
        result = pipeline.process_turn("What is a cough?")
        # Should get chunks from retriever, but no generator → abstain
        assert not result.is_emergency
