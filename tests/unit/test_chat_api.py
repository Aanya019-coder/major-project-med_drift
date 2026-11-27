from fastapi.testclient import TestClient

from src.api.chat_service import (
    DemoChatService,
    INSUFFICIENT_EVIDENCE_TEXT,
    _localize_verified_answer,
    evidence_is_relevant,
    input_kind,
)
from src.api.main import app, get_chat_service


class FakeChatService:
    def reply(self, message, conversation_id, response_language=None):
        return {
            "conversation_id": conversation_id,
            "answer": f"Evidence-backed demo reply to: {message} [chunk_01]",
            "citations": ["chunk_01"],
            "sources": [
                {
                    "chunk_id": "chunk_01",
                    "source": "Test source",
                    "source_id": None,
                    "source_title": None,
                    "url": "https://example.com/source",
                    "section": "Overview",
                    "page": None,
                }
            ],
            "abstained": False,
            "detected_language": "hi",
            "detected_script": "roman_hindi",
            "demo_mode": True,
            "mode_note": "DEMO/MOCK MODE",
            "response_language": response_language or "English",
        }


def test_chat_endpoint_returns_citations_and_demo_mode():
    app.dependency_overrides[get_chat_service] = lambda: FakeChatService()
    try:
        response = TestClient(app).post(
            "/chat", json={"message": "Mujhe khansi hai", "conversation_id": "test-conversation"}
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert payload["demo_mode"] is True
    assert payload["citations"] == ["chunk_01"]
    assert payload["sources"][0]["chunk_id"] == "chunk_01"
    assert payload["detected_script"] == "roman_hindi"


def test_chat_endpoint_passes_selected_response_language():
    app.dependency_overrides[get_chat_service] = lambda: FakeChatService()
    try:
        response = TestClient(app).post(
            "/chat",
            json={
                "message": "What can help a cough?",
                "conversation_id": "language-test",
                "response_language": "हिन्दी",
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["response_language"] == "हिन्दी"


def test_localized_answer_keeps_verified_quote_and_citation_intact():
    answer = "Warm fluids may soothe throat irritation [med_cough_0002].\n\nThis is general health information, not a diagnosis."
    localized = _localize_verified_answer(answer, "हिन्दी")

    assert "उद्धृत जानकारी" in localized
    assert "Warm fluids may soothe throat irritation [med_cough_0002]." in localized
    assert "यह सामान्य स्वास्थ्य जानकारी है, निदान नहीं।" in localized


def test_selected_language_localizes_safe_abstention_without_citations():
    response = DemoChatService._safe_response(
        "hindi-abstention",
        INSUFFICIENT_EVIDENCE_TEXT,
        "en",
        "en",
        "हिन्दी",
    )

    assert "सुरक्षित" in response["answer"]
    assert "निदान नहीं" in response["answer"]
    assert response["citations"] == []
    assert response["response_language"] == "हिन्दी"


def test_chat_endpoint_rejects_empty_message():
    response = TestClient(app).post("/chat", json={"message": "", "conversation_id": "test"})
    assert response.status_code == 422


def test_sources_endpoint_reports_real_curated_chunks():
    response = TestClient(app).get("/sources")

    assert response.status_code == 200
    payload = response.json()
    assert payload["chunks_count"] > 0
    assert payload["documents_count"] == len(payload["sources"])
    assert sum(source["chunk_count"] for source in payload["sources"]) == payload["chunks_count"]
    assert all(source["url"].startswith("https://") for source in payload["sources"])


def test_delete_conversation_forgets_api_ledger():
    class ForgettableService:
        def forget_conversation(self, conversation_id):
            return conversation_id == "known-conversation"

    app.dependency_overrides[get_chat_service] = lambda: ForgettableService()
    try:
        response = TestClient(app).delete("/conversations/known-conversation")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {"forgotten": True}


def test_input_gate_handles_greetings_and_meaningless_text():
    assert input_kind("Namaste") == "greeting"
    assert input_kind("ttt") == "clarify"
    assert input_kind("   ") == "clarify"
    assert input_kind("I have a cough") == "query"


def test_relevance_gate_requires_query_evidence_match():
    class Chunk:
        topic = "cough"
        section = "Home care"
        text = "Warm fluids may soothe an irritated throat."

    assert evidence_is_relevant("cough home care", [Chunk()])
    assert not evidence_is_relevant("warp drive engine", [Chunk()])


def test_greeting_and_meaningless_text_do_not_invoke_retrieval():
    service = DemoChatService(retriever=None, generator=None, verifier=None)

    greeting = service.reply("Hello", "conversation")
    meaningless = service.reply("ttt", "conversation")

    assert greeting["abstained"] is True
    assert greeting["citations"] == []
    assert "general health-information questions" in greeting["answer"]
    assert meaningless["abstained"] is True
    assert meaningless["sources"] == []
    assert "meaningful health-information question" in meaningless["answer"]
