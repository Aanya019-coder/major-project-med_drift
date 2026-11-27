import pytest
import requests

from src.ui.chat_client import ChatApiError, send_chat_message


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"answer": "A cited demo answer [chunk_01]", "demo_mode": True}


def test_ui_client_posts_to_chat_endpoint(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured.update({"url": url, "json": json, "timeout": timeout})
        return FakeResponse()

    monkeypatch.setattr("src.ui.chat_client.requests.post", fake_post)
    result = send_chat_message("http://127.0.0.1:8000/", "What is cough?", "conversation-1")

    assert captured["url"] == "http://127.0.0.1:8000/chat"
    assert captured["json"]["conversation_id"] == "conversation-1"
    assert captured["json"]["response_language"] == "English"
    assert result["demo_mode"] is True


def test_ui_client_sends_selected_response_language(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured.update(json)
        return FakeResponse()

    monkeypatch.setattr("src.ui.chat_client.requests.post", fake_post)
    send_chat_message(
        "http://127.0.0.1:8000", "What is cough?", "conversation-1", "हिन्दी"
    )

    assert captured["response_language"] == "हिन्दी"


def test_ui_client_shows_friendly_error_when_api_is_unavailable(monkeypatch):
    def unavailable(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr("src.ui.chat_client.requests.post", unavailable)
    with pytest.raises(ChatApiError, match="Could not reach"):
        send_chat_message("http://127.0.0.1:8000", "Hello", "conversation-1")


def test_ui_client_reads_real_source_inventory(monkeypatch):
    class SourceResponse(FakeResponse):
        def json(self):
            return {"chunks_count": 1, "documents_count": 1, "sources": [{"source": "KB"}]}

    captured = {}

    def fake_get(url, timeout):
        captured["url"] = url
        return SourceResponse()

    monkeypatch.setattr("src.ui.chat_client.requests.get", fake_get)
    from src.ui.chat_client import get_knowledge_sources

    result = get_knowledge_sources("http://127.0.0.1:8000/")
    assert captured["url"] == "http://127.0.0.1:8000/sources"
    assert result["chunks_count"] == 1


def test_ui_client_requests_conversation_forget(monkeypatch):
    class DeleteResponse(FakeResponse):
        def json(self):
            return {"forgotten": True}

    captured = {}

    def fake_delete(url, timeout):
        captured["url"] = url
        return DeleteResponse()

    monkeypatch.setattr("src.ui.chat_client.requests.delete", fake_delete)
    from src.ui.chat_client import forget_conversation

    assert forget_conversation("http://127.0.0.1:8000", "conversation-1") is True
    assert captured["url"] == "http://127.0.0.1:8000/conversations/conversation-1"
