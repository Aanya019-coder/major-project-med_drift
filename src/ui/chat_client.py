"""Small HTTP client used by the Streamlit presentation interface."""

from __future__ import annotations

from typing import Any

import requests


class ChatApiError(RuntimeError):
    """Raised when the local chat API cannot provide a valid reply."""


def send_chat_message(
    api_base_url: str,
    message: str,
    conversation_id: str,
    response_language: str = "English",
) -> dict[str, Any]:
    """Send one chat turn to the local API and return its structured response."""
    try:
        response = requests.post(
            f"{api_base_url.rstrip('/')}/chat",
            json={
                "message": message,
                "conversation_id": conversation_id,
                "response_language": response_language,
            },
            timeout=90,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        raise ChatApiError("Could not reach the local MedDriftGuard API.") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
        raise ChatApiError("The local API returned an invalid chat response.")
    return payload


def get_api_health(api_base_url: str) -> dict[str, Any]:
    """Return the API health document or raise a friendly client error."""
    try:
        response = requests.get(f"{api_base_url.rstrip('/')}/health", timeout=5)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        raise ChatApiError("Could not reach the local MedDriftGuard API.") from error
    if not isinstance(payload, dict) or payload.get("status") != "healthy":
        raise ChatApiError("The local API returned an invalid health response.")
    return payload


def get_knowledge_sources(api_base_url: str) -> dict[str, Any]:
    """Fetch real indexed source/chunk metadata from the local API."""
    try:
        response = requests.get(f"{api_base_url.rstrip('/')}/sources", timeout=15)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        raise ChatApiError("Could not load the local knowledge-source index.") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
        raise ChatApiError("The local API returned invalid knowledge-source metadata.")
    return payload


def forget_conversation(api_base_url: str, conversation_id: str) -> bool:
    """Ask the API to remove a conversation's in-memory patient ledger."""
    try:
        response = requests.delete(
            f"{api_base_url.rstrip('/')}/conversations/{conversation_id}", timeout=5
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as error:
        raise ChatApiError("Could not clear the API's in-memory conversation state.") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("forgotten"), bool):
        raise ChatApiError("The local API returned an invalid conversation-reset response.")
    return payload["forgotten"]
