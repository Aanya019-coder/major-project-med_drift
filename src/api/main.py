"""
FastAPI application for MedDriftGuard.
Provides health check and conversational RAG endpoints.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.api.chat_service import DemoChatService

app = FastAPI(
    title="MedDriftGuard API",
    description="Medical information assistant preventing multi-turn conversational hallucination drift in English, Hindi, and Hinglish",
    version="0.1.0",
)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class ChatRequest(BaseModel):
    """One general-health-information chat turn for the local demo service."""

    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str = Field(min_length=1, max_length=128)
    response_language: Literal["English", "हिन्दी", "Hinglish"] | None = None


class CitationSource(BaseModel):
    chunk_id: str
    source: str
    source_id: str | None = None
    source_title: str | None = None
    document_id: str | None = None
    chunk_position: int | None = None
    url: str
    section: str
    page: int | None = None
    topic: str | None = None
    license: str | None = None
    excerpt: str | None = None


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    citations: list[str]
    sources: list[CitationSource]
    abstained: bool
    detected_language: str
    detected_script: str
    demo_mode: bool
    mode_note: str
    response_language: Literal["English", "हिन्दी", "Hinglish"] = "English"
    is_emergency: bool = False
    triage_categories: list[str] = []
    english_original: str | None = None


class KnowledgeSource(BaseModel):
    source: str
    source_title: str | None = None
    source_id: str | None = None
    document_id: str | None = None
    url: str
    chunk_count: int
    topics: list[str]
    sections: list[str]
    pages: list[int]
    licenses: list[str]


class KnowledgeSourcesResponse(BaseModel):
    chunks_count: int
    documents_count: int
    sources: list[KnowledgeSource]


@lru_cache(maxsize=1)
def get_chat_service() -> DemoChatService:
    """Create the local components once, when the first chat request arrives."""
    return DemoChatService.create_default()


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return system operational status."""
    return HealthResponse(
        status="healthy",
        service="MedDriftGuard",
        version="0.1.0",
    )


@app.get("/sources", response_model=KnowledgeSourcesResponse)
async def knowledge_sources() -> KnowledgeSourcesResponse:
    """List actual curated chunks grouped by their recorded source metadata."""
    chunks_path = Path(__file__).resolve().parents[2] / "kb" / "chunks.jsonl"
    if not chunks_path.is_file():
        return KnowledgeSourcesResponse(chunks_count=0, documents_count=0, sources=[])

    grouped: dict[tuple[str | None, str | None, str], dict] = {}
    chunks_count = 0
    with chunks_path.open("r", encoding="utf-8") as chunks_file:
        for line in chunks_file:
            if not line.strip():
                continue
            chunk = json.loads(line)
            chunks_count += 1
            url = str(chunk["url"])
            key = (chunk.get("source_id"), chunk.get("document_id"), url)
            record = grouped.setdefault(
                key,
                {
                    "source": chunk["source"],
                    "source_title": chunk.get("source_title"),
                    "source_id": chunk.get("source_id"),
                    "document_id": chunk.get("document_id"),
                    "url": url,
                    "chunk_count": 0,
                    "topics": set(),
                    "sections": set(),
                    "pages": set(),
                    "licenses": set(),
                },
            )
            record["chunk_count"] += 1
            record["topics"].add(chunk["topic"])
            record["sections"].add(chunk["section"])
            record["licenses"].add(chunk["license"])
            if chunk.get("page") is not None:
                record["pages"].add(chunk["page"])

    sources = [
        KnowledgeSource(
            **{
                **record,
                "topics": sorted(record["topics"]),
                "sections": sorted(record["sections"]),
                "pages": sorted(record["pages"]),
                "licenses": sorted(record["licenses"]),
            }
        )
        for record in grouped.values()
    ]
    return KnowledgeSourcesResponse(
        chunks_count=chunks_count, documents_count=len(sources), sources=sources
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest, service: DemoChatService = Depends(get_chat_service)  # noqa: B008
) -> ChatResponse:
    """Reply using local retrieval and explicitly deterministic demo components."""
    try:
        if request.response_language is None:
            reply = service.reply(request.message.strip(), request.conversation_id)
        else:
            reply = service.reply(
                request.message.strip(),
                request.conversation_id,
                response_language=request.response_language,
            )
        return ChatResponse(**reply)
    except Exception as error:
        # The browser receives a friendly failure, while the server keeps the
        # original exception chained for local debugging.
        raise HTTPException(
            status_code=503, detail="The local chat service is unavailable."
        ) from error


@app.delete("/conversations/{conversation_id}")
async def forget_conversation(
    conversation_id: str, service: DemoChatService = Depends(get_chat_service)  # noqa: B008
) -> dict[str, bool]:
    """Forget the API's process-local ledger for a single conversation."""
    return {"forgotten": service.forget_conversation(conversation_id)}
