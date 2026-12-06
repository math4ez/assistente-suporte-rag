from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .assistant import SupportAssistant
from .database import InteractionStore


BASE_DIR = Path(__file__).resolve().parent.parent
assistant = SupportAssistant()
store = InteractionStore(Path(os.getenv("ASSISTANT_DB_PATH", BASE_DIR / "data" / "interactions.db")))

app = FastAPI(
    title="Assistente de suporte com RAG",
    description="API de perguntas e respostas fundamentadas em uma base de conhecimento.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class FeedbackRequest(BaseModel):
    interaction_id: int
    helpful: bool
    comment: str | None = Field(default=None, max_length=1000)


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "documents": len(assistant.documents)}


@app.get("/documents")
def documents() -> list[dict[str, str]]:
    return [
        {
            "id": document.document_id,
            "title": document.title,
            "category": document.category,
            "source": document.source,
        }
        for document in assistant.documents
    ]


@app.post("/ask")
def ask(payload: AskRequest) -> dict[str, object]:
    result = assistant.ask(payload.question).to_dict()
    result["interaction_id"] = store.record(result)
    return result


@app.post("/feedback", status_code=201)
def feedback(payload: FeedbackRequest) -> dict[str, str]:
    if not store.add_feedback(payload.interaction_id, payload.helpful, payload.comment):
        raise HTTPException(status_code=404, detail="Interação não encontrada")
    return {"status": "registrado"}


@app.get("/metrics")
def metrics() -> dict[str, object]:
    return store.metrics()
