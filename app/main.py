from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .assistant import SupportAssistant
from .database import InteractionStore, KnowledgeStore
from .embeddings import FastEmbedProvider
from .knowledge import parse_text_document
from .microsoft_learn import MicrosoftLearnClient, MicrosoftLearnError
from .uploads import MAX_UPLOAD_BYTES, parse_upload


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("ASSISTANT_DB_PATH", BASE_DIR / "data" / "interactions.db"))
store = InteractionStore(DB_PATH)
knowledge_store = KnowledgeStore(DB_PATH)
uploaded_documents = knowledge_store.load_documents()
embedder = FastEmbedProvider()
precomputed_embeddings = knowledge_store.load_embeddings(embedder.model_name)
microsoft_learn = MicrosoftLearnClient()
assistant = SupportAssistant(
    extra_documents=uploaded_documents,
    embedder=embedder,
    precomputed_embeddings=precomputed_embeddings,
)

app = FastAPI(
    title="Assistente de suporte com RAG",
    description=(
        "API de perguntas e respostas fundamentadas em uma base de conhecimento, "
        "com busca híbrida semântica/lexical e upload de documentos."
    ),
    version="2.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    include_external: bool = False


class ExternalSearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    limit: int = Field(default=3, ge=1, le=5)


class ExternalImportRequest(BaseModel):
    url: str = Field(min_length=10, max_length=1000)
    title: str | None = Field(default=None, max_length=160)


class FeedbackRequest(BaseModel):
    interaction_id: int
    helpful: bool
    comment: str | None = Field(default=None, max_length=1000)


def document_payload(document) -> dict[str, object]:
    return {
        "id": document.document_id,
        "title": document.title,
        "category": document.category,
        "source": document.source,
        "origin": document.origin,
        "chunks": len(document.chunks),
    }


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "documents": len(assistant.documents),
        "chunks": sum(len(document.chunks) for document in assistant.documents),
        "retrieval_mode": assistant.retrieval_mode,
        "embedding_model": embedder.model_name if assistant.retrieval_mode == "hybrid" else None,
        "retrieval_error": assistant.retrieval_error,
        "external_source": "Microsoft Learn MCP",
    }


@app.get("/documents")
def documents() -> list[dict[str, object]]:
    return [document_payload(document) for document in assistant.documents]


@app.post("/documents/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    title: str | None = Form(default=None, max_length=160),
    category: str | None = Form(default=None, max_length=80),
) -> dict[str, object]:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    try:
        parsed = parse_upload(
            file.filename or "documento",
            content,
            title=title,
            category=category,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    existing_id = knowledge_store.find_by_hash(parsed.content_hash)
    if existing_id:
        raise HTTPException(
            status_code=409,
            detail=f"Este arquivo já foi indexado como {existing_id}.",
        )

    embeddings = None
    embedding_model = None
    if assistant.retrieval_mode == "hybrid":
        embeddings = assistant.encode_document(parsed.document)
        embedding_model = embedder.model_name
    knowledge_store.save_document(
        parsed.document,
        filename=parsed.filename,
        content_hash=parsed.content_hash,
        embeddings=embeddings,
        embedding_model=embedding_model,
    )
    if embeddings is not None:
        for chunk, vector in zip(parsed.document.chunks, embeddings):
            assistant.precomputed_embeddings[
                (chunk.document_id, chunk.section, chunk.text)
            ] = vector
    assistant.add_document(parsed.document)
    return {
        **document_payload(parsed.document),
        "filename": parsed.filename,
        "indexed": True,
        "retrieval_mode": assistant.retrieval_mode,
    }


@app.delete("/documents/{document_id}")
def delete_document(document_id: str) -> dict[str, str]:
    if not knowledge_store.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Documento enviado não encontrado")
    assistant.remove_document(document_id)
    return {"status": "removido", "id": document_id}


@app.post("/external/microsoft-learn/search")
def search_microsoft_learn(payload: ExternalSearchRequest) -> dict[str, object]:
    try:
        results = microsoft_learn.search(payload.query, limit=payload.limit)
    except MicrosoftLearnError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "provider": "Microsoft Learn MCP",
        "query": payload.query,
        "results": [result.to_dict() for result in results],
    }


@app.post("/external/microsoft-learn/import", status_code=201)
def import_microsoft_learn(payload: ExternalImportRequest) -> dict[str, object]:
    try:
        markdown = microsoft_learn.fetch(payload.url)
    except MicrosoftLearnError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    import hashlib
    import uuid

    content_hash = hashlib.sha256((payload.url + "\n" + markdown).encode("utf-8")).hexdigest()
    existing_id = knowledge_store.find_by_hash(content_hash)
    if existing_id:
        raise HTTPException(status_code=409, detail=f"Esta página já foi indexada como {existing_id}.")
    title = payload.title or next(
        (line[2:].strip() for line in markdown.splitlines() if line.startswith("# ")),
        "Microsoft Learn",
    )
    document = parse_text_document(
        document_id=f"microsoft-learn-{uuid.uuid4().hex[:8]}",
        title=title,
        category="Microsoft Learn",
        source=payload.url,
        text=markdown,
        origin="microsoft-learn",
    )
    embeddings = None
    embedding_model = None
    if assistant.retrieval_mode == "hybrid":
        embeddings = assistant.encode_document(document)
        embedding_model = embedder.model_name
    knowledge_store.save_document(
        document,
        filename=payload.url,
        content_hash=content_hash,
        embeddings=embeddings,
        embedding_model=embedding_model,
    )
    if embeddings is not None:
        for chunk, vector in zip(document.chunks, embeddings):
            assistant.precomputed_embeddings[(chunk.document_id, chunk.section, chunk.text)] = vector
    assistant.add_document(document)
    return {**document_payload(document), "indexed": True, "provider": "Microsoft Learn MCP"}


@app.post("/ask")
def ask(payload: AskRequest) -> dict[str, object]:
    result = assistant.ask(payload.question).to_dict()
    external_results = []
    external_error = None
    if payload.include_external:
        try:
            external_results = microsoft_learn.search(payload.question, limit=3)
        except MicrosoftLearnError as exc:
            external_error = str(exc)
    result["external_sources"] = [item.to_dict() for item in external_results]
    result["external_error"] = external_error
    if not result["answered"] and external_results:
        first = external_results[0]
        result["answered"] = True
        result["mode"] = "external"
        result["confidence"] = 0.5
        result["answer"] = (
            f"Encontrei uma orientação oficial relacionada a “{first.title}”.\n\n"
            f"{first.excerpt}\n\nFonte: {first.url}"
        )
        result["sources"] = [
            {
                "document_id": "microsoft-learn",
                "title": first.title,
                "category": "Microsoft Learn",
                "section": "Fonte oficial",
                "source": first.url,
                "score": 0.5,
                "excerpt": first.excerpt,
                "lexical_score": None,
                "semantic_score": None,
            }
        ]
    result["interaction_id"] = store.record(result)
    result["retrieval_mode"] = assistant.retrieval_mode
    return result


@app.post("/feedback", status_code=201)
def feedback(payload: FeedbackRequest) -> dict[str, str]:
    if not store.add_feedback(payload.interaction_id, payload.helpful, payload.comment):
        raise HTTPException(status_code=404, detail="Interação não encontrada")
    return {"status": "registrado"}


@app.get("/metrics")
def metrics() -> dict[str, object]:
    result = store.metrics()
    result.update(
        {
            "documents": len(assistant.documents),
            "uploaded_documents": sum(
                document.origin == "upload" for document in assistant.documents
            ),
            "chunks": sum(len(document.chunks) for document in assistant.documents),
            "retrieval_mode": assistant.retrieval_mode,
        }
    )
    return result
