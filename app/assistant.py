from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from .embeddings import EmbeddingProvider, FastEmbedProvider
from .knowledge import Document, load_documents
from .retrieval import HybridRetriever, RetrievedChunk, TfidfRetriever


DEFAULT_KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge"
LEXICAL_THRESHOLD = 0.12
HYBRID_THRESHOLD = 0.30


@dataclass(frozen=True)
class Source:
    document_id: str
    title: str
    category: str
    section: str
    source: str
    score: float
    excerpt: str
    lexical_score: float | None = None
    semantic_score: float | None = None


@dataclass(frozen=True)
class Answer:
    question: str
    answer: str
    answered: bool
    confidence: float
    mode: str
    sources: list[Source]
    suggested_ticket: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SupportAssistant:
    def __init__(
        self,
        knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR,
        *,
        extra_documents: list[Document] | None = None,
        embedder: EmbeddingProvider | None = None,
        retrieval_mode: str | None = None,
        precomputed_embeddings: dict[tuple[str, str, str], object] | None = None,
    ) -> None:
        self.documents = load_documents(knowledge_dir) + list(extra_documents or [])
        self.embedder = embedder
        self.precomputed_embeddings = precomputed_embeddings or {}
        requested_mode = (retrieval_mode or os.getenv("ASSISTANT_RETRIEVAL", "hybrid")).lower()
        self.retrieval_mode = "lexical"
        self.retrieval_error: str | None = None
        self.retriever: TfidfRetriever | HybridRetriever
        if requested_mode in {"hybrid", "semantic"}:
            try:
                self.embedder = self.embedder or FastEmbedProvider()
                self.retriever = HybridRetriever(
                    self.documents,
                    self.embedder,
                    precomputed_embeddings=self.precomputed_embeddings,
                )
                self.retrieval_mode = "hybrid"
            except Exception as exc:  # modelo indisponível não derruba a API
                self.retrieval_error = str(exc)
                self.retriever = TfidfRetriever(self.documents)
        else:
            self.retriever = TfidfRetriever(self.documents)

    @property
    def answer_threshold(self) -> float:
        return HYBRID_THRESHOLD if self.retrieval_mode == "hybrid" else LEXICAL_THRESHOLD

    def _rebuild_retriever(self) -> None:
        if self.retrieval_mode == "hybrid" and self.embedder is not None:
            self.retriever = HybridRetriever(
                self.documents,
                self.embedder,
                precomputed_embeddings=self.precomputed_embeddings,
            )
        else:
            self.retriever = TfidfRetriever(self.documents)

    def add_document(self, document: Document) -> None:
        self.documents = [item for item in self.documents if item.document_id != document.document_id]
        self.documents.append(document)
        self._rebuild_retriever()

    def remove_document(self, document_id: str) -> bool:
        before = len(self.documents)
        self.documents = [item for item in self.documents if item.document_id != document_id]
        if len(self.documents) == before:
            return False
        self._rebuild_retriever()
        return True

    def encode_document(self, document: Document):
        if self.embedder is None:
            return None
        texts = [
            f"{chunk.title}. {chunk.category}. {chunk.section}. {chunk.keywords}. {chunk.text}"
            for chunk in document.chunks
        ]
        return self.embedder.encode(texts)

    def ask(self, question: str) -> Answer:
        question = " ".join(question.split())
        retrieved = self.retriever.search(question)
        best_score = retrieved[0].score if retrieved else 0.0
        relevant = [item for item in retrieved if item.score >= self.answer_threshold]

        if not relevant:
            return Answer(
                question=question,
                answer=(
                    "Não encontrei uma orientação confiável na base de conhecimento "
                    "para essa pergunta. Para não inventar um procedimento, o melhor "
                    "caminho é abrir um chamado com a descrição do problema, o sistema "
                    "afetado e a mensagem de erro exibida."
                ),
                answered=False,
                confidence=round(best_score, 4),
                mode="fallback",
                sources=[],
                suggested_ticket=self._ticket_text(question, []),
            )

        sources = [self._source(item) for item in relevant]
        generated = self._generate_with_llm(question, relevant)
        if generated:
            answer_text, mode = generated, "llm"
        else:
            answer_text, mode = self._extractive_answer(relevant), "extractive"

        return Answer(
            question=question,
            answer=answer_text,
            answered=True,
            confidence=round(best_score, 4),
            mode=mode,
            sources=sources,
            suggested_ticket=self._ticket_text(question, sources),
        )

    @staticmethod
    def _source(item: RetrievedChunk) -> Source:
        chunk = item.chunk
        return Source(
            document_id=chunk.document_id,
            title=chunk.title,
            category=chunk.category,
            section=chunk.section,
            source=chunk.source,
            score=round(item.score, 4),
            excerpt=chunk.text,
            lexical_score=round(item.lexical_score, 4) if item.lexical_score is not None else None,
            semantic_score=round(item.semantic_score, 4) if item.semantic_score is not None else None,
        )

    @staticmethod
    def _extractive_answer(retrieved: list[RetrievedChunk]) -> str:
        primary = retrieved[0].chunk
        lines = [f"Encontrei uma orientação relacionada a “{primary.title}”."]
        seen_sections: set[tuple[str, str]] = set()
        citation = 1
        for item in retrieved:
            key = (item.chunk.document_id, item.chunk.section)
            if key in seen_sections:
                continue
            seen_sections.add(key)
            lines.append(f"\n{item.chunk.section}: {item.chunk.text} [{citation}]")
            citation += 1
            if citation > 3:
                break
        lines.append("\nSe o problema continuar, abra um chamado informando o que já foi tentado.")
        return "\n".join(lines)

    @staticmethod
    def _ticket_text(question: str, sources: list[Source]) -> str:
        if not sources:
            return f"Preciso de ajuda com a seguinte solicitação: {question}"
        titles = ", ".join(dict.fromkeys(source.title for source in sources))
        return (
            f"Preciso de ajuda com a seguinte solicitação: {question}\n"
            f"Consultei a base de conhecimento ({titles}), mas o problema não foi resolvido."
        )

    def _generate_with_llm(
        self, question: str, retrieved: list[RetrievedChunk]
    ) -> str | None:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            return None

        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        context = "\n\n".join(
            f"[{index}] {item.chunk.title} — {item.chunk.section}\n{item.chunk.text}"
            for index, item in enumerate(retrieved, start=1)
        )
        payload = {
            "model": model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Você é um assistente de suporte. Responda em português usando "
                        "somente as fontes fornecidas. Cite as fontes como [1], [2]. "
                        "Se as fontes não forem suficientes, diga isso claramente. "
                        "Nunca peça senha, código de autenticação ou dados sigilosos."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Pergunta: {question}\n\nFontes:\n{context}",
                },
            ],
        }
        request = Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=20) as response:
                data = json.loads(response.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            return content or None
        except (KeyError, IndexError, TypeError, URLError, TimeoutError, json.JSONDecodeError):
            return None
