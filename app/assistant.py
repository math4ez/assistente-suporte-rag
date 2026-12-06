from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from .knowledge import load_documents
from .retrieval import RetrievedChunk, TfidfRetriever


DEFAULT_KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge"
ANSWER_THRESHOLD = 0.12


@dataclass(frozen=True)
class Source:
    document_id: str
    title: str
    category: str
    section: str
    source: str
    score: float
    excerpt: str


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
    def __init__(self, knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR) -> None:
        self.documents = load_documents(knowledge_dir)
        self.retriever = TfidfRetriever(self.documents)

    def ask(self, question: str) -> Answer:
        question = " ".join(question.split())
        retrieved = self.retriever.search(question)
        best_score = retrieved[0].score if retrieved else 0.0
        relevant = [item for item in retrieved if item.score >= ANSWER_THRESHOLD]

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
