from __future__ import annotations

from dataclasses import dataclass
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .knowledge import Chunk, Document


PORTUGUESE_STOP_WORDS = {
    "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos",
    "e", "em", "eu", "foi", "ja", "mais", "mas", "meu", "minha", "nao",
    "no", "nos", "o", "os", "para", "pela", "pelo", "por", "que", "se",
    "sem", "ser", "um", "uma", "voce", "qual", "quais", "onde", "quando",
    "quem", "porque", "melhor", "faco", "fazer", "preciso", "quero",
}


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


class TfidfRetriever:
    """Recuperador local usado na demo e como fallback sem provedor externo."""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.chunks = [chunk for document in documents for chunk in document.chunks]
        corpus = [
            normalize(
                f"{chunk.title} {chunk.title} {chunk.title} {chunk.category} "
                f"{chunk.section} {chunk.section} {chunk.keywords} {chunk.text}"
            )
            for chunk in self.chunks
        ]
        self.vectorizer = TfidfVectorizer(
            preprocessor=normalize,
            stop_words=sorted(PORTUGUESE_STOP_WORDS),
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, question: str, limit: int = 4) -> list[RetrievedChunk]:
        if not question.strip():
            return []
        expanded = question
        synonyms = {
            "venceu": "expirada vencida",
            "bloqueie": "bloqueada bloqueio",
            "monitor": "equipamento",
            "sala inteira": "várias pessoas mesma área sem internet",
            "trocar": "redefinir troca",
            "teams": "microsoft 365 aplicativo",
            "outlook": "microsoft 365 aplicativo",
        }
        normalized_question = normalize(question)
        for term, expansion in synonyms.items():
            if term in normalized_question:
                expanded += f" {expansion}"
        query = self.vectorizer.transform([expanded])
        scores = cosine_similarity(query, self.matrix).ravel()
        ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)

        # No máximo dois trechos do mesmo documento, para a resposta não ficar
        # presa a uma única página quando há uma segunda fonte relevante.
        selected: list[RetrievedChunk] = []
        per_document: dict[str, int] = {}
        for index in ranked:
            chunk = self.chunks[index]
            if per_document.get(chunk.document_id, 0) >= 2:
                continue
            selected.append(RetrievedChunk(chunk=chunk, score=float(scores[index])))
            per_document[chunk.document_id] = per_document.get(chunk.document_id, 0) + 1
            if len(selected) >= limit:
                break
        return selected
