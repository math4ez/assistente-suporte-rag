from __future__ import annotations

from dataclasses import dataclass
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .embeddings import EmbeddingProvider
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
    lexical_score: float | None = None
    semantic_score: float | None = None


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

    def score_all(self, question: str):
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
        return cosine_similarity(query, self.matrix).ravel()

    def search(self, question: str, limit: int = 4) -> list[RetrievedChunk]:
        if not question.strip():
            return []
        scores = self.score_all(question)
        ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)

        # No máximo dois trechos do mesmo documento, para a resposta não ficar
        # presa a uma única página quando há uma segunda fonte relevante.
        selected: list[RetrievedChunk] = []
        per_document: dict[str, int] = {}
        for index in ranked:
            chunk = self.chunks[index]
            if per_document.get(chunk.document_id, 0) >= 2:
                continue
            selected.append(RetrievedChunk(chunk=chunk, score=float(scores[index]), lexical_score=float(scores[index])))
            per_document[chunk.document_id] = per_document.get(chunk.document_id, 0) + 1
            if len(selected) >= limit:
                break
        return selected


class HybridRetriever:
    """Combina TF-IDF (termos exatos) com embeddings (significado).

    A busca lexical continua importante para siglas e nomes de sistemas,
    enquanto a parte semântica encontra paráfrases sem palavras em comum.
    """

    def __init__(
        self,
        documents: list[Document],
        embedder: EmbeddingProvider,
        *,
        semantic_weight: float = 0.45,
        precomputed_embeddings: dict[tuple[str, str, str], object] | None = None,
    ) -> None:
        self.documents = documents
        self.lexical = TfidfRetriever(documents)
        self.chunks = self.lexical.chunks
        self.embedder = embedder
        self.semantic_weight = semantic_weight
        texts = [
            f"{chunk.title}. {chunk.category}. {chunk.section}. {chunk.keywords}. {chunk.text}"
            for chunk in self.chunks
        ]
        cached = precomputed_embeddings or {}
        vectors: list[object | None] = []
        missing_indexes: list[int] = []
        missing_texts: list[str] = []
        for index, chunk in enumerate(self.chunks):
            key = (chunk.document_id, chunk.section, chunk.text)
            vector = cached.get(key)
            vectors.append(vector)
            if vector is None:
                missing_indexes.append(index)
                missing_texts.append(texts[index])
        if missing_texts:
            encoded = embedder.encode(missing_texts)
            for index, vector in zip(missing_indexes, encoded):
                vectors[index] = vector
        import numpy as np

        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        self.embeddings = matrix / np.maximum(norms, 1e-12)

    def search(self, question: str, limit: int = 4) -> list[RetrievedChunk]:
        if not question.strip():
            return []
        lexical_scores = self.lexical.score_all(question)
        query_vector = self.embedder.encode([question])[0]
        semantic_scores = self.embeddings @ query_vector
        combined = (
            self.semantic_weight * semantic_scores
            + (1 - self.semantic_weight) * lexical_scores
        )
        ranked = sorted(range(len(combined)), key=lambda index: combined[index], reverse=True)
        selected: list[RetrievedChunk] = []
        per_document: dict[str, int] = {}
        for index in ranked:
            chunk = self.chunks[index]
            if per_document.get(chunk.document_id, 0) >= 2:
                continue
            selected.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=float(combined[index]),
                    lexical_score=float(lexical_scores[index]),
                    semantic_score=float(semantic_scores[index]),
                )
            )
            per_document[chunk.document_id] = per_document.get(chunk.document_id, 0) + 1
            if len(selected) >= limit:
                break
        return selected
