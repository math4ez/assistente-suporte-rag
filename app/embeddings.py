from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import numpy as np


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingProvider(Protocol):
    model_name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Retorna uma matriz normalizada com um embedding por texto."""


class FastEmbedProvider:
    """Embeddings multíngues locais via ONNX, sem chave de API.

    O modelo é baixado na primeira utilização e mantido em cache. A carga é
    preguiçosa para a API conseguir iniciar em modo lexical quando o modelo
    ainda não está disponível.
    """

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.model_name = model_name or os.getenv(
            "ASSISTANT_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        )
        default_cache = Path(__file__).resolve().parent.parent / "data" / "model-cache"
        self.cache_dir = cache_dir or Path(
            os.getenv("ASSISTANT_MODEL_CACHE", default_cache)
        )
        self._model = None

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = np.asarray(list(self._load().embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)


def embedding_to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def embedding_from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()
