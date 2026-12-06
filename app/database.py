from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np

from .embeddings import embedding_from_blob, embedding_to_blob
from .knowledge import Chunk, Document


class InteractionStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    answered INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    mode TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    interaction_id INTEGER NOT NULL REFERENCES interactions(id),
                    helpful INTEGER NOT NULL,
                    comment TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def record(self, result: dict[str, Any]) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO interactions
                    (created_at, question, answer, answered, confidence, mode)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    result["question"],
                    result["answer"],
                    int(result["answered"]),
                    result["confidence"],
                    result["mode"],
                ),
            )
            return int(cursor.lastrowid)

    def add_feedback(self, interaction_id: int, helpful: bool, comment: str | None) -> bool:
        with self._connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM interactions WHERE id = ?", (interaction_id,)
            ).fetchone()
            if not exists:
                return False
            connection.execute(
                """
                INSERT INTO feedback (interaction_id, helpful, comment, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    interaction_id,
                    int(helpful),
                    comment,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            return True

    def metrics(self) -> dict[str, Any]:
        with self._connect() as connection:
            totals = connection.execute(
                """
                SELECT COUNT(*) AS total,
                       COALESCE(SUM(answered), 0) AS answered
                FROM interactions
                """
            ).fetchone()
            feedback = connection.execute(
                """
                SELECT COUNT(*) AS total,
                       COALESCE(SUM(helpful), 0) AS helpful
                FROM feedback
                """
            ).fetchone()
        total = int(totals["total"])
        answered = int(totals["answered"])
        feedback_total = int(feedback["total"])
        helpful = int(feedback["helpful"])
        return {
            "interactions": total,
            "answered": answered,
            "fallback": total - answered,
            "answer_rate": round(answered / total, 4) if total else None,
            "feedback": feedback_total,
            "helpful_rate": round(helpful / feedback_total, 4) if feedback_total else None,
        }


class KnowledgeStore:
    """Persiste documentos enviados e seus embeddings em SQLite.

    Para a escala deste projeto, os vetores ficam como BLOB float32 e a
    similaridade é calculada em memória com NumPy. A interface separa a
    persistência do recuperador, permitindo trocar por pgvector/Qdrant depois.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS uploaded_documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    source TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    origin TEXT NOT NULL DEFAULT 'upload',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS uploaded_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES uploaded_documents(id) ON DELETE CASCADE,
                    section TEXT NOT NULL,
                    text TEXT NOT NULL,
                    keywords TEXT NOT NULL DEFAULT '',
                    embedding BLOB,
                    embedding_model TEXT
                );
                """
            )
            columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(uploaded_documents)")
            }
            if "origin" not in columns:
                connection.execute(
                    "ALTER TABLE uploaded_documents "
                    "ADD COLUMN origin TEXT NOT NULL DEFAULT 'upload'"
                )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def save_document(
        self,
        document: Document,
        *,
        filename: str,
        content_hash: str,
        embeddings: np.ndarray | None = None,
        embedding_model: str | None = None,
    ) -> None:
        if embeddings is not None and len(embeddings) != len(document.chunks):
            raise ValueError("Quantidade de embeddings diferente da quantidade de trechos.")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO uploaded_documents
                    (id, title, category, source, filename, content_hash, origin, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.document_id,
                    document.title,
                    document.category,
                    document.source,
                    filename,
                    content_hash,
                    document.origin,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            for index, chunk in enumerate(document.chunks):
                vector = embeddings[index] if embeddings is not None else None
                connection.execute(
                    """
                    INSERT INTO uploaded_chunks
                        (document_id, section, text, keywords, embedding, embedding_model)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document.document_id,
                        chunk.section,
                        chunk.text,
                        chunk.keywords,
                        embedding_to_blob(vector) if vector is not None else None,
                        embedding_model if vector is not None else None,
                    ),
                )

    def load_documents(self) -> list[Document]:
        with self._connect() as connection:
            documents = connection.execute(
                "SELECT * FROM uploaded_documents ORDER BY created_at, title"
            ).fetchall()
            result: list[Document] = []
            for row in documents:
                chunk_rows = connection.execute(
                    "SELECT * FROM uploaded_chunks WHERE document_id = ? ORDER BY id",
                    (row["id"],),
                ).fetchall()
                chunks = tuple(
                    Chunk(
                        document_id=row["id"],
                        title=row["title"],
                        category=row["category"],
                        section=chunk["section"],
                        text=chunk["text"],
                        source=row["source"],
                        keywords=chunk["keywords"],
                    )
                    for chunk in chunk_rows
                )
                result.append(
                    Document(
                        document_id=row["id"],
                        title=row["title"],
                        category=row["category"],
                        source=row["source"],
                        chunks=chunks,
                        origin=row["origin"] if "origin" in row.keys() else "upload",
                    )
                )
            return result

    def load_embeddings(
        self, embedding_model: str
    ) -> dict[tuple[str, str, str], np.ndarray]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT document_id, section, text, embedding
                FROM uploaded_chunks
                WHERE embedding IS NOT NULL AND embedding_model = ?
                """,
                (embedding_model,),
            ).fetchall()
        return {
            (row["document_id"], row["section"], row["text"]): embedding_from_blob(
                row["embedding"]
            )
            for row in rows
        }

    def find_by_hash(self, content_hash: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id FROM uploaded_documents WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
        return str(row["id"]) if row else None

    def delete_document(self, document_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM uploaded_documents WHERE id = ?", (document_id,)
            )
            return cursor.rowcount > 0
