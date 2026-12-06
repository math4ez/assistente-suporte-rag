from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any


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
