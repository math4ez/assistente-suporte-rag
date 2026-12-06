from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class Chunk:
    document_id: str
    title: str
    category: str
    section: str
    text: str
    source: str
    keywords: str = ""


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    category: str
    source: str
    chunks: tuple[Chunk, ...]


def _metadata(lines: list[str], label: str) -> str:
    prefix = f"{label}:"
    for line in lines:
        if line.startswith(prefix):
            return line.removeprefix(prefix).strip()
    return ""


def load_documents(directory: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(directory.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        lines = raw.splitlines()
        title = next((line[2:].strip() for line in lines if line.startswith("# ")), path.stem)
        category = _metadata(lines, "Categoria") or "Suporte"
        keywords = _metadata(lines, "Palavras-chave")
        sections = re.split(r"\n## ", raw)
        chunks: list[Chunk] = []
        for section in sections[1:]:
            heading, _, body = section.partition("\n")
            text = " ".join(body.split())
            if not text:
                continue
            chunks.append(
                Chunk(
                    document_id=path.stem,
                    title=title,
                    category=category,
                    section=heading.strip(),
                    text=text,
                    source=f"data/knowledge/{path.name}",
                    keywords=keywords,
                )
            )
        documents.append(
            Document(
                document_id=path.stem,
                title=title,
                category=category,
                source=f"data/knowledge/{path.name}",
                chunks=tuple(chunks),
            )
        )
    return documents
