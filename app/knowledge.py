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
    origin: str = "base"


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


def _split_long_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    """Divide textos longos em trechos com sobreposição para preservar contexto."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return [text] if text else []
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = max(text.rfind(". ", start, end), text.rfind("; ", start, end))
            if boundary > start + max_chars // 2:
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def document_from_sections(
    *,
    document_id: str,
    title: str,
    category: str,
    source: str,
    sections: list[tuple[str, str]],
    origin: str = "upload",
    keywords: str = "",
) -> Document:
    chunks: list[Chunk] = []
    for section, body in sections:
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
        if not paragraphs and body.strip():
            paragraphs = [body.strip()]
        current = ""
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}".strip()
            if current and len(candidate) > 900:
                for piece in _split_long_text(current):
                    chunks.append(
                        Chunk(document_id, title, category, section, piece, source, keywords)
                    )
                current = paragraph
            else:
                current = candidate
        if current:
            for piece in _split_long_text(current):
                chunks.append(
                    Chunk(document_id, title, category, section, piece, source, keywords)
                )
    if not chunks:
        raise ValueError("O documento não contém texto aproveitável.")
    return Document(
        document_id=document_id,
        title=title,
        category=category,
        source=source,
        chunks=tuple(chunks),
        origin=origin,
    )


def parse_text_document(
    *,
    document_id: str,
    title: str,
    category: str,
    source: str,
    text: str,
    origin: str = "upload",
) -> Document:
    """Converte Markdown/texto em seções usando títulos quando existirem."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ValueError("O documento não contém texto aproveitável.")
    heading_pattern = re.compile(r"(?m)^(#{1,3})\s+(.+)$")
    matches = list(heading_pattern.finditer(normalized))
    sections: list[tuple[str, str]] = []
    if matches:
        intro = normalized[: matches[0].start()].strip()
        if intro:
            sections.append(("Introdução", intro))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(normalized)
            body = normalized[match.end() : end].strip()
            if body:
                sections.append((match.group(2).strip(), body))
    else:
        sections.append(("Conteúdo", normalized))
    return document_from_sections(
        document_id=document_id,
        title=title,
        category=category,
        source=source,
        sections=sections,
        origin=origin,
    )
