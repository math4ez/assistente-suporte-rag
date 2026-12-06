from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import re
import unicodedata
import uuid

from .knowledge import Document, document_from_sections, parse_text_document


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True)
class ParsedUpload:
    document: Document
    filename: str
    content_hash: str


def _slug(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(char for char in normalized if not unicodedata.combining(char))
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    return slug[:60] or "documento"


def _decode_text(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Não foi possível decodificar o arquivo de texto.")


def _pdf_sections(content: bytes) -> list[tuple[str, str]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependência declarada
        raise ValueError("Suporte a PDF não está instalado.") from exc
    try:
        reader = PdfReader(BytesIO(content))
        sections = []
        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append((f"Página {index}", text))
    except Exception as exc:
        raise ValueError("Não foi possível ler o PDF enviado.") from exc
    if not sections:
        raise ValueError("O PDF não contém texto extraível.")
    return sections


def _docx_sections(content: bytes) -> list[tuple[str, str]]:
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:  # pragma: no cover - dependência declarada
        raise ValueError("Suporte a DOCX não está instalado.") from exc
    try:
        parsed = DocxDocument(BytesIO(content))
    except Exception as exc:
        raise ValueError("Não foi possível ler o DOCX enviado.") from exc

    sections: list[tuple[str, str]] = []
    current_title = "Conteúdo"
    current: list[str] = []
    for paragraph in parsed.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower()
        if style.startswith("heading") or style.startswith("título"):
            if current:
                sections.append((current_title, "\n\n".join(current)))
            current_title = text
            current = []
        else:
            current.append(text)
    for table in parsed.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            current.append("\n".join(rows))
    if current:
        sections.append((current_title, "\n\n".join(current)))
    if not sections:
        raise ValueError("O DOCX não contém texto aproveitável.")
    return sections


def parse_upload(
    filename: str,
    content: bytes,
    *,
    title: str | None = None,
    category: str | None = None,
) -> ParsedUpload:
    safe_filename = Path(filename or "documento").name
    extension = Path(safe_filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Formato não suportado. Envie um arquivo: {supported}.")
    if not content:
        raise ValueError("O arquivo enviado está vazio.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("O arquivo excede o limite de 5 MB.")

    content_hash = hashlib.sha256(content).hexdigest()
    document_id = f"upload-{_slug(Path(safe_filename).stem)}-{uuid.uuid4().hex[:8]}"
    document_title = (title or Path(safe_filename).stem.replace("-", " ").replace("_", " ")).strip()
    document_category = (category or "Documentos enviados").strip() or "Documentos enviados"
    source = f"upload:{safe_filename}"

    if extension in {".txt", ".md", ".markdown"}:
        document = parse_text_document(
            document_id=document_id,
            title=document_title,
            category=document_category,
            source=source,
            text=_decode_text(content),
        )
    elif extension == ".pdf":
        document = document_from_sections(
            document_id=document_id,
            title=document_title,
            category=document_category,
            source=source,
            sections=_pdf_sections(content),
        )
    else:
        document = document_from_sections(
            document_id=document_id,
            title=document_title,
            category=document_category,
            source=source,
            sections=_docx_sections(content),
        )
    return ParsedUpload(document=document, filename=safe_filename, content_hash=content_hash)
