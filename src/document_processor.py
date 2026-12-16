"""Multi-format document ingestion, cleaning, and metadata-rich chunking."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class DocumentChunk:
    """Represents a single indexed text chunk with provenance metadata."""

    chunk_id: str
    content: str
    source: str
    file_type: str
    file_hash: str
    page: int | str
    chunk_index: int
    char_count: int
    token_est: int
    uploaded_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentChunk":
        return cls(**data)


def compute_file_hash(file_bytes: bytes) -> str:
    """Compute SHA-256 hex digest for deduplication."""
    return hashlib.sha256(file_bytes).hexdigest()


def _clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks."""
    lines = [line.strip() for line in text.splitlines()]
    cleaned_lines: list[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                cleaned_lines.append("")
        else:
            blank_count = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _load_pdf(file_bytes: bytes, filename: str) -> tuple[list[Document], int]:
    """Extract text page-by-page from a PDF using PyMuPDF with pypdf fallback."""
    docs: list[Document] = []
    try:
        import fitz  # PyMuPDF

        with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
            page_count = len(pdf)
            for idx, page in enumerate(pdf, start=1):
                text = _clean_text(page.get_text("text"))
                if text:
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={"source": filename, "page": idx, "file_type": "pdf"},
                        )
                    )
        return docs, page_count
    except Exception:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        page_count = len(reader.pages)
        for idx, page in enumerate(reader.pages, start=1):
            text = _clean_text(page.extract_text() or "")
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": idx, "file_type": "pdf"},
                    )
                )
        return docs, page_count


def _load_docx(file_bytes: bytes, filename: str) -> tuple[list[Document], int]:
    """Extract paragraphs and tables from a DOCX file."""
    import docx

    document = docx.Document(io.BytesIO(file_bytes))
    parts: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        for row in table.rows:
            row_vals = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(row_vals):
                parts.append(" | ".join(row_vals))

    full_text = _clean_text("\n\n".join(parts))
    if not full_text:
        return [], 0
    return [
        Document(
            page_content=full_text,
            metadata={"source": filename, "page": 1, "file_type": "docx"},
        )
    ], 1


def _load_text(file_bytes: bytes, filename: str, ext: str) -> tuple[list[Document], int]:
    """Load plain text or markdown files."""
    text = file_bytes.decode("utf-8", errors="replace")
    cleaned = _clean_text(text)
    if not cleaned:
        return [], 0
    return [
        Document(
            page_content=cleaned,
            metadata={"source": filename, "page": 1, "file_type": ext.lstrip(".")},
        )
    ], 1


def _load_csv(file_bytes: bytes, filename: str) -> tuple[list[Document], int]:
    """Convert CSV rows into readable structured text blocks."""
    text = file_bytes.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        return [], 0

    headers = rows[0]
    data_rows = rows[1:]
    docs: list[Document] = []
    batch_size = 20

    for start in range(0, max(1, len(data_rows)), batch_size):
        batch = data_rows[start : start + batch_size]
        lines = []
        for row_idx, row in enumerate(batch, start=start + 1):
            pairs = [
                f"{headers[i] if i < len(headers) else f'col_{i}'}: {val}"
                for i, val in enumerate(row)
                if val.strip()
            ]
            if pairs:
                lines.append(f"Row {row_idx} | " + " ; ".join(pairs))
        if lines:
            docs.append(
                Document(
                    page_content="\n".join(lines),
                    metadata={
                        "source": filename,
                        "page": f"rows {start + 1}-{start + len(batch)}",
                        "file_type": "csv",
                    },
                )
            )
    return docs, len(data_rows)


def process_uploaded_file(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> tuple[list[DocumentChunk], dict[str, Any]]:
    """Parse a supported file and split it into DocumentChunk objects with metadata."""
    ext = Path(filename).suffix.lower()
    file_hash = compute_file_hash(file_bytes)
    uploaded_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    if ext == ".pdf":
        raw_docs, unit_count = _load_pdf(file_bytes, filename)
    elif ext == ".docx":
        raw_docs, unit_count = _load_docx(file_bytes, filename)
    elif ext in {".txt", ".md"}:
        raw_docs, unit_count = _load_text(file_bytes, filename, ext)
    elif ext == ".csv":
        raw_docs, unit_count = _load_csv(file_bytes, filename)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    if not raw_docs:
        raise ValueError(f"No readable text could be extracted from '{filename}'.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
    )
    split_docs = splitter.split_documents(raw_docs)

    chunks: list[DocumentChunk] = []
    for idx, doc in enumerate(split_docs):
        content = doc.page_content.strip()
        if not content:
            continue
        chunks.append(
            DocumentChunk(
                chunk_id=f"{file_hash[:10]}_{idx}",
                content=content,
                source=filename,
                file_type=doc.metadata.get("file_type", ext.lstrip(".")),
                file_hash=file_hash,
                page=doc.metadata.get("page", 1),
                chunk_index=idx,
                char_count=len(content),
                token_est=max(1, len(content) // 4),
                uploaded_at=uploaded_at,
            )
        )

    doc_meta = {
        "filename": filename,
        "file_type": ext.lstrip("."),
        "file_hash": file_hash,
        "size_bytes": len(file_bytes),
        "units": unit_count,
        "chunk_count": len(chunks),
        "uploaded_at": uploaded_at,
    }
    return chunks, doc_meta

