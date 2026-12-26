import hashlib
from collections import Counter
from pathlib import Path

import pymupdf

from hr_assist.schemas import Page


def pdf_paths(directory: Path) -> list[Path]:
    paths = sorted(path for path in directory.glob("*") if path.is_file() and path.suffix.lower() == ".pdf")
    if not paths:
        raise ValueError("Aucun PDF disponible.")
    return paths


def extract_documents(directory: Path) -> list[Page]:
    pages = []
    for path in pdf_paths(directory):
        document_id = hashlib.sha256(path.name.encode()).hexdigest()[:16]
        try:
            with pymupdf.open(path) as document:
                if document.needs_pass or not len(document):
                    raise ValueError("PDF protégé ou vide.")
                document_pages = []
                for number, page in enumerate(document, start=1):
                    text = page.get_text("text", sort=True)
                    lines = [line for block in page.get_text("dict", sort=True)["blocks"]
                             for line in block.get("lines", [])]
                    sizes = Counter()
                    for line in lines:
                        for span in line["spans"]:
                            sizes[round(span["size"], 1)] += len(span["text"].strip())
                    body_size = sizes.most_common(1)[0][0] if sizes else 0
                    headings = []
                    for line in lines:
                        spans = [span for span in line["spans"] if span["text"].strip()]
                        value = "".join(span["text"] for span in spans).strip()
                        if spans and 0 < len(value) <= 120 and all(
                            span["size"] > body_size + 1 or span["flags"] & 16 for span in spans
                        ):
                            headings.append(value)
                    document_pages.append(Page(
                        document_id=document_id, document_name=path.name,
                        document_title=path.stem, page=number, text=text, headings=headings,
                    ))
                first_text = next((p for p in document_pages if p.text.strip()), None)
                if first_text is None:
                    raise ValueError("PDF sans texte extractible.")
                title_lines = first_text.headings[:2]
                title = " — ".join(title_lines) if title_lines else first_text.text.strip().splitlines()[0]
                for page in document_pages:
                    page.document_title = title[:240]
                pages.extend(document_pages)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(f"Extraction impossible pour {path.name} : {exc}") from exc
    return pages


def document_text(pages: list[Page]) -> tuple[str, list[tuple[int, int, int]]]:
    parts = []
    spans = []
    position = 0
    for page in pages:
        parts.append(page.text)
        spans.append((page.page, position, position + len(page.text)))
        position += len(page.text) + 2
    return "\n\n".join(parts), spans
