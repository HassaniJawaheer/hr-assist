import hashlib
import json
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from hr_assist.config import Settings
from hr_assist.documents import document_text, pdf_paths
from hr_assist.schemas import Chunk, Page


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def corpus_fingerprint(directory: Path) -> str:
    names = [path.name for path in pdf_paths(directory)]
    return hashlib.sha256(json.dumps(names, ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass
class LocalIndex:
    pages: list[Page]
    chunks: list[Chunk]
    embeddings: np.ndarray
    manifest: dict


def validate_embeddings(embeddings: np.ndarray, count: int, dimension: int) -> None:
    if embeddings.ndim != 2 or embeddings.shape != (count, dimension) or not count or dimension < 1:
        raise ValueError("Dimensions des embeddings incohérentes.")
    if not np.issubdtype(embeddings.dtype, np.floating) or not np.isfinite(embeddings).all():
        raise ValueError("Embeddings invalides.")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-4):
        raise ValueError("Les embeddings doivent être normalisés.")


def save_index(
    settings: Settings, pages: list[Page], chunks: list[Chunk], embeddings: np.ndarray,
    corpus: str,
) -> Path:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2:
        raise ValueError("Matrice d'embeddings attendue.")
    validate_embeddings(embeddings, len(chunks), embeddings.shape[1])
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    snapshot = Path(tempfile.mkdtemp(prefix="index-", dir=settings.index_dir))
    for name, items in (("pages.json", pages), ("chunks.json", chunks)):
        (snapshot / name).write_text(
            json.dumps([item.model_dump() for item in items], ensure_ascii=False, indent=2), encoding="utf-8"
        )
    np.save(snapshot / "embeddings.npy", embeddings, allow_pickle=False)
    manifest = {
        "version": 2,
        "configuration": settings.index_configuration(),
        "corpus": corpus,
        "chunk_ids": [chunk.chunk_id for chunk in chunks],
        "dimension": embeddings.shape[1],
        "files": {name: file_digest(snapshot / name) for name in ("pages.json", "chunks.json", "embeddings.npy")},
    }
    (snapshot / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pointer = settings.index_dir / f".{snapshot.name}.current"
    pointer.write_text(snapshot.name, encoding="utf-8")
    os.replace(pointer, settings.index_dir / "CURRENT")
    return snapshot


def load_index(settings: Settings) -> LocalIndex:
    try:
        name = (settings.index_dir / "CURRENT").read_text(encoding="utf-8").strip()
        if not name.startswith("index-") or Path(name).name != name:
            raise ValueError("Référence d'index invalide.")
        snapshot = settings.index_dir / name
        manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
        if manifest["version"] != 2 or manifest["configuration"] != settings.index_configuration():
            raise ValueError("Configuration différente de celle utilisée pour l'ingestion.")
        if manifest["corpus"] != corpus_fingerprint(settings.data_dir):
            raise ValueError("La liste des PDF a changé depuis l'ingestion.")
        for filename in ("pages.json", "chunks.json", "embeddings.npy"):
            if file_digest(snapshot / filename) != manifest["files"][filename]:
                raise ValueError("Fichier d'index corrompu.")
        chunks = TypeAdapter(list[Chunk]).validate_json((snapshot / "chunks.json").read_bytes())
        pages = TypeAdapter(list[Page]).validate_json((snapshot / "pages.json").read_bytes())
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        if chunk_ids != manifest["chunk_ids"] or len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Ordre ou identifiants des chunks incohérents.")
        embeddings = np.load(snapshot / "embeddings.npy", allow_pickle=False)
        validate_embeddings(embeddings, len(chunks), manifest["dimension"])
        documents = defaultdict(list)
        for page in pages:
            documents[page.document_id].append(page)
        sources = {key: document_text(value) for key, value in documents.items()}
        for chunk in chunks:
            text, spans = sources[chunk.document_id]
            expected_pages = [number for number, a, b in spans
                              if text[max(a, chunk.start):min(b, chunk.end)].strip()
                              and max(a, chunk.start) < min(b, chunk.end)]
            if text[chunk.start:chunk.end] != chunk.text or expected_pages != chunk.pages:
                raise ValueError("Provenance du chunk incohérente.")
            origin = documents[chunk.document_id][0]
            if (chunk.document_name, chunk.document_title) != (origin.document_name, origin.document_title):
                raise ValueError("Métadonnées du chunk incohérentes.")
        return LocalIndex(pages=pages, chunks=chunks, embeddings=embeddings, manifest=manifest)
    except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
        raise ValueError("Index absent ou incohérent. Relancer : python -m hr_assist.ingest") from exc
