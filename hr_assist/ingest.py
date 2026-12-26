import logging
from collections import defaultdict

from hr_assist.chunking import TokenBudget, chunk_document
from hr_assist.config import Settings
from hr_assist.documents import extract_documents
from hr_assist.indexing import corpus_fingerprint, save_index
from hr_assist.models import encode_passages, load_budget, load_embedding_model


def ingest(settings: Settings, embedding_model=None, budget: TokenBudget | None = None) -> None:
    fingerprint = corpus_fingerprint(settings.data_dir)
    pages = extract_documents(settings.data_dir)
    if embedding_model is None:
        embedding_model = load_embedding_model(settings)
    if budget is None:
        budget = load_budget(settings, embedding_model)
    documents = defaultdict(list)
    for page in pages:
        documents[page.document_id].append(page)
    chunks = [chunk for document in documents.values() for chunk in chunk_document(document, budget)]
    if not chunks:
        raise ValueError("Corpus vide après extraction et découpage.")
    embeddings = encode_passages(embedding_model, [chunk.text for chunk in chunks], budget)
    save_index(settings, pages, chunks, embeddings, fingerprint)
    logging.info("Ingestion terminée : %d documents, %d pages, %d chunks, dimension %d.",
                 len(documents), len(pages), len(chunks), embeddings.shape[1])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        ingest(Settings())
    except Exception as exc:
        logging.error("Échec de l'ingestion (%s). Vérifier les PDF, la configuration et l'accès aux modèles.",
                      type(exc).__name__)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
