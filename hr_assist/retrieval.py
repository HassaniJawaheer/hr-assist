import re
import unicodedata
from collections import defaultdict
from threading import Lock

import numpy as np
from rank_bm25 import BM25Okapi

from hr_assist.chunking import TokenBudget
from hr_assist.config import Settings
from hr_assist.indexing import LocalIndex, validate_embeddings
from hr_assist.schemas import RetrievalResult, SearchHit


def lexical_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    normalized = "".join(character for character in normalized if not unicodedata.combining(character))
    return re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)


def ranked_hits(chunk_ids: list[str], scores, limit: int) -> list[SearchHit]:
    pairs = sorted(zip(chunk_ids, scores), key=lambda pair: (-float(pair[1]), pair[0]))[:limit]
    return [SearchHit(chunk_id=chunk_id, score=float(score), rank=rank)
            for rank, (chunk_id, score) in enumerate(pairs, start=1)]


def reciprocal_rank_fusion(rankings: list[list[SearchHit]], constant: int, limit: int) -> list[SearchHit]:
    if constant < 1 or limit < 1:
        raise ValueError("Constante RRF et limite positives attendues.")
    scores = defaultdict(float)
    for ranking in rankings:
        for hit in ranking:
            scores[hit.chunk_id] += 1.0 / (constant + hit.rank)
    return ranked_hits(list(scores), list(scores.values()), limit)


def select_passages(hits: list[SearchHit], threshold: float, top_k: int) -> list[SearchHit]:
    return sorted((hit for hit in hits if hit.score >= threshold), key=lambda hit: (-hit.score, hit.chunk_id))[:top_k]


class Retriever:
    def __init__(self, settings: Settings, index: LocalIndex, embedding_model, reranker, budget: TokenBudget):
        self.settings = settings
        self.index = index
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.budget = budget
        self.chunks = {chunk.chunk_id: chunk for chunk in index.chunks}
        self.chunk_ids = list(self.chunks)
        self.tokens = [lexical_tokens(chunk.text) for chunk in index.chunks]
        self.bm25_index = BM25Okapi(self.tokens) if any(self.tokens) else None
        self.lock = Lock()
        dimension = embedding_model.get_sentence_embedding_dimension()
        validate_embeddings(index.embeddings, len(index.chunks), dimension)
        if any(not budget.fits(chunk.text) for chunk in index.chunks):
            raise ValueError("Les chunks dépassent les limites actuelles ; relancer l'ingestion.")

    def bm25(self, question: str) -> list[SearchHit]:
        tokens = lexical_tokens(question)
        if not tokens or self.bm25_index is None:
            return []
        scores = self.bm25_index.get_scores(tokens)
        matches = [(chunk_id, score) for chunk_id, score, document_tokens
                   in zip(self.chunk_ids, scores, self.tokens)
                   if set(tokens).intersection(document_tokens)]
        if not matches or not any(score != 0 for _, score in matches):
            return []
        return ranked_hits([item[0] for item in matches], [item[1] for item in matches],
                           self.settings.retrieval_top_n)

    def dense(self, question: str) -> list[SearchHit]:
        with self.lock:
            vector = self.embedding_model.encode(
                self.settings.embedding_query_prefix + question,
                normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
            )
        vector = np.asarray(vector)
        if vector.shape != (self.index.embeddings.shape[1],) or not np.isfinite(vector).all():
            raise ValueError("Embedding de question invalide.")
        return ranked_hits(self.chunk_ids, self.index.embeddings @ vector, self.settings.retrieval_top_n)

    def fuse(self, lexical: list[SearchHit], dense: list[SearchHit]) -> list[SearchHit]:
        return reciprocal_rank_fusion([lexical, dense], self.settings.rrf_constant, self.settings.retrieval_top_n)

    def rerank(self, question: str, candidates: list[SearchHit]) -> list[SearchHit]:
        if not candidates:
            return []
        pairs = [(question, self.chunks[hit.chunk_id].text) for hit in candidates]
        for query, passage in pairs:
            self.budget.validate_pair(query, passage)
        with self.lock:
            scores = np.asarray(self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)).reshape(-1)
        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise ValueError("Scores de reranking invalides.")
        return ranked_hits([hit.chunk_id for hit in candidates], scores, len(candidates))

    def search(self, question: str) -> RetrievalResult:
        self.budget.validate_question(question)
        lexical = self.bm25(question)
        dense = self.dense(question)
        fused = self.fuse(lexical, dense)
        reranked = self.rerank(question, fused)
        selected = select_passages(reranked, self.settings.rerank_threshold, self.settings.rerank_top_k)
        return RetrievalResult(bm25=lexical, dense=dense, fused=fused, reranked=reranked, selected=selected)
