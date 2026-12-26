import re

from hr_assist.config import Settings
from hr_assist.documents import document_text
from hr_assist.schemas import Chunk, Page


class TokenBudget:
    def __init__(self, embedding_tokenizer, reranker_tokenizer, settings: Settings):
        self.embedding = embedding_tokenizer
        self.reranker = reranker_tokenizer
        self.settings = settings
        self.embedding_limit = min(settings.model_max_tokens, embedding_tokenizer.model_max_length)
        self.reranker_limit = min(settings.model_max_tokens, reranker_tokenizer.model_max_length)
        reserved = settings.question_max_tokens + reranker_tokenizer.num_special_tokens_to_add(pair=True)
        self.passage_limit = min(settings.chunk_max_tokens, self.reranker_limit - reserved)
        if self.passage_limit < 16:
            raise ValueError("Budget des modèles insuffisant pour les passages.")

    def fits(self, text: str) -> bool:
        if not text.strip():
            return True
        embedding_tokens = self.embedding.encode(text, add_special_tokens=False)
        passage_tokens = self.embedding.encode(self.settings.embedding_passage_prefix + text)
        reranker_tokens = self.reranker.encode(text, add_special_tokens=False)
        return (len(embedding_tokens) <= self.settings.chunk_max_tokens
                and len(passage_tokens) <= self.embedding_limit
                and len(reranker_tokens) <= self.passage_limit)

    def validate_question(self, question: str) -> None:
        counts = [len(tokenizer.encode(question, add_special_tokens=False))
                  for tokenizer in (self.embedding, self.reranker)]
        encoded = self.embedding.encode(self.settings.embedding_query_prefix + question)
        if max(counts) > self.settings.question_max_tokens or len(encoded) > self.embedding_limit:
            raise ValueError(
                f"Question trop longue : maximum {self.settings.question_max_tokens} tokens. "
                "Veuillez la reformuler sans supprimer les conditions utiles."
            )

    def validate_pair(self, question: str, text: str) -> None:
        if not self.fits(text):
            raise ValueError("Un passage dépasse les limites ; relancer l'ingestion.")
        if len(self.reranker.encode(question, text)) > self.reranker_limit:
            raise ValueError("Le couple question-passage dépasse la limite du reranker.")


def trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def token_windows(text: str, start: int, end: int, budget: TokenBudget) -> list[tuple[int, int]]:
    windows = []
    while start < end:
        if budget.fits(text[start:end]):
            windows.append((start, end))
            break
        offsets = budget.embedding(
            text[start:end], add_special_tokens=False, return_offsets_mapping=True
        )["offset_mapping"]
        boundaries = sorted({right for left, right in offsets if right > left})
        low, high, best = 0, len(boundaries) - 1, 0
        while low <= high:
            middle = (low + high) // 2
            candidate = boundaries[middle]
            if budget.fits(text[start:start + candidate]):
                best = candidate
                low = middle + 1
            else:
                high = middle - 1
        if not best:
            best = 1
            if not budget.fits(text[start:start + best]):
                raise ValueError("Impossible de découper une unité avec les budgets configurés.")
        stop = start + best
        windows.append((start, stop))
        contained = [left for left, right in offsets if right <= best and right > left]
        overlap = min(budget.settings.chunk_overlap_tokens, len(contained) // 4)
        next_start = start + contained[-overlap] if overlap else stop
        start = next_start if next_start > start else stop
    return windows


def recursive_spans(
    text: str, start: int, end: int, budget: TokenBudget, level: int = 0,
) -> list[tuple[int, int]]:
    if budget.fits(text[start:end]):
        return [(start, end)]
    separators = (r"\n\s*\n", r"\n", r"(?<=[.!?;])\s+")
    if level == len(separators):
        return token_windows(text, start, end, budget)
    cuts = [start] + [start + match.end() for match in re.finditer(separators[level], text[start:end])] + [end]
    spans = []
    for left, right in zip(cuts, cuts[1:]):
        if left == right:
            continue
        for unit in recursive_spans(text, left, right, budget, level + 1):
            if spans and spans[-1][1] == unit[0] and budget.fits(text[spans[-1][0]:unit[1]]):
                spans[-1] = (spans[-1][0], unit[1])
            else:
                spans.append(unit)
    return spans


def chunk_document(pages: list[Page], budget: TokenBudget) -> list[Chunk]:
    if not pages or len({page.document_id for page in pages}) != 1:
        raise ValueError("Le découpage attend un seul document non vide.")
    pages = sorted(pages, key=lambda page: page.page)
    text, page_spans = document_text(pages)
    start, end = trim_span(text, 0, len(text))
    if start == end:
        return []
    sections = [(start, end, None)]
    if not budget.fits(text[start:end]):
        known_headings = {heading.strip() for page in pages for heading in page.headings}
        headings = []
        for match in re.finditer(r"[^\n]+", text):
            line = match.group().strip()
            numbered = re.match(r"^\d+(?:\.\d+)*[.)]?\s+\S", line)
            if len(line) <= 120 and (line in known_headings or (numbered and not line.endswith((".", ";")))):
                headings.append((match.start(), line))
        if headings:
            sections = []
            if headings[0][0] > start:
                sections.append((start, headings[0][0], None))
            for index, (left, title) in enumerate(headings):
                right = headings[index + 1][0] if index + 1 < len(headings) else end
                sections.append((left, right, title))
    chunks = []
    for left, right, title in sections:
        for chunk_start, chunk_end in recursive_spans(text, left, right, budget):
            chunk_start, chunk_end = trim_span(text, chunk_start, chunk_end)
            if chunk_start == chunk_end:
                continue
            covered_pages = [number for number, a, b in page_spans
                             if max(a, chunk_start) < min(b, chunk_end)
                             and text[max(a, chunk_start):min(b, chunk_end)].strip()]
            if not covered_pages:
                continue
            first = pages[0]
            chunks.append(Chunk(
                chunk_id=f"{first.document_id}_{len(chunks) + 1:04d}",
                document_id=first.document_id, document_name=first.document_name,
                document_title=first.document_title, page=covered_pages[0], pages=covered_pages,
                text=text[chunk_start:chunk_end], section_title=title, start=chunk_start, end=chunk_end,
            ))
    return chunks
