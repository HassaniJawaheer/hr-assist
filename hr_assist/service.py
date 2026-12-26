from hr_assist.generation import Generator
from hr_assist.retrieval import Retriever
from hr_assist.schemas import AskResponse, Chunk, GeneratedAnswer, ServiceError, Source


def resolve_sources(result: GeneratedAnswer, evidence: dict[str, Chunk]) -> list[Source]:
    sources = {}
    for identifier in result.evidence_ids:
        if identifier not in evidence:
            raise ServiceError("La réponse du modèle contient une source invalide.", 502)
        chunk = evidence[identifier]
        for page in chunk.pages:
            key = (chunk.document_id, page)
            sources[key] = Source(document=chunk.document_title, document_name=chunk.document_name, page=page)
    return list(sources.values())


class Assistant:
    def __init__(self, retriever: Retriever, generator: Generator):
        self.retriever = retriever
        self.generator = generator

    def ask(self, question: str) -> AskResponse:
        try:
            self.retriever.budget.validate_question(question)
        except ValueError as exc:
            raise ServiceError(str(exc), 422) from exc
        result = self.retriever.search(question)
        if not result.selected:
            return AskResponse(
                status="insufficient_information",
                answer="Aucun passage suffisamment pertinent n'a été retrouvé pour répondre à cette question.",
                sources=[],
            )
        evidence = {f"EVIDENCE_{number:02d}": self.retriever.chunks[hit.chunk_id]
                    for number, hit in enumerate(result.selected, start=1)}
        generated = self.generator.generate(question, evidence)
        return AskResponse(status=generated.status, answer=generated.answer,
                           sources=resolve_sources(generated, evidence))
