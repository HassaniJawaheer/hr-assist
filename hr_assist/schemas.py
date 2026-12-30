from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Page(BaseModel):
    document_id: str
    document_name: str
    document_title: str
    page: int = Field(ge=1)
    text: str
    headings: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    document_title: str
    page: int = Field(ge=1)
    pages: list[int] = Field(min_length=1)
    text: str = Field(min_length=1)
    section_title: str | None = None
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_provenance(self):
        if self.pages != sorted(set(self.pages)) or self.page != self.pages[0]:
            raise ValueError("Pages incohérentes.")
        if self.end <= self.start or self.end - self.start != len(self.text):
            raise ValueError("Offsets incohérents.")
        return self


class SearchHit(BaseModel):
    chunk_id: str
    rank: int = Field(ge=1)
    score: float = Field(allow_inf_nan=False)


class RetrievalResult(BaseModel):
    bm25: list[SearchHit]
    dense: list[SearchHit]
    fused: list[SearchHit]
    reranked: list[SearchHit]
    selected: list[SearchHit]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("La question ne doit pas être vide.")
        return value


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["answered", "insufficient_information"]
    answer: str = Field(min_length=1, max_length=12000)
    evidence_ids: list[str]

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, value: str) -> str:
        if not value.strip() or "<think" in value.lower() or "</think" in value.lower():
            raise ValueError("Réponse vide ou contenant une trace de raisonnement.")
        return value.strip()

    @model_validator(mode="after")
    def validate_status(self):
        if (self.status == "answered") != bool(self.evidence_ids):
            raise ValueError("Statut incompatible avec les sources.")
        return self


class Source(BaseModel):
    document: str
    document_name: str
    page: int


class AskResponse(BaseModel):
    status: Literal["answered", "insufficient_information"]
    answer: str
    sources: list[Source]


class QuestionTooLongError(ValueError):
    pass


class ServiceError(Exception):
    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
