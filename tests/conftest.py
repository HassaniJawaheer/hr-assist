import pytest

from hr_assist.chunking import TokenBudget
from hr_assist.config import Settings
from hr_assist.schemas import Chunk, Page


class CharacterTokenizer:
    model_max_length = 512

    def encode(self, text, text_pair=None, add_special_tokens=True):
        length = len(text) + (len(text_pair) if text_pair is not None else 0)
        special = self.num_special_tokens_to_add(text_pair is not None) if add_special_tokens else 0
        return list(range(length + special))

    def num_special_tokens_to_add(self, pair=False):
        return 4 if pair else 2

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(index, index + 1) for index in range(len(text))]}


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path / "pdfs", index_dir=tmp_path / "index",
                    chunk_max_tokens=48, chunk_overlap_tokens=4, question_max_tokens=32,
                    llm_api_key="")


@pytest.fixture
def budget(settings):
    return TokenBudget(CharacterTokenizer(), CharacterTokenizer(), settings)


@pytest.fixture
def page():
    return Page(document_id="document", document_name="fiche.pdf", document_title="Formation",
                page=1, text="La demande nécessite une validation.")


@pytest.fixture
def chunk(page):
    return Chunk(chunk_id="document_0001", document_id=page.document_id,
                 document_name=page.document_name, document_title=page.document_title,
                 page=1, pages=[1], text=page.text, start=0, end=len(page.text))
