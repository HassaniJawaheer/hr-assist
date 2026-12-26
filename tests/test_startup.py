import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from hr_assist import api
from hr_assist.indexing import corpus_fingerprint, save_index


@pytest.fixture
def startup(settings, page, chunk, monkeypatch):
    settings.data_dir.mkdir()
    (settings.data_dir / "fiche.pdf").touch()
    embedding_model = Mock()
    budget = SimpleNamespace(reranker_limit=512)
    monkeypatch.setattr(api, "load_embedding_model", Mock(return_value=embedding_model))
    monkeypatch.setattr(api, "load_budget", Mock(return_value=budget))
    monkeypatch.setattr(api, "load_reranker", Mock(return_value=SimpleNamespace(
        tokenizer=SimpleNamespace(model_max_length=512))))
    monkeypatch.setattr(api, "Retriever", Mock())
    monkeypatch.setattr(api, "Generator", Mock())

    def save():
        return save_index(settings, [page], [chunk], np.array([[1.0, 0.0]]),
                          corpus_fingerprint(settings.data_dir))

    def rebuild(actual_settings, **kwargs):
        assert actual_settings is settings
        assert kwargs == {"embedding_model": embedding_model, "budget": budget}
        save()

    ingestion = Mock(side_effect=rebuild)
    monkeypatch.setattr(api, "ingest", ingestion)
    return save, ingestion


@pytest.mark.parametrize("initial", ["valid", "missing", "old_version", "configuration", "corrupt", "names"])
def test_startup_rebuilds_only_when_needed(settings, startup, initial):
    save, ingestion = startup
    if initial != "missing":
        snapshot = save()
        if initial in ("old_version", "configuration", "names"):
            path = snapshot / "manifest.json"
            manifest = json.loads(path.read_text())
            if initial == "old_version":
                manifest["version"] = 1
            elif initial == "configuration":
                manifest["configuration"]["embedding_model"] = "previous-model"
            else:
                manifest["corpus"] = "previous-pdf-list"
            path.write_text(json.dumps(manifest))
        elif initial == "corrupt":
            (snapshot / "chunks.json").write_text("[]")
    api.build_assistant(settings)
    assert ingestion.call_count == (0 if initial == "valid" else 1)
    current = (settings.index_dir / "CURRENT").read_text()
    snapshots = sorted(settings.index_dir.iterdir())
    api.build_assistant(settings)
    assert ingestion.call_count == (0 if initial == "valid" else 1)
    assert (settings.index_dir / "CURRENT").read_text() == current
    assert sorted(settings.index_dir.iterdir()) == snapshots


def test_failed_rebuild_stops_startup_without_retry(settings, startup):
    save, ingestion = startup
    save()
    before = (settings.index_dir / "CURRENT").read_text()
    settings.chunk_max_tokens += 1
    ingestion.side_effect = ValueError("extraction failed")
    with pytest.raises(ValueError, match="extraction failed"):
        api.build_assistant(settings)
    ingestion.assert_called_once()
    api.Retriever.assert_not_called()
    assert (settings.index_dir / "CURRENT").read_text() == before
