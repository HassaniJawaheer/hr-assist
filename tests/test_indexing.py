import numpy as np
import pytest

from hr_assist.indexing import corpus_fingerprint, load_index, save_index


def test_index_roundtrip_and_corruption_detection(settings, page, chunk):
    settings.data_dir.mkdir()
    (settings.data_dir / "fiche.pdf").write_bytes(b"fixture for fingerprint only")
    fingerprint = corpus_fingerprint(settings.data_dir)
    snapshot = save_index(settings, [page], [chunk], np.array([[1.0, 0.0]]), fingerprint)
    result = load_index(settings)
    assert result.chunks == [chunk]
    assert result.pages == [page]
    assert result.embeddings.shape == (1, 2)
    (snapshot / "chunks.json").write_text("[]")
    with pytest.raises(ValueError, match="Index absent ou incohérent"):
        load_index(settings)


def test_index_rejects_configuration_or_corpus_changes(settings, page, chunk):
    settings.data_dir.mkdir()
    source = settings.data_dir / "fiche.pdf"
    source.write_bytes(b"original")
    save_index(settings, [page], [chunk], np.array([[1.0, 0.0]]), corpus_fingerprint(settings.data_dir))
    changed = settings.model_copy(update={"embedding_model": "another-model"})
    with pytest.raises(ValueError):
        load_index(changed)
    source.rename(settings.data_dir / "renamed.pdf")
    with pytest.raises(ValueError):
        load_index(settings)


def test_non_normalized_embeddings_are_rejected(settings, page, chunk):
    with pytest.raises(ValueError, match="normalisés"):
        save_index(settings, [page], [chunk], np.array([[2.0, 0.0]]), "unused")


def test_content_changes_and_non_pdf_entries_do_not_invalidate_index(settings, page, chunk):
    settings.data_dir.mkdir()
    source = settings.data_dir / "fiche.pdf"
    source.write_bytes(b"original")
    fingerprint = corpus_fingerprint(settings.data_dir)
    save_index(settings, [page], [chunk], np.array([[1.0, 0.0]]), fingerprint)
    source.write_bytes(b"modified")
    (settings.data_dir / "notes.docx").write_bytes(b"ignored")
    (settings.data_dir / "directory.pdf").mkdir()
    assert corpus_fingerprint(settings.data_dir) == fingerprint
    assert load_index(settings).chunks == [chunk]


@pytest.mark.parametrize("change", ["add", "remove", "rename"])
def test_pdf_names_change_fingerprint(settings, change):
    settings.data_dir.mkdir()
    first = settings.data_dir / "first.pdf"
    first.touch()
    (settings.data_dir / "second.PDF").touch()
    before = corpus_fingerprint(settings.data_dir)
    if change == "add":
        (settings.data_dir / "third.pdf").touch()
    elif change == "remove":
        first.unlink()
    else:
        first.rename(settings.data_dir / "renamed.pdf")
    assert corpus_fingerprint(settings.data_dir) != before


def test_fingerprint_ignores_creation_order_and_content(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for name in ("a.pdf", "b.pdf"):
        (first / name).write_bytes(b"first content")
    for name in ("b.pdf", "a.pdf"):
        (second / name).write_bytes(b"different content")
    assert corpus_fingerprint(first) == corpus_fingerprint(second)


def test_failed_snapshot_keeps_current_index(settings, page, chunk, monkeypatch):
    settings.data_dir.mkdir()
    (settings.data_dir / "fiche.pdf").touch()
    fingerprint = corpus_fingerprint(settings.data_dir)
    embeddings = np.array([[1.0, 0.0]])
    save_index(settings, [page], [chunk], embeddings, fingerprint)
    before = (settings.index_dir / "CURRENT").read_text()

    def fail(*args, **kwargs):
        raise OSError("write failed")

    monkeypatch.setattr("hr_assist.indexing.np.save", fail)
    with pytest.raises(OSError):
        save_index(settings, [page], [chunk], embeddings, fingerprint)
    assert (settings.index_dir / "CURRENT").read_text() == before
    assert load_index(settings).chunks == [chunk]
