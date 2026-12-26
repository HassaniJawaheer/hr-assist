import json
from unittest.mock import Mock

from evaluation import __main__ as cli
from hr_assist.schemas import RetrievalResult, SearchHit


def datasets(tmp_path):
    paths = []
    for split in ("calibration", "evaluation"):
        path = tmp_path / f"{split}.json"
        path.write_text(json.dumps([{
            "question_id": split, "question": f"Question {split} ?", "answerable": True,
            "gold_spans": [{"document_name": "rules.pdf", "page": 1, "text": "AAA"}],
        }]))
        paths.append(path)
    return paths


def arguments(paths, output, split="evaluation"):
    return ["--calibration-dataset", str(paths[0]), "--evaluation-dataset", str(paths[1]),
            "--split", split, "--output", str(output)]


def test_cli_evaluates_only_requested_split_with_synthetic_retriever(tmp_path, evaluation_index, settings, monkeypatch):
    paths = datasets(tmp_path)
    retriever = Mock(index=evaluation_index)
    hit = SearchHit(chunk_id="full", rank=1, score=1.0)
    retriever.search.return_value = RetrievalResult(bm25=[hit], dense=[hit], fused=[hit], reranked=[hit], selected=[hit])
    monkeypatch.setattr(cli, "Settings", lambda: settings)
    monkeypatch.setattr(cli, "build_retriever", Mock(return_value=retriever))
    monkeypatch.setattr(cli, "runtime_metadata", lambda *args: {})
    output = tmp_path / "report.json"
    assert cli.main(arguments(paths, output, "calibration")) == 0
    retriever.search.assert_called_once_with("Question calibration ?")
    saved = json.loads(output.read_text())
    assert saved["split"] == "calibration"
    assert "evaluation_dataset_sha256" in saved["metadata"]
    assert saved["aggregate"]["stages"]["dense"]["mrr"]["value"] == 1.0


def test_cli_refuses_split_overlap_before_loading_models(tmp_path, monkeypatch):
    paths = datasets(tmp_path)
    paths[1].write_bytes(paths[0].read_bytes())
    builder = Mock()
    monkeypatch.setattr(cli, "build_retriever", builder)
    assert cli.main(arguments(paths, tmp_path / "report.json")) == 1
    builder.assert_not_called()


def test_cli_saves_invalid_annotations_and_returns_nonzero(tmp_path, evaluation_index, settings, monkeypatch):
    paths = datasets(tmp_path)
    invalid = json.loads(paths[1].read_text())
    invalid[0]["gold_spans"][0]["text"] = "absent"
    paths[1].write_text(json.dumps(invalid))
    retriever = Mock(index=evaluation_index)
    monkeypatch.setattr(cli, "Settings", lambda: settings)
    monkeypatch.setattr(cli, "build_retriever", Mock(return_value=retriever))
    monkeypatch.setattr(cli, "runtime_metadata", lambda *args: {})
    output = tmp_path / "report.json"
    assert cli.main(arguments(paths, output)) == 2
    retriever.search.assert_not_called()
    assert json.loads(output.read_text())["aggregate"]["invalid_annotations"] == 1


def test_cli_does_not_overwrite_existing_output(tmp_path, monkeypatch):
    paths = datasets(tmp_path)
    output = tmp_path / "report.json"
    output.write_text("existing")
    builder = Mock()
    monkeypatch.setattr(cli, "build_retriever", builder)
    assert cli.main(arguments(paths, output)) == 1
    assert output.read_text() == "existing"
    builder.assert_not_called()
