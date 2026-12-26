import hashlib
import json
from dataclasses import replace

from evaluation.calibrate import main
from evaluation.report import read_report, write_report


def test_report_round_trip(calibration_factory, tmp_path):
    report = calibration_factory()
    path = tmp_path / "source.json"
    write_report(report, path)
    assert read_report(path) == report


def test_cli_is_reproducible_and_preserves_input(calibration_factory, tmp_path, capsys):
    source = tmp_path / "source.json"
    write_report(calibration_factory(), source)
    before = source.read_bytes()
    outputs = [tmp_path / "one.json", tmp_path / "two.json"]
    for path in outputs:
        assert main(["--report", str(source), "--output", str(path), "--top-k", "2", "3"]) == 0
    assert outputs[0].read_bytes() == outputs[1].read_bytes()
    assert source.read_bytes() == before
    saved = json.loads(outputs[0].read_text())
    assert saved["source_report_sha256"] == hashlib.sha256(before).hexdigest()
    assert saved["recommendation"]["threshold"] == 0.5
    assert len(saved["recommended_questions"]) == 2
    assert "RERANK_THRESHOLD=0.5" in capsys.readouterr().out
    assert main(["--report", str(source), "--output", str(outputs[0])]) == 1
    assert outputs[0].read_bytes() == outputs[1].read_bytes()


def test_cli_rejects_final_evaluation(calibration_factory, tmp_path):
    source, output = tmp_path / "source.json", tmp_path / "result.json"
    write_report(replace(calibration_factory(), split="evaluation"), source)
    assert main(["--report", str(source), "--output", str(output)]) == 1
    assert not output.exists()


def test_cli_reports_excluded_rows(calibration_factory, tmp_path):
    source, output = tmp_path / "source.json", tmp_path / "result.json"
    report = calibration_factory()
    invalid = replace(report.questions[0], question_id="BAD", status="invalid_annotation", stages={})
    write_report(replace(report, questions=report.questions + (invalid,)), source)
    assert main(["--report", str(source), "--output", str(output)]) == 2
    assert json.loads(output.read_text())["recommendation"]["metrics"]["invalid_annotations"] == 1


def test_cli_without_both_classes_does_not_invent_recommendation(calibration_factory, tmp_path, capsys):
    source, output = tmp_path / "source.json", tmp_path / "result.json"
    report = calibration_factory()
    write_report(replace(report, questions=report.questions[:1]), source)
    assert main(["--report", str(source), "--output", str(output), "--thresholds", "-1", "0"]) == 0
    assert json.loads(output.read_text())["recommendation"] is None
    assert "Pas de recommandation" in capsys.readouterr().out


def test_cli_rejects_malformed_report(tmp_path):
    source, output = tmp_path / "source.json", tmp_path / "result.json"
    source.write_text('{"split": "calibration"}')
    assert main(["--report", str(source), "--output", str(output)]) == 1
    assert not output.exists()
