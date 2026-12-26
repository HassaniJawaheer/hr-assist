import math
from dataclasses import asdict, replace

import pytest

from evaluation.thresholds import calibrate, candidate_thresholds


def test_candidates_cover_every_distinct_selection():
    assert candidate_thresholds([0.5, -0.565, 0.5]) == (-0.565, 0.5, math.nextafter(0.5, math.inf))


@pytest.mark.parametrize("scores", [[], [math.nan], [math.inf], [-math.inf]])
def test_invalid_scores_are_rejected(scores):
    with pytest.raises(ValueError):
        candidate_thresholds(scores)


def test_replays_reranked_not_previously_filtered_results(calibration_factory):
    report = calibration_factory()
    before = asdict(report)
    result = calibrate(report)
    best = result.recommendation
    assert best.threshold == 0.5
    assert best.top_k == 3
    assert best.balanced_success == 1.0
    assert best.metrics.stages["selected"].mrr.value == 1.0
    assert best.metrics.correct_local_abstention_rate.value == 1.0
    assert [hit.chunk_id for hit in result.recommended_questions[0].stages["selected"].hits] == ["full"]
    assert not result.recommended_questions[0].local_abstention
    assert result.recommended_questions[1].local_abstention
    assert asdict(report) == before
    assert len(result.trials) == 3


def test_negative_score_is_kept_at_exact_threshold(calibration_factory):
    result = calibrate(calibration_factory([("full", -0.565)], [("noise", -0.8)]))
    assert result.recommendation.threshold == -0.565
    assert result.recommendation.balanced_success == 1.0
    assert result.trials[-1].metrics.incorrect_local_abstention_rate.value == 1.0


def test_union_coverage_needs_two_chunks(calibration_factory):
    result = calibrate(calibration_factory([("left", 0.8), ("right", 0.6)]), top_ks=(1, 2))
    best = result.recommendation
    assert (best.top_k, best.threshold, best.balanced_success) == (2, 0.6, 1.0)
    assert best.metrics.stages["selected"].mrr.value == 0.0
    assert all(trial.metrics.stages["selected"].coverage_all.complete_coverage == 0.0
               for trial in result.trials if trial.top_k == 1)


def test_multiple_requirements_and_alternatives(calibration_factory):
    def span(text):
        return {"document_name": "rules.pdf", "page": 1, "text": text}

    gold = [{"alternatives": [span("AAA"), span("BBB")]}, span("CCC")]
    result = calibrate(calibration_factory([("alternative", 0.8), ("second", 0.6)], gold_spans=gold),
                       top_ks=(1, 2))
    assert result.recommendation.top_k == 2
    assert result.recommendation.balanced_success == 1.0
    partial = next(trial for trial in result.trials if trial.top_k == 1 and trial.threshold == 0.6)
    assert partial.metrics.stages["selected"].coverage_all.gold_span_recall == 0.5
    assert partial.metrics.stages["selected"].coverage_all.complete_coverage == 0.0


def test_threshold_cannot_repair_ordering_but_larger_top_k_can(calibration_factory):
    report = calibration_factory([("noise", 4.0), ("second", 3.0), ("alternative", 2.0), ("full", 1.0)])
    result = calibrate(report, top_ks=(3, 4))
    assert result.recommendation.top_k == 4
    assert result.recommendation.threshold == 1.0
    assert result.recommendation.balanced_success == 1.0
    assert max(trial.balanced_success for trial in result.trials if trial.top_k == 3) == 1 / 3


def test_tie_breaks_by_fewer_passages_then_smaller_top_k_then_higher_threshold(calibration_factory):
    report = calibration_factory([("full", 0.5), ("noise", 0.4)])
    result = calibrate(report, top_ks=(3, 2, 3), thresholds=(0.2, 0.3, 0.5, 0.5))
    assert len(result.trials) == 6
    assert (result.recommendation.threshold, result.recommendation.top_k) == (0.5, 2)
    assert result.recommendation.mean_selected_passages == 0.5
    tied = calibrate(report, top_ks=(1,), thresholds=(0.2, 0.3))
    assert tied.recommendation.threshold == 0.3


def test_invalid_annotations_and_errors_are_excluded_and_preserved(calibration_factory):
    report = calibration_factory()
    invalid = replace(report.questions[0], question_id="BAD", status="invalid_annotation", stages={})
    error = replace(invalid, question_id="ERROR", status="retrieval_error")
    report = replace(report, questions=report.questions + (invalid, error))
    result = calibrate(report)
    totals = result.recommendation.metrics
    assert (totals.total, totals.invalid_annotations, totals.retrieval_errors) == (4, 1, 1)
    assert (totals.valid_answerable, totals.valid_unanswerable) == (1, 1)
    assert result.recommendation.balanced_success == 1.0
    assert result.recommended_questions[-2:] == (invalid, error)


@pytest.mark.parametrize("keep", [0, 1])
def test_missing_class_prevents_recommendation(calibration_factory, keep):
    report = calibration_factory()
    result = calibrate(replace(report, questions=(report.questions[keep],)))
    assert result.recommendation is None
    assert result.recommended_questions == ()
    assert all(trial.balanced_success is None for trial in result.trials)


def test_empty_rankings_are_scored_and_all_empty_need_explicit_threshold(calibration_factory):
    result = calibrate(calibration_factory(answer_hits=[]))
    assert result.recommendation.balanced_success == 1 / 3
    assert result.recommendation.metrics.incorrect_local_abstention_rate.value == 1.0
    empty = calibration_factory(answer_hits=[], unanswerable_hits=[])
    with pytest.raises(ValueError, match="score fini"):
        calibrate(empty)
    assert calibrate(empty, thresholds=(0.0,)).recommendation.balanced_success == 1 / 3


def test_final_evaluation_cannot_be_used_for_calibration(calibration_factory):
    with pytest.raises(ValueError, match="jamais le jeu"):
        calibrate(replace(calibration_factory(), split="evaluation"))


@pytest.mark.parametrize("kwargs", [{"top_ks": ()}, {"top_ks": (0,)}, {"top_ks": (True,)},
                                   {"thresholds": ()}, {"thresholds": (math.nan,)}])
def test_invalid_parameters(calibration_factory, kwargs):
    with pytest.raises(ValueError):
        calibrate(calibration_factory(), **kwargs)


def test_top_k_is_limited_to_recorded_candidates(calibration_factory):
    result = calibrate(calibration_factory(), top_ks=(10,))
    assert result.recommendation.top_k == 10
    assert result.recommendation.effective_top_k == 6


@pytest.mark.parametrize("answer_count", [1, 3])
def test_coverage_has_twice_the_weight_of_abstention(calibration_factory, answer_count):
    report = calibration_factory([("full", 0.5)], [("noise", 0.8)])
    answers = tuple(replace(report.questions[0], question_id=f"A{index}")
                    for index in range(answer_count))
    report = replace(report, questions=answers + (report.questions[1],))
    result = calibrate(report, thresholds=(0.5, 0.9))
    covered, abstained = result.trials
    assert covered.metrics.stages["selected"].coverage_all.complete_coverage == 1.0
    assert covered.metrics.correct_local_abstention_rate.value == 0.0
    assert covered.balanced_success == pytest.approx(2 / 3)
    assert abstained.metrics.stages["selected"].coverage_all.complete_coverage == 0.0
    assert abstained.metrics.correct_local_abstention_rate.value == 1.0
    assert abstained.balanced_success == pytest.approx(1 / 3)
    assert result.recommendation.threshold == 0.5
