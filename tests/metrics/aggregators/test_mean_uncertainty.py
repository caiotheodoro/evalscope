"""``Mean`` reports generations in ``num``; the sampled unit is the question.

A reader who builds an interval from ``num`` under ``repeats > 1`` treats correlated generations
as independent draws and gets an interval that is too narrow. These tests pin the
question-clustered standard error and interval that ``Mean`` writes into ``AggScore.metadata``.
"""
import json
import random
from math import sqrt
from statistics import mean, stdev
from typing import Any, List, Optional, Sequence

import pytest

from evalscope.api.metric import SampleScore, Score
from evalscope.metrics.aggregators import ClippedMean, Mean
from evalscope.metrics.aggregators.uncertainty import (
    Z_95,
    clustered_mean_uncertainty,
    t_critical_95,
    wilson_interval,
)


def make_scores(per_question: Sequence[Sequence[float]], metric: str = 'accuracy') -> List[SampleScore]:
    scores = []
    for group_id, values in enumerate(per_question):
        for generation_index, value in enumerate(values):
            scores.append(
                SampleScore(
                    score=Score(value={metric: value}),
                    sample_id=len(scores),
                    group_id=group_id,
                    generation_index=generation_index,
                )
            )
    return scores


def only(scores: List[SampleScore]) -> Any:
    (aggregate,) = Mean()(scores)
    return aggregate


def test_num_still_counts_generations_and_metadata_counts_questions() -> None:
    aggregate = only(make_scores([[1, 1, 0], [0, 0, 0], [1, 1, 1], [1, 0, 1]]))

    assert aggregate.num == 12
    assert aggregate.num_correct == 7
    assert aggregate.score == pytest.approx(7 / 12)
    assert aggregate.metadata['num_questions'] == 4
    assert aggregate.metadata['num_generations'] == 12
    assert aggregate.metadata['uncertainty_unit'] == 'question'


def test_balanced_design_matches_the_standard_error_of_question_means() -> None:
    """Planted two-level data: the closed form is sd(question means) / sqrt(questions)."""
    per_question = [[0.2, 0.4, 0.6], [0.9, 0.7, 0.8], [0.1, 0.1, 0.4], [0.5, 0.5, 0.5], [1.0, 0.6, 0.8]]
    question_means = [mean(values) for values in per_question]

    aggregate = only(make_scores(per_question))

    assert aggregate.score == pytest.approx(mean(question_means))
    assert aggregate.metadata['stderr'] == pytest.approx(stdev(question_means) / sqrt(len(per_question)))
    assert aggregate.metadata['ci95_method'] == 'cluster_t'
    half_width = t_critical_95(len(per_question) - 1) * aggregate.metadata['stderr']
    assert aggregate.metadata['ci95_low'] == pytest.approx(aggregate.score - half_width)
    assert aggregate.metadata['ci95_high'] == pytest.approx(aggregate.score + half_width)


def test_single_generation_matches_the_plain_sample_standard_error() -> None:
    values = [0.0, 1.0, 1.0, 0.5, 0.25, 0.75, 1.0]

    aggregate = only(make_scores([[value] for value in values]))

    assert aggregate.metadata['stderr'] == pytest.approx(stdev(values) / sqrt(len(values)))


@pytest.mark.parametrize('repeats', [2, 5, 10])
def test_identical_repeats_add_no_information(repeats: int) -> None:
    """Negative control: copying every generation must not narrow the interval.

    Treating generations as independent shrinks the standard error by sqrt(repeats) here.
    """
    outcomes = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    single = only(make_scores([[outcome] for outcome in outcomes])).metadata
    repeated = only(make_scores([[outcome] * repeats for outcome in outcomes])).metadata

    assert repeated['stderr'] == pytest.approx(single['stderr'])
    assert repeated['ci95_low'] == pytest.approx(single['ci95_low'])
    assert repeated['ci95_high'] == pytest.approx(single['ci95_high'])
    proportion = sum(outcomes) / len(outcomes)
    naive = sqrt(proportion * (1 - proportion) / (len(outcomes) * repeats))
    assert naive < 0.8 * repeated['stderr']


def test_unbalanced_groups_use_the_ratio_estimator() -> None:
    """An excluded generation leaves groups of unequal size; the error is centred on the reported score."""
    per_question = [[1, 1, 1], [0, 0], [1, 0, 1], [0]]
    sums = [sum(values) for values in per_question]
    counts = [len(values) for values in per_question]
    total = sum(counts)
    point = sum(sums) / total
    expected = sqrt(4 / 3 * sum((s - point * n) ** 2 for s, n in zip(sums, counts))) / total

    aggregate = only(make_scores(per_question))

    assert aggregate.score == pytest.approx(point)
    assert aggregate.metadata['stderr'] == pytest.approx(expected)


def test_all_correct_binary_run_keeps_a_non_degenerate_interval() -> None:
    """A Wald interval would be [1, 1] here; twelve correct answers do not prove a perfect model."""
    aggregate = only(make_scores([[1]] * 12))

    assert aggregate.metadata['stderr'] == 0.0
    assert aggregate.metadata['ci95_method'] == 'wilson_effective_n'
    assert aggregate.metadata['ci95_high'] == 1.0
    assert aggregate.metadata['ci95_low'] == pytest.approx(12 / (12 + Z_95**2))


def test_single_question_has_no_standard_error() -> None:
    binary = only(make_scores([[1, 0, 1]])).metadata
    continuous = only(make_scores([[0.2, 0.4]])).metadata

    assert binary['stderr'] is None
    assert binary['ci95_low'] == pytest.approx(wilson_interval(2 / 3, 1)[0])
    assert continuous['stderr'] is None
    assert continuous['ci95_low'] is None and continuous['ci95_high'] is None and continuous['ci95_method'] is None


def test_missing_group_id_falls_back_to_sample_id() -> None:
    scores = [SampleScore(score=Score(value={'accuracy': value}), sample_id=f's{i}') for i, value in enumerate([1, 0, 1])]

    assert only(scores).metadata['num_questions'] == 3


def test_metrics_missing_on_some_samples_are_counted_separately() -> None:
    scores = make_scores([[1, 1], [0, 1], [1, 0]])
    scores[0].score.value['extra'] = 0.5

    by_name = {aggregate.metric_name: aggregate for aggregate in Mean()(scores)}

    assert by_name['accuracy'].metadata['num_questions'] == 3
    assert by_name['extra'].metadata['num_questions'] == 1
    assert by_name['extra'].metadata['stderr'] is None


def test_non_finite_values_report_no_uncertainty() -> None:
    assert clustered_mean_uncertainty([1.0, float('nan')], ['a', 'b']) is None
    assert only(make_scores([[1.0], [float('inf')]])).metadata is None


def test_clipped_mean_reports_no_uncertainty_for_a_different_estimand() -> None:
    (aggregate,) = ClippedMean()(make_scores([[1.5], [0.2], [0.9]]))

    assert aggregate.metadata is None


@pytest.mark.parametrize('degrees_of_freedom, reference', [(1, 12.706), (2, 4.303), (3, 3.182), (4, 2.776), (5, 2.571), (10, 2.228), (30, 2.042), (120, 1.980)])
def test_t_quantile_matches_the_table(degrees_of_freedom: int, reference: float) -> None:
    assert t_critical_95(degrees_of_freedom) == pytest.approx(reference, abs=0.005)


def _coverage(questions: int, repeats: int, trials: int, seed: int) -> tuple:
    """Share of trials whose 95% interval holds the true mean: (clustered, generations-as-n)."""
    rng = random.Random(seed)
    alpha, beta = 0.3, 0.15  # questions are mostly always-right or always-wrong
    truth = alpha / (alpha + beta)
    clustered_hits = naive_hits = 0
    for _ in range(trials):
        values: List[int] = []
        groups: List[int] = []
        for question in range(questions):
            probability = rng.betavariate(alpha, beta)
            for _ in range(repeats):
                values.append(1 if rng.random() < probability else 0)
                groups.append(question)
        described = clustered_mean_uncertainty(values, groups)
        clustered_hits += described['ci95_low'] <= truth <= described['ci95_high']
        low, high = wilson_interval(sum(values) / len(values), len(values))
        naive_hits += low <= truth <= high
    return clustered_hits / trials, naive_hits / trials


def test_interval_covers_the_truth_where_generations_as_n_does_not() -> None:
    """Seeded simulation, 100 questions x 5 generations, 400 trials.

    Nominal coverage is 0.95; the binomial 99.9% band for 400 trials is about +/- 0.036.
    """
    clustered, naive = _coverage(questions=100, repeats=5, trials=400, seed=20261201)

    assert 0.91 <= clustered <= 0.99
    assert naive < 0.80


def test_repeats_run_reports_questions_in_the_subset_metadata(tmp_path: Any) -> None:
    """End to end: ``repeats=3`` on 12 questions keeps ``num=36`` and reports 12 questions."""
    from evalscope import TaskConfig, run_task

    data = tmp_path / 'data'
    data.mkdir()
    rows = [
        {'id': str(i), 'question': f'Question {i}?', 'A': 'w', 'B': 'x', 'C': 'y', 'D': 'z', 'answer': 'ABCD'[i % 4]}
        for i in range(12)
    ]
    (data / 'example_val.jsonl').write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    (data / 'example_dev.jsonl').write_text(json.dumps(rows[0]) + '\n')
    work_dir = tmp_path / 'run'
    run_task(
        TaskConfig(
            model='mock',
            eval_type='mock_llm',
            datasets=['general_mcq'],
            dataset_args={'general_mcq': {'local_path': str(data), 'subset_list': ['example']}},
            work_dir=str(work_dir),
            no_timestamp=True,
            repeats=3,
        )
    )
    report = json.loads((work_dir / 'reports' / 'mock' / 'general_mcq.json').read_text())
    subset = report['metrics'][0]['categories'][0]['subsets'][0]

    assert subset['num'] == 36
    assert subset['metadata']['num_questions'] == 12
    assert subset['metadata']['num_generations'] == 36
    assert subset['metadata']['ci95_low'] == 0.0
    assert 0.0 < subset['metadata']['ci95_high'] < 0.3
