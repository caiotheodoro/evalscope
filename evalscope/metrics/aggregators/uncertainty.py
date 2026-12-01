"""Question-level uncertainty for a mean over repeated generations."""

from math import fsum, isfinite, sqrt
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

Z_95 = 1.959963984540054
"""Two-sided 95% quantile of the standard normal distribution."""


_T_95_SMALL = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105}
"""Exact two-sided 95% Student-t quantiles where the series below is not yet accurate."""


def t_critical_95(degrees_of_freedom: int) -> float:
    """Two-sided 95% Student-t quantile, without a SciPy dependency.

    Tabulated up to 4 degrees of freedom; beyond that the Cornish-Fisher expansion of the normal
    quantile is within 0.003 of the exact value (2.5678 vs 2.5706 at 5 degrees of freedom).
    """
    if degrees_of_freedom in _T_95_SMALL:
        return _T_95_SMALL[degrees_of_freedom]
    z = Z_95
    nu = float(degrees_of_freedom)
    return (
        z
        + (z**3 + z) / (4 * nu)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * nu**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * nu**3)
    )


def wilson_interval(proportion: float, n: float) -> Tuple[float, float]:
    """Wilson 95% score interval for a proportion observed on ``n`` (possibly effective) units."""
    denominator = 1 + Z_95 * Z_95 / n
    centre = (proportion + Z_95 * Z_95 / (2 * n)) / denominator
    half_width = Z_95 * sqrt(proportion * (1 - proportion) / n + Z_95 * Z_95 / (4 * n * n)) / denominator
    # The bounds are exactly 0 and 1 at the ends; do not leave rounding residue there.
    low = 0.0 if proportion <= 0 else max(0.0, centre - half_width)
    high = 1.0 if proportion >= 1 else min(1.0, centre + half_width)
    return low, high


def clustered_mean_uncertainty(values: Sequence[float], groups: Sequence[Hashable]) -> Optional[Dict[str, Any]]:
    """Describe the sampling uncertainty of ``mean(values)`` when questions, not generations, are sampled.

    ``groups[i]`` names the question that produced ``values[i]``. Repeated generations of one
    question are correlated, so the unit of randomness is the question: the standard error is the
    cluster-robust (linearised ratio) estimate

        se^2 = G / (G - 1) * sum_g (S_g - mean * n_g)^2 / N^2

    with ``S_g`` and ``n_g`` the sum and count of question ``g``, ``G`` questions and ``N`` values.
    With one generation per question this is the ordinary sample standard error; with a balanced
    design it is the standard error of the per-question means.

    The 95% interval is a Wilson interval on the effective sample size ``mean * (1 - mean) / se^2``
    when every value is 0 or 1 (it keeps its coverage near 0 and 1, where a Wald interval collapses),
    and ``mean +/- t(G - 1) * se`` otherwise.

    Returns ``None`` when the values are not all finite numbers. ``stderr`` and, for non-binary
    values, the interval are ``None`` when there are fewer than two questions.
    """
    if not values or len(values) != len(groups):
        return None
    if any(not isinstance(value, (int, float)) or not isfinite(value) for value in values):
        return None

    sums: Dict[Hashable, float] = {}
    counts: Dict[Hashable, int] = {}
    for value, group in zip(values, groups):
        sums[group] = sums.get(group, 0.0) + value
        counts[group] = counts.get(group, 0) + 1

    total = len(values)
    question_count = len(sums)
    point = fsum(values) / total
    stderr: Optional[float] = None
    if question_count > 1:
        residual = fsum((sums[group] - point * counts[group]) ** 2 for group in sums)
        stderr = sqrt(question_count / (question_count - 1) * residual) / total

    binary = all(value in (0, 1) for value in values)
    low: Optional[float] = None
    high: Optional[float] = None
    method: Optional[str] = None
    if binary:
        effective_n = float(question_count)
        if stderr and 0 < point < 1:
            effective_n = min(float(total), point * (1 - point) / (stderr * stderr))
        low, high = wilson_interval(point, effective_n)
        method = 'wilson_effective_n'
    elif stderr is not None:
        half_width = t_critical_95(question_count - 1) * stderr
        low, high = point - half_width, point + half_width
        method = 'cluster_t'

    return {
        'num_questions': question_count,
        'num_generations': total,
        'stderr': stderr,
        'ci95_low': low,
        'ci95_high': high,
        'ci95_method': method,
        'uncertainty_unit': 'question',
    }


def question_keys(group_ids: List[Any], sample_ids: List[Any]) -> List[Hashable]:
    """Pick the clustering key per value: ``group_id``, else ``sample_id``, else the row itself."""
    keys: List[Hashable] = []
    for position, (group_id, sample_id) in enumerate(zip(group_ids, sample_ids)):
        if group_id is not None:
            keys.append(('group', group_id))
        elif sample_id is not None:
            keys.append(('sample', sample_id))
        else:
            keys.append(('row', position))
    return keys
