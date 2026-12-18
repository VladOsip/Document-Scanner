"""Choosing a quality threshold from eye-labeled good/bad photos (design doc, section 8.3)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Cutoff:
    threshold: float
    accuracy: float
    n_good: int
    n_bad: int


def separating_threshold(
    values: Sequence[float], is_good: Sequence[bool], *, higher_is_better: bool
) -> Cutoff:
    """The cutoff that best separates good from bad photos on one metric.

    Candidates are midpoints between consecutive distinct values; the one with the
    highest accuracy wins (ties: the most conservative, i.e. strictest, cutoff).
    For blur (higher is better) a photo is predicted good if value >= threshold;
    for glare (lower is better) if value <= threshold.
    """
    if len(values) != len(is_good):
        raise ValueError("values and labels must have the same length")
    n_good = sum(bool(g) for g in is_good)
    n_bad = len(is_good) - n_good
    if n_good == 0 or n_bad == 0:
        raise ValueError("need at least one good and one bad example to calibrate")

    distinct = sorted(set(values))
    candidates = [(lo + hi) / 2 for lo, hi in itertools.pairwise(distinct)]
    candidates = candidates or distinct

    def accuracy(threshold: float) -> float:
        correct = 0
        for value, good in zip(values, is_good, strict=True):
            predicted = value >= threshold if higher_is_better else value <= threshold
            correct += predicted == bool(good)
        return correct / len(values)

    strictest_first = sorted(candidates, reverse=higher_is_better)
    best = max(strictest_first, key=accuracy)
    return Cutoff(best, accuracy(best), n_good, n_bad)
