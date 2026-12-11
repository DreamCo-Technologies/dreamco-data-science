"""Deterministic descriptive statistics and dataset split integrity checks."""
from __future__ import annotations
import math
from typing import Iterable

MAX_OBSERVATIONS = 1_000_000


def validate_numeric(values: Iterable[float]) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise ValueError("numeric observations must be an iterable of numbers")
    data = list(values)
    if not data:
        raise ValueError("dataset must not be empty")
    if len(data) > MAX_OBSERVATIONS:
        raise ValueError("dataset exceeds the observation limit")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in data):
        raise ValueError("observations must be numeric and must not be booleans")
    result = [float(value) for value in data]
    if any(not math.isfinite(value) for value in result):
        raise ValueError("observations must be finite")
    return result


def quantile(values: Iterable[float], q: float) -> float:
    data = sorted(validate_numeric(values))
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(float(q)) or not 0.0 <= q <= 1.0:
        raise ValueError("q must be a finite number between 0 and 1")
    position = (len(data) - 1) * float(q)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[lower]
    fraction = position - lower
    return data[lower] + (data[upper] - data[lower]) * fraction


def summarize(values: Iterable[float]) -> dict[str, float | int]:
    data = validate_numeric(values)
    ordered = sorted(data)
    average = math.fsum(data) / len(data)
    variance = math.fsum((value - average) ** 2 for value in data) / len(data)
    return {
        "count": len(data),
        "mean": average,
        "median": quantile(ordered, 0.5),
        "min": ordered[0],
        "max": ordered[-1],
        "variance_population": variance,
        "stddev_population": math.sqrt(variance),
        "q1": quantile(ordered, 0.25),
        "q3": quantile(ordered, 0.75),
    }


def pearson_correlation(left: Iterable[float], right: Iterable[float]) -> float:
    x = validate_numeric(left)
    y = validate_numeric(right)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("correlation requires equal-length inputs with at least two observations")
    mean_x = math.fsum(x) / len(x)
    mean_y = math.fsum(y) / len(y)
    centered_x = [value - mean_x for value in x]
    centered_y = [value - mean_y for value in y]
    sum_x2 = math.fsum(value * value for value in centered_x)
    sum_y2 = math.fsum(value * value for value in centered_y)
    if sum_x2 == 0.0 or sum_y2 == 0.0:
        raise ValueError("correlation is undefined for a constant input")
    covariance = math.fsum(a * b for a, b in zip(centered_x, centered_y))
    result = covariance / math.sqrt(sum_x2 * sum_y2)
    if not math.isfinite(result):
        raise ValueError("correlation result is not finite")
    return max(-1.0, min(1.0, result))


def validate_split_integrity(train_ids: Iterable[str], validation_ids: Iterable[str], test_ids: Iterable[str]) -> dict[str, int]:
    splits = {"train": list(train_ids), "validation": list(validation_ids), "test": list(test_ids)}
    seen: set[str] = set()
    counts: dict[str, int] = {}
    for name, identifiers in splits.items():
        if any(not isinstance(value, str) or not value.strip() for value in identifiers):
            raise ValueError(f"{name} identifiers must be non-empty strings")
        if len(identifiers) != len(set(identifiers)):
            raise ValueError(f"duplicate identifiers within {name} split")
        overlap = seen.intersection(identifiers)
        if overlap:
            raise ValueError(f"dataset leakage across splits: {name}")
        seen.update(identifiers)
        counts[name] = len(identifiers)
    if not counts["train"] or not counts["validation"] or not counts["test"]:
        raise ValueError("train, validation, and test splits must all be non-empty")
    return counts
