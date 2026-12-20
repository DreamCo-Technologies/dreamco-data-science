"""Deterministic descriptive statistics and dataset split integrity checks."""
from __future__ import annotations
import math
from typing import Any, Iterable

MAX_OBSERVATIONS = 1_000_000
MAX_OUTLIER_INDICES = 1_000


def validate_numeric(values: Iterable[float]) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise ValueError("numeric observations must be an iterable of numbers")
    data: list[float] = []
    for value in values:
        if len(data) >= MAX_OBSERVATIONS:
            raise ValueError("dataset exceeds the observation limit")
        data.append(value)
    if not data:
        raise ValueError("dataset must not be empty")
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


def validate_split_integrity(
    train_ids: Iterable[str],
    validation_ids: Iterable[str],
    test_ids: Iterable[str],
) -> dict[str, int]:
    sources = {"train": train_ids, "validation": validation_ids, "test": test_ids}
    seen: set[str] = set()
    counts: dict[str, int] = {}
    total_bytes = 0
    total_count = 0
    for name, identifiers in sources.items():
        if isinstance(identifiers, (str, bytes)):
            raise ValueError(f"{name} identifiers must be an iterable of strings")
        local: set[str] = set()
        count = 0
        for value in identifiers:
            if total_count >= MAX_OBSERVATIONS:
                raise ValueError("split identifiers exceed the observation limit")
            if not isinstance(value, str) or not value.strip() or len(value) > 8_192:
                raise ValueError(f"{name} identifiers must be non-empty strings of at most 8192 characters")
            total_bytes += len(value.encode("utf-8"))
            if total_bytes > 8 * 1024 * 1024:
                raise ValueError("split identifiers exceed the aggregate size limit")
            if value in local:
                raise ValueError(f"duplicate identifiers within {name} split")
            if value in seen:
                raise ValueError(f"dataset leakage across splits: {name}")
            local.add(value)
            seen.add(value)
            count += 1
            total_count += 1
        counts[name] = count
    if not counts["train"] or not counts["validation"] or not counts["test"]:
        raise ValueError("train, validation, and test splits must all be non-empty")
    return counts



def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    max_iterations = 200
    epsilon = 3e-14
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c_value = 1.0
    d_value = 1.0 - qab * x / qap
    if abs(d_value) < tiny:
        d_value = tiny
    d_value = 1.0 / d_value
    result = d_value
    for iteration in range(1, max_iterations + 1):
        twice = 2 * iteration
        coefficient = iteration * (b - iteration) * x / ((qam + twice) * (a + twice))
        d_value = 1.0 + coefficient * d_value
        if abs(d_value) < tiny:
            d_value = tiny
        c_value = 1.0 + coefficient / c_value
        if abs(c_value) < tiny:
            c_value = tiny
        d_value = 1.0 / d_value
        result *= d_value * c_value
        coefficient = -(a + iteration) * (qab + iteration) * x / ((a + twice) * (qap + twice))
        d_value = 1.0 + coefficient * d_value
        if abs(d_value) < tiny:
            d_value = tiny
        c_value = 1.0 + coefficient / c_value
        if abs(c_value) < tiny:
            c_value = tiny
        d_value = 1.0 / d_value
        delta = d_value * c_value
        result *= delta
        if abs(delta - 1.0) < epsilon:
            return result
    raise ValueError("incomplete beta calculation did not converge")


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if not 0.0 <= x <= 1.0 or a <= 0.0 or b <= 0.0:
        raise ValueError("invalid incomplete beta parameters")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    factor = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * _beta_continued_fraction(a, b, x) / a
    return 1.0 - factor * _beta_continued_fraction(b, a, 1.0 - x) / b


def welch_group_comparison(control: Iterable[float], treatment: Iterable[float]) -> dict[str, Any]:
    """Welch two-sample comparison; does not certify randomization or causality."""
    control_values = validate_numeric(control)
    treatment_values = validate_numeric(treatment)
    if len(control_values) < 2 or len(treatment_values) < 2:
        raise ValueError("each group requires at least two observations")
    control_mean = math.fsum(control_values) / len(control_values)
    treatment_mean = math.fsum(treatment_values) / len(treatment_values)
    control_variance = math.fsum((value - control_mean) ** 2 for value in control_values) / (len(control_values) - 1)
    treatment_variance = math.fsum((value - treatment_mean) ** 2 for value in treatment_values) / (len(treatment_values) - 1)
    control_term = control_variance / len(control_values)
    treatment_term = treatment_variance / len(treatment_values)
    standard_error_squared = control_term + treatment_term
    difference = treatment_mean - control_mean
    if not all(math.isfinite(value) for value in (control_mean, treatment_mean, control_variance, treatment_variance, difference, standard_error_squared)):
        raise ValueError("group comparison statistics overflowed finite numeric bounds")
    if standard_error_squared == 0.0:
        # With zero within-group variance the Welch t statistic is undefined.
        # Do not manufacture p=0 or p=1 from a degenerate sample.
        statistic = None
        degrees_freedom = None
        p_value = None
        standard_error = 0.0
        inference_status = "undefined_zero_variance"
    else:
        standard_error = math.sqrt(standard_error_squared)
        statistic = difference / standard_error
        if not math.isfinite(statistic):
            raise ValueError("Welch t statistic is not finite")
        denominator = (
            control_term * control_term / (len(control_values) - 1)
            + treatment_term * treatment_term / (len(treatment_values) - 1)
        )
        if not math.isfinite(denominator) or denominator <= 0.0:
            raise ValueError("Welch degrees-of-freedom denominator is not finite and positive")
        degrees_freedom = standard_error_squared * standard_error_squared / denominator
        if not math.isfinite(degrees_freedom) or degrees_freedom <= 0.0:
            raise ValueError("Welch degrees of freedom are not finite and positive")
        beta_x = degrees_freedom / (degrees_freedom + statistic * statistic)
        p_value = _regularized_incomplete_beta(beta_x, degrees_freedom / 2.0, 0.5)
        inference_status = "computed"
    return {
        "control_count": len(control_values),
        "treatment_count": len(treatment_values),
        "control_mean": control_mean,
        "treatment_mean": treatment_mean,
        "difference_treatment_minus_control": difference,
        "standard_error": standard_error,
        "t_statistic": statistic,
        "degrees_freedom": degrees_freedom,
        "test": "welch_two_sample_t",
        "alternative": "two-sided",
        "two_sided_p_value": min(1.0, max(0.0, p_value)) if p_value is not None else None,
        "inference_status": inference_status,
        "multiple_comparison_adjustment": "none",
        "randomization_verified": False,
        "causal_interpretation_supported": False,
    }


def detect_iqr_outliers(values: Iterable[float], multiplier: float = 1.5) -> dict[str, float | int | list[int]]:
    """Return IQR fences and row positions, never the source values."""
    data = validate_numeric(values)
    if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)) or not math.isfinite(float(multiplier)) or multiplier <= 0:
        raise ValueError("IQR multiplier must be a positive finite number")
    ordered = sorted(data)
    q1 = quantile(ordered, 0.25)
    q3 = quantile(ordered, 0.75)
    spread = q3 - q1
    lower = q1 - float(multiplier) * spread
    upper = q3 + float(multiplier) * spread
    if not all(math.isfinite(value) for value in (q1, q3, spread, lower, upper)):
        raise ValueError("IQR fences overflowed finite numeric bounds")
    indices: list[int] = []
    outlier_count = 0
    for index, value in enumerate(data):
        if value < lower or value > upper:
            outlier_count += 1
            if len(indices) < MAX_OUTLIER_INDICES:
                indices.append(index)
    return {
        "count": len(data),
        "q1": q1,
        "q3": q3,
        "lower_fence": lower,
        "upper_fence": upper,
        "outlier_count": outlier_count,
        "outlier_indices": indices,
        "outlier_indices_truncated": outlier_count > len(indices),
    }
