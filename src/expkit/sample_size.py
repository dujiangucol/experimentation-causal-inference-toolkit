from __future__ import annotations

import math

from scipy import stats


def calculate_sample_size_proportion(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    allocation_ratio: float = 1.0,
) -> int:
    """Calculate per-control sample size for a two-sided two-proportion test."""

    _validate_probability(baseline_rate, "baseline_rate")
    if mde <= 0:
        raise ValueError("mde must be positive.")

    treatment_rate = min(max(baseline_rate + mde, 1e-9), 1 - 1e-9)
    pooled_variance = baseline_rate * (1 - baseline_rate) + treatment_rate * (1 - treatment_rate) / allocation_ratio
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    return math.ceil(((z_alpha + z_power) ** 2 * pooled_variance) / (mde**2))


def calculate_sample_size_mean(
    std_dev: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    allocation_ratio: float = 1.0,
) -> int:
    """Calculate per-control sample size for a two-sided two-sample mean test."""

    if std_dev <= 0 or mde <= 0:
        raise ValueError("std_dev and mde must be positive.")

    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    variance_factor = std_dev**2 * (1 + 1 / allocation_ratio)
    return math.ceil(((z_alpha + z_power) ** 2 * variance_factor) / (mde**2))


def calculate_mde(
    sample_size_per_group: int,
    std_dev: float,
    alpha: float = 0.05,
    power: float = 0.80,
    allocation_ratio: float = 1.0,
) -> float:
    """Calculate minimum detectable effect for a continuous metric."""

    if sample_size_per_group <= 0 or std_dev <= 0:
        raise ValueError("sample_size_per_group and std_dev must be positive.")

    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    standard_error = std_dev * math.sqrt((1 + 1 / allocation_ratio) / sample_size_per_group)
    return float((z_alpha + z_power) * standard_error)


def calculate_power(
    sample_size_per_group: int,
    effect_size: float,
    std_dev: float,
    alpha: float = 0.05,
    allocation_ratio: float = 1.0,
) -> float:
    """Approximate power for a two-sided two-sample mean test."""

    if sample_size_per_group <= 0 or std_dev <= 0:
        raise ValueError("sample_size_per_group and std_dev must be positive.")

    standard_error = std_dev * math.sqrt((1 + 1 / allocation_ratio) / sample_size_per_group)
    non_centrality = abs(effect_size) / standard_error
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(-z_alpha - non_centrality) + 1 - stats.norm.cdf(z_alpha - non_centrality))


def _validate_probability(value: float, name: str) -> None:
    if value <= 0 or value >= 1:
        raise ValueError(f"{name} must be between 0 and 1.")
