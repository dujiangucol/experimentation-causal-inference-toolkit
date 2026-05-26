from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from expkit.ab_testing import analyze_binary_metric, analyze_continuous_metric


def check_sample_ratio_mismatch(
    data: pd.DataFrame,
    group_col: str = "treatment_group",
    expected_ratio: dict[str, float] | None = None,
) -> dict[str, float | bool | dict[str, int]]:
    """Run a chi-square sample ratio mismatch test."""

    counts = data[group_col].value_counts().sort_index()
    if expected_ratio is None:
        expected_ratio = {group: 1 / len(counts) for group in counts.index}

    expected = np.array([expected_ratio[group] * len(data) for group in counts.index])
    statistic, p_value = stats.chisquare(counts.to_numpy(), expected)
    return {
        "counts": counts.to_dict(),
        "chi_square_statistic": float(statistic),
        "p_value": float(p_value),
        "has_srm": bool(p_value < 0.001),
    }


def check_covariate_balance(
    data: pd.DataFrame,
    covariate_cols: list[str],
    group_col: str = "treatment_group",
    control_label: str = "control",
    treatment_label: str = "treatment",
) -> pd.DataFrame:
    """Check pre-treatment covariate balance using Welch's t-test."""

    rows = []
    for col in covariate_cols:
        control = data.loc[data[group_col] == control_label, col].astype(float)
        treatment = data.loc[data[group_col] == treatment_label, col].astype(float)
        statistic, p_value = stats.ttest_ind(treatment, control, equal_var=False)
        standardized_diff = (treatment.mean() - control.mean()) / np.sqrt((treatment.var(ddof=1) + control.var(ddof=1)) / 2)
        rows.append(
            {
                "covariate": col,
                "control_mean": control.mean(),
                "treatment_mean": treatment.mean(),
                "standardized_diff": standardized_diff,
                "p_value": p_value,
                "balanced": abs(standardized_diff) < 0.10 and p_value >= 0.01,
            }
        )
    return pd.DataFrame(rows)


def run_aa_test(
    data: pd.DataFrame,
    metric_col: str,
    binary: bool = False,
    seed: int = 42,
) -> dict[str, float | bool]:
    """Randomly split data into two fake groups and test false positive behavior."""

    rng = np.random.default_rng(seed)
    aa_data = data.copy()
    aa_data["aa_group"] = rng.choice(["control", "treatment"], size=len(aa_data))
    result = analyze_binary_metric(aa_data, metric_col, group_col="aa_group") if binary else analyze_continuous_metric(aa_data, metric_col, group_col="aa_group")
    return {"p_value": result.p_value, "false_positive": result.p_value < 0.05}


def run_prelaunch_diagnostics(
    data: pd.DataFrame,
    group_col: str = "treatment_group",
    covariate_cols: list[str] | None = None,
) -> dict[str, object]:
    """Run SRM, covariate balance, A/A, and group-size sanity checks."""

    covariate_cols = covariate_cols or ["pre_period_metric"]
    group_counts = data[group_col].value_counts().to_dict()
    min_group_size = min(group_counts.values())
    return {
        "sample_ratio_mismatch": check_sample_ratio_mismatch(data, group_col=group_col),
        "covariate_balance": check_covariate_balance(data, covariate_cols=covariate_cols, group_col=group_col),
        "aa_test_post_period_metric": run_aa_test(data, "post_period_metric", binary=False),
        "group_size_sanity": {"group_counts": group_counts, "min_group_size": min_group_size, "passes": min_group_size >= 100},
    }
