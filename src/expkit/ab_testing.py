from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class ExperimentResult:
    metric: str
    control_mean: float
    treatment_mean: float
    absolute_lift: float
    relative_lift: float
    p_value: float
    ci_lower: float
    ci_upper: float
    statistic: float
    n_control: int
    n_treatment: int
    is_significant: bool

    def to_dict(self) -> dict[str, float | int | bool | str]:
        return asdict(self)


def analyze_binary_metric(
    data: pd.DataFrame,
    metric_col: str,
    group_col: str = "treatment_group",
    control_label: str = "control",
    treatment_label: str = "treatment",
    alpha: float = 0.05,
) -> ExperimentResult:
    """Analyze a binary metric with a two-proportion z-test."""

    control = data.loc[data[group_col] == control_label, metric_col].astype(float)
    treatment = data.loc[data[group_col] == treatment_label, metric_col].astype(float)
    _validate_two_groups(control, treatment)

    p_control = control.mean()
    p_treatment = treatment.mean()
    lift = calculate_lift(p_control, p_treatment)
    pooled = (control.sum() + treatment.sum()) / (len(control) + len(treatment))
    se = np.sqrt(pooled * (1 - pooled) * (1 / len(control) + 1 / len(treatment)))
    statistic = (p_treatment - p_control) / se if se > 0 else 0.0
    p_value = 2 * (1 - stats.norm.cdf(abs(statistic)))
    ci_lower, ci_upper = calculate_confidence_interval(treatment, control, alpha=alpha, binary=True)

    return ExperimentResult(
        metric=metric_col,
        control_mean=float(p_control),
        treatment_mean=float(p_treatment),
        absolute_lift=float(lift["absolute_lift"]),
        relative_lift=float(lift["relative_lift"]),
        p_value=float(p_value),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        statistic=float(statistic),
        n_control=len(control),
        n_treatment=len(treatment),
        is_significant=bool(p_value < alpha),
    )


def analyze_continuous_metric(
    data: pd.DataFrame,
    metric_col: str,
    group_col: str = "treatment_group",
    control_label: str = "control",
    treatment_label: str = "treatment",
    alpha: float = 0.05,
) -> ExperimentResult:
    """Analyze a continuous metric with Welch's two-sample t-test."""

    control = data.loc[data[group_col] == control_label, metric_col].astype(float)
    treatment = data.loc[data[group_col] == treatment_label, metric_col].astype(float)
    _validate_two_groups(control, treatment)

    statistic, p_value = stats.ttest_ind(treatment, control, equal_var=False)
    lift = calculate_lift(control.mean(), treatment.mean())
    ci_lower, ci_upper = calculate_confidence_interval(treatment, control, alpha=alpha, binary=False)

    return ExperimentResult(
        metric=metric_col,
        control_mean=float(control.mean()),
        treatment_mean=float(treatment.mean()),
        absolute_lift=float(lift["absolute_lift"]),
        relative_lift=float(lift["relative_lift"]),
        p_value=float(p_value),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        statistic=float(statistic),
        n_control=len(control),
        n_treatment=len(treatment),
        is_significant=bool(p_value < alpha),
    )


def calculate_lift(control_value: float, treatment_value: float) -> dict[str, float]:
    """Calculate absolute and relative lift."""

    absolute_lift = treatment_value - control_value
    relative_lift = absolute_lift / control_value if control_value != 0 else np.nan
    return {"absolute_lift": float(absolute_lift), "relative_lift": float(relative_lift)}


def calculate_confidence_interval(
    treatment: pd.Series,
    control: pd.Series,
    alpha: float = 0.05,
    binary: bool = False,
) -> tuple[float, float]:
    """Calculate confidence interval for treatment minus control."""

    diff = treatment.mean() - control.mean()
    if binary:
        se = np.sqrt(treatment.mean() * (1 - treatment.mean()) / len(treatment) + control.mean() * (1 - control.mean()) / len(control))
        critical = stats.norm.ppf(1 - alpha / 2)
    else:
        se = np.sqrt(treatment.var(ddof=1) / len(treatment) + control.var(ddof=1) / len(control))
        df = _welch_degrees_of_freedom(treatment, control)
        critical = stats.t.ppf(1 - alpha / 2, df)
    return float(diff - critical * se), float(diff + critical * se)


def summarize_experiment_result(result: ExperimentResult | dict) -> pd.DataFrame:
    """Return a one-row DataFrame summary of an experiment result."""

    payload = result.to_dict() if isinstance(result, ExperimentResult) else dict(result)
    payload["relative_lift_pct"] = payload["relative_lift"] * 100
    return pd.DataFrame([payload])


def _welch_degrees_of_freedom(treatment: pd.Series, control: pd.Series) -> float:
    s1 = treatment.var(ddof=1) / len(treatment)
    s0 = control.var(ddof=1) / len(control)
    return float((s1 + s0) ** 2 / ((s1**2 / (len(treatment) - 1)) + (s0**2 / (len(control) - 1))))


def _validate_two_groups(control: pd.Series, treatment: pd.Series) -> None:
    if len(control) < 2 or len(treatment) < 2:
        raise ValueError("Both control and treatment groups must have at least two observations.")
