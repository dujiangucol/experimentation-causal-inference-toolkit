from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_theta(data: pd.DataFrame, outcome_col: str, covariate_col: str) -> float:
    """Estimate CUPED theta as Cov(Y, X) / Var(X)."""

    outcome = data[outcome_col].astype(float)
    covariate = data[covariate_col].astype(float)
    variance = covariate.var(ddof=1)
    if variance == 0:
        raise ValueError("covariate variance must be positive.")
    return float(np.cov(outcome, covariate, ddof=1)[0, 1] / variance)


def apply_cuped(
    data: pd.DataFrame,
    outcome_col: str,
    covariate_col: str,
    adjusted_col: str | None = None,
) -> pd.DataFrame:
    """Apply CUPED: Y_cuped = Y - theta * (X - mean(X))."""

    adjusted_col = adjusted_col or f"{outcome_col}_cuped"
    theta = estimate_theta(data, outcome_col=outcome_col, covariate_col=covariate_col)
    output = data.copy()
    output[adjusted_col] = output[outcome_col] - theta * (output[covariate_col] - output[covariate_col].mean())
    output.attrs["cuped_theta"] = theta
    return output


def compare_variance_reduction(
    data: pd.DataFrame,
    outcome_col: str,
    adjusted_col: str,
) -> dict[str, float]:
    """Compare raw and CUPED-adjusted variance."""

    raw_variance = data[outcome_col].var(ddof=1)
    adjusted_variance = data[adjusted_col].var(ddof=1)
    reduction = 1 - adjusted_variance / raw_variance if raw_variance > 0 else np.nan
    return {
        "raw_variance": float(raw_variance),
        "adjusted_variance": float(adjusted_variance),
        "variance_reduction": float(reduction),
    }
