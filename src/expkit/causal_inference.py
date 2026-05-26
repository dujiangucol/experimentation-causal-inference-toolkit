from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors


def difference_in_differences(
    data: pd.DataFrame,
    outcome_col: str = "outcome",
    group_col: str = "treatment_group",
    period_col: str = "period",
    treatment_label: str = "treatment",
    post_label: str = "post",
) -> dict[str, float]:
    """Estimate treatment effect with the DID contrast."""

    grouped = data.groupby([group_col, period_col])[outcome_col].mean()
    treated_post = grouped.loc[(treatment_label, post_label)]
    treated_pre = grouped.loc[(treatment_label, "pre")]
    control_post = grouped.loc[("control", post_label)]
    control_pre = grouped.loc[("control", "pre")]
    did = (treated_post - treated_pre) - (control_post - control_pre)
    return {
        "treated_pre": float(treated_pre),
        "treated_post": float(treated_post),
        "control_pre": float(control_pre),
        "control_post": float(control_post),
        "did_estimate": float(did),
    }


def estimate_treatment_effect_ols(
    data: pd.DataFrame,
    outcome_col: str,
    treatment_col: str,
    covariate_cols: list[str] | None = None,
) -> dict[str, float]:
    """Estimate treatment effect using OLS with optional controls."""

    covariate_cols = covariate_cols or []
    formula_terms = [treatment_col] + covariate_cols
    model = smf.ols(f"{outcome_col} ~ {' + '.join(formula_terms)}", data=data).fit(cov_type="HC3")
    return {
        "treatment_effect": float(model.params[treatment_col]),
        "std_error": float(model.bse[treatment_col]),
        "p_value": float(model.pvalues[treatment_col]),
        "r_squared": float(model.rsquared),
    }


def propensity_score_matching_simple(
    data: pd.DataFrame,
    outcome_col: str,
    treatment_col: str,
    covariate_cols: list[str],
) -> dict[str, float]:
    """Estimate ATT with simple one-nearest-neighbor propensity score matching."""

    frame = data[[outcome_col, treatment_col, *covariate_cols]].dropna().copy()
    x = frame[covariate_cols]
    treatment = frame[treatment_col].astype(int)
    model = LogisticRegression(max_iter=1_000)
    model.fit(x, treatment)
    frame["propensity_score"] = model.predict_proba(x)[:, 1]

    treated = frame[frame[treatment_col] == 1]
    control = frame[frame[treatment_col] == 0]
    if treated.empty or control.empty:
        raise ValueError("Both treated and control rows are required.")

    matcher = NearestNeighbors(n_neighbors=1)
    matcher.fit(control[["propensity_score"]])
    distances, indices = matcher.kneighbors(treated[["propensity_score"]])
    matched_control = control.iloc[indices.flatten()]
    att = treated[outcome_col].to_numpy() - matched_control[outcome_col].to_numpy()

    return {
        "att": float(np.mean(att)),
        "matched_pairs": int(len(att)),
        "average_propensity_distance": float(np.mean(distances)),
    }
