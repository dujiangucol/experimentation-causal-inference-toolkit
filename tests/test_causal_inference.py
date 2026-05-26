import numpy as np

from expkit.causal_inference import (
    difference_in_differences,
    estimate_treatment_effect_ols,
    propensity_score_matching_simple,
)
from expkit.data_simulation import generate_pre_post_panel_data


def test_difference_in_differences_recovers_positive_effect():
    data = generate_pre_post_panel_data(n_units=2_000, treatment_effect=1.5, seed=4)

    result = difference_in_differences(data)

    assert result["did_estimate"] > 1.0
    assert result["did_estimate"] < 2.0


def test_ols_treatment_effect_is_positive():
    data = generate_pre_post_panel_data(n_units=1_000, treatment_effect=1.2, seed=5)
    post_data = data[data["period"] == "post"].copy()

    result = estimate_treatment_effect_ols(post_data, "outcome", "treated")

    assert result["treatment_effect"] > 0
    assert 0 <= result["p_value"] <= 1


def test_propensity_score_matching_runs():
    data = generate_pre_post_panel_data(n_units=1_000, treatment_effect=1.0, seed=6)
    post_data = data[data["period"] == "post"].copy()
    post_data["baseline_proxy"] = post_data["user_id"] % 7

    result = propensity_score_matching_simple(post_data, "outcome", "treated", ["baseline_proxy"])

    assert np.isfinite(result["att"])
    assert result["matched_pairs"] > 0
