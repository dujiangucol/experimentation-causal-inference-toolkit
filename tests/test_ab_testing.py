import numpy as np

from expkit.ab_testing import analyze_binary_metric, analyze_continuous_metric, calculate_lift
from expkit.data_simulation import generate_ab_test_data
from expkit.reporting import create_decision_recommendation


def test_binary_metric_returns_valid_result():
    data = generate_ab_test_data(n_users=5_000, seed=1)

    result = analyze_binary_metric(data, metric_col="conversion")

    assert 0 <= result.control_mean <= 1
    assert 0 <= result.treatment_mean <= 1
    assert 0 <= result.p_value <= 1
    assert result.n_control + result.n_treatment == len(data)


def test_continuous_metric_confidence_interval_is_ordered():
    data = generate_ab_test_data(n_users=5_000, seed=2)

    result = analyze_continuous_metric(data, metric_col="revenue")

    assert result.ci_lower < result.ci_upper
    assert np.isfinite(result.statistic)


def test_lift_and_recommendation_text():
    lift = calculate_lift(0.10, 0.12)

    assert np.isclose(lift["absolute_lift"], 0.02)
    assert np.isclose(lift["relative_lift"], 0.20)

    data = generate_ab_test_data(n_users=6_000, treatment_effect_conversion=0.04, seed=3)
    result = analyze_binary_metric(data, metric_col="conversion")
    recommendation = create_decision_recommendation(result)

    assert "Treatment" in recommendation
    assert "recommendation" in recommendation
