from expkit.ab_testing import analyze_continuous_metric
from expkit.cuped import apply_cuped, compare_variance_reduction, estimate_theta
from expkit.data_simulation import generate_covariate_adjustment_data


def test_cuped_adds_adjusted_column_and_reduces_variance():
    data = generate_covariate_adjustment_data(n_users=8_000, seed=10)

    adjusted = apply_cuped(data, "post_period_metric", "pre_period_metric")
    comparison = compare_variance_reduction(adjusted, "post_period_metric", "post_period_metric_cuped")

    assert "post_period_metric_cuped" in adjusted.columns
    assert comparison["variance_reduction"] > 0


def test_theta_is_finite_and_adjusted_metric_analyzes():
    data = generate_covariate_adjustment_data(n_users=4_000, seed=11)

    theta = estimate_theta(data, "post_period_metric", "pre_period_metric")
    adjusted = apply_cuped(data, "post_period_metric", "pre_period_metric")
    result = analyze_continuous_metric(adjusted, "post_period_metric_cuped")

    assert abs(theta) > 0
    assert result.metric == "post_period_metric_cuped"
