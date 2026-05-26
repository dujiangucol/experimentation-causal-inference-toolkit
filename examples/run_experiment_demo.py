from expkit.ab_testing import analyze_binary_metric
from expkit.cuped import apply_cuped, compare_variance_reduction
from expkit.data_simulation import generate_ab_test_data
from expkit.randomization_check import run_prelaunch_diagnostics
from expkit.reporting import create_decision_recommendation


def main() -> None:
    data = generate_ab_test_data(n_users=10_000)
    diagnostics = run_prelaunch_diagnostics(data)
    result = analyze_binary_metric(data=data, metric_col="conversion", group_col="treatment_group")
    adjusted = apply_cuped(data, "post_period_metric", "pre_period_metric")
    variance = compare_variance_reduction(adjusted, "post_period_metric", "post_period_metric_cuped")

    print("Sample ratio mismatch:", diagnostics["sample_ratio_mismatch"]["has_srm"])
    print("Conversion p-value:", round(result.p_value, 4))
    print("CUPED variance reduction:", round(variance["variance_reduction"], 4))
    print(create_decision_recommendation(result))


if __name__ == "__main__":
    main()
