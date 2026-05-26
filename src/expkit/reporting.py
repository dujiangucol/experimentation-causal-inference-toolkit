from __future__ import annotations

from expkit.ab_testing import ExperimentResult


def generate_experiment_summary(result: ExperimentResult | dict) -> str:
    """Create a concise statistical summary."""

    payload = result.to_dict() if isinstance(result, ExperimentResult) else result
    relative_pct = payload["relative_lift"] * 100
    return (
        f"Metric: {payload['metric']}. "
        f"Control mean = {payload['control_mean']:.4f}; treatment mean = {payload['treatment_mean']:.4f}. "
        f"Absolute lift = {payload['absolute_lift']:.4f}; relative lift = {relative_pct:.2f}%. "
        f"p = {payload['p_value']:.4f}; 95% CI = [{payload['ci_lower']:.4f}, {payload['ci_upper']:.4f}]."
    )


def create_decision_recommendation(
    result: ExperimentResult | dict,
    alpha: float = 0.05,
    guardrail_stable: bool = True,
) -> str:
    """Translate statistical output into a business-facing recommendation."""

    payload = result.to_dict() if isinstance(result, ExperimentResult) else result
    relative_pct = payload["relative_lift"] * 100
    p_value = payload["p_value"]
    direction = "increased" if payload["absolute_lift"] > 0 else "decreased"

    if p_value < alpha and payload["absolute_lift"] > 0 and guardrail_stable:
        recommendation = "recommendation is to ship"
    elif p_value < alpha and payload["absolute_lift"] < 0:
        recommendation = "recommendation is not to ship"
    else:
        recommendation = "recommendation is to continue testing or collect more data"

    guardrail_text = "guardrail metric is stable" if guardrail_stable else "guardrail metric needs review"
    return (
        f"Treatment {direction} {payload['metric']} by {relative_pct:.2f}%, p = {p_value:.4f}. "
        f"Because the result {'is' if p_value < alpha else 'is not'} statistically significant and the {guardrail_text}, "
        f"{recommendation}."
    )
