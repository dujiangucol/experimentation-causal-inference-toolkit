# Experimentation & Causal Inference Toolkit

A Python toolkit for A/B testing, pre-launch diagnostics, CUPED variance reduction, and causal inference.

This repository is designed as a Product Data Scientist portfolio project: clean package structure, synthetic data, unit tests, example workflows, and business-facing recommendations.

## Why This Project

Experimentation work is not only about reading p-values after launch. A strong product analytics workflow includes pre-launch validation, randomization checks, sample-size planning, metric quality, variance reduction, causal interpretation, and clear decision recommendations.

This toolkit shows that full workflow in a compact Python package.

## What This Toolkit Does

- generates synthetic user-level experiment data
- calculates sample size, MDE, and approximate power
- checks sample ratio mismatch and covariate balance
- runs A/A diagnostics before reading treatment effects
- analyzes binary and continuous A/B test metrics
- applies CUPED adjustment using pre-period covariates
- estimates simple difference-in-differences and OLS treatment effects
- provides simple propensity score matching example
- translates statistical output into business-facing recommendations
- includes matplotlib diagnostics and unit tests

## Module Overview

| Module | Purpose |
| --- | --- |
| `data_simulation.py` | Synthetic A/B, pre/post panel, and CUPED-ready datasets |
| `sample_size.py` | Sample size, MDE, and power planning |
| `randomization_check.py` | SRM, covariate balance, A/A tests, pre-launch diagnostics |
| `ab_testing.py` | Binary and continuous metric analysis |
| `cuped.py` | CUPED theta estimation and variance reduction |
| `causal_inference.py` | DID, OLS treatment effects, simple propensity matching |
| `diagnostics.py` | Matplotlib visualization utilities |
| `reporting.py` | Business-facing summaries and recommendations |

## Example Workflow

```python
from expkit.data_simulation import generate_ab_test_data
from expkit.randomization_check import run_prelaunch_diagnostics
from expkit.ab_testing import analyze_binary_metric
from expkit.cuped import apply_cuped
from expkit.reporting import create_decision_recommendation

data = generate_ab_test_data(n_users=10000)

diagnostics = run_prelaunch_diagnostics(data)

result = analyze_binary_metric(
    data=data,
    metric_col="conversion",
    group_col="treatment_group"
)

recommendation = create_decision_recommendation(result)

print(recommendation)
```

## Key Statistical Methods

### Sample Size

For a continuous metric, the per-group sample size is approximated by:

```text
n = ((z_{1-alpha/2} + z_power)^2 * sigma^2 * 2) / delta^2
```

where `sigma` is the metric standard deviation and `delta` is the minimum detectable effect.

### MDE

Minimum detectable effect rearranges the sample-size equation:

```text
MDE = (z_{1-alpha/2} + z_power) * SE
```

This answers: given the available sample, how small an effect can the experiment detect?

### Two-Sample t-Test

For continuous metrics, the toolkit uses Welch's t-test:

```text
t = (mean_treatment - mean_control) / sqrt(s_t^2 / n_t + s_c^2 / n_c)
```

Welch's version does not assume equal variances.

### Chi-Square SRM Test

Sample ratio mismatch checks observed group counts against expected assignment ratios:

```text
chi_square = sum((observed - expected)^2 / expected)
```

A very small p-value can indicate logging, assignment, filtering, or exposure issues.

### CUPED

CUPED reduces variance by adjusting the outcome using a pre-period covariate:

```text
theta = Cov(Y, X) / Var(X)
Y_cuped = Y - theta * (X - mean(X))
```

This is useful when pre-period behavior is predictive of post-period outcomes.

### Difference-in-Differences

DID estimates the treatment effect by comparing pre/post changes between treated and control groups:

```text
DID = (treated_post - treated_pre) - (control_post - control_pre)
```

It is useful when randomized experiments are not available but pre/post panel data exists.

## Example Output

```text
Treatment increased conversion by 2.1%, p = 0.0300.
Because the result is statistically significant and the guardrail metric is stable,
recommendation is to ship.
```

## Project Structure

```text
experimentation-causal-inference-toolkit/
├── README.md
├── requirements.txt
├── pyproject.toml
├── src/expkit/
├── notebooks/
├── tests/
└── examples/
```

## Run Locally

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python examples/run_experiment_demo.py
python -m pytest tests
```

## Future Improvements

- sequential testing examples
- multiple testing correction
- cluster-robust standard errors
- heterogeneous treatment effect analysis
- Bayesian experiment summaries
- richer notebook walkthroughs
- lightweight dashboard for experiment reports
