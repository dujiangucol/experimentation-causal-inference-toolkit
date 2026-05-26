from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd


def generate_ab_test_data(
    n_users: int = 10_000,
    treatment_effect_conversion: float = 0.02,
    treatment_effect_revenue: float = 0.5,
    base_conversion_rate: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic user-level A/B test data."""

    rng = np.random.default_rng(seed)
    user_ids = np.arange(1, n_users + 1)
    treatment = rng.choice(["control", "treatment"], size=n_users)
    segment = rng.choice(["new", "returning", "high_value"], size=n_users, p=[0.50, 0.35, 0.15])
    segment_effect = pd.Series(segment).map({"new": -0.015, "returning": 0.015, "high_value": 0.055}).to_numpy()

    pre_period_metric = rng.normal(10, 3, n_users) + segment_effect * 30
    conversion_prob = np.clip(
        base_conversion_rate
        + segment_effect
        + np.where(treatment == "treatment", treatment_effect_conversion, 0),
        0.01,
        0.95,
    )
    conversion = rng.binomial(1, conversion_prob)

    revenue_mean = 5 + 0.7 * pre_period_metric + 18 * conversion
    revenue = rng.gamma(shape=2.0, scale=np.maximum(revenue_mean, 0.1) / 2.0)
    revenue += np.where(treatment == "treatment", treatment_effect_revenue, 0)
    revenue = np.maximum(revenue, 0)

    post_period_metric = pre_period_metric + rng.normal(1.5, 2.5, n_users)
    post_period_metric += np.where(treatment == "treatment", treatment_effect_revenue, 0)

    start = datetime(2026, 1, 1)
    timestamps = [start + timedelta(minutes=int(offset)) for offset in rng.integers(0, 60 * 24 * 28, n_users)]

    return pd.DataFrame(
        {
            "user_id": user_ids,
            "treatment_group": treatment,
            "pre_period_metric": pre_period_metric,
            "post_period_metric": post_period_metric,
            "conversion": conversion,
            "revenue": revenue,
            "segment": segment,
            "timestamp": pd.to_datetime(timestamps),
        }
    )


def generate_pre_post_panel_data(
    n_units: int = 2_000,
    treatment_effect: float = 1.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic panel data for difference-in-differences examples."""

    rng = np.random.default_rng(seed)
    rows = []
    treated_units = set(rng.choice(np.arange(n_units), size=n_units // 2, replace=False))

    for unit_id in range(n_units):
        is_treated = unit_id in treated_units
        unit_baseline = rng.normal(20, 4)
        for period in ["pre", "post"]:
            post = period == "post"
            outcome = unit_baseline + (2.0 if post else 0.0)
            outcome += treatment_effect if is_treated and post else 0.0
            outcome += rng.normal(0, 2)
            rows.append(
                {
                    "user_id": unit_id,
                    "treatment_group": "treatment" if is_treated else "control",
                    "period": period,
                    "post": int(post),
                    "treated": int(is_treated),
                    "outcome": outcome,
                    "timestamp": pd.Timestamp("2026-01-01") + pd.Timedelta(days=30 if post else 0),
                }
            )

    return pd.DataFrame(rows)


def generate_covariate_adjustment_data(
    n_users: int = 10_000,
    treatment_effect: float = 0.4,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate data where pre-period behavior is correlated with the outcome."""

    rng = np.random.default_rng(seed)
    treatment = rng.choice(["control", "treatment"], size=n_users)
    pre_metric = rng.normal(50, 12, n_users)
    post_metric = 8 + 0.65 * pre_metric + rng.normal(0, 8, n_users)
    post_metric += np.where(treatment == "treatment", treatment_effect, 0)

    return pd.DataFrame(
        {
            "user_id": np.arange(1, n_users + 1),
            "treatment_group": treatment,
            "pre_period_metric": pre_metric,
            "post_period_metric": post_metric,
            "conversion": rng.binomial(1, 0.12, n_users),
            "revenue": np.maximum(post_metric + rng.normal(0, 2, n_users), 0),
            "segment": rng.choice(["new", "returning"], size=n_users),
            "timestamp": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 28, n_users), unit="D"),
        }
    )
