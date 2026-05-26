"""Experimentation and causal inference utilities for product data science."""

from expkit.ab_testing import analyze_binary_metric, analyze_continuous_metric
from expkit.cuped import apply_cuped
from expkit.data_simulation import generate_ab_test_data
from expkit.randomization_check import run_prelaunch_diagnostics
from expkit.reporting import create_decision_recommendation

__all__ = [
    "analyze_binary_metric",
    "analyze_continuous_metric",
    "apply_cuped",
    "create_decision_recommendation",
    "generate_ab_test_data",
    "run_prelaunch_diagnostics",
]
