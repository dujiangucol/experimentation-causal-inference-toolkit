from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_distribution(data: pd.DataFrame, metric_col: str, group_col: str = "treatment_group"):
    """Plot metric distribution by experiment group."""

    fig, ax = plt.subplots(figsize=(8, 4))
    for group, group_data in data.groupby(group_col):
        ax.hist(group_data[metric_col], bins=40, alpha=0.45, label=str(group))
    ax.set_title(f"Distribution of {metric_col}")
    ax.set_xlabel(metric_col)
    ax.set_ylabel("Users")
    ax.legend()
    return fig, ax


def plot_pre_post_trends(data: pd.DataFrame, outcome_col: str = "outcome", period_col: str = "period", group_col: str = "treatment_group"):
    """Plot pre/post average outcomes by group."""

    summary = data.groupby([period_col, group_col])[outcome_col].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    for group, group_data in summary.groupby(group_col):
        ax.plot(group_data[period_col], group_data[outcome_col], marker="o", label=str(group))
    ax.set_title("Pre/Post Trend")
    ax.set_ylabel(outcome_col)
    ax.legend()
    return fig, ax


def plot_cuped_variance_reduction(data: pd.DataFrame, raw_col: str, adjusted_col: str):
    """Plot raw versus CUPED-adjusted variance."""

    variances = data[[raw_col, adjusted_col]].var(ddof=1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(variances.index, variances.values, color=["#64748b", "#2563eb"])
    ax.set_title("CUPED Variance Reduction")
    ax.set_ylabel("Variance")
    return fig, ax


def plot_segment_lift(data: pd.DataFrame, metric_col: str, segment_col: str = "segment", group_col: str = "treatment_group"):
    """Plot treatment minus control lift by segment."""

    pivot = data.pivot_table(index=segment_col, columns=group_col, values=metric_col, aggfunc="mean")
    lift = pivot["treatment"] - pivot["control"]
    fig, ax = plt.subplots(figsize=(7, 4))
    lift.sort_values().plot(kind="barh", ax=ax, color="#0f766e")
    ax.set_title(f"{metric_col} Lift by Segment")
    ax.set_xlabel("Treatment - Control")
    return fig, ax
