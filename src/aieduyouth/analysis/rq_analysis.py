from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency


sns.set_theme(style="whitegrid")


def _safe_corr(g: pd.DataFrame) -> float:
    x = g["SessionLengthMin"]
    y = g["success_binary"]
    if len(g) < 2:
        return float("nan")
    if x.nunique(dropna=True) < 2 or y.nunique(dropna=True) < 2:
        return float("nan")
    return float(x.corr(y))


def run_rq_analysis(processed_csv: Path, tables_dir: Path, figures_dir: Path) -> dict[str, str]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(processed_csv)
    outputs: dict[str, str] = {}

    rq1_df = df[df["TaskType"].isin(["Coding", "Research"])].copy()
    rq1_df["is_negative"] = rq1_df["FinalOutcome"].isin(["Confused", "Gave Up"])  # noqa: PD011

    rq1_summary = (
        rq1_df.groupby("StudentLevel", dropna=False)["is_negative"]
        .mean()
        .rename("negative_outcome_rate")
        .reset_index()
        .sort_values("negative_outcome_rate", ascending=False)
    )
    rq1_table = tables_dir / "rq1_negative_outcome_rates.csv"
    rq1_summary.to_csv(rq1_table, index=False)
    outputs["rq1_table"] = str(rq1_table)

    contingency = pd.crosstab(rq1_df["StudentLevel"], rq1_df["is_negative"])
    if contingency.shape[0] > 1 and contingency.shape[1] > 1:
        chi2, p_value, dof, _ = chi2_contingency(contingency)
    else:
        chi2, p_value, dof = float("nan"), float("nan"), 0

    rq1_stats = {
        "chi2": chi2,
        "p_value": p_value,
        "degrees_of_freedom": dof,
    }
    rq1_stats_path = tables_dir / "rq1_chi2.json"
    with rq1_stats_path.open("w", encoding="utf-8") as f:
        json.dump(rq1_stats, f, indent=2)
    outputs["rq1_stats"] = str(rq1_stats_path)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=rq1_summary, x="StudentLevel", y="negative_outcome_rate", hue="StudentLevel", legend=False)
    plt.title("RQ1: Negative Outcome Rate by Student Level (Coding/Research)")
    plt.ylabel("Rate (Confused or Gave Up)")
    plt.tight_layout()
    rq1_fig = figures_dir / "rq1_negative_outcome_rate.png"
    plt.savefig(rq1_fig, dpi=180)
    plt.close()
    outputs["rq1_figure"] = str(rq1_fig)

    rq2_df = df[df["TaskType"].isin(["Writing", "Brainstorming"])].copy()
    rq2_df["completed"] = (rq2_df["FinalOutcome"] == "Assignment Completed").astype(int)
    rq2_summary = (
        rq2_df.groupby("Discipline", dropna=False)
        .agg(
            mean_session_length_min=("SessionLengthMin", "mean"),
            assignment_completed_rate=("completed", "mean"),
            sample_size=("completed", "size"),
        )
        .reset_index()
        .sort_values(["assignment_completed_rate", "mean_session_length_min"], ascending=False)
    )
    rq2_table = tables_dir / "rq2_discipline_rankings.csv"
    rq2_summary.to_csv(rq2_table, index=False)
    outputs["rq2_table"] = str(rq2_table)

    top_rq2 = rq2_summary.head(12)
    plt.figure(figsize=(11, 6))
    sns.scatterplot(
        data=top_rq2,
        x="mean_session_length_min",
        y="assignment_completed_rate",
        hue="Discipline",
        s=120,
    )
    plt.title("RQ2: Discipline Performance (Writing/Brainstorming)")
    plt.xlabel("Mean Session Length (min)")
    plt.ylabel("Assignment Completed Rate")
    plt.tight_layout()
    rq2_fig = figures_dir / "rq2_discipline_performance.png"
    plt.savefig(rq2_fig, dpi=180)
    plt.close()
    outputs["rq2_figure"] = str(rq2_fig)

    rq3_table = tables_dir / "rq3_feature_preview.csv"
    rq3_features = [
        "StudentLevel",
        "TaskType",
        "Discipline",
        "SessionLengthMin",
        "Session_Success_Rate",
        "Task_Difficulty_Flag",
        "Level_Task_Match",
        "AI_Usage_Intensity",
        "FinalOutcome",
    ]
    df[rq3_features].head(1000).to_csv(rq3_table, index=False)
    outputs["rq3_table"] = str(rq3_table)

    # Correlation view requested in the project brief:
    # relation between SessionLengthMin and success outcome by level and task.
    corr_df = df.copy()
    corr_df["success_binary"] = (corr_df["FinalOutcome"] == "Assignment Completed").astype(int)
    corr_summary = (
        corr_df.groupby(["StudentLevel", "TaskType"], dropna=False)
        .apply(
            lambda g: pd.Series(
                {
                    "correlation_sessionlength_success": _safe_corr(g),
                    "sample_size": len(g),
                }
            )
        )
        .reset_index()
    )
    corr_table = tables_dir / "sessionlength_outcome_correlation.csv"
    corr_summary.to_csv(corr_table, index=False)
    outputs["correlation_table"] = str(corr_table)

    return outputs
