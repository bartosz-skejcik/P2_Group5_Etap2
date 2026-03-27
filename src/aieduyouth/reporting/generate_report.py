from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _read_json_if_exists(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def generate_text_report(tables_dir: Path, models_dir: Path, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)

    rq1_path = tables_dir / "rq1_negative_outcome_rates.csv"
    rq2_path = tables_dir / "rq2_discipline_rankings.csv"
    corr_path = tables_dir / "sessionlength_outcome_correlation.csv"
    logistic_path = models_dir / "logistic_metrics.json"
    kmeans_path = models_dir / "kmeans_summary.json"

    lines: list[str] = []
    lines.append("AIEduYouth - Report Summary")
    lines.append("=" * 60)

    if rq1_path.exists():
        rq1 = pd.read_csv(rq1_path)
        top_negative = rq1.iloc[0]
        lines.append("\nRQ1: Negative outcomes (Confused/Gave Up) in Coding/Research")
        lines.append(
            f"- Highest negative rate: {top_negative['StudentLevel']} ({top_negative['negative_outcome_rate']:.3f})"
        )
        lines.append("- Figure: [rq1_negative_outcome_rate.png]")

    if rq2_path.exists():
        rq2 = pd.read_csv(rq2_path)
        top_completed = rq2.sort_values("assignment_completed_rate", ascending=False).iloc[0]
        lines.append("\nRQ2: Discipline outcomes for Writing/Brainstorming")
        lines.append(
            "- Top completion discipline: "
            f"{top_completed['Discipline']} ({top_completed['assignment_completed_rate']:.3f})"
        )
        lines.append("- Figure: [rq2_discipline_performance.png]")

    logistic = _read_json_if_exists(logistic_path)
    if logistic:
        lines.append("\nRQ3: Logistic Regression (Assignment Completed)")
        lines.append(
            "- Metrics: "
            f"accuracy={logistic.get('accuracy', float('nan')):.3f}, "
            f"f1={logistic.get('f1', float('nan')):.3f}, "
            f"roc_auc={logistic.get('roc_auc', float('nan')):.3f}, "
            f"cv_f1_mean={logistic.get('cv_f1_mean', float('nan')):.3f}"
        )

    if corr_path.exists():
        corr = pd.read_csv(corr_path)
        valid_corr = corr.dropna(subset=["correlation_sessionlength_success"])
        lines.append("\nCorrelation: SessionLengthMin vs FinalOutcome")
        if len(valid_corr) > 0:
            strongest = valid_corr.iloc[valid_corr["correlation_sessionlength_success"].abs().argmax()]
            lines.append(
                "- Strongest group correlation: "
                f"{strongest['StudentLevel']} / {strongest['TaskType']} "
                f"(r={strongest['correlation_sessionlength_success']:.3f}, n={int(strongest['sample_size'])})"
            )
        else:
            lines.append("- Correlation unavailable due to insufficient group variance.")

    kmeans = _read_json_if_exists(kmeans_path)
    if kmeans:
        lines.append("\nClustering")
        lines.append(
            f"- Best k={kmeans.get('best_k', 'n/a')} with silhouette={kmeans.get('best_silhouette', float('nan')):.3f}"
        )

    lines.append("\nMethodology note")
    lines.append(
        "- Graduate proxy: when Graduate was missing after source mapping, a deterministic fallback promoted "
        "the top 10% of Undergraduate rows by SessionLengthMin to Graduate for 3-level comparability."
    )

    report_path = reports_dir / "P2_Grup5_raport_koncowy.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
