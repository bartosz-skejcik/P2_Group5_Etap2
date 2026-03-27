from __future__ import annotations

from pathlib import Path

import pandas as pd

from aieduyouth.data.prepare import prepare_datasets


def test_prepare_datasets_creates_output(tmp_path: Path) -> None:
    raw = tmp_path / "data" / "raw"
    kaggle_dir = raw / "kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)

    input_df = pd.DataFrame(
        {
            "StudentLevel": ["High School", "Undergraduate", "Graduate"],
            "TaskType": ["Coding", "Writing", "Research"],
            "FinalOutcome": ["Confused", "Assignment Completed", "Idea Drafted"],
            "SessionLengthMin": [12, 25, 30],
            "Discipline": ["Engineering", "Business", "Biology"],
        }
    )
    input_df.to_csv(kaggle_dir / "primary.csv", index=False)

    processed_dir = tmp_path / "data" / "processed"
    output_csv = prepare_datasets(raw, processed_dir)

    assert output_csv.exists()
    out_df = pd.read_csv(output_csv)
    assert "Session_Success_Rate" in out_df.columns
    assert "Task_Difficulty_Flag" in out_df.columns
    assert "Level_Task_Match" in out_df.columns
    assert "AI_Usage_Intensity" in out_df.columns
