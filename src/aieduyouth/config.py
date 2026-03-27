from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    project_root: Path
    data_raw: Path
    data_processed: Path
    outputs_tables: Path
    outputs_figures: Path
    outputs_models: Path
    reports: Path


def get_paths(project_root: Path | None = None) -> Paths:
    root = project_root or Path(__file__).resolve().parents[2]
    paths = Paths(
        project_root=root,
        data_raw=root / "data" / "raw",
        data_processed=root / "data" / "processed",
        outputs_tables=root / "outputs" / "tables",
        outputs_figures=root / "outputs" / "figures",
        outputs_models=root / "outputs" / "models",
        reports=root / "reports",
    )

    for path in (
        paths.data_raw,
        paths.data_processed,
        paths.outputs_tables,
        paths.outputs_figures,
        paths.outputs_models,
        paths.reports,
    ):
        path.mkdir(parents=True, exist_ok=True)

    return paths


RANDOM_STATE = 42
SUCCESS_OUTCOMES = {"Assignment Completed", "Idea Drafted"}
PRIMARY_SUCCESS_CLASS = "Assignment Completed"
