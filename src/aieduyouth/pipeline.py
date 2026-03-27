from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from aieduyouth.analysis.rq_analysis import run_rq_analysis
from aieduyouth.config import get_paths
from aieduyouth.data.download import download_all
from aieduyouth.data.prepare import prepare_datasets
from aieduyouth.models.train import run_modeling
from aieduyouth.reporting.generate_report import generate_text_report

LOGGER = logging.getLogger(__name__)


def run_stage(stage: str, project_root: Path | None = None) -> dict[str, str]:
    paths = get_paths(project_root)
    outputs: dict[str, str] = {}

    if stage in {"download", "all"}:
        manifest = download_all(paths.data_raw, paths.project_root)
        manifest_path = paths.data_raw / "source_manifest.json"
        outputs["source_manifest"] = str(manifest_path)
        LOGGER.info("Download stage complete: %s", json.dumps(manifest))

    processed_path = paths.data_processed / "primary_enriched.csv"

    if stage in {"prepare", "all"}:
        prepared = prepare_datasets(paths.data_raw, paths.data_processed)
        outputs["processed_csv"] = str(prepared)

    if stage in {"analyze", "all"}:
        rq_out = run_rq_analysis(
            processed_csv=processed_path,
            tables_dir=paths.outputs_tables,
            figures_dir=paths.outputs_figures,
        )
        outputs.update(rq_out)

    if stage in {"model", "all"}:
        model_out = run_modeling(
            processed_csv=processed_path,
            outputs_models=paths.outputs_models,
            outputs_tables=paths.outputs_tables,
        )
        outputs.update(model_out)

    if stage in {"report", "all"}:
        report_path = generate_text_report(
            tables_dir=paths.outputs_tables,
            models_dir=paths.outputs_models,
            reports_dir=paths.reports,
        )
        outputs["report"] = str(report_path)

    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AIEduYouth pipeline")
    parser.add_argument(
        "--stage",
        choices=["download", "prepare", "analyze", "model", "report", "all"],
        default="all",
        help="Pipeline stage to run",
    )
    parser.add_argument(
        "--project-root",
        default=None,
        help="Optional project root path override",
    )
    return parser
