from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aieduyouth.pipeline import run_stage
from aieduyouth.utils.logging_utils import setup_logging


if __name__ == "__main__":
    setup_logging(verbose=False)
    outputs = {}
    outputs.update(run_stage("download"))
    outputs.update(run_stage("prepare"))
    outputs.update(run_stage("analyze"))
    outputs.update(run_stage("model"))
    outputs.update(run_stage("report"))
    print(json.dumps(outputs, indent=2))
