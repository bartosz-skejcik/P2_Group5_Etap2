from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aieduyouth.pipeline import build_parser, run_stage
from aieduyouth.utils.logging_utils import setup_logging


if __name__ == "__main__":
    setup_logging(verbose=False)
    parser = build_parser()
    args = parser.parse_args()
    root = Path(args.project_root) if args.project_root else None
    outputs = run_stage(args.stage, root)
    print(json.dumps(outputs, indent=2))
