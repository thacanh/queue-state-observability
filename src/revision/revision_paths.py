"""Paths for revision inputs and outputs outside the frozen release tree."""

import os
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
WORKSPACE = Path(os.environ.get("QUEUE_REVISION_WORKSPACE", REPO / "regenerated-revision")).resolve()
INPUTS = WORKSPACE / "inputs"
REPLAYS = WORKSPACE / "replays"
GUARD_RUNS = WORKSPACE / "guard"
GUARD_ANALYSIS = WORKSPACE / "guard_analysis"
SIMULATOR = REPO / "src" / "temporal" / "release"
