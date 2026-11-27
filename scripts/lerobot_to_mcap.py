# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pyarrow", "av", "protobuf", "mcap", "mcap-protobuf-support", "tyro"]
# ///
"""Convert a LeRobot v2.1 or v3.0 dataset into ABC-style MCAP episodes.

Thin CLI over abc_minimal/lerobot_to_mcap.py; runs standalone via `uv run`
(no torch or lerobot install needed). The output reads back with
scripts/export_mcap.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tyro

from abc_minimal.lerobot_to_mcap import LeRobotToMcapConfig, main

if __name__ == "__main__":
    main(tyro.cli(LeRobotToMcapConfig))
