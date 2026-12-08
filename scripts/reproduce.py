#!/usr/bin/env python3
"""Regenerate numerical results and figures, and run the model tests."""

from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, str(root / "scripts/run_experiments.py"), *sys.argv[1:]],
        cwd=root,
        check=True,
    )
