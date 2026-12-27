"""Run the focused checks in a temporary copy, preserving recorded outputs."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    node = shutil.which("node")
    if not node:
        raise SystemExit("Node.js is required for the saved-explorer check; install Node.js 24 and rerun.")
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "MPLBACKEND": "Agg"})
    commands = [
        [sys.executable, "research/report_policy_study.py", "--check-only"],
        [sys.executable, "research/verify_policy_audit.py"],
        [sys.executable, "research/verify_ambiguity_certificate.py"],
        [node, "research/verify_policy_explorer.cjs"],
    ]
    with tempfile.TemporaryDirectory(prefix="craft-reproduction-") as temporary:
        working = Path(temporary)
        for folder in ["research", "data", "results", "explorer"]:
            shutil.copytree(ROOT / folder, working / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for command in commands:
            print("Running:", " ".join(command[1:]), flush=True)
            subprocess.run(command, cwd=working, env=environment, check=True, timeout=300)
    print("All four focused verification stages passed. Supplied outputs were not changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
