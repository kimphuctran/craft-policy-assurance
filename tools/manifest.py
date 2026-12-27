"""Build or check the public repository's file inventory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "PUBLIC_MANIFEST.json"
EXCLUDE_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache", "node_modules", "review", "private", "manuscript"}
EXCLUDE_FILES = {"PUBLIC_MANIFEST.json", ".DS_Store", "Thumbs.db"}


def included_files():
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if not path.is_file() or any(part in EXCLUDE_DIRS for part in relative.parts):
            continue
        if path.name in EXCLUDE_FILES or path.suffix in {".pyc", ".pyo", ".log"}:
            continue
        yield path


def inventory():
    return [{"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in included_files()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare all included files with the saved manifest without writing.")
    args = parser.parse_args()
    actual = inventory()
    if args.check:
        expected = json.loads(DESTINATION.read_text())["files"]
        old = {row["path"]: row for row in expected}
        new = {row["path"]: row for row in actual}
        missing = sorted(old.keys() - new.keys())
        additional = sorted(new.keys() - old.keys())
        changed = sorted(name for name in old.keys() & new.keys() if old[name] != new[name])
        result = {"passed": not (missing or additional or changed), "files": len(actual),
                  "missing": missing, "additional": additional, "changed": changed}
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    result = {"project": "CRAFT: policy-aware risk assurance", "date": "2026-12-27",
              "scope": "Public source, data, results, figures and documentation. Excludes Git internals, local environments, caches, private/generated manuscript material and this manifest.",
              "files": actual}
    DESTINATION.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"files": len(actual), "bytes": sum(row["bytes"] for row in actual)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
