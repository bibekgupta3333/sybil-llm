"""Merges the audit parts (``parts/*.json``) into ``results.json`` with provenance.

Run order: ``ghost_audit.py`` -> ``nearcopy_audit.py`` -> ``link_start_audit.py`` -> ``score_audit.py`` -> this script.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import subprocess

import numpy as np

import audit_lib as lib

PARTS = ("ghost", "f14", "link_start", "scores")


def provenance() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=lib.REPO, capture_output=True, text=True).stdout.strip()

    return {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "read_only_inputs": ["data/VeReMi-Dataset", "src/data/prepared_data", "src/data/encoder_input", "score files"],
        "ground_truth_cache": lib.DEFAULT_CACHE,
    }


def main() -> None:
    out = {"provenance": provenance()}
    for name in PARTS:
        path = os.path.join(lib.PARTS_DIR, f"{name}.json")
        if os.path.exists(path):
            with open(path) as handle:
                out[name] = json.load(handle)
    lib.write_json(os.path.join(lib.AUDIT_DIR, "results.json"), out)
    print("wrote results.json with", [k for k in out if k != "provenance"])


if __name__ == "__main__":
    main()
