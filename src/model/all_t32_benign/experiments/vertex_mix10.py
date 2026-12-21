"""Run four full Mix10 workers on a single Vertex Spot A100 for one seed.

Supply this file as the Python command, then bucket, seed, revision, the
JSON map of attack to [archive SHA-256, update count], and vertex_worker.py
source. No controller credentials or HF tokens are passed to the workers.
"""

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


class Mix10Group:
    """Isolate run folders and preserve successful siblings if a worker fails."""

    ATTACKS = ("gridsybil", "datareplay", "dosrandom", "dosdisruptive")

    def __init__(self, bucket, seed, revision, manifest, worker):
        self.inputs = json.loads(manifest)
        if set(self.inputs) != set(self.ATTACKS) or seed not in ("1", "2"):
            raise ValueError("Expected the four Mix10 inputs and seed 1 or 2")
        self.commands = {}
        for attack in self.ATTACKS:
            digest, updates = self.inputs[attack]
            if not re.fullmatch("[a-f0-9]{64}", digest) or not isinstance(updates, int) or updates <= 0:
                raise ValueError(f"Invalid input for {attack}")
            name = f"model-t32m10-{attack}-seed{seed}"
            self.commands[name] = [
                sys.executable,
                "-X",
                "utf8",
                "-u",
                "-c",
                worker,
                bucket,
                name,
                seed,
                "mix10",
                revision,
                digest,
                str(updates),
            ]
        if len({entry[0] for entry in self.inputs.values()}) != 4:
            raise ValueError("Mix10 attacks must use distinct archives")

    @staticmethod
    def _run_one(name, command):
        """Label interleaved log lines without changing the individual run logs."""
        print("Starting", name, flush=True)
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace"
        ) as job:
            for line in job.stdout:
                print(name, line.rstrip(), flush=True)
            return job.wait()

    def run(self):
        """Wait for every process and propagate failures to Vertex."""
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {name: pool.submit(self._run_one, name, command) for name, command in self.commands.items()}
            statuses = {name: job.result() for name, job in jobs.items()}
        print("Worker exit codes", statuses, flush=True)
        if any(statuses.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    Mix10Group(*sys.argv[1:]).run()
