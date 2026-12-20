"""Verify clean T32 window AUROCs from saved scores and export aggregate inputs."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from .timesnet.evaluate import ATTACK_CODES


class CleanReport:
    """Check raw scores and checkpoint provenance for the three clean seeds."""

    def __init__(self, root: Path = Path("src/runs")) -> None:
        self.train = root / "pretraining/all/T32_benign"
        self.evals = root / "evaluation/all/T32_benign"
        self.metadata = hashlib.sha256(
            Path("src/data/encoder_input/all/T32_benign/metadata.json").read_bytes()
        ).hexdigest()

    @staticmethod
    def scores(path: Path) -> dict[str, np.ndarray]:
        """Load only the public report's score columns into memory."""
        with np.load(path) as data:
            columns = {k: data[k] for k in ("knn_k5", "knn_k10", "knn_k20", "mahalanobis", "recon")}
            columns["length_only"] = -data["n_real_rows"].astype(float)
        return columns

    def verify(self, seed: int, control: bool) -> list[dict]:
        """Validate all-window AUROCs, using benign and attack split membership."""
        name = f"model-t32b-seed{seed}"
        train = self.train / name
        alternative = self.train / "vertex" / name
        if alternative.exists():
            train = alternative
        results = self.evals / (name + ("-random-init" if control else ""))
        report = json.loads((results / "summary.json").read_text())
        summary = json.loads((train / "summary.json").read_text())
        if not (
            report["seed"] == summary["seed"] == seed
            and report["random_init"] == control
            and not report["smoke"]
            and not summary["short"]
            and summary["real_updates"] == summary["steps"] == summary["planned_updates"] == 37220
            and report["events"]["labels_read_after_scores"]
            and report["metadata_check"]["metadata_sha256"] == self.metadata
            and not report["metadata_check"]["problems"]
            and report["checkpoint"]["sha256"] == hashlib.sha256((train / "best.pt").read_bytes()).hexdigest()
        ):
            raise ValueError(f"Run verification failed in {results}")
        benign = self.scores(results / "scores/test.npz")
        rows = []
        for split in ATTACK_CODES:
            attack = self.scores(results / "scores" / f"{split}.npz")
            for method, negatives in benign.items():
                positives = attack[method]
                target = np.r_[np.zeros(len(negatives)), np.ones(len(positives))]
                value = float(roc_auc_score(target, np.r_[negatives, positives]))
                recorded = report["metrics"][split]["window"][method]["all"]
                if (
                    abs(recorded["auroc"] - value) > 1e-9
                    or len(negatives) != recorded["n_benign"]
                    or len(positives) != recorded["n_attack"]
                ):
                    raise ValueError(f"Score mismatch in {results}, {split}, {method}")
                rows.append(
                    dict(
                        seed=seed,
                        encoder="random" if control else "trained",
                        attack=split[5:],
                        score=method,
                        auroc=value,
                        benign=len(negatives),
                        attacks=len(positives),
                    )
                )
        return rows

    def export(self, output: Path) -> None:
        """Write only aggregate numbers after every verification succeeds."""
        rows = [row for seed in range(3) for control in (False, True) for row in self.verify(seed, control)]
        with output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    CleanReport().export(Path(__file__).with_name("clean_t32_auroc.csv"))
