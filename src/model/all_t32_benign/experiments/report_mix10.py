"""Audit T32 Mix10 training logs and export the eight training histories."""

import csv
import json
import math
from pathlib import Path

from .vertex_mix10 import Mix10Group


class Mix10Report:
    """Validate per-update logs against the epoch history and final summary."""

    def __init__(self, root: Path = Path("src/runs/pretraining/all")) -> None:
        self.root = root

    def history(self, attack: str, seed: int) -> tuple[str, list[dict]]:
        """Return the input fingerprint and public epoch metrics for a completed run."""
        name = f"model-t32m10-{attack}-seed{seed}"
        folder = self.root / f"T32_mix10_{attack}" / name

        def metadata(key: str) -> dict:
            return json.loads((folder / f"{key}.json").read_text())

        config, env, source, summary = map(metadata, ("config", "env", "source", "summary"))
        if not (
            summary["run_id"] == source["job"] == name
            and summary["seed"] == config["seed"] == seed
            and config["data_dir"].split("/")[-1] == f"T32_mix10_{attack}"
            and config["seq_len"] == 32
            and not env["label_files_opened"]
            and not summary["short"]
            and summary["epochs_run"] == config["max_epochs"] == 20
            and summary["stop_reason"] == "max_epochs"
            and summary["planned_updates"] == summary["steps"] == summary["real_updates"]
        ):
            raise ValueError(f"Unexpected training configuration or incomplete run in {name}")
        rows = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
        if [row["epoch"] for row in rows] != list(range(summary["epochs_run"] + 1)):
            raise ValueError(f"Missing or repeated epoch in {name}")
        # Match T32Trainer._run's checkpoint selection threshold.
        best = rows[1]
        for row in rows[2:]:
            if row["val_joint"] < best["val_joint"] - 1e-4:
                best = row
        if best["epoch"] != summary["best_epoch"] or best["val_joint"] != summary["best_val_joint"]:
            raise ValueError(f"Best validation loss disagrees with summary in {name}")
        count = 0
        with (folder / "steps.jsonl").open() as steps:
            for row in rows:
                for _ in range(row["train_steps"]):
                    update = json.loads(next(steps))
                    count += 1
                    if update["step"] != count or update["epoch"] != row["epoch"] - 1:
                        raise ValueError(f"Out-of-order update {count} in {name}")
                if count != row["step"] or row["train_skipped"]:
                    raise ValueError(f"Inconsistent epoch totals in {name}")
            if next(steps, None) is not None or count != summary["steps"]:
                raise ValueError(f"Update count mismatch in {name}")
        metrics = ("epoch", "step", "train_joint", "train_recon", "val_joint", "val_recon")
        records = []
        for row in rows:
            values = {key: row[key] for key in metrics}
            if not all(math.isfinite(v) for k, v in values.items() if row["epoch"] or not k.startswith("train_")):
                raise ValueError(f"Nonfinite metrics in {name}")
            records.append(dict(attack=attack, seed=seed, **values, selected=row is best))
        return source["input_sha256"], records

    def export(self, path: Path) -> None:
        """Publish only after checking both seeds and all four input archives."""
        rows = []
        inputs = set()
        for attack in Mix10Group.ATTACKS:
            first, one = self.history(attack, 1)
            second, two = self.history(attack, 2)
            if first != second or first in inputs:
                raise ValueError(f"Unexpected input digest for {attack}")
            inputs.add(first)
            rows.extend(one + two)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    Mix10Report().export(Path(__file__).with_name("mix10_training.csv"))
