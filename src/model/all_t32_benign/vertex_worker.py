"""Vertex Spot worker for clean or Mix10 TimesNet training and clean evaluation."""

import hashlib
import json
import logging
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import torch
from google.cloud import storage


class BenchmarkRestart(Exception):
    """Exercise recovery once after the first benchmark epoch."""


class VertexWorker:
    """Keep training on local disk and publish complete epoch snapshots to GCS."""

    def __init__(self, bucket, name, seed, mode, revision, input_sha=None, updates=37220):
        self.bucket = storage.Client().bucket(bucket)
        self.name = name
        self.seed = int(seed)
        if mode not in ("benchmark", "clean", "trained", "random", "mix10") or self.seed not in (1, 2):
            raise ValueError("Unexpected mode or seed")
        self.input_sha = input_sha
        self.input_dir = "inputs"
        self.updates = int(updates)
        if mode == "mix10" and (not input_sha or self.updates <= 0):
            raise ValueError("Mix10 needs a pinned input and planned update count")
        self.mode = mode
        self.benchmark = mode == "benchmark"
        self.revision = revision
        self.run = Path("runs") / name

    def stage(self, filename, sha, directory):
        """Verify the submitted archive before extracting it in a new directory."""
        self.bucket.blob("input/" + filename).download_to_filename(filename)
        with open(filename, "rb") as stream:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1048576), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != sha:
            raise RuntimeError("Archive mismatch for " + filename)
        Path(directory).mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xzf", filename, "-C", directory], check=True)

    def publish(self):
        """Write a manifest last so an interruption cannot select a partial snapshot."""
        import uuid

        prefix = f"jobs/{self.name}/{uuid.uuid4().hex}/"
        files = {}
        for path in sorted(self.run.iterdir()):
            if path.is_file() and not path.name.endswith(".tmp"):
                self.bucket.blob(prefix + path.name).upload_from_filename(str(path))
                files[path.name] = prefix + path.name
        self.bucket.blob(f"jobs/{self.name}/latest.json").upload_from_string(json.dumps(files))

    def restore(self):
        """Restore a complete remote checkpoint, including training history."""
        latest = self.bucket.blob(f"jobs/{self.name}/latest.json")
        if not latest.exists():
            return False
        self.run.mkdir(parents=True, exist_ok=True)
        for filename, key in json.loads(latest.download_as_bytes()).items():
            if Path(filename).name != filename or not key.startswith(f"jobs/{self.name}/"):
                raise ValueError("Unexpected checkpoint key")
            self.bucket.blob(key).download_to_filename(str(self.run / filename))
        return True

    def run_training(self):
        """Use the same CLI settings as the CUDA clean run and retain device RNG."""
        from src.model.all_t32_benign.timesnet.train import RunLog, T32Trainer, TrainCommand, parse_args

        worker = self

        class SpotTrainer(T32Trainer):
            def _save(self, name):
                super()._save(name)
                if name == "last.pt":
                    torch.save(torch.cuda.get_rng_state(), self.run_dir / "cuda_rng.pt")
                    worker.publish()
                    if worker.benchmark and self.epoch == 1:
                        raise BenchmarkRestart

            def _load(self, path):
                super()._load(path)
                torch.cuda.set_rng_state(
                    torch.load(self.run_dir / "cuda_rng.pt", map_location="cpu", weights_only=True)
                )

        args = [
            "--device",
            "cuda",
            "--no-resource-guard",
            "--seed",
            str(self.seed),
            "--runs-dir",
            "runs",
            "--run-id",
            self.name,
            "--data-dir",
            self.input_dir,
            "--cache-dir",
            self.input_dir,
        ]
        if self.benchmark:
            args += ["--short", "--short-shards", "2", "--max-epochs", "2"]
        else:
            args += ["--max-hours", "72"]
        settings, folder, _ = TrainCommand(parse_args(args)).settings()
        for attempt in range(2):
            resume = self.restore()
            if resume:
                saved = json.loads((folder / "config.json").read_text())
                if saved["seed"] != self.seed or saved["short"] != self.benchmark:
                    raise RuntimeError("Checkpoint belongs to a different seed or training mode")
                if (
                    self.input_sha
                    and json.loads((folder / "source.json").read_text())["input_sha256"] != self.input_sha
                ):
                    raise RuntimeError("Checkpoint belongs to a different input archive")
                if (folder / "summary.json").exists():
                    break
            trainer = SpotTrainer(settings, folder, resume=resume)
            if self.mode == "mix10" and trainer.total_steps != self.updates:
                raise RuntimeError(f"Unexpected Mix10 schedule: {trainer.total_steps} vs {self.updates}")
            if not resume:
                (folder / "source.json").write_text(
                    json.dumps(
                        {
                            "base_commit": self.revision,
                            "job": self.name,
                            "input_sha256": self.input_sha,
                            "code_sha256": hashlib.sha256(Path("code.tgz").read_bytes()).hexdigest(),
                        }
                    )
                )
            try:
                with RunLog(folder / "train.log"):
                    trainer.run()
                    if resume and not (folder / "summary.json").exists() and trainer.finished_reason():
                        reason = "early_stopping" if trainer.bad_epochs >= settings.patience else "max_epochs"
                        trainer._write_summary(reason)
                break
            except BenchmarkRestart:
                if attempt:
                    raise
                print("Restoring benchmark from GCS", flush=True)
        summary = json.loads((folder / "summary.json").read_text())
        if (
            summary["real_updates"] != summary["steps"]
            or summary["epochs_run"] < 2
            or summary["stop_reason"] not in ("early_stopping", "max_epochs")
            or (not self.benchmark and summary["planned_updates"] != self.updates)
            or (summary["stop_reason"] == "max_epochs" and summary["steps"] != summary["planned_updates"])
        ):
            raise RuntimeError(str(summary))
        if self.benchmark:
            rows = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
            print(
                "Resumed epoch mean seconds/update",
                statistics.mean(row["step_seconds"] for row in rows if row["epoch"] == 1),
                flush=True,
            )
        self.publish()
        print(summary, flush=True)

    def evaluate(self):
        """Run a full evaluation and publish its manifest only after every output is stored."""
        from src.model.all_t32_benign.timesnet.evaluate import main

        self.stage("eval-input.tgz", "d128ccb738ee70fe7c1ced4be41711777231c465cf7cc63d74ee04fa9123b8b3", "inputs")
        manifest = json.loads(self.bucket.blob(f"jobs/{self.name}/latest.json").download_as_bytes())
        self.run.mkdir(parents=True)
        for filename in ("config.json", "env.json", "best.pt", "summary.json"):
            key = manifest[filename]
            if not key.startswith(f"jobs/{self.name}/") or ".." in key or Path(key).name != filename:
                raise ValueError("Unexpected snapshot path")
            self.bucket.blob(key).download_to_filename(str(self.run / filename))
        summary = json.loads((self.run / "summary.json").read_text())
        if summary["real_updates"] != 37220 or summary["seed"] != self.seed or summary["short"]:
            raise ValueError("Incomplete clean run")
        if hashlib.sha256((self.run / "best.pt").read_bytes()).hexdigest() != self.revision:
            raise ValueError("Unexpected checkpoint hash")
        output = Path("evaluations") / (self.name + ("-random-init" if self.mode == "random" else ""))
        args = [
            "--run",
            str(self.run),
            "--device",
            "cuda",
            "--data-dir",
            "inputs",
            "--cache-dir",
            "inputs",
            "--seed",
            str(self.seed),
            "--out",
            str(output),
        ]
        if self.mode == "random":
            args.append("--random-init")
        main(args)
        hashes = {}
        for path in sorted(output.rglob("*")):
            if path.is_file():
                relative = str(path.relative_to(output))
                hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
                self.bucket.blob(str(path)).upload_from_filename(str(path))
        self.bucket.blob(f"{output}/hashes.json").upload_from_string(json.dumps(hashes))

    def execute(self):
        """Fail before downloading data when the requested accelerator is absent."""
        print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
        if "A100" not in torch.cuda.get_device_name(0):
            raise RuntimeError("Expected A100")
        os.chdir(tempfile.mkdtemp(prefix="clean-t32-"))
        sys.path.insert(0, os.getcwd())
        self.stage("code.tgz", "88d3e443087993661836b74779db6cadec8ccb82fc6a9b62f9bfc8e8129bd2c0", ".")
        if self.mode == "mix10":
            from src.model.all_t32_benign.timesnet import train

            attack = self.name.split("-")[2]
            self.input_dir = f"inputs/T32_mix10_{attack}"
            self.stage(self.input_sha + ".tgz", self.input_sha, self.input_dir)
            mix = json.loads((Path(self.input_dir) / "metadata.json").read_text())["mix"]
            if mix["attack"] != attack or mix["frac"] != 0.1:
                raise ValueError("Unexpected Mix10 input")
            train.DATA_SELECTION_NOTE = (
                f"Train and validation contain 10% {attack} windows. No attack labels enter pretraining."
            )
        else:
            self.stage("features.tgz", "c016da42c346885e35fedfcef34cee833e8470cfc04faa3c678e0f7c57c55812", "inputs")
        if self.mode in ("trained", "random"):
            self.evaluate()
        else:
            self.run_training()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    VertexWorker(*sys.argv[1:]).execute()
