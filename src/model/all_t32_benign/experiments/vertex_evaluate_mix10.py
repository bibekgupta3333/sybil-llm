"""Score one pinned Mix10 checkpoint and its controls on a Vertex Spot GPU.

The launcher runs this file with the bucket, JSON plan and vertex_worker.py
source. The same evaluation package is used for the clean and mixed runs.
"""

import dataclasses
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch


class GpuCosine:
    """Use the existing bank selection and validate GPU search against CPU search."""

    @staticmethod
    def install(scoring):
        original = scoring.KNNScorer.score

        def search(scorer, z, chunk=512):
            bank = torch.from_numpy(scorer.bank).cuda()
            parts = []
            for start in range(0, len(z), chunk):
                query = torch.from_numpy(scorer._unit(z[start : start + chunk])).cuda()
                parts.append((query @ bank.T).topk(max(scorer.k_values), sorted=True).values.cpu().numpy())
            top = np.concatenate(parts).astype(np.float64)
            scores = {k: 1 - top[:, :k].mean(axis=1) for k in scorer.k_values}
            sample = np.linspace(0, len(z) - 1, 16, dtype=int)
            for k, expected in original(scorer, z[sample]).items():
                np.testing.assert_allclose(scores[k][sample], expected, atol=2e-6, rtol=0)
            return scores

        torch.backends.cuda.matmul.allow_tf32 = False
        scoring.KNNScorer.score = search


class MixedEvaluation:
    """Use only verified input archives, checkpoints and complete job outputs."""

    def __init__(self, bucket, plan, source):
        namespace = {"__name__": "vertex_worker"}
        exec(source, namespace)
        self.plan = plan
        self.seed = plan["seed"]
        self.attack = plan["attack"]
        self.name = f"model-t32m10-{self.attack}-seed{self.seed}"
        self.worker = namespace["VertexWorker"](bucket, self.name, self.seed, "trained", plan["checkpoint"])
        self.data = Path("inputs") / ("T32_mix10_" + self.attack)
        self.root = plan["prefix"] + "/" + self.name

    def stage(self):
        """Restore the run using its immutable snapshot and the matching cache."""
        if "A100" not in torch.cuda.get_device_name():
            raise RuntimeError("Expected A100")
        os.chdir(tempfile.mkdtemp(prefix="t32mix-"))
        sys.path.insert(0, os.getcwd())
        self.worker.stage("code.tgz", self.plan["code"], ".")
        for key, folder in [("features", self.data), ("eval", self.data), ("reference", "reference")]:
            sha = self.plan[key]
            self.worker.stage(sha + ".tgz", sha, str(folder))
        self.worker.run.mkdir(parents=True)
        for filename, sha in self.plan["files"].items():
            dst = self.worker.run / filename
            self.worker.bucket.blob(self.plan["path"] + filename).download_to_filename(str(dst))
            if hashlib.sha256(dst.read_bytes()).hexdigest() != sha:
                raise ValueError(filename)
        config = json.loads((self.worker.run / "config.json").read_text())
        source = json.loads((self.worker.run / "source.json").read_text())
        if config["seed"] != self.seed or source["input_sha256"] != self.plan["features"] or source["job"] != self.name:
            raise ValueError("Wrong run")
        self.benign = json.loads(Path("reference/benign.json").read_text())
        ids = json.loads((self.data / "train/ids.json").read_text())
        index = {key: i for i, key in enumerate(ids)}
        if len(index) != len(ids) or len(set(self.benign)) != 502773 or len(ids) != 558637:
            raise ValueError("Unexpected reference population")
        self.rows = np.array([index[key] for key in self.benign])

    def diagnostic(self, ev, settings, output):
        """Cross the encoder and bank on identical queries with both banks of size 200k."""
        for model, folder in [("mixed", self.worker.run), ("clean", Path("reference") / f"clean{self.seed}")]:
            evaluation = ev.Evaluation(dataclasses.replace(settings, run_dir=str(folder)), ev.DataAccess.from_package())
            config, net, scale, info = evaluation._build()
            scorer = ev.FrozenScorer(
                net.cuda(), ev.ReconMasker(config), scale.to(evaluation.device), settings, evaluation.device
            )
            firewall = evaluation.access.make_firewall()

            def embed(split):
                x, mask, ids, complete = evaluation._load(split, firewall)
                if not complete:
                    raise ValueError("Truncated split")
                return ids, scorer.run(split, x, mask, recon=False)["z"]

            ids, z = embed("train")
            if not np.array_equal(ids[self.rows], self.benign):
                raise ValueError("Misaligned benign training IDs")
            banks = {
                label: ev.scoring.KNNScorer((5,), 200000, self.seed).fit(features)
                for label, features in (("clean", z[self.rows]), ("mixed", z))
            }
            del z, ids
            for split in ["test", "test_" + self.attack]:
                ids, queries = embed(split)
                scores = {k: bank.score(queries)[5] for k, bank in banks.items()}
                with np.load(output / "scores" / (split + ".npz")) as original:
                    np.testing.assert_array_equal(ids, original["ids"])
                    if model == "mixed":
                        np.testing.assert_allclose(scores["mixed"], original["knn_k5"], atol=2e-6, rtol=0)
                np.savez_compressed(output / f"{model}_{split}.npz", **scores)
            print(self.name, model, "bank comparison complete", flush=True)

    def run(self):
        """Save each result bundle to Cloud Storage before publishing its receipt."""
        if self.worker.bucket.blob(self.root + "/done.json").exists():
            return
        self.stage()
        from src.model.all_t32_benign.timesnet import evaluate as ev

        GpuCosine.install(ev.scoring)
        for random in [False, True]:
            name = self.name + ("-random-init" if random else "")
            out = Path("evaluations") / name
            obj = self.worker.bucket.blob(self.root + "/" + name + ".sha256")
            if obj.exists():
                continue
            settings = ev.EvalSettings(
                run_dir=str(self.worker.run),
                data_dir=str(self.data),
                cache_dir=str(self.data),
                seed=self.seed,
                out_dir=str(out),
                device="cuda",
                random_init=random,
                val_attack_codes=(ev.ATTACK_CODES["test_" + self.attack],),
            )
            log = logging.FileHandler(name + ".log")
            logging.getLogger().addHandler(log)
            report = ev.Evaluation(settings, ev.DataAccess.from_package()).run()
            if report["metadata_check"]["problems"] or not report["events"]["labels_read_after_scores"]:
                raise ValueError("Evaluation audit failed")
            logging.getLogger().removeHandler(log)
            log.close()
            Path(name + ".log").rename(out / "evaluate.log")
            (out / "vertex_plan.json").write_text(json.dumps(self.plan))
            archive = name + ".tgz"
            if not random:
                subprocess.run(["tar", "-czf", archive, "-C", str(out), "."], check=True)
                backup = self.worker.bucket.blob(self.root + "/before-refit.tgz")
                backup.upload_from_filename(archive)
                print(name, "primary scores saved", flush=True)
                self.diagnostic(ev, settings, out)
            subprocess.run(["tar", "-czf", archive, "-C", str(out), "."], check=True)
            self.worker.bucket.blob(self.root + "/" + archive).upload_from_filename(archive)
            obj.upload_from_string(hashlib.sha256(Path(archive).read_bytes()).hexdigest())
            print(name, "verified evaluation saved", flush=True)
        self.worker.bucket.blob(self.root + "/done.json").upload_from_string(json.dumps(self.plan))


if __name__ == "__main__":
    if not sys.flags.utf8_mode:
        raise RuntimeError("Run this worker with python -X utf8")
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(2)
    MixedEvaluation(sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]).run()
