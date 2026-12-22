"""Generate one self-contained Vertex Spot specification per paired seed."""
import hashlib
import json
import sys
from pathlib import Path

from prepare import WORK

BOOT = """
import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
from google.cloud import storage
os.chdir(tempfile.mkdtemp())
seed = sys.argv[1]
bucket = storage.Client().bucket(BUCKET)
for name, source in SOURCES.items():
    Path(name).parent.mkdir(exist_ok=True, parents=True)
    Path(name).write_text(source)
for name, digest in INPUTS.items():
    bucket.blob(PREFIX + name).download_to_filename(name)
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
print("Inputs verified", seed, flush=True)
subprocess.run([sys.executable, "-X", "utf8", "-u", "worker.py", seed], check=True)
out = PREFIX + "seed" + seed + "/"
receipt = {}
for path in sorted(Path(".").glob("*.pt")) + [Path(n) for n in ("projection.npy","scores.npz","run.json")]:
    receipt[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    bucket.blob(out + path.name).upload_from_filename(str(path))
bucket.blob(out + "receipt.json").upload_from_string(json.dumps(receipt))
print("Published", seed, len(receipt), flush=True)
"""


def generate(uri):
    bucket, prefix = uri.removeprefix("gs://").strip("/").split("/", 1)
    sources = {"worker.py": Path(__file__).with_name("worker.py").read_text()}
    for name in ("model", "config"):
        path = Path("task/autoencoder_st_t32") / (name + ".py")
        sources[str(path)] = path.read_text()
    inputs = {key: hashlib.sha256((WORK / key).read_bytes()).hexdigest() for key in ("paired.npz", "replay.npz")}
    code = f"BUCKET={bucket!r}\nPREFIX={prefix + '/'!r}\nINPUTS={inputs!r}\nSOURCES={sources!r}\n" + BOOT
    compile(code, "boot", "exec")
    for seed in range(3):
        container = dict(imageUri="us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest",
                         command=["python", "-X", "utf8", "-u", "-c", code], args=[str(seed)],
                         env=[dict(name=k, value="2") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")])
        pool = dict(replicaCount=1, containerSpec=container,
                    diskSpec=dict(bootDiskType="pd-ssd", bootDiskSizeGb=100),
                    machineSpec=dict(machineType="a2-highgpu-1g", acceleratorType="NVIDIA_TESLA_A100", acceleratorCount=1))
        spec = dict(workerPoolSpecs=[pool], scheduling=dict(strategy="SPOT", timeout="3600s", restartJobOnWorkerRestart=True))
        (WORK / f"job{seed}.json").write_text(json.dumps(spec))
    (WORK / "hashes.json").write_text(json.dumps({**inputs, **{
        name: hashlib.sha256(value.encode()).hexdigest() for name, value in sources.items()}}, indent=2))


if __name__ == "__main__":
    generate(sys.argv[1])
