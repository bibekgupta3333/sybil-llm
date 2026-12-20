# Clean T32 on Cloud TPU

Use one Cloud TPU API v6e-1 VM for each of seeds 1 and 2. The quota check on
2026-12-19 returned 16 standard v6e chips in us-east1-d. Availability can vary.
Use the Cloud TPU API because Compute Engine quotas are separate.
See [Google's quota guide](https://docs.cloud.google.com/tpu/docs/quota)
and [PyTorch/XLA](https://docs.pytorch.org/xla/release/r2.8/index.html).

The runner keeps FFT period selection, loss construction, AdamW and checkpoint
state on CPU. Both Inception layers in every TimesBlock run on TPU. Branches
with similar periods share grids, with masking between layers. Transfers and
XLA compilation may dominate. CPU parity tests cover all 16 periods and gradients.
On 2026-12-19 a single v5litepod-1 in us-central1-a with v5e-ubuntu-2204 and Python 3.10.12 passed preflight and completed initial optimizer updates. Steady-state performance remains unverified. Keep the device and software version in reported
comparisons with the original CUDA seed 0. The input split, objectives, T32,
batch size 256 and training horizon stay fixed. Each new run starts from scratch.
The paused MPS seed 1 is separate.

## Prepare a private workspace

Run the following from the repository root on the Mac. The archive contains
only code and dependency pins. Keep its checksum and the source revision
with the downloaded runs since the archive excludes Git metadata.

```bash
export PROJECT="YOUR_PROJECT_ID"
export ZONE=us-east1-d
export SEED=1
export VM=t32-seed-$SEED
tar -czf /tmp/t32-code.tar.gz requirements/tpu.txt src/__init__.py src/model/__init__.py \
  src/model/all_t32_benign/__init__.py src/model/all_t32_benign/tpu.sh \
  src/model/all_t32_benign/timesnet/*.py src/pipeline/all_t32_benign/{__init__,cache}.py
git rev-parse HEAD
shasum -a 256 /tmp/t32-code.tar.gz
```

Set PROJECT explicitly to the intended billing project before creating anything.
The following commands create a billable VM and copy the existing private input
and cache (~5 GiB) to that VM. Use only a trusted project. Run the benchmark
on seed 1 first. Repeat with SEED=2 and the corresponding VM name for parallel work.

```bash
gcloud compute tpus tpu-vm create "$VM" --project="$PROJECT" --zone="$ZONE" \
  --accelerator-type=v6e-1 --version=v6e-ubuntu-2404
gcloud compute tpus tpu-vm scp --project="$PROJECT" --zone="$ZONE" /tmp/t32-code.tar.gz "$VM:~/"
gcloud compute tpus tpu-vm scp --project="$PROJECT" --zone="$ZONE" --recurse \
  src/data/encoder_input/all/T32_benign "$VM:~/t32-input"
gcloud compute tpus tpu-vm scp --project="$PROJECT" --zone="$ZONE" --recurse \
  src/data/cache/all/T32_benign "$VM:~/t32-cache"
gcloud compute tpus tpu-vm ssh "$VM" --project="$PROJECT" --zone="$ZONE"
```

## On the VM

Use a new workspace. The Python environment is separate from CUDA training.

```bash
mkdir ~/t32 && cd ~/t32
tar -xzf ~/t32-code.tar.gz
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/tpu.txt
python -m pip check
export T32_INPUT="$HOME/t32-input" T32_CACHE="$HOME/t32-cache"
test -f "$T32_INPUT/metadata.json" && test -f "$T32_CACHE/train/manifest.json"
export SEED=1  # use 2 on the second VM
bash src/model/all_t32_benign/tpu.sh benchmark "$SEED"
```

The benchmark trains on two shards for two short epochs, times epoch two, and
smoke-tests evaluation. Discard its scores. The time estimate assumes similar
length distributions and steady throughput on all shards. At 1 second/update,
37,220 updates take 10.34 hours per seed plus setup, validation and evaluation.
Two concurrent runs take the slower run's wall time. Quota gives no speed guarantee.

After a successful benchmark run the full job in a persistent terminal.
On reconnect, restore the working directory, environment and seed.

```bash
bash src/model/all_t32_benign/tpu.sh train "$SEED"
```

Use `resume` in place of `train` for an interrupted TPU run with last.pt,
or `eval` for evaluation alone. The full runner evaluates both best.pt and
random initialization with the same evaluation seed. Each seed has a separate
model-t32b-tpu-seedN directory. If evaluation fails partway, preserve the
incomplete directory before retrying. Keep the VM until the outputs are verified.

## Download and release from the Mac

```bash
mkdir -p "t32-results-$SEED"
gcloud compute tpus tpu-vm scp --project="$PROJECT" --zone="$ZONE" --recurse \
  "$VM:~/t32/src/runs" "t32-results-$SEED/"
```

Verify the full training summary, config, env, best.pt, last.pt, and both evaluation
summaries and scores. VM deletion removes any remaining local files on the VM.
Idle resources can continue to incur charges.

```bash
gcloud compute tpus tpu-vm delete "$VM" --project="$PROJECT" --zone="$ZONE"
```
