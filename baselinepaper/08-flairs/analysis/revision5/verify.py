"""Check reported results, embedded files, private score receipts and blind artifacts."""
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
CONTROL = Path("baselinepaper/experiments/controls")
MIX = Path("src/model/all_t32_benign/experiments/mix10_evaluation")
WORK = Path("src/runs/reviewer-tests/controls_1221")


def check_inputs():
    audit = json.loads((CONTROL / "audit.json").read_text())
    for kind in ("benign", "gridsybil", "dosrandom"):
        name = "test_" + kind
        ids = np.load(Path("baselinepaper/experiments/cache") / name / "window_id.npy")
        assert hashlib.sha256(ids).hexdigest() == audit["population"][name]["order"]
    for seed in range(3):
        for key, value in audit[f"receipt{seed}"].items():
            assert hashlib.sha256((WORK / f"seed{seed}" / key).read_bytes()).hexdigest() == value


def check_tables():
    paper = (PAPER / "main.tex").read_text()
    df = pd.read_csv(HERE / "controls.csv").set_index("name")
    assert len(df) == 19
    for contrast in ["common_clean/mse minus common_mixed/mse", "prefix5/mse minus prefix64/mse"]:
        v = df.loc[contrast]
        assert f"{v.lo:.3f}" in paper and f"{v.hi:.3f}" in paper
    v = df.loc["common_supervised/mse minus common_mixed/mse"]
    assert v.lo < 0 < v.hi
    b = pd.read_csv(HERE / "banks.csv")
    assert len(b) == 24
    for v in b[b.name == "mixed/clean minus mixed/mixed"].itertuples():
        assert f"[{v.lo:.3f}, {v.hi:.3f}]" in paper
    f = pd.read_csv(HERE / "folds.csv").set_index(["attack", "score"])
    assert len(f) == 12 and f.within_fpr.max() <= .01 and f.pooled_fpr.max() <= .01
    assert f.loc[("DoSRandom", "length_start"), "within_recall"] == 0
    for key in ("within_recall", "pooled_recall"):
        assert round(f.loc[("DoSRandom", "length_start+oc_convae"), key], 3) == .987
    t = pd.read_csv(HERE / "transfer.csv").groupby(["regime", "benign"]).auroc
    assert len(t) == 4
    for group in [("original", 45448), ("original", 60142), ("fixed", 60142)]:
        assert f"{t.mean()[group]:.3f}" in paper
    assert f"{t.std()['fixed', 60142]:.3f}" in paper
    s = pd.read_csv(HERE / "singleton.csv")
    for v in [*s.rate, s.lo[0], s.hi[0]]:
        assert f"{100*v:.2f}" in paper


def check_artifacts():
    html = (PAPER / "supplement.html").read_text()
    forbidden = re.compile(rb"bibek|ayesha|jaimes|florida polytechnic|roadfm|/Users/|962b76a|mailto:|@gmail|hf_[a-z0-9]{25}", re.I)
    assert not forbidden.search(html.encode())
    files = re.findall(r'download="([^"]+)" href="data:text/csv;base64,([^"]+)"', html)
    assert len(set(name for name, _ in files)) == len(files) == 12
    for name, text in files:
        buf = base64.b64decode(text, validate=True)
        assert not forbidden.search(buf)
        assert buf == next((d / name).read_bytes() for d in (HERE, MIX, CONTROL) if (d / name).exists())
    with ZipFile(PAPER / "flairs-overleaf.zip") as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            assert archive.read(name) == (PAPER / name).read_bytes()
            assert not forbidden.search(archive.read(name))
    pdf = PAPER / "submission.pdf"
    text = subprocess.check_output(["pdftotext", "-layout", pdf, "-"])
    info = subprocess.check_output(["pdfinfo", pdf])
    assert not forbidden.search(text + info + pdf.read_bytes()) and b"??" not in text
    assert re.search(rb"Author:\s+Anonymous\n", info)
    pages = text.strip().split(b"\f")
    assert len(pages) == 7 and b"Conclusion" in pages[5] and b"References" in pages[5]
    assert all(line.split()[-5] == b"yes" and b"Type 3" not in line
               for line in subprocess.check_output(["pdffonts", pdf]).splitlines()[2:])


if __name__ == "__main__":
    check_inputs()
    check_tables()
    check_artifacts()
    print("Input order, receipts, statistical reporting, anonymous PDF, source ZIP and 12 CSVs verified.")
