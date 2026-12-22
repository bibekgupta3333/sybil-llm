"""Check evidence against the original FLAIRS table rows and operating points."""

from pathlib import Path
import re
import subprocess

here = Path(__file__).resolve().parent
tex = subprocess.check_output(
    ["git", "show", "962b76aa7c3828aade21e5335b57b9f88b37fb1f:baselinepaper/08-flairs/main.tex"],
    cwd=here,
    text=True,
).splitlines()
checks, results = (here / "evidence.txt").read_text().split("\n\n")
diffs = [line.split() for line in checks.splitlines()[1:]]
assert len(diffs) == 16 and all(d[-1] == "True" for d in diffs)
rows = {}
count = 0
for row in results.splitlines()[1:]:
    line, key, mean, sd, *seeds = row.split()
    model, t, attack = key.split("|")
    line, t = int(line), int(t[1:])
    rows[line, model, t, attack] = float(mean)
    if line >= 440 or (line in (337, 340) and t not in (32, 5)):
        continue
    cells = tex[line - 1].split("&")
    if line in (337, 340):
        i = 1 + 2 * ["DataReplay", "DoSRandom", "DoSDisruptive"].index(attack) + (t == 5)
        expected = [mean]
    else:
        i = 2 + [64, 48, 32, 20, 10, 5].index(t)
        expected = [mean, sd]
    assert re.findall(r"0\.\d+", cells[i]) == [f"{float(x):.3f}" for x in expected], row
    count += 1

for line, metric, lo, hi in [
    (440, "oneclass_recall", "0.299", "0.393"),
    (440, "oneclass_FPR", "0.049", "0.052"),
    (491, "unlabelled_recall", "0.044", "0.106"),
]:
    values = [v for (l, m, t, a), v in rows.items() if l == line and m == metric]
    assert f"{min(values):.3f}--{max(values):.3f}" == lo + "--" + hi
    assert lo + "--" + hi in tex[line - 1]
for t, value in [(48, "0.830"), (32, "0.841")]:
    assert f"{rows[441,'supervised_recall',t,'GridSybil']:.3f}" == value and value in tex[440]
print(len(diffs), "notebook values,", count, "table cells, 3 ranges and 2 recalls passed")
