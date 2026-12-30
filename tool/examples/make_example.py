"""Makes scancount/example.csv: made-up scans, not real vulnerabilities.
25 flaws of varied difficulty, many hard; 3 models of different skill, 3 runs each; runs
of one model are correlated (each model has a per-flaw tendency)."""
import csv
from pathlib import Path

import numpy as np

rng = np.random.default_rng(7)
beta = rng.normal(2.4, 1.6, 25)
skill = {"model-a": 0.3, "model-b": -0.4, "model-c": 0.0}
rows = []
for m, th in skill.items():
    tilt = rng.normal(0, 1.0, 25)
    for run in range(1, 4):
        p = 1 / (1 + np.exp(-(th + tilt - beta)))
        hits = [f"flaw-{i + 1:02d}" for i in range(25) if rng.random() < p[i]]
        scan = f"{m}-run{run}"
        rows += [{"scan": scan, "model": m, "finding": h} for h in hits] or [
            {"scan": scan, "model": m, "finding": ""}]
out = Path(__file__).resolve().parents[1] / "scancount" / "example.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["scan", "model", "finding"])
    w.writeheader()
    w.writerows(rows)
print(f"{out}: {len(rows)} rows, {len({r['finding'] for r in rows if r['finding']})} distinct flaws found")
