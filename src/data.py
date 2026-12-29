"""Loading HoF-Bench detections into sets of found flaws per scan."""
import csv
from collections import defaultdict
from pathlib import Path

RAW = Path("data/raw/HoF-Bench")
DEV_REPOS = ("curl", "pearweb")  # fixed in the analysis plan, seed 20261229


def load_scans(condition, match="strict"):
    """Returns {repo: {"truth": n_cves, "tasks": [task_ids],
                     "scans": {(model, run): set(task_ids)}}}."""
    col = {"strict": "strict_detected", "partial": "partial_detected"}[match]
    path = RAW / "results/summaries" / condition / "detection_matrix.csv"
    repos = defaultdict(lambda: {"tasks": set(), "scans": defaultdict(set)})
    with path.open() as f:
        for r in csv.DictReader(f):
            rep = repos[r["repo_id"]]
            rep["tasks"].add(r["task_id"])
            key = (r["model"], int(r["detector_pass"]))
            rep["scans"][key]  # make sure every scan exists, even if empty
            if r[col] == "1":
                rep["scans"][key].add(r["task_id"])
    return {name: {"truth": len(v["tasks"]), "tasks": sorted(v["tasks"]),
                   "scans": dict(v["scans"])}
            for name, v in repos.items()}
