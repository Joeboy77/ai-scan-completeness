"""Loading HoF-Bench detections into sets of found flaws per scan."""
import csv
from collections import defaultdict
from pathlib import Path

RAW = Path("data/raw/HoF-Bench")
DEV_REPOS = ("curl", "pearweb")  # fixed in the analysis plan, seed 20261229


def load_scans(condition, match="strict"):
    """Returns {repo: {"truth": n_cves, "tasks": [task_ids],
                     "scans": {(model, run): set(task_ids)}}}."""
    # strict: the judge said "match". lenient: "match" or "partial" (check 9b).
    # In HoF-Bench, partial_detected marks a "partial" verdict only, without the
    # full matches, so the lenient set is the union of the two columns.
    if match not in ("strict", "lenient"):
        raise ValueError(f"match must be 'strict' or 'lenient', not {match!r}")
    path = RAW / "results/summaries" / condition / "detection_matrix.csv"
    repos = defaultdict(lambda: {"tasks": set(), "scans": defaultdict(set)})
    with path.open() as f:
        for r in csv.DictReader(f):
            rep = repos[r["repo_id"]]
            rep["tasks"].add(r["task_id"])
            key = (r["model"], int(r["detector_pass"]))
            rep["scans"][key]  # make sure every scan exists, even if empty
            if r["strict_detected"] == "1" or (match == "lenient" and r["partial_detected"] == "1"):
                rep["scans"][key].add(r["task_id"])
    return {name: {"truth": len(v["tasks"]), "tasks": sorted(v["tasks"]),
                   "scans": dict(v["scans"])}
            for name, v in repos.items()}
