"""Step 1: check that the HoF-Bench data matches the analysis plan.

Reads the benchmark file and both detection matrices, prints a summary,
and saves it to results/01_data_summary.json.
Run from the repository root:  python scripts/01_check_data.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

RAW = Path("data/raw/HoF-Bench")
OUT = Path("results/01_data_summary.json")
CONDITIONS = ["context", "no-context"]
DEV_REPOS = ["curl", "pearweb"]  # fixed in the analysis plan, seed 20261229


def load_benchmark():
    records = json.loads((RAW / "benchmark/hof_bench_v1.json").read_text())
    repos = {}
    for r in records:
        name = r["repo_url"].rstrip("/").split("/")[-1]
        cves = [d["cve_id"] for d in r["detections"]]
        repos[name] = {"language": r["repo_language"], "cves": len(cves),
                       "cve_years": sorted({c[4:8] for c in cves})}
    return repos


def load_matrix(condition):
    path = RAW / "results/summaries" / condition / "detection_matrix.csv"
    with path.open() as f:
        return list(csv.DictReader(f))


def summarise(rows):
    models = sorted({r["model"] for r in rows})
    tasks = {(r["repo_id"], r["task_id"]) for r in rows}
    runs = defaultdict(set)
    found_by = defaultdict(int)
    for r in rows:
        runs[r["model"]].add(r["detector_pass"])
        if r["strict_detected"] == "1":
            found_by[(r["repo_id"], r["task_id"])] += 1
    per_repo = defaultdict(lambda: {"cves": 0, "found_by_any": 0})
    for repo, task in tasks:
        per_repo[repo]["cves"] += 1
        if found_by[(repo, task)] > 0:
            per_repo[repo]["found_by_any"] += 1
    found = sum(1 for t in tasks if found_by[t] > 0)
    return {
        "rows": len(rows),
        "models": len(models),
        "runs_per_model": sorted({len(v) for v in runs.values()}),
        "cves": len(tasks),
        "found_by_any_run": found,
        "never_found": len(tasks) - found,
        "per_repo": dict(sorted(per_repo.items())),
        "model_names": models,
    }


def main():
    repos = load_benchmark()
    summary = {"benchmark_repos": repos,
               "dev_repos": DEV_REPOS,
               "test_repos": sorted(set(repos) - set(DEV_REPOS)),
               "conditions": {}}
    print(f"Repositories: {len(repos)}, CVEs: {sum(r['cves'] for r in repos.values())}")
    for name, r in sorted(repos.items(), key=lambda x: -x[1]["cves"]):
        print(f"  {name:<11} {r['language']:<11} {r['cves']:>3} CVEs  years {r['cve_years']}")
    for cond in CONDITIONS:
        s = summarise(load_matrix(cond))
        summary["conditions"][cond] = s
        print(f"\nCondition: {cond}")
        print(f"  rows {s['rows']}, models {s['models']}, runs per model {s['runs_per_model']}")
        print(f"  CVEs {s['cves']}, found by at least one run {s['found_by_any_run']}, "
              f"never found {s['never_found']}")
        for repo, v in s["per_repo"].items():
            tag = "dev " if repo in DEV_REPOS else "test"
            print(f"    [{tag}] {repo:<11} found {v['found_by_any']:>2} of {v['cves']:>2}")
    test_cves = sum(repos[r]["cves"] for r in summary["test_repos"])
    print(f"\nDevelopment repos: {DEV_REPOS}; test repos hold {test_cves} CVEs")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
