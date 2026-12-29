"""Step 2: standard estimators on the DEVELOPMENT repositories only.

Runs every baseline in src/estimators.py on every scan plan, scores it
against the known total, and saves:
  results/02_dev_estimates.csv   one row per repository, plan and method
  results/02_dev_summary.csv     averages per method and plan type
  results/02_ratio_calibration.json  median Chao2 error, for the ratio
                                     correction used later on test data

Test repositories are refused: the analysis plan keeps them locked.
Run from the repository root:  python scripts/02_standard_estimators.py
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DEV_REPOS, load_scans  # noqa: E402
from src.estimators import METHODS, frequency_counts  # noqa: E402
from src.plans import build_plans  # noqa: E402
from src.scoring import score  # noqa: E402

OUT = Path("results")
CONDITIONS = ("context", "no-context")


def main():
    rows = []
    for cond in CONDITIONS:
        data = load_scans(cond)
        for repo in DEV_REPOS:
            truth = data[repo]["truth"]
            scans = data[repo]["scans"]
            models = sorted({m for m, _ in scans})
            for ptype, pid, chosen in build_plans(models):
                fc = frequency_counts([scans[c] for c in chosen])
                for name, fn in METHODS.items():
                    r = fn(fc)
                    s = score(r["est"], r["lo"], r["hi"], truth)
                    rows.append({"condition": cond, "repo": repo, "truth": truth,
                                 "plan_type": ptype, "plan_id": pid,
                                 "scans": fc["m"], "found": fc["S"],
                                 "true_completeness": fc["S"] / truth,
                                 "method": name, "est": r["est"],
                                 "lo": r["lo"], "hi": r["hi"], **s})
    OUT.mkdir(exist_ok=True)
    with (OUT / "02_dev_estimates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Average within each repository first, then across repositories,
    # so each repository counts equally (analysis plan, Section 5).
    by_repo = defaultdict(list)
    for r in rows:
        by_repo[(r["condition"], r["plan_type"], r["method"], r["repo"])].append(r)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return statistics.mean(xs) if xs else None

    per_repo = defaultdict(list)
    for (cond, ptype, method, repo), rs in by_repo.items():
        per_repo[(cond, ptype, method)].append({
            "rel_error": mean(r["rel_error"] for r in rs),
            "covered": mean(r["covered"] for r in rs),
            "rel_width": mean(r["rel_width"] for r in rs),
            "true_completeness": mean(r["true_completeness"] for r in rs),
            "n": len(rs)})
    summary = []
    for (cond, ptype, method), reps in sorted(per_repo.items()):
        summary.append({"condition": cond, "plan_type": ptype, "method": method,
                        "plans_per_repo": reps[0]["n"],
                        "true_completeness": mean(x["true_completeness"] for x in reps),
                        "mean_rel_error": mean(x["rel_error"] for x in reps),
                        "coverage_95": mean(x["covered"] for x in reps),
                        "mean_rel_width": mean(x["rel_width"] for x in reps)})
    with (OUT / "02_dev_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # Ratio correction (Briand et al., 2000): median Chao2 relative error
    # per plan type, estimated on development data only.
    calib = {}
    for cond in CONDITIONS:
        for ptype in sorted({r["plan_type"] for r in rows}):
            errs = [r["rel_error"] for r in rows if r["condition"] == cond
                    and r["plan_type"] == ptype and r["method"] == "chao2"
                    and r["rel_error"] is not None]
            calib[f"{cond}|{ptype}"] = statistics.median(errs) if errs else None
    (OUT / "02_ratio_calibration.json").write_text(json.dumps(calib, indent=2))

    # Short printout: the context condition, the main plan types.
    show = ["1 model x 4 scans", "2 models x 2 scans", "4 models x 1 scan",
            "10 models x 1 scan"]
    order = {p: i for i, p in enumerate(show)}
    methods = list(METHODS)
    print(f"Development repositories {DEV_REPOS}; {len(rows)} estimates saved.\n")
    for cond in CONDITIONS:
        print(f"Condition: {cond}")
        print(f"  {'plan':<20} {'plans':>5} {'method':<12} {'actual':>7} "
              f"{'rel.err':>8} {'cover95':>8} {'width':>6}")
        picked = [s for s in summary
                  if s["condition"] == cond and s["plan_type"] in show]
        picked.sort(key=lambda s: (order[s["plan_type"]], methods.index(s["method"])))
        for s in picked:
            fmt = lambda v, p: "  -" if v is None else f"{v:{p}}"
            print(f"  {s['plan_type']:<20} {s['plans_per_repo']:>5} {s['method']:<12} "
                  f"{fmt(s['true_completeness'], '7.0%')} {fmt(s['mean_rel_error'], '+8.0%')} "
                  f"{fmt(s['coverage_95'], '8.0%')} {fmt(s['mean_rel_width'], '6.2f')}")
        print()
    print("Saved results/02_dev_estimates.csv, 02_dev_summary.csv, "
          "02_ratio_calibration.json")


if __name__ == "__main__":
    main()
