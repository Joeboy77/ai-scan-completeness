"""Step 9c: could the models have seen these CVEs in training? (analysis plan, Section 10)

Most of the 10 models do not document a training cutoff, so the check rests on
the data. Each CVE's date is the date of its fix commit (commit_after_fix in
HoF-Bench), read from the GitHub API. If older CVEs, which are more likely to be
in training data, were found far more often than newer ones, recall from
training could be inflating detection.

Reported, for each condition:
  - Spearman rank correlation between fix date and the share of the 40 scans
    that found the CVE (strict match), with a 95% bootstrap interval
  - share found for the oldest third against the newest third of CVEs

Fix dates are saved to results/09c_fix_dates.csv, so the API is called once.
Uses the GITHUB_TOKEN environment variable if set (Codespaces and GitHub Actions
set it), which raises the API limit.
Saves results/09c_fix_dates.csv, 09c_contamination.txt, 09c_contamination.png
Run from the repository root:  python scripts/09c_contamination.py
"""
import csv
import json
import os
import statistics
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import RAW, load_scans  # noqa: E402

OUT = Path("results")
DATES = OUT / "09c_fix_dates.csv"
SEED = 20261229


def fix_dates():
    if DATES.exists():
        with DATES.open() as f:
            return {r["cve_id"]: r for r in csv.DictReader(f)}
    bench = json.loads((RAW / "benchmark/hof_bench_v1.json").read_text())
    token = os.environ.get("GITHUB_TOKEN")
    rows = {}
    for rec in bench:
        owner_repo = rec["repo_url"].rstrip("/").split("github.com/")[1]
        repo = owner_repo.split("/")[1]
        for i, det in enumerate(rec["detections"]):
            sha = det["commit_after_fix"]
            url = f"https://api.github.com/repos/{owner_repo}/commits/{sha}"
            req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                                       **({"Authorization": f"Bearer {token}"} if token else {})})
            with urllib.request.urlopen(req, timeout=30) as resp:
                c = json.load(resp)["commit"]
            date = c["committer"]["date"][:10]
            rows[det["cve_id"]] = {"repo": repo, "cve_id": det["cve_id"], "fix_commit": sha,
                                   "fix_date": date}
            print(f"{repo:<11} {det['cve_id']:<16} fixed {date}", flush=True)
            time.sleep(0.2)
    return rows


def task_to_cve():
    """task_id -> (repo, CVE id), numbered exactly as HoF-Bench does
    (nano_analyzer_hof/dataset.py, materialize_views): repositories sorted by
    id, CVEs sorted within each, numbered from 1 as hofv1-task-001 and so on."""
    bench = json.loads((RAW / "benchmark/hof_bench_v1.json").read_text())
    repos = sorted(((rec["repo_url"].rstrip("/").split("/")[-1].lower(), rec) for rec in bench),
                   key=lambda x: x[0])
    out, n = {}, 0
    for repo, rec in repos:
        for det in sorted(rec["detections"], key=lambda d: d["cve_id"]):
            n += 1
            out[f"hofv1-task-{n:03d}"] = (repo, det["cve_id"])
    return out


def main():
    OUT.mkdir(exist_ok=True)
    dates = fix_dates()
    if not DATES.exists():
        with DATES.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["repo", "cve_id", "fix_commit", "fix_date"])
            w.writeheader()
            w.writerows(sorted(dates.values(), key=lambda r: (r["repo"], r["fix_date"])))
        dates = fix_dates()
    rng = np.random.default_rng(SEED)
    t2c = task_to_cve()
    L = ["Training-data check: are older CVEs found more often?", ""]
    chart = {}
    for cond in ("context", "no-context"):
        data = load_scans(cond)
        xs, ys, gs = [], [], []
        for repo, d in data.items():
            n_scans = len(d["scans"])
            for task in d["tasks"]:
                trepo, cve = t2c[task]
                if trepo != repo:  # the mapping must agree with the detection matrix
                    sys.exit(f"task mapping mismatch: {task} is {trepo} in the benchmark, "
                             f"{repo} in the results")
                if cve not in dates:
                    continue
                share = sum(task in s for s in d["scans"].values()) / n_scans
                xs.append(np.datetime64(dates[cve]["fix_date"]).astype(int))
                ys.append(share)
                gs.append(repo)
        xs, ys, gs = np.array(xs), np.array(ys), np.array(gs)
        from scipy.stats import spearmanr, rankdata
        rho = spearmanr(xs, ys).statistic
        boots = []
        for _ in range(2000):
            i = rng.integers(0, len(xs), len(xs))
            boots.append(spearmanr(xs[i], ys[i]).statistic)
        lo, hi = np.nanquantile(boots, [0.025, 0.975])
        order = np.argsort(xs)
        third = len(xs) // 3
        old, new = ys[order[:third]], ys[order[-third:]]
        L.append(f"Condition {cond}: {len(xs)} CVEs")
        L.append(f"  Spearman correlation, fix date vs share of scans finding the CVE: "
                 f"{rho:+.2f} (95% bootstrap {lo:+.2f} to {hi:+.2f}); a negative value means "
                 f"older CVEs are found more often")
        L.append(f"  Oldest third found by {old.mean():.0%} of scans on average; newest third by "
                 f"{new.mean():.0%}")
        # Within repositories: is a CVE found more often than the others in its own
        # repository when it is older? Repositories differ in difficulty and in age,
        # so the pooled correlation above can arise from the repositories alone.
        def within(x, y, g):
            num = den_x = den_y = 0.0
            for r in np.unique(g):
                k = g == r
                if k.sum() < 3:
                    continue
                rx = rankdata(x[k]) - rankdata(x[k]).mean()
                ry = rankdata(y[k]) - rankdata(y[k]).mean()
                num += (rx * ry).sum(); den_x += (rx ** 2).sum(); den_y += (ry ** 2).sum()
            return num / np.sqrt(den_x * den_y) if den_x > 0 and den_y > 0 else np.nan
        w_obs = within(xs, ys, gs)
        perm = []
        for _ in range(5000):  # shuffle the fix dates among the CVEs of each repository
            xp = xs.copy()
            for r in np.unique(gs):
                k = np.where(gs == r)[0]
                xp[k] = xs[rng.permutation(k)]
            perm.append(within(xp, ys, gs))
        perm = np.array(perm)
        p_two = (np.sum(np.abs(perm) >= abs(w_obs)) + 1) / (len(perm) + 1)
        L.append(f"  Within repositories (dates compared only between CVEs of the same repository): "
                 f"rank correlation {w_obs:+.2f}, permutation p = {p_two:.3f}")
        n_dated = {r: len(np.unique(xs[gs == r])) for r in np.unique(gs)}
        L.append("  Repositories with a single fix date carry no within-repository information: "
                 + ", ".join(r for r, n in n_dated.items() if n < 2) if any(n < 2 for n in n_dated.values())
                 else "  Every repository has at least two fix dates.")
        rep = {r: (np.median(xs[gs == r]).astype("datetime64[D]"), ys[gs == r].mean()) for r in np.unique(gs)}
        L.append("  Per repository (median fix date, mean share of scans finding a CVE): "
                 + "; ".join(f"{r} {d} {s:.0%}" for r, (d, s) in sorted(rep.items(), key=lambda kv: kv[1][0])))
        chart[cond] = (xs, ys)
    text = "\n".join(L)
    print("\n" + text)
    (OUT / "09c_contamination.txt").write_text(text + "\n")
    draw(chart)


def draw(chart):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, (cond, (xs, ys)) in zip(axes, chart.items()):
        dts = xs.astype("datetime64[D]").astype(object)
        ax.scatter(dts, ys, s=18, color="#257de0", edgecolor="white", lw=0.6)
        ax.set_title(f"{cond.capitalize()} condition", fontsize=10, loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Share of the 40 scans\nthat found the CVE")
    fig.text(0.01, 0.005, "Each dot is one CVE, placed at the date of its fix commit.",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "09c_contamination.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
