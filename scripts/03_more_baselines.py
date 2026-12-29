"""Step 3: log-linear baseline, stopping-rule baselines and the first chart,
on the DEVELOPMENT repositories only.

Saves:
  results/03_dev_loglinear.csv      one row per repository and scan plan
  results/03_dev_stopping.csv       stop decisions of the baseline rules
  results/03_dev_summary.txt        the printed tables
  results/03_dev_completeness.csv   the numbers behind the chart
  results/03_dev_completeness.png   implied vs actual completeness
Run from the repository root:  python scripts/03_more_baselines.py
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DEV_REPOS, load_scans  # noqa: E402
from src.estimators import METHODS, frequency_counts  # noqa: E402
from src.loglinear import fit as loglinear  # noqa: E402
from src.plans import build_plans  # noqa: E402
from src.scoring import score  # noqa: E402
from src.stopping import RULES  # noqa: E402

OUT = Path("results")
CONDITIONS = ("context", "no-context")
UNSAFE_BELOW = 0.80  # analysis plan, H5
CHART_PLANS = ["1 model x 2 scans", "1 model x 3 scans", "1 model x 4 scans",
               "2 models x 2 scans", "4 models x 1 scan", "6 models x 1 scan",
               "8 models x 1 scan"]
CHART_METHODS = {"count_found": "No correction", "chao2": "Chao2",
                 "jackknife2": "Jackknife 2", "loglinear": "Log-linear"}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def repo_mean(rows, key):
    """Average within each repository, then across repositories."""
    by = defaultdict(list)
    for r in rows:
        by[r["repo"]].append(r[key])
    return mean(mean(v) for v in by.values())


def main():
    ll_rows, stop_rows, est_rows = [], [], []
    for cond in CONDITIONS:
        data = load_scans(cond)
        for repo in DEV_REPOS:
            truth, scans = data[repo]["truth"], data[repo]["scans"]
            models = sorted({m for m, _ in scans})
            for ptype, pid, chosen in build_plans(models):
                sets = [scans[c] for c in chosen]
                fc = frequency_counts(sets)
                found = fc["S"]
                base = {"condition": cond, "repo": repo, "truth": truth,
                        "plan_type": ptype, "plan_id": pid, "scans": len(sets),
                        "found": found, "true_completeness": found / truth}
                r = loglinear(sets, [m for m, _ in chosen])
                ll_rows.append({**base, "model_chosen": r["model"], "est": r["est"],
                                "lo": r["lo"], "hi": r["hi"],
                                **score(r["est"], r["lo"], r["hi"], truth)})
                for name in CHART_METHODS:
                    if name == "loglinear":
                        est = r["est"]
                    else:
                        est = METHODS[name](fc)["est"]
                    est_rows.append({**base, "method": name,
                                     "implied": (found / est) if est else None})
                if len(sets) >= 3:
                    for rule, fn in RULES.items():
                        stop = fn(sets)
                        stop_rows.append({**base, "rule": rule, "stop": int(stop),
                                          "unsafe": int(stop and found / truth < UNSAFE_BELOW)})
    OUT.mkdir(exist_ok=True)
    for name, rows in [("03_dev_loglinear.csv", ll_rows), ("03_dev_stopping.csv", stop_rows)]:
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    lines = [f"Development repositories {DEV_REPOS}",
             "too little = under 2 scans found anything; broke = fit diverged;",
             "no int. = point estimate but no usable interval (shares of fits tried)", ""]
    show = ["1 model x 4 scans", "2 models x 2 scans", "4 models x 1 scan",
            "10 models x 1 scan"]
    for cond in CONDITIONS:
        lines.append(f"Log-linear, condition: {cond}")
        lines.append(f"  {'plan':<20} {'actual':>7} {'med.err':>8} {'cover95':>8} "
                     f"{'med.width':>9} {'too little':>10} {'broke':>6} {'no int.':>8}")
        for ptype in show:
            rs = [r for r in ll_rows if r["condition"] == cond and r["plan_type"] == ptype]
            little = [r for r in rs if r["model_chosen"] is None]
            tried = [r for r in rs if r["model_chosen"] is not None]
            broke = [r for r in tried if r["est"] is None]
            noint = [r for r in tried if r["est"] is not None and r["lo"] is None]
            ok = [r for r in tried if r["est"] is not None]
            med = lambda xs: statistics.median(xs) if xs else None
            err = med([r["rel_error"] for r in ok])
            wid = med([r["rel_width"] for r in ok if r["rel_width"] is not None])
            cov = repo_mean([r for r in ok if r["covered"] is not None], "covered")
            fmt = lambda v, p: "     -" if v is None else f"{v:{p}}"
            share = lambda xs, n: f"{len(xs) / n:.0%}" if n else "-"
            lines.append(f"  {ptype:<20} {repo_mean(rs, 'true_completeness'):>7.0%} "
                         f"{fmt(err, '+8.0%')} {fmt(cov, '8.0%')} {fmt(wid, '9.2f')} "
                         f"{share(little, len(rs)):>10} {share(broke, len(tried)):>6} "
                         f"{share(noint, len(tried)):>8}")
        lines.append("")
    for cond in CONDITIONS:
        lines.append(f"Stopping rules, condition: {cond} (plans with 3+ scans)")
        lines.append(f"  {'rule':<16} {'stops':>6} {'unsafe stops':>13} "
                     f"{'completeness when stopped':>27}")
        for rule in RULES:
            rs = [r for r in stop_rows if r["condition"] == cond and r["rule"] == rule]
            stopped = [r for r in rs if r["stop"]]
            unsafe = (sum(r["unsafe"] for r in stopped) / len(stopped)) if stopped else None
            comp = repo_mean(stopped, "true_completeness") if stopped else None
            lines.append(f"  {rule:<16} {len(stopped) / len(rs):>6.0%} "
                         f"{'  -' if unsafe is None else f'{unsafe:>13.0%}'} "
                         f"{'  -' if comp is None else f'{comp:>27.0%}'}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (OUT / "03_dev_summary.txt").write_text(text + "\n")

    # Chart data: mean implied and actual completeness per plan type.
    chart = []
    for cond in CONDITIONS:
        for ptype in CHART_PLANS:
            rs = [r for r in est_rows if r["condition"] == cond and r["plan_type"] == ptype]
            row = {"condition": cond, "plan_type": ptype,
                   "actual": repo_mean([r for r in rs if r["method"] == "chao2"],
                                       "true_completeness")}
            for name in CHART_METHODS:
                row[name] = repo_mean([r for r in rs if r["method"] == name], "implied")
            chart.append(row)
    with (OUT / "03_dev_completeness.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chart[0]))
        w.writeheader()
        w.writerows(chart)
    draw(chart)
    print("Saved results/03_dev_*.csv, 03_dev_summary.txt, 03_dev_completeness.png")


def draw(chart):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"count_found": "#257de0", "chao2": "#f47230",
              "jackknife2": "#00b894", "loglinear": "#6a4ce2"}
    markers = {"count_found": "s", "chao2": "o", "jackknife2": "D", "loglinear": "^"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "text.color": ink})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    for ax, cond in zip(axes, CONDITIONS):
        rows = [r for r in chart if r["condition"] == cond]
        xs = range(len(rows))
        ax.plot(xs, [r["actual"] for r in rows], color=ink, lw=2.5, marker="o",
                ms=8, label="Actual completeness", zorder=3)
        for name, label in CHART_METHODS.items():
            ax.plot(xs, [r[name] for r in rows], color=colors[name], lw=2,
                    marker=markers[name], ms=8, label=f"Claimed by {label}",
                    markeredgecolor="white", markeredgewidth=1.5, zorder=2)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([r["plan_type"].replace(" x ", "\n\u00d7 ") for r in rows],
                           fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"{cond.capitalize()} condition", fontsize=10, loc="left")
    axes[0].set_ylabel("Share of the true total of flaws")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Development repositories only (curl, pearweb); each repository "
             "weighted equally. Gap above the black line = over-confidence.",
             fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(OUT / "03_dev_completeness.png", dpi=300)


if __name__ == "__main__":
    main()
