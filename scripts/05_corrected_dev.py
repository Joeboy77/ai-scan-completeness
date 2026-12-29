"""Step 5: the corrected model on the DEVELOPMENT repositories (real data).

For each condition and development repository, fits the corrected model on
  1 model x 4 scans     all 10 plans
  4 models x 1 scan     20 plans drawn at random (seed 20261229)
  2 models x 2 scans    20 plans drawn at random
  10 models x 4 scans   the single plan using every scan
and scores Chao2, log-linear and jackknife 2 on the same plans. Stopping
decisions of the corrected model (stop when P(completeness >= 80%) >= 0.90),
the VSAT rule and the no-new-finding rule are compared.

Draws: 4 chains x 1,000 after 1,000 warm-up, target acceptance 0.95.
Fits are saved one by one, so a stopped run resumes where it left off.

Saves results/05_dev_fits.csv, 05_dev_summary.txt,
      05_dev_coverage.png/.csv, 05_dev_stops.png/.csv
Run from the repository root:  python scripts/05_corrected_dev.py   (about 40 minutes)
"""
import csv
import random
import statistics
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corrected import fit as corrected  # noqa: E402
from src.data import DEV_REPOS, load_scans  # noqa: E402
from src.estimators import chao2, frequency_counts, jackknife2  # noqa: E402
from src.loglinear import fit as loglinear  # noqa: E402
from src.plans import build_plans  # noqa: E402
from src.scoring import score  # noqa: E402
from src.stopping import RULES  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("results")
FITS = OUT / "05_dev_fits.csv"
SEED = 20261229
CONDITIONS = ("context", "no-context")
SAMPLE = {"1 model x 4 scans": None, "4 models x 1 scan": 20,
          "2 models x 2 scans": 20, "10 models x 4 scans": None}
METHODS = ("chao2", "jackknife2", "loglinear", "corrected")
UNSAFE_BELOW = 0.80
FIELDS = ["condition", "repo", "truth", "plan_type", "plan_id", "scans", "found",
          "true_completeness", "method", "est", "lo", "hi", "rel_error", "covered",
          "rel_width", "interval_score", "status", "stop", "max_rhat", "seconds"]


def chosen_plans(models):
    all_plans = build_plans(models)
    every = [(m, r) for m in models for r in (1, 2, 3, 4)]
    all_plans.append(("10 models x 4 scans", "all", every))
    rng = random.Random(SEED)
    out = []
    for ptype, n in SAMPLE.items():
        group = [p for p in all_plans if p[0] == ptype]
        out += group if n is None or n >= len(group) else rng.sample(group, n)
    return out


def done_keys():
    if not FITS.exists():
        return set()
    with FITS.open() as f:
        return {(r["condition"], r["repo"], r["plan_id"], r["method"])
                for r in csv.DictReader(f)}


def append(row):
    new = not FITS.exists()
    with FITS.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in FIELDS})


def run():
    OUT.mkdir(exist_ok=True)
    done = done_keys()
    jobs = []
    for cond in CONDITIONS:
        data = load_scans(cond)
        for repo in DEV_REPOS:
            models = sorted({m for m, _ in data[repo]["scans"]})
            jobs += [(cond, repo, data[repo], p) for p in chosen_plans(models)]
    for n, (cond, repo, d, (ptype, pid, keys)) in enumerate(jobs, 1):
        sets = [d["scans"][k] for k in keys]
        names = [m for m, _ in keys]
        truth = d["truth"]
        found = len(set().union(*sets))
        base = {"condition": cond, "repo": repo, "truth": truth, "plan_type": ptype,
                "plan_id": pid, "scans": len(sets), "found": found,
                "true_completeness": found / truth}
        for method in METHODS:
            if (cond, repo, pid, method) in done:
                continue
            t = time.time()
            stop = None
            if method == "chao2":
                r = chao2(frequency_counts(sets))
            elif method == "jackknife2":
                r = jackknife2(frequency_counts(sets))
            elif method == "loglinear":
                r = loglinear(sets, names)
            else:
                r = corrected(sets, names, draws=1000, tune=1000, chains=4)
                if r.get("p_stop80") is not None:
                    stop = int(r["p_stop80"] >= 0.90)
            row = {**base, "method": method, "est": r.get("est"), "lo": r.get("lo"),
                   "hi": r.get("hi"), "status": r.get("status", "ok"), "stop": stop,
                   "max_rhat": r.get("max_rhat"), "seconds": round(time.time() - t, 1),
                   **score(r.get("est"), r.get("lo"), r.get("hi"), truth)}
            append(row)
            if method == "corrected":
                print(f"[{n}/{len(jobs)}] {cond:<10} {repo:<8} {ptype:<20} truth {truth:>2} "
                      f"found {found:>2} estimate {row['est']} [{row['lo']}, {row['hi']}] "
                      f"{row['seconds']}s", flush=True)
        if len(sets) >= 3:  # baseline stopping rules need 3+ scans
            for rule, fn in RULES.items():
                if (cond, repo, pid, rule) in done:
                    continue
                append({**base, "method": rule, "stop": int(fn(sets)), "status": "rule"})


def num(x):
    return None if x in (None, "", "None") else float(x)


def summarise():
    with FITS.open() as f:
        rows = list(csv.DictReader(f))
    lines = ["Development repositories (curl, pearweb), real data",
             "cover95: share of plans whose 95% interval holds the true total;",
             "a failed estimate counts as a miss (plan, Section 5). Jackknife 2 has no interval.", ""]
    cover_chart = []
    for cond in CONDITIONS:
        lines.append(f"Condition: {cond}")
        lines.append(f"  {'plan':<20} {'method':<11} {'n':>3} {'actual':>7} {'cover95':>8} "
                     f"{'failed':>7} {'med.err':>8} {'med.width':>9}")
        for ptype in SAMPLE:
            for method in METHODS:
                rs = [r for r in rows if r["condition"] == cond and r["plan_type"] == ptype
                      and r["method"] == method]
                if not rs:
                    continue
                failed = sum(num(r["est"]) is None for r in rs) / len(rs)
                has_int = method != "jackknife2"
                cov = statistics.mean(1 if r["covered"] == "1" else 0 for r in rs) if has_int else None
                errs = [num(r["rel_error"]) for r in rs if num(r["rel_error"]) is not None]
                wids = [num(r["rel_width"]) for r in rs if num(r["rel_width"]) is not None]
                act = statistics.mean(num(r["true_completeness"]) for r in rs)
                med = lambda xs, p: f"{statistics.median(xs):{p}}" if xs else "-"
                lines.append(f"  {ptype:<20} {method:<11} {len(rs):>3} {act:>7.0%} "
                             f"{'-' if cov is None else f'{cov:.0%}':>8} {failed:>7.0%} "
                             f"{med(errs, '+8.0%'):>8} {med(wids, '9.2f'):>9}")
                if has_int:
                    cover_chart.append({"condition": cond, "plan_type": ptype,
                                        "method": method, "coverage": cov, "n": len(rs)})
        lines.append("")

    lines.append("Stopping: when each rule says stop, how much had really been found?")
    lines.append(f"  {'condition':<10} {'rule':<15} {'plans':>5} {'stops':>6} {'unsafe':>7} "
                 f"{'med. found at stop':>19}")
    stop_chart = []
    for cond in CONDITIONS:
        for rule in ("no_new_finding", "vsat_rule", "corrected"):
            rs = [r for r in rows if r["condition"] == cond and r["method"] == rule
                  and int(r["scans"]) >= 3]
            if rule == "corrected":
                rs = [r for r in rs if r["stop"] not in ("", None)]
            stops = [r for r in rs if r["stop"] == "1"]
            unsafe = [r for r in stops if num(r["true_completeness"]) < UNSAFE_BELOW]
            med = statistics.median(num(r["true_completeness"]) for r in stops) if stops else None
            lines.append(f"  {cond:<10} {rule:<15} {len(rs):>5} "
                         f"{len(stops) / len(rs) if rs else 0:>6.0%} "
                         f"{f'{len(unsafe)}/{len(stops)}':>7} "
                         f"{'-' if med is None else f'{med:.0%}':>19}")
            for r in stops:
                stop_chart.append({"condition": cond, "rule": rule, "repo": r["repo"],
                                   "plan_type": r["plan_type"],
                                   "true_completeness": num(r["true_completeness"])})
    lines.append("")
    rh = [num(r["max_rhat"]) for r in rows if r["method"] == "corrected" and num(r["max_rhat"])]
    if rh:
        lines.append(f"Corrected model: largest R-hat {max(rh):.3f}; "
                     f"fits above 1.01: {sum(x > 1.01 for x in rh)} of {len(rh)}")
    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "05_dev_summary.txt").write_text(text + "\n")
    for name, data in (("05_dev_coverage.csv", cover_chart), ("05_dev_stops.csv", stop_chart)):
        if data:
            with (OUT / name).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    draw_coverage(cover_chart)
    draw_stops(stop_chart)
    print("Saved results/05_dev_fits.csv, 05_dev_summary.txt, 05_dev_coverage.png, 05_dev_stops.png")


def _style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666",
                         "text.color": "#191919", "axes.labelcolor": "#191919"})


def _clean(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def draw_coverage(chart):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    _style(plt)
    colors = {"chao2": "#f47230", "loglinear": "#6a4ce2", "corrected": "#257de0"}
    labels = {"chao2": "Chao2", "loglinear": "Log-linear", "corrected": "Corrected model"}
    plans = list(SAMPLE)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, cond in zip(axes, CONDITIONS):
        for i, m in enumerate(colors):
            vals = [next((c["coverage"] for c in chart if c["condition"] == cond
                          and c["plan_type"] == p and c["method"] == m), np.nan) for p in plans]
            xs = np.arange(len(plans)) + (i - 1) * 0.24
            ax.bar(xs, vals, 0.21, color=colors[m], label=labels[m])
            for x, v in zip(xs, vals):
                if v == 0:
                    ax.text(x, 0.015, "0%", ha="center", va="bottom", fontsize=7, color="#666666")
        ax.axhline(0.95, color="#191919", lw=1, ls="--")
        ax.set_xticks(range(len(plans)))
        ax.set_xticklabels([p.replace(" x ", "\n\u00d7 ") for p in plans], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        _clean(ax)
        ax.set_title(f"{cond.capitalize()} condition", fontsize=10, loc="left", pad=14)
    axes[0].set_ylabel("Intervals holding the true total")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Development repositories (curl, pearweb), real data. Dashed line: "
             "the 95% target. A failed estimate counts as a miss.", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(OUT / "05_dev_coverage.png", dpi=300)
    plt.close(fig)


def draw_stops(chart):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    _style(plt)
    rules = ["no_new_finding", "vsat_rule", "corrected"]
    labels = {"no_new_finding": "Stop when nothing new", "vsat_rule": "VSAT rule",
              "corrected": "Corrected model"}
    colors = {"no_new_finding": "#00b894", "vsat_rule": "#f2a600", "corrected": "#257de0"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    rng = np.random.default_rng(SEED)
    for ax, cond in zip(axes, CONDITIONS):
        ax.axhspan(0, UNSAFE_BELOW, color="#fbe3e3", zorder=0)
        ax.text(2.45, 0.02, "unsafe: stopped before 80% was found", ha="right",
                va="bottom", fontsize=7.5, color="#a02c2c")
        for i, rule in enumerate(rules):
            ys = [c["true_completeness"] for c in chart if c["condition"] == cond
                  and c["rule"] == rule]
            if not ys:
                ax.text(i, 0.5, "never\nstopped", ha="center", fontsize=7.5, color="#666666")
                continue
            xs = i + rng.uniform(-0.18, 0.18, len(ys))
            ax.scatter(xs, ys, s=22, color=colors[rule], edgecolor="white", lw=0.8, zorder=3)
            ax.text(i, 1.03, f"{len(ys)} stop{'' if len(ys) == 1 else 's'}", ha="center", fontsize=7.5, color="#666666")
        ax.set_xticks(range(len(rules)))
        ax.set_xticklabels([labels[r] for r in rules], fontsize=8)
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        _clean(ax)
        ax.set_title(f"{cond.capitalize()} condition", fontsize=10, loc="left")
    axes[0].set_ylabel("Share of the true total found\nwhen the rule said stop")
    fig.text(0.01, 0.005, "Development repositories (curl, pearweb), real data; plans with 3 or "
             "more scans. Each dot is one stop.", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "05_dev_stops.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    run()
    summarise()
