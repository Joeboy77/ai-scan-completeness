"""Step 4: does the corrected model recover a known total? (simulated data)

Two scenarios, each with 20 simulated "repositories" of 10 models x 4 scans:
  A  model holds:    difficulty ~ Normal(0, 1.5), kappa = 3
  B  hidden group:   70% of flaws Normal(0, 1), 30% nearly invisible (beta = 4)
     (B breaks the model's assumption on purpose: Link, 2003)
Three scan plans per repository: 1 model x 4 scans, 4 models x 1 scan,
10 models x 4 scans. Chao2 and log-linear are scored on the same plans.

Draws: 2 chains x 1,000 after 1,000 warm-up (development setting; the
locked analysis uses 4 x 2,000). Each fit is saved as soon as it finishes,
so a stopped run resumes where it left off.

Saves results/04_sim_fits.csv, 04_sim_summary.txt, 04_sim_coverage.png/.csv
Run from the repository root:  python scripts/04_simulation.py
Quick check first (2 repositories per scenario):  python scripts/04_simulation.py --quick
"""
import csv
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corrected import fit as corrected  # noqa: E402
from src.estimators import chao2, frequency_counts  # noqa: E402
from src.loglinear import fit as loglinear  # noqa: E402
from src.scoring import score  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("results")
FITS = OUT / "04_sim_fits.csv"
SEED = 20261229
J, K = 10, 4
SIZES = (10, 25)  # true totals, alternating, close to HoF-Bench repositories
PLANS = {"1 model x 4 scans": [(0, k) for k in range(K)],
         "4 models x 1 scan": [(j, 0) for j in range(4)],
         "10 models x 4 scans": [(j, k) for j in range(J) for k in range(K)]}
FIELDS = ["scenario", "rep", "truth", "plan_type", "method", "found", "est", "lo",
          "hi", "rel_error", "covered", "rel_width", "interval_score", "p_stop80",
          "status", "max_rhat", "at_ceiling", "seconds"]


def simulate(scenario, rep):
    rng = np.random.default_rng([SEED, ord(scenario), rep])
    n = SIZES[rep % 2]
    theta = rng.normal(-1.0, 1.0, J)
    if scenario == "A":
        beta = rng.normal(0.0, 1.5, n)
    else:
        hidden = rng.random(n) < 0.30
        beta = np.where(hidden, 4.0, rng.normal(0.0, 1.0, n))
    kappa = 3.0
    scans = {}
    for j in range(J):
        mu = 1 / (1 + np.exp(-(theta[j] - beta)))
        p = rng.beta(mu * kappa, (1 - mu) * kappa)  # one draw shared by model j's runs
        for k in range(K):
            scans[(j, k)] = {i for i in range(n) if rng.random() < p[i]}
    return n, scans


def done_keys():
    if not FITS.exists():
        return set()
    with FITS.open() as f:
        return {(r["scenario"], r["rep"], r["plan_type"], r["method"])
                for r in csv.DictReader(f)}


def append(row):
    new = not FITS.exists()
    with FITS.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in FIELDS})


def run(reps):
    OUT.mkdir(exist_ok=True)
    done = done_keys()
    total = 2 * reps * len(PLANS)
    count = 0
    for scenario in ("A", "B"):
        for rep in range(reps):
            truth, scans = simulate(scenario, rep)
            for ptype, keys in PLANS.items():
                count += 1
                sets = [scans[k] for k in keys]
                names = [f"model{j}" for j, _ in keys]
                found = len(set().union(*sets))
                base = {"scenario": scenario, "rep": rep, "truth": truth,
                        "plan_type": ptype, "found": found}
                for method in ("chao2", "loglinear", "corrected"):
                    if (scenario, str(rep), ptype, method) in done:
                        continue
                    t = time.time()
                    if method == "chao2":
                        r = chao2(frequency_counts(sets))
                    elif method == "loglinear":
                        r = loglinear(sets, names)
                    else:
                        r = corrected(sets, names, draws=1000, tune=1000, chains=2)
                    row = {**base, "method": method, "est": r.get("est"),
                           "lo": r.get("lo"), "hi": r.get("hi"),
                           "p_stop80": r.get("p_stop80"), "status": r.get("status", "ok"),
                           "max_rhat": r.get("max_rhat"), "at_ceiling": r.get("at_ceiling"),
                           "seconds": round(time.time() - t, 1),
                           **score(r.get("est"), r.get("lo"), r.get("hi"), truth)}
                    append(row)
                    if method == "corrected":
                        print(f"[{count}/{total}] scenario {scenario} rep {rep:>2} "
                              f"{ptype:<20} truth {truth:>2} found {found:>2} "
                              f"estimate {row['est']} [{row['lo']}, {row['hi']}] "
                              f"{row['seconds']}s", flush=True)


def num(x):
    return None if x in (None, "", "None") else float(x)


def summarise():
    with FITS.open() as f:
        rows = list(csv.DictReader(f))
    lines = ["Simulation: share of plans whose 95% interval holds the true total",
             "(a method that gives no interval counts as a miss)", ""]
    lines.append(f"  {'scenario':<14} {'plan':<20} {'method':<10} {'n':>3} {'cover95':>8} "
                 f"{'med.err':>8} {'med.width':>9} {'unsafe stop':>11}")
    chart = []
    for scenario, label in (("A", "A: model holds"), ("B", "B: hidden group")):
        for ptype in PLANS:
            for method in ("chao2", "loglinear", "corrected"):
                rs = [r for r in rows if r["scenario"] == scenario
                      and r["plan_type"] == ptype and r["method"] == method]
                if not rs:
                    continue
                cov = statistics.mean(1 if r["covered"] == "1" else 0 for r in rs)
                errs = [num(r["rel_error"]) for r in rs if num(r["rel_error"]) is not None]
                wids = [num(r["rel_width"]) for r in rs if num(r["rel_width"]) is not None]
                unsafe = "-"
                if method == "corrected":
                    stops = [r for r in rs if num(r["p_stop80"]) is not None
                             and num(r["p_stop80"]) >= 0.90]
                    bad = [r for r in stops if int(r["found"]) / int(r["truth"]) < 0.80]
                    unsafe = f"{len(bad)}/{len(stops)}"
                med = lambda xs, p: f"{statistics.median(xs):{p}}" if xs else "-"
                lines.append(f"  {label:<14} {ptype:<20} {method:<10} {len(rs):>3} "
                             f"{cov:>8.0%} {med(errs, '+8.0%'):>8} {med(wids, '9.2f'):>9} "
                             f"{unsafe:>11}")
                chart.append({"scenario": label, "plan_type": ptype, "method": method,
                              "coverage": cov, "n": len(rs)})
        lines.append("")
    rh = [num(r["max_rhat"]) for r in rows if r["method"] == "corrected" and num(r["max_rhat"])]
    ceil = [num(r["at_ceiling"]) for r in rows if r["method"] == "corrected"
            and num(r["at_ceiling"]) is not None]
    lines.append(f"Corrected model checks: largest R-hat {max(rh):.3f} "
                 f"(fits above 1.01: {sum(x > 1.01 for x in rh)} of {len(rh)}); "
                 f"most draws at the padding ceiling in any fit: {max(ceil):.1%}")
    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "04_sim_summary.txt").write_text(text + "\n")
    with (OUT / "04_sim_coverage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chart[0]))
        w.writeheader()
        w.writerows(chart)
    draw(chart)


def draw(chart):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"chao2": "#f47230", "loglinear": "#6a4ce2", "corrected": "#257de0"}
    labels = {"chao2": "Chao2", "loglinear": "Log-linear", "corrected": "Corrected model"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "text.color": ink, "axes.labelcolor": ink})
    scen = sorted({c["scenario"] for c in chart})
    fig, axes = plt.subplots(1, len(scen), figsize=(9.5, 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.24
    for ax, sc in zip(axes, scen):
        plans = list(PLANS)
        for m_i, method in enumerate(colors):
            vals = [next((c["coverage"] for c in chart if c["scenario"] == sc
                          and c["plan_type"] == p and c["method"] == method), np.nan)
                    for p in plans]
            xs = np.arange(len(plans)) + (m_i - 1) * width
            ax.bar(xs, vals, width - 0.03, color=colors[method], label=labels[method])
            for x, v in zip(xs, vals):
                if v == 0:  # a zero bar is invisible: say so
                    ax.text(x, 0.015, "0%", ha="center", va="bottom", fontsize=7, color=ink2)
        ax.axhline(0.95, color=ink, lw=1, ls="--")
        ax.set_xticks(range(len(plans)))
        ax.set_xticklabels([p.replace(" x ", "\n\u00d7 ") for p in plans], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"Scenario {sc}", fontsize=10, loc="left", pad=14)
    axes[0].set_ylabel("Intervals holding the true total")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Simulated data. Dashed line: the 95% target. A method that gives no interval counts as a miss.",
             fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(OUT / "04_sim_coverage.png", dpi=300)
    print("Saved results/04_sim_fits.csv, 04_sim_summary.txt, 04_sim_coverage.png/.csv")


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    if quick:
        FITS = OUT / "04_sim_fits_quick.csv"
    run(2 if quick else 20)
    summarise()
