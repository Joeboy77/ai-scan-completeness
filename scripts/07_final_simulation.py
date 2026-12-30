"""Step 7: final simulation with the locked methods (analysis plan, Sections 4-6).

Known truth, two scenarios, 10 models x 4 scans per simulated repository:
  A  model holds:    difficulty ~ Normal(0, 1.5), kappa = 3
  B  hidden group:   70% of flaws Normal(0, 1), 30% nearly invisible (beta = 4)
Plans: 1 model x 4 scans, 4 models x 1 scan, 10 models x 4 scans.
Methods:
  chao2, loglinear     baselines
  V1                   main method: corrected model, difficulty prior HalfNormal(2.5)
  V2k2, V2k5           secondary method: V1 told about 2 or 5 known (planted) flaws,
                       drawn at random from the true flaws and treated as a random
                       ("marked") sample of all flaws
Repetitions: 100 per scenario for the baselines and V1; 50 for V2k2 and V2k5.
Draws: 2 chains x 1,000 after 1,000 warm-up, target acceptance 0.95 (as in Step 4;
the real-data analysis uses 4 chains x 2,000).

Scoring (plan, Section 5): coverage counts "not enough evidence" and failed
estimates as misses. Unsafe stop: said stop with under 80% found. Missed stop:
80% or more found but the rule did not say stop.

Every fit is saved as it finishes, one file per scenario
(results/07_sim_fits_A.csv, 07_sim_fits_B.csv); rerun to resume.
Also saves 07_sim_summary.txt, 07_sim_coverage.png, 07_sim_decisions.png
and their .csv data. The official run is the GitHub Actions workflow
.github/workflows/final-simulation.yml, which runs A and B side by side.
Run locally from the repository root, one scenario at a time:
  python scripts/07_final_simulation.py --scenario A --no-summary
  python scripts/07_final_simulation.py --summary-only
Quick check first (a few minutes):  python scripts/07_final_simulation.py --quick
"""
import csv
import random
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corrected import fit_isolated as corrected  # noqa: E402
from src.estimators import chao2, frequency_counts  # noqa: E402
from src.loglinear import fit as loglinear  # noqa: E402
from src.scoring import score  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path("results")
LEGACY = OUT / "07_sim_fits.csv"   # single file used before the split by scenario
PREFIX = "07_sim_fits"


def fits_path(scenario):
    return OUT / f"{PREFIX}_{scenario}.csv"
SEED = 20261229
J, K = 10, 4
SIZES = (10, 25)
PLANS = {"1 model x 4 scans": [(0, k) for k in range(K)],
         "4 models x 1 scan": [(j, 0) for j in range(4)],
         "10 models x 4 scans": [(j, k) for j in range(J) for k in range(K)]}
METHODS = {"chao2": 100, "loglinear": 100, "V1": 100, "V2k2": 50, "V2k5": 50}
ANCHORS = {"V1": 0, "V2k2": 2, "V2k5": 5}
LABELS = {"chao2": "Chao2", "loglinear": "Log-linear", "V1": "V1 (main)",
          "V2k2": "V2, 2 known flaws", "V2k5": "V2, 5 known flaws"}
COLORS = {"chao2": "#f47230", "loglinear": "#6a4ce2", "V1": "#257de0",
          "V2k2": "#00b894", "V2k5": "#f2a600"}
STOP_TARGET = 0.80
V2_VERSION = "marked"  # V2 treats known flaws as a random ("marked") sample
FIELDS = ["scenario", "rep", "truth", "plan_type", "method", "version", "found", "anchors",
          "true_completeness", "est", "lo", "hi", "rel_error", "covered", "rel_width",
          "interval_score", "decision", "status", "max_rhat", "seconds"]


def simulate(scenario, rep):
    """Same generator as Step 4, so results can be compared."""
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
        p = rng.beta(mu * kappa, (1 - mu) * kappa)
        for k in range(K):
            scans[(j, k)] = {i for i in range(n) if rng.random() < p[i]}
    return n, scans


def migrate():
    """Move fits from the old single file into one file per scenario.
    Fits made before V2 treated known flaws as a random sample are kept for
    the baselines and V1 (unchanged) and dropped for V2, which is refitted."""
    if not LEGACY.exists():
        return
    with LEGACY.open() as f:
        reader = csv.DictReader(f)
        has_version = "version" in (reader.fieldnames or [])
        rows = list(reader)
    if has_version:
        keep = rows
    else:
        keep = [{**r, "version": "1"} for r in rows if not r["method"].startswith("V2")]
    for scen in sorted({r["scenario"] for r in keep}):
        path = fits_path(scen)
        old = []
        if path.exists():
            with path.open() as f:
                old = list(csv.DictReader(f))
        seen = {(r["rep"], r["plan_type"], r["method"]) for r in old}
        new = [r for r in keep if r["scenario"] == scen
               and (r["rep"], r["plan_type"], r["method"]) not in seen]
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows({k: r.get(k) for k in FIELDS} for r in old + new)
    LEGACY.unlink()
    print(f"Moved {len(keep)} earlier fits into one file per scenario"
          + ("" if has_version else f"; dropped {len(rows) - len(keep)} old V2 fits to refit them") + ".")


def done_keys(scenarios=("A", "B")):
    keys = set()
    for scen in scenarios:
        path = fits_path(scen)
        if path.exists():
            with path.open() as f:
                keys |= {(r["scenario"], r["rep"], r["plan_type"], r["method"])
                         for r in csv.DictReader(f)}
    return keys


def append(row):
    path = fits_path(row["scenario"])
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in FIELDS})


def run(scale=1.0, scenarios=("A", "B")):
    OUT.mkdir(exist_ok=True)
    migrate()
    done = done_keys(scenarios)
    reps = {m: max(1, int(r * scale)) for m, r in METHODS.items()}
    total = sum(len(scenarios) * reps[m] * len(PLANS) for m in METHODS
                if m not in ("chao2", "loglinear"))
    n = 0
    for scenario in scenarios:
        for rep in range(max(reps.values())):
            truth, scans = simulate(scenario, rep)
            for ptype, keys in PLANS.items():
                sets = [scans[k] for k in keys]
                names = [f"model{j}" for j, _ in keys]
                found = len(set().union(*sets))
                base = {"scenario": scenario, "rep": rep, "truth": truth, "plan_type": ptype,
                        "found": found, "true_completeness": found / truth}
                for method, nrep in reps.items():
                    if rep >= nrep or (scenario, str(rep), ptype, method) in done:
                        continue
                    t = time.time()
                    anchors = []
                    if method == "chao2":
                        r = chao2(frequency_counts(sets))
                        r["decision"] = None
                    elif method == "loglinear":
                        r = loglinear(sets, names)
                        r["decision"] = None
                    else:
                        n += 1
                        k = ANCHORS[method]
                        rng = random.Random(f"{SEED}|{scenario}|{rep}|{ptype}|{k}")
                        anchors = sorted(rng.sample(range(truth), k)) if k else []
                        r = corrected(sets, names, draws=1000, tune=1000, chains=2,
                                      known=anchors)
                    s = score(r.get("est"), r.get("lo"), r.get("hi"), truth)
                    if r.get("decision") == "not enough evidence":
                        s["covered"] = 0  # a non-answer counts as a miss
                    row = {**base, "method": method,
                           "version": V2_VERSION if method.startswith("V2") else "1",
                           "anchors": ";".join(map(str, anchors)),
                           "est": r.get("est"), "lo": r.get("lo"), "hi": r.get("hi"),
                           "decision": r.get("decision"), "status": r.get("status", "ok"),
                           "max_rhat": r.get("max_rhat"),
                           "seconds": round(time.time() - t, 1), **s}
                    append(row)
                    if method not in ("chao2", "loglinear"):
                        print(f"[{n}/{total}] {scenario} rep {rep:>2} {ptype:<20} {method:<5} "
                              f"truth {truth:>2} found {found:>2} est {row['est']} "
                              f"[{row['lo']}, {row['hi']}] {row['decision']} "
                              f"{row['seconds']}s", flush=True)


def num(x):
    return None if x in (None, "", "None") else float(x)


def summarise():
    rows = []
    for scen in ("A", "B"):
        if fits_path(scen).exists():
            with fits_path(scen).open() as f:
                rows += list(csv.DictReader(f))
    if not rows:
        print("No fits found yet.")
        return
    L = ["Final simulation. cover95: interval holds the truth; a failed estimate or",
         "'not enough evidence' counts as a miss. Unsafe = stops with under 80% found;",
         "missed = plans with 80%+ found where the rule did not stop.", ""]
    L.append(f"  {'scenario':<6} {'plan':<20} {'method':<6} {'n':>4} {'cover95':>8} {'answer':>7} "
             f"{'med.err':>8} {'med.width':>9} {'stops':>6} {'unsafe':>9} {'missed':>9}")
    cov_chart, dec_chart = [], []
    for scen in ("A", "B"):
        for ptype in PLANS:
            for m in METHODS:
                rs = [r for r in rows if r["scenario"] == scen and r["plan_type"] == ptype
                      and r["method"] == m]
                if not rs:
                    continue
                cov = statistics.mean(1 if r["covered"] == "1" else 0 for r in rs)
                answered = [r for r in rs if num(r["est"]) is not None
                            and r["decision"] != "not enough evidence"]
                errs = [num(r["rel_error"]) for r in answered if num(r["rel_error"]) is not None]
                wids = [num(r["rel_width"]) for r in answered if num(r["rel_width"]) is not None]
                med = lambda xs, p: f"{statistics.median(xs):{p}}" if xs else "-"
                stops = unsafe = missed = "-"
                if m in ANCHORS:
                    st = [r for r in rs if r["decision"] == "stop"]
                    un = [r for r in st if num(r["true_completeness"]) < STOP_TARGET]
                    ready = [r for r in rs if num(r["true_completeness"]) >= STOP_TARGET]
                    mi = [r for r in ready if r["decision"] != "stop"]
                    stops = f"{len(st) / len(rs):.0%}"
                    unsafe = f"{len(un)}/{len(st)}"
                    missed = f"{len(mi)}/{len(ready)}"
                    for dec in ("stop (safe)", "stop (unsafe)", "continue", "not enough evidence"):
                        if dec == "stop (safe)":
                            c = len(st) - len(un)
                        elif dec == "stop (unsafe)":
                            c = len(un)
                        else:
                            c = sum(r["decision"] == dec for r in rs)
                        dec_chart.append({"scenario": scen, "plan_type": ptype, "method": m,
                                          "decision": dec, "share": c / len(rs)})
                L.append(f"  {scen:<6} {ptype:<20} {m:<6} {len(rs):>4} {cov:>8.0%} "
                         f"{len(answered) / len(rs):>7.0%} {med(errs, '+8.0%'):>8} "
                         f"{med(wids, '9.2f'):>9} {stops:>6} {unsafe:>9} {missed:>9}")
                cov_chart.append({"scenario": scen, "plan_type": ptype, "method": m,
                                  "coverage": cov, "n": len(rs)})
        L.append("")
    rh = [num(r["max_rhat"]) for r in rows if r["method"] in ANCHORS and num(r["max_rhat"])]
    if rh:
        L.append(f"Corrected model: largest R-hat {max(rh):.3f}; fits above 1.01: "
                 f"{sum(x > 1.01 for x in rh)} of {len(rh)}")
    text = "\n".join(L)
    print("\n" + text)
    (OUT / "07_sim_summary.txt").write_text(text + "\n")
    for name, data in (("07_sim_coverage.csv", cov_chart), ("07_sim_decisions.csv", dec_chart)):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    draw(cov_chart, dec_chart)
    print("Saved results/07_sim_summary.txt, 07_sim_coverage.png, "
          "07_sim_decisions.png")


def draw(cov_chart, dec_chart):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666", "text.color": "#191919",
                         "axes.labelcolor": "#191919"})

    def clean(ax):
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    plans = list(PLANS)
    ms = list(METHODS)
    w = 0.16
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, scen in zip(axes, ("A", "B")):
        for i, m in enumerate(ms):
            vals = [next((c["coverage"] for c in cov_chart if c["scenario"] == scen
                          and c["plan_type"] == p and c["method"] == m), np.nan) for p in plans]
            xs = np.arange(len(plans)) + (i - (len(ms) - 1) / 2) * w
            ax.bar(xs, vals, w - 0.02, color=COLORS[m], label=LABELS[m])
            for x, v in zip(xs, vals):
                if v == 0:
                    ax.text(x, 0.015, "0%", ha="center", va="bottom", fontsize=6.5, color="#666666")
        ax.axhline(0.95, color="#191919", lw=1, ls="--")
        ax.set_xticks(range(len(plans)))
        ax.set_xticklabels([p.replace(" x ", "\n\u00d7 ") for p in plans], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        clean(ax)
        ax.set_title({"A": "Scenario A: model holds", "B": "Scenario B: hidden group"}[scen],
                     fontsize=10, loc="left", pad=16)
    axes[0].set_ylabel("Intervals holding the true total")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Simulated data. Dashed line: the 95% target. A failed estimate or "
             "'not enough evidence' counts as a miss.", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(OUT / "07_sim_coverage.png", dpi=300)
    plt.close(fig)

    decs = ["stop (safe)", "stop (unsafe)", "continue", "not enough evidence"]
    dcol = {"stop (safe)": "#00b894", "stop (unsafe)": "#e5484d", "continue": "#9aa5b1",
            "not enough evidence": "#d9dde3"}
    cms = [m for m in ms if m in ANCHORS]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True, sharex=True)
    for r_i, scen in enumerate(("A", "B")):
        for c_i, p in enumerate(plans):
            ax = axes[r_i, c_i]
            bottom = np.zeros(len(cms))
            for d in decs:
                vals = np.array([next((x["share"] for x in dec_chart if x["scenario"] == scen
                                       and x["plan_type"] == p and x["method"] == m
                                       and x["decision"] == d), 0.0) for m in cms])
                ax.barh(range(len(cms)), vals, left=bottom, color=dcol[d], height=0.6,
                        edgecolor="white", lw=1.5, label=d if (r_i, c_i) == (0, 0) else None)
                bottom += vals
            ax.set_yticks(range(len(cms)))
            ax.set_yticklabels([LABELS[m] for m in cms], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r_i == 0:
                ax.set_title(p, fontsize=9, loc="left")
            if c_i == 0:
                ax.text(-0.62, 0.5, {"A": "Scenario A", "B": "Scenario B"}[scen],
                        transform=ax.transAxes, rotation=90, va="center", fontsize=9.5)
    fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Simulated data. Share of plans by the answer each method gave.",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.93))
    fig.savefig(OUT / "07_sim_decisions.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    scen = ("A", "B")
    if "--scenario" in sys.argv:
        scen = (sys.argv[sys.argv.index("--scenario") + 1].upper(),)
    if "--quick" in sys.argv:
        PREFIX = "07_quick_fits"
        LEGACY = OUT / "07_quick_fits_legacy_unused.csv"
    if "--summary-only" not in sys.argv:
        run(scale=0.02 if "--quick" in sys.argv else 1.0, scenarios=scen)
    if "--no-summary" not in sys.argv:
        summarise()
