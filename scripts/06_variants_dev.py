"""Step 6: two locked variants of the corrected model, on the same
development plans as Step 5.

  V0  Step 5 as run: difficulty spread prior HalfNormal(1)   (read from Step 5)
  V1  wider difficulty spread prior HalfNormal(2.5)
  V2  V1 plus 2 known flaws per plan (anchors), drawn at random from the
      repository's CVEs; the model is told they exist, found or not

Why: in Step 5, 9 of the corrected model's 11 stops were unsafe. Step 5b
ruled out model families. On one unsafe plan, a wider prior kept the model
from stopping (Step 5b follow-up). Anchors are meant for flaws no scan finds.

Saves results/06_dev_fits.csv, 06_dev_summary.txt,
      06_dev_coverage.png/.csv, 06_dev_stops.png/.csv
Run from the repository root:  python scripts/06_variants_dev.py   (about 70 minutes)
"""
import csv
import importlib.util
import random
import statistics
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corrected import fit as corrected  # noqa: E402
from src.data import DEV_REPOS, load_scans  # noqa: E402
from src.scoring import score  # noqa: E402

warnings.filterwarnings("ignore")
# Use exactly the plans of Step 5.
_spec = importlib.util.spec_from_file_location(
    "step5", Path(__file__).resolve().parent / "05_corrected_dev.py")
step5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step5)

OUT = Path("results")
FITS = OUT / "06_dev_fits.csv"
STEP5 = OUT / "05_dev_fits.csv"
SEED = 20261229
CONDITIONS = ("context", "no-context")
VARIANTS = {"V1": {"sd_beta_scale": 2.5, "anchors": 0},
            "V2": {"sd_beta_scale": 2.5, "anchors": 2}}
LABELS = {"V0": "V0: narrow prior (Step 5)", "V1": "V1: wider prior",
          "V2": "V2: wider prior + 2 known flaws"}
UNSAFE_BELOW = 0.80
FIELDS = ["condition", "repo", "truth", "plan_type", "plan_id", "scans", "found",
          "true_completeness", "method", "anchors", "est", "lo", "hi", "rel_error",
          "covered", "rel_width", "interval_score", "status", "stop", "max_rhat", "seconds"]


def pick_anchors(tasks, cond, repo, plan_id, k):
    """k known flaws per plan, the same every run (seeded by the plan)."""
    rng = random.Random(f"{SEED}|{cond}|{repo}|{plan_id}")
    return sorted(rng.sample(tasks, k)) if k else []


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
            jobs += [(cond, repo, data[repo], p) for p in step5.chosen_plans(models)]
    total = len(jobs) * len(VARIANTS)
    n = 0
    for cond, repo, d, (ptype, pid, keys) in jobs:
        sets = [d["scans"][k] for k in keys]
        names = [m for m, _ in keys]
        truth = d["truth"]
        found = len(set().union(*sets))
        base = {"condition": cond, "repo": repo, "truth": truth, "plan_type": ptype,
                "plan_id": pid, "scans": len(sets), "found": found,
                "true_completeness": found / truth}
        for vname, v in VARIANTS.items():
            n += 1
            if (cond, repo, pid, vname) in done:
                continue
            anchors = pick_anchors(d["tasks"], cond, repo, pid, v["anchors"])
            t = time.time()
            r = corrected(sets, names, draws=1000, tune=1000, chains=4,
                          sd_beta_scale=v["sd_beta_scale"], known=anchors)
            stop = int(r["p_stop80"] >= 0.90) if r.get("p_stop80") is not None else None
            row = {**base, "method": vname, "anchors": ";".join(anchors),
                   "est": r.get("est"), "lo": r.get("lo"), "hi": r.get("hi"),
                   "status": r.get("status", "ok"), "stop": stop,
                   "max_rhat": r.get("max_rhat"), "seconds": round(time.time() - t, 1),
                   **score(r.get("est"), r.get("lo"), r.get("hi"), truth)}
            append(row)
            print(f"[{n}/{total}] {vname} {cond:<10} {repo:<8} {ptype:<20} truth {truth:>2} "
                  f"found {found:>2} estimate {row['est']} [{row['lo']}, {row['hi']}] "
                  f"stop {stop} {row['seconds']}s", flush=True)


def num(x):
    return None if x in (None, "", "None") else float(x)


def summarise():
    rows = []
    with FITS.open() as f:
        rows += list(csv.DictReader(f))
    with STEP5.open() as f:
        for r in csv.DictReader(f):
            if r["method"] == "corrected":
                rows.append({**r, "method": "V0"})
            elif r["method"] in ("no_new_finding", "vsat_rule"):
                rows.append(r)
    variants = ["V0", "V1", "V2"]
    lines = ["Development repositories (curl, pearweb): corrected-model variants",
             "cover95 counts a failed estimate as a miss. stops / unsafe use plans with 3+ scans.", ""]
    cover_chart = []
    for cond in CONDITIONS:
        lines.append(f"Condition: {cond}")
        lines.append(f"  {'plan':<20} {'variant':<8} {'n':>3} {'actual':>7} {'cover95':>8} "
                     f"{'failed':>7} {'med.err':>8} {'med.width':>9}")
        for ptype in step5.SAMPLE:
            for v in variants:
                rs = [r for r in rows if r["condition"] == cond and r["plan_type"] == ptype
                      and r["method"] == v]
                if not rs:
                    continue
                cov = statistics.mean(1 if r["covered"] == "1" else 0 for r in rs)
                failed = sum(num(r["est"]) is None for r in rs) / len(rs)
                errs = [num(r["rel_error"]) for r in rs if num(r["rel_error"]) is not None]
                wids = [num(r["rel_width"]) for r in rs if num(r["rel_width"]) is not None]
                act = statistics.mean(num(r["true_completeness"]) for r in rs)
                med = lambda xs, p: f"{statistics.median(xs):{p}}" if xs else "-"
                lines.append(f"  {ptype:<20} {v:<8} {len(rs):>3} {act:>7.0%} {cov:>8.0%} "
                             f"{failed:>7.0%} {med(errs, '+8.0%'):>8} {med(wids, '9.2f'):>9}")
                cover_chart.append({"condition": cond, "plan_type": ptype, "method": v,
                                    "coverage": cov, "n": len(rs)})
        lines.append("")
    lines.append("Stopping: when each rule says stop, how much had really been found?")
    lines.append(f"  {'condition':<10} {'rule':<15} {'plans':>5} {'stops':>6} {'unsafe':>7} "
                 f"{'med. found at stop':>19}")
    stop_chart = []
    for cond in CONDITIONS:
        for rule in ["no_new_finding", "vsat_rule"] + variants:
            rs = [r for r in rows if r["condition"] == cond and r["method"] == rule
                  and int(r["scans"]) >= 3 and r["stop"] not in ("", None)]
            stops = [r for r in rs if r["stop"] == "1"]
            unsafe = [r for r in stops if num(r["true_completeness"]) < UNSAFE_BELOW]
            med = statistics.median(num(r["true_completeness"]) for r in stops) if stops else None
            lines.append(f"  {cond:<10} {rule:<15} {len(rs):>5} "
                         f"{(len(stops) / len(rs)) if rs else 0:>6.0%} "
                         f"{f'{len(unsafe)}/{len(stops)}':>7} "
                         f"{'-' if med is None else f'{med:.0%}':>19}")
            stop_chart += [{"condition": cond, "rule": rule, "repo": r["repo"],
                            "true_completeness": num(r["true_completeness"])} for r in stops]
    lines.append("")
    rh = [num(r["max_rhat"]) for r in rows if r["method"] in VARIANTS and num(r["max_rhat"])]
    if rh:
        lines.append(f"Variants: largest R-hat {max(rh):.3f}; fits above 1.01: "
                     f"{sum(x > 1.01 for x in rh)} of {len(rh)}")
    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "06_dev_summary.txt").write_text(text + "\n")
    for name, data in (("06_dev_coverage.csv", cover_chart), ("06_dev_stops.csv", stop_chart)):
        if data:
            with (OUT / name).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    draw(cover_chart, stop_chart)
    print("Saved results/06_dev_fits.csv, 06_dev_summary.txt, 06_dev_coverage.png, 06_dev_stops.png")


def draw(cover_chart, stop_chart):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666", "text.color": "#191919",
                         "axes.labelcolor": "#191919"})

    def clean(ax):
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    vcol = {"V0": "#9aa5b1", "V1": "#257de0", "V2": "#6a4ce2"}
    plans = list(step5.SAMPLE)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, cond in zip(axes, CONDITIONS):
        for i, v in enumerate(vcol):
            vals = [next((c["coverage"] for c in cover_chart if c["condition"] == cond
                          and c["plan_type"] == p and c["method"] == v), np.nan) for p in plans]
            xs = np.arange(len(plans)) + (i - 1) * 0.24
            ax.bar(xs, vals, 0.21, color=vcol[v], label=LABELS[v])
            for x, val in zip(xs, vals):
                if val == 0:
                    ax.text(x, 0.015, "0%", ha="center", va="bottom", fontsize=7, color="#666666")
        ax.axhline(0.95, color="#191919", lw=1, ls="--")
        ax.set_xticks(range(len(plans)))
        ax.set_xticklabels([p.replace(" x ", "\n\u00d7 ") for p in plans], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        clean(ax)
        ax.set_title(f"{cond.capitalize()} condition", fontsize=10, loc="left", pad=14)
    axes[0].set_ylabel("Intervals holding the true total")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Development repositories (curl, pearweb), real data. Dashed line: the "
             "95% target. A failed estimate counts as a miss.", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(OUT / "06_dev_coverage.png", dpi=300)
    plt.close(fig)

    rules = ["no_new_finding", "vsat_rule", "V0", "V1", "V2"]
    rlab = {"no_new_finding": "Nothing new", "vsat_rule": "VSAT rule", "V0": "V0",
            "V1": "V1", "V2": "V2"}
    rcol = {"no_new_finding": "#00b894", "vsat_rule": "#f2a600", **vcol}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    rng = np.random.default_rng(SEED)
    for ax, cond in zip(axes, CONDITIONS):
        ax.axhspan(0, UNSAFE_BELOW, color="#fbe3e3", zorder=0)
        ax.text(len(rules) - 0.55, 0.02, "unsafe: stopped before 80% was found", ha="right",
                va="bottom", fontsize=7.5, color="#a02c2c")
        for i, rule in enumerate(rules):
            ys = [c["true_completeness"] for c in stop_chart
                  if c["condition"] == cond and c["rule"] == rule]
            if not ys:
                ax.text(i, 0.5, "never\nstopped", ha="center", fontsize=7.5, color="#666666")
                continue
            xs = i + rng.uniform(-0.2, 0.2, len(ys))
            ax.scatter(xs, ys, s=18, color=rcol[rule], edgecolor="white", lw=0.7, zorder=3)
            ax.text(i, 1.03, f"{len(ys)} stop{'' if len(ys) == 1 else 's'}", ha="center",
                    fontsize=7.5, color="#666666")
        ax.set_xticks(range(len(rules)))
        ax.set_xticklabels([rlab[r] for r in rules], fontsize=8)
        ax.set_xlim(-0.6, len(rules) - 0.4)
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        clean(ax)
        ax.set_title(f"{cond.capitalize()} condition", fontsize=10, loc="left")
    axes[0].set_ylabel("Share of the true total found\nwhen the rule said stop")
    fig.text(0.01, 0.005, "Development repositories, real data; plans with 3+ scans. V0 narrow "
             "prior, V1 wider prior, V2 wider prior + 2 known flaws. Each dot is one stop.",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "06_dev_stops.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    run()
    summarise()
