"""Figures of the paper, drawn from the archived results only.

  python scripts/12_paper_figures.py
Saves paper/figures/fig*.pdf
"""
import csv
import glob
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path("paper/figures")
R = Path("results")
CONDS = ("context", "no-context")
COL = {"V1": "#257de0", "chao2": "#f47230", "V2": "#00b894", "loglinear": "#f2a600",
       "rule": "#ee7fac", "grey": "#9a9a9a", "ink": "#191919", "ink2": "#666666"}
NAME = {"chao2": "Chao2", "loglinear": "Log-linear", "V1": "V1", "V2": "V2"}
PLANS = ["1 model x 4 scans", "4 models x 1 scan", "2 models x 2 scans", "10 models x 4 scans"]
PLAN_LABEL = {"1 model x 4 scans": "1 model × 4 runs", "4 models x 1 scan": "4 models × 1 run",
              "2 models x 2 scans": "2 models × 2 runs", "10 models x 4 scans": "10 models × 4 runs"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
    "xtick.color": COL["ink2"], "ytick.color": COL["ink2"], "axes.labelcolor": COL["ink"],
    "axes.titlecolor": COL["ink"], "pdf.fonttype": 42})


def clean(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)


def rows(pattern):
    out = []
    for p in sorted(glob.glob(str(R / pattern))):
        if Path(p).stem.split("_")[-1] in CONDS or "_ff_" in p:
            with open(p) as f:
                out += list(csv.DictReader(f))
    return out


num = lambda x: None if x in ("", "None", None) else float(x)
pct = plt.FuncFormatter(lambda v, _: f"{v:.0%}")


def fig_coverage():
    rs = rows("08_test_*_*.csv")
    methods = ["chao2", "loglinear", "V1", "V2"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
    for ax, plan in zip(axes, PLANS):
        for i, m in enumerate(methods):
            per = {}
            for r in rs:
                if r["plan_type"] == plan and r["method"] == m:
                    per.setdefault((r["condition"], r["repo"]), []).append(int(r["covered"] == "1"))
            vals = [statistics.mean(v) for v in per.values()]
            y = len(methods) - 1 - i
            jit = np.linspace(-0.18, 0.18, len(vals))
            ax.scatter(vals, y + jit, s=7, color=COL[m], alpha=0.35, lw=0)
            ax.scatter([statistics.mean(vals)], [y], s=34, color=COL[m], edgecolor="white", lw=0.6, zorder=3)
        ax.axvline(0.95, color=COL["ink2"], lw=0.7, ls=(0, (3, 2)))
        ax.set_xlim(-0.04, 1.04)
        ax.xaxis.set_major_formatter(pct)
        ax.set_xticks([0, 0.5, 0.95])
        ax.set_title(PLAN_LABEL[plan], loc="left")
        clean(ax)
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([NAME[m] for m in reversed(methods)])
    fig.supxlabel("Share of plans whose 95% interval holds the true number of CVEs (large dot: mean over the 12 repository-condition cells; small dots: each cell)", fontsize=7.5, y=0.03)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig_coverage.pdf")


def fig_stopping():
    probs = [r for r in rows("09f_probs_*_*.csv") if int(r["scans"]) >= 3]
    base = [r for r in rows("08_test_*_*.csv") if int(r["scans"]) >= 3]
    def tally(pairs):
        st = [c for c, s in pairs if s]
        ready = [s for c, s in pairs if c >= 0.8]
        return (sum(c < 0.8 for c in st) / len(st) if st else 0.0), sum(ready) / len(ready)
    curve = []
    for lv in (0.95, 0.90, 0.80, 0.70, 0.60, 0.50):
        u, h = tally([(float(r["true_completeness"]), r["decision"] != "not enough evidence"
                       and num(r["p_stop80"]) is not None and float(r["p_stop80"]) >= lv) for r in probs])
        curve.append((lv, u, h))
    ref = {k: tally([(float(r["true_completeness"]), r["decision"] == "stop")
                     for r in base if r["method"] == k]) for k in ("no_new_finding", "vsat_rule")}
    seq = rows("11d_seq_*_*.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    a.plot([c[2] for c in curve], [c[1] for c in curve], "-o", color=COL["V1"], ms=4, lw=1.4)
    for lv, u, h in curve:
        a.annotate(f"{lv:.2f}" + ("  (locked)" if lv == 0.90 else ""), (h, u), xytext=(5, -3),
                   textcoords="offset points", fontsize=6.8, color=COL["ink2"])
    names = {"no_new_finding": "No new finding", "vsat_rule": "VSAT rule"}
    for k, (u, h) in ref.items():
        a.plot(h, u, "s", color=COL["rule"], ms=5)
        a.annotate(names[k], (h, u), xytext=(-5, 6), textcoords="offset points", ha="right",
                   fontsize=7, color=COL["ink"])
    a.text(0.98, 0.04, "line: V1, by required certainty\nsquares: rules in use",
           transform=a.transAxes, ha="right", va="bottom", fontsize=6.5, color=COL["ink2"])
    a.set_xlabel("Ready plans where the rule stops")
    a.set_ylabel("Unsafe stops (share of stops)")
    a.set_title("(a) Fixed scan plans", loc="left")
    a.set_xlim(-0.02, 0.7); a.set_ylim(-0.03, 1.0)
    a.xaxis.set_major_formatter(pct); a.yaxis.set_major_formatter(pct)
    clean(a, "both")
    rules = ["no_new_finding", "vsat_rule", "V1"]
    labels = ["No new\nfinding", "VSAT rule", "V1"]
    x = np.arange(3)
    for kind, off, alpha in (("single", -0.19, 0.45), ("mixed", 0.19, 1.0)):
        st, un = [], []
        for rule in rules:
            rs = [r for r in seq if r["kind"] == kind and r["rule"] == rule]
            s = [r for r in rs if r["stopped"] == "1"]
            st.append(len(s) / len(rs))
            un.append(sum(float(r["completeness_at_stop"]) < 0.8 for r in s) / len(rs))
        b.bar(x + off, st, 0.36, color=COL["grey"], alpha=alpha * 0.6,
              label=f"stopped ({'one model' if kind == 'single' else 'mixed models'})")
        b.bar(x + off, un, 0.36, color=COL["rule"], alpha=alpha,
              label=f"stopped unsafely ({'one model' if kind == 'single' else 'mixed models'})")
    b.set_xticks(x); b.set_xticklabels(labels)
    b.set_ylabel("Share of scan sequences"); b.yaxis.set_major_formatter(pct)
    b.set_ylim(0, 1.05)
    b.set_title("(b) Scans arriving one at a time", loc="left")
    b.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    clean(b, "y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_stopping.pdf", bbox_inches="tight")


def fig_forecast():
    rs = rows("10_fc_*_*.csv")
    sits = ["same model, 2 more runs", "add one new model", "add five new models"]
    lab = {"same model, 2 more runs": "(a) Same model, 2 more runs",
           "add one new model": "(b) One new model", "add five new models": "(c) Five new models"}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for ax, sit in zip(axes, sits):
        allr = [r for r in rs if r["situation"] == sit]
        r2 = sorted([r for r in allr if num(r["q50"]) is not None],
                    key=lambda r: (float(r["q50"]), float(r["q90"])))
        x = np.arange(len(r2))
        q10 = np.array([float(r["q10"]) for r in r2]); q90 = np.array([float(r["q90"]) for r in r2])
        act = np.array([int(r["actual_new"]) for r in r2]); ins = np.array([r["inside80"] == "1" for r in r2])
        ax.fill_between(x, q10 - 0.3, q90 + 0.3, step="mid", color=COL["V1"], alpha=0.18, lw=0,
                        label="80% forecast interval")
        jit = (np.random.default_rng(1).random(len(x)) - 0.5) * 0.3
        ax.scatter(x[ins], act[ins] + jit[ins], s=3, color=COL["V1"], lw=0, label="actual, inside")
        ax.scatter(x[~ins], act[~ins] + jit[~ins], s=6, color=COL["chao2"], lw=0, label="actual, outside")
        share = statistics.mean(r["inside80"] == "1" for r in allr)
        ax.set_title(f"{lab[sit]}\n{share:.0%} of actual counts inside", loc="left", fontsize=7.8)
        ax.set_xticks([]); ax.set_xlabel("Plans, sorted by forecast")
        clean(ax, "y")
    axes[0].set_ylabel("New CVEs found by the next scans")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left", markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_forecast.pdf")


def fig_identifiability():
    key = lambda r: (r["condition"], r["repo"], r["plan_id"])
    base = {key(r): r for r in rows("08_test_*_*.csv") if r["method"] == "V1"}
    sets = [("V1 (locked priors)", base.values(), COL["V1"])]
    for v, label, c in (("wide", "V1, wider priors", COL["V2"]), ("mix", "Two-group difficulty", COL["chao2"])):
        sets.append((label, rows(f"11e_{v}_*_*.csv"), c))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.3, 1]})
    for label, rs, c in sets:
        v = sorted(float(r["hi"]) / float(r["truth"]) for r in rs if num(r["hi"]) is not None)
        a.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=1.3, label=label)
    a.axvline(1.0, color=COL["ink2"], lw=0.7, ls=(0, (3, 2)))
    a.text(0.93, 0.9, "upper end =\ntrue number", fontsize=6.6, color=COL["ink2"], ha="right")
    a.set_xscale("log"); a.set_xticks([0.5, 1, 2, 5, 10]); a.set_xticklabels(["0.5", "1", "2", "5", "10"])
    a.set_xlabel("Upper end of the 95% interval / true number of CVEs")
    a.set_ylabel("Share of plans (cumulative)"); a.yaxis.set_major_formatter(pct)
    a.set_title("(a) Same data, three models", loc="left")
    a.legend(frameon=False, loc="lower right", fontsize=6.8)
    clean(a, "both")
    labels, given, refused = [], [], []
    for label, rs, c in sets:
        rs = list(rs)
        ans = [r for r in rs if r["decision"] != "not enough evidence" and num(r["lo"]) is not None]
        labels.append(label.replace(" (locked priors)", "\n(locked)").replace(", wider", ",\nwider").replace(" difficulty", "\ndifficulty"))
        given.append(statistics.mean(r["covered"] == "1" for r in ans))
        refused.append(1 - len(ans) / len(rs))
    x = np.arange(len(labels))
    b.bar(x - 0.18, given, 0.34, color=COL["V1"], label="intervals given that hold the truth")
    b.bar(x + 0.18, refused, 0.34, color=COL["grey"], label="answered 'not enough evidence'")
    for i, (g, rf) in enumerate(zip(given, refused)):
        b.text(i - 0.18, g + 0.02, f"{g:.0%}", ha="center", fontsize=6.8)
        b.text(i + 0.18, rf + 0.02, f"{rf:.0%}", ha="center", fontsize=6.8)
    b.set_xticks(x); b.set_xticklabels(labels, fontsize=6.8)
    b.set_ylim(0, 1.12); b.yaxis.set_major_formatter(pct)
    b.set_title("(b) Coverage of the intervals given, and refusals", loc="left")
    b.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1)
    clean(b, "y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_identifiability.pdf", bbox_inches="tight")


def fig_vsat():
    with open(R / "09a_vsat.csv") as f:
        rs = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    ax.plot([0, 1], [0, 1], color=COL["ink2"], lw=0.7, ls=(0, (3, 2)))
    for r in rs:
        x = float(r["recall"])
        lo, mid, hi = (num(r["v1_comp_lo"]), num(r["v1_completeness"]), num(r["v1_comp_hi"]))
        weak = r["decision"] == "not enough evidence"
        c = COL["grey"] if weak else COL["V1"]
        if mid is not None:
            ax.plot([x, x], [lo, hi], color=c, lw=0.8, alpha=0.7)
            ax.plot(x, mid, "o", color=c, ms=3.5)
        if num(r["vsat_completeness"]) is not None:
            ax.plot(x + 0.012, float(r["vsat_completeness"]), "x", color=COL["chao2"], ms=4, mew=0.9)
    ax.plot([], [], "o-", color=COL["V1"], ms=3.5, lw=0.8, label="V1, 95% interval")
    ax.plot([], [], "o-", color=COL["grey"], ms=3.5, lw=0.8, label="V1, 'not enough evidence'")
    ax.plot([], [], "x", color=COL["chao2"], ms=4, label="VSAT (Chao2) estimate")
    ax.set_xlabel("Share of planted flaws actually found")
    ax.set_ylabel("Estimated completeness")
    ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct)
    ax.set_xlim(-0.03, 1.05); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=1)
    clean(ax, "both")
    fig.tight_layout()
    fig.savefig(OUT / "fig_vsat.pdf", bbox_inches="tight")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (fig_coverage, fig_stopping, fig_forecast, fig_identifiability, fig_vsat):
        fn()
        print("drew", fn.__name__)
