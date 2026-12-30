"""Step 9f (exploratory, not in the locked plan): how many safe stops does V1
give up for its safety?

The locked rule stops when P(completeness >= 80%) >= 0.90. Step 8 recorded the
decision, not the probability, so V1 was refitted on the same test plans with
the same seeds and settings (check 9f run of 08_test_repos.py --v1-only), now
saving the probability. This script:
  1. checks that the refits reproduce the Step 8 V1 decisions and estimates;
  2. lowers the certainty required (0.95 down to 0.50) and counts, for each
     level, the stops, the unsafe stops (under 80% truly found) and the share of
     ready plans (80% or more truly found) where V1 stops;
  3. sets the two rules in use (no new finding, VSAT) beside the curve.
Plans with 3 or more scans, both conditions pooled, as in Step 8.
Saves results/09f_tradeoff.txt and 09f_tradeoff.png
"""
import csv
from pathlib import Path

import numpy as np

OUT = Path("results")
CONDS = ("context", "no-context")
LEVELS = [0.95, 0.90, 0.80, 0.70, 0.60, 0.50]
TARGET = 0.80


def rows(prefix):
    out = []
    for p in sorted(OUT.glob(f"{prefix}_*_*.csv")):
        if p.stem.split("_")[-1] in CONDS:
            with p.open() as f:
                out += list(csv.DictReader(f))
    return out


def tally(stopped):
    """stopped: list of (true_completeness, stops?)"""
    st = [c for c, s in stopped if s]
    ready = [s for c, s in stopped if c >= TARGET]
    unsafe = sum(c < TARGET for c in st)
    return len(st), unsafe, sum(ready), len(ready)


def main():
    v1 = [r for r in rows("09f_probs") if r["method"] == "V1" and int(r["scans"]) >= 3]
    base = [r for r in rows("08_test") if int(r["scans"]) >= 3]
    if not v1:
        print("No 09f results found.")
        return
    key = lambda r: (r["condition"], r["repo"], r["plan_id"])
    old = {key(r): r for r in base if r["method"] == "V1"}
    L = ["Exploratory: what V1's safety costs in stops (plans with 3+ scans, both conditions)", ""]
    same_d = sum(old.get(key(r), {}).get("decision") == r["decision"] for r in v1)
    same_e = sum(old.get(key(r), {}).get("est") == r["est"] for r in v1)
    L.append(f"Reproducibility: refits match Step 8 V1 in decision {same_d}/{len(v1)}, "
             f"in estimate {same_e}/{len(v1)}")
    L += ["", f"  {'rule':<46} {'stops':>6} {'unsafe':>12} {'ready plans stopped':>21}"]
    curve = []
    for lv in LEVELS:
        s = [(float(r["true_completeness"]),
              r["decision"] != "not enough evidence" and r["p_stop80"] not in ("", "None")
              and float(r["p_stop80"]) >= lv) for r in v1]
        n, u, h, rd = tally(s)
        curve.append((lv, n, u, h, rd))
        tag = " (locked rule)" if lv == 0.90 else ""
        L.append(f"  {'V1, P(80% found) at least ' + f'{lv:.2f}' + tag:<46} {n:>6} "
                 f"{u:>4}/{n:<3} {'' if not n else f'{u / n:.0%}':>4} {h:>9}/{rd} {h / rd:>5.0%}")
    ref = {}
    for rule in ("no_new_finding", "vsat_rule"):
        s = [(float(r["true_completeness"]), r["decision"] == "stop")
             for r in base if r["method"] == rule]
        n, u, h, rd = tally(s)
        ref[rule] = (n, u, h, rd)
        L.append(f"  {rule:<46} {n:>6} {u:>4}/{n:<3} {'' if not n else f'{u / n:.0%}':>4} "
                 f"{h:>9}/{rd} {h / rd:>5.0%}")
    L += ["", "Not in the locked plan: reported as exploratory. The locked rule and its "
              "result (H5) stand as reported in Step 8."]
    text = "\n".join(L)
    print(text)
    (OUT / "09f_tradeoff.txt").write_text(text + "\n")
    draw(curve, ref)


def draw(curve, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    xs = [h / rd for _, n, u, h, rd in curve]
    ys = [u / n if n else 0 for _, n, u, h, rd in curve]
    ax.plot(xs, ys, "-o", color="#2a6f97", lw=2, ms=6)
    for (lv, n, u, h, rd), x, y in zip(curve, xs, ys):
        ax.annotate(f"{lv:.2f}" + (" locked" if lv == 0.90 else ""), (x, y),
                    textcoords="offset points", xytext=(6, -3), fontsize=8, color="#333")
    names = {"no_new_finding": "no new finding", "vsat_rule": "VSAT rule"}
    for (rule, (n, u, h, rd)), dy in zip(ref.items(), (8, -14)):
        ax.plot(h / rd, u / n if n else 0, "s", color="#c0392b", ms=7)
        ax.annotate(names[rule], (h / rd, u / n if n else 0), textcoords="offset points",
                    xytext=(-9, dy), ha="right", fontsize=8, color="#c0392b")
    ax.text(0.02, 0.97, "V1 at each certainty level", transform=ax.transAxes,
            fontsize=8, color="#2a6f97", va="top")
    ax.set_xlabel("ready plans where the rule stops (80%+ truly found)")
    ax.set_ylabel("unsafe stops (share of stops under 80% found)")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(color="#e6e6e6", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "09f_tradeoff.png", dpi=300)


if __name__ == "__main__":
    main()
