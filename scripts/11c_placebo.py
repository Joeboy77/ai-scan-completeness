"""Step 11c: width-matched placebo for H4 (analysis plan, Section 5).

For each interval a method gives on a Step 8 test plan, a placebo interval of
the same width is placed to start at the count found: [found, found + width].
If a method's interval covers the truth no better than its placebo, its
location carries no information beyond its width. Coverage and interval
score (Gneiting and Raftery, 2007) for both, repositories weighted equally,
both conditions. Failed estimates and 'not enough evidence' count as misses
for the method and its placebo alike.
A V1 interval almost always starts at the count found (its lower bound is the
count found in most plans), so for V1 the width-matched placebo is nearly its
own interval and cannot separate it from chance. A second, stricter placebo
is therefore added (an extension, not in the locked plan): a fixed reach
[found, found x (1 + c)] with one constant c for every plan, chosen on the test
data itself so that its coverage equals V1's (an advantage V1 does not have).
If V1's interval score beats it, V1's width adapts usefully to each plan.
Saves results/11c_placebo.txt
"""
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scoring import score  # noqa: E402

OUT = Path("results")
CONDS = ("context", "no-context")
METHODS = ("chao2", "loglinear", "V1", "V2")
num = lambda x: None if x in ("", "None", None) else float(x)


def main():
    rows = []
    for p in sorted(OUT.glob("08_test_*_*.csv")):
        if p.stem.split("_")[-1] in CONDS:
            with p.open() as f:
                rows += [r for r in csv.DictReader(f) if r["method"] in METHODS]
    L = ["Width-matched placebo (H4): does each interval beat one of the same width that starts at the count found?", "",
         f"  {'condition':<11} {'method':<10} {'plans':>5} {'cover':>6} {'placebo':>8} {'int.score':>10} {'placebo':>8}"]
    for cond in CONDS:
        for m in METHODS:
            rs = [r for r in rows if r["condition"] == cond and r["method"] == m]
            by = {}
            for r in rs:
                truth, found = float(r["truth"]), float(r["found"])
                lo, hi = num(r["lo"]), num(r["hi"])
                ok = lo is not None and hi is not None and r.get("decision") != "not enough evidence"
                real = int(r["covered"] == "1")
                if ok:
                    w = hi - lo
                    pl = score(found, found, found + w, truth)
                    plc, pls = pl["covered"], pl["interval_score"]
                    rsc = num(r["interval_score"])
                else:
                    plc, pls, rsc = 0, None, None
                by.setdefault(r["repo"], []).append((real, plc, rsc, pls))
            mean = lambda i: statistics.mean(statistics.mean(v[i] for v in vs) for vs in by.values())
            med = lambda i: statistics.median([v[i] for vs in by.values() for v in vs if v[i] is not None])
            L.append(f"  {cond:<11} {m:<10} {len(rs):>5} {mean(0):>6.0%} {mean(1):>8.0%} "
                     f"{med(2):>10.2f} {med(3):>8.2f}")
    # Fixed-reach placebo, tuned on the test data to V1's coverage
    v1 = [r for r in rows if r["method"] == "V1"]
    usable = lambda r: num(r["lo"]) is not None and r.get("decision") != "not enough evidence"
    def eq_cov(c):
        by = {}
        for r in v1:
            f, tr = float(r["found"]), float(r["truth"])
            by.setdefault((r["condition"], r["repo"]), []).append(int(f <= tr <= f * (1 + c)) if usable(r) else 0)
        return statistics.mean(statistics.mean(v) for v in by.values())
    target = statistics.mean(statistics.mean(int(r["covered"] == "1") for r in v1
                                             if (r["condition"], r["repo"]) == k)
                             for k in {(r["condition"], r["repo"]) for r in v1})
    lo_c, hi_c = 0.0, 20.0
    for _ in range(60):
        mid = (lo_c + hi_c) / 2
        lo_c, hi_c = (mid, hi_c) if eq_cov(mid) < target else (lo_c, mid)
    c = hi_c
    sc_v1 = [num(r["interval_score"]) for r in v1 if usable(r) and num(r["interval_score"]) is not None]
    sc_pl = [score(float(r["found"]), float(r["found"]), float(r["found"]) * (1 + c),
                   float(r["truth"]))["interval_score"] for r in v1 if usable(r)]
    L += ["", f"Lower bound equal to the count found: V1 "
              f"{sum(usable(r) and abs(num(r['lo']) - float(r['found'])) < 1e-9 for r in v1)} of "
              f"{sum(usable(r) for r in v1)} usable intervals",
          f"Fixed-reach placebo [found, found x (1 + {c:.2f})], tuned to V1's coverage of {target:.0%} "
          f"(both conditions): placebo coverage {eq_cov(c):.0%}",
          f"  median interval score: V1 {statistics.median(sc_v1):.2f}, fixed-reach placebo "
          f"{statistics.median(sc_pl):.2f}; mean: V1 {statistics.mean(sc_v1):.2f}, placebo "
          f"{statistics.mean(sc_pl):.2f}"]
    text = "\n".join(L)
    print(text)
    (OUT / "11c_placebo.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
