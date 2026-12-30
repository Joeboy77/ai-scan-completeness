"""Step 9e: do the simulation results depend on fits that had not settled?

With 2 chains, 233 of 1,199 simulation fits had R-hat above 1.01 (largest 1.047).
This recomputes the final simulation's coverage for V1 and V2 with those fits
left out, beside the coverage with all fits (analysis plan, Section 9).
Reads results/07_sim_fits_A.csv and 07_sim_fits_B.csv.
Saves results/09e_convergence.txt
Run from the repository root:  python scripts/09e_convergence.py
"""
import csv
from pathlib import Path

OUT = Path("results")
PLANS = ["1 model x 4 scans", "4 models x 1 scan", "10 models x 4 scans"]
METHODS = ["V1", "V2k2", "V2k5"]


def main():
    rows = []
    for s in ("A", "B"):
        p = OUT / f"07_sim_fits_{s}.csv"
        if p.exists():
            with p.open() as f:
                rows += [r for r in csv.DictReader(f) if r["method"] in METHODS]
    rh = lambda r: float(r["max_rhat"]) if r["max_rhat"] not in ("", None, "None") else None
    L = ["Final simulation: coverage with all fits, and without fits whose R-hat exceeds 1.01", "",
         f"  {'scenario':<8} {'plan':<20} {'method':<6} {'all fits':>14} {'settled only':>16} {'left out':>9}"]
    biggest = 0.0
    for scen in ("A", "B"):
        for plan in PLANS:
            for m in METHODS:
                rs = [r for r in rows if r["scenario"] == scen and r["plan_type"] == plan
                      and r["method"] == m]
                if not rs:
                    continue
                ok = [r for r in rs if rh(r) is None or rh(r) <= 1.01]
                cov = lambda xs: sum(r["covered"] == "1" for r in xs) / len(xs) if xs else None
                a, b = cov(rs), cov(ok)
                if b is not None:
                    biggest = max(biggest, abs(a - b))
                L.append(f"  {scen:<8} {plan:<20} {m:<6} {a:>8.0%} ({len(rs):>3}) "
                         f"{'-' if b is None else f'{b:.0%}':>9} ({len(ok):>3}) {len(rs) - len(ok):>9}")
    n_bad = sum(1 for r in rows if rh(r) is not None and rh(r) > 1.01)
    L += ["", f"Fits with R-hat above 1.01: {n_bad} of {len(rows)}. "
              f"Largest change in coverage from leaving them out: {biggest:.0%} points."]
    text = "\n".join(L)
    print(text)
    (OUT / "09e_convergence.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
