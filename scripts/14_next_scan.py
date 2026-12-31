"""Step 14 (exploratory, revision 1): is the next batch of scans worth running?

Uses the Step 10 forecasts (results/10_fc_*.csv): for each test plan and each of
three next steps (two more runs of the same model, one new model, five new
models), V1's forecast of the number of new CVEs (10%, 50% and 90% quantiles),
Chao's forecast, and the number the next scans actually found. No new fits.

A rule says "run" or "skip" for each batch. For each rule we report how many
batches it runs, how many of those found a new CVE, how many new CVEs it
captures, and how many batches it skipped that would have found one. Then a
simple cost framing: if a batch costs c, in units of the value of finding one
CVE, a rule's net value is the sum over the batches it runs of (new CVEs - c).
The oracle runs exactly the batches that find more than c.

Plans whose seen scans found nothing have no V1 forecast; the V1 rules run them.

  python scripts/14_next_scan.py
Saves results/14_next_scan.txt
"""
import csv
import statistics
from pathlib import Path

OUT = Path("results")
COSTS = (0.25, 0.5, 1.0, 2.0)


def load():
    rows = []
    for p in sorted(OUT.glob("10_fc_*.csv")):
        with p.open() as f:
            rows += list(csv.DictReader(f))
    for r in rows:
        r["new"] = int(float(r["actual_new"]))
        for q in ("q10", "q50", "q90"):
            r[q] = None if r[q] in ("", "None") else float(r[q])
        r["chao"] = float(r["chao_forecast"])
    return rows


RULES = {
    "always run": lambda r: True,
    "never run": lambda r: False,
    "V1: median forecast >= 1": lambda r: r["q50"] is None or r["q50"] >= 1,
    "V1: 90% quantile >= 1": lambda r: r["q90"] is None or r["q90"] >= 1,
    "V1: 90% quantile >= 2": lambda r: r["q90"] is None or r["q90"] >= 2,
    "Chao: forecast >= 0.5": lambda r: r["chao"] >= 0.5,
    "Chao: forecast >= 1": lambda r: r["chao"] >= 1,
}


def main():
    rows = load()
    total_new = sum(r["new"] for r in rows)
    useful = sum(r["new"] >= 1 for r in rows)
    L = [f"Next-batch decisions on the Step 10 forecasts (exploratory): {len(rows)} batches, "
         f"{useful} of them found at least one new CVE, {total_new} new CVEs in all; "
         f"{sum(r['q50'] is None for r in rows)} batches have no V1 forecast", "",
         f"  {'rule':<28} {'run':>5} {'found new':>10} {'CVEs caught':>12} {'skipped, would find':>20}"]
    for name, rule in RULES.items():
        run = [r for r in rows if rule(r)]
        skip = [r for r in rows if not rule(r)]
        hit = sum(r["new"] >= 1 for r in run)
        caught = sum(r["new"] for r in run)
        L.append(f"  {name:<28} {len(run):>5} {hit:>4} ({hit / len(run) if run else 0:>3.0%}) "
                 f"{caught:>5} ({caught / total_new:>3.0%}) {sum(r['new'] >= 1 for r in skip):>13} of {len(skip)}")
    L += ["", "By next step, rule 'V1: 90% quantile >= 1' (runs / of which found new; skipped / would find):"]
    for sit in sorted({r["situation"] for r in rows}):
        rs = [r for r in rows if r["situation"] == sit]
        run = [r for r in rs if RULES["V1: 90% quantile >= 1"](r)]
        skip = [r for r in rs if r not in run]
        L.append(f"  {sit:<26} {len(run):>4} / {sum(r['new'] >= 1 for r in run):<4} "
                 f"{len(skip):>4} / {sum(r['new'] >= 1 for r in skip)}")
    L += ["", "Net value, sum over batches run of (new CVEs - c), c = cost of a batch in CVEs:",
          "  " + f"{'rule':<28}" + "".join(f"{'c = ' + str(c):>11}" for c in COSTS)]
    for name, rule in [*RULES.items(), ("oracle (knows the outcome)", None)]:
        vals = []
        for c in COSTS:
            run = [r for r in rows if (r["new"] > c if rule is None else rule(r))]
            vals.append(sum(r["new"] - c for r in run))
        L.append(f"  {name:<28}" + "".join(f"{v:>11.0f}" for v in vals))
    best = {c: max(((sum(r["new"] - c for r in rows if rule(r)), n) for n, rule in RULES.items()))
            for c in COSTS}
    L += ["", "Best rule by cost: " + "; ".join(f"c = {c}: {n} ({v:.0f})" for c, (v, n) in best.items())]
    text = "\n".join(L)
    print(text)
    (OUT / "14_next_scan.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
