"""Step 9a: external test on VSAT (analysis plan, Section 10).

VSAT audited real web applications with planted flaws, scanning each one with
8 "lenses" (one model, different prompts). For every run, V1 is fitted to the
run's incidence table (data/vsat/, CC BY 4.0) and its completeness is checked
against the share of planted flaws the run found:

  check   the same rule for V1 and for VSAT's own estimate (Chao2): the number
          of planted flaws found must lie in the central 95% of
          Binomial(planted, c) for some completeness c inside the method's 95%
          interval. V1 answering "not enough evidence" is reported separately
          and counts as a miss

Lens condition "cdiv" = 8 different lenses (8 scanners); "chom" = one lens run
8 times (one scanner, 8 scans). For grav the second attempt is used.
Caveat: the incidence tables contain all findings, not only planted flaws.

Saves results/09a_vsat.csv, 09a_vsat_summary.txt, 09a_vsat.png
Run from the repository root:  python scripts/09a_vsat_external.py   (about 20 minutes)
"""
import csv
import json
import statistics
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corrected import fit  # noqa: E402

warnings.filterwarnings("ignore")
VSAT = Path("data/vsat")
OUT = Path("results")
FITS = OUT / "09a_vsat.csv"
SEED = 20261229
SKIP = {"grav-cdiv-r1-attempt1"}  # superseded by attempt 2
FIELDS = ["run", "app", "condition", "findings", "lenses", "planted", "planted_found",
          "recall", "v1_est", "v1_lo", "v1_hi", "v1_completeness", "v1_comp_lo",
          "v1_comp_hi", "v1_predictive_lo", "v1_predictive_hi", "v1_consistent",
          "vsat_completeness", "vsat_comp_lo", "vsat_comp_hi", "vsat_consistent",
          "decision", "max_rhat"]


def runs():
    for p in sorted(VSAT.glob("*.merged-incidence.csv")):
        rid = p.name.replace(".merged-incidence.csv", "")
        if rid in SKIP:
            continue
        summ = json.loads((VSAT / f"{rid}.summary.json").read_text())
        with p.open() as f:
            rows = list(csv.DictReader(f))
        lenses = [c for c in rows[0] if c != "finding"] if rows else []
        sets = [{r["finding"] for r in rows if r[c] == "1"} for c in lenses]
        yield rid, summ, lenses, sets


def done():
    if not FITS.exists():
        return set()
    with FITS.open() as f:
        return {r["run"] for r in csv.DictReader(f)}


def run_all():
    OUT.mkdir(exist_ok=True)
    finished = done()
    rng = np.random.default_rng(SEED)
    for rid, summ, lenses, sets in runs():
        if rid in finished or not lenses:
            continue
        cond = summ.get("condition", rid.split("-")[1])
        names = ["lens"] * len(lenses) if cond == "chom" else lenses
        a, b = (int(x) for x in summ["seed_recall_strict"].split("/"))
        r = fit(sets, names)  # locked settings: 4 chains x 2,000 draws
        found = len(set().union(*sets))
        comp = found / r["N_draws"]
        pred = rng.binomial(b, np.clip(comp, 0, 1))
        plo, phi = np.quantile(pred, [0.025, 0.975])
        m = summ["merged"]
        vlo, vhi = m.get("C_hat_ci95") or (None, None)
        row = {"run": rid, "app": summ["app"], "condition": cond, "findings": found,
               "lenses": len(lenses), "planted": b, "planted_found": a, "recall": a / b,
               "v1_est": r["est"], "v1_lo": r["lo"], "v1_hi": r["hi"],
               "v1_completeness": float(np.median(comp)),
               "v1_comp_lo": float(np.quantile(comp, 0.025)),
               "v1_comp_hi": float(np.quantile(comp, 0.975)),
               "v1_predictive_lo": int(plo), "v1_predictive_hi": int(phi),
               "v1_consistent": int(r["decision"] != "not enough evidence" and _binom_ok(
                   a, b, float(np.quantile(comp, 0.025)), float(np.quantile(comp, 0.975)))),
               "vsat_completeness": m.get("C_hat"), "vsat_comp_lo": vlo, "vsat_comp_hi": vhi,
               "vsat_consistent": (None if vlo is None else
                                   int(_binom_ok(a, b, vlo, vhi))),
               "decision": r["decision"], "max_rhat": r["max_rhat"]}
        new = not FITS.exists()
        with FITS.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"{rid:<26} findings {found:>3}  planted found {a}/{b}  V1 completeness "
              f"{row['v1_completeness']:.2f} [{row['v1_comp_lo']:.2f}, {row['v1_comp_hi']:.2f}]  "
              f"VSAT {m.get('C_hat')}  {row['decision']}, "
              f"{'consistent' if row['v1_consistent'] else 'NOT consistent'}",
              flush=True)


def _binom_ok(a, b, lo, hi):
    """Is a/b consistent with VSAT's completeness interval? True if some value in
    [lo, hi] puts a inside the central 95% of Binomial(b, value)."""
    from scipy.stats import binom
    for c in np.linspace(lo, hi, 101):
        if binom.ppf(0.025, b, c) <= a <= binom.ppf(0.975, b, c):
            return True
    return False


def summarise():
    with FITS.open() as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    v1 = sum(r["v1_consistent"] == "1" for r in rows)
    vs = [r for r in rows if r["vsat_consistent"] not in ("", None)]
    vsok = sum(r["vsat_consistent"] == "1" for r in vs)
    gap_v1 = [float(r["v1_completeness"]) - float(r["recall"]) for r in rows]
    gap_vs = [float(r["vsat_completeness"]) - float(r["recall"]) for r in rows
              if r["vsat_completeness"] not in ("", None)]
    L = [f"VSAT external test: {n} runs, {len({r['app'] for r in rows})} applications", "",
         f"  {'run':<26} {'planted found':>13} {'V1 completeness':>22} {'VSAT':>6}  V1 check",
         *[f"  {r['run']:<26} {r['planted_found']:>6}/{r['planted']:<6} "
           f"{float(r['v1_completeness']):>6.2f} [{float(r['v1_comp_lo']):.2f}, {float(r['v1_comp_hi']):.2f}] "
           f"{r['vsat_completeness']:>9}  "
           f"{'not enough evidence' if r['decision'] == 'not enough evidence' else ('ok' if r['v1_consistent'] == '1' else 'MISS')}"
           for r in rows], "",
         f"Runs where the planted-flaw count is consistent with the estimate (same rule): "
         f"V1 {v1}/{n}; VSAT (Chao2) {vsok}/{len(vs)}",
         f"V1 answered 'not enough evidence' in "
         f"{sum(r['decision'] == 'not enough evidence' for r in rows)}/{n} runs (counted as misses)",
         f"Median (estimated completeness - planted-flaw recall): V1 {statistics.median(gap_v1):+.2f}; "
         f"VSAT {statistics.median(gap_vs):+.2f}",
         "Caveat: incidence tables include all findings, so 'completeness' covers planted and other findings."]
    # The same runs for both methods: those where VSAT reports an interval
    both = [r for r in vs]
    L.append(f"On the {len(both)} runs where VSAT reports an interval: V1 consistent "
             f"{sum(r['v1_consistent'] == '1' for r in both)}, VSAT consistent "
             f"{sum(r['vsat_consistent'] == '1' for r in both)}")
    # Stops: a stop is unsafe if fewer than 80% of the planted flaws were found
    stops = [r for r in rows if r["decision"] == "stop"]
    bad = [r for r in stops if float(r["recall"]) < 0.8]
    L.append(f"V1 stops: {len(stops)}; unsafe by planted-flaw recall below 0.8: {len(bad)} "
             f"({', '.join(r['run'] + ' ' + r['planted_found'] + '/' + r['planted'] for r in bad) or 'none'})")
    vclaim = [r for r in vs if float(r["vsat_completeness"]) >= 0.8]
    vbad = [r for r in vclaim if float(r["recall"]) < 0.8]
    L.append(f"VSAT estimate at or above 0.8 (read as complete): {len(vclaim)} runs; planted-flaw "
             f"recall below 0.8 in {len(vbad)}")
    weak = [r for r in rows if r["decision"] == "not enough evidence"]
    if weak:
        L.append("Where V1 said 'not enough evidence', VSAT estimated: "
                 + "; ".join(f"{r['run']} {r['vsat_completeness'] or '-'} (planted found "
                             f"{r['planted_found']}/{r['planted']})" for r in weak))
    rh = [float(r["max_rhat"]) for r in rows if r["max_rhat"]]
    L.append(f"V1 convergence: largest R-hat {max(rh):.3f}")
    text = "\n".join(L)
    print("\n" + text)
    (OUT / "09a_vsat_summary.txt").write_text(text + "\n")
    draw(rows)


def draw(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666", "text.color": "#191919"})
    rows = sorted(rows, key=lambda r: float(r["recall"]))
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(rows) + 1.4))
    for i, r in enumerate(rows):
        ax.plot([float(r["v1_comp_lo"]), float(r["v1_comp_hi"])], [i + 0.15] * 2,
                color="#257de0", lw=2)
        ax.plot(float(r["v1_completeness"]), i + 0.15, "o", color="#257de0", ms=5)
        if r["vsat_comp_lo"] not in ("", None):
            ax.plot([float(r["vsat_comp_lo"]), float(r["vsat_comp_hi"])], [i - 0.15] * 2,
                    color="#f47230", lw=2)
            ax.plot(float(r["vsat_completeness"]), i - 0.15, "o", color="#f47230", ms=5)
        ax.plot(float(r["recall"]), i, "D", color="#191919", ms=5, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([r["run"] for r in rows], fontsize=7.5)
    ax.set_xlim(0, 1.02)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color="#257de0", marker="o", lw=2, label="V1 completeness, 95%"),
                       Line2D([], [], color="#f47230", marker="o", lw=2, label="VSAT (Chao2), 95%"),
                       Line2D([], [], color="#191919", marker="D", lw=0, label="Planted flaws found")],
              loc="lower right", fontsize=7.5, frameon=False)
    ax.set_xlabel("Completeness")
    fig.text(0.01, 0.005, "VSAT runs (CC BY 4.0). Each row is one audit run.", fontsize=7,
             color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(OUT / "09a_vsat.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    if "--summary-only" not in sys.argv:
        run_all()
    summarise()
