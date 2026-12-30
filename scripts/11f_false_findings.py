"""Step 11f: false findings (analysis plan, objection 8).

The main analysis counts only findings the judge matched to a CVE, a best
case: in practice a team cannot tell false findings from real ones, and
false findings seen by one scan only look like hard real flaws, which
inflates the estimate. This simulation adds false findings to the Step 7
simulated repositories and refits Chao2 and V1.

False findings follow Tal et al. (2026): across 250 runs, 80 of 161 distinct
findings outside the reference set appeared in only one of five identical
runs and 22 in all five. A two-kind model matches both shares: 16% of a
model's false findings are "sticky" (found in each run with chance 0.90) and
84% are "one-off" (chance 0.18). False findings belong to one model only (no
two models share one), the case that most inflates the count of findings
seen once. Their number is set so that a model's runs report, on average,
r false findings per real one: precision 0.90 (r = 1/9) and 0.60 (r = 2/3),
the range of precision Tal et al. report (59% to 92%).

The true total and true completeness count real flaws only; the methods see
real and false findings alike. Same seeds, plans and settings as Step 7 (2
chains x 1,000 draws), 50 repetitions per scenario and noise level.

  python scripts/11f_false_findings.py --scenario A --noise high
  python scripts/11f_false_findings.py --summary-only
  python scripts/11f_false_findings.py --quick      2 repetitions, short sampling
Saves results/11f_ff_<scenario>_<noise>.csv, 11f_false_findings_summary.txt
"""
import csv
import importlib.util
import statistics
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corrected import fit_isolated  # noqa: E402
from src.estimators import chao2, frequency_counts  # noqa: E402
from src.scoring import score  # noqa: E402

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location(
    "step7", Path(__file__).resolve().parent / "07_final_simulation.py")
step7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step7)

OUT = Path("results")
SEED = 20261229
NOISE = {"low": 1 / 9, "high": 2 / 3}
STICKY, Q_STICKY, Q_ONEOFF = 0.16, 0.90, 0.18
REPS = 50
FIELDS = ["scenario", "noise", "rep", "truth", "plan_type", "method", "found_real", "found_all",
          "true_completeness", "est", "lo", "hi", "rel_error", "covered", "rel_width",
          "interval_score", "decision", "max_rhat"]


def add_false(scans, scenario, noise, rep):
    rng = np.random.default_rng([SEED, ord(scenario), rep, 7, int(noise == "high")])
    out = {k: set(v) for k, v in scans.items()}
    mean_q = STICKY * Q_STICKY + (1 - STICKY) * Q_ONEOFF
    for j in range(step7.J):
        real_per_run = np.mean([len(scans[(j, k)]) for k in range(step7.K)])
        n_false = rng.poisson(NOISE[noise] * max(real_per_run, 0.5) / mean_q)
        q = np.where(rng.random(n_false) < STICKY, Q_STICKY, Q_ONEOFF)
        for k in range(step7.K):
            out[(j, k)] |= {f"false-{j}-{c}" for c in range(n_false) if rng.random() < q[c]}
    return out


def run(scenario, noise, reps=REPS, draws=1000, tune=1000, chains=2, prefix="11f_ff"):
    path = OUT / f"{prefix}_{scenario}_{noise}.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {(r["rep"], r["plan_type"], r["method"]) for r in csv.DictReader(f)}
    OUT.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for rep in range(reps):
            truth, real = step7.simulate(scenario, rep)
            noisy = add_false(real, scenario, noise, rep)
            for ptype, keys in step7.PLANS.items():
                sets = [noisy[k] for k in keys]
                fr = len(set().union(*[real[k] for k in keys]))
                fa = len(set().union(*sets))
                base = {"scenario": scenario, "noise": noise, "rep": rep, "truth": truth,
                        "plan_type": ptype, "found_real": fr, "found_all": fa,
                        "true_completeness": fr / truth}
                for method in ("chao2", "V1"):
                    if (str(rep), ptype, method) in done:
                        continue
                    if method == "chao2":
                        r = chao2(frequency_counts(sets))
                        r.setdefault("decision", "")
                    else:
                        r = fit_isolated(sets, [f"m{j}" for j, _ in keys], draws=draws,
                                         tune=tune, chains=chains)
                    s = score(r.get("est"), r.get("lo"), r.get("hi"), truth)
                    if r.get("decision") == "not enough evidence":
                        s["covered"] = 0
                    if s["covered"] is None:
                        s["covered"] = 0
                    w.writerow({**base, "method": method, "est": r.get("est"), "lo": r.get("lo"),
                                "hi": r.get("hi"), "decision": r.get("decision"),
                                "max_rhat": r.get("max_rhat"), **s})
                    f.flush()
            print(f"{scenario} {noise} rep {rep} done", flush=True)


def summarise(prefix="11f_ff"):
    rows = []
    for p in sorted(OUT.glob(f"{prefix}_*_*.csv")):
        with p.open() as f:
            rows += list(csv.DictReader(f))
    sim = OUT / "07_sim_fits_A.csv"
    base = []
    for s in ("A", "B"):
        p = OUT / f"07_sim_fits_{s}.csv"
        if p.exists():
            with p.open() as f:
                base += [r for r in csv.DictReader(f) if r["method"] in ("chao2", "V1")
                         and int(r["rep"]) < REPS]
    L = ["False findings added to the Step 7 simulation (precision 0.90 = low noise, 0.60 = high)",
         "'none' is the Step 7 result on the same repetitions.", "",
         f"  {'scen.':<6} {'plan':<20} {'method':<7} {'noise':<6} {'n':>4} {'cover95':>8} "
         f"{'med.err':>8} {'stops':>6} {'unsafe':>7}"]
    for scen in ("A", "B"):
        for ptype in step7.PLANS:
            for m in ("chao2", "V1"):
                for noise in ("none", "low", "high"):
                    if noise == "none":
                        rs = [r for r in base if r["scenario"] == scen and r["plan_type"] == ptype
                              and r["method"] == m]
                    else:
                        rs = [r for r in rows if r["scenario"] == scen and r["plan_type"] == ptype
                              and r["method"] == m and r["noise"] == noise]
                    if not rs:
                        continue
                    cov = statistics.mean(int(r["covered"] == "1") for r in rs)
                    errs = [float(r["rel_error"]) for r in rs if r["rel_error"] not in ("", "None")]
                    st = [r for r in rs if r.get("decision") == "stop"]
                    un = sum(float(r["true_completeness"]) < 0.8 for r in st)
                    L.append(f"  {scen:<6} {ptype:<20} {m:<7} {noise:<6} {len(rs):>4} {cov:>8.0%} "
                             f"{statistics.median(errs) if errs else float('nan'):>+8.0%} "
                             f"{len(st) if m == 'V1' else '-':>6} {(f'{un}/{len(st)}' if m == 'V1' else '-'):>7}")
            L.append("")
    text = "\n".join(L)
    print(text)
    (OUT / "11f_false_findings_summary.txt").write_text(text + "\n")


def main():
    a = sys.argv[1:]
    if "--quick" in a:
        for noise in NOISE:
            run("A", noise, reps=2, draws=300, tune=300, chains=2, prefix="11f_quick")
        summarise(prefix="11f_quick")
        return
    if "--summary-only" in a:
        summarise()
        return
    s, n = (a[a.index(k) + 1] for k in ("--scenario", "--noise"))
    if s not in ("A", "B") or n not in NOISE:
        sys.exit("scenario A or B; noise low or high")
    run(s, n)


if __name__ == "__main__":
    main()
