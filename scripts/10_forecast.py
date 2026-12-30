"""Step 10: forecast how many new flaws further scans would find (analysis
plan, Section 10, H8).

For each plan the model sees the first scans and forecasts how many flaws, not
yet found by any of them, the next scans would find. The next scans are then
looked up in HoF-Bench and the forecast is scored.

  Situation                                 seen                      next scans
  "same model, 2 more runs"                 1 model x 2 runs          its other 2 runs
  "add one new model"                       3 models x 1 run          1 run of a 4th model
  "add five new models"                     5 models x 2 runs         1 run of each of 5 other models

H8 holds if the 80% forecast interval (10th to 90th percentile of the
posterior predictive count) contains the actual count in at least 75% of the
plans. A standard forecast (Chao et al., 2014, incidence extrapolation from
Chao2) is scored beside it, by absolute error of the point forecast.

V1 is used, as locked. Models are exchangeable under V1, so "a new model"
means a model drawn from the population of models: V1 does not rank which
model to add next. 20 plans per situation, chosen with seed 20261229.

  python scripts/10_forecast.py --repo openssl --condition context   one cell (Actions matrix)
  python scripts/10_forecast.py --summary-only                       verdict and chart
  python scripts/10_forecast.py --dev-check                          curl, 2 plans per situation, short sampling
Saves results/10_fc_{repo}_{condition}.csv, 10_forecast_summary.txt, 10_forecast.png
"""
import argparse
import csv
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corrected import fit_isolated  # noqa: E402
from src.data import load_scans  # noqa: E402

OUT = Path("results")
SEED = 20261229
TEST = ["fogproject", "gnutls", "httpd", "openemr", "openssl", "wekan"]
CONDS = ["context", "no-context"]
SITUATIONS = ["same model, 2 more runs", "add one new model", "add five new models"]
N_PLANS = 20
RUNS = (1, 2, 3, 4)
FIELDS = ["repo", "condition", "situation", "plan", "found_so_far", "actual_new",
          "q10", "q50", "q90", "inside80", "chao_forecast", "decision", "max_rhat"]


def plans_for(models, n, rng):
    out = {s: [] for s in SITUATIONS}
    for _ in range(n):
        m = rng.choice(models)
        seen = rng.sample(RUNS, 2)
        out[SITUATIONS[0]].append(([(m, r) for r in seen],
                                   [(m, r) for r in RUNS if r not in seen], [(m, 2)]))
        ms = rng.sample(models, 4)
        out[SITUATIONS[1]].append(([(x, rng.choice(RUNS)) for x in ms[:3]],
                                   [(ms[3], rng.choice(RUNS))], [(None, 1)]))
        ms = rng.sample(models, 10)
        seen5 = [(x, r) for x in ms[:5] for r in rng.sample(RUNS, 2)]
        out[SITUATIONS[2]].append((seen5, [(x, rng.choice(RUNS)) for x in ms[5:]],
                                   [(None, 1)] * 5))
    return out


def chao_forecast(found_sets, t_more):
    """Chao et al. (2014), incidence data: expected new species in t_more more
    sampling units, using the bias-corrected Chao2 count of unseen ones."""
    T = len(found_sets)
    counts = {}
    for fs in found_sets:
        for f in fs:
            counts[f] = counts.get(f, 0) + 1
    q1 = sum(v == 1 for v in counts.values())
    q2 = sum(v == 2 for v in counts.values())
    if q1 == 0 or T < 2:
        return 0.0
    f0 = (T - 1) / T * q1 * (q1 - 1) / (2 * (q2 + 1))
    if f0 <= 0:
        return 0.0
    return f0 * (1 - (1 - q1 / (T * f0 + q1)) ** t_more)


def run_cell(repo, cond, n_plans, draws, tune, chains, prefix="10_fc"):
    data = load_scans(cond)[repo]
    scans = data["scans"]
    models = sorted({m for m, _ in scans})
    rng = random.Random(f"{SEED}|{repo}|{cond}")
    plans = plans_for(models, n_plans, rng)
    path = OUT / f"{prefix}_{repo}_{cond}.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {(r["situation"], r["plan"]) for r in csv.DictReader(f)}
    OUT.mkdir(exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for sit in SITUATIONS:
            for i, (seen, nxt, spec) in enumerate(plans[sit]):
                pid = f"{i:02d}:" + ";".join(f"{m.split('/')[-1]}#{r}" for m, r in seen + nxt)
                if (sit, pid) in done:
                    continue
                found_sets = [scans[s] for s in seen]
                so_far = set().union(*found_sets)
                actual = len(set().union(*[scans[s] for s in nxt]) - so_far)
                r = fit_isolated(found_sets, [m for m, _ in seen], draws=draws, tune=tune,
                                 chains=chains, forecast=spec)
                fc = r.get("forecast") or {}
                row = {"repo": repo, "condition": cond, "situation": sit, "plan": pid,
                       "found_so_far": len(so_far), "actual_new": actual,
                       "q10": fc.get("q10"), "q50": fc.get("q50"), "q90": fc.get("q90"),
                       "inside80": int(fc != {} and fc["q10"] <= actual <= fc["q90"]),
                       "chao_forecast": round(chao_forecast(found_sets, len(nxt)), 3),
                       "decision": r.get("decision"), "max_rhat": r.get("max_rhat")}
                w.writerow(row)
                f.flush()
                band = (f"V1 80% [{row['q10']:.0f}, {row['q90']:.0f}] median {row['q50']:.0f}"
                        if fc else f"V1 no forecast ({r.get('status')}; counted as a miss)")
                print(f"{repo:<10} {cond:<10} {sit:<24} found {len(so_far):>2}  actual new "
                      f"{actual:>2}  {band}  Chao {row['chao_forecast']:.1f}", flush=True)


def summarise(prefix="10_fc", repos=TEST):
    rows = []
    for repo in repos:
        for cond in CONDS:
            p = OUT / f"{prefix}_{repo}_{cond}.csv"
            if p.exists():
                with p.open() as f:
                    rows += list(csv.DictReader(f))
    if not rows:
        print("No forecast results found.")
        return
    num = lambda x: float(x) if x not in ("", None, "None") else None
    L = [f"Forecast of new flaws found by the next scans: {len(rows)} plans, "
         f"{len({r['repo'] for r in rows})} repositories", "",
         f"  {'situation':<26} {'condition':<11} {'plans':>5} {'80% interval holds':>19} "
         f"{'V1 abs. error':>14} {'Chao abs. error':>16}"]
    for sit in SITUATIONS:
        for cond in CONDS:
            rs = [r for r in rows if r["situation"] == sit and r["condition"] == cond]
            if not rs:
                continue
            cov = np.mean([r["inside80"] == "1" for r in rs])
            e1 = np.mean([abs(num(r["q50"]) - int(r["actual_new"])) for r in rs if num(r["q50"]) is not None])
            e2 = np.mean([abs(num(r["chao_forecast"]) - int(r["actual_new"])) for r in rs])
            L.append(f"  {sit:<26} {cond:<11} {len(rs):>5} {cov:>18.0%} {e1:>14.2f} {e2:>16.2f}")
    # repo-equal share, and a bootstrap over repositories
    repos_ = sorted({r["repo"] for r in rows})
    per_repo = {rp: np.mean([r["inside80"] == "1" for r in rows if r["repo"] == rp]) for rp in repos_}
    overall = np.mean([r["inside80"] == "1" for r in rows])
    repo_eq = float(np.mean(list(per_repo.values())))
    rng = np.random.default_rng(SEED)
    boots = [np.mean([per_repo[rp] for rp in rng.choice(repos_, len(repos_))]) for _ in range(5000)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    L += ["", f"Share of plans whose 80% interval holds the actual count: {overall:.0%} "
              f"(repositories weighted equally {repo_eq:.0%}, bootstrap over repositories "
              f"{lo:.0%} to {hi:.0%})",
          f"H8 (at least 75%): {'holds' if repo_eq >= 0.75 else 'fails'}",
          "Plans where the seen scans found nothing get no forecast and count as misses "
          "(Section 5). Among plans with a forecast: "
          + (f"{np.mean([r['inside80'] == '1' for r in rows if num(r['q50']) is not None]):.0%}"
             if any(num(r["q50"]) is not None for r in rows) else "none"),
          "Per repository: " + "; ".join(f"{rp} {v:.0%}" for rp, v in per_repo.items())]
    under = sum(int(r["actual_new"]) > num(r["q90"]) for r in rows if num(r["q90"]) is not None)
    over = sum(int(r["actual_new"]) < num(r["q10"]) for r in rows if num(r["q10"]) is not None)
    nofc = sum(num(r["q50"]) is None for r in rows)
    L.append(f"Misses: actual above the interval {under}, below it {over}, no forecast {nofc}")
    rh = [num(r["max_rhat"]) for r in rows if num(r["max_rhat"]) is not None]
    if rh:
        L.append(f"Fits with R-hat above 1.01: {sum(x > 1.01 for x in rh)} of {len(rh)}")
    text = "\n".join(L)
    print("\n" + text)
    (OUT / ("10_forecast_summary.txt" if prefix == "10_fc" else f"{prefix}_summary.txt")).write_text(text + "\n")
    draw(rows, prefix)


def draw(rows, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
    for ax, sit in zip(axes, SITUATIONS):
        rs = [r for r in rows if r["situation"] == sit and r["q50"] not in ("", "None")]
        if not rs:
            continue
        rs.sort(key=lambda r: float(r["q50"]))
        x = np.arange(len(rs))
        q10 = np.array([float(r["q10"]) for r in rs]); q90 = np.array([float(r["q90"]) for r in rs])
        q50 = np.array([float(r["q50"]) for r in rs]); act = np.array([int(r["actual_new"]) for r in rs])
        ins = np.array([r["inside80"] == "1" for r in rs])
        allr = [r for r in rows if r["situation"] == sit]
        ax.vlines(x, q10, q90, color="#b9c4d6", lw=2, label="80% forecast interval")
        ax.plot(x, q50, "_", color="#4a5a75", ms=6, label="forecast median")
        ax.plot(x[ins], act[ins], "o", ms=3.5, color="#2a6f97", label="actual, inside")
        ax.plot(x[~ins], act[~ins], "o", ms=4, color="#c0392b", label="actual, outside")
        ax.set_title(f"{sit} ({np.mean([r['inside80'] == '1' for r in allr]):.0%} inside)", fontsize=9, loc="left")
        ax.set_xticks([]); ax.set_xlabel("plans, sorted by forecast", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("new flaws found by the next scans")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / ("10_forecast.png" if prefix == "10_fc" else f"{prefix}.png"), dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo"); ap.add_argument("--condition")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--dev-check", action="store_true")
    a = ap.parse_args()
    if a.dev_check:
        run_cell("curl", "context", 2, 500, 500, 2, prefix="10_devcheck")
        summarise(prefix="10_devcheck", repos=["curl"])
        return
    if not a.summary_only:
        repos = [a.repo] if a.repo else TEST
        conds = [a.condition] if a.condition else CONDS
        for rp in repos:
            for c in conds:
                run_cell(rp, c, N_PLANS, 2000, 2000, 4)
    if a.summary_only or not a.repo:
        summarise()


if __name__ == "__main__":
    main()
