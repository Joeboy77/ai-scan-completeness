"""Step 8: the locked analysis on the TEST repositories (analysis plan, Sections 3-5).

Run once. Methods and settings are fixed in docs/analysis-plan.pdf (tag plan-locked).

Repositories: fogproject, gnutls, httpd, openemr, openssl, wekan (76 CVEs), both
conditions. Scan plans: exactly those of Step 5 (same seed):
  1 model x 4 scans (all 10), 4 models x 1 scan (20), 2 models x 2 scans (20),
  10 models x 4 scans (1).
Methods:
  baselines  count_found, chao2, ichao2, jackknife1, jackknife2, coverage,
             loglinear, ratio (Chao2 scaled by the Step 2 calibration),
             no_new_finding and vsat_rule (stopping only)
  V1         main method (src/corrected.py defaults)
  V2         V1 plus known flaws: min(5, CVEs // 3), drawn at random per plan
Bayesian fits: 4 chains x 2,000 draws after 2,000 warm-up, target acceptance 0.95;
a fit with R-hat above 1.01 is refitted once with 4,000 draws, and both are kept.

One results file per repository and condition (results/08_test_<repo>_<cond>.csv),
so the GitHub Actions workflow can run them side by side; rerun to resume.
Usage:
  python scripts/08_test_repos.py --repo wekan --condition context   one job
  python scripts/08_test_repos.py --summary-only                     summary and charts
  python scripts/08_test_repos.py --dev-check                        code check on a
                                     development repository only (curl, 3 plans)
Options used only by the Step 9 robustness runs (defaults reproduce Step 8):
  --prefix NAME     results files NAME_<repo>_<cond>.csv and NAME_summary.txt
  --match lenient   count the judge's "match" or "partial" verdicts as found (check 9b)
  --v1-only         fit V1 only, no baselines or V2 (check 9f)
"""
import csv
import importlib.util
import json
import random
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corrected import fit_isolated  # noqa: E402
from src.data import DEV_REPOS, load_scans  # noqa: E402
from src.estimators import METHODS as BASELINES, frequency_counts  # noqa: E402
from src.loglinear import fit as loglinear  # noqa: E402
from src.scoring import score  # noqa: E402
from src.stopping import RULES  # noqa: E402

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location(
    "step5", Path(__file__).resolve().parent / "05_corrected_dev.py")
step5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step5)

OUT = Path("results")
PREFIX = "08_test"
SEED = 20261229
CONDITIONS = ("context", "no-context")
DRAWS, TUNE, CHAINS, REFIT_DRAWS = 2000, 2000, 4, 4000
STOP_TARGET = 0.80
MAX_KNOWN = 5
INTERVAL_METHODS = ["chao2", "loglinear", "V1", "V2"]
DECISION_METHODS = ["no_new_finding", "vsat_rule", "V1", "V2"]
FIELDS = ["condition", "repo", "truth", "plan_type", "plan_id", "scans", "found",
          "true_completeness", "method", "known", "est", "lo", "hi", "rel_error",
          "covered", "rel_width", "interval_score", "decision", "status", "max_rhat",
          "refit", "seconds", "p_stop80"]
MATCH = "strict"
V1_ONLY = False


def test_repos(data):
    return sorted(set(data) - set(DEV_REPOS))


def path_for(repo, cond):
    return OUT / f"{PREFIX}_{repo}_{cond}.csv"


def done_keys(path):
    if not path.exists():
        return set()
    with path.open() as f:
        return {(r["plan_id"], r["method"]) for r in csv.DictReader(f)}


def append(path, row):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in FIELDS})


def bayes(sets, names, known):
    r = fit_isolated(sets, names, draws=DRAWS, tune=TUNE, chains=CHAINS, known=known)
    refit = 0
    if r.get("max_rhat") is not None and r["max_rhat"] > 1.01:
        r = fit_isolated(sets, names, draws=REFIT_DRAWS, tune=TUNE, chains=CHAINS,
                         known=known)
        refit = 1
    r["refit"] = refit
    return r


def run(repo, cond, plans_limit=None):
    OUT.mkdir(exist_ok=True)
    data = load_scans(cond, match=MATCH)
    d = data[repo]
    truth, scans = d["truth"], d["scans"]
    models = sorted({m for m, _ in scans})
    plans = step5.chosen_plans(models)
    if plans_limit:
        plans = plans[:plans_limit]
    path = path_for(repo, cond)
    done = done_keys(path)
    calib = json.loads((OUT / "02_ratio_calibration.json").read_text())
    k_known = min(MAX_KNOWN, truth // 3)
    n_bayes = 2 * len(plans)
    n = 0
    for ptype, pid, keys in plans:
        sets = [scans[k] for k in keys]
        names = [m for m, _ in keys]
        found = len(set().union(*sets))
        base = {"condition": cond, "repo": repo, "truth": truth, "plan_type": ptype,
                "plan_id": pid, "scans": len(sets), "found": found,
                "true_completeness": found / truth}
        fc = frequency_counts(sets)
        # Baselines (fast)
        for name, fn in ({} if V1_ONLY else BASELINES).items():
            if (pid, name) in done:
                continue
            r = fn(fc)
            append(path, {**base, "method": name, "est": r["est"], "lo": r["lo"],
                          "hi": r["hi"], **score(r["est"], r["lo"], r["hi"], truth)})
        if not V1_ONLY and (pid, "loglinear") not in done:
            r = loglinear(sets, names)
            append(path, {**base, "method": "loglinear", "est": r["est"], "lo": r["lo"],
                          "hi": r["hi"], "status": r["model"],
                          **score(r["est"], r["lo"], r["hi"], truth)})
        if not V1_ONLY and (pid, "ratio") not in done:
            c2 = BASELINES["chao2"](fc)["est"]
            med = calib.get(f"{cond}|{ptype}")
            est = c2 / (1 + med) if (c2 is not None and med is not None and med > -1) else None
            append(path, {**base, "method": "ratio", "est": est,
                          **score(est, None, None, truth)})
        if len(sets) >= 3 and not V1_ONLY:
            for rule, fn in RULES.items():
                if (pid, rule) not in done:
                    append(path, {**base, "method": rule,
                                  "decision": "stop" if fn(sets) else "continue"})
        # Corrected model, main (V1) and with known flaws (V2)
        for method, k in ((("V1", 0),) if V1_ONLY else (("V1", 0), ("V2", k_known))):
            n += 1
            if (pid, method) in done:
                continue
            rng = random.Random(f"{SEED}|test|{cond}|{repo}|{pid}|{k}")
            known = sorted(rng.sample(d["tasks"], k)) if k else []
            t = time.time()
            r = bayes(sets, names, known)
            s = score(r.get("est"), r.get("lo"), r.get("hi"), truth)
            if r.get("decision") == "not enough evidence":
                s["covered"] = 0
            row = {**base, "method": method, "known": ";".join(known), "est": r.get("est"),
                   "lo": r.get("lo"), "hi": r.get("hi"), "decision": r.get("decision"),
                   "status": r.get("status", "ok"), "max_rhat": r.get("max_rhat"),
                   "refit": r.get("refit"), "seconds": round(time.time() - t, 1),
                   "p_stop80": r.get("p_stop80"), **s}
            append(path, row)
            print(f"[{n}/{n_bayes}] {repo} {cond} {ptype:<20} {method} truth {truth} "
                  f"found {found} est {row['est']} [{row['lo']}, {row['hi']}] "
                  f"{row['decision']} {row['seconds']}s", flush=True)


# --------------------------------------------------------------------------- summary
def num(x):
    return None if x in (None, "", "None") else float(x)


def load_all():
    rows = []
    # Only the per-repository result files, never the chart tables this script writes
    for p in sorted(OUT.glob(f"{PREFIX}_*_*.csv")):
        if p.stem.split("_")[-1] not in CONDITIONS:
            continue
        with p.open() as f:
            rows += list(csv.DictReader(f))
    return rows


def repo_mean(rows, fn):
    """Mean of fn over plans within each repository, then over repositories."""
    by = {}
    for r in rows:
        by.setdefault(r["repo"], []).append(r)
    vals = [statistics.mean(fn(x) for x in rs) for rs in by.values()]
    return statistics.mean(vals) if vals else None, by


def covered(r):
    return 1 if r["covered"] == "1" else 0


def summarise():
    rows = load_all()
    if not rows:
        print("No test results yet.")
        return
    repos = sorted({r["repo"] for r in rows})
    plan_types = list(step5.SAMPLE)
    L = [f"Test repositories: {', '.join(repos)}",
         "Each repository weighted equally. cover95 counts a failed estimate or",
         "'not enough evidence' as a miss. Unsafe = stops with under 80% found;",
         "missed = plans with 80%+ found where the rule did not stop.", ""]
    cov_chart, stop_chart = [], []
    for cond in CONDITIONS:
        cr = [r for r in rows if r["condition"] == cond]
        if not cr:
            continue
        L.append(f"Condition: {cond}")
        L.append(f"  {'plan':<20} {'method':<11} {'plans':>5} {'actual':>7} {'cover95':>8} "
                 f"{'answer':>7} {'med.err':>8} {'med.width':>9} {'int.score':>9}")
        for ptype in plan_types:
            for m in ["count_found", "chao2", "ichao2", "jackknife1", "jackknife2",
                      "coverage", "ratio", "loglinear", "V1", "V2"]:
                rs = [r for r in cr if r["plan_type"] == ptype and r["method"] == m]
                if not rs:
                    continue
                has_int = m in INTERVAL_METHODS
                cov = repo_mean(rs, covered)[0] if has_int else None
                act = repo_mean(rs, lambda r: num(r["true_completeness"]))[0]
                ans = [r for r in rs if num(r["est"]) is not None
                       and r.get("decision") != "not enough evidence"]
                errs = [num(r["rel_error"]) for r in ans if num(r["rel_error"]) is not None]
                wids = [num(r["rel_width"]) for r in ans if num(r["rel_width"]) is not None]
                isc = [num(r["interval_score"]) for r in ans if num(r["interval_score"]) is not None]
                med = lambda xs, p: f"{statistics.median(xs):{p}}" if xs else "-"
                L.append(f"  {ptype:<20} {m:<11} {len(rs):>5} {act:>7.0%} "
                         f"{'-' if cov is None else f'{cov:.0%}':>8} {len(ans) / len(rs):>7.0%} "
                         f"{med(errs, '+8.0%'):>8} {med(wids, '9.2f'):>9} {med(isc, '9.2f'):>9}")
                if has_int:
                    cov_chart.append({"condition": cond, "plan_type": ptype, "method": m,
                                      "coverage": cov, "plans": len(rs)})
        L.append("")
    # Stopping
    L.append("Stopping (plans with 3 or more scans, both conditions)")
    L.append(f"  {'condition':<10} {'rule':<15} {'plans':>5} {'stops':>6} {'unsafe':>8} {'missed':>8}")
    for cond in CONDITIONS:
        for m in DECISION_METHODS:
            rs = [r for r in rows if r["condition"] == cond and r["method"] == m
                  and int(r["scans"]) >= 3 and r.get("decision")]
            if not rs:
                continue
            st = [r for r in rs if r["decision"] == "stop"]
            un = [r for r in st if num(r["true_completeness"]) < STOP_TARGET]
            ready = [r for r in rs if num(r["true_completeness"]) >= STOP_TARGET]
            mi = [r for r in ready if r["decision"] != "stop"]
            L.append(f"  {cond:<10} {m:<15} {len(rs):>5} {len(st) / len(rs):>6.0%} "
                     f"{f'{len(un)}/{len(st)}':>8} {f'{len(mi)}/{len(ready)}':>8}")
            stop_chart += [{"condition": cond, "rule": m, "repo": r["repo"],
                            "true_completeness": num(r["true_completeness"])} for r in st]
    L.append("")
    # Per repository, V1 vs Chao2, all plans
    L.append("Per repository: coverage of V1 and Chao2, all plans")
    for cond in CONDITIONS:
        for repo in repos:
            v = [r for r in rows if r["condition"] == cond and r["repo"] == repo]
            v1 = [covered(r) for r in v if r["method"] == "V1"]
            c2 = [covered(r) for r in v if r["method"] == "chao2"]
            if v1 and c2:
                L.append(f"  {cond:<10} {repo:<11} V1 {statistics.mean(v1):>4.0%}   "
                         f"Chao2 {statistics.mean(c2):>4.0%}   ({len(v1)} plans)")
    L.append("")
    # Bootstrap over repositories: V1 minus Chao2 coverage
    rng = np.random.default_rng(SEED)
    for cond in CONDITIONS:
        per = []
        for repo in repos:
            v = [r for r in rows if r["condition"] == cond and r["repo"] == repo]
            v1 = [covered(r) for r in v if r["method"] == "V1"]
            c2 = [covered(r) for r in v if r["method"] == "chao2"]
            if v1 and c2:
                per.append(statistics.mean(v1) - statistics.mean(c2))
        if len(per) >= 2:
            per = np.array(per)
            boots = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(2000)]
            L.append(f"V1 minus Chao2 coverage, {cond}: {per.mean():+.0%} "
                     f"(95% bootstrap over {len(per)} repositories: "
                     f"{np.quantile(boots, 0.025):+.0%} to {np.quantile(boots, 0.975):+.0%})")
    L.append("")
    # Convergence
    rh = [num(r["max_rhat"]) for r in rows if r["method"] in ("V1", "V2") and num(r["max_rhat"])]
    rf = [r for r in rows if r["method"] in ("V1", "V2") and r.get("refit") == "1"]
    if rh:
        L.append(f"Corrected model: {len(rh)} fits; largest R-hat {max(rh):.3f}; "
                 f"above 1.01 after refit: {sum(x > 1.01 for x in rh)}; refitted: {len(rf)}")
    L += [""] + verdicts(rows)
    text = "\n".join(L)
    print(text)
    (OUT / f"{PREFIX}_summary.txt").write_text(text + "\n")
    for name, d in ((f"{PREFIX}_coverage.csv", cov_chart), (f"{PREFIX}_stops.csv", stop_chart)):
        if d:
            with (OUT / name).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(d[0]))
                w.writeheader()
                w.writerows(d)
    draw(cov_chart, stop_chart)
    print(f"Saved results/{PREFIX}_summary.txt, {PREFIX}_coverage.png, {PREFIX}_stops.png")


def verdicts(rows):
    """The pre-registered claims tested on the test repositories (plan, Section 1)."""
    out = ["Claims (analysis plan, Section 1), all plans and both conditions:"]
    c2 = repo_mean([r for r in rows if r["method"] == "chao2"], covered)[0]
    out.append(f"  H1 Chao2 coverage below 80%: {c2:.0%} -> {'holds' if c2 < 0.80 else 'does not hold'}")
    v1 = repo_mean([r for r in rows if r["method"] == "V1"], covered)[0]
    # Interval score, V1 against each baseline on the same plans: those where
    # both gave an interval (and V1 did not answer "not enough evidence").
    def scored(m):
        return {(r["condition"], r["repo"], r["plan_id"]): num(r["interval_score"])
                for r in rows if r["method"] == m and num(r["interval_score"]) is not None
                and r.get("decision") != "not enough evidence"}
    v1s = scored("V1")
    parts, beats = [], True
    for b in ("chao2", "loglinear"):
        bs = scored(b)
        common = sorted(set(v1s) & set(bs))
        if not common:
            parts.append(f"{b}: no common plans")
            continue
        mv, mb = (statistics.median(v1s[k] for k in common),
                  statistics.median(bs[k] for k in common))
        beats = beats and mv < mb
        parts.append(f"{b}: V1 {mv:.2f} vs {mb:.2f} on {len(common)} plans")
    out.append(f"  H4 V1 coverage at least 85% and lower median interval score than each "
               f"baseline: coverage {v1:.0%}; " + "; ".join(parts) + " -> "
               f"{'holds' if v1 >= 0.85 and beats else 'does not hold'}")
    d = [r for r in rows if r["method"] == "V1" and int(r["scans"]) >= 3 and r.get("decision")]
    st = [r for r in d if r["decision"] == "stop"]
    un = [r for r in st if num(r["true_completeness"]) < STOP_TARGET]
    ready = [r for r in d if num(r["true_completeness"]) >= STOP_TARGET]
    hit = [r for r in ready if r["decision"] == "stop"]
    us = len(un) / len(st) if st else 0.0
    hr = len(hit) / len(ready) if ready else None
    ok = len(st) > 0 and us <= 0.10 and hr is not None and hr >= 0.5
    out.append(f"  H5 V1 stops: {len(un)}/{len(st)} unsafe; stopped in {len(hit)}/{len(ready)} "
               f"ready plans -> {'holds' if ok else 'does not hold'}")
    one = [r for r in rows if r["method"] == "V1" and r["plan_type"] == "1 model x 4 scans"]
    four = [r for r in rows if r["method"] == "V1" and r["plan_type"] == "4 models x 1 scan"]
    if one and four:
        a1 = repo_mean(one, lambda r: num(r["true_completeness"]))[0]
        a4 = repo_mean(four, lambda r: num(r["true_completeness"]))[0]
        c1 = repo_mean(one, covered)[0]
        c4 = repo_mean(four, covered)[0]
        ok6 = a4 > a1 and abs(c4 - 0.95) <= abs(c1 - 0.95)
        out.append(f"  H6 four models once vs one model four times: found {a4:.0%} vs {a1:.0%}; "
                   f"V1 coverage {c4:.0%} vs {c1:.0%} -> {'holds' if ok6 else 'does not hold'}")
    out.append("  H2, H3 and H7 are reported by the Step 9 checks and the final simulation.")
    return out


def draw(cov_chart, stop_chart):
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

    colors = {"chao2": "#f47230", "loglinear": "#6a4ce2", "V1": "#257de0", "V2": "#00b894"}
    labels = {"chao2": "Chao2", "loglinear": "Log-linear", "V1": "V1 (main method)",
              "V2": "V2 (with known flaws)"}
    plans = list(step5.SAMPLE)
    conds = [c for c in CONDITIONS if any(x["condition"] == c for x in cov_chart)]
    if cov_chart:
        fig, axes = plt.subplots(1, len(conds), figsize=(10, 3.9), sharey=True)
        axes = np.atleast_1d(axes)
        w = 0.2
        for ax, cond in zip(axes, conds):
            for i, m in enumerate(colors):
                vals = [next((c["coverage"] for c in cov_chart if c["condition"] == cond
                              and c["plan_type"] == p and c["method"] == m), np.nan) for p in plans]
                xs = np.arange(len(plans)) + (i - 1.5) * w
                ax.bar(xs, vals, w - 0.02, color=colors[m], label=labels[m])
                for x, v in zip(xs, vals):
                    if v == 0:
                        ax.text(x, 0.015, "0%", ha="center", va="bottom", fontsize=6.5,
                                color="#666666")
            ax.axhline(0.95, color="#191919", lw=1, ls="--")
            ax.set_xticks(range(len(plans)))
            ax.set_xticklabels([p.replace(" x ", "\n\u00d7 ") for p in plans], fontsize=8)
            ax.set_ylim(0, 1.05)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            clean(ax)
            ax.set_title(f"{cond.capitalize()} condition", fontsize=10, loc="left", pad=16)
        axes[0].set_ylabel("Intervals holding the true total")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=8)
        fig.text(0.01, 0.005, "Six test repositories (76 CVEs), each weighted equally. Dashed "
                 "line: the 95% target. A failed estimate or 'not enough evidence' counts as a miss.",
                 fontsize=7, color="#666666")
        fig.tight_layout(rect=(0, 0.03, 1, 0.9))
        fig.savefig(OUT / f"{PREFIX}_coverage.png", dpi=300)
        plt.close(fig)

    rules = DECISION_METHODS
    rlab = {"no_new_finding": "Nothing new", "vsat_rule": "VSAT rule", "V1": "V1", "V2": "V2"}
    rcol = {"no_new_finding": "#9aa5b1", "vsat_rule": "#f2a600", **colors}
    fig, axes = plt.subplots(1, len(conds) or 1, figsize=(10, 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(SEED)
    for ax, cond in zip(axes, conds):
        ax.axhspan(0, STOP_TARGET, color="#fbe3e3", zorder=0)
        ax.text(len(rules) - 0.55, 0.02, "unsafe: stopped before 80% was found", ha="right",
                va="bottom", fontsize=7.5, color="#a02c2c")
        for i, rule in enumerate(rules):
            ys = [c["true_completeness"] for c in stop_chart
                  if c["condition"] == cond and c["rule"] == rule]
            if not ys:
                ax.text(i, 0.5, "never\nstopped", ha="center", fontsize=7.5, color="#666666")
                continue
            xs = i + rng.uniform(-0.2, 0.2, len(ys))
            ax.scatter(xs, ys, s=16, color=rcol[rule], edgecolor="white", lw=0.6, zorder=3)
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
    fig.text(0.01, 0.005, "Six test repositories; plans with 3 or more scans. Each dot is one stop.",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / f"{PREFIX}_stops.png", dpi=300)
    plt.close(fig)


def main():
    args = sys.argv[1:]
    global PREFIX, MATCH, V1_ONLY
    if "--prefix" in args:
        PREFIX = args[args.index("--prefix") + 1]
    if "--match" in args:
        MATCH = args[args.index("--match") + 1]
    V1_ONLY = "--v1-only" in args
    if "--dev-check" in args:
        # Code check only: a development repository, 3 plans, separate files.
        PREFIX = "08_devcheck"
        run(DEV_REPOS[0], "context", plans_limit=3)
        summarise()
        return
    if "--summary-only" in args:
        summarise()
        return
    repo = args[args.index("--repo") + 1]
    cond = args[args.index("--condition") + 1]
    allowed = test_repos(load_scans(cond, match=MATCH))
    if repo not in allowed:
        sys.exit(f"{repo} is not a test repository; choose from {allowed}")
    run(repo, cond)


if __name__ == "__main__":
    main()
