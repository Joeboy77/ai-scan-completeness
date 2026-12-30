"""Step 11e: refits of V1 on the Step 8 test plans (analysis plan, Sections 6 and 7).

  --variant v1x    V1 exactly as locked, now also saving the posterior interval
                   of kappa (objection 12) and P(completeness >= t) for t from
                   0.50 to 0.95 (objection 13)
  --variant wide   robustness check 6: kappa ~ HalfNormal(20), sigma_theta and
                   sigma_beta ~ HalfNormal(5)
  --variant mix    robustness check 5: two-group difficulty (src/mixture.py)
Same plans, seeds, sampling settings and refit rule as Step 8.

  python scripts/11e_refits.py --variant wide --repo openssl --condition context
  python scripts/11e_refits.py --summary-only
  python scripts/11e_refits.py --dev-check        curl, 3 plans, short sampling
Saves results/11e_<variant>_<repo>_<cond>.csv, 11e_refits_summary.txt
"""
import csv
import importlib.util
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import corrected, mixture  # noqa: E402
from src.data import DEV_REPOS, load_scans  # noqa: E402
from src.scoring import score  # noqa: E402

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location(
    "step5", Path(__file__).resolve().parent / "05_corrected_dev.py")
step5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step5)

OUT = Path("results")
CONDS = ("context", "no-context")
VARIANTS = ("v1x", "wide", "mix")
DRAWS, TUNE, CHAINS, REFIT_DRAWS = 2000, 2000, 4, 4000
TARGETS = ("0.50", "0.60", "0.70", "0.80", "0.90", "0.95")
FIELDS = ["condition", "repo", "truth", "plan_type", "plan_id", "scans", "found",
          "true_completeness", "variant", "est", "lo", "hi", "rel_error", "covered",
          "rel_width", "interval_score", "decision", "p_stop80", "kappa_q", "extra_q",
          "p_targets", "max_rhat", "refit", "seconds"]


def fit_variant(variant, sets, names, draws, tune, chains):
    if variant == "mix":
        return mixture.fit_isolated(sets, names, draws=draws, tune=tune, chains=chains)
    kw = dict(sd_theta_scale=5.0, sd_beta_scale=5.0, kappa_scale=20.0) if variant == "wide" else {}
    return corrected.fit_isolated(sets, names, draws=draws, tune=tune, chains=chains, **kw)


def run(variant, repo, cond, limit=None, draws=DRAWS, tune=TUNE, chains=CHAINS, prefix="11e"):
    d = load_scans(cond)[repo]
    truth, scans = d["truth"], d["scans"]
    plans = step5.chosen_plans(sorted({m for m, _ in scans}))[:limit]
    path = OUT / f"{prefix}_{variant}_{repo}_{cond}.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {r["plan_id"] for r in csv.DictReader(f)}
    OUT.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, (ptype, pid, keys) in enumerate(plans, 1):
            if pid in done:
                continue
            sets = [scans[k] for k in keys]
            names = [m for m, _ in keys]
            found = len(set().union(*sets))
            t = time.time()
            r = fit_variant(variant, sets, names, draws, tune, chains)
            refit = 0
            if r.get("max_rhat") is not None and r["max_rhat"] > 1.01:
                r = fit_variant(variant, sets, names, 2 * draws, tune, chains)
                refit = 1
            s = score(r.get("est"), r.get("lo"), r.get("hi"), truth)
            if r.get("decision") == "not enough evidence":
                s["covered"] = 0
            extra = r.get("gap_q") if variant == "mix" else r.get("sd_beta_q")
            w.writerow({"condition": cond, "repo": repo, "truth": truth, "plan_type": ptype,
                        "plan_id": pid, "scans": len(sets), "found": found,
                        "true_completeness": found / truth, "variant": variant,
                        "est": r.get("est"), "lo": r.get("lo"), "hi": r.get("hi"),
                        "decision": r.get("decision"), "p_stop80": r.get("p_stop80"),
                        "kappa_q": json.dumps(r.get("kappa_q")), "extra_q": json.dumps(extra),
                        "p_targets": json.dumps(r.get("p_targets")),
                        "max_rhat": r.get("max_rhat"), "refit": refit,
                        "seconds": round(time.time() - t, 1), **s})
            f.flush()
            print(f"[{i}/{len(plans)}] {variant} {repo} {cond} {ptype:<20} truth {truth} found {found} "
                  f"est {r.get('est')} [{r.get('lo')}, {r.get('hi')}] {r.get('decision')}", flush=True)


def load(prefix, variant):
    rows = []
    for p in sorted(OUT.glob(f"{prefix}_{variant}_*_*.csv")):
        if p.stem.split("_")[-1] in CONDS:
            with p.open() as f:
                rows += list(csv.DictReader(f))
    return rows


num = lambda x: None if x in ("", "None", None) else float(x)


def repo_eq(rows, fn):
    by = {}
    for r in rows:
        by.setdefault((r["condition"], r["repo"]), []).append(fn(r))
    per_cond = {}
    for (c, rp), v in by.items():
        per_cond.setdefault(c, []).append(statistics.mean(v))
    return statistics.mean(statistics.mean(v) for v in per_cond.values())


def stops(rows):
    rs = [r for r in rows if int(r["scans"]) >= 3]
    st = [r for r in rs if r["decision"] == "stop"]
    ready = [r for r in rs if float(r["true_completeness"]) >= 0.8]
    return (len(st), sum(float(r["true_completeness"]) < 0.8 for r in st),
            sum(r["decision"] == "stop" for r in ready), len(ready))


def summarise(prefix="11e"):
    base = []
    for p in sorted(OUT.glob("08_test_*_*.csv")):
        if p.stem.split("_")[-1] in CONDS:
            with p.open() as f:
                base += [r for r in csv.DictReader(f) if r["method"] == "V1"]
    L = ["Refits of V1 on the Step 8 test plans (both conditions, repositories weighted equally)", "",
         f"  {'variant':<34} {'fits':>5} {'cover95':>8} {'not enough':>11} {'med.int.score':>14} "
         f"{'stops':>6} {'unsafe':>7} {'ready stopped':>14}"]
    sets = [("V1, Step 8 (locked)", base)] + [(v, load(prefix, v)) for v in VARIANTS]
    names = {"v1x": "V1 refit (v1x)", "wide": "wider priors (check 6)", "mix": "two-group difficulty (check 5)"}
    got = {}
    for label, rows in sets:
        if not rows:
            continue
        got[label] = rows
        cov = repo_eq(rows, lambda r: int(r["covered"] == "1"))
        nee = repo_eq(rows, lambda r: int(r["decision"] == "not enough evidence"))
        isc = statistics.median(num(r["interval_score"]) for r in rows if num(r["interval_score"]) is not None)
        n, u, h, rd = stops(rows)
        L.append(f"  {names.get(label, label):<34} {len(rows):>5} {cov:>8.0%} {nee:>11.0%} {isc:>14.2f} "
                 f"{n:>6} {u:>3}/{n:<3} {h:>7}/{rd}")
    key = lambda r: (r["condition"], r["repo"], r["plan_id"])
    b = {key(r): r for r in base}
    for v in ("wide", "mix"):
        rows = load(prefix, v)
        pairs = [(num(b[key(r)]["hi"]), num(r["hi"]), num(b[key(r)]["est"]), num(r["est"]))
                 for r in rows if key(r) in b]
        pairs = [p for p in pairs if None not in p and p[0] > 0 and p[2] > 0]
        if pairs:
            L.append(f"  {names[v]}: median ratio to locked V1, estimate {statistics.median(p[3] / p[2] for p in pairs):.2f}, "
                     f"upper bound {statistics.median(p[1] / p[0] for p in pairs):.2f}; upper bound at least "
                     f"twice V1's in {sum(p[1] >= 2 * p[0] for p in pairs)} of {len(pairs)} plans")
    v1x = load(prefix, "v1x")
    if v1x:
        if b:
            same = sum(b[key(r)]["decision"] == r["decision"] for r in v1x if key(r) in b)
            L.append(f"  v1x reproduces the Step 8 decision in {same} of {sum(key(r) in b for r in v1x)} plans")
        kq = [json.loads(r["kappa_q"]) for r in v1x if r["kappa_q"] not in ("", "null", "None")]
        if kq:
            from scipy.stats import halfnorm
            pw = halfnorm.ppf(0.975, scale=5.0) - halfnorm.ppf(0.025, scale=5.0)
            multi = [json.loads(r["kappa_q"]) for r in v1x if r["kappa_q"] not in ("", "null", "None")
                     and r["plan_type"] in ("1 model x 4 scans", "2 models x 2 scans", "10 models x 4 scans")]
            L += ["", "Objection 12, kappa (small kappa = runs of one model find the same flaws):",
                  f"  all plans: posterior median of kappa, median over plans {statistics.median(k[1] for k in kq):.1f}; "
                  f"95% interval width, median {statistics.median(k[2] - k[0] for k in kq):.1f} "
                  f"(prior HalfNormal(5): {pw:.1f})",
                  f"  plans with repeated runs of a model ({len(multi)}): interval width median "
                  f"{statistics.median(k[2] - k[0] for k in multi):.1f}; narrower than the prior in "
                  f"{sum(k[2] - k[0] < pw for k in multi)}" if multi else "  no plans with repeated runs"]
        L += ["", "Objection 13, completeness targets (certainty 0.90, plans with 3+ scans, both conditions):",
              f"  {'target':>7} {'stops':>6} {'unsafe':>8} {'ready plans stopped':>20}"]
        rs = [r for r in v1x if int(r["scans"]) >= 3 and r["p_targets"] not in ("", "null", "None")]
        for t in TARGETS:
            tv = float(t)
            st = [r for r in rs if r["decision"] != "not enough evidence"
                  and json.loads(r["p_targets"])[t] >= 0.90]
            ready = [r for r in rs if float(r["true_completeness"]) >= tv]
            hit = [r for r in ready if r in st]
            u = sum(float(r["true_completeness"]) < tv for r in st)
            L.append(f"  {tv:>7.0%} {len(st):>6} {u:>4}/{len(st):<3} {len(hit):>12}/{len(ready)}")
    rh = [num(r["max_rhat"]) for _, rows in sets[1:] for r in rows if num(r["max_rhat"]) is not None]
    if rh:
        L.append(f"\nConvergence: largest R-hat {max(rh):.3f}; above 1.01 after refit: {sum(x > 1.01 for x in rh)} of {len(rh)}")
    text = "\n".join(L)
    print(text)
    (OUT / f"{prefix}_refits_summary.txt").write_text(text + "\n")


def main():
    a = sys.argv[1:]
    if "--dev-check" in a:
        for v in VARIANTS:
            run(v, DEV_REPOS[0], "context", limit=3, draws=300, tune=300, chains=2, prefix="11e_dev")
        print("dev check ran")
        return
    if "--summary-only" in a:
        summarise()
        return
    v, rp, c = (a[a.index(k) + 1] for k in ("--variant", "--repo", "--condition"))
    if v not in VARIANTS or rp in DEV_REPOS:
        sys.exit("variant must be v1x, wide or mix, on a test repository")
    run(v, rp, c)


if __name__ == "__main__":
    main()
