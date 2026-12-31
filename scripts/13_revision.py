"""Step 13: analyses asked for in the internal review of the first draft (revision 1).

All runs use the Step 8 test plans, seeds, sampling (4 chains x 2,000 draws after
2,000 warm-up, target acceptance 0.95) and refit rule (R-hat above 1.01: refit
once with twice the draws), and record full diagnostics: R-hat and bulk and
tail ESS of the hyperparameters, divergent transitions, and R-hat and ESS of N.

  --run diag    V1 exactly as locked, refitted to record the diagnostics that
                Step 8 did not save; also checks that the estimates reproduce
  --run wide    the wider priors of robustness check 6, with full diagnostics
  --run sb1     V1 with the difficulty prior sigma_beta ~ HalfNormal(1), the value
                used before it was widened on the development repositories
  --run judge --rep R   (R = 1..3) the judge's verdicts redrawn from the hand
                check: each finding the judge called match, partial or no match
                is a match with the probability the authors gave that class
                (drawn from its Jeffreys posterior, once per replicate). A scan
                finds a CVE if any of its findings is a match. V1 and Chao2 are
                refitted; the true number of CVEs does not change.
  --run sim --scenario A|B --plan P --method V1|V2k2|V2k5
                the Step 7 simulation refitted with the real-data sampling and
                refit rule in place of 2 chains x 1,000 draws. P is 1, 4 or 10
                (the plan's number of models).

  python scripts/13_revision.py --run diag --repo openssl --condition context
  python scripts/13_revision.py --run judge --rep 1 --repo openssl --condition context
  python scripts/13_revision.py --run sim --scenario B --plan 10 --method V1
  python scripts/13_revision.py --summary-only
  python scripts/13_revision.py --dev-check     short sampling on curl, every run
Saves results/13_<run>_<...>.csv per job and results/13_revision_summary.txt.
Every row is written as it finishes; rerun a job to resume it.
"""
import ast
import csv
import gzip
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
from src import corrected  # noqa: E402
from src.data import DEV_REPOS, RAW, load_scans  # noqa: E402
from src.estimators import chao2, frequency_counts  # noqa: E402
from src.scoring import score  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


step5 = _load("step5", "05_corrected_dev.py")
step7 = _load("step7", "07_final_simulation.py")

OUT = Path("results")
SEED = 20261229
CONDS = ("context", "no-context")
TEST_REPOS = ("fogproject", "gnutls", "httpd", "openemr", "openssl", "wekan")
DRAWS, TUNE, CHAINS = 2000, 2000, 4
REPS = 3
# Hand check (results/09d_handcheck_score.txt): rows are the judge's verdict;
# (authors said match, items scored).
HAND = {"match": (34, 40), "partial": (15, 30), "no_match": (1, 29)}
PRIORS = {"diag": {}, "judge": {}, "sim": {},
          "wide": dict(sd_theta_scale=5.0, sd_beta_scale=5.0, kappa_scale=20.0),
          "sb1": dict(sd_beta_scale=1.0)}
SIM_PLANS = {"1": "1 model x 4 scans", "4": "4 models x 1 scan", "10": "10 models x 4 scans"}
DIAG = ["max_rhat", "min_ess", "min_ess_tail", "divergences", "rhat_N", "ess_N", "refit"]
FIELDS = ["run", "rep", "condition", "repo", "truth", "plan_type", "plan_id", "method", "scans",
          "found", "true_completeness", "est", "lo", "hi", "rel_error", "covered", "rel_width",
          "interval_score", "decision", "p_stop80", *DIAG, "seconds"]


# ---------------------------------------------------------------- data
def relabelled_scans(cond, rep):
    """Scans as in load_scans(cond), with each judge verdict redrawn (see --run judge)."""
    rng = np.random.default_rng([SEED, 13, rep])
    p = {c: rng.beta(x + 0.5, n - x + 0.5) for c, (x, n) in sorted(HAND.items())}
    flip = np.random.default_rng([SEED, 13, rep, CONDS.index(cond)])
    base = load_scans(cond)
    for d in base.values():
        d["scans"] = {k: set() for k in d["scans"]}
    with gzip.open(RAW / f"results/findings/{cond}.jsonl.gz", "rt") as f:
        for line in f:  # file order is fixed, so every job draws the same labels
            r = json.loads(line)
            j = r["reference_judge"]
            v = (ast.literal_eval(j) if isinstance(j, str) else j or {}).get("verdict")
            u = flip.random()
            if v in p and u < p[v]:
                base[r["repo_id"]]["scans"][(r["model"], int(r["detector_pass"]))].add(r["task_id"])
    return base, p


# ---------------------------------------------------------------- fitting
def fit_v1(sets, names, prior, draws=DRAWS, tune=TUNE, chains=CHAINS, known=None):
    kw = dict(draws=draws, tune=tune, chains=chains, known=known, **prior)
    r = corrected.fit_isolated(sets, names, **kw)
    r["refit"] = 0
    if r.get("max_rhat") is not None and r["max_rhat"] > 1.01:
        r = corrected.fit_isolated(sets, names, **{**kw, "draws": 2 * draws})
        r["refit"] = 1
    return r


def row_for(r, truth, found, **base):
    s = score(r.get("est"), r.get("lo"), r.get("hi"), truth)
    if r.get("decision") == "not enough evidence":
        s["covered"] = 0  # a non-answer counts as a miss
    return {**base, "truth": truth, "found": found, "true_completeness": found / truth,
            "est": r.get("est"), "lo": r.get("lo"), "hi": r.get("hi"),
            "decision": r.get("decision"), "p_stop80": r.get("p_stop80"),
            **{k: r.get(k) for k in DIAG}, **s}


class Sink:
    """Appends rows to one CSV per job and remembers what is done."""

    def __init__(self, path):
        self.path = path
        self.done = set()
        if path.exists():
            with path.open() as f:
                self.done = {(r["plan_id"], r["method"]) for r in csv.DictReader(f)}

    def add(self, row):
        new = not self.path.exists()
        OUT.mkdir(exist_ok=True)
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k) for k in FIELDS})
        self.done.add((row["plan_id"], row["method"]))


def run_repo(run, repo, cond, rep=None, limit=None, draws=DRAWS, tune=TUNE, chains=CHAINS,
             prefix="13"):
    if run == "judge":
        scans_all, p = relabelled_scans(cond, rep)
        print(f"replicate {rep}: P(match) by judge verdict "
              + ", ".join(f"{c} {v:.2f}" for c, v in p.items()), flush=True)
        tag = f"judge{rep}"
    else:
        scans_all, tag = load_scans(cond), run
    d = scans_all[repo]
    truth, scans = d["truth"], d["scans"]
    plans = step5.chosen_plans(sorted({m for m, _ in scans}))[:limit]
    sink = Sink(OUT / f"{prefix}_{tag}_{repo}_{cond}.csv")
    methods = ("V1", "chao2") if run == "judge" else ("V1",)
    for i, (ptype, pid, keys) in enumerate(plans, 1):
        sets = [scans[k] for k in keys]
        names = [m for m, _ in keys]
        found = len(set().union(*sets))
        for method in methods:
            if (pid, method) in sink.done:
                continue
            t = time.time()
            if method == "chao2":
                r = chao2(frequency_counts(sets))
            else:
                r = fit_v1(sets, names, PRIORS[run], draws, tune, chains)
            row = row_for(r, truth, found, run=run, rep=rep, condition=cond, repo=repo,
                          plan_type=ptype, plan_id=pid, method=method, scans=len(sets),
                          seconds=round(time.time() - t, 1))
            sink.add(row)
            if method == "V1":
                print(f"[{i}/{len(plans)}] {tag} {repo} {cond} {ptype:<20} truth {truth} found {found} "
                      f"est {row['est']} [{row['lo']}, {row['hi']}] {row['decision']} "
                      f"rhat {r.get('max_rhat')} ess {r.get('min_ess')} div {r.get('divergences')}",
                      flush=True)


def run_sim(scenario, plan, method, reps=None, draws=DRAWS, tune=TUNE, chains=CHAINS, prefix="13"):
    ptype = SIM_PLANS[plan]
    keys = step7.PLANS[ptype]
    k = step7.ANCHORS[method]
    sink = Sink(OUT / f"{prefix}_sim_{scenario}_{plan}_{method}.csv")
    n_rep = step7.METHODS[method] if reps is None else reps
    for rep in range(n_rep):
        pid = f"{scenario}-{rep}"
        if (pid, method) in sink.done:
            continue
        truth, scans = step7.simulate(scenario, rep)  # same generator and seeds as Step 7
        sets = [scans[x] for x in keys]
        names = [f"model{j}" for j, _ in keys]
        found = len(set().union(*sets))
        rng = random.Random(f"{SEED}|{scenario}|{rep}|{ptype}|{k}")  # same known flaws as Step 7
        known = sorted(rng.sample(range(truth), k)) if k else None
        t = time.time()
        r = fit_v1(sets, names, {}, draws, tune, chains, known=known)
        row = row_for(r, truth, found, run="sim", rep=rep, condition=scenario, repo="sim",
                      plan_type=ptype, plan_id=pid, method=method, scans=len(sets),
                      seconds=round(time.time() - t, 1))
        sink.add(row)
        print(f"[{rep + 1}/{n_rep}] sim {scenario} {ptype:<20} {method:<5} truth {truth} found {found} "
              f"est {row['est']} [{row['lo']}, {row['hi']}] {row['decision']} "
              f"rhat {r.get('max_rhat')} ess {r.get('min_ess')} div {r.get('divergences')}", flush=True)


# ---------------------------------------------------------------- summary
num = lambda x: None if x in ("", "None", None) else float(x)


def rows_of(pattern):
    out = []
    for p in sorted(OUT.glob(pattern)):
        with p.open() as f:
            out += list(csv.DictReader(f))
    return out


def repo_eq(rows, fn):
    """Mean over repositories within each condition, then over conditions."""
    by = {}
    for r in rows:
        by.setdefault(r["condition"], {}).setdefault(r["repo"], []).append(fn(r))
    return statistics.mean(statistics.mean(statistics.mean(v) for v in reps.values())
                           for reps in by.values())


def stops(rows):
    rs = [r for r in rows if int(r["scans"]) >= 3]
    st = [r for r in rs if r["decision"] == "stop"]
    ready = [r for r in rs if float(r["true_completeness"]) >= 0.8]
    return (len(st), sum(float(r["true_completeness"]) < 0.8 for r in st),
            sum(r["decision"] == "stop" for r in ready), len(ready))


def step8_v1():
    rows = []
    for p in sorted(OUT.glob("08_test_*_*.csv")):
        if p.stem.split("_")[-1] in CONDS:
            with p.open() as f:
                rows += [r for r in csv.DictReader(f) if r["method"] == "V1"]
    return rows


def describe(rows, label):
    cov = repo_eq(rows, lambda r: int(r["covered"] == "1"))
    nee = repo_eq(rows, lambda r: int(r["decision"] == "not enough evidence"))
    sc = [num(r["interval_score"]) for r in rows if num(r["interval_score"]) is not None]
    n, u, h, rd = stops(rows)
    return (f"  {label:<36} {len(rows):>5} {cov:>8.0%} {nee:>11.0%} "
            f"{statistics.median(sc) if sc else float('nan'):>11.2f} {n:>6} {u:>3}/{n:<3} {h:>4}/{rd}")


HEAD = (f"  {'version':<36} {'plans':>5} {'cover95':>8} {'not enough':>11} {'med.score':>11} "
        f"{'stops':>6} {'unsafe':>7} {'ready':>8}")


def diag_lines(rows, label):
    f = [r for r in rows if num(r["max_rhat"]) is not None]
    if not f:
        return []
    rh = [num(r["max_rhat"]) for r in f]
    eb = [num(r["min_ess"]) for r in f]
    et = [num(r["min_ess_tail"]) for r in f]
    dv = [int(num(r["divergences"])) for r in f if num(r["divergences"]) is not None]
    rn = [num(r["rhat_N"]) for r in f if num(r["rhat_N"]) is not None]
    en = [num(r["ess_N"]) for r in f if num(r["ess_N"]) is not None]
    q = lambda v: f"min {min(v):.0f}, 5th pct {np.percentile(v, 5):.0f}, median {statistics.median(v):.0f}"
    L = [f"  {label}: {len(f)} fits, refitted {sum(r['refit'] == '1' for r in f)}; "
         f"R-hat largest {max(rh):.3f}, above 1.01 {sum(x > 1.01 for x in rh)}",
         f"    bulk ESS (smallest over hyperparameters): {q(eb)}; below 400: {sum(x < 400 for x in eb)}",
         f"    tail ESS: {q(et)}; below 400: {sum(x < 400 for x in et)}"]
    if dv:
        L.append(f"    divergent transitions: {sum(dv)} in total; fits with any {sum(x > 0 for x in dv)}; "
                 f"largest {max(dv)}")
    if rn:
        L.append(f"    N: R-hat largest {max(rn):.3f}, above 1.01 {sum(x > 1.01 for x in rn)}; "
                 f"ESS {q(en)}")
    return L


def settled(r):
    rh, rn = num(r["max_rhat"]), num(r["rhat_N"])
    return (rh is None or rh <= 1.01) and (rn is None or rn <= 1.01)


def summarise(prefix="13"):
    L = ["Step 13: analyses for revision 1 (test repositories, both conditions, repositories weighted equally;",
         "'not enough evidence' and missing intervals count as misses)", ""]
    base = step8_v1()
    runs = {r: rows_of(f"{prefix}_{r}_*_*.csv") for r in ("diag", "wide", "sb1")}
    L.append(HEAD)
    if base:
        L.append(describe(base, "V1, Step 8 (locked)"))
    names = {"diag": "V1 refit with diagnostics", "wide": "wider priors (check 6)",
             "sb1": "sigma_beta ~ HalfNormal(1)"}
    for r, rows in runs.items():
        if rows:
            L.append(describe(rows, names[r]))
            if any(not settled(x) for x in rows):
                L.append(describe([x for x in rows if settled(x)], names[r] + ", settled fits only"))
    key = lambda r: (r["condition"], r["repo"], r["plan_id"])
    b = {key(r): r for r in base}
    if runs["diag"] and b:
        dg = [r for r in runs["diag"] if key(r) in b]
        same_d = sum(b[key(r)]["decision"] == r["decision"] for r in dg)
        same_e = sum(num(b[key(r)]["est"]) == num(r["est"]) for r in dg)
        diff = [abs(num(b[key(r)]["est"]) - num(r["est"])) for r in dg
                if num(r["est"]) is not None and num(b[key(r)]["est"]) is not None]
        L.append(f"  diag reproduces Step 8: decision in {same_d} of {len(dg)} plans, estimate in {same_e}"
                 + (f" (largest difference {max(diff):.0f})" if diff else ""))
    if runs["sb1"] and b:
        pr = [(num(b[key(r)]["hi"]), num(r["hi"])) for r in runs["sb1"] if key(r) in b]
        pr = [x for x in pr if None not in x and x[0] > 0]
        if pr:
            L.append(f"  sigma_beta ~ HalfNormal(1): median ratio of upper bound to locked V1 "
                     f"{statistics.median(y / x for x, y in pr):.2f}")
    L += ["", "Convergence diagnostics:"]
    for r, rows in runs.items():
        L += diag_lines(rows, names[r])

    reps = {k: rows_of(f"{prefix}_judge{k}_*_*.csv") for k in range(1, REPS + 1)}
    reps = {k: v for k, v in reps.items() if v}
    if reps:
        L += ["", "Judge verdicts redrawn from the hand check (V1 and Chao2 refitted; truth unchanged):",
              f"  {'replicate':<10} {'plans':>5} {'found, vs strict':>17} {'Chao2 cover':>12} "
              f"{'Chao2 error':>12} {'V1 cover':>9} {'V1 error':>9} {'V1 stops':>9} {'unsafe':>7}"]
        strict_found = {key(r): num(r["found"]) for r in base}
        summ = []
        for k, rows in reps.items():
            v1 = [r for r in rows if r["method"] == "V1"]
            ch = [r for r in rows if r["method"] == "chao2"]
            fr = [num(r["found"]) / strict_found[key(r)] for r in v1
                  if strict_found.get(key(r))]
            c_cov = repo_eq(ch, lambda r: int(r["covered"] == "1"))
            v_cov = repo_eq(v1, lambda r: int(r["covered"] == "1"))
            med = lambda rs: statistics.median(num(r["rel_error"]) for r in rs if num(r["rel_error"]) is not None)
            n, u, _, _ = stops(v1)
            summ.append((c_cov, v_cov))
            fr_s = f"{statistics.median(fr) - 1:>+16.0%}" if fr else f"{'n/a':>16}"
            L.append(f"  {k:<10} {len(v1):>5} {fr_s} {c_cov:>12.0%} "
                     f"{med(ch):>+12.0%} {v_cov:>9.0%} {med(v1):>+9.0%} {n:>9} {u:>3}/{n:<3}")
        if len(summ) > 1:
            L.append(f"  range over replicates: Chao2 coverage {min(s[0] for s in summ):.0%} to "
                     f"{max(s[0] for s in summ):.0%}; V1 coverage {min(s[1] for s in summ):.0%} to "
                     f"{max(s[1] for s in summ):.0%}")
        L += diag_lines([r for rows in reps.values() for r in rows if r["method"] == "V1"],
                        "V1 on redrawn verdicts")

    sim = rows_of(f"{prefix}_sim_*_*_*.csv")
    if sim:
        old = {}
        for scen in ("A", "B"):
            p = OUT / f"07_sim_fits_{scen}.csv"
            if p.exists():
                with p.open() as f:
                    for r in csv.DictReader(f):
                        old.setdefault((r["scenario"], r["plan_type"], r["method"]), []).append(r)
        L += ["", "Simulation refitted with 4 chains x 2,000 draws and the refit rule (Step 7 used 2 x 1,000):",
              f"  {'scen.':<6} {'plan':<20} {'method':<6} {'fits':>5} {'cover95':>8} {'Step 7':>7} "
              f"{'settled only':>13} {'stops':>6} {'unsafe':>7}"]
        groups = {}
        for r in sim:
            groups.setdefault((r["condition"], r["plan_type"], r["method"]), []).append(r)
        for (sc, pt, m), rows in sorted(groups.items()):
            cov = statistics.mean(int(r["covered"] == "1") for r in rows)
            ok = [r for r in rows if settled(r)]
            cs = statistics.mean(int(r["covered"] == "1") for r in ok) if ok else float("nan")
            o = old.get((sc, pt, m), [])
            oc = statistics.mean(int(r["covered"] == "1") for r in o) if o else float("nan")
            st = [r for r in rows if r["decision"] == "stop"]
            u = sum(float(r["true_completeness"]) < 0.8 for r in st)
            L.append(f"  {sc:<6} {pt:<20} {m:<6} {len(rows):>5} {cov:>8.0%} {oc:>7.0%} "
                     f"{cs:>8.0%} ({len(ok):>3}) {len(st):>6} {u:>3}/{len(st):<3}")
        L += diag_lines(sim, "simulation")
    text = "\n".join(L)
    print(text)
    (OUT / f"{prefix}_revision_summary.txt").write_text(text + "\n")


def main():
    a = sys.argv[1:]
    arg = lambda k: a[a.index(k) + 1]
    if "--dev-check" in a:
        kw = dict(limit=2, draws=200, tune=200, chains=2, prefix="13dev")
        for run in ("diag", "wide", "sb1"):
            run_repo(run, DEV_REPOS[0], "context", **kw)
        run_repo("judge", DEV_REPOS[0], "context", rep=1, **kw)
        run_sim("B", "4", "V2k2", reps=2, draws=200, tune=200, chains=2, prefix="13dev")
        summarise(prefix="13dev")
        print("dev check ran")
        return
    if "--summary-only" in a:
        summarise()
        return
    run = arg("--run")
    if run == "sim":
        if arg("--scenario") not in ("A", "B") or arg("--plan") not in SIM_PLANS \
                or arg("--method") not in ("V1", "V2k2", "V2k5"):
            sys.exit("sim needs --scenario A|B --plan 1|4|10 --method V1|V2k2|V2k5")
        run_sim(arg("--scenario"), arg("--plan"), arg("--method"))
        return
    repo, cond = arg("--repo"), arg("--condition")
    if run not in PRIORS or repo not in TEST_REPOS or cond not in CONDS:
        sys.exit("--run diag|wide|sb1|judge on a test repository and condition")
    rep = int(arg("--rep")) if run == "judge" else None
    if run == "judge" and not 1 <= rep <= REPS:
        sys.exit(f"--rep must be 1 to {REPS}")
    run_repo(run, repo, cond, rep=rep)


if __name__ == "__main__":
    main()
