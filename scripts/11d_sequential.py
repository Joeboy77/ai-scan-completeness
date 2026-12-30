"""Step 11d: stopping as scans arrive (analysis plan, Section 5, "scans used";
objection 14).

Per test repository and condition, 20 scan sequences (seed 20261229):
  single  each of the 10 models, its 4 runs in random order; the rules are
          checked after scans 3 and 4
  mixed   10 random orders of the 10 models, one random run each; checked
          after scans 3 to 10
Each rule (no new finding, VSAT, V1) stops at the first check where it says
stop; V1's 'not enough evidence' is not a stop. For every sequence: whether
it stopped, the scans used, the true completeness when it stopped, and the
first scan at which 80% of the CVEs had truly been found (the oracle).

  python scripts/11d_sequential.py --repo openssl --condition context
  python scripts/11d_sequential.py --summary-only
  python scripts/11d_sequential.py --dev-check     curl, 2 sequences, short sampling
Saves results/11d_seq_<repo>_<cond>.csv, 11d_sequential_summary.txt
"""
import csv
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corrected import fit_isolated  # noqa: E402
from src.data import DEV_REPOS, load_scans  # noqa: E402
from src.stopping import no_new_finding, vsat_rule  # noqa: E402

OUT = Path("results")
SEED = 20261229
CONDS = ("context", "no-context")
RULES = ("no_new_finding", "vsat_rule", "V1")
FIELDS = ["condition", "repo", "truth", "kind", "seq", "order", "rule", "stopped",
          "scans_used", "completeness_at_stop", "final_completeness", "oracle_scans", "checks"]


def sequences(models, rng, n_single=10, n_mixed=10):
    out = []
    for m in models[:n_single]:
        runs = [1, 2, 3, 4]
        rng.shuffle(runs)
        out.append(("single", [(m, r) for r in runs], (3, 4)))
    for _ in range(n_mixed):
        ms = models[:]
        rng.shuffle(ms)
        out.append(("mixed", [(m, rng.choice([1, 2, 3, 4])) for m in ms], tuple(range(3, 11))))
    return out


def run(repo, cond, n_single=10, n_mixed=10, draws=2000, tune=2000, chains=4, prefix="11d_seq"):
    d = load_scans(cond)[repo]
    truth, scans = d["truth"], d["scans"]
    models = sorted({m for m, _ in scans})
    rng = random.Random(f"{SEED}|seq|{repo}|{cond}")
    seqs = sequences(models, rng, n_single, n_mixed)
    path = OUT / f"{prefix}_{repo}_{cond}.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {(r["seq"], r["rule"]) for r in csv.DictReader(f)}
    OUT.mkdir(exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, (kind, order, checks) in enumerate(seqs):
            sets = [scans[k] for k in order]
            comp = lambda n: len(set().union(*sets[:n])) / truth
            oracle = next((n for n in range(1, len(sets) + 1) if comp(n) >= 0.8), "")
            for rule in RULES:
                if (str(i), rule) in done:
                    continue
                stop_at = None
                for n in checks:
                    if rule == "no_new_finding":
                        s = no_new_finding(sets[:n])
                    elif rule == "vsat_rule":
                        s = vsat_rule(sets[:n])
                    else:
                        r = fit_isolated(sets[:n], [m for m, _ in order[:n]], draws=draws,
                                         tune=tune, chains=chains)
                        if r.get("max_rhat") is not None and r["max_rhat"] > 1.01:
                            r = fit_isolated(sets[:n], [m for m, _ in order[:n]], draws=2 * draws,
                                             tune=tune, chains=chains)
                        s = r.get("decision") == "stop"
                    if s:
                        stop_at = n
                        break
                w.writerow({"condition": cond, "repo": repo, "truth": truth, "kind": kind,
                            "seq": i, "order": ";".join(f"{m}#{k}" for m, k in order),
                            "rule": rule, "stopped": int(stop_at is not None),
                            "scans_used": stop_at or "", "completeness_at_stop":
                            comp(stop_at) if stop_at else "", "final_completeness": comp(checks[-1]),
                            "oracle_scans": oracle, "checks": f"{checks[0]}-{checks[-1]}"})
                f.flush()
                print(f"{repo} {cond} {kind} seq {i} {rule:<15} "
                      f"{'stop at ' + str(stop_at) if stop_at else 'no stop'}  oracle {oracle}", flush=True)


def summarise(prefix="11d_seq"):
    rows = []
    for p in sorted(OUT.glob(f"{prefix}_*_*.csv")):
        if p.stem.split("_")[-1] in CONDS:
            with p.open() as f:
                rows += list(csv.DictReader(f))
    if not rows:
        print("No sequential results found.")
        return
    L = ["Stopping as scans arrive (test repositories, both conditions; 20 sequences per repository and condition)", "",
         f"  {'kind':<7} {'rule':<15} {'seqs':>5} {'stopped':>8} {'unsafe stops':>13} {'median scans':>13} "
         f"{'compl. at stop':>15} {'reached 80% by end':>19}"]
    for kind in ("single", "mixed"):
        for rule in RULES:
            rs = [r for r in rows if r["kind"] == kind and r["rule"] == rule]
            if not rs:
                continue
            st = [r for r in rs if r["stopped"] == "1"]
            un = sum(float(r["completeness_at_stop"]) < 0.8 for r in st)
            reach = sum(float(r["final_completeness"]) >= 0.8 for r in rs)
            ms = statistics.median(int(r["scans_used"]) for r in st) if st else None
            mc = statistics.median(float(r["completeness_at_stop"]) for r in st) if st else None
            L.append(f"  {kind:<7} {rule:<15} {len(rs):>5} {len(st) / len(rs):>8.0%} "
                     f"{un:>6}/{len(st):<6} {'-' if ms is None else ms:>13} "
                     f"{'-' if mc is None else f'{mc:.0%}':>15} {reach:>12}/{len(rs)}")
    orc = [int(r["oracle_scans"]) for r in rows if r["rule"] == "V1" and r["kind"] == "mixed" and r["oracle_scans"]]
    nm = sum(1 for r in rows if r["rule"] == "V1" and r["kind"] == "mixed")
    L += ["", f"Mixed sequences that truly reach 80% within 10 scans: {len(orc)} of {nm}; "
              f"median scans needed {statistics.median(orc) if orc else '-'}"]
    text = "\n".join(L)
    print(text)
    (OUT / "11d_sequential_summary.txt").write_text(text + "\n")


def main():
    a = sys.argv[1:]
    if "--dev-check" in a:
        run(DEV_REPOS[1], "context", n_single=1, n_mixed=1, draws=300, tune=300, chains=2, prefix="11d_dev")
        summarise(prefix="11d_dev")
        return
    if "--summary-only" in a:
        summarise()
        return
    rp, c = (a[a.index(k) + 1] for k in ("--repo", "--condition"))
    if rp in DEV_REPOS:
        sys.exit("choose a test repository")
    run(rp, c)


if __name__ == "__main__":
    main()
