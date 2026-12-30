"""Step 11b: H3, does the direction of the error depend on how hard the flaws
are? (analysis plan, Sections 1 and 5)

For each test repository: mean flaw difficulty = the share of its 40 scans
that miss a CVE, averaged over its CVEs (both conditions averaged); and the
median relative error of Chao2 over the Step 8 scan plans (both conditions
averaged). H3 holds if the rank correlation across the six repositories is
below -0.3 (bias falls, that is becomes more negative, as difficulty rises).
Also shown per condition (12 points) and for V1. With six points, the
correlation is reported with an exact permutation p-value (720 orderings).
Saves results/11b_difficulty.txt
"""
import csv
import itertools
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DEV_REPOS, load_scans  # noqa: E402

OUT = Path("results")
CONDS = ("context", "no-context")


def difficulty(d):
    n = len(d["scans"])
    return statistics.mean(1 - sum(t in s for s in d["scans"].values()) / n for t in d["tasks"])


def med_error(repo, cond, method):
    with (OUT / f"08_test_{repo}_{cond}.csv").open() as f:
        errs = [float(r["rel_error"]) for r in csv.DictReader(f)
                if r["method"] == method and r["rel_error"] not in ("", "None")]
    return statistics.median(errs)


def exact_p(x, y):
    obs = spearmanr(x, y).statistic
    perms = [spearmanr(x, p).statistic for p in itertools.permutations(y)]
    return obs, float(np.mean([v <= obs + 1e-12 for v in perms]))


def main():
    data = {c: load_scans(c) for c in CONDS}
    repos = sorted(set(data["context"]) - set(DEV_REPOS))
    L = ["H3: does the estimators' error depend on how hard the flaws are?", "",
         f"  {'repository':<11} {'difficulty':>10} {'Chao2 error':>12} {'V1 error':>9}"]
    rows = {}
    for r in repos:
        dif = statistics.mean(difficulty(data[c][r]) for c in CONDS)
        ch = statistics.mean(med_error(r, c, "chao2") for c in CONDS)
        v1 = statistics.mean(med_error(r, c, "V1") for c in CONDS)
        rows[r] = (dif, ch, v1)
        L.append(f"  {r:<11} {dif:>10.2f} {ch:>+12.0%} {v1:>+9.0%}")
    x = [rows[r][0] for r in repos]
    rho, p = exact_p(x, [rows[r][1] for r in repos])
    rho_v1, p_v1 = exact_p(x, [rows[r][2] for r in repos])
    L += ["", f"Chao2: rank correlation, difficulty vs median relative error: {rho:+.2f} "
              f"(one-sided exact permutation p = {p:.3f})",
          f"V1:    rank correlation {rho_v1:+.2f} (p = {p_v1:.3f})"]
    for c in CONDS:
        xs = [difficulty(data[c][r]) for r in repos]
        ys = [med_error(r, c, "chao2") for r in repos]
        L.append(f"  {c}: Chao2 rank correlation {spearmanr(xs, ys).statistic:+.2f}")
    L.append(f"H3 (rank correlation below -0.3): {'holds' if rho < -0.3 else 'does not hold'}")
    text = "\n".join(L)
    print(text)
    (OUT / "11b_difficulty.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
