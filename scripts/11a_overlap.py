"""Step 11a: H2, shared blind spots (analysis plan, Sections 1 and 5).

Overlap ratio of a pair of scans: the number of flaws both found, divided by
the number independence would predict, |A| |B| / N, with N the repository's
CVEs. Pooled over all pairs of a kind within a repository:
  within-model pairs   two runs of the same model
  between-model pairs  runs of two different models
H2 holds if the within-model ratio exceeds the between-model ratio, with a
95% bootstrap interval over repositories (2,000 resamples, seed 20261229)
above 1. H2 was seen in the pilot, so on HoF-Bench it is exploratory (plan,
Section 1). Reported for the six test repositories (main) and all eight.
Saves results/11a_overlap.txt
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DEV_REPOS, load_scans  # noqa: E402

OUT = Path("results")
SEED = 20261229


def sums(d):
    N, scans = d["truth"], d["scans"]
    acc = {"within": [0.0, 0.0], "between": [0.0, 0.0]}
    for (ka, a), (kb, b) in itertools.combinations(scans.items(), 2):
        kind = "within" if ka[0] == kb[0] else "between"
        acc[kind][0] += len(a & b)
        acc[kind][1] += len(a) * len(b) / N
    return acc


def ratio(per, repos):
    o = {k: sum(per[r][k][0] for r in repos) for k in ("within", "between")}
    e = {k: sum(per[r][k][1] for r in repos) for k in ("within", "between")}
    w, b = o["within"] / e["within"], o["between"] / e["between"]
    return w, b, w / b


def main():
    rng = np.random.default_rng(SEED)
    L = ["H2: do repeated runs of one model share blind spots more than runs of different models?",
         "Overlap ratio = flaws found by both scans / flaws independence predicts (|A||B|/N).", ""]
    verdict = None
    for cond in ("context", "no-context"):
        data = load_scans(cond)
        per = {r: sums(d) for r, d in data.items()}
        for label, repos in (("test repositories", sorted(set(data) - set(DEV_REPOS))),
                             ("all eight", sorted(data))):
            w, b, rr = ratio(per, repos)
            boots = [ratio(per, list(rng.choice(repos, len(repos))))[2] for _ in range(2000)]
            lo, hi = np.quantile(boots, [0.025, 0.975])
            L.append(f"{cond:<10} {label:<18} within-model {w:.2f}, between-model {b:.2f}; "
                     f"ratio {rr:.2f} (95% bootstrap {lo:.2f} to {hi:.2f})")
            eq = lambda rs: float(np.mean([(per[r]["within"][0] / per[r]["within"][1])
                                           / (per[r]["between"][0] / per[r]["between"][1]) for r in rs]))
            e0 = eq(repos)
            eb = [eq(list(rng.choice(repos, len(repos)))) for _ in range(2000)]
            elo, ehi = np.quantile(eb, [0.025, 0.975])
            L.append(f"{'':<10} {'':<18} repositories weighted equally: ratio {e0:.2f} "
                     f"(95% bootstrap {elo:.2f} to {ehi:.2f})")
            if label == "test repositories":
                lo = min(lo, elo)
                ok = lo > 1
                verdict = ok if verdict is None else (verdict and ok)
        per_repo = "; ".join(f"{r} {per[r]['within'][0] / per[r]['within'][1]:.2f}/"
                             f"{per[r]['between'][0] / per[r]['between'][1]:.2f}" for r in sorted(per))
        L.append(f"           per repository (within/between): {per_repo}")
        L.append("")
    L.append(f"H2 (ratio above 1, bootstrap interval above 1 both pooled and equal-weighted, "
             f"test repositories, both conditions): "
             f"{'holds' if verdict else 'does not hold'} (exploratory: seen in the pilot)")
    text = "\n".join(L)
    print(text)
    (OUT / "11a_overlap.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
