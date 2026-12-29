"""Checks of the estimators on small cases worked out by hand.
Run from the repository root:  python tests/test_estimators.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.estimators import chao2, frequency_counts, jackknife1  # noqa: E402
from src.scoring import score  # noqa: E402


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


# Every flaw found by every scan: nothing missed, so Chao2 = S.
fc = frequency_counts([{1, 2, 3}, {1, 2, 3}, {1, 2, 3}])
assert fc["S"] == 3 and fc["Q"] == {3: 3}
assert close(chao2(fc)["est"], 3)

# Q1 = 2, Q2 = 1 with m = 2 scans: Chao2 = S + (1/2) * 4 / 2 = 3 + 1 = 4.
fc = frequency_counts([{1, 2}, {1, 3}])
assert fc["S"] == 3 and fc["Q"] == {2: 1, 1: 2}
assert close(chao2(fc)["est"], 4.0)

# Jackknife 1 on the same data: S + Q1 (m-1)/m = 3 + 2 * 1/2 = 4.
assert close(jackknife1(fc)["est"], 4.0)

# Interval score: truth 10 inside [8, 12] -> width 4, divided by truth = 0.4.
assert close(score(10, 8, 12, 10)["interval_score"], 0.4)
# Truth 10 above [6, 8]: 2 + (2/0.05)*2 = 82, divided by 10 = 8.2.
assert close(score(7, 6, 8, 10)["interval_score"], 8.2)

# Log-linear Mt on two scans equals the Lincoln-Petersen estimate:
# scan A finds {1,2,3,4}, scan B finds {3,4,5,6}: N = 4 * 4 / 2 = 8.
from src.loglinear import fit  # noqa: E402
r = fit([{1, 2, 3, 4}, {3, 4, 5, 6}], ["a", "b"])
assert r["model"] == "Mt" and close(r["est"], 8.0, 1e-5), r

# Stopping rules: a third scan adding nothing new triggers no_new_finding.
from src.stopping import no_new_finding, vsat_rule  # noqa: E402
assert no_new_finding([{1, 2}, {2, 3}, {1, 3}])
assert not no_new_finding([{1, 2}, {2, 3}, {4}])
# VSAT: every flaw found by every scan -> coverage 1, no gains -> stop.
assert vsat_rule([{1, 2, 3}] * 3)
assert not vsat_rule([{1}, {2}, {3}])

print("All estimator checks passed.")
