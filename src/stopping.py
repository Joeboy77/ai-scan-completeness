"""Baseline stopping rules (analysis plan, Section 4).

Each takes the scans of a plan in order and answers True (stop) or False.
"""


def _union_curve(found_sets):
    seen, curve = set(), []
    for s in found_sets:
        seen |= s
        curve.append(len(seen))
    return curve


def no_new_finding(found_sets):
    """Stop when the last scan found nothing new."""
    if len(found_sets) < 2:
        return False
    curve = _union_curve(found_sets)
    return curve[-1] == curve[-2] and curve[-1] > 0


def vsat_rule(found_sets, eps=0.05, tau=0.95):
    """VSAT (Hirashima, 2026; analysis/estimator.py, stopping_reached):
    stop when each of the last two scans added fewer than eps x U new
    findings AND Good-Turing coverage 1 - Q1/n is at least tau."""
    curve = _union_curve(found_sets)
    if len(curve) < 3 or curve[-1] == 0:
        return False

    def gain(i):
        return (curve[i] - curve[i - 1]) / curve[i] if curve[i] > 0 else 0.0

    counts = {}
    for s in found_sets:
        for f in s:
            counts[f] = counts.get(f, 0) + 1
    n = sum(counts.values())
    q1 = sum(1 for c in counts.values() if c == 1)
    coverage = 1 - q1 / n if n else 0.0
    return gain(-1) < eps and gain(-2) < eps and coverage >= tau


RULES = {"no_new_finding": no_new_finding, "vsat_rule": vsat_rule}
