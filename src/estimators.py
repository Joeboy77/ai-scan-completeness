"""Standard estimators of the total number of flaws from incidence data.

Each scan is one "sample". For a scan plan of m scans:
  S  = number of distinct flaws found by at least one scan
  Qk = number of flaws found by exactly k of the m scans
  U  = total number of (scan, flaw) detections

Every function returns a dict with "est" (point estimate of the total)
and, where the method has one, "lo" and "hi" (95% interval).
"""
import math

Z = 1.959963984540054  # 97.5% point of the standard normal


def frequency_counts(found_sets):
    """found_sets: list of sets, one per scan, holding the flaw ids it found."""
    counts = {}
    for s in found_sets:
        for flaw in s:
            counts[flaw] = counts.get(flaw, 0) + 1
    q = {}
    for c in counts.values():
        q[c] = q.get(c, 0) + 1
    return {"m": len(found_sets), "S": len(counts),
            "U": sum(counts.values()), "Q": q}


def _q(fc, k):
    return fc["Q"].get(k, 0)


def count_found(fc):
    return {"est": fc["S"], "lo": None, "hi": None}


def chao2(fc):
    """Chao (1987) incidence estimator with a log-normal 95% interval.

    Uses the classic form when Q2 > 0 and the bias-corrected form when
    Q2 = 0, as Chao recommends.
    """
    m, S = fc["m"], fc["S"]
    q1, q2 = _q(fc, 1), _q(fc, 2)
    if m < 2 or S == 0:
        return {"est": None, "lo": None, "hi": None}
    k = (m - 1) / m
    if q2 > 0:
        f0 = k * q1 * q1 / (2 * q2)
        r = q1 / q2
        var = q2 * (k * r**2 / 2 + k**2 * r**3 + k**2 * r**4 / 4)
    else:
        f0 = k * q1 * (q1 - 1) / 2
        var = (k * q1 * (q1 - 1) / 2 + k**2 * q1 * (2 * q1 - 1) ** 2 / 4
               - k**2 * q1**4 / (4 * (S + f0))) if f0 > 0 else 0.0
    if f0 <= 0 or var <= 0:
        return {"est": S + max(f0, 0.0), "lo": S, "hi": S + max(f0, 0.0)}
    c = math.exp(Z * math.sqrt(math.log(1 + var / f0**2)))
    return {"est": S + f0, "lo": S + f0 / c, "hi": S + f0 * c}


def ichao2(fc):
    """Improved Chao2 (Chiu et al., 2014). Needs at least 4 scans."""
    m = fc["m"]
    base = chao2(fc)
    if m < 4 or base["est"] is None:
        return {"est": None, "lo": None, "hi": None}
    q1, q2, q3, q4 = (_q(fc, k) for k in (1, 2, 3, 4))
    q4 = max(q4, 1)
    extra = ((m - 3) / m) * (q3 / (4 * q4)) * max(
        q1 - ((m - 3) / (m - 1)) * q2 * q3 / (2 * q4), 0.0)
    return {"est": base["est"] + extra, "lo": None, "hi": None}


def jackknife1(fc):
    """First-order jackknife (Burnham and Overton, 1978)."""
    m, S, q1 = fc["m"], fc["S"], _q(fc, 1)
    if m < 2 or S == 0:
        return {"est": None, "lo": None, "hi": None}
    return {"est": S + q1 * (m - 1) / m, "lo": None, "hi": None}


def jackknife2(fc):
    """Second-order jackknife (Burnham and Overton, 1978). Needs 3+ scans."""
    m, S, q1, q2 = fc["m"], fc["S"], _q(fc, 1), _q(fc, 2)
    if m < 3 or S == 0:
        return {"est": None, "lo": None, "hi": None}
    est = S + q1 * (2 * m - 3) / m - q2 * (m - 2) ** 2 / (m * (m - 1))
    return {"est": max(est, S), "lo": None, "hi": None}


def coverage_estimator(fc):
    """Total = S / C, with C the Good-Turing sample coverage for
    incidence data (Chao and Jost, 2012). This is the idea Boehme (2018)
    uses for fuzzing: the chance that the next scan finds something new.
    """
    m, S, U = fc["m"], fc["S"], fc["U"]
    q1, q2 = _q(fc, 1), _q(fc, 2)
    if m < 2 or S == 0:
        return {"est": None, "lo": None, "hi": None}
    denom = (m - 1) * q1 + 2 * q2
    adj = ((m - 1) * q1 / denom) if denom > 0 else 1.0
    cov = 1 - (q1 / U) * adj
    if cov <= 0:
        return {"est": None, "lo": None, "hi": None}
    return {"est": S / cov, "lo": None, "hi": None}


METHODS = {
    "count_found": count_found,
    "chao2": chao2,
    "ichao2": ichao2,
    "jackknife1": jackknife1,
    "jackknife2": jackknife2,
    "coverage": coverage_estimator,
}
