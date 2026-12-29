"""Scores for an estimate against the true total (analysis plan, Section 5)."""

ALPHA = 0.05


def score(est, lo, hi, truth):
    out = {"rel_error": None, "covered": None, "rel_width": None,
           "interval_score": None}
    if est is None:
        return out
    out["rel_error"] = (est - truth) / truth
    if lo is not None and hi is not None:
        out["covered"] = int(lo <= truth <= hi)
        out["rel_width"] = (hi - lo) / truth
        s = hi - lo
        if truth < lo:
            s += (2 / ALPHA) * (lo - truth)
        elif truth > hi:
            s += (2 / ALPHA) * (truth - hi)
        out["interval_score"] = s / truth
    return out
