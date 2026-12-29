"""Log-linear capture-recapture models (Fienberg, 1972; Cormack, 1989).

Each flaw found has a capture history h = (h_1, ..., h_m), one 0/1 entry per
scan. The counts of the 2^m - 1 observed histories are fitted with a Poisson
log-linear model; the fitted count of the all-zero history is the number of
flaws missed by every scan. Three models are fitted and the lowest AIC wins:

  Mt      independent scans with different detection rates
  Mt+dep  Mt plus one shared term for pairs of scans by the same model
  Mth     Mt plus a heterogeneity term in the number of captures
          (the quadratic log-linear form of Darroch et al., 1993)

The 95% interval for the missed count uses the standard error of the
intercept on the log scale. A fit whose missed count diverges is a failed
fit; one whose standard error exceeds 5 on the log scale keeps its point
estimate but has no interval.
"""
import itertools
import math

import numpy as np

Z = 1.959963984540054
MAX_ITER = 100


def _poisson_irls(X, y):
    beta = np.zeros(X.shape[1])
    beta[0] = math.log(max(y.mean(), 0.5))
    for _ in range(MAX_ITER):
        eta = np.clip(X @ beta, -30, 30)
        mu = np.exp(eta)
        W = mu
        z = eta + (y - mu) / mu
        XtW = X.T * W
        try:
            new = np.linalg.solve(XtW @ X + 1e-8 * np.eye(X.shape[1]), XtW @ z)
        except np.linalg.LinAlgError:
            return None
        if np.max(np.abs(new - beta)) < 1e-8:
            beta = new
            break
        beta = new
    else:
        return None
    mu = np.exp(np.clip(X @ beta, -30, 30))
    cov = np.linalg.pinv((X.T * mu) @ X)
    ll = float(np.sum(y * np.log(np.where(y > 0, mu, 1.0)) - mu))
    return beta, cov, ll


MAX_LISTS = 10  # 2^10 - 1 = 1,023 capture histories at most


def fit(found_sets, scan_models):
    """found_sets: list of sets per scan; scan_models: model name per scan.

    With more than MAX_LISTS scans the table of capture histories grows too
    large (2^40 rows for 40 scans), so each model's scans are merged into one
    list (a flaw counts as found if any of that model's scans found it).
    """
    if len(found_sets) > MAX_LISTS:
        merged = {}
        for fs, mdl in zip(found_sets, scan_models):
            merged.setdefault(mdl, set()).update(fs)
        scan_models = list(merged)
        found_sets = [merged[m] for m in scan_models]
        if len(found_sets) > MAX_LISTS:
            return {"est": None, "lo": None, "hi": None, "model": "too many lists"}
    keep = [k for k, s in enumerate(found_sets) if s]
    sets = [found_sets[k] for k in keep]
    names = [scan_models[k] for k in keep]
    m = len(sets)
    flaws = set().union(*sets) if sets else set()
    S = len(flaws)
    if m < 2 or S == 0:
        return {"est": None, "lo": None, "hi": None, "model": None}
    counts = {}
    for f in flaws:
        h = tuple(int(f in s) for s in sets)
        counts[h] = counts.get(h, 0) + 1
    hist = [h for h in itertools.product((0, 1), repeat=m) if any(h)]
    y = np.array([counts.get(h, 0) for h in hist], dtype=float)
    H = np.array(hist, dtype=float)
    same = [(a, b) for a, b in itertools.combinations(range(m), 2)
            if names[a] == names[b]]
    caps = H.sum(axis=1)
    designs = {"Mt": np.column_stack([np.ones(len(hist)), H])}
    if same:
        dep = np.array([sum(h[a] * h[b] for a, b in same) for h in hist], float)
        designs["Mt+dep"] = np.column_stack([designs["Mt"], dep])
    if m >= 3:
        designs["Mth"] = np.column_stack([designs["Mt"], caps * (caps - 1) / 2])
    best = None
    for name, X in designs.items():
        if np.linalg.matrix_rank(X) < X.shape[1]:
            continue
        res = _poisson_irls(X, y)
        if res is None:
            continue
        beta, cov, ll = res
        aic = 2 * X.shape[1] - 2 * ll
        if best is None or aic < best[0]:
            best = (aic, name, beta, cov)
    if best is None:
        return {"est": None, "lo": None, "hi": None, "model": "failed"}
    _, name, beta, cov = best
    b0, se = beta[0], math.sqrt(max(cov[0, 0], 0.0))
    f0 = math.exp(b0)
    if f0 > 100 * S + 100:  # diverged: treat as a failed fit
        return {"est": None, "lo": None, "hi": None, "model": name + " (diverged)"}
    if se > 5:  # interval spans more than e^20: not identifiable
        return {"est": S + f0, "lo": None, "hi": None, "model": name + " (no interval)"}
    return {"est": S + f0, "lo": S + math.exp(b0 - Z * se),
            "hi": S + math.exp(b0 + Z * se), "model": name}
