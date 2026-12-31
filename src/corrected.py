"""The corrected model (analysis plan, Section 4).

A Bayesian capture-recapture model for AI scans that combines
  - scanner skill theta_j and flaw difficulty beta_i (Rasch),
  - run-to-run stickiness kappa for repeated scans by one model
    (Beta-Binomial, Buran and Cadek, 2026),
  - flaws no scan found, by data augmentation (Royle et al., 2007).

For flaw i and model j, s_ij is how many of model j's K_j scans found flaw i.
  mu_ij = logistic(theta_j - beta_i)
  s_ij  ~ BetaBinomial(K_j, mu_ij * kappa, (1 - mu_ij) * kappa)   if z_i = 1
  z_i   ~ Bernoulli(psi),  i = 1..M,  with M = augmentation x flaws found
The total is the number of rows with z_i = 1. The Beta-Binomial is used in
closed form, and z is summed out, so the sampler sees only continuous
parameters.

Prior scales sd_theta_scale (1.0), sd_beta_scale (2.5) and kappa_scale (5.0)
are the locked V1 values; the wider values of robustness check 6 (plan,
Section 6) are 5, 5 and 20. kappa_q, sd_beta_q (2.5%, 50%, 97.5% posterior
quantiles) and p_targets (P(completeness >= t) for t from 0.50 to 0.95) are
reported for objections 12 and 13 of the plan; they do not change any result.

Locked settings (analysis plan, Sections 4 and 9):
  sd_beta_scale  2.5  spread-of-difficulty prior HalfNormal(2.5)   (V1, main method)
  known          flaws known to exist before scanning (planted flaws). Their
                 rows have z = 1 even if no scan found them, and they are
                 treated as a random sample of all flaws ("marked"), so the
                 share of them the scans recover informs the total. Used only
                 by the secondary method V2.
  padding        10 x the known rows, and at least 60 extra rows

Every fit gives one of three answers (analysis plan, Section 4):
  "not enough evidence"  the upper end of the 95% interval reaches 90% of the
                         padding ceiling: the data say little and the size of
                         the padding, not the data, would set the number
  "stop"                 P(completeness >= 80%) >= 0.90
  "continue"             otherwise
"""
import numpy as np

AUGMENT = 10         # pad the flaw list to 10 x the known rows (plan, Sec. 4)
MIN_EXTRA = 60       # but always at least 60 extra rows
CEILING_SHARE = 0.90 # upper bound at or above 90% of the padding: not enough evidence
STOP_TARGET = 0.80   # completeness the stop rule aims for
STOP_PROB = 0.90     # how sure the model must be
SEED = 20261229


def counts_matrix(found_sets, scan_models, known=()):
    """Rows: flaws found, plus any flaws known to exist (anchors), found or
    not. Columns: distinct models. Returns (s, K, model_names)."""
    names = sorted(set(scan_models))
    K = np.array([scan_models.count(n) for n in names])
    flaws = sorted(set().union(*found_sets, set(known)), key=str)
    s = np.zeros((len(flaws), len(names)), dtype=int)
    idx = {f: i for i, f in enumerate(flaws)}
    for fs, mdl in zip(found_sets, scan_models):
        j = names.index(mdl)
        for f in fs:
            s[idx[f], j] += 1
    return s, K, names, flaws


def fit(found_sets, scan_models, draws=2000, tune=2000, chains=4,
        seed=SEED, progressbar=False, target_accept=0.95,
        sd_beta_scale=2.5, known=None, forecast=None, sd_theta_scale=1.0,
        kappa_scale=5.0):
    import pymc as pm
    import pytensor.tensor as pt

    known = set(known or ())
    s_obs, K, names, flaws = counts_matrix(found_sets, scan_models, known)
    S, J = s_obs.shape  # S counts flaws found plus anchors not found
    if S == 0:
        return {"est": None, "lo": None, "hi": None, "status": "nothing found",
                "decision": "not enough evidence"}
    M = max(AUGMENT * S, S + MIN_EXTRA)
    s = np.zeros((M, J), dtype=int)
    s[:S] = s_obs
    seen = np.zeros(M, dtype=bool)
    seen[:S] = True
    marked = np.zeros(M, dtype=bool)  # rows of known (planted) flaws
    marked[:S] = [f in known for f in flaws]

    with pm.Model() as model:
        mu_t = pm.Normal("mu_theta", 0.0, 1.0)
        sd_t = pm.HalfNormal("sd_theta", sd_theta_scale)
        sd_b = pm.HalfNormal("sd_beta", sd_beta_scale)
        kappa = pm.HalfNormal("kappa", kappa_scale)
        psi = pm.Uniform("psi", 0.0, 1.0)
        theta = pm.Deterministic("theta", mu_t + sd_t * pm.Normal("theta_raw", 0, 1, shape=J))
        beta = sd_b * pm.Normal("beta_raw", 0, 1, shape=M)
        mu = pm.math.sigmoid(theta[None, :] - beta[:, None])
        a = mu * kappa + 1e-9
        b = (1 - mu) * kappa + 1e-9
        ll_cells = pm.logp(pm.BetaBinomial.dist(n=K[None, :], alpha=a, beta=b), s)
        ll_exist = pt.log(psi) + ll_cells.sum(axis=1)
        if known:
            # Known flaws are a random sample of all flaws ("marked", as in
            # Lincoln-Petersen): each real flaw is a known one with chance
            # alpha. Every known flaw is listed, so any other real flaw,
            # found or not, is not a known one. This ties the share of known
            # flaws the scans recover to the share of all flaws they recover.
            alpha = pm.Beta("alpha", 1.0, 1.0)
            ll_exist = ll_exist + pt.switch(marked, pt.log(alpha), pt.log1p(-alpha))
        ll_absent = pt.log1p(-psi) + pt.switch(seen, -np.inf, 0.0)
        pm.Potential("lik", pt.logaddexp(ll_exist, ll_absent).sum())
        # Chance that an unseen row is a real flaw, given the parameters.
        p_real = pm.Deterministic("p_real", pt.exp(ll_exist - pt.logaddexp(ll_exist, ll_absent)))
        try:
            import nutpie  # noqa: F401  (fast sampler; same NUTS algorithm)
            sampler = "nutpie"
        except ImportError:
            sampler = "pymc"
        idata = pm.sample(draws=draws, tune=tune, chains=chains, random_seed=seed,
                          nuts_sampler=sampler, progressbar=progressbar,
                          target_accept=target_accept)
    post = idata.posterior
    p = post["p_real"].values.reshape(-1, M)[:, ~seen]
    rng = np.random.default_rng(seed)
    N = S + (rng.random(p.shape) < p).sum(axis=1)
    import arviz as az
    summ = az.summary(idata, var_names=["mu_theta", "sd_theta", "sd_beta", "kappa", "psi"])
    found = len(set().union(*found_sets))  # anchors no scan found do not count
    hi = float(np.quantile(N, 0.975))
    p_stop = float(np.mean(found / N >= STOP_TARGET))
    if hi >= CEILING_SHARE * M:
        decision = "not enough evidence"
    elif p_stop >= STOP_PROB:
        decision = "stop"
    else:
        decision = "continue"
    out_fc = None
    if forecast:
        out_fc = _forecast(post, forecast, names, K, seen, M, J, seed)
    q = lambda v: [float(x) for x in np.quantile(post[v].values.reshape(-1), [0.025, 0.5, 0.975])]
    p_targets = {f"{t:.2f}": float(np.mean(found / N >= t))
                 for t in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)}
    return {"forecast": out_fc, "kappa_q": q("kappa"), "sd_beta_q": q("sd_beta"),
            "p_targets": p_targets,
            "est": float(np.median(N)), "lo": float(np.quantile(N, 0.025)),
            "hi": hi, "p_stop80": p_stop, "decision": decision,
            "at_ceiling": float(np.mean(N >= M)),
            "kappa": float(post["kappa"].values.mean()),
            "max_rhat": float(summ["r_hat"].max()),
            "min_ess": float(summ["ess_bulk"].min()),
            **_diagnostics(idata, summ, N, chains),
            "status": "ok", "N_draws": N, "M": M}


def _diagnostics(idata, summ, N, chains):
    """Convergence diagnostics beyond the R-hat of the hyperparameters, added in
    revision 1: smallest bulk and tail ESS of the hyperparameters, divergent
    transitions after warm-up, and R-hat and bulk ESS of N itself. Computed
    after every random draw, so they do not change any estimate."""
    import arviz as az
    out = {"min_ess_tail": float(summ["ess_tail"].min()), "divergences": None,
           "rhat_N": None, "ess_N": None}
    try:
        out["divergences"] = int(np.asarray(idata.sample_stats["diverging"]).sum())
    except (KeyError, AttributeError):
        pass
    by_chain = np.asarray(N, dtype=float).reshape(chains, -1)
    if np.ptp(by_chain) > 0:  # constant N (every draw equal) has no R-hat
        out["rhat_N"] = float(az.rhat(by_chain))
        out["ess_N"] = float(az.ess(by_chain))
    return out


def _forecast(post, future, names, K, seen, M, J, seed):
    """Posterior predictive count of flaws no scan has found yet that a set of
    future scans would find (analysis plan, Section 10, H8). Sampling is not
    touched: this only uses the draws.

    future: list of (model, k). model is a name already in the plan (k more
    runs of it) or None (a model not yet used: its skill is drawn from the
    population of models, N(mu_theta, sd_theta)).

    For an unseen row i that is a real flaw, model j's per-scan chance is
    Beta(mu kappa, (1 - mu) kappa); having missed it in all K_j runs so far, the
    chance it misses it in k more runs is B(a, b + K_j + k) / B(a, b + K_j)."""
    from scipy.special import betaln
    rng = np.random.default_rng(seed + 1)
    theta = post["theta"].values.reshape(-1, J)
    D = theta.shape[0]
    beta = (post["sd_beta"].values.reshape(-1, 1)
            * post["beta_raw"].values.reshape(D, M))[:, ~seen]
    kappa = post["kappa"].values.reshape(-1, 1)
    p_real = post["p_real"].values.reshape(D, M)[:, ~seen]
    log_miss = np.zeros_like(beta)
    for mdl, k in future:
        if mdl is None:
            th = (post["mu_theta"].values.reshape(-1) + post["sd_theta"].values.reshape(-1)
                  * rng.standard_normal(D))[:, None]
            Kj = 0
        else:
            j = names.index(mdl)
            th, Kj = theta[:, j:j + 1], K[j]
        mu = 1.0 / (1.0 + np.exp(-(th - beta)))
        a, b = mu * kappa + 1e-9, (1 - mu) * kappa + 1e-9
        log_miss += betaln(a, b + Kj + k) - betaln(a, b + Kj)
    real = rng.random(beta.shape) < p_real
    caught = rng.random(beta.shape) >= np.exp(log_miss)
    new = (real & caught).sum(axis=1)
    return {"q10": float(np.quantile(new, 0.10)), "q50": float(np.median(new)),
            "q90": float(np.quantile(new, 0.90)), "mean": float(new.mean()),
            "pmf": np.bincount(new).tolist()}


# ---------------------------------------------------------------------------
# Running many fits in one program: each fit compiles a new model, and the
# compiled code is never freed (about 30 MB per fit, measured). After a few
# hundred fits the machine runs out of memory and the program is killed.
# fit_isolated runs each fit in a worker process that is replaced every
# WORKER_FITS fits, which returns the memory. Results are identical: each fit
# is seeded the same way.
WORKER_FITS = 10
_POOL = None


def _fit_worker(args, kwargs):
    import warnings
    warnings.filterwarnings("ignore")
    r = fit(*args, **kwargs)
    r.pop("N_draws", None)  # large, not needed by the scripts
    return r


def fit_isolated(*args, **kwargs):
    global _POOL
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=1, max_tasks_per_child=WORKER_FITS,
                                    mp_context=multiprocessing.get_context("spawn"))
    return _POOL.submit(_fit_worker, args, kwargs).result()
