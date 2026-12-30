"""Robustness check 5 (analysis plan, Sections 4 and 6): V1 with a two-group
difficulty distribution in place of the normal one.

As V1 (src/corrected.py), except that each flaw belongs to one of two classes
with difficulties b1 < b2 (Pledger, 2000, model Mh2), instead of drawing its
own difficulty from a normal distribution:
  class 1 with chance w, class 2 otherwise;  w ~ Beta(1, 1)
  b1 ~ Normal(0, 2.5),  b2 = b1 + gap,  gap ~ HalfNormal(2.5)
Scanner skill, the Beta-Binomial stickiness of repeated runs, the padding,
the priors on skill, kappa and psi, and the three-way decision are those of V1.
The class of each flaw is summed out, so the sampler sees only continuous
parameters. The point is not a better model but a second, equally plausible
one: Link (2003) shows the data cannot choose between such models, and the
paper reports how far the total moves between them.
"""
import numpy as np

from .corrected import AUGMENT, CEILING_SHARE, MIN_EXTRA, SEED, STOP_PROB, STOP_TARGET, counts_matrix


def fit(found_sets, scan_models, draws=2000, tune=2000, chains=4, seed=SEED,
        progressbar=False, target_accept=0.95):
    import pymc as pm
    import pytensor.tensor as pt

    s_obs, K, _, _ = counts_matrix(found_sets, scan_models)
    S, J = s_obs.shape
    if S == 0:
        return {"est": None, "lo": None, "hi": None, "status": "nothing found",
                "decision": "not enough evidence"}
    M = max(AUGMENT * S, S + MIN_EXTRA)
    s = np.zeros((M, J), dtype=int)
    s[:S] = s_obs
    seen = np.zeros(M, dtype=bool)
    seen[:S] = True
    with pm.Model():
        mu_t = pm.Normal("mu_theta", 0.0, 1.0)
        sd_t = pm.HalfNormal("sd_theta", 1.0)
        kappa = pm.HalfNormal("kappa", 5.0)
        psi = pm.Uniform("psi", 0.0, 1.0)
        w = pm.Beta("w", 1.0, 1.0)
        b1 = pm.Normal("b1", 0.0, 2.5)
        gap = pm.HalfNormal("gap", 2.5)
        theta = pm.Deterministic("theta", mu_t + sd_t * pm.Normal("theta_raw", 0, 1, shape=J))

        def ll_class(b):
            mu = pm.math.sigmoid(theta[None, :] - b)
            a_ = mu * kappa + 1e-9
            b_ = (1 - mu) * kappa + 1e-9
            return pm.logp(pm.BetaBinomial.dist(n=K[None, :], alpha=a_, beta=b_), s).sum(axis=1)

        ll_rows = pt.logaddexp(pt.log(w) + ll_class(b1), pt.log1p(-w) + ll_class(b1 + gap))
        ll_exist = pt.log(psi) + ll_rows
        ll_absent = pt.log1p(-psi) + pt.switch(seen, -np.inf, 0.0)
        pm.Potential("lik", pt.logaddexp(ll_exist, ll_absent).sum())
        pm.Deterministic("p_real", pt.exp(ll_exist - pt.logaddexp(ll_exist, ll_absent)))
        try:
            import nutpie  # noqa: F401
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
    summ = az.summary(idata, var_names=["mu_theta", "sd_theta", "kappa", "psi", "w", "b1", "gap"])
    found = len(set().union(*found_sets))
    hi = float(np.quantile(N, 0.975))
    p_stop = float(np.mean(found / N >= STOP_TARGET))
    decision = ("not enough evidence" if hi >= CEILING_SHARE * M
                else "stop" if p_stop >= STOP_PROB else "continue")
    q = lambda v: [float(x) for x in np.quantile(post[v].values.reshape(-1), [0.025, 0.5, 0.975])]
    return {"est": float(np.median(N)), "lo": float(np.quantile(N, 0.025)), "hi": hi,
            "p_stop80": p_stop, "decision": decision, "at_ceiling": float(np.mean(N >= M)),
            "kappa_q": q("kappa"), "w_q": q("w"), "gap_q": q("gap"),
            "p_targets": {f"{t:.2f}": float(np.mean(found / N >= t))
                          for t in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)},
            "max_rhat": float(summ["r_hat"].max()), "min_ess": float(summ["ess_bulk"].min()),
            "status": "ok", "M": M}


# One worker process, replaced every 10 fits, as for V1 (src/corrected.py)
_POOL = None


def _worker(args, kwargs):
    import warnings
    warnings.filterwarnings("ignore")
    return fit(*args, **kwargs)


def fit_isolated(*args, **kwargs):
    global _POOL
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=1, max_tasks_per_child=10,
                                    mp_context=multiprocessing.get_context("spawn"))
    return _POOL.submit(_worker, args, kwargs).result()
