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

Options tested in Step 6:
  sd_beta_scale  scale of the HalfNormal prior on the spread of difficulty
  known          flaws known to exist before scanning (anchors, such as
                 planted flaws); their rows have z = 1 even if no scan
                 found them, which tells the model hard flaws exist
"""
import numpy as np

AUGMENT = 5          # pad the flaw list to 5 x the number found (plan, Sec. 4)
MIN_EXTRA = 30       # but always at least 30 extra rows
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
    return s, K, names


def fit(found_sets, scan_models, draws=2000, tune=2000, chains=4,
        seed=SEED, progressbar=False, target_accept=0.95,
        sd_beta_scale=1.0, known=None):
    import pymc as pm
    import pytensor.tensor as pt

    s_obs, K, _ = counts_matrix(found_sets, scan_models, known or ())
    S, J = s_obs.shape  # S counts flaws found plus anchors not found
    if S == 0:
        return {"est": None, "lo": None, "hi": None, "status": "nothing found"}
    M = max(AUGMENT * S, S + MIN_EXTRA)
    s = np.zeros((M, J), dtype=int)
    s[:S] = s_obs
    seen = np.zeros(M, dtype=bool)
    seen[:S] = True

    with pm.Model() as model:
        mu_t = pm.Normal("mu_theta", 0.0, 1.0)
        sd_t = pm.HalfNormal("sd_theta", 1.0)
        sd_b = pm.HalfNormal("sd_beta", sd_beta_scale)
        kappa = pm.HalfNormal("kappa", 5.0)
        psi = pm.Uniform("psi", 0.0, 1.0)
        theta = pm.Deterministic("theta", mu_t + sd_t * pm.Normal("theta_raw", 0, 1, shape=J))
        beta = sd_b * pm.Normal("beta_raw", 0, 1, shape=M)
        mu = pm.math.sigmoid(theta[None, :] - beta[:, None])
        a = mu * kappa + 1e-9
        b = (1 - mu) * kappa + 1e-9
        ll_cells = pm.logp(pm.BetaBinomial.dist(n=K[None, :], alpha=a, beta=b), s)
        ll_exist = pt.log(psi) + ll_cells.sum(axis=1)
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
    return {"est": float(np.median(N)), "lo": float(np.quantile(N, 0.025)),
            "hi": float(np.quantile(N, 0.975)),
            "p_stop80": float(np.mean(found / N >= 0.80)),
            "at_ceiling": float(np.mean(N >= M)),
            "kappa": float(post["kappa"].values.mean()),
            "max_rhat": float(summ["r_hat"].max()),
            "min_ess": float(summ["ess_bulk"].min()),
            "status": "ok", "N_draws": N, "M": M}
