"""scancount: how many vulnerabilities did the AI scans miss?

The estimates come from the corrected capture-recapture model of the paper
(V1): a Bayesian Rasch model with scanner skill and flaw difficulty, a
Beta-Binomial term for repeated runs of one model, and data augmentation for
flaws no scan found. _model.py is the paper's src/corrected.py, unchanged.

    from scancount import read_scans, estimate, forecast
    sets, models, _ = read_scans("scans.csv")
    r = estimate(sets, models)
    f = forecast(sets, models, new_models=2)

The stop rule (stop when P(completeness >= 0.80) >= 0.90) is the one tested in
the paper. Other targets can be set, but only the default was evaluated.
"""
import numpy as np

from . import _model
from .io import InputError, read_scans

__version__ = "0.1.0"
__all__ = ["read_scans", "estimate", "forecast", "InputError"]

DEFAULT_TARGET = _model.STOP_TARGET
DEFAULT_CERTAINTY = _model.STOP_PROB
DECISION_TEXT = {
    "stop": "stop: at least {t:.0%} of the flaws these scans can find have been found, "
            "with probability {p:.2f}",
    "continue": "continue: further scans are likely to find flaws not yet found",
    "not enough evidence": "not enough evidence: the scans so far cannot bound the total; "
                           "run more scans, preferably with other models",
}


def _check(found_sets, scan_models):
    if len(found_sets) != len(scan_models) or not found_sets:
        raise InputError("give one model name per scan, and at least one scan")
    if not any(found_sets):
        raise InputError("no scan found anything, so nothing can be estimated")


def estimate(found_sets, scan_models, known=None, target=DEFAULT_TARGET,
             certainty=DEFAULT_CERTAINTY, draws=2000, tune=2000, chains=4,
             seed=_model.SEED, forecast_spec=None):
    """Estimate the total number of flaws and decide whether to stop.

    known: optional labels of flaws known to exist before scanning (planted
    flaws, method V2). They must be a random sample of all flaws for V2 to be
    trustworthy; leave it out to use V1, the paper's main method."""
    _check(found_sets, scan_models)
    r = _model.fit(list(found_sets), list(scan_models), draws=draws, tune=tune,
                   chains=chains, seed=seed, known=known, forecast=forecast_spec)
    N = np.asarray(r["N_draws"])
    found = len(set().union(*found_sets))
    comp = found / N
    p = float(np.mean(comp >= target))
    hi = float(np.quantile(N, 0.975))
    if hi >= _model.CEILING_SHARE * r["M"]:
        decision = "not enough evidence"
    elif p >= certainty:
        decision = "stop"
    else:
        decision = "continue"
    out = {
        "method": "V2" if known else "V1",
        "scans": len(found_sets), "models": len(set(scan_models)), "found": found,
        "total": {"median": float(np.median(N)), "lo95": float(np.quantile(N, 0.025)),
                  "hi95": hi},
        "completeness": {"median": float(np.median(comp)),
                         "lo95": float(np.quantile(comp, 0.025)),
                         "hi95": float(np.quantile(comp, 0.975))},
        "target": target, "certainty": certainty, "p_target": p,
        "decision": decision,
        "decision_text": DECISION_TEXT[decision].format(t=target, p=p),
        "max_rhat": r["max_rhat"], "min_ess": r["min_ess"],
        "default_rule": target == DEFAULT_TARGET and certainty == DEFAULT_CERTAINTY,
    }
    if forecast_spec is not None:
        out["forecast"] = r["forecast"]
    return out


def forecast(found_sets, scan_models, more_runs=None, new_models=0, runs_each=1, **kw):
    """Forecast how many flaws not yet found further scans would find.

    more_runs: {model: k} for k more runs of models already used.
    new_models: number of models not yet used, each run runs_each times.
    A model not yet used is drawn from the population of models: the method
    does not say which model to add."""
    spec = [(m, int(k)) for m, k in (more_runs or {}).items() if int(k) > 0]
    unknown = [m for m, _ in spec if m not in set(scan_models)]
    if unknown:
        raise InputError(f"not among the scans' models: {', '.join(unknown)}")
    spec += [(None, int(runs_each))] * int(new_models)
    if not spec:
        raise InputError("say which scans to forecast: more runs of a model, or new models")
    r = estimate(found_sets, scan_models, forecast_spec=spec, **kw)
    fc = r["forecast"]
    pmf = np.asarray(fc["pmf"], dtype=float)
    fc["p_any"] = float(1 - pmf[0] / pmf.sum())
    fc["spec"] = [{"model": m or "(a new model)", "runs": k} for m, k in spec]
    r["forecast"] = fc
    return r
