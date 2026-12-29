"""Scan plans from the analysis plan, Section 4."""
import itertools
import random

SEED = 20261229


def build_plans(models, runs=(1, 2, 3, 4)):
    """Returns a list of (plan_type, plan_id, [(model, run), ...])."""
    rng = random.Random(SEED)
    plans = []
    # One model, k scans: every subset of its runs.
    for k in (2, 3, 4):
        for mdl in models:
            for sub in itertools.combinations(runs, k):
                plans.append((f"1 model x {k} scans", f"{mdl}|{sub}",
                              [(mdl, r) for r in sub]))
    # Several models, one scan each: every set of models, run drawn at random.
    for k in range(2, len(models) + 1):
        for combo in itertools.combinations(models, k):
            chosen = [(mdl, rng.choice(runs)) for mdl in combo]
            plans.append((f"{k} models x 1 scan", "|".join(combo), chosen))
    # Two models, two scans each: every pair and every pair of runs.
    for pair in itertools.combinations(models, 2):
        for ra in itertools.combinations(runs, 2):
            for rb in itertools.combinations(runs, 2):
                chosen = [(pair[0], r) for r in ra] + [(pair[1], r) for r in rb]
                plans.append(("2 models x 2 scans", f"{pair}|{ra}|{rb}", chosen))
    return plans
