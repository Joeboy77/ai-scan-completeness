"""Command line:

  scancount estimate scans.csv            total, completeness and the stop decision
  scancount forecast scans.csv --new 2    new flaws expected from 2 more models
  scancount forecast scans.csv --more model-a:2
  scancount example                       writes example.csv to try it on

Options for both: --known planted.txt (one flaw label per line; method V2),
--quick (shorter sampling, for a first look), --json, --seed N.
"""
import argparse
import json
import sys
import warnings
from importlib import resources
from pathlib import Path

NOTE = ("Only flaws that these models can detect are counted: a flaw no model can find "
        "leaves no trace in the data, so no method of this kind can count it.")


def _settings(a):
    return dict(draws=1000, tune=1000, chains=2) if a.quick else dict(draws=2000, tune=2000, chains=4)


def _known(a):
    if not a.known:
        return None
    return [ln.strip() for ln in Path(a.known).read_text(encoding="utf-8").splitlines() if ln.strip()]


def _report(r, a):
    t, c = r["total"], r["completeness"]
    lines = [f"Method {r['method']}: {r['scans']} scans from {r['models']} models; "
             f"{r['found']} distinct flaws found",
             f"Estimated total:        {t['median']:.0f}  (95% interval {t['lo95']:.0f} to {t['hi95']:.0f})",
             f"Estimated completeness: {c['median']:.0%}  (95% interval {c['lo95']:.0%} to {c['hi95']:.0%})",
             f"Chance at least {r['target']:.0%} found: {r['p_target']:.2f}",
             f"Decision: {r['decision_text']}"]
    if not r["default_rule"]:
        lines.append(f"  (rule changed from the tested default: {r['target']:.0%} with "
                     f"certainty {r['certainty']:.2f}; only the default was evaluated)")
    if "forecast" in r:
        fc = r["forecast"]
        runs = lambda k: f"{k} run{'s' if k > 1 else ''}"
        parts = [f"{runs(s['runs'])} of {s['model']}" for s in fc["spec"]
                 if s["model"] != "(a new model)"]
        new = [s for s in fc["spec"] if s["model"] == "(a new model)"]
        if new:
            parts.append(f"{len(new)} new model{'s' if len(new) > 1 else ''}, "
                         f"{runs(new[0]['runs'])} each" if len(new) > 1 else
                         f"{runs(new[0]['runs'])} of a new model")
        what = "; ".join(parts)
        lines += ["", f"Forecast for {what}:",
                  f"  new flaws: {fc['q50']:.0f} expected (80% range {fc['q10']:.0f} to {fc['q90']:.0f}); "
                  f"chance of at least one: {fc['p_any']:.2f}"]
    rh = r["max_rhat"]
    lines += ["", f"Convergence: largest R-hat {rh:.3f}"
              + ("  WARNING: above 1.01, rerun without --quick or with more draws" if rh > 1.01 else ""),
              NOTE]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scancount", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("estimate", "forecast"):
        p = sub.add_parser(name)
        p.add_argument("csv", help="scan results: columns scan, model, finding")
        p.add_argument("--known", help="file of planted flaw labels, one per line (V2)")
        p.add_argument("--quick", action="store_true", help="shorter sampling")
        p.add_argument("--json", action="store_true", help="print JSON")
        p.add_argument("--seed", type=int, default=20261229)
        p.add_argument("--target", type=float, default=0.80, help=argparse.SUPPRESS)
        p.add_argument("--certainty", type=float, default=0.90, help=argparse.SUPPRESS)
        if name == "forecast":
            p.add_argument("--new", type=int, default=0, help="number of models not yet used")
            p.add_argument("--runs-each", type=int, default=1, help="runs of each new model")
            p.add_argument("--more", action="append", default=[], metavar="MODEL:K",
                           help="K more runs of a model already used (repeatable)")
    sub.add_parser("example", help="write example.csv to the current folder")
    a = ap.parse_args(argv)

    if a.cmd == "example":
        text = resources.files("scancount").joinpath("example.csv").read_text(encoding="utf-8")
        Path("example.csv").write_text(text, encoding="utf-8")
        print("Wrote example.csv: 9 scans, 3 models (made-up data). Try:\n"
              "  scancount estimate example.csv\n  scancount forecast example.csv --new 2")
        return 0

    import logging
    import pymc  # noqa: F401  (imported first, so its log level can be lowered)
    logging.getLogger("pymc").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    from . import InputError, estimate, forecast, read_scans
    try:
        sets, models, _ = read_scans(a.csv)
        kw = dict(known=_known(a), target=a.target, certainty=a.certainty, seed=a.seed, **_settings(a))
        if a.cmd == "estimate":
            r = estimate(sets, models, **kw)
        else:
            more = {}
            for item in a.more:
                m, _, k = item.rpartition(":")
                if not m or not k.isdigit():
                    raise InputError(f"--more expects MODEL:K, got {item!r}")
                more[m] = more.get(m, 0) + int(k)
            r = forecast(sets, models, more_runs=more, new_models=a.new,
                         runs_each=a.runs_each, **kw)
    except (InputError, FileNotFoundError) as e:
        print(f"scancount: {e}", file=sys.stderr)
        return 2
    print(json.dumps(r, indent=2) if a.json else _report(r, a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
