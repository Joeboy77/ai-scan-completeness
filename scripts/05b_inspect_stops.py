"""Step 5b: which plans did the corrected model stop on, and were they safe?

Reads results/05_dev_fits.csv (no new fitting; takes seconds) and lists every
plan where the corrected model said stop, with the models in the plan and
their vendor family. Tests the guess that unsafe stops come from plans made
of related models, which may share blind spots.

Saves results/05b_stops.csv and 05b_stops.txt
Run from the repository root:  python scripts/05b_inspect_stops.py
"""
import ast
import csv
from collections import Counter
from pathlib import Path

OUT = Path("results")
FAMILY = {  # fixed by vendor, before looking at which plans stopped
    "deepseek/deepseek-v4-flash": "DeepSeek",
    "google/gemini-2.5-flash": "Google", "google/gemini-3.5-flash": "Google",
    "gpt-5.4-mini": "OpenAI", "gpt-5.4-nano": "OpenAI", "gpt-5.6-luna": "OpenAI",
    "openai/gpt-oss-120b": "OpenAI", "openai/gpt-oss-20b": "OpenAI",
    "mistralai/mistral-small-2603": "Mistral", "qwen/qwen3.6-35b-a3b": "Qwen",
}
UNSAFE_BELOW = 0.80


def models_in(plan_type, plan_id):
    if plan_id == "all":
        return sorted(FAMILY)
    if plan_type.startswith("1 model"):
        return [plan_id.split("|")[0]]
    if plan_type.startswith("2 models"):
        return list(ast.literal_eval(plan_id.split("|")[0]))
    return plan_id.split("|")


def related(models):
    """True if two or more models in the plan come from the same vendor."""
    fams = Counter(FAMILY.get(m, m) for m in models)
    return len(models) > 1 and max(fams.values()) >= 2


def main():
    with (OUT / "05_dev_fits.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "corrected"]
    lines = ["Every plan where the corrected model said stop", ""]
    lines.append(f"{'condition':<10} {'repo':<8} {'plan':<20} {'found':>5} {'truth':>5} "
                 f"{'estimate':>9} {'interval':>12} {'safe?':>6}  models (family)")
    stops = []
    for r in rows:
        if r["stop"] != "1":
            continue
        models = models_in(r["plan_type"], r["plan_id"])
        comp = int(r["found"]) / int(r["truth"])
        safe = "yes" if comp >= UNSAFE_BELOW else "NO"
        stops.append({**r, "models": "; ".join(models), "related": int(related(models)),
                      "safe": safe})
        names = ", ".join(f"{m.split('/')[-1]} ({FAMILY.get(m, '?')})" for m in models)
        if r["plan_id"] == "all":
            names = "all 10 models"
        est, lo, hi = (float(r[k]) for k in ("est", "lo", "hi"))
        lines.append(f"{r['condition']:<10} {r['repo']:<8} {r['plan_type']:<20} "
                     f"{r['found']:>5} {r['truth']:>5} {est:>9.0f} "
                     f"{f'[{lo:.0f}, {hi:.0f}]':>12} {safe:>6}  {names}")
    lines.append("")
    lines.append("Do stops come from plans of related models?")
    lines.append(f"  {'plan type':<20} {'plans with related models':>26} "
                 f"{'among all plans':>16} {'among stops':>12} {'among unsafe stops':>19}")
    for ptype in ("4 models x 1 scan", "2 models x 2 scans"):
        allp = [r for r in rows if r["plan_type"] == ptype]
        st = [s for s in stops if s["plan_type"] == ptype]
        un = [s for s in st if s["safe"] == "NO"]
        share = lambda xs: (f"{sum(related(models_in(x['plan_type'], x['plan_id'])) for x in xs)}"
                            f"/{len(xs)}") if xs else "0/0"
        lines.append(f"  {ptype:<20} {'':>26} {share(allp):>16} {share(st):>12} {share(un):>19}")
    lines.append("")
    by_repo = Counter((s["repo"], s["safe"]) for s in stops)
    lines.append("Stops by repository: " + ", ".join(
        f"{repo} {safe}: {n}" for (repo, safe), n in sorted(by_repo.items())))
    text = "\n".join(lines)
    print(text)
    (OUT / "05b_stops.txt").write_text(text + "\n")
    if stops:
        with (OUT / "05b_stops.csv").open("w", newline="") as f:
            keys = ["condition", "repo", "plan_type", "plan_id", "models", "related", "found",
                    "truth", "est", "lo", "hi", "safe"]
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows({k: s[k] for k in keys} for s in stops)
    print("\nSaved results/05b_stops.txt and 05b_stops.csv")


if __name__ == "__main__":
    main()
