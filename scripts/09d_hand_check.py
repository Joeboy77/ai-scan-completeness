"""Step 9d: hand check of the automated judge (analysis plan, Section 6, item 3).

  python scripts/09d_hand_check.py --make
      Draws 100 judge decisions (seed 20261229): 40 judged "match", 30 "partial",
      30 "no_match", spread over repositories and conditions. Writes
        results/09d_handcheck_sheet.csv   for the authors; the judge's verdict is hidden
        results/09d_handcheck_key.csv     the judge's verdicts; do not open before scoring
      Author A checks items 1-60, author B items 41-100, so items 41-60 are
      checked by both (agreement between authors).

  Fill in the sheet: in verdict_A (items 1-60) and verdict_B (items 41-100) write
  match, partial or no_match, using the judge's rule: same code path, same root
  cause, same attacker condition and same impact = match; some but not all =
  partial; otherwise no_match. Save it under the same name, as CSV.

  python scripts/09d_hand_check.py --split
      Splits the sheet into one file per author, so that neither sees the
      other's answers on the shared items 41-60:
        results/09d_handcheck_A.csv   items 1-60, column verdict_A
        results/09d_handcheck_B.csv   items 41-100, column verdict_B
      Each author fills in only their own file and saves it under the same name.

  python scripts/09d_hand_check.py --score
      Agreement of the authors with the judge (Cohen's kappa, 3 classes and
      match against not match), the judge's false-match rate, and agreement
      between the two authors on items 41-60.
      Saves results/09d_handcheck_score.txt
"""
import ast
import csv
import gzip
import json
import random
import sys
from collections import Counter

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import RAW  # noqa: E402

OUT = Path("results")
SHEET = OUT / "09d_handcheck_sheet.csv"
KEY = OUT / "09d_handcheck_key.csv"
SEED = 20261229
QUOTA = {"match": 40, "partial": 30, "no_match": 30}
CLASSES = ("match", "partial", "no_match")


def _parse(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def task_info():
    bench = json.loads((RAW / "benchmark/hof_bench_v1.json").read_text())
    repos = sorted(((rec["repo_url"].rstrip("/").split("/")[-1].lower(), rec) for rec in bench),
                   key=lambda x: x[0])
    out, n = {}, 0
    for repo, rec in repos:
        for det in sorted(rec["detections"], key=lambda d: d["cve_id"]):
            n += 1
            out[f"hofv1-task-{n:03d}"] = (repo, det)
    return out


def cut(text, n):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n - 1] + "\u2026"


def make():
    tasks = task_info()
    pool = {c: [] for c in CLASSES}
    for cond in ("context", "no-context"):
        with gzip.open(RAW / f"results/findings/{cond}.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                v = _parse(r["reference_judge"]).get("verdict")
                if v in pool:
                    pool[v].append(r)
    rng = random.Random(SEED)
    picked = []
    for verdict, k in QUOTA.items():
        rows = sorted(pool[verdict], key=lambda r: (r["repo_id"], r["condition"], r["task_id"],
                                                     r["model"], r["detector_pass"]))
        by_repo = {}
        for r in rows:
            by_repo.setdefault(r["repo_id"], []).append(r)
        chosen = []
        repos = sorted(by_repo)
        while len(chosen) < k:  # round-robin over repositories, random within each
            for repo in repos:
                if by_repo[repo] and len(chosen) < k:
                    chosen.append(by_repo[repo].pop(rng.randrange(len(by_repo[repo]))))
        picked += chosen
    rng.shuffle(picked)
    sheet, key = [], []
    for i, r in enumerate(picked, 1):
        repo, det = tasks[r["task_id"]]
        exp = _parse(det["expected_vulnerability"])
        fi = _parse(r["finding"])
        sheet.append({
            "item": i, "repo": repo, "cve_id": det["cve_id"],
            "expected_title": cut(exp.get("title"), 200),
            "expected_file": exp.get("file_path"),
            "expected_lines": f"{exp.get('line_start')}-{exp.get('line_end')}",
            "expected_description": cut(exp.get("description"), 700),
            "finding_title": cut(fi.get("title"), 200),
            "finding_file": fi.get("path"),
            "finding_lines": f"{fi.get('start_line')}-{fi.get('end_line')}",
            "finding_root_cause": cut(fi.get("root_cause"), 700),
            "finding_attacker_control": cut(fi.get("attacker_control"), 300),
            "finding_impact": cut(fi.get("impact"), 300),
            "verdict_A": "" if i <= 60 else "(not yours)",
            "verdict_B": "" if i >= 41 else "(not yours)",
            "notes": ""})
        key.append({"item": i, "judge_verdict": _parse(r["reference_judge"]).get("verdict"),
                    "condition": r["condition"], "model": r["model"],
                    "detector_pass": r["detector_pass"]})
    OUT.mkdir(exist_ok=True)
    for path, rows in ((SHEET, sheet), (KEY, key)):
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"Wrote {SHEET} ({len(sheet)} items) and {KEY}.")
    print("Author A: items 1-60 (column verdict_A). Author B: items 41-100 (verdict_B).")


SPLIT = {"A": (OUT / "09d_handcheck_A.csv", range(1, 61)),
         "B": (OUT / "09d_handcheck_B.csv", range(41, 101))}


def split():
    with SHEET.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for who, (path, items) in SPLIT.items():
        other = "verdict_B" if who == "A" else "verdict_A"
        keep = [{k: v for k, v in r.items() if k != other} for r in rows if int(r["item"]) in items]
        if path.exists():
            sys.exit(f"{path} exists already; delete it first if you mean to start again")
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(keep[0]))
            w.writeheader()
            w.writerows(keep)
        print(f"Wrote {path}: items {items.start}-{items.stop - 1}, fill in verdict_{who}")


def merged_sheet():
    """The sheet with both authors' answers: from the two split files if they
    exist, otherwise from the single sheet."""
    with SHEET.open(encoding="utf-8") as f:
        sheet = {int(r["item"]): r for r in csv.DictReader(f)}
    for who, (path, _) in SPLIT.items():
        if path.exists():
            with path.open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    sheet[int(r["item"])][f"verdict_{who}"] = r.get(f"verdict_{who}", "")
    return sheet


def kappa(a, b, labels):
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score():
    sheet = merged_sheet()
    with KEY.open() as f:
        key = {int(r["item"]): r["judge_verdict"] for r in csv.DictReader(f)}
    norm = lambda v: v.strip().lower().replace(" ", "_").replace("-", "_")
    human, judge, missing = [], [], []
    for i in sorted(sheet):
        v = sheet[i]["verdict_A"] if i <= 60 else sheet[i]["verdict_B"]
        v = norm(v)
        if v not in CLASSES:
            missing.append(i)
            continue
        human.append(v)
        judge.append(key[i])
    L = [f"Hand check of the automated judge: {len(human)} items scored"
         + (f"; {len(missing)} not filled in: {missing}" if missing else ""), ""]
    agree = sum(h == j for h, j in zip(human, judge)) / len(human)
    L.append(f"Exact agreement with the judge: {agree:.0%}; Cohen's kappa "
             f"{kappa(human, judge, CLASSES):.2f} (3 classes)")
    hb = ["match" if h == "match" else "not" for h in human]
    jb = ["match" if j == "match" else "not" for j in judge]
    L.append(f"Match against not match: agreement {sum(x == y for x, y in zip(hb, jb)) / len(hb):.0%}; "
             f"kappa {kappa(hb, jb, ('match', 'not')):.2f}")
    jm = [h for h, j in zip(human, judge) if j == "match"]
    if jm:
        L.append(f"Judge said match, authors said no_match: {sum(h == 'no_match' for h in jm)}/{len(jm)} "
                 f"(judge false-match rate {sum(h == 'no_match' for h in jm) / len(jm):.0%})")
    jn = [h for h, j in zip(human, judge) if j == "no_match"]
    if jn:
        L.append(f"Judge said no_match, authors said match: {sum(h == 'match' for h in jn)}/{len(jn)}")
    L.append("")
    L.append("Confusion (rows: judge, columns: authors)")
    L.append("  " + " ".join(f"{c:>9}" for c in ("", *CLASSES)))
    for j in CLASSES:
        L.append("  " + f"{j:>9} " + " ".join(f"{sum(1 for h, jj in zip(human, judge) if jj == j and h == c):>9}"
                                             for c in CLASSES))
    a2 = [norm(sheet[i]["verdict_A"]) for i in range(41, 61)]
    b2 = [norm(sheet[i]["verdict_B"]) for i in range(41, 61)]
    pairs = [(x, y) for x, y in zip(a2, b2) if x in CLASSES and y in CLASSES]
    if pairs:
        x, y = zip(*pairs)
        L.append("")
        L.append(f"Between the two authors, items 41-60: agreement "
                 f"{sum(p == q for p, q in pairs) / len(pairs):.0%}; kappa {kappa(x, y, CLASSES):.2f}")
    L += [""] + reweighted(human, judge)
    text = "\n".join(L)
    print(text)
    (OUT / "09d_handcheck_score.txt").write_text(text + "\n")


def reweighted(human, judge):
    """The sample was drawn in fixed shares per judge verdict (40/30/30), not
    in the shares the judge gave overall. Reweight each verdict group by its
    size among all judge decisions (both conditions) to estimate how many
    decisions the authors would call a match, against the strict count (the
    judge's matches, used by the main analysis) and the lenient count (match
    or partial, check 9b). Intervals: 20,000 draws from Beta(a+1/2, b-a+1/2)
    per group (Jeffreys). Exploratory, added after the hand check was scored."""
    pop = Counter()
    for cond in ("context", "no-context"):
        with gzip.open(RAW / f"results/findings/{cond}.jsonl.gz", "rt") as f:
            for line in f:
                v = _parse(json.loads(line)["reference_judge"]).get("verdict")
                if v in CLASSES:
                    pop[v] += 1
    rng = np.random.default_rng(SEED)
    out = [f"Reweighted to all {sum(pop.values())} judge decisions "
           f"(match {pop['match']}, partial {pop['partial']}, no_match {pop['no_match']}):"]
    strict, lenient = pop["match"], pop["match"] + pop["partial"]
    for label, said in (("match", {"match"}), ("match or partial", {"match", "partial"})):
        tab = {j: (sum(h in said for h, jj in zip(human, judge) if jj == j),
                   sum(jj == j for jj in judge)) for j in CLASSES}
        point = sum(pop[j] * a / b for j, (a, b) in tab.items() if b)
        draws = sum(pop[j] * rng.beta(a + 0.5, b - a + 0.5, 20000) for j, (a, b) in tab.items() if b)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        out.append(f"  authors would say {label}: {point:.0f} (95% interval {lo:.0f} to {hi:.0f}); "
                   f"strict count {strict} ({point / strict - 1:+.0%}, {lo / strict - 1:+.0%} to "
                   f"{hi / strict - 1:+.0%}); lenient count {lenient} ({point / lenient - 1:+.0%})")
    out.append("  Counts are of judge decisions (findings), not of scans finding a CVE.")
    return out


if __name__ == "__main__":
    if "--make" in sys.argv:
        make()
    elif "--split" in sys.argv:
        split()
    elif "--score" in sys.argv:
        score()
    else:
        print(__doc__)
