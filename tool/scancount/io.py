"""Reading scan results.

Input: a CSV file with one row per flaw found by a scan.

    scan,model,finding
    run-1,model-a,SQLi in login.php
    run-1,model-a,XSS in search
    run-2,model-a,SQLi in login.php
    run-3,model-b,

  scan     any label for one scan (one run of one model over the code)
  model    the model that ran the scan; repeated runs of a model share it
  finding  a label for the flaw, the same label whenever any scan finds that
           flaw (deduplicate first). Leave it empty for a scan that found
           nothing, so the scan still counts.
"""
import csv
from pathlib import Path


class InputError(ValueError):
    pass


def read_scans(path):
    """Returns (found_sets, scan_models, scan_labels)."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        need = {"scan", "model", "finding"}
        cols = {c.strip().lower() for c in (reader.fieldnames or [])}
        if not need <= cols:
            raise InputError(f"{path.name} needs the columns scan, model, finding; "
                             f"it has {', '.join(reader.fieldnames or []) or 'none'}")
        found, model_of = {}, {}
        for i, row in enumerate(reader, start=2):
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            scan, model, finding = row["scan"], row["model"], row["finding"]
            if not scan or not model:
                raise InputError(f"line {i}: scan and model must not be empty")
            if model_of.setdefault(scan, model) != model:
                raise InputError(f"line {i}: scan {scan!r} is listed under two models, "
                                 f"{model_of[scan]!r} and {model!r}")
            found.setdefault(scan, set())
            if finding:
                found[scan].add(finding)
    if not found:
        raise InputError(f"{path.name} lists no scans")
    labels = sorted(found)
    return [found[s] for s in labels], [model_of[s] for s in labels], labels
