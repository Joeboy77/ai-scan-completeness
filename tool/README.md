# scancount

How many vulnerabilities did the AI scans miss? `scancount` takes the results of
repeated AI security scans of one codebase and estimates how many flaws exist in
total, how complete the scanning is, and whether it is safe to stop.

It implements the corrected capture-recapture model (V1) of the paper *How Many
Vulnerabilities Did the AI Miss? Reliable Stopping Rules for AI Security Scanning*
(Joseph Acheampong and Paul Nii Takie Ammah, University of Ghana; in preparation). `scancount/_model.py` is the paper's
`src/corrected.py`, unchanged; a test checks this.

## Install

```
pip install "./tool[fast]"        # from the repository root; [fast] adds the nutpie sampler
```

Python 3.11 or later. Without `[fast]` it uses PyMC's own sampler, which is slower.

## Input

A CSV file with one row per flaw found by a scan:

```
scan,model,finding
run-1,model-a,SQLi in login.php
run-1,model-a,XSS in search
run-2,model-a,SQLi in login.php
run-3,model-b,
```

- `scan`: a label for one scan (one run of one model over the code).
- `model`: the model that ran it. Repeated runs of one model share the name; the
  method accounts for runs of one model tending to find the same flaws.
- `finding`: a label for the flaw, the same label whenever any scan finds it.
  Deduplicate first. Leave it empty for a scan that found nothing.

## Use

```
scancount example                          # writes example.csv (made-up data)
scancount estimate example.csv
scancount forecast example.csv --new 2     # 2 more models, one run each
scancount forecast example.csv --more model-a:2
```

On the example (9 scans, 3 models; the made-up code has 25 flaws):

```
Method V1: 9 scans from 3 models; 17 distinct flaws found
Estimated total:        24  (95% interval 17 to 46)
Estimated completeness: 71%  (95% interval 37% to 100%)
Chance at least 80% found: 0.33
Decision: continue: further scans are likely to find flaws not yet found
```

A fit takes about 20 to 60 seconds. `--quick` halves the sampling for a first
look; `--json` prints the full result. From Python:

```python
from scancount import read_scans, estimate, forecast
sets, models, _ = read_scans("scans.csv")
estimate(sets, models)["decision"]
```

## The three answers

- **stop**: at least 80% of the flaws these scans can find have been found,
  with probability 0.90 or more.
- **continue**: further scans are likely to find more.
- **not enough evidence**: the scans cannot bound the total. Run more scans,
  preferably with other models.

On the paper's test repositories, V1's 95% intervals held the true count in 95% of
scan plans. It rarely says stop: with 10 to 20 flaws per codebase the data seldom
support that certainty, and the rules that do stop often were unsafe in most of
their stops. See the paper for the numbers.

## Limits

- Only flaws that the models used can detect are counted. A flaw that no model
  finds leaves no trace in the data; no method of this kind can count it.
- A model not yet used is treated as a draw from the models already seen, so the
  forecast does not say *which* model to add.
- `--known` (method V2) uses flaws known to exist before scanning, such as
  planted ones. It is only as good as the assumption that they are a random
  sample of all flaws; planted flaws are often easier or harder than real ones.
- Only the default rule (80%, certainty 0.90) was evaluated in the paper.

## Tests

```
cd tool && python -m pytest tests
```

## License and citation

MIT (see `LICENSE` in the repository root). To cite, see `CITATION.cff`; correspondence to Paul Nii Takie Ammah, pammah@ug.edu.gh.
