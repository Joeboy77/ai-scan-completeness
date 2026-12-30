# Paper A: estimating what AI security scans miss

Analysis code for Paper A (in preparation).
The analysis plan (docs/analysis-plan.pdf) is fixed before the test run and dated by the
git tag `plan-locked`. On submission the repository is archived on Zenodo.
Main method: V1 (src/corrected.py defaults). Secondary method: V2, V1 told about
planted flaws (`known=`).

## Run order

| Step | Command | Output |
| --- | --- | --- |
| 0 | `bash scripts/00_get_data.sh` | HoF-Bench at commit ddc5eb8 in `data/raw/` |
| 1 | `python scripts/01_check_data.py` | `results/01_data_summary.json` |
| — | `python tests/test_estimators.py` | checks the estimators on hand-worked cases |
| 2 | `python scripts/02_standard_estimators.py` | `results/02_dev_*.csv`, `results/02_ratio_calibration.json` |
| 3 | `python scripts/03_more_baselines.py` | `results/03_dev_*` (log-linear, stopping rules, chart) |
| 4 | `python scripts/04_simulation.py` | `results/04_sim_*` (corrected model on simulated data, about 20 minutes) |
| 5 | `python scripts/05_corrected_dev.py` | `results/05_dev_*` (corrected model on the development repositories, about 40 minutes) |
| 5b | `python scripts/05b_inspect_stops.py` | `results/05b_stops.*` (which plans the corrected model stopped on) |
| 6 | `python scripts/06_variants_dev.py` | `results/06_dev_*` (V1 wider prior, V2 plus known flaws; about 70 minutes) |
| 7 | GitHub Actions: **Final simulation** workflow (or `python scripts/07_final_simulation.py --scenario A`) | `results/07_sim_*` (final simulation with the locked methods; scenarios A and B run side by side, about 2.5 hours) |
| 8 | GitHub Actions: **Test repositories** workflow (run once, after the `plan-locked` tag) | `results/08_test_*` (the locked analysis on the six test repositories) |
| 9a | `python scripts/09a_vsat_external.py` | `results/09a_vsat*` (external test on VSAT, about 30 minutes) |
| 9c | `python scripts/09c_contamination.py` | `results/09c_*` (are older CVEs found more often?) |
| 9d | `python scripts/09d_hand_check.py --make`, fill in the sheet, then `--score` | `results/09d_*` (hand check of the judge) |
| 10 | Actions: "Forecast" > Run workflow (or `python scripts/10_forecast.py`) | `results/10_fc_*`, `10_forecast_summary.txt`, `10_forecast.png` (H8) |
| 9b, 9f | Actions: "Robustness" > Run workflow | `results/09b_lenient_*` (lenient matching), `results/09f_*` (stop trade-off, exploratory) |
| 11 | Actions: "Final checks" > Run workflow | `results/11a_overlap.txt` (H2), `11b_difficulty.txt` (H3), `11c_placebo.txt` (placebo), `11e_refits_summary.txt` (checks 5 and 6, kappa, targets), `11d_sequential_summary.txt` (scans used), `11f_false_findings_summary.txt` (objection 8) |
| 9e | `python scripts/09e_convergence.py` | `results/09e_convergence.txt` (simulation without unsettled fits) |

## Requirements

Steps 0 to 2 need only Python 3.10 or later. Steps 3 and later need the packages in
`requirements.txt`: `pip install -r requirements.txt`.

## Data

VSAT per-run tables (Hirashima, 2026), CC BY 4.0, in `data/vsat/` (see `data/vsat/SOURCE.md`).


HoF-Bench (Simecek et al., 2026), Apache-2.0 licence,
https://github.com/weareaisle/HoF-Bench, commit
ddc5eb84cb2d7bc95c66e1da84352036423b901f.

Development repositories (fixed in the plan, seed 20261229): curl, pearweb.
All other repositories are test data and are not used to build the method.

## scancount, the tool

`tool/` holds `scancount`, a command-line tool that applies the paper's method (V1) to anyone's scan results: see `tool/README.md`.

## License and citation

Code: MIT (`LICENSE`). VSAT data: CC BY 4.0, Hirashima (2026). Cite with `CITATION.cff`.

Authors: Joseph Acheampong and Paul Nii Takie Ammah (corresponding author, pammah@ug.edu.gh), Department of Computer Science, University of Ghana.
