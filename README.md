# Paper A: estimating what AI security scans miss

Analysis code for Paper A (in preparation).
The analysis plan is fixed before the full analysis and registered on OSF.

## Run order

| Step | Command | Output |
| --- | --- | --- |
| 0 | `bash scripts/00_get_data.sh` | HoF-Bench at commit ddc5eb8 in `data/raw/` |
| 1 | `python scripts/01_check_data.py` | `results/01_data_summary.json` |

## Data

HoF-Bench (Simecek et al., 2026), Apache-2.0 licence,
https://github.com/weareaisle/HoF-Bench, commit
ddc5eb84cb2d7bc95c66e1da84352036423b901f.

Development repositories (fixed in the plan, seed 20261229): curl, pearweb.
All other repositories are test data and are not used to build the method.
