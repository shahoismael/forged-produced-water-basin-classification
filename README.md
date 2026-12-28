# forged-produced-water-basin-classification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25727898.svg)](https://doi.org/10.5281/zenodo.25727898)
[![Release](https://img.shields.io/github/v/release/shahoismael/forged-produced-water-basin-classification)](https://github.com/shahoismael/forged-produced-water-basin-classification/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![scikit-learn 1.9.0](https://img.shields.io/badge/scikit--learn-1.9.0-orange.svg)](https://scikit-learn.org/)
[![Data: USGS](https://img.shields.io/badge/Data-USGS%20NPWGD%20v3.0-green.svg)](https://doi.org/10.5066/P9DSRCZJ)

Code and results for:

> **Produced-water analyses forged within laboratory error can mislead machine learning classification of basin of origin**

Machine learning can assign produced water (oil and gas brine) to its basin of origin from major ions. This repository tests how often a simulated forger can disguise the basin by changing the reported values within laboratory error, and whether a reviewer can tell which reports to trust.

All forgeries are simulated. The data contain no confirmed case of fraud.

## Main results

| | Value (95% interval) |
|---|---|
| Balanced accuracy of the classifier on unseen blocks | 37.9% (35.5 to 39.8) |
| Basin changed by laboratory error alone | 12.0% (10.7 to 13.3) |
| Success of the guided forger | 45.3% (41.8 to 49.0) |
| Success of the outside forger, own copy trained on other blocks | 18.7% (16.6 to 21.1) |
| Successful forgeries caught by the boundary check, unequal limits | 83.8% (82.0 to 85.7) |
| Same, by a confidence cut-off | 51.6% (47.9 to 55.1) |
| Genuine reports left undecided by either | 50.4% |

These rates give each basin about the same weight. Weighted by the number of reports in each basin, the guided forger succeeded in 34.3% (30.1 to 38.7) and laboratory error alone changed the basin in 7.7% (6.5 to 9.0).

Additional checks, designed after the main results were known (script 9, one random seed):

| | Value (95% interval) |
|---|---|
| Success of the outside forger, own copy trained on the same public reports | 40.4% (37.2 to 43.8) |
| Success of a forger who must reach a basin within 250 km | 23.6% (20.1 to 27.2) |
| Successful forgeries caught by simulating random re-tests, unequal limits | 87.6% (85.8 to 89.4) |
| Same, by the boundary check, on the same reports | 83.1% (81.0 to 85.0) |

## Contents

| Folder | Contents |
|---|---|
| `code/` | Scripts 1 to 9 and the shared rules (`paper_c_tools.py`) |
| `data/clean/` | The 65,854 filtered reports used in the study, derived from the USGS database |
| `results/` | Outputs of every script, one folder each |
| `docs/` | The method as locked on 20 December 2026, before the main experiment, and the addendum of 21 December 2026 |

"Paper C" in file names and reports is the working name of the paper. Results in `04b_rehearsal` test the rules and are not results of the paper.

## Source data

These files are needed only to repeat scripts 1 to 3 from the beginning.

| Place in this folder | Source |
|---|---|
| `data/usgs/USGS_NPWGDv3_excel.xlsx` | USGS National Produced Waters Geochemical Database, version 3.0, https://doi.org/10.5066/P9DSRCZJ |
| `data/usgs/USGSPWDBv2.3c.csv` | The same database, version 2.3, https://doi.org/10.5066/F7J964W8 |
| `data/Shelton-2021/PWGDBStep6_80percent.csv`, `PWGDBStep6_60percent.csv` | Shelton et al. (2021), https://doi.org/10.5066/P95G2SZC |

The filtered file `data/clean/paper_c_reports.csv` has the SHA-256 `bd22f64b832a30e7bbcb8fc62bab38983208442663d50fafbc853fdcc1f2301f`.

## Running

```
python -m pip install -r requirements.txt
cd code
```

| Command | Does |
|---|---|
| `python 01_check_data.py` | Checks the source data |
| `python 02_prepare_and_split.py` | Filters the data and makes the blocks and folds |
| `python 03_reproduce_shelton.py` | Reproduces the published classifier |
| `python 04a_accuracy_gate.py` | Tests the classifier on the pilot blocks |
| `python 04b_rehearsal.py` | Rehearses every later step on the pilot blocks |
| `python 05_main_study.py --fold 1` (then 2 to 5) | Main experiment |
| `python 06_statistics.py` | Main tables |
| `python 07_robustness.py` | Robustness checks |
| `python 08_blind_test.py --score ../results/08_blind_test/answers_geologist.csv ../results/08_blind_test/answers_engineer.csv` | Scores the blind expert test |
| `python 09_review_checks.py` | Additional checks (called "simple check" in its report: the simulated re-test check) |

Scripts 6 and 8 can be run at once from the files in this repository. Scripts 5 and 7 skip the parts that are already in `results/`. To repeat them, first move `results/05_main_study` or `results/07_robustness` elsewhere. An interrupted run continues where it stopped.

## Licence

Code: MIT (see `LICENSE`). The USGS source data are in the public domain. Please cite the database when using the filtered file.
