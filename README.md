# Routine blood counts beyond age for distinguishing bullous pemphigoid from four other skin diseases

Analysis code and aggregate results for a retrospective study of patients with a pathology report of bullous pemphigoid (BP), pemphigus, eczema, urticaria or prurigo in seven Hong Kong Hospital Authority clusters (2000–2024). The study asks whether five routine blood counts (eosinophils, white blood cells, neutrophils, lymphocytes and platelets) add to age and sex in distinguishing BP from each of the four diseases, using leave-one-cluster-out validation.

## Data availability

Patient-level data were obtained from the Hospital Authority Clinical Data Analysis and Reporting System and cannot be shared under the conditions of the ethics approvals. This repository contains no patient-level data, patient-level predictions or fitted models. The scripts read local analysis files (for example `data.joblib`) that are not included, so they cannot be rerun without approved access to the data. The code is provided so that the analyses can be inspected, and reproduced by researchers with such access.

## Contents

Folder names follow the original project layout, so the links between analyses in the code still resolve.

The code and result tables label the four prespecified logistic models by letter; the manuscript uses descriptive names:

| Code | Manuscript | Predictors |
|---|---|---|
| A | basic model | age (cubic B-spline) and sex |
| B | eosinophil model | basic model + eosinophil count |
| C | blood-count model (primary) | basic model + five blood counts |
| D | test-ordering model | basic model + indicators of which of 64 laboratory tests had a result |
| M0LR | basic model + report year (sensitivity analysis) | basic model + calendar year of the pathology report |

| Folder | Contents | Used in the manuscript for |
|---|---|---|
| `02_Experiment_Workspace/BP_M19_LOCO_SimpleLR_20261214` | Prespecified logistic regression Models A–D under leave-one-cluster-out validation, bootstrap intervals and full-cohort odds ratios | Primary analysis: Tables II–III, S1, S3–S4, S8; Figures 2–3 |
| `02_Experiment_Workspace/BP_M20_ConflictMean_Sensitivity_20261215` | Models A–D refitted with conflicting nearest-day comparator results averaged instead of set to missing (`source/m20.py`); same validation and bootstrap as M19 | Sensitivity analysis: Table III, Table S9 |
| `02_Experiment_Workspace/BP_M18_LOCO_PreReport_20261214` | Validation using only counts measured before the report date | Sensitivity analysis; pipeline estimability |
| `02_Experiment_Workspace/BP_M17_LOCO_AgeBaseline_20261214` | Age-only baselines and Model A with report year | Report-year comparison |
| `02_Experiment_Workspace/BP_Four_Pairwise_HA_LOCO_Supplement_20261205` | Machine-learning pipeline (fixed feature-selection and classifier combinations) under leave-one-cluster-out validation | Machine-learning comparator; search spaces in Table S7 |
| `02_Experiment_Workspace/BP_Four_Pairwise_60Routes_20261202` | Comparison of 60 feature-selection and classifier combinations by nested cross-validation of the whole cohort | Choice of the pipeline combinations (Appendix S1) |
| `02_Experiment_Workspace/ccfa-workfiles/checks/five-disease-d0-d1/tables` | Aggregate cohort tables: cohort counts, cluster counts, hospital-to-cluster crosswalk, laboratory units, overlap between disease groups | Cohort assembly (Figure 1, Appendix S1) |
| `03_JEADV_Submission` | `source/ms_numbers.py` (characteristics, flow counts, cluster-level AUCs, calibration deciles, Model C specification, odds-ratio bootstrap), `source/calibration_ci.py` (bootstrap CIs for the calibration intercept and slope, replaying the M19 resamples), `source/heterogeneity.py` (random-effects τ² and 95% prediction intervals of the cluster AUCs), `source/lab_conflicts.py` (counts of comparator results lost to conflicting nearest-day values), `source/figures.py` (Figures 2–4), and the resulting `numbers/` and `figures/` | Tables I–II, IV, S2, S5–S6; Figures 1–4 |

Each analysis folder keeps its protocol (`Protocol.md`, in Chinese), results summary (`Results.md`, where available), configuration (`config.json`), source code (`source/`) and aggregate result tables (`tables/`).

## Environment

Python 3.12.14 with the package versions in `requirements.txt`. Analysis scripts are run from their `source/` folder.

## Not included

- Patient-level data, intermediate data, patient-level predictions, caches and fitted models.
- The code that reads the raw data exports and assembles the cohort. The rules it applies (index date, eligibility window, value matching, cluster assignment) are described in Appendix S1 of the manuscript.
- Per-trial run logs of the machine-learning searches (timings and process records), which are kept locally.
- The output of `lab_conflicts.py` (`numbers/Lab_conflicts.json`), which contains small counts per disease group and laboratory test; the totals used in the manuscript are reported in Appendix S1. `lab_conflicts.py` and `m20.py` read the intermediate extraction of laboratory results, which is patient-level and not included.
