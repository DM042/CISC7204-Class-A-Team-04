# Occupational AI exposure and employment arrangements in the United States, 2022–2026

CISC7204 · Class A · Team 04

Across 2,466,226 at-work adult person-months, usual part-time employment was 18.58% in the Low occupational exposure group and 12.57% in High under the Human Beta specification. This repository contains the analysis code, seven notebooks, figure assessments, codebooks and aggregate results.

## Inspect the results

[Overall estimates](Overall_Analysis/outputs/Overall_Table_v2.csv) · [Score comparison](check/results/score_comparison.csv) · [Score sensitivity figure](check/results/Exposure_score_gaps.png). The notebooks retain the calculation cells and interpretive text. Saved execution outputs were cleared from the public copies; figures and aggregate tables are provided separately.

## Data access and local setup

Obtain the registered [IPUMS CPS extract](https://cps.ipums.org/cps/) under the [IPUMS terms](https://cps.ipums.org/cps/terms.shtml). The study used the available Basic Monthly samples from January 2022 to September 2026, excluding October 2025. The builder defines the required CPS fields and filters. Place the authorized extract and the three source files named in [the input manifest](Data_Preparation/data/data_manifest_v2.csv) in `Data_Preparation/data/`. The manifest gives filenames, versions and reference hashes. A newly generated extract can have different compressed bytes. Sources for the mapping and exposure inputs include the [IPUMS occupational crosswalk](https://usa.ipums.org/usa/volii/occtooccsoc18.shtml), the [SOC crosswalk mirror](https://github.com/benjann/crosswalk) and [GPTs-are-GPTs](https://github.com/openai/GPTs-are-GPTs).

From the repository root, use Python 3.14 and install base R for the occupational figures. The following commands assume macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python Data_Preparation/src/build_analysis_table_v2.py
cp Data_Preparation/outputs/analysis_v2/analysis_table_v2.parquet check/data/
python report/reproduce_subgroup_tables.py
jupyter lab
```

An authorized holder of the course archive can instead restore the released shared table at `check/data/analysis_table_v2.parquet`. For the age module restore the exact `Member3_Age_Analysis_Submission/data/age_input_v2.parquet` checked by its manifest. For the historical audit restore `check/data/analysis_table.parquet` and any ancillary course input files expected by that notebook. Public copies exclude person-level extracts, legacy person-month data, the course archive, personal videos and presentation materials.

## Alberto Cairo visual assessments in the notebooks

The assignment’s page 2 NOTE asks how each storytelling visual follows effective design principles (01), then asks for evidence on four dimensions: **Truthful (02), Functional (03), Beautiful (04), and Insightful (05)**. The following links open the submitted notebooks. Cell positions count every Markdown and code cell from the top, starting at 1; they refer to the saved notebook order.

| Contributor and notebook | Markdown cell and visual assessed |
|---|---|
| [Gao Peng · Data preparation](Data_Preparation/notebooks/01_data_preparation_and_results.ipynb) | **16** — Figure 1, main employment rates; **19** — Figure 2, official indicator and exploratory proxy |
| [He Xinhua · Overall analysis](Overall_Analysis/Overall_Analysis.ipynb) | **15** — O1, rates across exposure groups; **17** — O2, High-minus-Low gaps |
| [Pei Jiayi · Age](Member3_Age_Analysis_Submission/cisc7204-Class_A-Team_04-AgeAnalysis.ipynb) | **14** — Section 7, age composition; **16** — Section 8, indicators within age groups; **18** — Section 9, High-minus-Low differences |
| [Qin Qiyue · Education](EducationAnalysis/notebook/cisc7204-Class_A-Team_04-EducationAnalysis_Final.ipynb) | **13** — E1, education composition; **16** — E2, indicators within education groups; **19** — E3, High-minus-Low differences |
| [Chen Junyang · Occupations](Occupational_Composition/Occupational_Composition.ipynb) | **11** — OC1, occupational composition; **12** — OC2, service and other occupations; **13** — OC3, contributions to the overall part-time rate |
| [Mao Wenhui · Robustness](check/02_robustness_checks.ipynb) | **19** — R1, exposure-score sensitivity |
| [Mao Wenhui · Data checks](check/01_data_check.ipynb) | **23** — Baseline verification table (additional table assessment) |

## Six reproduction paths

Each command starts in the directory shown. Notebook paths are relative to that directory. In JupyterLab choose the project kernel and run all cells in order. The occupation figures also require base R with Rscript on PATH.

| Contributor and working directory | Input | Runner or notebook | Output and expected check |
|---|---|---|---|
| Gao Peng · `Data_Preparation/` | Four sources in `data/data_manifest_v2.csv` | `python src/build_analysis_table_v2.py`, then `notebooks/01_data_preparation_and_results.ipynb` for the released table | `outputs/analysis_v2/analysis_table_v2.parquet` rebuilds 2,466,226 rows × 33 fields. |
| He Xinhua · `Overall_Analysis/` | Shared v2 table | `python run_overall_analysis.py` or `Overall_Analysis.ipynb` | `outputs/Overall_Table_v2.csv`. 18 checks. |
| Pei Jiayi · `Member3_Age_Analysis_Submission/` | `data/age_input_v2.parquet` | `python run_age_analysis.py` or `cisc7204-Class_A-Team_04-AgeAnalysis.ipynb` | `outputs/age_high_minus_low.csv`. 31 checks. Ages 18–34 usual part-time gap −7.50 pp. |
| Qin Qiyue · `EducationAnalysis/notebook/` | Shared v2 table | `cisc7204-Class_A-Team_04-EducationAnalysis_Final.ipynb` | `../education_outputs/education_gaps.csv`. 17 checks. High school or less usual part-time gap +3.08 pp. |
| Chen Junyang · `Occupational_Composition/` | Shared v2 table and team summary rates | `python run_occupation_analysis.py` or `Occupational_Composition.ipynb` | `outputs/overall_reconciliation.csv`. 26 checks. Usual part-time rates 18.58%, 14.82%, 12.57%. |
| Mao Wenhui · `check/` | Historical mapping and tables in `data/` for audit, shared v2 table and `data/summary_rates_v2_wide.csv` for final checks | `01_data_check.ipynb`, then `02_robustness_checks.ipynb` | `results/score_comparison.csv`. Usual part-time gap −6.01 pp (Human Beta), −9.97 pp (DV Beta). |

The shared input is `check/data/analysis_table_v2.parquet` relative to Team04_Project/. Historical tables support legacy checks only. EMPSTAT 12 means employed but absent during the reference week. WKSTAT 13/42 fall outside the at-work base (EMPSTAT 10). Low, Middle and High are the display labels. Some machine-readable exports store Middle as Mid.

