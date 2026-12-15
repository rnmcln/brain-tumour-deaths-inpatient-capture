# Malignant brain tumour mortality in Germany: death certificates and inpatient discharge records

Data and code for a comparison of deaths certified with malignant neoplasm of brain (ICD-10 C71) as underlying cause with fatal inpatient discharge episodes coded C71 in Germany, 2000 to 2025.

## Question

German cause-of-death statistics count deaths by underlying cause; hospital data record an episode as fatal only when the patient dies during an acute admission. The study compares the number of fatal inpatient episodes coded C71 with the number of deaths certified to C71, by year, age, sex and against eleven other cancer sites, and describes two coded dispositions of C71 admissions: palliative complex-treatment codes and discharge to an inpatient hospice.

## Measures

The sources are not linked. For each year:

- D: deaths certified with C71 as underlying cause (persons)
- H_p: fatal discharge episodes (discharge reason 07) with C71 as principal diagnosis
- H_s: fatal episodes with C71 as a secondary diagnosis
- H_ps: fatal episodes with C71 in both roles
- H_a = H_p + H_s − H_ps: fatal episodes with C71 in any diagnosis position

The principal-diagnosis ratio is 100 × H_p / D and the any-diagnosis ratio 100 × H_a / D, both expressed as fatal episodes per 100 certified deaths. They are ratios of separately enumerated counts, not proportions of decedents, and can in principle exceed 100.

## Data

| File | Content | Source |
|---|---|---|
| `data/destatis/c71_cause_of_death.csv` | C71 underlying-cause deaths, 1998–2025 | GBE-Bund, table "Sterbefälle, Sterbeziffern (ab 1998)" |
| `data/destatis/c71_cause_of_death_subcodes.csv` | C71.0–C71.9 deaths, 1998–2024 | as above |
| `data/destatis/c71_cause_of_death_age_sex.csv` | C71 deaths by sex and five-year age group, 2019–2025 (empty cells: suppressed) | as above |
| `data/destatis/comparator_cause_of_death.csv` | Underlying-cause deaths for eleven comparator sites, 2019–2025 | GENESIS-Online 23211-0001 |
| `data/destatis/hospital_diagnosis_genesis_23131.csv` | Discharges and in-hospital deaths by three-digit principal diagnosis (C15–C72 sites used), 2000–2025 | GENESIS-Online cube 23131BJ013 |
| `data/destatis/c71_hospital_diagnosis_sex_age_genesis.csv` | As above for C71 by sex and age group | GENESIS-Online cube 23131BJ016 |
| `data/destatis/c71_hospital_diagnosis.csv` | C71 discharges and deaths, 2000–2023, first extraction (July 2026); used only to confirm that the GENESIS cube reproduces the series | GBE-Bund, table "Diagnosedaten der Krankenhäuser ab 2000" |
| `data/eurostat/c70_c72_deaths.csv` | Deaths from C70–C72, Germany, 2011–2023 | Eurostat hlth_cd_aro |
| `data/inek/extraction_log.csv` | One row per accepted InEK DatenBrowser query: filters, count, sex share, length of stay, age-class percentages | InEK DatenBrowser, §21 KHEntgG data years 2019–2025 |
| `data/inek/intersection_registers.csv` | C71 subcode rows of the diagnosis registers read on the fatal principal-C71 and both-role queries | as above |
| `data/inek/bladder_episode_check.csv` | C67 episode counts in the annual DRG data sets, the within-year DRG deliveries and the within-year Hybrid-DRG (HYB) delivery, 2023–2025 | as above |
| `data/inek/extraction_july2026_summary.csv` | C71 counts from the first (superseded) extraction, kept to document the revision | as above |
| `data/CHECKSUMS.sha256` | SHA-256 of every committed input file | |

Destatis and GBE-Bund data are published under the Data licence Germany – attribution – version 2.0 (dl-de/by-2-0), Eurostat data under the Eurostat reuse policy. The InEK DatenBrowser has no programming interface; queries were entered in the web interface and every accepted execution is logged. `queries/inek_query_grid.csv` lists the filters for each quantity and the runs in which it was extracted. Runs 1 and 2 are two independent extractions of the C71 counts and comparator deaths; run 3 adds comparator palliative and hospice counts for 2025 under the first definition; run 4 adds fully inpatient episode counts, separate OPS families (8-982, 8-98e, 8-98h) and a third extraction of H_ps; run 5 adds comparator episode denominators and OPS families for 2025 and two further comparator sites; run 6 adds any-diagnosis counts for pancreas, lung and prostate; run 7 repeats the C71 palliative-code queries for 2019–2024 with a separate count of the codes offered; run 8 (`bladder_episode_check.csv`) compares C67 episode counts between the annual data sets (grouped with the following year's grouper) and the within-year deliveries. A query was accepted only when the number of codes selected in each field equalled the number of codes the interface offered for that rubric.

## Reproducing the results

Python 3.10 or later.

```
pip install -r requirements.txt
python run_all.py
```

This writes `results/results.json`, the tables in `results/tables/`, the acceptance checks in `results/checks.txt` and Figures 1–3 in `figures/` (PDF, EPS, PNG; TIFF is written but not committed). The run is deterministic and takes a few seconds.

`scripts/fetch_genesis.py` downloads the GENESIS-Online inputs again (a free account token is needed) and reports any value that differs from the committed files.

## Methods in brief

- Long-run series: quasi-Poisson log-linear model of in-hospital deaths with log D as offset, fitted for 2004–2019 and extrapolated to 2020–2025, with delta-method intervals for observed-to-expected ratios; sensitivity fits for 2006–2019, 2010–2019 and 2004–2018 (`src/capture/models.py`, `src/capture/analysis.py`).
- Age and sex: §21 counts recovered from the two-decimal percentages of the Info register, class by class, and harmonised with five-year cause-of-death groups into six bands; the cause-of-death band below 50 years is the all-ages total minus the groups from 50 years. Age-standardised sex comparison uses the hospital-diagnosis statistics, which provide deaths by sex and age jointly.
- Comparators: every cancer site reported as a single three-digit rubric in the cause-of-death short list with at least 30,000 certified deaths in 2019–2025; same rubric in numerator and denominator.
- Checks (`src/capture/checks.py`): age percentages, nesting of all counts, agreement of repeated extractions, exact age reconstruction, GBE-Bund against GENESIS, agreement of §21 and hospital-diagnosis fatal episodes for every site and year within 3%, agreement of the palliative-code re-extraction with run 4, location of the C67 episode difference between the annual and within-year 2025 data in DRGs L20B and L20C, and agreement of the fatal any-diagnosis C71 episodes aged 18 years or over (2019–2022) with the published adult counts of Fink et al. (J Neurooncol 2024;167:323–338).

## Layout

```
data/        committed input counts
queries/     InEK query grid
src/capture/ configuration, data loading, models, analysis, checks, figures
scripts/     data re-download
results/     outputs of run_all.py
figures/     Figures 1–3
```

## Citation

See `CITATION.cff`. Archived at Zenodo: [10.5281/zenodo.25217666](https://doi.org/10.5281/zenodo.25217666) (all versions).

## Licence

Code: MIT. Data files: see the source licences above.
