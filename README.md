# Malignant brain tumour deaths in German inpatient records

Data and code for a study of how many national deaths from malignant neoplasm of brain (ICD-10 C71) in Germany appear as C71-coded deaths in acute inpatient records, 2000 to 2025.

## Question

German cause-of-death statistics count every death by underlying cause but do not report place of death by cause. Hospital data (the hospital-diagnosis statistics and the nationwide §21 KHEntgG inpatient data) record deaths only when they occur during an acute admission. The study compares the two to measure how much of national C71 mortality is visible in inpatient records, how this has changed since 2000, how it varies by age and sex, and how it compares with nine common cancers.

## Measures

The sources are not linked at person level. For each year:

- D: national deaths with C71 as underlying cause (persons)
- H_p: in-hospital deaths (discharge reason 07) with C71 as principal diagnosis (episodes)
- H_s: in-hospital deaths with C71 as a secondary diagnosis
- H_ps: in-hospital deaths with C71 in both roles
- H_a = H_p + H_s − H_ps: in-hospital deaths with any C71 code, each counted once

The lower and upper capture measures are C_L = H_p / D and C_U = H_a / D. They describe the visibility of C71 mortality in inpatient records and are not estimates of the share of deaths occurring in hospital.

## Data

| File | Content | Source |
|---|---|---|
| `data/destatis/c71_cause_of_death.csv` | C71 underlying-cause deaths, 1998–2025 | GBE-Bund, table "Sterbefälle, Sterbeziffern (ab 1998)" |
| `data/destatis/c71_cause_of_death_subcodes.csv` | C71.0–C71.9 deaths, 1998–2024 | as above |
| `data/destatis/c71_cause_of_death_age_sex.csv` | C71 deaths by sex and five-year age group, 2019–2025 (empty cells: suppressed) | as above |
| `data/destatis/c71_hospital_diagnosis.csv` | Discharges, deaths and length of stay, principal diagnosis C71, 2000–2023 | GBE-Bund, table "Diagnosedaten der Krankenhäuser ab 2000" |
| `data/destatis/comparator_cause_of_death.csv` | Underlying-cause deaths for nine comparator sites, 2019–2025 | GENESIS-Online 23211-0001 |
| `data/eurostat/c70_c72_deaths.csv` | Deaths from C70–C72, Germany | Eurostat hlth_cd_aro |
| `data/inek/extraction_log.csv` | One row per executed InEK DatenBrowser query (144 queries) with count, sex share, length of stay and age-class percentages | InEK DatenBrowser, §21 KHEntgG data years 2019–2025 |

Destatis and GBE-Bund data are published under the Data licence Germany – attribution – version 2.0 (dl-de/by-2-0), Eurostat data under the Eurostat reuse policy. The InEK DatenBrowser has no programming interface; queries were entered in the web interface and every execution is logged. `queries/inek_query_grid.csv` lists the filter combination for each quantity. Run 1 of the log is the primary extraction; run 2 repeats the principal, secondary and both-role death counts for every year and adds the comparator deaths; run 3 adds the comparator palliative and hospice counts for 2025.

## Reproducing the results

Python 3.10 or later.

```
pip install -r requirements.txt
python run_all.py
```

This writes `results/results.json`, the tables in `results/tables/`, the acceptance checks in `results/checks.txt` and Figures 1–3 in `figures/`. The run is deterministic and takes a few seconds.

`scripts/fetch_genesis.py` downloads the comparator table from GENESIS-Online again (a free account token is needed) and reports any value that differs from the committed file.

## Methods in brief

- Long-run series: quasi-Poisson log-linear model of in-hospital deaths with log D as offset, fitted for 2004–2019 (G-DRG reimbursement mandatory from 2004) and extended to 2020–2023, with delta-method intervals for observed-to-expected ratios (`src/capture/models.py`).
- Age and sex: counts recovered from the two-decimal percentages of the DatenBrowser Info register and harmonised with five-year cause-of-death groups into six bands; national deaths below 50 years are the all-ages total minus the groups from 50 years, which absorbs suppressed cells.
- Comparators: same three-digit code in numerator and denominator.
- Checks (`src/capture/checks.py`): age percentages sum to 100, subset ordering of all counts, exact agreement of the two extractions, age-band totals, agreement of §21 and hospital-diagnosis death counts within 3%.

## Layout

```
data/        committed input counts
queries/     InEK query grid
src/capture/ configuration, data loading, models, analysis, checks, figures
scripts/     data re-download
results/     outputs of run_all.py
figures/     Figures 1–3 (PDF, PNG)
```

## Citation

See `CITATION.cff`. Archived at Zenodo: [10.5281/zenodo.25217666](https://doi.org/10.5281/zenodo.25217666) (all versions); version 1.0.0 is [10.5281/zenodo.25217667](https://doi.org/10.5281/zenodo.25217667).

## Licence

Code: MIT. Data files: see the source licences above.
