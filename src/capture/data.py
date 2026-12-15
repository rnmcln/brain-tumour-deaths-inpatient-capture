"""Load the committed input tables into tidy pandas objects."""

import numpy as np
import pandas as pd

from .config import AGE_BANDS, DATA, INEK_AGE_CLASSES


def inek_log() -> pd.DataFrame:
    """InEK DatenBrowser extraction log (one row per executed query)."""
    log = pd.read_csv(DATA / "inek" / "extraction_log.csv", dtype={"query_id": str})
    return log


def inek_counts(run: int = 1) -> pd.DataFrame:
    """Quantity-by-year table of section 21 counts from one extraction run."""
    log = inek_log()
    log = log[log["run"] == run]
    wide = log.pivot_table(index="data_year", columns="quantity", values="n", aggfunc="first")
    wide.index.name = "year"
    return wide


def inek_age_counts(quantity: str, run: int = 1) -> pd.DataFrame:
    """Counts by harmonised age band, recovered from the Info-register percentages.

    The register prints each class share to two decimals; with cohorts of a few
    hundred to a few thousand episodes, n * pct / 100 recovers an integer count to
    within 0.5, so rounding returns the exact count.
    """
    log = inek_log()
    rows = log[(log["run"] == run) & (log["quantity"] == quantity)]
    out = []
    for _, r in rows.iterrows():
        pct = [float(x) for x in str(r["age16"]).split("|")]
        if len(pct) != len(INEK_AGE_CLASSES):
            raise ValueError(f"{r['query_id']}: {len(pct)} age classes")
        cls = dict(zip(INEK_AGE_CLASSES, pct))
        for band, members in AGE_BANDS.items():
            share = sum(cls[m] for m in members)
            out.append({"year": int(r["data_year"]), "age_band": band,
                        "n": int(round(r["n"] * share / 100.0))})
    return pd.DataFrame(out)


def inek_sex_counts(quantity: str, run: int = 1) -> pd.DataFrame:
    log = inek_log()
    rows = log[(log["run"] == run) & (log["quantity"] == quantity)]
    out = []
    for _, r in rows.iterrows():
        male = int(round(r["n"] * r["male_pct"] / 100.0))
        out.append({"year": int(r["data_year"]), "sex": "male", "n": male})
        out.append({"year": int(r["data_year"]), "sex": "female", "n": int(r["n"]) - male})
    return pd.DataFrame(out)


def c71_deaths() -> pd.Series:
    d = pd.read_csv(DATA / "destatis" / "c71_cause_of_death.csv")
    return d.set_index("year")["deaths"]


def c71_deaths_age_sex() -> pd.DataFrame:
    """Five-year age groups as published (suppressed cells empty)."""
    return pd.read_csv(DATA / "destatis" / "c71_cause_of_death_age_sex.csv")


def c71_deaths_by_band() -> pd.DataFrame:
    """National C71 deaths by harmonised age band, year and sex.

    Bands from 50 years upwards are sums of published five-year groups, none of
    which is suppressed. The band below 50 years is the published all-ages total
    minus those sums, so that it absorbs the few suppressed or perturbed cells of
    the young age groups and every band set adds exactly to the published total.
    """
    a = c71_deaths_age_sex()
    tot = a[a.age_group == "all"].set_index(["year", "sex"])["deaths"]
    g = a[~a.age_group.isin(["all", "unknown"])].copy()
    g["age_band"] = g["age_group"].map(five_year_to_band)
    old = g[g.age_band != "<50"]
    if old["deaths"].isna().any():
        raise ValueError("suppressed cell at age 50 or over")
    b = old.groupby(["year", "sex", "age_band"])["deaths"].sum().unstack("age_band")
    b["<50"] = tot.reindex(b.index) - b.sum(axis=1)
    b = b.stack().rename("deaths").reset_index()
    b["deaths"] = b["deaths"].astype(int)
    return b


def c71_subcodes() -> pd.DataFrame:
    return pd.read_csv(DATA / "destatis" / "c71_cause_of_death_subcodes.csv")


def c71_hospital_diagnosis() -> pd.DataFrame:
    return pd.read_csv(DATA / "destatis" / "c71_hospital_diagnosis.csv").set_index("year")


def comparator_deaths() -> pd.DataFrame:
    return pd.read_csv(DATA / "destatis" / "comparator_cause_of_death.csv")


def c70_c72_deaths() -> pd.Series:
    d = pd.read_csv(DATA / "eurostat" / "c70_c72_deaths.csv")
    return d.set_index("year")["deaths"]


def five_year_to_band(age_group: str) -> str:
    """Map a cause-of-death age group label (e.g. '55-59', '85+', '<1') to a band."""
    lo = 0 if age_group.startswith("<") else int(age_group.rstrip("+").split("-")[0])
    if lo < 50:
        return "<50"
    if lo < 60:
        return "50-59"
    if lo < 65:
        return "60-64"
    if lo < 75:
        return "65-74"
    if lo < 80:
        return "75-79"
    return "80+"
