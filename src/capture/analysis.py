"""Compute every quantity reported in the manuscript and supplement."""

import json

import numpy as np
import pandas as pd

from . import data
from .config import (AGE_BAND_ORDER, COMPARATORS, EARLY, PANDEMIC_YEARS, REFERENCE,
                     RESULTS, STUDY_YEARS, TABLES)
from .models import annual_percent_change, poisson_offset_trend, predict_ratio


def annual_capture() -> pd.DataFrame:
    """Table 1: national C71 deaths and C71-coded in-hospital deaths, 2019-2025."""
    D = data.c71_deaths()
    k = data.inek_counts(run=1)
    log = data.inek_log()
    los = (log[(log.run == 1) & (log.quantity == "HP")]
           .set_index("data_year")[["los_mean", "los_sd"]])
    hd = data.c71_hospital_diagnosis()
    t = pd.DataFrame(index=pd.Index(STUDY_YEARS, name="year"))
    t["D"] = D.reindex(t.index)
    t["episodes_principal"] = k["ALL"]
    t["Hp"] = k["HP"]
    t["secondary_any"] = k["SDX"]
    t["overlap"] = k["OVL"]
    t["secondary_only"] = t["secondary_any"] - t["overlap"]
    t["Ha"] = t["Hp"] + t["secondary_only"]
    t["C_L"] = t["Hp"] / t["D"]
    t["C_U"] = t["Ha"] / t["D"]
    t["width"] = t["C_U"] - t["C_L"]
    t["not_represented_L"] = t["D"] - t["Hp"]
    t["not_represented_U"] = t["D"] - t["Ha"]
    t["case_fatality_principal"] = t["Hp"] / t["episodes_principal"]
    t["terminal_los_mean"] = los["los_mean"]
    t["terminal_los_sd"] = los["los_sd"]
    t["destatis_hospital_deaths"] = hd["deaths"].reindex(t.index)
    t["destatis_minus_inek"] = t["destatis_hospital_deaths"] - t["Hp"]
    t["destatis_pct_diff"] = 100 * t["destatis_minus_inek"] / t["Hp"]
    t["hospice"] = k["HOSP"]
    t["palliative_deaths"] = k["PAL"]
    t["palliative_share"] = t["palliative_deaths"] / t["Hp"]
    t["hospice_per_100_D"] = 100 * t["hospice"] / t["D"]
    return t


def replication() -> pd.DataFrame:
    """Second, independent extraction of the three C71 death counts."""
    r1, r2 = data.inek_counts(1), data.inek_counts(2)
    out = pd.DataFrame(index=pd.Index(STUDY_YEARS, name="year"))
    for q in ("HP", "SDX", "OVL"):
        out[f"{q}_run1"] = r1[q]
        out[f"{q}_run2"] = r2[q]
        out[f"{q}_agree"] = r1[q] == r2[q]
    return out


def long_run() -> tuple[pd.DataFrame, dict]:
    """Principal-diagnosis capture from Destatis sources alone, 2000 onwards."""
    D = data.c71_deaths()
    hd = data.c71_hospital_diagnosis()
    t = pd.DataFrame({"D": D, "hospital_deaths": hd["deaths"]}).dropna().astype(int)
    t = t.loc[t.index >= 2000]
    t["C_L_destatis"] = t["hospital_deaths"] / t["D"]
    ref = t.loc[REFERENCE[0]:REFERENCE[1]]
    x0 = REFERENCE[0]
    fit = poisson_offset_trend(ref["hospital_deaths"], ref["D"], ref.index - x0)
    apc, lo, hi = annual_percent_change(fit)
    t["expected_from_reference_trend"] = [predict_ratio(fit, y - x0) for y in t.index]
    t["observed_over_expected"] = t["C_L_destatis"] / t["expected_from_reference_trend"]

    def pooled(a, b):
        s = t.loc[a:b]
        return float(s["hospital_deaths"].sum() / s["D"].sum())

    def oe(years):
        s = t.loc[list(years)]
        O = s["hospital_deaths"].sum()
        X = np.column_stack([np.ones(len(s)), s.index - x0])
        E_i = s["D"].values * np.exp(X @ fit["beta"])
        E = E_i.sum()
        g = (E_i[:, None] * X).sum(axis=0) / E          # gradient of log E wrt beta
        var = fit["dispersion"] / O + g @ fit["cov"] @ g
        se = np.sqrt(var)
        return float(O / E), float(O / E * np.exp(-1.96 * se)), float(O / E * np.exp(1.96 * se))

    later = [y for y in t.index if y > PANDEMIC_YEARS[1]]
    summary = {
        "first_year": int(t.index.min()), "last_year": int(t.index.max()),
        "early_window": list(EARLY), "reference_window": list(REFERENCE),
        "pooled_early": pooled(*EARLY), "early_min": float(t.loc[EARLY[0]:EARLY[1], "C_L_destatis"].min()),
        "early_max": float(t.loc[EARLY[0]:EARLY[1], "C_L_destatis"].max()),
        "pooled_reference": pooled(*REFERENCE),
        "reference_min": float(ref["C_L_destatis"].min()), "reference_max": float(ref["C_L_destatis"].max()),
        "reference_min_year": int(ref["C_L_destatis"].idxmin()),
        "apc_reference": apc, "apc_lo": lo, "apc_hi": hi, "dispersion": fit["dispersion"],
        "pooled_pandemic": pooled(*PANDEMIC_YEARS),
        "oe_pandemic": oe(PANDEMIC_YEARS),
        "pooled_post": pooled(later[0], later[-1]) if later else None,
        "oe_post": oe(later) if later else None,
        "post_years": [int(later[0]), int(later[-1])] if later else None,
    }
    return t, summary


def age_sex_capture() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Capture by harmonised age band and by sex, pooled over the study years."""
    cod = data.c71_deaths_by_band()
    cod = cod[cod["year"].isin(STUDY_YEARS)].copy()

    hp = data.inek_age_counts("HP")
    sdx = data.inek_age_counts("SDX")
    ovl = data.inek_age_counts("OVL")
    a = (hp.rename(columns={"n": "Hp"})
         .merge(sdx.rename(columns={"n": "SDX"}), on=["year", "age_band"])
         .merge(ovl.rename(columns={"n": "OVL"}), on=["year", "age_band"]))
    a["Ha"] = a["Hp"] + a["SDX"] - a["OVL"]
    d_age = (cod[cod["sex"] == "total"].groupby(["year", "age_band"])["deaths"].sum()
             .rename("D").reset_index())
    a = a.merge(d_age, on=["year", "age_band"], how="left")
    age = a.groupby("age_band")[["D", "Hp", "Ha"]].sum().reindex(AGE_BAND_ORDER)
    age["C_L"] = age["Hp"] / age["D"]
    age["C_U"] = age["Ha"] / age["D"]
    age["share_of_D"] = age["D"] / age["D"].sum()
    age["share_of_Hp"] = age["Hp"] / age["Hp"].sum()
    age_year = a.copy()
    age_year["C_L"] = age_year["Hp"] / age_year["D"]
    age_year["C_U"] = age_year["Ha"] / age_year["D"]

    s = []
    for q in ("HP", "SDX", "OVL"):
        x = data.inek_sex_counts(q)
        x["quantity"] = q
        s.append(x)
    s = pd.concat(s).pivot_table(index=["year", "sex"], columns="quantity", values="n").reset_index()
    s["Ha"] = s["HP"] + s["SDX"] - s["OVL"]
    d_sex = (cod[cod["sex"] != "total"].groupby(["year", "sex"])["deaths"].sum()
             .rename("D").reset_index())
    s = s.merge(d_sex, on=["year", "sex"], how="left")
    sex = s.groupby("sex")[["D", "HP", "Ha"]].sum().rename(columns={"HP": "Hp"})
    sex["C_L"] = sex["Hp"] / sex["D"]
    sex["C_U"] = sex["Ha"] / sex["D"]

    # age by sex is not available from the Info register (sex and age are printed as
    # separate marginals), so age-specific capture is reported for both sexes combined.
    return age, sex, age_year


def comparators() -> pd.DataFrame:
    """Principal-diagnosis capture for C71 and nine comparator sites, by year."""
    log = data.inek_log()
    cod = data.comparator_deaths()
    D = data.c71_deaths()
    rows = []
    for y in STUDY_YEARS:
        hp_c71 = log[(log.run == 1) & (log.quantity == "HP") & (log.data_year == y)]["n"].iloc[0]
        rows.append({"site": "C71", "label": "Brain", "year": y, "H": int(hp_c71), "D": int(D[y])})
        for code, (label, _) in COMPARATORS.items():
            h = log[(log.quantity == f"COMP_{code}") & (log.data_year == y)]["n"]
            d = cod[(cod.icd == code) & (cod.year == y)]["deaths"]
            if len(h) and len(d):
                rows.append({"site": code, "label": label, "year": y,
                             "H": int(h.iloc[0]), "D": int(d.iloc[0])})
    c = pd.DataFrame(rows)
    c["C_L"] = c["H"] / c["D"]
    c["rank_low_to_high"] = c.groupby("year")["C_L"].rank(method="min")
    return c


def comparator_palliative(year: int) -> pd.DataFrame:
    log = data.inek_log()
    cod = data.comparator_deaths()
    D = data.c71_deaths()
    rows = []
    for code, label in [("C71", "Brain")] + [(k, v[0]) for k, v in COMPARATORS.items()]:
        def g(q):
            return log[(log.quantity == q) & (log.data_year == year) & (log.run != 2)]["n"]
        if code == "C71":
            h, pal, hosp, d = g("HP"), g("PAL"), g("HOSP"), D[year]
        else:
            h = log[(log.quantity == f"COMP_{code}") & (log.data_year == year)]["n"]
            pal, hosp = g(f"COMP_PAL_{code}"), g(f"COMP_HOSP_{code}")
            d = cod[(cod.icd == code) & (cod.year == year)]["deaths"].iloc[0]
        if not (len(h) and len(pal) and len(hosp)):
            continue
        rows.append({"site": code, "label": label, "H": int(h.iloc[0]), "pal": int(pal.iloc[0]),
                     "hospice": int(hosp.iloc[0]), "D": int(d)})
    p = pd.DataFrame(rows)
    p["pal_share"] = p["pal"] / p["H"]
    p["hospice_per_100_D"] = 100 * p["hospice"] / p["D"]
    p["hospice_per_100_H"] = 100 * p["hospice"] / p["H"]
    return p


def sensitivity() -> pd.DataFrame:
    """C_L with the C70-C72 group as denominator, where both series are available."""
    t = annual_capture()
    e = data.c70_c72_deaths()
    s = pd.DataFrame({"D_C71": t["D"], "D_C70_C72": e.reindex(t.index), "Hp": t["Hp"]}).dropna()
    s["C71_share_of_group"] = s["D_C71"] / s["D_C70_C72"]
    s["C_L_C71"] = s["Hp"] / s["D_C71"]
    s["C_L_C70_C72"] = s["Hp"] / s["D_C70_C72"]
    return s


def unspecified_share() -> pd.DataFrame:
    """Share of C71 underlying-cause deaths certified as C71.9 (site unspecified)."""
    sc = data.c71_subcodes().pivot(index="year", columns="icd", values="deaths")
    out = pd.DataFrame({"C71": sc["C71"], "C71.9": sc["C71.9"]})
    out["share_C71_9"] = out["C71.9"] / out["C71"]
    return out


def table2() -> pd.DataFrame:
    """Table 2: capture by cancer site (pooled and last year) with palliative and hospice codes."""
    comp = comparators()
    last = max(STUDY_YEARS)
    pooled = comp.groupby(["site", "label"])[["H", "D"]].sum()
    pooled["C_L_pooled"] = pooled["H"] / pooled["D"]
    pooled = pooled.reset_index().rename(columns={"H": "H_pooled", "D": "D_pooled"})
    lastyr = comp[comp.year == last][["site", "H", "D", "C_L"]].rename(
        columns={"H": "H_last", "D": "D_last", "C_L": "C_L_last"})
    pal = comparator_palliative(last)[["site", "pal_share", "hospice", "hospice_per_100_H",
                                       "hospice_per_100_D"]]
    t2 = pooled.merge(lastyr, on="site").merge(pal, on="site")
    return t2.sort_values("C_L_pooled", ascending=False).reset_index(drop=True)


def run() -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    out = {}
    t = annual_capture()
    t.to_csv(TABLES / "table1_annual_capture.csv", float_format="%.6g")
    rep = replication()
    rep.to_csv(TABLES / "replication_two_extractions.csv")
    lr, lr_sum = long_run()
    lr.to_csv(TABLES / "long_run_destatis.csv", float_format="%.6g")
    age, sex, age_year = age_sex_capture()
    age.to_csv(TABLES / "capture_by_age.csv", float_format="%.6g")
    sex.to_csv(TABLES / "capture_by_sex.csv", float_format="%.6g")
    age_year.to_csv(TABLES / "capture_by_age_year.csv", index=False, float_format="%.6g")
    comp = comparators()
    comp.to_csv(TABLES / "comparators_by_year.csv", index=False, float_format="%.6g")
    last = max(STUDY_YEARS)
    pal = comparator_palliative(last)
    pal.to_csv(TABLES / f"comparators_palliative_hospice_{last}.csv", index=False, float_format="%.6g")
    us = unspecified_share()
    us.to_csv(TABLES / "c71_unspecified_share.csv", float_format="%.6g")
    t2 = table2()
    t2.to_csv(TABLES / "table2_comparators.csv", index=False, float_format="%.6g")
    sens = sensitivity()
    sens.to_csv(TABLES / "sensitivity_c70_c72.csv", float_format="%.6g")

    pooled = t[["D", "Hp", "Ha", "hospice", "palliative_deaths"]].sum()
    comp_pooled = comp.groupby(["site", "label"])[["H", "D"]].sum()
    comp_pooled["C_L"] = comp_pooled["H"] / comp_pooled["D"]
    comp_pooled = comp_pooled.sort_values("C_L")
    comp_pooled.reset_index().to_csv(TABLES / "comparators_pooled.csv", index=False, float_format="%.6g")

    out["annual"] = t.reset_index().to_dict(orient="records")
    out["pooled_study_period"] = {
        "D": int(pooled["D"]), "Hp": int(pooled["Hp"]), "Ha": int(pooled["Ha"]),
        "C_L": float(pooled["Hp"] / pooled["D"]), "C_U": float(pooled["Ha"] / pooled["D"]),
        "palliative_share": float(pooled["palliative_deaths"] / pooled["Hp"]),
        "hospice_per_100_D": float(100 * pooled["hospice"] / pooled["D"]),
        "hospice_total": int(pooled["hospice"]),
    }
    out["replication_all_agree"] = bool(rep.filter(like="_agree").all().all())
    out["long_run"] = lr_sum
    out["age"] = age.reset_index().to_dict(orient="records")
    out["sex"] = sex.reset_index().to_dict(orient="records")
    out["comparators_pooled"] = comp_pooled.reset_index().to_dict(orient="records")
    out["comparators_last_year"] = comp[comp.year == last].sort_values("C_L").to_dict(orient="records")
    out["palliative_last_year"] = pal.to_dict(orient="records")
    out["unspecified_share"] = {
        "years": [int(us.index.min()), int(us.index.max())],
        "study_min": float(us.loc[us.index >= min(STUDY_YEARS), "share_C71_9"].min()),
        "study_max": float(us.loc[us.index >= min(STUDY_YEARS), "share_C71_9"].max())}
    out["table2"] = t2.to_dict(orient="records")
    out["sensitivity"] = sens.reset_index().to_dict(orient="records")
    # Random variation of an annual ratio, treating H_p as Poisson with D fixed.
    hw = 1.96 * np.sqrt(t["Hp"]) / t["D"]
    out["poisson_halfwidth_C_L"] = {"min": float(hw.min()), "max": float(hw.max()),
                                    "relative_min": float((hw / t["C_L"]).min()),
                                    "relative_max": float((hw / t["C_L"]).max())}
    d = sens["C_L_C71"] - sens["C_L_C70_C72"]
    out["sensitivity_summary"] = {"diff_min": float(d.min()), "diff_max": float(d.max()),
                                  "share_min": float(sens["C71_share_of_group"].min()),
                                  "share_max": float(sens["C71_share_of_group"].max())}
    RESULTS.mkdir(exist_ok=True)
    def tidy(o):
        # round floats to 10 significant digits so that the file is identical across platforms
        if isinstance(o, dict):
            return {k: tidy(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [tidy(v) for v in o]
        if hasattr(o, "item"):
            o = o.item()
        if isinstance(o, float):
            return None if o != o else float(f"{o:.10g}")
        return o

    with open(RESULTS / "results.json", "w") as f:
        json.dump(tidy(out), f, indent=1)
    return out
