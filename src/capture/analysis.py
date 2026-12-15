"""Compute every quantity reported in the manuscript and supplement.

Terminology. D is the number of deaths certified with C71 as the underlying cause.
H_p is the number of fatal inpatient discharge episodes with C71 as principal diagnosis,
H_s the number with C71 as a secondary diagnosis, H_ps the number with C71 in both roles,
and H_a = H_p + H_s - H_ps the number with C71 in any diagnosis position. The
principal-diagnosis ratio is 100 * H_p / D and the any-diagnosis ratio 100 * H_a / D,
both expressed as fatal episodes per 100 certified deaths. The two sources are not
linked, so the ratios compare separately enumerated counts; they are not proportions of
decedents.
"""

import json

import numpy as np
import pandas as pd

from . import data
from .config import (AGE_BAND_ORDER, COMPARATORS, INEK_AGE_CLASSES, EARLY, PANDEMIC_YEARS, REFERENCE,
                     REFERENCE_SENSITIVITY, RESULTS, STUDY_YEARS, TABLES, ANY_DX_SITES)
from .models import annual_percent_change, poisson_offset_trend, predict_ratio


def _q(log, quantity, year, run=None):
    s = log[(log.quantity == quantity) & (log.data_year == year)]
    if run is not None:
        s = s[s.run == run]
    if s.empty:
        return np.nan
    return int(s["n"].iloc[-1])


def annual() -> pd.DataFrame:
    """Table 1 and Table S3: certified deaths and C71-coded fatal episodes, 2019-2025."""
    D = data.c71_deaths()
    k = data.inek_counts(run=1)
    log = data.inek_log()
    los = (log[(log.run == 1) & (log.quantity == "HP")].set_index("data_year")[["los_mean", "los_sd"]])
    hd = data.c71_hospital_diagnosis()
    t = pd.DataFrame(index=pd.Index(STUDY_YEARS, name="year"))
    t["D"] = D.reindex(t.index)
    t["Hp"] = k["HP"]
    t["Hs"] = k["SDX"]
    t["Hps"] = k["OVL"]
    t["Hs_only"] = t["Hs"] - t["Hps"]
    t["Ha"] = t["Hp"] + t["Hs_only"]
    t["ratio_p"] = 100 * t["Hp"] / t["D"]
    t["ratio_a"] = 100 * t["Ha"] / t["D"]
    t["ratio_difference"] = t["ratio_a"] - t["ratio_p"]
    t["Hps_share_of_Hs"] = t["Hps"] / t["Hs"]
    t["destatis_Hp"] = hd["deaths"].reindex(t.index)
    t["destatis_ratio_p"] = 100 * t["destatis_Hp"] / t["D"]
    t["destatis_pct_diff_vs_inek"] = 100 * (t["destatis_Hp"] - t["Hp"]) / t["Hp"]
    # episode denominators and dispositions (fully inpatient = main or visiting-physician department)
    y = t.index
    t["episodes_all_types"] = k["ALL"]
    t["episodes_full"] = [_q(log, "ALLFULL", v) for v in y]
    t["episodes_partial"] = [_q(log, "ALLTS", v) for v in y]
    t["Hp_full"] = [_q(log, "HPFULL", v) for v in y]
    t["destatis_discharges"] = hd["discharges"].reindex(t.index)
    t["case_fatality_full"] = t["Hp_full"] / t["episodes_full"]
    t["terminal_los_mean"] = los["los_mean"]
    t["terminal_los_sd"] = los["los_sd"]
    t["hospice"] = [_q(log, "HOSPFULL", v) for v in y]
    t["live_discharges_full"] = t["episodes_full"] - t["Hp_full"]
    t["hospice_per_100_episodes"] = 100 * t["hospice"] / t["episodes_full"]
    t["hospice_per_100_live"] = 100 * t["hospice"] / t["live_discharges_full"]
    for c in ("PAL982", "PAL98E", "PAL98H", "PALU"):
        t[c] = [_q(log, c, v) for v in y]
        t[c + "_per_100_Hp"] = 100 * t[c] / t["Hp"]
    t["PAL_982_or_98e_july_definition"] = k["PAL"]
    return t


def replication() -> pd.DataFrame:
    """Repeated extractions of the three C71 fatal-episode counts."""
    r1, r2 = data.inek_counts(1), data.inek_counts(2)
    log = data.inek_log()
    out = pd.DataFrame(index=pd.Index(STUDY_YEARS, name="year"))
    for q in ("HP", "SDX", "OVL"):
        out[f"{q}_run1"] = r1[q]
        out[f"{q}_run2"] = r2[q]
        out[f"{q}_agree"] = r1[q] == r2[q]
    out["OVL_run4"] = [_q(log, "OVL", y, run=4) for y in out.index]
    out["HP_full_run4"] = [_q(log, "HPFULL", y, run=4) for y in out.index]
    out["OVL_run4_agree"] = out["OVL_run4"] == out["OVL_run1"]
    out["HP_full_equals_HP"] = out["HP_full_run4"] == out["HP_run1"]
    j = data.july_log()
    out["OVL_july"] = j.reindex(out.index)["OVL"]
    out["HP_july"] = j.reindex(out.index)["HP"]
    out["SDX_july"] = j.reindex(out.index)["SDX"]
    return out


def long_run() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Principal-diagnosis ratio from the hospital-diagnosis statistics, 2000-2025."""
    D = data.c71_deaths()
    hd = data.c71_hospital_diagnosis()
    t = pd.DataFrame({"D": D, "hospital_deaths": hd["deaths"]}).dropna().astype(int)
    t = t.loc[t.index >= 2000]
    t["ratio_p"] = 100 * t["hospital_deaths"] / t["D"]

    def fit_window(a, b):
        ref = t.loc[a:b]
        fit = poisson_offset_trend(ref["hospital_deaths"], ref["D"], ref.index - a)
        return fit

    def oe(fit, x0, years):
        s = t.loc[list(years)]
        O = s["hospital_deaths"].sum()
        X = np.column_stack([np.ones(len(s)), s.index - x0])
        E_i = s["D"].values * np.exp(X @ fit["beta"])
        E = E_i.sum()
        g = (E_i[:, None] * X).sum(axis=0) / E
        var = fit["dispersion"] / O + g @ fit["cov"] @ g
        se = np.sqrt(var)
        return float(O / E), float(O / E * np.exp(-1.96 * se)), float(O / E * np.exp(1.96 * se))

    x0 = REFERENCE[0]
    fit = fit_window(*REFERENCE)
    apc, lo, hi = annual_percent_change(fit)
    t["expected_from_reference_trend"] = [100 * predict_ratio(fit, y - x0) if y >= x0 else np.nan
                                          for y in t.index]
    t["observed_over_expected"] = t["ratio_p"] / t["expected_from_reference_trend"]
    t["trend_part"] = ["fitted" if REFERENCE[0] <= y <= REFERENCE[1] else
                       ("extrapolated" if y > REFERENCE[1] else "") for y in t.index]

    def pooled(a, b):
        s = t.loc[a:b]
        return float(100 * s["hospital_deaths"].sum() / s["D"].sum())

    post_windows = [(2022, 2023), (2024, 2025)]
    summary = {
        "first_year": int(t.index.min()), "last_year": int(t.index.max()),
        "early_window": list(EARLY), "reference_window": list(REFERENCE),
        "pooled_early": pooled(*EARLY),
        "early_min": float(t.loc[EARLY[0]:EARLY[1], "ratio_p"].min()),
        "early_max": float(t.loc[EARLY[0]:EARLY[1], "ratio_p"].max()),
        "ratio_2004": float(t.loc[2004, "ratio_p"]),
        "pooled_reference": pooled(*REFERENCE),
        "reference_min": float(t.loc[REFERENCE[0]:REFERENCE[1], "ratio_p"].min()),
        "reference_max": float(t.loc[REFERENCE[0]:REFERENCE[1], "ratio_p"].max()),
        "apc_reference": apc, "apc_lo": lo, "apc_hi": hi, "dispersion": fit["dispersion"],
        "pooled_pandemic": pooled(*PANDEMIC_YEARS),
        "oe_pandemic": oe(fit, x0, range(PANDEMIC_YEARS[0], PANDEMIC_YEARS[1] + 1)),
        "oe_post": {f"{a}-{b}": oe(fit, x0, range(a, b + 1)) for a, b in post_windows},
        "pooled_post": {f"{a}-{b}": pooled(a, b) for a, b in post_windows},
        "deaths_change_2000_2002_to_2004": {
            "hospital_deaths_2000_2002_mean": float(t.loc[2000:2002, "hospital_deaths"].mean()),
            "hospital_deaths_2004": int(t.loc[2004, "hospital_deaths"]),
            "D_2000_2002_mean": float(t.loc[2000:2002, "D"].mean()), "D_2004": int(t.loc[2004, "D"])},
    }
    sens = []
    for a, b in [REFERENCE] + REFERENCE_SENSITIVITY:
        f = fit_window(a, b)
        ap, al, ah = annual_percent_change(f)
        o = oe(f, a, range(PANDEMIC_YEARS[0], PANDEMIC_YEARS[1] + 1))
        sens.append({"window": f"{a}-{b}", "apc": ap, "apc_lo": al, "apc_hi": ah,
                     "dispersion": f["dispersion"], "oe_2020_2021": o[0], "oe_lo": o[1], "oe_hi": o[2]})
    sens = pd.DataFrame(sens)
    summary["window_sensitivity"] = sens.to_dict(orient="records")
    return t, summary, sens


def gbe_genesis_agreement() -> pd.DataFrame:
    """The July 2026 GBE-Bund series against the December 2026 GENESIS cube."""
    g = data.c71_hospital_diagnosis_gbe()[["discharges", "deaths"]]
    c = data.c71_hospital_diagnosis()
    m = g.join(c, lsuffix="_gbe", rsuffix="_genesis", how="inner")
    m["deaths_equal"] = m["deaths_gbe"] == m["deaths_genesis"]
    m["discharges_equal"] = m["discharges_gbe"] == m["discharges_genesis"]
    return m


def age_sex() -> dict:
    """Ratios by harmonised age band and by sex, pooled over the study years."""
    cod = data.c71_deaths_by_band()
    cod = cod[cod["year"].isin(STUDY_YEARS)].copy()

    hp = data.inek_age_counts("HP")
    sdx = data.inek_age_counts("SDX")
    ovl = data.inek_age_counts("OVL")
    a = (hp.rename(columns={"n": "Hp"})
         .merge(sdx.rename(columns={"n": "Hs"}), on=["year", "age_band"])
         .merge(ovl.rename(columns={"n": "Hps"}), on=["year", "age_band"]))
    a["Ha"] = a["Hp"] + a["Hs"] - a["Hps"]
    d_age = (cod[cod["sex"] == "total"].groupby(["year", "age_band"])["deaths"].sum()
             .rename("D").reset_index())
    a = a.merge(d_age, on=["year", "age_band"], how="left")
    # hospital-diagnosis statistics, principal diagnosis, by the same bands
    hs = data.c71_hospital_sex_age()
    hs = hs[hs.year.isin(STUDY_YEARS)].copy()
    hs["age_band"] = hs["age_group"].map(data.five_year_to_band)
    hb = hs.groupby(["year", "age_band"])["deaths"].sum().rename("Hp_destatis").reset_index()
    a = a.merge(hb, on=["year", "age_band"], how="left")

    age = a.groupby("age_band")[["D", "Hp", "Ha", "Hp_destatis"]].sum().reindex(AGE_BAND_ORDER)
    age["ratio_p"] = 100 * age["Hp"] / age["D"]
    age["ratio_a"] = 100 * age["Ha"] / age["D"]
    age["ratio_p_destatis"] = 100 * age["Hp_destatis"] / age["D"]
    age["share_of_D"] = age["D"] / age["D"].sum()
    age["share_of_Hp"] = age["Hp"] / age["Hp"].sum()
    age_year = a.copy()
    age_year["ratio_p"] = 100 * age_year["Hp"] / age_year["D"]
    age_year["ratio_a"] = 100 * age_year["Ha"] / age_year["D"]

    # adults aged 20-49 years: hospital-diagnosis statistics and cause-of-death groups align at 20
    raw = data.c71_deaths_age_sex()
    raw = raw[(raw.sex == "total") & raw.year.isin(STUDY_YEARS)]
    lo_age = raw["age_group"].map(lambda g: 0 if g.startswith("<") else
                                  (int(g.rstrip("+").split("-")[0]) if g[0].isdigit() else -1))
    d2049 = raw[(lo_age >= 20) & (lo_age < 50)]["deaths"].sum()
    hlo = hs["age_group"].map(lambda g: 0 if g.startswith("<") else int(g.rstrip("+").split("-")[0]))
    h2049 = hs[(hlo >= 20) & (hlo < 50)]["deaths"].sum()
    d_u50 = age.loc["<50", "D"]
    h_u50 = age.loc["<50", "Hp_destatis"]
    adult = {"D_20_49": int(d2049), "Hp_destatis_20_49": int(h2049),
             "ratio_p_destatis_20_49": float(100 * h2049 / d2049),
             "D_under20": int(d_u50 - d2049), "Hp_destatis_under20": int(h_u50 - h2049),
             "ratio_p_destatis_under20": float(100 * (h_u50 - h2049) / (d_u50 - d2049)),
             "ratio_p_destatis_under50": float(100 * h_u50 / d_u50)}

    # sex: section 21 crude ratios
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
    sex["ratio_p"] = 100 * sex["Hp"] / sex["D"]
    sex["ratio_a"] = 100 * sex["Ha"] / sex["D"]

    # sex: hospital-diagnosis statistics, crude and directly age-standardised
    hsx = hs.groupby(["sex", "age_band"])["deaths"].sum().rename("H")
    dsx = cod[cod.sex != "total"].groupby(["sex", "age_band"])["deaths"].sum().rename("D")
    m = pd.concat([hsx, dsx], axis=1).reset_index()
    w = cod[cod.sex == "total"].groupby("age_band")["deaths"].sum()
    w = w / w.sum()
    m["r"] = m["H"] / m["D"]
    m["w"] = m["age_band"].map(w)
    std = {}
    for sx, g in m.groupby("sex"):
        std[sx] = {"H": int(g["H"].sum()), "D": int(g["D"].sum()),
                   "crude": float(100 * g["H"].sum() / g["D"].sum()),
                   "standardised": float(100 * (g["r"] * g["w"]).sum())}
    by_band = m.pivot(index="age_band", columns="sex", values="r").reindex(AGE_BAND_ORDER) * 100
    return {"age": age, "age_year": age_year, "sex": sex, "adult": adult,
            "sex_destatis": std, "sex_destatis_by_band": by_band}


def comparators() -> pd.DataFrame:
    """Principal-diagnosis ratios for C71 and nine comparator sites, by year, two hospital sources."""
    log = data.inek_log()
    cod = data.comparator_deaths()
    D = data.c71_deaths()
    hd = data.hospital_diagnosis()
    rows = []
    for y in STUDY_YEARS:
        rows.append({"site": "C71", "label": "Brain", "year": y, "H": _q(log, "HP", y, run=1),
                     "D": int(D[y])})
        for code, (label, _, _) in COMPARATORS.items():
            d = cod[(cod.icd == code) & (cod.year == y)]["deaths"]
            rows.append({"site": code, "label": label, "year": y, "H": _q(log, f"COMP_{code}", y),
                         "D": int(d.iloc[0])})
    c = pd.DataFrame(rows)
    c["H_destatis"] = [hd[(hd.icd == s) & (hd.year == y)]["deaths"].iloc[0] for s, y in zip(c.site, c.year)]
    c["ratio_p"] = 100 * c["H"] / c["D"]
    c["ratio_p_destatis"] = 100 * c["H_destatis"] / c["D"]
    c["rank_low_to_high"] = c.groupby("year")["ratio_p"].rank(method="min")
    # any-diagnosis ratios for selected sites
    c["Hs"] = [_q(log, f"COMP_SDX_{s}", y) if s in ANY_DX_SITES else np.nan for s, y in zip(c.site, c.year)]
    c["Hps"] = [_q(log, f"COMP_OVL_{s}", y) if s in ANY_DX_SITES else np.nan for s, y in zip(c.site, c.year)]
    c71 = c.site == "C71"
    c.loc[c71, "Hs"] = [_q(log, "SDX", y, run=1) for y in c.loc[c71, "year"]]
    c.loc[c71, "Hps"] = [_q(log, "OVL", y, run=1) for y in c.loc[c71, "year"]]
    c["Ha"] = c["H"] + c["Hs"] - c["Hps"]
    c["ratio_a"] = 100 * c["Ha"] / c["D"]
    return c


def comparator_dispositions(year: int) -> pd.DataFrame:
    """Palliative codes among fatal episodes and hospice discharges among fully inpatient episodes."""
    log = data.inek_log()
    cod = data.comparator_deaths()
    D = data.c71_deaths()
    rows = []
    for code, label in [("C71", "Brain")] + [(k, v[0]) for k, v in COMPARATORS.items()]:
        if code == "C71":
            g = lambda q: _q(log, q, year, run=4)
            h, d = _q(log, "HP", year, run=1), int(D[year])
        else:
            g = lambda q, c=code: _q(log, f"COMP_{q}_{c}", year)
            h = _q(log, f"COMP_{code}", year)
            d = int(cod[(cod.icd == code) & (cod.year == year)]["deaths"].iloc[0])
        rows.append({"site": code, "label": label, "D": d, "H": h,
                     "episodes_full": g("ALLFULL"), "hospice": g("HOSPFULL"),
                     "PAL982": g("PAL982"), "PAL98E": g("PAL98E"), "PAL98H": g("PAL98H"), "PALU": g("PALU")})
    p = pd.DataFrame(rows)
    hd = data.hospital_diagnosis()
    hd = hd[hd.year == year].set_index("icd")
    p["destatis_discharges"] = p["site"].map(hd["discharges"])
    # Percentage by which the DRG-data episode count falls below (+) or exceeds (-) the
    # hospital-diagnosis discharge count, relative to the hospital-diagnosis count.
    p["episodes_pct_below_destatis"] = 100 * (p["destatis_discharges"] - p["episodes_full"]) / p["destatis_discharges"]
    p["live_full"] = p["episodes_full"] - p["H"]
    p["hospice_per_100_episodes"] = 100 * p["hospice"] / p["episodes_full"]
    p["hospice_per_100_live"] = 100 * p["hospice"] / p["live_full"]
    for c in ("PAL982", "PAL98E", "PAL98H", "PALU"):
        p[c + "_per_100_H"] = 100 * p[c] / p["H"]
    return p


def bladder_check(disp: pd.DataFrame) -> dict:
    """Where the C67 episode deficit of the annual 2025 data set lies (Table S of Online Resource 1)."""
    b = data.bladder_episode_check()["n"]
    hd = data.hospital_diagnosis()
    hd = hd[hd.icd == "C67"].set_index("year")["discharges"]
    deficit = int(b["R8-2025W-C67_ALL"] - b["R8-2025-C67_ALL"])
    l20 = int((b["R8-2025W-C67_L20B"] + b["R8-2025W-C67_L20C"]) - (b["R8-2025-C67_L20B"] + b["R8-2025-C67_L20C"]))
    hosp = float(disp.set_index("site").loc["C67", "hospice"])
    return {
        "annual_2023": int(b["R8-2023-C67_ALL"]), "annual_2024": int(b["R8-2024-C67_ALL"]),
        "annual_2025": int(b["R8-2025-C67_ALL"]), "annual_full_2025": int(b["R8-2025-C67_ALLFULL"]),
        "within_2024": int(b["R8-2024W-C67_ALL"]), "within_2025": int(b["R8-2025W-C67_ALL"]),
        "hyb_within_2025": int(b["R8-2025H-C67_ALL"]),
        "destatis_2023": int(hd[2023]), "destatis_2024": int(hd[2024]), "destatis_2025": int(hd[2025]),
        "pct_annual_2023_vs_destatis": float(100 * (b["R8-2023-C67_ALL"] - hd[2023]) / hd[2023]),
        "pct_within_2024_vs_destatis": float(100 * (b["R8-2024W-C67_ALL"] - hd[2024]) / hd[2024]),
        "pct_within_2025_vs_destatis": float(100 * (b["R8-2025W-C67_ALL"] - hd[2025]) / hd[2025]),
        "pct_within_plus_hyb_2025_vs_destatis": float(100 * (b["R8-2025W-C67_ALL"] + b["R8-2025H-C67_ALL"] - hd[2025]) / hd[2025]),
        "deficit_2025": deficit, "deficit_2025_L20BC": l20, "share_L20BC": float(l20 / deficit),
        "hospice_per_100_annual_full": float(100 * hosp / b["R8-2025-C67_ALLFULL"]),
        "hospice_per_100_within_year": float(100 * hosp / b["R8-2025W-C67_ALL"]),
    }


def sensitivity_c70_c72() -> pd.DataFrame:
    """Aligned definition: C70-C72 in both numerator (hospital-diagnosis statistics, principal
    diagnosis) and denominator (Eurostat underlying cause), against C71 alone from the same sources."""
    e = data.c70_c72_deaths()
    hd = data.hospital_diagnosis()
    h = hd[hd.icd.isin(["C70", "C71", "C72"])].pivot(index="year", columns="icd", values="deaths")
    D = data.c71_deaths()
    s = pd.DataFrame({"D_C70_C72": e, "H_C70_C72": h.sum(axis=1), "D_C71": D, "H_C71": h["C71"]}).dropna()
    s = s.astype(int)
    s["ratio_C70_C72"] = 100 * s["H_C70_C72"] / s["D_C70_C72"]
    s["ratio_C71"] = 100 * s["H_C71"] / s["D_C71"]
    s["difference"] = s["ratio_C70_C72"] - s["ratio_C71"]
    s["C71_share_of_D_group"] = s["D_C71"] / s["D_C70_C72"]
    return s


def unspecified_share() -> pd.DataFrame:
    sc = data.c71_subcodes().pivot(index="year", columns="icd", values="deaths")
    out = pd.DataFrame({"C71": sc["C71"], "C71.9": sc["C71.9"]})
    out["share_C71_9"] = out["C71.9"] / out["C71"]
    return out


def table2(comp, disp) -> pd.DataFrame:
    pooled = comp.groupby(["site", "label"])[["H", "D", "H_destatis"]].sum()
    pooled["ratio_p_pooled"] = 100 * pooled["H"] / pooled["D"]
    pooled["ratio_p_destatis_pooled"] = 100 * pooled["H_destatis"] / pooled["D"]
    pooled = pooled.reset_index().rename(columns={"H": "H_pooled", "D": "D_pooled",
                                                  "H_destatis": "H_destatis_pooled"})
    t2 = pooled.merge(disp.drop(columns=["label"]), on="site")
    t2["scope"] = t2["site"].map(lambda s: "Brain" if s == "C71" else COMPARATORS[s][2])
    return t2.sort_values("ratio_p_pooled").reset_index(drop=True)


def overlap_2019_2022() -> dict:
    """Fatal C71 episodes in any diagnosis position, 2019-2022, split at 18 years.

    For comparison with an earlier analysis of the same data years restricted to patients aged
    18 years or over (Fink et al. 2024). The under-18 count uses the seven InEK age classes
    below 18 years, reconstructed from the Info-register percentages of the HP, SDX and OVL
    queries (Ha = HP + SDX - OVL within each class).
    """
    under18 = INEK_AGE_CLASSES[:INEK_AGE_CLASSES.index("18-29")]
    log = data.inek_log()
    rows = []
    for y in range(2019, 2023):
        r = {"year": y}
        for q in ("HP", "SDX", "OVL"):
            rec = log[(log["run"] == 1) & (log["quantity"] == q) & (log["data_year"] == y)].iloc[0]
            cls = data.inek_class_counts(rec)
            r[q] = int(rec["n"])
            r[q + "_under18"] = int(sum(cls[c] for c in under18))
        r["Ha"] = r["HP"] + r["SDX"] - r["OVL"]
        r["Ha_under18"] = r["HP_under18"] + r["SDX_under18"] - r["OVL_under18"]
        r["Ha_18plus"] = r["Ha"] - r["Ha_under18"]
        rows.append(r)
    df = pd.DataFrame(rows)
    return {"by_year": df.to_dict(orient="records"), "Ha": int(df.Ha.sum()),
            "Ha_under18": int(df.Ha_under18.sum()), "Ha_18plus": int(df.Ha_18plus.sum())}


def run() -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    for f in TABLES.glob("*.csv"):
        f.unlink()
    out = {}
    last = max(STUDY_YEARS)
    t = annual()
    t.to_csv(TABLES / "table1_annual.csv", float_format="%.6g")
    rep = replication()
    rep.to_csv(TABLES / "replication.csv")
    lr, lr_sum, win = long_run()
    lr.to_csv(TABLES / "long_run_hospital_diagnosis.csv", float_format="%.6g")
    win.to_csv(TABLES / "reference_window_sensitivity.csv", index=False, float_format="%.6g")
    agr = gbe_genesis_agreement()
    agr.to_csv(TABLES / "gbe_genesis_agreement.csv")
    a = age_sex()
    a["age"].to_csv(TABLES / "ratio_by_age.csv", float_format="%.6g")
    a["age_year"].to_csv(TABLES / "ratio_by_age_year.csv", index=False, float_format="%.6g")
    a["sex"].to_csv(TABLES / "ratio_by_sex.csv", float_format="%.6g")
    a["sex_destatis_by_band"].to_csv(TABLES / "ratio_by_sex_and_age_destatis.csv", float_format="%.6g")
    comp = comparators()
    comp.to_csv(TABLES / "comparators_by_year.csv", index=False, float_format="%.6g")
    disp = comparator_dispositions(last)
    disp.to_csv(TABLES / f"dispositions_{last}.csv", index=False, float_format="%.6g")
    t2 = table2(comp, disp)
    t2.to_csv(TABLES / "table2_sites.csv", index=False, float_format="%.6g")
    sens = sensitivity_c70_c72()
    sens.to_csv(TABLES / "sensitivity_c70_c72.csv", float_format="%.6g")
    us = unspecified_share()
    us.to_csv(TABLES / "c71_unspecified_share.csv", float_format="%.6g")
    inter = data.intersection_registers()
    if inter is not None:
        inter.to_csv(TABLES / "intersection_register_check.csv", index=False)

    P = t[["D", "Hp", "Ha", "Hs", "Hps", "hospice", "episodes_full", "Hp_full", "PALU", "PAL982",
           "PAL98E", "PAL98H", "destatis_Hp"]].sum()
    comp_pooled = t2[["site", "label", "H_pooled", "D_pooled", "ratio_p_pooled",
                      "ratio_p_destatis_pooled"]]
    yr = comp.copy()
    base = yr[yr.year == 2019].set_index("site")["ratio_p"]
    lower_2020 = all(yr[(yr.year == 2020)].set_index("site")["ratio_p"] < base)
    lower_2021 = all(yr[(yr.year == 2021)].set_index("site")["ratio_p"] < base)
    dd = t["destatis_pct_diff_vs_inek"].dropna()
    out["annual"] = t.reset_index().to_dict(orient="records")
    out["pooled_study_period"] = {
        "D": int(P["D"]), "Hp": int(P["Hp"]), "Ha": int(P["Ha"]), "Hs": int(P["Hs"]), "Hps": int(P["Hps"]),
        "ratio_p": float(100 * P["Hp"] / P["D"]), "ratio_a": float(100 * P["Ha"] / P["D"]),
        "hospice_total": int(P["hospice"]), "episodes_full_total": int(P["episodes_full"]),
        "hospice_per_100_episodes": float(100 * P["hospice"] / P["episodes_full"]),
        "hospice_per_100_live": float(100 * P["hospice"] / (P["episodes_full"] - P["Hp_full"])),
        "PALU": int(P["PALU"]), "PALU_per_100_Hp": float(100 * P["PALU"] / P["Hp"]),
        "PAL982_per_100_Hp": float(100 * P["PAL982"] / P["Hp"]),
        "PAL98E_per_100_Hp": float(100 * P["PAL98E"] / P["Hp"]),
        "PAL98H_per_100_Hp": float(100 * P["PAL98H"] / P["Hp"]),
        "destatis_Hp": int(P["destatis_Hp"]), "destatis_ratio_p": float(100 * P["destatis_Hp"] / P["D"]),
        "Hps_share_of_Hs_min": float(t["Hps_share_of_Hs"].min()),
        "Hps_share_of_Hs_max": float(t["Hps_share_of_Hs"].max()),
    }
    out["source_agreement"] = {
        "mean_absolute_pct_diff_vs_inek": float(dd.abs().mean()), "max_absolute_pct_diff": float(dd.abs().max()),
        "years": [int(dd.index.min()), int(dd.index.max())], "n_years": int(len(dd)),
        "gbe_genesis_deaths_identical": bool(agr["deaths_equal"].all()),
        "gbe_genesis_years": [int(agr.index.min()), int(agr.index.max())],
    }
    lg = data.inek_log()
    sx = lg.dropna(subset=["female_pct"])
    out["sex_share_sum"] = {"n_queries": int(len(sx)), "min": float((sx.male_pct + sx.female_pct).min()),
                            "max": float((sx.male_pct + sx.female_pct).max())}
    out["replication"] = {
        "run1_run2_agree": bool(rep[["HP_agree", "SDX_agree", "OVL_agree"]].all().all()),
        "run4_ovl_agree": bool(rep["OVL_run4_agree"].all()),
        "hp_full_equals_hp": bool(rep["HP_full_equals_HP"].all()),
    }
    out["long_run"] = lr_sum
    out["age"] = a["age"].reset_index().to_dict(orient="records")
    out["adult"] = a["adult"]
    out["sex"] = a["sex"].reset_index().to_dict(orient="records")
    out["sex_destatis"] = a["sex_destatis"]
    out["comparators_pooled"] = comp_pooled.to_dict(orient="records")
    out["comparators_any_dx_pooled"] = (comp[comp.site.isin(ANY_DX_SITES + ["C71"])]
                                        .groupby("site")[["H", "Ha", "D"]].sum()
                                        .assign(ratio_p=lambda x: 100 * x.H / x.D,
                                                ratio_a=lambda x: 100 * x.Ha / x.D)
                                        .reset_index().to_dict(orient="records"))
    out["comparators_last_year"] = comp[comp.year == last].sort_values("ratio_p").to_dict(orient="records")
    out["comparators_all_lower_2020_and_2021_than_2019"] = bool(lower_2020 and lower_2021)
    out["dispositions_last_year"] = disp.to_dict(orient="records")
    out["unspecified_share"] = {
        "years": [int(us.index.min()), int(us.index.max())],
        "study_min": float(us.loc[us.index >= min(STUDY_YEARS), "share_C71_9"].min()),
        "study_max": float(us.loc[us.index >= min(STUDY_YEARS), "share_C71_9"].max())}
    out["table2"] = t2.to_dict(orient="records")
    out["sensitivity_c70_c72"] = {
        "years": [int(sens.index.min()), int(sens.index.max())],
        "diff_min": float(sens["difference"].min()), "diff_max": float(sens["difference"].max()),
        "share_min": float(sens["C71_share_of_D_group"].min()),
        "share_max": float(sens["C71_share_of_D_group"].max())}
    if inter is not None:
        out["intersection_registers"] = inter.to_dict(orient="records")
    out["bladder_check"] = bladder_check(disp)
    out["overlap_2019_2022"] = overlap_2019_2022()
    lg7 = lg[lg.run == 7]
    out["palliative_recheck"] = {
        "n_queries": int(len(lg7)),
        "identical_to_run4": bool(all(_q(lg, r.quantity, r.data_year, run=4) == r.n for r in lg7.itertuples())),
        "years": [int(lg7.data_year.min()), int(lg7.data_year.max())]}
    RESULTS.mkdir(exist_ok=True)

    def tidy(o):
        if isinstance(o, dict):
            return {str(k): tidy(v) for k, v in o.items()}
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
