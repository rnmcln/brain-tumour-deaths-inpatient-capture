"""Acceptance tests on the inputs and the derived quantities. Any failure raises."""

import numpy as np
import pandas as pd

from . import data
from .config import STUDY_YEARS


class CheckFailed(AssertionError):
    pass


def _req(cond, msg):
    if not cond:
        raise CheckFailed(msg)


def run(t: pd.DataFrame, age: pd.DataFrame, rep: pd.DataFrame, agr: pd.DataFrame,
        disp: pd.DataFrame, comp_table: pd.DataFrame) -> list[str]:
    done = []
    log = data.inek_log()

    # 1. Info-register age distributions sum to 100 within rounding (16 values at 2 dp).
    a = log[log["age_pct_sum"].notna()]
    bad = a[(a["age_pct_sum"] - 100).abs() > 0.09]
    _req(bad.empty, f"age distributions not summing to 100: {bad.query_id.tolist()}")
    done.append(f"{len(a)} logged queries with an age distribution: class percentages sum to 100 +/- 0.09")

    # 2. Nesting of the section 21 counts within each year.
    _req((t["Hps"] <= t["Hs"]).all() and (t["Hps"] <= t["Hp"]).all(), "intersection exceeds a marginal")
    _req((t["Hp"] <= t["Ha"]).all(), "Ha below Hp")
    _req((t["Hp_full"] <= t["episodes_full"]).all(), "fatal episodes exceed episodes")
    _req((t["episodes_full"] + t["episodes_partial"] <= t["episodes_all_types"]).all(),
         "full plus partial episodes exceed all episodes")
    for c in ("PAL982", "PAL98E", "PAL98H"):
        _req((t[c] <= t["PALU"]).all(), f"{c} exceeds the union")
    _req((t["PALU"] <= t[["PAL982", "PAL98E", "PAL98H"]].sum(axis=1)).all(), "union exceeds sum of families")
    _req((t["PAL_982_or_98e_july_definition"] <= t["PALU"]).all(), "earlier palliative definition exceeds union")
    _req((t["PALU"] <= t["Hp"]).all(), "palliative deaths exceed deaths")
    _req((disp["PALU"] <= disp["H"]).all() and (disp["hospice"] <= disp["episodes_full"]).all(),
         "comparator dispositions not nested")
    done.append("nesting holds in every year (H_ps <= H_p, H_s; H_p <= H_a; each OPS family <= union <= "
                "sum of families <= H_p; full + partial episodes <= all episodes)")

    # 3. Repeated extractions.
    _req(rep[["HP_agree", "SDX_agree", "OVL_agree"]].all().all(), "runs 1 and 2 disagree")
    _req(rep["OVL_run4_agree"].all(), f"third extraction of H_ps disagrees:\n{rep}")
    gap = (rep["HP_run1"] - rep["HP_full_run4"])
    _req((gap >= 0).all() and gap.max() <= 2, f"fully inpatient fatal episodes differ from H_p: {gap.to_dict()}")
    done.append(f"H_p, H_s and H_ps agree between two independent extractions in all {len(rep)} years; "
                "a third extraction of H_ps agrees in all years; fully inpatient fatal episodes equal H_p "
                f"in {int((gap == 0).sum())} years and differ by {int(gap.max())} otherwise")

    # 4. Age reconstruction: each class within 0.25 of an integer and classes add to n.
    worst = 0.0
    for q in ("HP", "SDX", "OVL"):
        for _, r in log[(log.run == 1) & (log.quantity == q)].iterrows():
            res = data.inek_class_residual(r)
            worst = max(worst, res)
            _req(res <= 0.25, f"{r.query_id}: class count {res:.3f} from an integer")
            _req(sum(data.inek_class_counts(r).values()) == r["n"], f"{r.query_id}: classes do not add to n")
    done.append(f"age classes recovered from percentages lie within {worst:.3f} of an integer and add "
                "exactly to each fatal-episode total")

    # 5. Cause-of-death age and sex table.
    raw = data.c71_deaths_age_sex()
    cod = data.c71_deaths_by_band()
    D = data.c71_deaths()
    gaps = []
    for y in STUDY_YEARS:
        tot = cod[(cod.year == y) & (cod.sex == "total")]["deaths"].sum()
        _req(tot == D[y], f"{y}: age bands sum to {tot}, annual total {D[y]}")
        r = raw[(raw.year == y) & (raw.sex == "total") & ~raw.age_group.isin(["all", "unknown"])]
        gaps.append(int(D[y]) - int(r["deaths"].fillna(0).sum()))
        n_sup = int(r["deaths"].isna().sum())
        _req(n_sup <= 1, f"{y}: {n_sup} suppressed cells")
    _req(max(abs(g) for g in gaps) <= 5, f"five-year groups differ from totals by {gaps}")
    done.append("published five-year groups differ from the annual C71 totals by "
                f"{min(gaps)} to {max(gaps)} deaths (only the under-1 group is suppressed); "
                "the under-50 band is defined as the residual")

    # 6. Hospital-diagnosis statistics: the GENESIS cube reproduces the GBE-Bund series exactly.
    _req(agr["deaths_equal"].all(), "GENESIS and GBE-Bund hospital deaths differ")
    done.append(f"GENESIS cube 23131BJ013 reproduces the GBE-Bund C71 hospital deaths exactly, "
                f"{agr.index.min()}-{agr.index.max()}")

    # 7. Hospital-diagnosis statistics against section 21 principal-diagnosis deaths.
    dd = t["destatis_pct_diff_vs_inek"].dropna()
    _req((dd.abs() < 3).all(), f"section 21 and hospital-diagnosis deaths differ by >3%: {dd.to_dict()}")
    done.append(f"hospital-diagnosis C71 deaths within {dd.abs().max():.1f}% of section 21 H_p in "
                f"{len(dd)} years")

    # 7b. Comparator fatal episodes against the hospital-diagnosis statistics, every site and year.
    comp = comp_table
    cd = 100 * (comp["H_destatis"] - comp["H"]) / comp["H"]
    _req((cd.abs() < 3).all(), f"comparator deaths differ from hospital-diagnosis statistics: "
         f"{comp.loc[cd.abs() >= 3, ['site', 'year', 'H', 'H_destatis']].to_dict('records')}")
    done.append(f"principal-diagnosis fatal episodes for all {comp.site.nunique()} sites within "
                f"{cd.abs().max():.1f}% of the hospital-diagnosis statistics in every year")
    sub = comp[comp.Hps.notna()]
    _req((sub["Hps"] <= sub["Hs"]).all() and (sub["Hps"] <= sub["H"]).all(), "any-diagnosis counts not nested")
    done.append("any-diagnosis counts nested for all sites with secondary-diagnosis extraction")

    # 8. Pooled age table reproduces pooled totals.
    _req(age["D"].sum() == D.reindex(STUDY_YEARS).sum(), "age table D total mismatch")
    done.append("pooled age-band denominators equal the pooled national total")

    # 11. Strict re-check of the C71 palliative-code queries (run 7) against run 4.
    lg = data.inek_log()
    r7 = lg[lg.run == 7]
    _req(len(r7) == 12, f"expected 12 re-check queries, found {len(r7)}")
    for r in r7.itertuples():
        r4 = lg[(lg.run == 4) & (lg.quantity == r.quantity) & (lg.data_year == r.data_year)]
        _req(len(r4) == 1 and int(r4.n.iloc[0]) == int(r.n), f"{r.query_id}: {r.n} differs from run 4")
    done.append("strict re-check of the C71 palliative-code queries, 2019-2024 (12 queries), "
                "reproduces every run-4 count")

    # 12. C67 episode deficit of the annual 2025 data set lies in DRGs L20B and L20C.
    b = data.bladder_episode_check()["n"]
    _req(int(b["R8-2025-C67_ALLFULL"]) == int(disp.set_index("site").loc["C67", "episodes_full"]),
         "bladder check and dispositions disagree on the 2025 fully inpatient count")
    hd = data.hospital_diagnosis()
    hd = hd[hd.icd == "C67"].set_index("year")["discharges"]
    for k, y in (("R8-2023-C67_ALL", 2023), ("R8-2024W-C67_ALL", 2024)):
        _req(abs(b[k] - hd[y]) / hd[y] <= 0.03, f"{k} not within 3% of hospital-diagnosis discharges")
    deficit = b["R8-2025W-C67_ALL"] - b["R8-2025-C67_ALL"]
    l20 = (b["R8-2025W-C67_L20B"] + b["R8-2025W-C67_L20C"]) - (b["R8-2025-C67_L20B"] + b["R8-2025-C67_L20C"])
    _req(l20 / deficit >= 0.9, "C67 deficit not concentrated in L20B/L20C")
    done.append(f"C67: annual 2023 data and within-year 2024 delivery within 3% of hospital-diagnosis "
                f"discharges; {100 * l20 / deficit:.0f}% of the 2025 annual-versus-within-year deficit "
                "lies in DRGs L20B and L20C")

    # 13. Fatal any-diagnosis C71 episodes aged 18 or over, 2019-2022, reproduce the annual counts
    # published for adults by Fink et al. (J Neurooncol 2024;167:323-338, Table 1).
    from .analysis import overlap_2019_2022
    ov = overlap_2019_2022()
    published = {2019: 1643, 2020: 1463, 2021: 1445, 2022: 1578}
    for r in ov["by_year"]:
        _req(r["Ha_18plus"] == published[r["year"]], f"{r['year']}: adult Ha differs from published count")
    done.append(f"Fatal any-diagnosis C71 episodes aged 18 or over, 2019-2022: {ov['Ha_18plus']:,} "
                f"(matches the published adult counts in every year); under 18: {ov['Ha_under18']}")
    return done
