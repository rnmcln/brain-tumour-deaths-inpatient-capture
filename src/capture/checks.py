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


def run(t: pd.DataFrame, age: pd.DataFrame, rep: pd.DataFrame) -> list[str]:
    done = []
    log = data.inek_log()

    # 1. Info-register age distributions sum to 100 within rounding (16 values at 2 dp).
    bad = log[(log["age_pct_sum"] - 100).abs() > 0.09]
    _req(bad.empty, f"age distributions not summing to 100: {bad.query_id.tolist()}")
    done.append(f"{len(log)} logged queries: age-class percentages sum to 100 +/- 0.09")

    # 2. Subset ordering within each year.
    _req((t["overlap"] <= t["secondary_any"]).all(), "overlap exceeds secondary-diagnosis deaths")
    _req((t["overlap"] <= t["Hp"]).all(), "overlap exceeds principal-diagnosis deaths")
    _req((t["Hp"] <= t["Ha"]).all(), "Ha below Hp")
    _req((t["Hp"] <= t["episodes_principal"]).all(), "deaths exceed episodes")
    _req((t["palliative_deaths"] <= t["Hp"]).all(), "palliative deaths exceed deaths")
    _req(((t["C_L"] > 0) & (t["C_U"] < 1)).all(), "capture outside (0,1)")
    done.append("subset ordering holds in every year (overlap <= Hp, SDX; Hp <= Ha; PAL <= Hp)")

    # 3. Independent second extraction reproduces the C71 death counts.
    agree = rep.filter(like="_agree")
    _req(agree.all().all(), f"two extractions disagree:\n{rep[~agree.all(axis=1)]}")
    done.append(f"second extraction reproduces Hp, SDX and overlap in all {len(rep)} years")

    # 4. Age-band counts recovered from percentages add back to the totals.
    for q in ("HP", "SDX", "OVL"):
        a = data.inek_age_counts(q).groupby("year")["n"].sum()
        tot = data.inek_counts(1)[q].reindex(a.index)
        _req((a - tot).abs().max() <= 2, f"{q}: age-band counts differ from total by >2")
    done.append("age-band counts recovered from percentages reproduce yearly totals within 2")

    # 5. Cause-of-death age/sex table adds to the published annual C71 total.
    raw = data.c71_deaths_age_sex()
    cod = data.c71_deaths_by_band()
    D = data.c71_deaths()
    gaps = []
    for y in STUDY_YEARS:
        tot = cod[(cod.year == y) & (cod.sex == "total")]["deaths"].sum()
        m = cod[(cod.year == y) & (cod.sex == "male")]["deaths"].sum()
        f = cod[(cod.year == y) & (cod.sex == "female")]["deaths"].sum()
        _req(tot == D[y], f"{y}: age bands sum to {tot}, annual total {D[y]}")
        _req(m + f == tot, f"{y}: male+female {m + f} != total {tot}")
        r = raw[(raw.year == y) & (raw.sex == "total") & ~raw.age_group.isin(["all", "unknown"])]
        gaps.append(abs(int(D[y]) - int(r["deaths"].fillna(0).sum())))
    _req(max(gaps) <= 5, f"five-year groups differ from published totals by up to {max(gaps)}")
    done.append("cause-of-death age bands and sexes add to the annual C71 totals; "
                f"five-year groups differ from the published total by at most {max(gaps)} deaths "
                "(suppressed or perturbed cells below age 50)")

    # 6. External agreement: section 21 Hp vs hospital-diagnosis statistics.
    dd = t["destatis_pct_diff"].dropna()
    _req((dd.abs() < 3).all(), f"section 21 and Destatis differ by >3%: {dd.to_dict()}")
    done.append(f"section 21 Hp within {dd.abs().max():.1f}% of hospital-diagnosis deaths in {len(dd)} years")

    # 7. Pooled age table reproduces pooled totals.
    _req(abs(age["D"].sum() - D.reindex(STUDY_YEARS).sum()) == 0, "age table D total mismatch")
    done.append("pooled age-band denominators equal the pooled national total")
    return done
