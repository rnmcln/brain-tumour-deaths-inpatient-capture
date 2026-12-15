"""Fixed definitions used throughout the analysis."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = ROOT / "figures"

STUDY_YEARS = list(range(2019, 2026))          # section 21 data years analysed
LONG_RUN_YEARS = list(range(2000, 2026))       # hospital-diagnosis statistics series
# Reference window for the long-run trend: G-DRG reimbursement was mandatory from 2004
# (2003 was an optional transition year), and the series shows a level shift between
# 2002 and 2004. The trend is estimated over 2004-2019 and extrapolated to 2020-2023.
REFERENCE = (2004, 2019)
EARLY = (2000, 2002)
PANDEMIC_YEARS = (2020, 2021)

# Sixteen age classes printed in the InEK DatenBrowser Info register, in order.
INEK_AGE_CLASSES = [
    "<28d", "28d-1y", "1-2", "3-5", "6-9", "10-15", "16-17", "18-29",
    "30-39", "40-49", "50-54", "55-59", "60-64", "65-74", "75-79", "80+",
]

# Harmonised age bands shared by the InEK classes and the 5-year cause-of-death groups.
AGE_BANDS = {
    "<50": ["<28d", "28d-1y", "1-2", "3-5", "6-9", "10-15", "16-17", "18-29", "30-39", "40-49"],
    "50-59": ["50-54", "55-59"],
    "60-64": ["60-64"],
    "65-74": ["65-74"],
    "75-79": ["75-79"],
    "80+": ["80+"],
}
AGE_BAND_ORDER = list(AGE_BANDS)

# Comparator cancer sites: section 21 principal-diagnosis rubric and the
# GENESIS 23211-0001 cause-of-death position with identical three-digit scope.
COMPARATORS = {
    "C16": ("Stomach", "TDU-02103"),
    "C18": ("Colon", "TDU-02104"),
    "C22": ("Liver", "TDU-021061"),
    "C25": ("Pancreas", "TDU-021062"),
    "C34": ("Lung", "TDU-021071"),
    "C50": ("Breast", "TDU-02109"),
    "C61": ("Prostate", "TDU-021104"),
    "C64": ("Kidney", "TDU-021105"),
    "C67": ("Bladder", "TDU-021106"),
}
