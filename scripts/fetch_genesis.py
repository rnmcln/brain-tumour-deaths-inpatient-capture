"""Re-download the comparator cause-of-death table from GENESIS-Online.

Requires a free GENESIS-Online account token in the environment variable
GENESIS_TOKEN. Writes the flat file to data/destatis/raw_23211-0001.csv and
prints the values that differ from data/destatis/comparator_cause_of_death.csv.

    GENESIS_TOKEN=... python scripts/fetch_genesis.py
"""

import io
import os
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from capture.config import COMPARATORS  # noqa: E402

URL = "https://www-genesis.destatis.de/genesisWS/rest/2020/data/tablefile"


def main():
    token = os.environ.get("GENESIS_TOKEN")
    if not token:
        sys.exit("set GENESIS_TOKEN")
    r = requests.post(URL, headers={"username": token, "password": ""},
                      data={"name": "23211-0001", "startyear": "2019", "endyear": "2025",
                            "format": "ffcsv", "compress": "false", "language": "de"}, timeout=120)
    r.raise_for_status()
    raw = r.content
    if raw[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(raw))
        raw = z.read(z.namelist()[0])
    text = raw.decode("utf-8-sig")
    (ROOT / "data" / "destatis" / "raw_23211-0001.csv").write_text(text, encoding="utf-8")
    g = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
    codes = {v[1]: k for k, v in COMPARATORS.items()}
    g = g[(g["2_variable_attribute_label"] == "Insgesamt") & g["3_variable_attribute_code"].isin(codes)]
    new = pd.DataFrame({"icd": g["3_variable_attribute_code"].map(codes), "year": g["time"].astype(int),
                        "deaths_new": g["value"].astype(int)})
    old = pd.read_csv(ROOT / "data" / "destatis" / "comparator_cause_of_death.csv")
    m = old.merge(new, on=["icd", "year"], how="outer")
    diff = m[m["deaths"] != m["deaths_new"]]
    print("no differences" if diff.empty else diff.to_string(index=False))


if __name__ == "__main__":
    main()
