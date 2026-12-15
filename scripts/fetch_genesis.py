"""Re-download the GENESIS-Online inputs and report differences from the committed files.

Requires a free GENESIS-Online account token in the environment variable GENESIS_TOKEN.

    GENESIS_TOKEN=... python scripts/fetch_genesis.py

Inputs re-downloaded:
  23211-0001  cause-of-death short list (comparator sites), 2019-2025, table interface
  23131BJ013  hospital-diagnosis statistics, discharges (GES025) and in-hospital deaths
              (GES056) by three-digit principal diagnosis, 2000-2025, cube interface
  23131BJ016  as above by sex and age group (C71 only)
The cube exports begin with a line naming the requesting user; it is discarded.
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

BASE = "https://www-genesis.destatis.de/genesisWS/rest/2020/data/"
ICD = ["C15", "C16", "C18", "C22", "C25", "C34", "C50", "C56", "C61", "C64", "C67", "C70", "C71", "C72"]


def post(kind, data, token):
    r = requests.post(BASE + kind, headers={"username": token, "password": ""}, data=data, timeout=170)
    r.raise_for_status()
    raw = r.content
    if raw[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(raw))
        raw = z.read(z.namelist()[0])
    return raw


def cube_rows(raw):
    for line in raw.decode("latin-1").splitlines():
        if line.startswith("D;DG;ICD10"):
            yield line.split(";")[2:]


def main():
    token = os.environ.get("GENESIS_TOKEN")
    if not token:
        sys.exit("set GENESIS_TOKEN")
    raw = post("tablefile", {"name": "23211-0001", "startyear": "2019", "endyear": "2025",
                             "format": "ffcsv", "compress": "false", "language": "de"}, token)
    g = pd.read_csv(io.StringIO(raw.decode("utf-8-sig")), sep=";", dtype=str)
    codes = {v[1]: k for k, v in COMPARATORS.items()}
    g = g[(g["2_variable_attribute_label"] == "Insgesamt") & g["3_variable_attribute_code"].isin(codes)]
    new = pd.DataFrame({"icd": g["3_variable_attribute_code"].map(codes), "year": g["time"].astype(int),
                        "deaths_new": g["value"].astype(int)})
    old = pd.read_csv(ROOT / "data" / "destatis" / "comparator_cause_of_death.csv")
    m = old.merge(new, on=["icd", "year"], how="outer")
    report("23211-0001", m[m["deaths"] != m["deaths_new"]])

    raw = post("cubefile", {"name": "23131BJ013", "startyear": "2000", "endyear": "2025",
                            "classifyingvariable1": "ICD10C",
                            "classifyingkey1": ",".join("ICD10-" + c for c in ICD),
                            "contents": "GES025,GES056", "format": "csv", "language": "de"}, token)
    a = pd.DataFrame(list(cube_rows(raw)), columns=["icd", "year", "discharges", "q1", "deaths", "q2"])
    a["icd"] = a["icd"].str.replace("ICD10-", "")
    a["year"] = a["year"].astype(int)
    for c in ("discharges", "deaths"):
        a[c] = pd.to_numeric(a[c].replace({"-": "0"}))
    old = pd.read_csv(ROOT / "data" / "destatis" / "hospital_diagnosis_genesis_23131.csv")
    m = old.merge(a, on=["icd", "year"], suffixes=("", "_new"), how="outer")
    report("23131BJ013", m[(m["deaths"] != m["deaths_new"]) | (m["discharges"] != m["discharges_new"])])


def report(name, diff):
    print(name + ": " + ("no differences" if diff.empty else "\n" + diff.to_string(index=False)))


if __name__ == "__main__":
    main()
