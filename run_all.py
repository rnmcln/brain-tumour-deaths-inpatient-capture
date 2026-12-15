"""Reproduce all tables, figures and results.json from the committed inputs.

    python run_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from capture import analysis, checks, figures  # noqa: E402
from capture.config import RESULTS  # noqa: E402


def main():
    out = analysis.run()
    t = analysis.annual_capture()
    lr, _ = analysis.long_run()
    age, _, _ = analysis.age_sex_capture()
    rep = analysis.replication()
    comp = analysis.comparators()
    pooled = comp.groupby(["site", "label"])[["H", "D"]].sum().reset_index()
    pooled["C_L"] = pooled["H"] / pooled["D"]

    passed = checks.run(t, age, rep)
    (RESULTS / "checks.txt").write_text("\n".join("PASS  " + p for p in passed) + "\n")
    for p in passed:
        print("PASS ", p)

    from capture import data
    figures.figure1(t, lr, data.c71_deaths())
    figures.figure2(age)
    figures.figure3(comp, pooled)
    print("written: results/results.json, results/tables/*.csv, figures/Fig1-3")
    return out


if __name__ == "__main__":
    main()
