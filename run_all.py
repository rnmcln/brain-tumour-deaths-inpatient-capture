"""Reproduce all tables, figures and results.json from the committed inputs.

    python run_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from capture import analysis, checks, data, figures  # noqa: E402
from capture.config import RESULTS, STUDY_YEARS  # noqa: E402


def main():
    out = analysis.run()
    t = analysis.annual()
    lr, _, _ = analysis.long_run()
    a = analysis.age_sex()
    rep = analysis.replication()
    agr = analysis.gbe_genesis_agreement()
    comp = analysis.comparators()
    disp = analysis.comparator_dispositions(max(STUDY_YEARS))
    t2 = analysis.table2(comp, disp)

    passed = checks.run(t, a["age"], rep, agr, disp, comp)
    (RESULTS / "checks.txt").write_text("\n".join("PASS  " + p for p in passed) + "\n")
    for p in passed:
        print("PASS ", p)

    figures.figure1(t, lr, data.c71_deaths())
    figures.figure2(a["age"])
    figures.figure3(comp, t2)
    print("written: results/results.json, results/tables/*.csv, figures/Fig1-3")
    return out


if __name__ == "__main__":
    main()
