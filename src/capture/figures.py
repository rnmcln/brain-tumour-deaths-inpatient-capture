"""Figures 1-3. Greyscale; no titles or legends inside the figures; panel letters in upper case."""

import os

import matplotlib

os.environ.setdefault("SOURCE_DATE_EPOCH", "1765756800")  # fixed timestamp for reproducible EPS/PDF
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import AGE_BAND_ORDER, FIGURES, REFERENCE, STUDY_YEARS

ACCENT = "#262626"      # near-black: section 21 billing data and brain (C71)
GREY = "#6B6B6B"        # hospital discharge statistics
LIGHT = "#A8A8A8"
SIZES = (8, 7, 7)       # base, annotation, tick (pt) at final print width
YLAB = "Fatal inpatient episodes per 100\ncertified C71 deaths"


def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": SIZES[0], "axes.labelsize": SIZES[0], "axes.titlesize": SIZES[0],
        "xtick.labelsize": SIZES[2], "ytick.labelsize": SIZES[2],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 0.8, "lines.markersize": 3.5, "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def _letter(ax, s):
    ax.text(-0.16, 1.04, s.upper(), transform=ax.transAxes, fontsize=SIZES[0] + 1, va="bottom", ha="left")


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "Producer": None})
    fig.savefig(FIGURES / f"{name}.eps", metadata={"CreationDate": None})
    fig.savefig(FIGURES / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(FIGURES / f"{name}.png", dpi=300, metadata={"Software": None})
    plt.close(fig)


def figure1(t: pd.DataFrame, lr: pd.DataFrame, D: pd.Series):
    """a ratios over time; b the counts behind them."""
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.36})
    yrs = lr.index.values
    fit = lr.loc[REFERENCE[0]:REFERENCE[1]]
    ext = lr.loc[REFERENCE[1]:]
    a.plot(fit.index, fit["expected_from_reference_trend"], color=LIGHT, lw=0.9, zorder=1)
    a.plot(ext.index, ext["expected_from_reference_trend"], color=LIGHT, lw=0.9, ls=(0, (2.5, 2)), zorder=1)
    a.plot(yrs, lr["ratio_p"], color=GREY, lw=0.7, marker="o", mfc="white", mec=GREY, mew=0.7, zorder=2)
    a.plot(t.index, t["ratio_p"], color=ACCENT, lw=0.8, marker="o", mfc=ACCENT, mec=ACCENT, zorder=3)
    a.plot(t.index, t["ratio_a"], color=ACCENT, lw=0.8, marker="s", mfc="white", mec=ACCENT, mew=0.7, zorder=3)
    a.set_xlim(1999, 2026.5)
    a.set_ylim(16, 31)
    a.set_xticks([2000, 2005, 2010, 2015, 2020, 2025])
    a.set_ylabel(YLAB)
    a.set_xlabel("Year")
    a.text(2018.3, 29.4, "Billing data,\nany diagnosis", fontsize=SIZES[1], color=ACCENT, ha="left", va="bottom")
    a.text(2018.3, 16.6, "Billing data, principal\ndiagnosis", fontsize=SIZES[1], color=ACCENT, ha="left", va="bottom")
    a.text(2004.0, 24.4, "Hospital discharge statistics,\nprincipal diagnosis",
           fontsize=SIZES[1], color=GREY, ha="left", va="bottom")
    a.text(2003.0, 16.6, "Reference trend 2004–2019\n(dashed: extrapolated)", fontsize=SIZES[1],
           color=GREY, ha="left", va="bottom")
    _letter(a, "a")

    d = D.loc[2000:]
    b.plot(d.index, d.values, color="black", lw=0.8)
    b.plot(yrs, lr["hospital_deaths"], color=GREY, lw=0.7, marker="o", mfc="white", mec=GREY, mew=0.7)
    b.plot(t.index, t["Hp"], color=ACCENT, lw=0.8, marker="o")
    b.plot(t.index, t["Ha"], color=ACCENT, lw=0.8, marker="s", mfc="white", mew=0.7)
    b.set_xlim(1999, 2026.5)
    b.set_ylim(0, 7000)
    b.set_xticks([2000, 2005, 2010, 2015, 2020, 2025])
    b.set_yticks([0, 2000, 4000, 6000])
    b.set_yticklabels(["0", "2k", "4k", "6k"])
    b.set_ylabel("Number per year")
    b.set_xlabel("Year")
    b.text(2000.0, 6400, "Deaths certified with C71 as underlying cause", fontsize=SIZES[1])
    b.text(2000.0, 2150, "Fatal inpatient episodes coded C71", fontsize=SIZES[1], color=GREY)
    _letter(b, "b")
    _save(fig, "Fig1")


def figure2(age: pd.DataFrame):
    """a ratios by age band; b age distribution of certified deaths and fatal episodes."""
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.38})
    x = np.arange(len(AGE_BAND_ORDER))
    a.plot(x, age["ratio_a"], "s", mfc="white", mec=ACCENT, mew=0.7)
    a.plot(x, age["ratio_p"], "o", color=ACCENT)
    a.set_xticks(x)
    a.set_xticklabels(AGE_BAND_ORDER)
    a.set_xlabel("Age (years)")
    a.set_ylabel(YLAB)
    a.set_ylim(15, 35)
    a.set_xlim(-0.5, len(x) - 0.5)
    a.text(len(x) - 0.75, age["ratio_a"].iloc[-1] - 1.4, "Any diagnosis", fontsize=SIZES[1], color=ACCENT,
           va="top", ha="center")
    a.text(len(x) - 0.75, age["ratio_p"].iloc[-1] - 1.4, "Principal\ndiagnosis", fontsize=SIZES[1], color=ACCENT,
           va="top", ha="center")
    a.set_yticks([15, 20, 25, 30, 35])
    _letter(a, "a")

    w = 0.38
    nD, nH = int(age["D"].sum()), int(age["Hp"].sum())
    b.bar(x - w / 2, 100 * age["share_of_D"], w, color=LIGHT)
    b.bar(x + w / 2, 100 * age["share_of_Hp"], w, color=ACCENT)
    b.set_xticks(x)
    b.set_xticklabels(AGE_BAND_ORDER)
    b.set_xlabel("Age (years)")
    b.set_ylabel("Percentage of each total")
    top = max(100 * age["share_of_D"].max(), 100 * age["share_of_Hp"].max())
    b.set_ylim(0, top * 1.45)
    b.text(0.02, 0.98, f"Certified C71 deaths (n = {nD:,})", transform=b.transAxes, fontsize=SIZES[1],
           color=GREY, va="top")
    b.text(0.02, 0.89, f"Fatal episodes, principal diagnosis C71 (n = {nH:,})", transform=b.transAxes,
           fontsize=SIZES[1], color=ACCENT, va="top")
    _letter(b, "b")
    _save(fig, "Fig2")


def figure3(comp: pd.DataFrame, pooled: pd.DataFrame):
    """A principal-diagnosis ratio by site, annual and pooled; B principal and any-diagnosis
    ratios, pooled, for the sites with secondary-diagnosis counts."""
    style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.4),
                                 gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.75})
    order = pooled.sort_values("ratio_p_pooled")["site"].tolist()
    labels = {r.site: f"{r.label} ({r.site})" for r in pooled.itertuples()}
    for i, s in enumerate(order):
        c = ACCENT if s == "C71" else "black"
        yy = comp[comp.site == s]
        ax.plot(yy["ratio_p"], np.full(len(yy), i), "|", color=ACCENT if s == "C71" else GREY, ms=5,
                mew=0.6, zorder=1)
        v = pooled.loc[pooled.site == s, "ratio_p_pooled"].iloc[0]
        ax.plot(v, i, "o", color=c, ms=4, mfc="white" if s != "C71" else c, mew=0.8, zorder=2)
        ax.text(51.5, i, f"{v:.1f}", va="center", ha="right", fontsize=SIZES[1], color=c)
    ib = order.index("C71")
    yb = comp[comp.site == "C71"]["ratio_p"]
    vb = pooled.loc[pooled.site == "C71", "ratio_p_pooled"].iloc[0]
    ax.annotate("annual values", xy=(yb.max() + 0.2, ib + 0.05), xytext=(27.5, ib + 0.28),
                fontsize=SIZES[1] - 1, color=GREY, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.4, color=GREY, shrinkA=1, shrinkB=1))
    ax.annotate("pooled 2019\u20132025", xy=(vb + 0.4, ib - 0.08), xytext=(27.5, ib - 0.3),
                fontsize=SIZES[1] - 1, color=GREY, va="center",
                arrowprops=dict(arrowstyle="-", lw=0.4, color=GREY, shrinkA=1, shrinkB=1))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[s] for s in order])
    for tl, s in zip(ax.get_yticklabels(), order):
        if s == "C71":
            tl.set_fontweight("bold")
    ax.set_xlim(15, 52)
    ax.set_ylim(-0.9, len(order) - 0.4)
    ax.set_xlabel("Fatal episodes per 100 certified deaths\n(principal diagnosis)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _letter(ax, "a")

    anyd = (comp[comp["Ha"].notna()].groupby("site")[["H", "Ha", "D"]].sum()
            .assign(p=lambda x: 100 * x.H / x.D, a=lambda x: 100 * x.Ha / x.D).sort_values("p"))
    for i, (s, r) in enumerate(anyd.iterrows()):
        c = ACCENT if s == "C71" else "black"
        bx.plot([r.p, r.a], [i, i], color=LIGHT, lw=1.0, zorder=1)
        bx.plot(r.p, i, "o", color=c, ms=4, mfc=c if s == "C71" else "white", mew=0.8, zorder=2)
        bx.plot(r.a, i, "s", color=c, ms=4, mfc="white", mew=0.8, zorder=2)
        bx.text(r.p - 1.6, i, f"{r.p:.1f}", va="center", ha="right", fontsize=SIZES[1], color=c)
        bx.text(r.a + 1.6, i, f"{r.a:.1f}", va="center", ha="left", fontsize=SIZES[1], color=c)
    n = len(anyd)
    top = anyd.iloc[-1]
    bx.text(top.p, n - 0.45, "principal", fontsize=SIZES[1] - 1, color=GREY, ha="center", va="bottom")
    bx.text(top.a, n - 0.45, "any position", fontsize=SIZES[1] - 1, color=GREY, ha="center", va="bottom")
    bx.set_yticks(range(n))
    bx.set_yticklabels([labels[s] for s in anyd.index])
    for tl, s in zip(bx.get_yticklabels(), anyd.index):
        if s == "C71":
            tl.set_fontweight("bold")
    bx.set_xlim(10, 62)
    bx.set_ylim(-0.6, n - 0.05)
    bx.set_xlabel("Fatal episodes per 100 certified deaths\n(diagnosis position)")
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0)
    _letter(bx, "b")
    _save(fig, "Fig3")
