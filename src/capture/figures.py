"""Figures 1-3. Greyscale with one muted accent; no titles inside the figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import AGE_BAND_ORDER, FIGURES, STUDY_YEARS

ACCENT = "#4C6A92"      # muted blue (accent for C71 / section 21 measures)
GREY = "#6B6B6B"
LIGHT = "#BFBFBF"
BAND = "#DCE3EC"

SIZES = (8, 7, 7)       # base, annotation, tick (pt) at final print width


def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": SIZES[0], "axes.labelsize": SIZES[0], "axes.titlesize": SIZES[0],
        "xtick.labelsize": SIZES[2], "ytick.labelsize": SIZES[2], "legend.fontsize": SIZES[1],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 0.8, "lines.markersize": 3.5,
        "legend.frameon": False, "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def _letter(ax, s):
    ax.text(-0.13, 1.04, s, transform=ax.transAxes, fontsize=SIZES[0] + 1,
            fontweight="bold", va="bottom", ha="left")


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None, "Producer": None})
    fig.savefig(FIGURES / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(FIGURES / f"{name}.png", dpi=300, metadata={"Software": None})
    plt.close(fig)


def figure1(t: pd.DataFrame, lr: pd.DataFrame, D: pd.Series):
    """a capture over time; b the counts behind it."""
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.30})
    yrs = lr.index.values
    ref = lr.loc[2004:]
    a.plot(ref.index, ref["expected_from_reference_trend"], color=LIGHT, lw=0.8,
           ls=(0, (3, 2)), zorder=1)
    a.plot(yrs, lr["C_L_destatis"], color=GREY, lw=0.7, marker="o", mfc="white",
           mec=GREY, mew=0.7, zorder=2)
    a.fill_between(t.index, t["C_L"], t["C_U"], color=BAND, lw=0, zorder=0)
    a.plot(t.index, t["C_L"], color=ACCENT, lw=0.8, marker="o", mfc=ACCENT, mec=ACCENT, zorder=3)
    a.plot(t.index, t["C_U"], color=ACCENT, lw=0.8, marker="s", mfc="white", mec=ACCENT,
           mew=0.7, zorder=3)
    a.set_xlim(1999, 2026)
    a.set_ylim(0.16, 0.31)
    a.set_xticks([2000, 2005, 2010, 2015, 2020, 2025])
    a.set_ylabel("In-hospital deaths / national C71 deaths")
    a.set_xlabel("Year")
    a.text(2018.6, 0.293, "Any C71 mention, §21", fontsize=SIZES[1], color=ACCENT, ha="left")
    a.text(2018.6, 0.170, "Principal diagnosis, §21", fontsize=SIZES[1], color=ACCENT, ha="left")
    a.text(2005.0, 0.246, "Principal diagnosis,\nhospital-diagnosis statistics",
           fontsize=SIZES[1], color=GREY, ha="left", va="bottom")
    _letter(a, "a")

    d = D.loc[2000:]
    b.plot(d.index, d.values, color="black", lw=0.8)
    b.plot(yrs, lr["hospital_deaths"], color=GREY, lw=0.7, marker="o", mfc="white", mec=GREY, mew=0.7)
    b.plot(t.index, t["Hp"], color=ACCENT, lw=0.8, marker="o")
    b.plot(t.index, t["Ha"], color=ACCENT, lw=0.8, marker="s", mfc="white", mew=0.7)
    b.set_xlim(1999, 2026)
    b.set_ylim(0, 7000)
    b.set_xticks([2000, 2005, 2010, 2015, 2020, 2025])
    b.set_yticks([0, 2000, 4000, 6000])
    b.set_yticklabels(["0", "2k", "4k", "6k"])
    b.set_ylabel("Deaths per year")
    b.set_xlabel("Year")
    b.text(2000.0, 6450, "National C71 deaths (underlying cause)", fontsize=SIZES[1])
    b.text(2000.0, 2050, "C71-coded in-hospital deaths", fontsize=SIZES[1], color=GREY)
    _letter(b, "b")
    _save(fig, "Fig1")


def figure2(age: pd.DataFrame):
    """a capture by age band; b age composition of national and in-hospital C71 deaths."""
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.34})
    x = np.arange(len(AGE_BAND_ORDER))
    a.vlines(x, age["C_L"], age["C_U"], color=ACCENT, lw=0.8)
    a.plot(x, age["C_L"], "o", color=ACCENT, label="Principal diagnosis")
    a.plot(x, age["C_U"], "s", mfc="white", mec=ACCENT, mew=0.7, label="Any C71 mention")
    a.set_xticks(x)
    a.set_xticklabels(AGE_BAND_ORDER)
    a.set_xlabel("Age (years)")
    a.set_ylabel("In-hospital deaths / national C71 deaths")
    a.set_ylim(0.15, 0.35)
    a.set_yticks([0.15, 0.20, 0.25, 0.30, 0.35])
    a.set_xlim(-0.5, len(x) - 0.5)
    a.legend(loc="upper right", handlelength=1.0, borderaxespad=0.1)
    _letter(a, "a")

    w = 0.38
    b.bar(x - w / 2, 100 * age["share_of_D"], w, color=LIGHT, label="National C71 deaths")
    b.bar(x + w / 2, 100 * age["share_of_Hp"], w, color=ACCENT, label="In-hospital deaths, principal diagnosis")
    b.set_xticks(x)
    b.set_xticklabels(AGE_BAND_ORDER)
    b.set_xlabel("Age (years)")
    b.set_ylabel("Share of deaths (%)")
    b.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1)
    b.set_ylim(0, max(100 * age["share_of_D"].max(), 100 * age["share_of_Hp"].max()) * 1.3)
    _letter(b, "b")
    _save(fig, "Fig2")


def figure3(comp: pd.DataFrame, pooled: pd.DataFrame):
    """Principal-diagnosis capture by cancer site, each study year and pooled."""
    style()
    order = pooled.sort_values("C_L")["site"].tolist()
    labels = {r.site: f"{r.label} ({r.site})" for r in pooled.itertuples()}
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    for i, s in enumerate(order):
        c = ACCENT if s == "C71" else "black"
        yy = comp[comp.site == s]
        ax.plot(yy["C_L"], np.full(len(yy), i), "|", color=ACCENT if s == "C71" else GREY, ms=5, mew=0.6, zorder=1)
        v = pooled.loc[pooled.site == s, "C_L"].iloc[0]
        ax.plot(v, i, "o", color=c, ms=4, mfc="white" if s != "C71" else c, mew=0.8, zorder=2)
        ax.text(0.505, i, f"{v:.2f}", va="center", ha="right", fontsize=SIZES[1], color=c)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[s] for s in order])
    for tl, s in zip(ax.get_yticklabels(), order):
        if s == "C71":
            tl.set_color(ACCENT)
    ax.set_xlim(0.15, 0.51)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("In-hospital deaths / national deaths\n(principal diagnosis, same three-digit code)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _save(fig, "Fig3")
