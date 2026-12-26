"""Supplementary Figure S1: the hardship gradient of overdose deaths in metropolitan and nonmetropolitan US counties, 1999-2024.
From saved results only (the estimates behind Table S70); no mortality cells are read.

  python code/137_metro_figure.py <out_ref dir> <figure dir>
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DARK, MID = "#262626", "#6b6b6b"
DASHED = (0, (3, 2))
# Greyscale, as in the article's figures: the groups differ by marker shape, by filled against open markers and by line style.
GROUPS = (("nonmetro", "Nonmetropolitan counties", dict(marker="o", face=DARK, ls="-"), -0.11),
          ("metro", "Metropolitan counties", dict(marker="s", face="white", ls=DASHED), 0.11))
WINDOWS = ["1999", "2002", "2005", "2008", "2011", "2014", "2017"]
YEARS = ["2018", "2019", "2020", "2021", "2022", "2023", "2024"]
PANELS = (("multilevel", "A. Multilevel model"), ("within states", "B. Model with state effects"))
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def main(out_ref, figdir):
    s = pd.read_csv(pathlib.Path(out_ref) / "no_value" / "metro_slopes.csv", dtype={"what": str})
    s = s[s.deaths.eq("all overdoses") & s.controls & s.way.eq("shared")].set_index(["model", "group", "what"]).sort_index()
    assert s.draws.min() >= 990, s.draws.min()
    labels = [f"{w}–{int(w) + 2}" for w in WINDOWS] + YEARS
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.4), sharey=True)
    for ax, (model, title) in zip(axes, PANELS):
        for group, _, style, shift in GROUPS:
            for block, start in ((WINDOWS, 0), (YEARS, len(WINDOWS))):
                r = s.loc[(model, group)].loc[block]
                x = [start + i + shift for i in range(len(block))]
                ax.vlines(x, r.lo, r.hi, color=MID, lw=0.7, zorder=2)
                ax.plot(x, r.b, color=MID, lw=1.1, ls=style["ls"], marker=style["marker"], markersize=4.2, markerfacecolor=style["face"],
                        markeredgecolor=DARK, markeredgewidth=0.8, zorder=3)
        ax.axvline(len(WINDOWS) - 0.5, color=INK2, lw=0.6, ls=(0, (1, 2)))
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_ylim(-0.02, 0.45)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")
        ax.text(3, 0.435, "Three-year windows", ha="center", va="center", fontsize=6.5, color=INK2)
        ax.text(10, 0.435, "Single years", ha="center", va="center", fontsize=6.5, color=INK2)
    axes[0].set_ylabel("Log death rate per SD of hardship")
    handles = [Line2D([0], [0], color=MID, lw=1.1, ls=st["ls"], marker=st["marker"], markersize=4.2, markerfacecolor=st["face"], markeredgecolor=DARK,
                      markeredgewidth=0.8, label=label) for _, label, st, _ in GROUPS]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    figdir = pathlib.Path(figdir)
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"Figure_S1.{ext}", dpi=300)
    print("Figure_S1 written:", len(labels), "points for each group and model")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
