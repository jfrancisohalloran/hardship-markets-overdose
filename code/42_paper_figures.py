"""Figures for the paper, from saved results only (no mortality cells are read).

  python code/42_paper_figures.py <out dir> <figure dir>
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Greyscale throughout, so the figures print as they show: series differ by marker shape, by filled against
# open markers and by solid against dashed lines, never by shade alone. The five shares in Figure 1A are greys at least 30
# apart in luminance (38, 107, 140, 179, 230), and the one nearest its neighbours, place by time, is also hatched.
DARK, MID = "#262626", "#6b6b6b"
SHARES = {"time": "#e6e6e6", "state": "#262626", "market": "#6b6b6b", "county": "#b3b3b3", "place_by_time": "#8c8c8c"}
DASHED = (0, (3, 2))
PAIR = {"Economic distress": dict(marker="o", face=DARK, ls="-"), "Connectivity": dict(marker="s", face="white", ls=DASHED),
        "Interstate access": dict(marker="s", face="white", ls=DASHED)}


def pair_handles(names):
    """Legend keys that show each series' marker, fill and line style together."""
    return [Line2D([0], [0], color=MID, lw=1.1, ls=PAIR[n]["ls"], marker=PAIR[n]["marker"], markersize=4.2, markerfacecolor=PAIR[n]["face"],
                   markeredgecolor=DARK, markeredgewidth=0.8, label=n) for n in names]
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
# 2026-12-24: no value chosen for hidden counts leads, and one value for every hidden count is the check
CELLS = [("none", "No value chosen"), ("1", "Hidden counts 1"), ("5", "Hidden counts 5"), ("9", "Hidden counts 9")]


PROBLEMS = []


def _segment_hits(xy, inside):
    """True if any segment of the display-space polyline xy passes through the box that inside() tests."""
    t = np.linspace(0, 1, 200)[:, None]
    for p, q in zip(xy[:-1], xy[1:]):
        pts = p + t * (q - p)
        if inside(pts[:, 0], pts[:, 1]).any():
            return True
    return False


def check_legends(fig, name):
    """Record every legend in fig that covers a marker, a line, a bar or any text, measured on the drawn figure
   . The run fails at the end if anything is recorded."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72  # pixels per point
    texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None:
            continue
        x0, y0, x1, y1 = leg.get_window_extent(r).extents
        x0, y0, x1, y1 = x0 + 0.5 * px, y0 + 0.5 * px, x1 - 0.5 * px, y1 - 0.5 * px  # half a point's tolerance
        inside = lambda x, y: (x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)
        hits = set()
        for a in fig.axes:
            for coll in a.collections:
                if isinstance(coll, matplotlib.collections.LineCollection):
                    if any(_segment_hits(coll.get_transform().transform(p.vertices), inside) for p in coll.get_paths()):
                        hits.add("a line")
                    continue
                offs = coll.get_offsets()
                if len(offs):
                    xy = coll.get_offset_transform().transform(offs)
                    s = coll.get_sizes()
                    rad = np.sqrt(np.broadcast_to(s if len(s) else [36.0], (len(xy),))) / 2 * px
                    near = np.hypot(xy[:, 0] - np.clip(xy[:, 0], x0, x1), xy[:, 1] - np.clip(xy[:, 1], y0, y1))
                    if (near < rad).any():
                        hits.add("a marker")
            for ln in a.lines:
                if _segment_hits(ln.get_transform().transform(ln.get_xydata()), inside):
                    hits.add("a line")
            for p in a.patches:
                bx0, by0, bx1, by1 = p.get_window_extent(r).extents
                if bx0 < x1 and bx1 > x0 and by0 < y1 and by1 > y0:
                    hits.add("a bar")
        own = set(leg.get_texts()) | {leg.get_title()}
        for t in texts:
            tx0, ty0, tx1, ty1 = t.get_window_extent(r).extents
            if t not in own and tx0 < x1 and tx1 > x0 and ty0 < y1 and ty1 > y0:
                hits.add(f"the text '{t.get_text()[:40]}'")
        if hits:
            PROBLEMS.append(f"{name}: the legend in '{ax.get_title() or ax.get_title(loc='left')}' covers {', '.join(sorted(hits))}")


def save(fig, d, name):
    check_legends(fig, name)
    fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(d / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure1(o, d):
    v = pd.read_csv(o / "multilevel_us_variance.csv", dtype={"cell": str})
    v = v[(v.panel == "windows") & (v.spec == "base")].set_index("cell")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.6), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.55))
    parts = [("time", "National path"), ("state", "State"), ("market", "Heroin market"), ("county", "County"), ("place_by_time", "Place by time")]
    for i, (c, lab) in enumerate(CELLS):
        left = 0
        for k, name in parts:
            w = v.loc[c, k]
            a.barh(i, w, left=left, color=SHARES[k], hatch="////" if k == "place_by_time" else None, edgecolor="white", linewidth=1, height=0.62,
                   label=name if i == 0 else None)
            if w >= 7:
                a.text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=6.5, color="white" if k in ("state", "market") else INK,
                       bbox=dict(facecolor="white", edgecolor="none", pad=0.4) if k == "place_by_time" else None)
            left += w
    a.set_yticks(range(len(CELLS)), [lab for _, lab in CELLS])
    a.invert_yaxis()
    a.set_xlim(0, 100)
    a.set_xlabel("Share of variance in log death rates (%)")
    a.set_title("A. Where variation in overdose deaths lies, 1999-2019", loc="left")
    a.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.25), handlelength=1, columnspacing=0.9)
    a.tick_params(axis="y", length=0)

    r = pd.read_csv(o / "multilevel_us_removed.csv", dtype={"cell": str})
    r = r[(r.panel == "windows") & (r["from"] == "ctl")].set_index(["cell", "to"])
    y = v_years = pd.read_csv(o / "multilevel_us_variance.csv", dtype={"cell": str})
    y = y[y.panel == "years"].set_index(["cell", "spec"])
    cols = ["Lasting differences\nbetween places", "State-by-year,\nafter fentanyl", "Heroin market\nby year,\nafter fentanyl"]
    vals = {}
    for c, _ in CELLS:
        vals[("Economic distress", c)] = [r.loc[(c, "distress"), "lasting_place"], 100 * (1 - y.loc[(c, "post_distress"), "st.tf"] / y.loc[(c, "post_ctl"), "st.tf"]), 100 * (1 - y.loc[(c, "post_distress"), "market.tf"] / y.loc[(c, "post_ctl"), "market.tf"])]
        vals[("Connectivity", c)] = [r.loc[(c, "connect"), "lasting_place"], 100 * (1 - y.loc[(c, "post_connect"), "st.tf"] / y.loc[(c, "post_ctl"), "st.tf"]), 100 * (1 - y.loc[(c, "post_connect"), "market.tf"] / y.loc[(c, "post_ctl"), "market.tf"])]
    for j, col_ in enumerate(cols):
        for k, pred in enumerate(("Economic distress", "Connectivity")):
            if pred == "Connectivity" and j > 0:   # 2026-11-19: connectivity after arrival is in the Supplement
                continue
            st = PAIR[pred]
            xs = [vals[(pred, c)][j] for c, _ in CELLS]
            yy = j + (k - 0.5) * 0.32 if j == 0 else j      # rows with one block sit beside their label
            b.plot([min(xs), max(xs)], [yy, yy], color=MID, lw=1.3, ls=st["ls"])
            b.scatter(xs[1:], [yy] * (len(xs) - 1), marker=st["marker"], s=7, zorder=3, facecolor=st["face"], edgecolor=DARK, linewidth=0.6)      # hidden counts at 1, 5 and 9
            b.scatter(xs[:1], [yy], marker=st["marker"], s=34, zorder=4, facecolor=st["face"], edgecolor=DARK, linewidth=0.9)                    # no value chosen
    b.axvline(0, color=INK2, lw=0.8)
    b.set_yticks(range(3), cols)
    b.invert_yaxis()
    b.set_xlim(-6, 20)
    b.set_xlabel("Variance removed beyond age, race, size,\nurban class and prescribing (%)")
    b.set_title("B. What economic distress and connectivity explain", loc="left")
    b.legend(handles=pair_handles(("Economic distress", "Connectivity")), frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, handletextpad=0.4, handlelength=2.4)
    b.grid(axis="x", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.tick_params(axis="y", length=0)
    save(fig, d, "Figure_1")


def figure2(o, d):
    s = pd.read_csv(o / "distress_after_supply_results.csv")
    s = s[s.outcome.eq("synthetic") & s.term.isin(["econ_distress", "interstate"])]
    m = pd.read_csv(o / "multilevel_us_coefs.csv", dtype={"cell": str})
    m = m[(m.panel == "years") & m.spec.isin(["post_both", "cal_both"]) & m.term.isin(["distress:post", "interstate:post"])]
    rows = []
    for run, lab in (("half-year clock, net of calendar", "County effects"), ("half-year clock, stacked", "Stacked by arrival cohort")):
        for _, t in s[s.run == run].iterrows():
            rows.append(dict(design=lab, pred="Economic distress" if t.term == "econ_distress" else "Interstate access", hidden=str(t.bound), b=t.b, se=t.se))
    for spec, lab in (("post_both", "Multilevel, no\nyear-specific slopes"), ("cal_both", "Multilevel,\nyear-specific slopes")):
        for _, t in m[m.spec == spec].iterrows():
            if t.cell in ("none", "1", "5", "9"):
                rows.append(dict(design=lab, pred="Economic distress" if t.term.startswith("distress") else "Interstate access", hidden=t.cell, b=t.b, se=t.se))
    q = pd.read_csv(o / "ref_no_fill_bootstrap.csv").query("design == 'paper'").est      # the county design with no value chosen, with the interval of its state bootstrap (code/112, Table S62)
    est = pd.read_csv(o / "ref_no_fill_arrival.csv").query("design == 'paper'").b.iloc[0]
    rows.append(dict(design="County effects", pred="Economic distress", hidden="none", b=est, lo=q.quantile(.025), hi=q.quantile(.975)))
    k = pd.DataFrame(rows)
    k["lo"], k["hi"] = k.lo.fillna(k.b - 1.96 * k.se), k.hi.fillna(k.b + 1.96 * k.se)
    designs = list(dict.fromkeys(k.design))
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    order = {"none": 0, "1": 1, "3": 2, "5": 3, "9": 4}
    for i, dsg in enumerate(designs):
        for p, off in (("Economic distress", 0.0),):   # 2026-11-19: the interstate gradient is in the Supplement
            st = PAIR[p]
            t = k[(k.design == dsg) & (k.pred == p)].sort_values("hidden", key=lambda x: x.map(order))
            n = len(t)
            ys = i + off + np.linspace(-0.2, 0.2, n)
            ax.hlines(ys, t.lo, t.hi, color=MID, lw=0.9, linestyles=[st["ls"]])
            ax.scatter(t.b, ys, marker=st["marker"], s=[26 if h == "none" else 15 for h in t.hidden], zorder=3, facecolor=["white" if h == "none" else st["face"] for h in t.hidden], edgecolor=DARK, linewidth=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(designs)), designs)
    ax.invert_yaxis()
    ax.set_xlabel("Change in the log-rate gradient per SD once fentanyl arrives (95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Synthetic-opioid deaths, US counties", loc="left")
    save(fig, d, "Figure_2")


def figure3(o, d):
    st = pd.read_csv(o / "two_geographies_us_states_hidden1.csv")
    sl = pd.read_csv(o / "scale_ladder_results.csv")
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.45), gridspec_kw=dict(wspace=0.5, width_ratios=[1, 0.8, 1]))
    # B: arrival's and hardship's share between states, pooled and at a fixed span after arrival (code/54)
    fs = pd.read_csv(o / "arrival_fixed_span_2026-11-12.csv")
    fs = fs[fs.test.str.startswith("log rate")]
    fs["span"] = fs.test.str.extract(r"log rate, (.*): on")[0]
    fs["on"] = fs.test.str.extract(r": on (.*)$")[0]
    spans = [("2014-2020 pooled", "2014-2020\npooled"), ("years 1 to 3 after the arrival year", "3 years after\narrival"),
             ("the arrival year and the two before it", "3 years to\narrival"), ("2022-2024, when every state had been reached", "2022-2024")]
    for j, (key, _) in enumerate(spans):
        for k, (on, name) in enumerate((("arrival", "Economic distress"), ("state hardship", "Connectivity"))):   # PAIR styles: filled circle, open square
            v = 100 * fs[(fs.span == key) & (fs.on == on)].est.to_numpy()
            yy = j + (k - 0.5) * 0.3
            b.plot([v.min(), v.max()], [yy, yy], color=MID, lw=1.3, ls=PAIR[name]["ls"])
            b.scatter(v, [yy] * len(v), marker=PAIR[name]["marker"], s=18, zorder=3, facecolor=PAIR[name]["face"], edgecolor=DARK, linewidth=0.8)
    b.set_yticks(range(len(spans)), [lab for _, lab in spans])
    b.invert_yaxis()
    b.set_xlim(-4, 100)
    b.set_xlabel("Variation between states\nexplained (%)")
    b.set_title("B. By span", loc="left")
    b.grid(axis="x", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    b.tick_params(axis="y", length=0)
    hb = pair_handles(("Economic distress", "Connectivity"))
    hb[0].set_label("Arrival")
    hb[1].set_label("State economic distress")
    b.legend(handles=hb, frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.4, -0.3), ncol=1, handletextpad=0.4, handlelength=2.2, borderaxespad=0)
    for ax, x, lab, title in ((a, st.arrival, "Fentanyl arrival (half-year)", "A. States by arrival, pooled"),):
        ax.scatter(x, st.rate_per_100k, s=11, color=DARK, edgecolor="white", linewidth=0.5, zorder=3)
        w = st.py / st.py.mean()
        X = np.column_stack([np.ones(len(st)), x])
        beta = np.linalg.lstsq(X * np.sqrt(w.to_numpy())[:, None], np.log(st.rate_per_100k) * np.sqrt(w), rcond=None)[0]
        xx = np.linspace(x.min(), x.max(), 50)
        ax.plot(xx, np.exp(beta[0] + beta[1] * xx), color=INK2, lw=1)
        ax.set_yscale("log")
        ax.set_xlabel(lab)
        ax.set_title(title, loc="left")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    a.set_ylabel("Fentanyl deaths per 100,000\nper year, 2014-2020 (log scale)")
    for ax in (a,):
        ax.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    k = sl[(sl.controls == "none") & (sl.setting != "Australia")].copy()  # Australia's slope is unweighted, so it has no unit size
    # shape for each group, filled against open, and dark against mid grey
    groups = [("US, all overdoses", DARK, DARK, "o", k.setting.eq("US") & k.outcome.str.contains("all overdoses") & k.outcome.str.contains("hidden at 9")),
              ("US, fentanyl", DARK, DARK, "^", k.setting.eq("US") & k.outcome.str.contains("fentanyl") & k.outcome.str.contains("hidden at 9")),
              ("Britain", "white", DARK, "s", k.setting.isin(["England and Wales", "Scotland"])),
              ("European countries", "white", MID, "D", k.setting.str.startswith("Europe: ") & k.scale.eq("NUTS-2")),
              ("Canadian provinces", MID, MID, "v", k.setting.eq("Canada"))]
    for lab, face, edge, mk, sel in groups:
        t = k[sel]
        c.scatter(t.mean_pop, t.rr, s=14, facecolor=face, edgecolor=edge, linewidth=0.8, marker=mk, label=lab, zorder=3)
    c.axhline(1, color=INK2, lw=0.8)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(4e4, 3e7)
    c.set_ylim(0.3, 2.5)
    c.set_xticks([1e5, 1e6, 1e7], ["100k", "1M", "10M"])
    c.set_yticks([0.4, 0.6, 1, 1.5, 2.2], ["0.4", "0.6", "1", "1.5", "2.2"])
    for ax_ in (c.xaxis, c.yaxis):
        ax_.set_minor_formatter(matplotlib.ticker.NullFormatter())
    c.set_xlabel("Mean population of unit")
    c.set_ylabel("Rate ratio per SD of hardship")
    c.set_title("C. Hardship gradient by unit size", loc="left")
    c.grid(color=GRID, lw=0.6)
    c.set_axisbelow(True)
    # Below the panel, not inside it: inside, it covered the lowest European and Canadian points
    c.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handletextpad=0.2, columnspacing=0.8,
             borderaxespad=0)
    save(fig, d, "Figure_3")


if __name__ == "__main__":
    o, d = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    d.mkdir(parents=True, exist_ok=True)
    figure1(o, d)
    figure2(o, d)
    figure3(o, d)
    if PROBLEMS:
        print("Legend overlaps:\n  " + "\n  ".join(PROBLEMS))
        sys.exit(1)
    print("Legends checked: none covers a marker, line, bar or text")
