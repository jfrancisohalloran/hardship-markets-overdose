"""Supplement Tables S62 to S64, written straight from out_ref/r2 so no number is retyped.

S62, the change in the hardship gradient at arrival without a fill, by design and dating (code/110, code/112); S63, the gradient within
states without a fill (code/110); S64, the states' heroin markets against their region, and arrival's share at other spans (code/110b).
Estimates and counts of states only.

  python3.13 -I code/111_r2_tables.py <paper folder's out_ref> <paper/supplement_tables_l.tex>
"""
import importlib.util
import pathlib
import re
import sys

import pandas as pd

spec = importlib.util.spec_from_file_location("r1_tables", pathlib.Path(__file__).with_name("101_r1_tables.py"))
r1t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1t)
num, table = r1t.num, r1t.table

DATING = [("paper_p1_persist", "1\\% of reports, and the next half-year (the paper's)"), ("p1", "1\\% of reports"), ("p2", "2\\% of reports"), ("p05", "0.5\\% of reports"),
          ("percap_1", "One report per 100,000 residents a half-year"), ("percap_0.5", "Half a report per 100,000 a half-year"), ("hinge", "Hinge in the report series"),
          ("zoorob", "Zoorob's date"), ("annual_frame", "Annual, one report per 100,000 a year"),
          ("deaths_share25", "Death certificates: synthetic opioids 25\\% of drug-named deaths"),
          ("deaths_rate2x", "Death certificates: synthetic-opioid rate doubled, 1 per 100,000 or more"),
          ("deaths_share10", "Death certificates: synthetic opioids 10\\% of drug-named deaths")]


def est(b, se):
    return f"{num(b)} ({se:.2f})"


def arrival(r2):
    a = pd.read_csv(r2 / "own_arrival.csv")
    assert a.groupby("design").b.agg(lambda x: x.max() - x.min()).max() < 1e-4   # the two starting values reach one estimate
    b = pd.read_csv(r2 / "no_fill_bootstrap.csv")
    n = b.groupby("design").est.count()
    assert n.nunique() == 1
    q = b.groupby("design").est.quantile([.025, .975]).unstack()
    z = pd.read_csv(r2 / "own_datings.csv").set_index(["dating", "design"])
    assert set(z.index.get_level_values(0)) == {k for k, _ in DATING}
    a = a[a.start == 1].set_index("design")
    rows = [["The paper's dates, state bootstrap interval"] + [f"{num(a.loc[d, 'b'])} ({num(q.loc[d, .025])} to {num(q.loc[d, .975])})" for d in ("paper", "added")]]
    # 2026-12-23: the same with each state-year's expected hidden counts held to the state's published total (code/116)
    t = pd.read_csv(r2.parent / "strengthen" / "r3_arrival_totals.csv")
    t = t[t.hidden == "totals"].set_index("design")
    assert (t.draws >= 990).all(), t.draws.tolist()
    rows += [["The paper's dates, hidden counts matched to state totals, state bootstrap interval"] + [f"{num(t.loc[d, 'b'])} ({num(t.loc[d, 'lo'])} to {num(t.loc[d, 'hi'])})" for d in ("paper", "added")], "MID"]
    for i, (k, lab) in enumerate(DATING):
        if k == "deaths_share25":
            rows.append("MID")
        rows.append([lab] + [est(z.loc[(k, d), "b"], z.loc[(k, d), "se_clustered"]) + ("$^*$" if z.loc[(k, d), "b"] > 1.96 * z.loc[(k, d), "se_clustered"] else "") for d in ("paper", "added")])
    return table("The change in the hardship gradient at arrival when no value is chosen for hidden counts (log rate per SD).", "tab:s_nofill", "P{7.6cm}rr",
                 "Arrival date & County effects & With added terms", rows,
                 "Poisson models of county synthetic-opioid deaths, 2010--2020, in which a hidden count enters the likelihood as the probability of a number from 1 to 9. County effects: county, state-by-year and "
                 "urban-by-year effects and year-specific slopes. Added terms: urban share, density and prescribing also shift at arrival. Matched to state totals: each state-year's expected hidden counts are moved together until they sum to the state's published total less its counties shown "
                 "(Table~\\ref{tab:s_event_hidden}). First two rows: 95\\% percentile intervals from "
                 f"{int(n.iloc[0]):,} bootstrap draws that resample states. Other rows: standard errors clustered by state, which treat the expected hidden counts as data and so are too small. $^*$ positive, with a 95\\% interval that excludes zero.")


def within(r2):
    c = pd.read_csv(r2 / "own_within.csv")
    w = pd.read_csv(r2 / "own_by_window.csv").set_index(["window", "controls"])
    rows = []
    for oc, lab in (("all overdoses, windows 1999-2019", "All overdoses, 1999--2019"), ("synthetic opioids, years 2014-2020", "Synthetic opioids, 2014--2020")):
        g = c[c.outcome == oc].set_index("controls")
        rows.append([lab] + [x for k in ("none", "controls") for x in (est(g.loc[k, "pooled_b"], g.loc[k, "pooled_se"]), f"{int(g.loc[k, 'positive'])} of {int(g.loc[k, 'states'])}")])
    rows.append("MID")
    for y in sorted(w.index.get_level_values(0).unique()):
        rows.append([f"All overdoses, {y}--{y + 2}"] + [x for k in ("none", "controls") for x in (est(w.loc[(y, k), "b"], w.loc[(y, k), "se"]), "--")])
    return table("The hardship gradient within states when no value is chosen for hidden counts (log rate per SD), and the number of states where it is positive.", "tab:s_nofill_within", "lrrrr",
                 "Outcome and years & \\multicolumn{2}{c}{Without controls} & \\multicolumn{2}{c}{With controls} \\\\ & Gradient (SE) & Positive in & Gradient (SE) & Positive in", rows,
                 "Poisson models with state-by-period effects and log person-years as offset, in which a hidden count enters the likelihood as the probability of a number from 1 to 9. Gradient: over all counties, within "
                 "states. Positive in: states with a positive gradient of their own, among those with ten or more counties. Controls: age 65 and over, white share, population and its square, prescribing and urban class, each by period. Standard errors are clustered by state; they treat the expected hidden counts as data and so are too small.")


def east_west(r2):
    z = pd.read_csv(r2 / "own_between.csv")
    diff = z[z.item == "units where the two differ"].iloc[0]
    assert diff.est == 0
    east = int(re.search(r"eastern units (\d+)", diff.note).group(1))
    a, b = (z[z.part == f"hidden {h}"].set_index("item") for h in (1, 9))
    assert (a.est - b.est).abs().max() < 5e-4   # the same at either hidden value
    lab = [("years 1-3: white-powder flag (reproduces code/54)", "White-powder heroin market, the states east of the Mississippi"), ("years 1-3: nine Census divisions", "Nine Census divisions"),
           ("years 1-3: divisions and flag", "Census divisions and white-powder market"), ("years 1-3: South American share, all states with 20+ records", "South American share of heroin samples, all states with 20 or more samples"),
           ("years 1-3: South American share, East, 20+ records", "\\quad states east of the Mississippi"), ("years 1-3: South American share, West, 20+ records", "\\quad states west of it")]
    share = lambda x: "$<$1" if x < .01 else f"{100 * x:.0f}"
    rows = [[t, "1 to 3", str(int(a.loc[k, "n"])), share(a.loc[k, "est"]), "--"] for k, t in lab] + ["MID"]
    adj = [100 * (1 - (1 - a.loc[lab[i][0], "est"]) * 48 / (48 - k)) for i, k in ((1, 8), (0, 1))]      # 49 units; eight terms for the divisions and one for the market
    for lo, hi in ((1, 1), (1, 2), (1, 3), (2, 4)):
        r = a.loc[f"arrival's share, years {lo} to {hi} after the arrival year"]
        rows.append(["Date of fentanyl's arrival", "1" if lo == hi else f"{lo} to {hi}", str(int(r.n)), f"{100 * r.est:.0f}", re.search(r"([\d.]+) times", r.note).group(1)])
    return table("The share of the differences between states in fentanyl death rates after arrival that region, heroin market and the arrival date explain (\\%).", "tab:s_eastwest", "llrrr",
                 "Predictor & Years after arrival & States & $R^2$ & Rate ratio per year earlier", rows,
                 f"Weighted least squares of log rates. The white-powder markets are the {east} units east of the Mississippi in every case, so the first row is also the difference between East and West. South American "
                 "share: of origin-coded heroin samples, 1998--2007, in states with 20 or more. The figures are the same with hidden counts at 1 and at 9. "
                 f"The nine divisions use eight terms and the market type one. Adjusted for the number of terms, they explain {adj[0]:.0f} and {adj[1]:.0f}\\%. Each division lies wholly on one side of the Mississippi, so the market type adds nothing to them.")


def main(ref, tex):
    r2 = pathlib.Path(ref) / "r2"
    pathlib.Path(tex).write_text("% Written by code/111_r2_tables.py from out_ref/r2; do not edit by hand.\n\n" + "\n".join([arrival(r2), within(r2), east_west(r2)]))
    print("tables: 3")


if __name__ == "__main__":
    main(*sys.argv[1:3])
