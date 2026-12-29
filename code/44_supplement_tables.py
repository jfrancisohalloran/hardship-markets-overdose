"""Tables for the online supplementary material, written straight from the saved results so no number is retyped.

Model estimates and rates only; no death counts. Output: LaTeX tables that paper/supplement.tex inputs.

  python code/44_supplement_tables.py <out dir> <tex out>
"""
import pathlib
import re
import sys

import numpy as np
import pandas as pd

# 2026-12-24: the multilevel models lead with no value chosen for a hidden count, from code/118-120; one value for every hidden
# count is the check, and the imputed columns are gone, since three rounds of imputation had not settled (code/122, Table S68).
CELLS = ["none", "1", "5", "9"]
HEAD = "No value & Hidden 1 & 5 & 9"
NOVAL = "No value: a hidden count enters the likelihood as a number from 1 to 9, with no value chosen."
BOUNDS_AR = ["1", "9", "lo", "hi"]
CELL_LAB = {"none": "No value", "1": "1", "5": "5", "9": "9"}
OWN_SE = "Standard errors in parentheses are the model's own and are smaller than those from resampling states (Table~\\ref{tab:s_period})."
NC = "North Carolina's 2023 deaths are too low (Section~\\ref{sec:late})"


def esc(s):
    return str(s).replace("\\", "/").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#").replace("^", "\\^{}")


def num(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{abs(x):.{d}f}"
    return f"$-${s}" if x < 0 and float(s) else s      # the sign follows the printed digits


def signs(s):
    """Text saved with plain hyphens: a minus sign before a number, an en dash between two, and R2 with its superscript."""
    s = re.sub(r"(?<=\d)-(?=\d)", "--", s)
    s = re.sub(r"(?<![\w-])-(?=[\d.])", "$-$", s)
    return re.sub(r"\bR2\b", "$R^2$", s)


def bse(b, se, d=2):
    return f"{num(b, d)} ({num(se, d)})"


FIT = {"tab:s_shares", "tab:s_arrival", "tab:s_shapley", "tab:s_plants", "tab:s_medicaid", "tab:s_index2010_arrival", "tab:s_staggered", "tab:s_ma", "tab:s_rfill", "tab:s_stride"}


def table(caption, label, cols, header, rows, note=None, long=False, size="\\footnotesize"):
    out = []
    if long:
        out += [f"{{{size}", f"\\begin{{longtable}}{{{cols}}}", f"\\caption{{{caption}}}\\label{{{label}}}\\\\", "\\toprule", header + " \\\\", "\\midrule", "\\endfirsthead",
                "\\toprule", header + " \\\\", "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
        out += [(" & ".join(r) + " \\\\") if r != "MID" else "\\midrule" for r in rows]
        out += ["\\end{longtable}"]
        if note:
            out += [f"\\vspace{{-8pt}}\\noindent {note}\\par\\vspace{{12pt}}"]      # nearer to its own table than to the next caption
        out += ["}", ""]
    else:
        fit = label in FIT   # tables wider than the text block are scaled to it
        out += ["\\begin{table}[H]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}", ("\\resizebox{\\textwidth}{!}{" if fit else "") + f"\\begin{{tabular}}{{{cols}}}", "\\toprule", header + " \\\\", "\\midrule"]
        out += [(" & ".join(r) + " \\\\") if r != "MID" else "\\midrule" for r in rows]
        out += ["\\bottomrule", "\\end{tabular}" + ("}" if fit else "")]
        if note:
            out += [f"\\par\\vspace{{0.3em}}\\begin{{minipage}}{{0.95\\textwidth}}\\footnotesize {note}\\end{{minipage}}"]
        out += ["\\end{table}", ""]
    return "\n".join(out)


def variance(o):
    v = pd.read_csv(o / "multilevel_us_variance.csv", dtype={"cell": str})
    w = v[v.panel == "windows"].set_index(["cell", "spec"])
    rows, keys = [], ("time", "state", "market", "county", "state_time", "market_time", "county_time", "lasting_place", "place_by_time")
    bs = pd.read_csv(o / "no_value_boot.csv").set_index("part")
    draws = int(bs.draws.min())
    for c in CELLS:
        r = w.loc[(c, "base")]
        rows.append([CELL_LAB[c]] + [num(r[k], 1) for k in keys])
        if c == "none":
            assert max(abs(bs.value[k] - r[k]) for k in keys) < .1
            rows.append(["\\quad 95\\% interval"] + [f"{num(bs.lo[k], 1)}--{num(bs.hi[k], 1)}" for k in keys])
    t1 = table("Shares of variance in log overdose death rates (\\%), US counties, seven three-year windows, 1999--2019, from the cross-classified model with no predictors.",
               "tab:s_shares", "lrrrrrrrrr", "Hidden counts & Time & State & Market & County & State $\\times$ time & Market $\\times$ time & County $\\times$ time & Lasting & Place $\\times$ time",
               rows, "Lasting = state + market + county; place $\\times$ time = the three terms by window. " + NOVAL + f" 1, 5 and 9: every hidden count set to that number. The intervals come from {draws:,} replicates that resample states." + placebo_note(o), size="\\scriptsize")
    r = pd.read_csv(o / "multilevel_us_removed.csv", dtype={"cell": str})
    r = r[(r.panel == "windows")].set_index(["cell", "from", "to"])
    rows, lv = [], w["var_lasting"]

    def row(lab, x, k):
        """One estimate for each treatment of hidden counts, with the interval of the first after it."""
        assert abs(x[0] - bs.value[k]) < .15, (lab, x[0], bs.value[k])
        return [lab, num(x[0], 1), f"{num(bs.lo[k], 1)} to {num(bs.hi[k], 1)}"] + [num(v_, 1) for v_ in x[1:]]
    rows.append(row("Controls (age, race, size, urban class, prescribing)", [100 * (1 - lv[c, "ctl"] / lv[c, "base"]) for c in CELLS], "controls_lasting"))
    for to, lab, bk in (("distress", "Economic distress", "distress_lasting"), ("connect", "Connectivity (interstate, mail)", "connect_lasting"), ("early", "Earlier deaths", "early_lasting"), ("all", "All three", "all_lasting")):
        rows.append(row(lab, [r.loc[(c, "ctl", to), "lasting_place"] for c in CELLS], bk))
    rows += ["MID", row("Economic distress, \\% of all lasting variance", [100 * (lv[c, "ctl"] - lv[c, "distress"]) / lv[c, "base"] for c in CELLS], "distress_of_all_lasting")]
    # version 63: where that share lies, and the share of the differences among counties of one state and market
    for lab, k, bk in (("\\quad of which between states, points", "st", "distress_of_all_at_state"), ("\\quad of which between counties of a state and market, points", "fips", "distress_of_all_at_county")):
        rows.append(row(lab, [100 * (w.loc[(c, "ctl"), k] - w.loc[(c, "distress"), k]) / lv[c, "base"] for c in CELLS], bk))
    rows += [row("Economic distress, \\% of the county variance the controls leave", [100 * (1 - w.loc[(c, "distress"), "fips"] / w.loc[(c, "ctl"), "fips"]) for c in CELLS], "distress_of_county"), "MID"]
    for to, lab, bk in (("distress_t", "Economic distress by window", "distress_t_place_time"), ("connect_t", "Connectivity by window", "connect_t_place_time"), ("both_t", "Both by window", "both_t_place_time")):
        rows.append(row(lab + ", place $\\times$ time", [r.loc[(c, "ctl_t", to), "place_by_time"] for c in CELLS], bk))
    t2 = table("Variance removed (\\%) when each predictor is added. Upper rows: lasting differences between places, beyond the controls (the controls row is relative to the model with no predictors). Middle rows: the variance economic distress removes beyond the controls, as a share of the lasting variance in the model with no predictors, with the parts of it that lie between states and between counties, and as a share of the county variance that the controls leave. Lower rows: place $\\times$ time variance, when each predictor is allowed to vary by window.",
               "tab:s_removed", "lrrrrr", "Added & No value & 95\\% interval & Hidden 1 & 5 & 9", rows,
               "A negative value means a larger component. " + NOVAL + " Intervals as in Table~\\ref{tab:s_shares}. Earlier deaths are 1985--1998 overdose deaths, with their hidden counts set to 1 or 9 in those two columns and, in the others, the mean of the two standardized log rates.", size="\\scriptsize")
    y = v[v.panel == "years"].set_index(["cell", "spec"])
    rows = []
    # 2026-11-19: once code/63's calendar fits are in the years variance table, the calendar-slope rows are measured
    # against cal_ctl, which has the calendar slopes too; until then the single cal_both row is measured against post_ctl and says so.
    has_cal = all((c, "cal_ctl") in y.index for c in CELLS)
    specs = [("post_distress", "Economic distress $\\times$ after arrival", "post_ctl"), ("post_connect", "Connectivity $\\times$ after arrival", "post_ctl"), ("post_both", "Both", "post_ctl")]
    specs += ([("cal_distress", "Economic distress $\\times$ after arrival, with year-specific slopes", "cal_ctl"), ("cal_connect", "Connectivity $\\times$ after arrival, with year-specific slopes", "cal_ctl"),
               ("cal_both", "Both, with year-specific slopes", "cal_ctl")] if has_cal else [("cal_both", "Both, with year-specific slopes, against a model without them", "post_ctl")])
    for spec, lab, base in specs:
        cells = []
        for c in CELLS:
            for k in ("st.tf", "market.tf"):
                cells.append(num(100 * (1 - y.loc[(c, spec), k] / y.loc[(c, base), k]), 1))
        rows.append([lab] + cells)
    t3 = table("Change after arrival: variance removed (\\%) from state-by-year and market-by-year departures in synthetic-opioid deaths, 2010--2020, relative to a model in which the controls interact with the share of each year that follows arrival" + (". The rows with year-specific slopes are relative to that model with the slopes added." if has_cal else ". The last row adds year-specific slopes as well, so it also counts what those slopes remove."),
               "tab:s_timing", "P{6.2cm}rrrrrrrr", "Added & \\multicolumn{2}{c}{No value} & \\multicolumn{2}{c}{Hidden 1} & \\multicolumn{2}{c}{5} & \\multicolumn{2}{c}{9} \\\\ & State & Market & State & Market & State & Market & State & Market", rows, "A negative value means a larger component. " + NOVAL)
    return t1 + t2 + t3


def levels(o):
    s = pd.read_csv(o / "multilevel_us_split_levels.csv", dtype={"bound": str})
    s = s[(s.panel == "windows") & (s.era == "all")]
    rows = []
    for ctl, lab in (("none", "No controls"), ("ctl", "Controls")):
        for term, tl in (("d_county", "County, gap from its zone"), ("d_zone", "Zone, gap from its state"), ("d_state", "State")):
            k = s[(s.controls == ctl) & (s.term == term)].set_index("bound")
            rows.append([lab if term == "d_county" else "", tl] + [bse(k.loc[b, "b"], k.loc[b, "se"]) for b in CELLS])
    t1 = table("Economic distress at each level: county economic distress split into its gap from the commuting zone, the zone's gap from the state, and the state's level, in the same units (log rate per SD), all overdoses, 1999--2019.",
               "tab:s_levels", "llrrrr", "& Level & " + HEAD, rows,
               "Random intercepts for state, zone and county, with state and county also by window. " + NOVAL + " " + OWN_SE)
    p = pd.read_csv(o / "multilevel_us_by_period.csv", dtype={"bound": str}).drop_duplicates(["bound", "window"]).set_index(["bound", "window"])
    iv = pd.read_csv(o / "ref_slopes.csv", index_col="window")      # the same models on resampled states (code/122)
    windows = sorted(p.index.get_level_values("window").unique())
    span = lambda k: f"{num(iv.lo[k])} to {num(iv.hi[k])}"
    assert max(abs(iv.value[str(w)] - p.distress["none", w]) for w in windows) < .002
    est = lambda b, w: bse(p.distress[b, w], p.se[b, w])
    rows = [[f"{w}--{str(w + 2)[2:]}", est("none", w), span(str(w))] + [est(b, w) for b in CELLS[1:]] for w in windows] + ["MID"]
    for a, lab in ((1999, "1999--01 to 2017--19"), (2005, "2005--07 to 2017--19")):
        rows.append([f"Change, {lab}"] + [num(p.distress["none", 2017] - p.distress["none", a]), span(f"{a} to 2017")] + [num(p.distress[b, 2017] - p.distress[b, a]) for b in CELLS[1:]])
    t2 = table("Economic distress coefficient by window (log rate per SD), with the controls, from separate cross-classified models of each three-year window, and its change.",
               "tab:s_period", "lrrrrr", "Window & No value & 95\\% interval & Hidden 1 & 5 & 9", rows,
               NOVAL + f" The intervals come from {int(iv.draws.min()):,} replicates that resample states. The standard errors in parentheses are the model's own and are smaller.")
    return t1 + t2


def arrival(o):
    s = pd.read_csv(o / "distress_after_supply_results.csv", dtype={"bound": str})
    m = pd.read_csv(o / "multilevel_us_coefs.csv", dtype={"cell": str})
    rows = []
    for oc in ("synthetic", "heroin", "prescription"):
        # 2026-11-15: the half-year dates lead; the stacked design and the interaction were rerun on them (code/55)
        runs = [("half-year clock, net of calendar", "Half-year dates")] + ([("half-year clock, stacked", "Half-year dates, stacked")] if oc == "synthetic" else []) + [("arrival, net of calendar", "Older annual dates")]
        for run, lab in runs:
            for term, tl in (("econ_distress", "Distress"), ("interstate", "Interstate")):
                k = s[(s.run == run) & (s.outcome == oc) & (s.term == term)].set_index("bound")
                rows.append([oc.capitalize() if (run == runs[0][0] and term == "econ_distress") else "", lab if term == "econ_distress" else "", tl] + [bse(k.loc[b, "b"], k.loc[b, "se"]) if b in k.index else "--" for b in ("1", "3", "5", "9")])
            rows[-2:] = [r[:3] + ["--"] + r[3:] for r in rows[-2:]]
        if oc == "synthetic":
            k = s[(s.run == "half-year clock, distress by connectivity") & (s.outcome == oc) & (s.term == "distress by interstate")].set_index("bound")
            rows.append(["", "Half-year dates, interaction", "Distress $\\times$ interstate", "--"] + [bse(k.loc[b, "b"], k.loc[b, "se"]) if b in k.index else "--" for b in ("1", "3", "5", "9")])
            for spec, lab in (("post_both", "Multilevel, no year-specific slopes"), ("cal_both", "Multilevel, year-specific slopes")):
                for term, tl in (("distress:post", "Distress"), ("interstate:post", "Interstate")):
                    k = m[(m.panel == "years") & (m.spec == spec) & (m.term == term)].set_index("cell")
                    rows.append(["", lab if term.startswith("distress") else "", tl] + [bse(k.loc[c, "b"], k.loc[c, "se"]) if c in k.index else "--" for c in ("none", "1", "3", "5", "9")])
            for run, lab in (("corner: hidden 1 before arrival, 9 after", "Hidden 1, then 9, older dates"), ("corner: hidden 9 before arrival, 1 after", "Hidden 9, then 1, older dates")):
                for term, tl in (("econ_distress", "Distress"), ("interstate", "Interstate")):
                    k = s[(s.run == run) & (s.term == term)]
                    rows.append(["", lab if term == "econ_distress" else "", tl, "", bse(k.b.iloc[0], k.se.iloc[0]), "", "", ""])
            # 2026-11-19: the same corners on the half-year dates, county and stacked designs
            if (o / "ref_corners_halfyear.csv").exists():
                hc = pd.read_csv(o / "ref_corners_halfyear.csv")
                for a_, b_ in ((1, 9), (9, 1)):
                    for des, dl in (("net of calendar", ""), ("stacked", ", stacked")):
                        run = f"half-year dates, hidden {a_} before and {b_} after, {des}"
                        for term, tl in (("hardship", "Distress"), ("interstate", "Interstate")):
                            k = hc[(hc.run == run) & (hc.term == term)]
                            rows.append(["", (f"Hidden {a_}, then {b_}, half-year" if not dl else "Same, stacked") if term == "hardship" else "", tl, "", bse(k.b.iloc[0], k.se.iloc[0]), "", "", ""])
            for term, tl in (("econ_distress", "Distress"), ("interstate", "Interstate")):
                k = s[(s.run == "clean counts, arrival net of calendar") & (s.term == term)].set_index("bound")
                rows.append(["", "Six states' own counts" if term == "econ_distress" else "", tl, "", bse(k.loc["lo", "b"], k.loc["lo", "se"]), bse(k.loc["hi", "b"], k.loc["hi", "se"]), "", ""])
            rows.append("MID")
    return table("Change in the economic distress and interstate-access gradients (log rate per SD) when fentanyl arrived in the state, by outcome and design.",
                 "tab:s_arrival", "lP{3.2cm}lrrrrr", "Outcome & Design & Gradient & No value & Hidden 1 & 3 & 5 & 9", rows,
                 "County designs: Poisson models with county, state-by-year and urban-class-by-year effects and errors clustered by state. Each except the interaction adds year-specific slopes on economic distress, interstate access, prescribing, urban share and density, so its changes are net of the gradients' national paths. Stacked: each cohort of states is compared with states reached two or more years later. Half-year dates: the first of two consecutive half-years with fentanyl at 1\\% of the state's reports of the 50 drugs reported most often nationally. Older annual dates: the first year with one fentanyl report per 100,000 residents. The multilevel rows use the half-year dates and enter the two terms together, where model 6 of Table~4 in the article enters distress alone and gives " + num(m[(m.panel == "years") & (m.cell == "none") & (m.spec == "post_distress") & (m.term == "distress:post")].b.iloc[0]) + ". Without year-specific slopes their changes are not net of the national paths. The standard errors of the multilevel rows are the model's own and are smaller than those from resampling states (Table~\\ref{tab:s_period}). " + NOVAL + " The county-effects design with no value chosen is in Table~\\ref{tab:s_nofill}. Hidden 1, then 9: hidden counts at 1 before arrival and at 9 after, one estimate in the column headed Hidden 1. Six states' own counts: fentanyl deaths in the counties of Kentucky, Maryland, Minnesota, Tennessee, Virginia and Wisconsin from the states' own publications, with the half-year dates, the county-effects design without urban class and errors clustered by county. Kentucky and Wisconsin publish a range for about a third of county-years, and its lower and upper ends are in the columns headed Hidden 1 and 3. Heroin and prescription deaths are not clean comparisons after 2016, when many also involve fentanyl.",
                 size="\\scriptsize")


def race(o):
    w = pd.read_csv(o / "within_race_results.csv")
    w = w[w.spec == "base"]
    rows = []
    for g, gl in (("nhwhite", "Non-Hispanic white"), ("nhblack", "Non-Hispanic Black")):
        for part, pl in (("level 1999_2007", "Level, 1999--2007"), ("level 2008_2013", "Level, 2008--2013"), ("level 2014_2020", "Level, 2014--2020"), ("rise 1999_2007 to 2008_2013", "Change into 2008--2013"), ("rise 2008_2013 to 2014_2020", "Change into 2014--2020")):
            for term, tl in (("econ_distress", "Economic distress"), ("interstate", "Interstate")):
                k = w[(w.group == g) & (w.part == part) & (w.term == term)].set_index("bound")
                if len(k) == 0:
                    continue
                rows.append([gl if (part.startswith("level 1999") and term == "econ_distress") else "", pl if term == "econ_distress" else "", tl] + [bse(k.loc[b, "b"], k.loc[b, "se"]) + ("$^*$" if k.loc[b, "p"] < .05 else "") for b in (1, 3, 9)])
        rows.append("MID")
    rows = rows[:-1]
    t1 = table("Within racial groups: overdose deaths of each group on county economic distress (log rate per SD), with each group's own deaths and population.",
               "tab:s_race", "lllrrr", "Group & Part & Term & Hidden 1 & 3 & 9", rows, "Poisson models with interstate access, nearness to a mail facility, prescribing, urban share and density. Levels add state and urban-class effects. Changes add county, state-by-period and urban-class-by-period effects, and each predictor interacts with the later period. $^*$ $p<.05$, errors clustered by state. Counties without a death among Black residents are 45--59\\% of all, by period. Economic distress describes the whole county.")
    a = pd.read_csv(o / "age_race_check_results.csv", dtype={"bound": str})
    DATA = {"national, state effects": "National, 2010--2021", "six states, no suppression": "Six states' own counts, 2021--2023", "six states, without five largest by deaths": "Six states, without the five counties with most deaths"}
    SPEC = {"no age or race at all": "No age or race", "model's controls": "The model's controls", "+ Black, Hispanic": "+ Black and Hispanic shares", "+ ages 25-54": "+ ages 25--54", "+ all": "+ all three",
            "+ all, with 65+": "+ all three, with 65+"}
    rows = []
    for data in a.data.unique():
        for oc in a.outcome.unique():
            k = a[(a.data == data) & (a.outcome == oc)]
            if len(k) == 0:
                continue
            for spec in k.spec.unique():
                kk = k[k.spec == spec].set_index("bound")
                first_of_data = oc == a[a.data == data].outcome.iloc[0] and spec == k.spec.iloc[0]
                rows.append([DATA[data] if first_of_data else "", esc(oc).capitalize() if spec == k.spec.iloc[0] else "", SPEC[spec]] + [bse(kk.loc[b, "distress"], kk.loc[b, "se"]) if b in kk.index else "--" for b in BOUNDS_AR])
    t2 = table("Age and race composition and the economic distress gradient: economic distress coefficient (log rate per SD) as age and race shares are added.",
               "tab:s_agerace", "P{3.8cm}ll" + "r" * len(BOUNDS_AR), "Data & Outcome & Controls & Hidden 1 & Hidden 9 & Lower & Upper", rows,
               "Poisson models of deaths summed over the years shown. National: state effects, errors clustered by state, and as the model's controls the shares aged 65 and over and non-Hispanic white, prescribing, urban class, and log population with its square and cube. Six states: the counts of Kentucky, Maryland, Minnesota, Tennessee, Virginia and Wisconsin, with state effects, robust errors, and as the model's controls interstate access, nearness to a mail facility, prescribing, urban share, density and log population. Where a state publishes a range, Lower and Upper use its two ends.", long=True, size="\\scriptsize")
    return t1 + t2


def geographies(o):
    g = pd.read_csv(o / "two_geographies_results.csv")
    rows = [[esc(r.part), signs(esc(r.test.replace("distress", "hardship"))), str(int(r.n)), num(r.est, 2), num(r.se, 2) if not np.isnan(r.se) else "--", signs(esc(str(r.extra).replace("za ", "earlier arrival ").replace("zx ", "hardship ").replace("distressed", "deprived")))] for r in g.itertuples()]
    ew = pd.read_csv(o / "europe_distress_results.csv")
    ew = ew[(ew["sample"] == "all") & (ew.outcome == "TOXICO") & (ew.measure == "distress")].iloc[0]
    rows.append(["Europe", "pooled hardship, country effects: other tests", str(int(ew.regions)), num(ew.b, 2), num(ew.se, 2), f"cluster p {ew.p:.4f}; wild bootstrap p {ew.p_wild:.2f}; jackknife p {ew.p_jackknife:.3f}"])
    t1 = table("Between and within markets: US state fentanyl deaths on arrival and hardship, Canada's provinces, and Europe's capital regions.", "tab:s_geo", "P{2.2cm}P{5.2cm}rrrP{4.6cm}", "Setting & Test & $n$ & Estimate & SE & Detail", rows,
               "US: pseudo-Poisson regressions of state fentanyl death rates on how early fentanyl arrived (standardized half-year date) and on population-weighted state economic distress; $R^2$ of log rates from weighted least squares. State rates are summed from the counties, with hidden counts at the value shown, so the shares differ slightly from those of Table~\\ref{tab:s_fixedspan}, which uses state totals. Europe: country slopes pooled by DerSimonian--Laird random effects, for 21 countries, since Ireland has only two regions without its capital; ``capital'' is the region holding the capital city.",
               long=True, size="\\scriptsize")
    c = pd.read_csv(o / "two_geographies_results_europe_countries.csv")
    e = pd.read_csv(o / "europe_distress_results_by_country.csv")
    e = e[e.outcome == "TOXICO"].set_index("cc")
    rows = []
    for r in c.itertuples():
        rows.append([r.cc, str(int(r.regions)), esc(str(r.hub_name).split(" (")[0])[:28], num(r.hub_distress, 2), num(r.hub_rate_ratio, 2), bse(r.b, r.se), bse(r.b_without_hub, r.se_without_hub) if not np.isnan(r.b_without_hub) else "--",
                     num(e.loc[r.cc, "rr"], 2) if r.cc in e.index else "--"])
    t2 = table("European countries: drug-dependence deaths, 2011--2023, on regional hardship within each country (log rate per SD), with and without the capital region.",
               "tab:s_europe", "lrlrrrrr", "Country & Regions & Capital region & Capital hardship & Capital rate ratio & All regions & Without capital & Rate ratio", rows,
               "Capital hardship is in SD within the country. Capital rate ratio: the capital's death rate over the rest of the country's. With three or four regions the standard errors are not reliable, so no rate ratio is given.",
               long=True, size="\\scriptsize\\setlength{\\tabcolsep}{2.5pt}")
    return t1 + t2


def rel_abs(o):
    r = pd.read_csv(o / "relative_absolute_results.csv")
    rows = []
    for s_ in r.setting.unique():
        k = r[r.setting == s_]
        for x in k.itertuples():
            lab = "US" if s_.startswith("US") else "England and Wales"
            rows.append([lab if x.Index == k.index[0] else "", signs(x.period), str(x.hidden) if x.hidden else "--", num(x.rate_all, 1), num(x.q1, 1), num(x.q5, 1), num(x.ratio_q5_q1, 2), num(x.diff_q5_q1, 1), bse(x.slope, x.se), bse(x.abs_slope, x.abs_se)])
        rows.append("MID")
    # 2026-12-23: the absolute slope within states or regions, from code/43
    return table("Relative and absolute gaps over time, without controls: death rates per 100,000 per year by quintile of hardship, the ratio and difference between the most and least deprived fifths, and the relative and absolute slopes within states or regions.",
                 "tab:s_relabs", "llrrrrrrrr", "Setting & Period & Hidden & All & Q1 & Q5 & Q5/Q1 & Q5$-$Q1 & Slope (SE) & Absolute slope (SE)", rows[:-1],
                 "US: all overdoses, counties; England and Wales: deaths involving any opiate, local authorities. Slope: log rate per SD of hardship. Absolute slope: deaths per 100,000 a year per SD of hardship, by weighted least squares with population weights. "
                 "In the US the absolute slope grew 2.7 times between the first and last periods with hidden counts at 1 and 1.4 times with them at 9, while the overall rate grew 3.6 and 2.9 times.", long=True)


def settings(o):
    e = pd.read_csv(o / "england_wales_results.csv")
    rows = []
    for run, lab in (("distress alone", "England and Wales: hardship alone"), ("distress, controls", "With age, ethnicity and size"), ("distress, controls, region", "With controls, within region"), ("distress, controls, force", "With controls, within police force")):
        k = e[(e.run == run) & (e.term == "distress")].set_index("window")
        rows.append([lab] + [f"{num(k.loc[w, 'rr'], 2)} ({num(k.loc[w, 'se'], 2)})" if w in k.index else "--" for w in ("1993-2000", "2001-2007", "2008-2013", "2014-2020")])
    t1 = table("England and Wales: deaths involving any opiate, 331 local authorities, on 2001 hardship. Rate ratio per SD (SE of the log coefficient).",
               "tab:s_ew", "lrrrr", "Model & 1993--2000 & 2001--2007 & 2008--2013 & 2014--2020", rows, "Hardship is standardized across the 331 authorities. Table~\\ref{tab:s_ladder} standardizes it within regions, where it varies less, so its ratios are smaller. Errors clustered by police force, with a $G/(G-1)$ correction.")
    s = pd.read_csv(o / "other_settings_distress_results.csv")
    rows = []
    for r in s.itertuples():
        if r.setting.startswith("Scotland") or r.setting.startswith("England"):
            rows.append([signs(esc(r.setting)), signs(r.period), str(r.units), f"{num(r.rr, 2)} ({num(r.se, 2)})", f"{num(r.rr_with_2000_04, 2)} ({num(r.se_with, 2)})" if not np.isnan(r.rr_with_2000_04) else "--", num(r.spearman, 2) if not np.isnan(r.spearman) else "--"])
        else:
            rows.append([signs(esc(r.setting)), signs(r.period), str(r.units), "--", "--", f"{num(r.spearman, 2)} ($p$ = {num(r.perm_p, 2)})"])
    t2 = table("Scotland, Canada and Australia: rate ratio per SD of hardship, and rank correlations where units are few.",
               "tab:s_other", "P{5.2cm}lrrrr", "Setting & Period & Units & Rate ratio (SE) & With 2000--04 deaths & Rank correlation", rows,
               "Scotland: drug use deaths by council area, Annual Population Survey hardship. Canada and Australia: permutation $p$ is the share of permutations at or above the observed correlation, so values near 1 mean a strongly negative correlation."
               + canada_yearly(o),
               long=True, size="\\scriptsize")
    return t1 + t2


def ladder(o):
    k = pd.read_csv(o / "scale_ladder_results.csv")
    k = k[k.controls.isin(["none", "yes"])]
    # NRS renamed drug misuse deaths drug use deaths in its 2025 edition, with the same counts; the saved ladder keeps the old label.
    def deaths(r):
        """The outcome without its value for hidden counts, and that value; the United Kingdom's regions end in 2018."""
        x, _, h = r.outcome.replace("drug misuse", "drug use").partition(", hidden at ")
        return [signs(esc(x.replace("2011-2023", "2011-2018") if r.setting == "Europe: UK" else x)), h or "--"]
    rows = [[esc(r.setting)] + deaths(r) + [signs(esc(r.scale.replace("drug market", "heroin market"))), esc(r.controls), f"{int(r.units):,}", f"{r.mean_pop / 1e3:,.0f}" if r.mean_pop > 10 else "--", num(r.rr, 2), num(r.se, 2)] for r in k.itertuples()]
    t1 = table("The hardship link at every unit size each setting allows: Poisson rate ratio per SD of hardship within the parent units, with population weights.",
               "tab:s_ladder", "P{2.6cm}P{3.9cm}R{0.9cm}P{2.7cm}lrR{1.3cm}R{0.9cm}r", "Setting & Deaths & Hidden & Units & Controls & $n$ & Mean pop. (000s) & Rate ratio & SE", rows,
               "Each row standardizes hardship by its spread among that row's units within their parent units, so a standard deviation differs between rows. Standard errors are of the log coefficient. Units that are alone in their state or police force are left out: one US county, three commuting zones and one authority. Countries of Europe have rows of their own where they have five or more regions, and the rows for all countries use all 22, with the United Kingdom through 2018. Hidden: the value given to hidden US counts. Scotland has 29 councils here, against 31 elsewhere, because these rows use the published rate for 2015--2019, which is withheld for Na h-Eileanan Siar and Shetland (\\texttt{code/59\\_scotland\\_councils.py}). Controls: US, share 65+, non-Hispanic white share and log prescribing; England and Wales, age and ethnicity shares; both with log population and its square. Australia's estimate is unweighted, so its mean population is left blank.",
               long=True, size="\\scriptsize")
    mt = pd.read_csv(o / "scale_ladder_results_meta.csv")
    rows = [[esc(r.set), str(int(r.settings)), str(int(r.positive)), num(r.rr, 3), num(r.se, 3), num(r.tau, 3), f"{num(r.pi_lo, 2)}--{num(r.pi_hi, 2)}", num(r.share_new_setting_negative, 2), num(r.i2, 2)] for r in mt.itertuples()]
    ms = pd.read_csv(o / "multilevel_settings.csv").drop_duplicates("sample")
    rows.append("MID")
    rows += [[f"One-stage multilevel: {esc(r.sample)}", "--", "--", num(np.exp(r.mean_slope), 3), num(r.se, 3), num(r.slope_sd, 3), "--", "--", "--"] for r in ms.itertuples()]
    t2 = table("Across settings at each one's finest scale: random-effects mean (rate ratio), between-setting SD ($\\tau$), 95\\% prediction interval for a new setting, and the expected share of new settings below 1.",
               "tab:s_meta", "P{4.6cm}rrrrrrrr", "Set & Settings & Positive & Mean & SE & $\\tau$ & Prediction interval & New $<1$ & $I^2$", rows,
               "The settings are the US, England and Wales, Scotland, Canada's provinces and the 18 other European countries with five or more regions. One-stage rows: Poisson multilevel model with a random hardship slope by setting, so regions are weighted equally rather than by precision; they add Finland, Ireland and Slovakia, with three or four regions each.", size="\\scriptsize")
    return t1 + t2


def history(o):
    p = pd.read_csv(o / "place_history_results.csv")
    rows = []
    WITHIN = {"region": "Within region", "force": "Within police force", "county history": "Within state, the county's earlier deaths", "commuting zone history": "Within state, its zone's earlier deaths"}
    later = lambda t: re.sub(r"later bound (\d), history bound (\d)", r"2010--2021, hidden at \1; earlier at \2", t).replace("-20", "--20").replace("---", "--")
    wide = p[p.corr_hi - p.corr_lo > .5]      # the correction leaves too little variation
    assert len(wide) == 2 and set(wide.setting) == {"US"} and set(wide.fe) == {"county history"} and wide.later.str.endswith("history bound 9").all()
    for r in p.itertuples():
        if r.Index == 0 or r.setting != p.setting[r.Index - 1]:
            rows += (["MID"] if rows else []) + [[f"\\multicolumn{{8}}{{l}}{{{'United States' if r.setting == 'US' else r.setting}}}"]]
        rows.append(["\\quad " + WITHIN[r.fe], later(r.later), num(r.none, 2), num(r.lag, 2), num(r.corr, 2), f"{num(r.corr_lo, 2)} to {num(r.corr_hi, 2)}", num(r.hist, 2), num(r.corr_hist, 2)])
    t1 = table("Earlier deaths: the economic distress coefficient (log rate per SD) without earlier deaths, with earlier deaths as a covariate, and corrected for noise in earlier deaths (control function); and the earlier-deaths coefficient.",
               "tab:s_history", "P{4.0cm}P{3.2cm}" + "R{1.2cm}" * 3 + "R{1.9cm}" + "R{1.2cm}" * 2, "Comparison & Later deaths & None & With earlier & Corrected & 95\\% interval & Earlier & Earlier, corrected", rows,
               "Hardship is standardized across the 331 authorities of England and Wales and the 3,055 US counties. The first three columns of estimates are hardship's coefficient, with its interval after correction, and the last two that of the log rate of earlier deaths. England and Wales: earlier deaths are 1993--2000 opiate deaths. US: earlier deaths are 1985--1998 overdose deaths in the county or in its commuting zone. The correction (a control function) measures earlier deaths by the second part of those years, 1997--2000 or 1995--1998, with the first part, 1993--1996 or 1985--1994, as its instrument, and adds the residual of that first stage to the model. In the two US rows with a county's own earlier deaths and their hidden counts at 9, it leaves too little variation, so those estimates are not informative.",
               long=True, size="\\scriptsize")
    w = pd.read_csv(o / "place_history_results_worlds.csv")
    rows = [[num(r.lasting, 2), esc(r.world), num(r.truth_direct, 2), num(r.no_control, 2), num(r.with_history, 2), num(r.corrected, 2), num(r.history_coef, 2)] for r in w.itertuples()]
    seen = p[(p.setting == "England and Wales") & (p.fe == "region") & (p.later == "2014-2020")].iloc[0]
    near = w[(w.lasting == .5) & (w.world == "no direct effect")].iloc[0]
    t2 = table("Simulated England and Wales: how the history test behaves when the true direct effect of hardship and the share of 1990s variation that lasts are known.",
               "tab:s_worlds", "lP{3cm}rrrrr", "Share lasting & Simulation & True direct & No control & With history & Corrected & History coef.", rows,
               f"Observed within regions for 2014--2020 (Table~\\ref{{tab:s_history}}): {num(seen.none)} without history, {num(seen.lag)} with history and {num(seen['corr'])} after correction. These lie between the simulations without a direct effect in which .35 and .50 of the 1990s variation lasts, so they do not show that hardship acts directly. The observed coefficient of earlier deaths, {num(seen['hist'])}, is close to that of the second of those simulations, {num(near.history_coef)}.", size="\\scriptsize")
    return t1 + t2


def blows(o):
    p = pd.read_csv(o / "plant_loss_results.csv")
    rows = []
    JOBS = {"midpoint": "withheld jobs at the midpoint", "floor": "withheld jobs at the floor", "ceiling": "withheld jobs at the ceiling", "withheld as zero": "withheld jobs as zero"}

    def lab(run):
        what, change = run.removeprefix("continuous, ").split(" (per SD): ")
        what = "Loss of large-plant jobs" if what.startswith("large-plant") else "Manufacturing job loss, " + JOBS[what.split("withheld at ")[1]]
        return what + (": change after" if change == "later change" else ": change before")
    for run in sorted((x for x in p.run.unique() if x.startswith("continuous")), key=lambda x: "large-plant" in x):      # job loss first, then large plants
        k = p[p.run == run].set_index("bound")
        rows.append([lab(run)] + [bse(k.loc[b, "b"], k.loc[b, "se"]) + f" [{num(k.loc[b, 'p'], 3)}]" for b in (1, 5, 9)])
    rows.append("MID")
    for run, when in (("after, windows 1-3, 2005-2011 events", "after"), ("before: reference vs prior window", "before")):
        for thr in (0.01, 0.02):
            k = p[(p.run == run) & (p.thr == thr)].set_index("bound")
            if len(k):
                rows.append([esc(f"Sudden loss of large-plant jobs, {thr:.0%} or more of employment: change {when}")] + [bse(k.loc[b, "b"], k.loc[b, "se"]) + f" [{num(k.loc[b, 'p'], 3)}]" if b in k.index else "--" for b in (1, 5, 9)])
    t1 = table("Manufacturing job loss and overdose deaths across commuting zones: the change in the log death rate after and before the loss, per SD of job loss (upper rows) or per event (lower rows).",
               "tab:s_plants", "P{8.6cm}rrr", "Measure & Hidden 1 & 5 & 9", rows,
               "Standard errors in parentheses and one-sided $p$, for a rise in deaths, in brackets, from sign flips over states. Jobs come from County Business Patterns, as a share of employment in 2000, and those it withholds are set within their "
               "size class or to zero. Upper rows: jobs lost between 2002--2004 and 2011--2013; the change after runs from 2002--2004 to the mean of 2011--2019, and the change before from 1999--2001 to 2002--2004. Lower rows: zones whose jobs in "
               "plants of 500 or more workers fell that far in one three-year window from 2005 to 2013, against zones with such plants and no such fall; the change after is the mean of the window of the fall and the two after it, less the window before the fall, and the change before is that window less the one "
               "before it. All rows are weighted by population, with census-division effects and the controls of Table~\\ref{tab:s_trade}.", size="\\scriptsize")
    t = pd.read_csv(o / "trade_shock_results.csv")
    rows = [[str(r.suppressed_as), bse(r.T1_rf, r.T1_se) + f" [{num(r.T1_p, 3)}]", num(r.F, 1), bse(r.T2_rf, r.T2_se) + f" [{num(r.T2_p, 3)}]", bse(r.PRE_rf, r.PRE_se) + f" [{num(r.PRE_p, 3)}]", bse(r.T3_rf, r.T3_se) + f" [{num(r.T3_p, 3)}]"] for r in t.itertuples()]
    mix = pd.read_csv(o / "trade_followup_results.csv").set_index("suppressed_as").A1_p      # code/25: the same estimate, tested as Adao, Kolesar and Morales propose
    t2 = table("Import competition from China and overdose deaths across commuting zones: the log death rate per \\$1,000 of Autor, Dorn and Hanson's instrument for imports per worker.",
               "tab:s_trade", "lrrrrr", "Hidden & 2010--2021 & First-stage $F$ & 2010--2021, within markets & 1999--2001 & Change & Reading".replace(" & Reading", ""), rows,
               "Standard errors in parentheses and one-sided $p$, for more deaths, in brackets, from sign flips over states. The instrument is the growth of Chinese imports per worker to other high-income countries, 2000--2007. All columns have "
               "census-division effects, except that the third has effects for the 22 heroin markets. Change: from 1999--2001 to 2010--2021. Controls: Autor, Dorn and Hanson's for 2000 (manufacturing, college, foreign-born, female employment, routine "
               "work and offshorability), the shares aged 65 and over and non-Hispanic white, prescribing, and log population with its square and cube. Zones are weighted by population. "
               f"With the inference of \\citet{{adao2019}}, which lets zones with a similar mix of industries share shocks, the one-sided $p$ for 2010--2021 is {num(mix[1], 3)}, {num(mix[5], 3)} and {num(mix[9], 3)} with hidden counts at 1, 5 and 9.", size="\\scriptsize")
    m = pd.read_csv(o / "medicaid_results.csv")
    rows = []
    for run, term, lab in (("average effect of expansion", "ex", "Average effect of expansion"), ("by distress", "ex:econ_distress", "Expansion $\\times$ economic distress"), ("by distress and uninsurance", "ex:ui13", "Expansion $\\times$ 2013 uninsurance"), ("average effect, within division", "ex", "Average effect, within census division")):
        for oc in ("all_overdose", "synthetic"):
            k = m[(m.run == run) & (m.term == term) & (m.outcome == oc)].set_index("bound")
            if len(k):
                rows.append([lab if oc == "all_overdose" else "", esc(oc.replace("_", " "))] + [bse(k.loc[b, "b"], k.loc[b, "se"]) + f" [{num(k.loc[b, 'p'], 3)}]" if b in k.index else "--" for b in (1, 3, 5, 9)])
    early = m[(m.run == "2014 expanders, average by year") & (m.outcome == "all_overdose") & (m.term == "year::2010:tr")].b.abs()      # 2010 against 2013, so the sign turns
    assert len(early) == 4 and (m[(m.run == "2014 expanders, average by year") & (m.outcome == "all_overdose") & (m.term == "year::2010:tr")].b < 0).all()
    t3 = table("Medicaid expansion: county overdose deaths, state expansion dates (KFF), county and year effects.",
               "tab:s_medicaid", "P{4.2cm}lrrrr", "Term & Outcome & Hidden 1 & 3 & 5 & 9", rows,
               "Standard errors in parentheses, clustered by state, and two-sided $p$ in brackets. All rows have county and urban-class-by-year effects and year-specific slopes on economic distress, interstate access, prescribing, urban share and density. The average effect adds year effects, or division-by-year effects in the last rows, and the interactions add state-by-year effects. "
               f"From 2010 to 2013, all overdose deaths had already risen by {num(early.min())} to {num(early.max())} log points more in the states that expanded in 2014 than in the states without expansion, with the five early expanders left out, so the average effect is descriptive.", size="\\scriptsize")
    return t1 + t2 + t3


def urban(o):
    u = pd.read_csv(o / "urban_check_results.csv")
    bounds = [b for b in sorted(u.bound.dropna().unique())]
    RUN = {"synthetic": "All counties", "synthetic, with size": "All counties, with size", "nothing hidden": "Counties with no hidden count", "nothing hidden, with size": "Counties with no hidden count, with size"}
    rows = []
    for run in u.run.unique():
        for oc in u[u.run == run].outcome.unique():
            k = u[(u.run == run) & (u.outcome == oc)]
            for term in ("econ_distress", "urban", "interstate"):
                kk = k[k.term == term].set_index("bound")
                if len(kk):
                    nh = kk[kk.index.isna()]
                    rows.append([RUN[run] if term == "econ_distress" else "", {"synthetic": "Synthetic opioids", "all_overdose": "All overdoses"}[oc] if term == "econ_distress" else "", {"econ_distress": "Distress", "urban": "Urban share", "interstate": "Interstate"}.get(term, esc(term))] + [bse(kk.loc[b, "b"], kk.loc[b, "se"]) if b in kk.index else "--" for b in bounds] + [bse(nh.b.iloc[0], nh.se.iloc[0]) if len(nh) else "--"])
    return table("The change after arrival in the gradients of economic distress, urban share and interstate access, with and without population size, and among counties with no hidden count (log rate per SD).",
                 "tab:s_urban", "P{3.4cm}P{2.3cm}l" + "r" * (len(bounds) + 1), "Run & Outcome & Term & " + " & ".join(f"Hidden {b:.0f}" for b in bounds) + " & Nothing hidden", rows,
                 "Poisson models of county-years, 2010--2020, with county, state-by-year and urban-class-by-year effects and errors clustered by state. Each predictor, with nearness to a mail facility, prescribing and density, interacts with arrival by the older annual dates. There are no year-specific slopes, so the changes are not net of the gradients' national paths. With size: log population, and among all counties its square, also interact with arrival.", long=True, size="\\scriptsize")


def market(o):
    d = pd.read_csv(o / "market_distress_results.csv")
    rows = [[str(r.suppressed_as), bse(r.D1_beta, r.D1_se) + f" [{num(r.D1_p, 4)}]", bse(r.D0_beta, r.D0_se), bse(r.M1_beta, r.M1_se) + f" [{num(r.M1_p, 3)}]", num(r.M2_p, 3), f"{num(r.A, 2)} ({num(r.A_lo, 2)} to {num(r.A_hi, 2)})", num(r.A_placebo_pct, 2)] for r in d.itertuples()]
    return table("Market supply test: all overdose deaths of 2010--2021 together, US counties. D1, economic distress within heroin market (wild score bootstrap over states); D0, economic distress within state only; M1, the market's 2000--2003 heroin-supply score within state (permutation); M2, real market catchments against placebo catchments; A, the share of the economic distress coefficient that market effects remove.",
                 "tab:s_market", "lrrrrrr", "Hidden & D1 & D0 & M1 & M2, $p$ & A (90\\% interval) & A, share of placebos below", rows,
                 "Poisson models with standard errors in parentheses, clustered by state, and one-sided $p$ in brackets. Controls: the shares aged 65 and over and non-Hispanic white, prescribing, urban class, log population with its square and cube, and in D1, D0 and M1 travel time to the market's city. A comes with its interval from resampled states and the share of placebo catchments that remove less. Economic distress keeps its gradient within markets, and neither the supply score nor the catchments explain deaths beyond chance.", size="\\scriptsize")


def index2010(o):
    """Hardship measured in 2000 and in 2008-2012."""
    g = pd.read_csv(o / "index_2010_gradients.csv")
    ix = g[g.outcome == "indices"].set_index("measure").b
    cell = lambda k, b: bse(k[k.hidden == b].b.iloc[0], k[k.hidden == b].se.iloc[0]) if (k.hidden == b).any() else "--"
    meas = [("2000 index", "2000"), ("2010 index", "2008--2012"), ("2000 index, change held", "2000, change held"), ("change 2000 to 2010, 2000 index held", "Change, 2000 held")]
    rows = []
    for oc, lab in (("all overdoses, 2010-2020", "All overdoses, 2010--2020"), ("fentanyl, 2014-2020", "Fentanyl, 2014--2020")):
        for ctl, cl in (("none", "No"), ("yes", "Yes")):
            for i, (m, ml) in enumerate(meas):
                k = g[(g.outcome == oc) & (g.controls == ctl) & (g.measure == m)]
                rows.append([lab if (ctl == "none" and i == 0) else "", cl if i == 0 else "", ml, cell(k, 1), cell(k, 9)])
        rows.append("MID")
    wins = [w for w in dict.fromkeys(g.outcome) if w.startswith("all overdoses, ") and w != "all overdoses, 2010-2020"]
    for w in wins:
        for ctl, cl in (("none", "No"), ("yes", "Yes")):
            for i, (m, ml) in enumerate(meas[:2]):
                k = g[(g.outcome == w) & (g.controls == ctl) & (g.measure == m)]
                rows.append([("All overdoses, " + w.split(", ")[1].replace("-", "--")) if (ctl == "none" and i == 0) else "", cl if i == 0 else "", ml, cell(k, 1), cell(k, 9)])
    moved = f"{ix['share of counties whose within-state rank moved by more than a fifth']:.0%}".replace("%", "\\%")
    t1 = table("The county economic distress gradient within states, with economic distress measured in 2000 and in 2008--2012: log rate per SD of economic distress within the state (SE). Poisson models with state effects and population weights; errors clustered by state.",
               "tab:s_index2010", "lllrr", "Deaths & Controls & Economic distress index & Hidden 1 & Hidden 9", rows,
               "The 2008--2012 index rebuilds the 2000 index's six parts from the 2008--2012 American Community Survey and SAIPE 2010 for the same 3,055 counties, in the same way. "
               f"It correlates {num(ix['correlation, all counties'])} with the 2000 index across counties and {num(ix['correlation within states'])} within states, and "
               f"{moved} of counties moved by more than a fifth of their state's ranking. Change is the 2008--2012 index minus the 2000 index, both standardized. "
               "Controls: share aged 65 and over, non-Hispanic white share, prescribing, and log population with its square. "
               "A hidden count has one value for all the years together, against one for each year in Tables~\\ref{tab:s_onecontrol} and~\\ref{tab:s_zones}.", long=True)
    a = pd.read_csv(o / "index_2010_arrival.csv", dtype={"index": str, "bound": str})
    # 2026-11-19: the stacked and interaction rows on the half-year dates, when present
    ref = o / "ref_index_2010_arrival_halfyear.csv"
    half = ref.exists()
    if half:
        h = pd.read_csv(ref, dtype={"index": str, "bound": str})
        a = pd.concat([a, h[h.run != "half-year dates, net of calendar"]])
    runs = [("arrival, net of calendar", "Annual arrival"), ("half-year clock, net of calendar", "Half-year arrival")]
    runs += ([("half-year dates, stacked", "Half-year, stacked"), ("half-year dates, hardship by interstate", "Half-year, economic distress $\\times$ interstate")] if half else
             [("stacked on not-yet-arrived states", "Stacked"), ("hardship by connectivity", "Annual, economic distress $\\times$ interstate")])
    rows = []
    for run, lab in runs:
        term = "hardship by interstate" if "by" in run and "interstate" in run or run == "hardship by connectivity" else "hardship"
        for ix_, il in (("2000", "2000"), ("2010", "2008--2012")):
            k = a[(a.run == run) & (a["index"] == ix_) & (a.term == term)].set_index("bound")
            rows.append([lab if ix_ == "2000" else "", il] + [bse(k.loc[b, "b"], k.loc[b, "se"]) if b in k.index else "--" for b in ("1", "3", "5", "9")])
    t2 = table("Change in the economic distress gradient of synthetic-opioid deaths (log rate per SD) when fentanyl arrived in the state, with economic distress measured in 2000 and in 2008--2012. The designs and controls of Table~\\ref{tab:s_arrival}.",
               "tab:s_index2010_arrival", "llrrrr", "Design & Economic distress index & Hidden 1 & 3 & 5 & 9", rows,
               ("The rows for 2000 reproduce Table~\\ref{tab:s_arrival}. " if half else "The annual-arrival and half-year rows for 2000 reproduce Table~\\ref{tab:s_arrival}; the stacked and interaction rows use the older annual dates, so they differ from its half-year rows. ")
               + "The interaction row gives economic distress by interstate access after arrival.")
    m = pd.read_csv(o / "index_2010_multilevel.csv", dtype={"index": str, "cell": str})
    if (o / "ref_index_2010_multilevel.csv").exists():   # departures after arrival on the half-year years panel
        y = pd.read_csv(o / "ref_index_2010_multilevel.csv", dtype={"index": str, "cell": str})
        m = pd.concat([m[m.panel != "years"], y])
    rows = []
    for part, lab in (("lasting differences between places", "Lasting differences between places"), ("state by year after arrival", "State-by-year departures after arrival"),
                      ("market by year after arrival", "Market-by-year departures after arrival")):
        for ix_, il in (("2000", "2000"), ("2010", "2008--2012")):
            k = m[(m.part == part) & (m["index"] == ix_)].set_index("cell")
            rows.append([lab if ix_ == "2000" else "", il] + [num(k.loc[c, "removed"], 0) if c in k.index else "--" for c in CELLS])
    t3 = table("Variance removed by economic distress beyond the controls (\\%), with economic distress measured in 2000 and in 2008--2012. Cross-classified Poisson models as in Tables~\\ref{tab:s_removed} and~\\ref{tab:s_timing}: lasting differences from the seven windows, departures after arrival from synthetic-opioid deaths by year.",
               "tab:s_index2010_multilevel", "llrrrr", "Component & Economic distress index & " + HEAD, rows,
               "For departures after arrival, the 2008--2012 index replaces the 2000 index in both its main effect and its post-arrival term, and the comparison is with the controls model with the same index. A negative value means a larger component. "
               + "Departures after arrival use the half-year dates. " + NOVAL)
    return "\n".join([t1, t2, t3])


def canada_yearly(o):
    """2026-11-27: the yearly range of Canada's rank correlation of hardship with deaths, quoted in the main text."""
    c = pd.read_csv(o / "canada_supply_spread_results.csv").rank_distress_deaths
    return f" Year by year in {2019}--{2024}, Canada's correlation ran from {num(c.max())} to {num(c.min())}."


def powder_unweighted(o):
    """2026-11-27: the East term over years 1 to 3 without population weights (code/86)."""
    f = o / "ref_j_powder_unweighted.csv"
    if not f.exists():
        return ""
    k = pd.read_csv(f)
    k = k[(k.hidden == 1) & (k.weights == "unweighted")].set_index(["model", "term"])
    e, a = k.loc[("powder market alone", "white")], k.loc[("arrival alone", "arrival")]
    return (f" The models weight states by population. Without weights, over years 1 to 3, East was {num(e.b)} log points higher (95\\% interval {num(e.lo)} to {num(e.hi)}; "
            f"$R^2$ {100 * e.r2:.0f}\\%) and arrival explained {100 * a.r2:.0f}\\%.")


def fixed_span(o):
    """Arrival's share between states, pooled and at a fixed span after each state's own arrival (code/54)."""
    import re
    f = pd.read_csv(o / "arrival_fixed_span_2026-11-12.csv")
    f = f[f.test.str.startswith("log rate")]
    f["span"] = f.test.str.extract(r"log rate, (.*): on")[0]
    f["on"] = f.test.str.extract(r": on (.*)$")[0]
    rows = []
    for span in dict.fromkeys(f.span):
        k = f[f.span == span].set_index(["on", "hidden"])
        times = [re.search(r"([0-9.]+) times", k.loc[("arrival", b), "note"]).group(1) for b in (1, 9)]
        rows.append([signs(esc((span[0].upper() + span[1:]).replace("2014-2020 pooled", "2014--2020")))] + [num(100 * k.loc[("arrival", b), "est"], 0) for b in (1, 9)] + times
                    + [num(100 * k.loc[("state hardship", b), "est"], 0) for b in (1, 9)])
    return table("Between states: the share of the variation in log fentanyl death rates that arrival and state economic distress explain (\\%), for 2014--2020 and for the same number of years after each state's own arrival.",
                 "tab:s_fixedspan", "P{5.6cm}" + "R{1.3cm}" * 6,
                 "Rate measured over & \\multicolumn{2}{c}{Arrival, $R^2$} & \\multicolumn{2}{c}{Rate per year earlier} & \\multicolumn{2}{c}{Economic distress, $R^2$} \\\\ & Hidden 1 & 9 & 1 & 9 & 1 & 9", rows,
                 "The 48 contiguous states and the District of Columbia, weighted by population. Deaths with a drug-poisoning underlying cause and T40.4 among the multiple causes, by state and year: 1999--2020 from the Multiple Cause of Death file, and 2021--2024 from the final data of the 2018--2024 file. " + NC + "; without that state no share for 2022--2024 moves by more than .3 points. For a state whose arrival falls in year $Y$, years 1 to $k$ are the calendar years $Y+1$ to $Y+k$. Hidden counts of 1--9 are set to 1 or to 9.",
                 size="\\scriptsize")


def review_checks(o):
    """Checks the cross-paper review of 2026-11-13 asked for: the fixed span without uncertain dates and with the eastern heroin market (code/54), and Europe by period (code/30)."""
    import re
    f = pd.read_csv(o / "arrival_fixed_span_2026-11-12.csv")
    f = f[f.test.str.startswith("check")]
    rows = []
    for key, lab in (("2014-2020 pooled", "2014--2020"), ("years 1 to 3 after the arrival year", "Years 1 to 3 after the arrival year"), ("2022-2024, when every state had been reached", "2022--2024")):
        k = f[f.test.str.contains(key, regex=False)]
        def cell(what, pat=None):
            v = k[k.test.str.endswith(what)].sort_values("hidden")
            if pat is None:
                return " to ".join(dict.fromkeys(num(100 * x, 0) for x in sorted(v.est)))
            return " to ".join(dict.fromkeys(sorted(re.search(pat, n).group(1).replace("+", "") for n in v.note)))
        rows.append([lab, cell("without four states with uncertain dates"), cell("on eastern powder market"), cell("on eastern powder market", r"([+-][0-9.]+) log"),
                     cell("on arrival and eastern powder market", r"([0-9.]+) times")])
    t1 = table("Between states, two checks: arrival's share without the four states whose arrival dates are least certain, and the eastern powder-heroin markets over each set of years.",
               "tab:s_review", "P{5.2cm}P{2.6cm}P{2.2cm}P{2.4cm}P{2.6cm}",
               "Rate measured over & Arrival, $R^2$ (\\%), 45 states & East, $R^2$ (\\%) & East, log points & Rate per year earlier, with East", rows,
               "Where the estimates with hidden counts at 1 and at 9 differ, both are given. The four states are Nevada, North Dakota, South Dakota and Utah, whose arrival dates have a bootstrap SD above a year. East marks the states whose heroin markets sold white powder, all of them east of the Mississippi. Models as in Table~\\ref{tab:s_fixedspan}." + powder_unweighted(o),
               size="\\scriptsize")
    e = pd.read_csv(o / "europe_distress_results.csv")
    e = e[(e["sample"] == "all") & (e.outcome == "TOXICO") & (e.measure == "distress")]
    rows = [[r.period.replace("-", "--"), str(int(r.regions)), str(int(r.countries)), bse(r.b, r.se), num(100 * (r.rr - 1), 0)] for r in e.itertuples()]
    t2 = table("Europe by period: drug-dependence deaths on regional hardship within countries (log rate per SD).", "tab:s_europe_period", "lrrrr",
               "Years & Regions & Countries & Coefficient (SE) & \\% per SD", rows, "The 22 countries of Table~\\ref{tab:s_europe}. The last period lacks the 41 regions of the United Kingdom, whose figures end in 2018, and four regions of Norway, whose figures end in 2018 with a change of boundaries.", size="\\scriptsize")
    return t1 + t2


def noeffect(o):
    """What filling hidden counts alone does to the change at arrival (code/55, 100 simulated worlds with no change)."""
    z = pd.read_csv(o / "noeffect_sim_summary.csv").set_index(["design", "fill", "term"])
    cell = lambda d, f, t: f"{num(z.loc[(d, f, t), 'mean'], 2)} ({num(z.loc[(d, f, t), 'q05'], 2)} to {num(z.loc[(d, f, t), 'q95'], 2)})"
    rows = [["Nothing hidden" if f == 0 else str(f)] + [cell(d, f, t) for d in ("half-year", "annual") for t in ("hardship", "interstate")] for f in (0, 1, 3, 5, 9)]
    return table("The effect of filling in hidden counts: the change in each gradient at arrival (log rate per SD) in 100 simulations in which the gradient stayed the same, mean and 5th to 95th percentile.",
                 "tab:s_noeffect", "lrrrr", "Hidden counts set to & \\multicolumn{2}{c}{Half-year dates} & \\multicolumn{2}{c}{Older annual dates} \\\\ & Economic distress & Interstate & Economic distress & Interstate", rows,
                 "Deaths were drawn from the county model of Table~\\ref{tab:s_arrival} with its terms at arrival removed and hidden counts at 3; counts of 1--9 were then hidden and filled in, and the model refitted.",
                 size="\\scriptsize")


def noeffect_designs(o):
    """2026-11-19: every design of change at arrival against its own no-effect worlds.
    Each cell gives the observed change and, below it, the 5th to 95th percentile of 100 worlds with no change; an asterisk marks an
    observed change outside that band, the rule shared with the companion county study."""
    # 2026-12-02: the 1,000 worlds replace the first 100
    f = o / "ref_noeffect_all_designs_summary_1000.csv"
    if not f.exists():
        f = o / "ref_noeffect_all_designs_summary.csv"
    if not f.exists():
        return ""
    z = pd.read_csv(f, dtype={"fill": str})
    nw = int(z.worlds.min())
    assert nw == int(z.worlds.max())
    z["design"] = z.design.str.strip()
    s = pd.read_csv(o / "distress_after_supply_results.csv", dtype={"bound": str})
    m = pd.read_csv(o / "multilevel_us_coefs.csv", dtype={"cell": str})
    obs = {}
    for run, des in (("half-year clock, net of calendar", "net of calendar"), ("half-year clock, stacked", "stacked"), ("half-year clock, distress by connectivity", "hardship by interstate")):
        for term, t in (("econ_distress", "hardship"), ("interstate", "interstate"), ("distress by interstate", "hardship_by_interstate")):
            for _, r in s[(s.run == run) & (s.outcome == "synthetic") & (s.term == term)].iterrows():
                obs[(des, r.bound, t)] = r.b
    for spec, des in (("post_both", "multilevel, no calendar slopes"), ("cal_both", "multilevel, calendar slopes")):
        for term, t in (("distress:post", "hardship"), ("interstate:post", "interstate")):
            for _, r in m[(m.panel == "years") & (m.spec == spec) & (m.term == term)].iterrows():
                obs[(des, r.cell, t)] = r.b
    z["design"] = z.design.str.replace(r"\s+", " ", regex=True)
    nv = pd.read_csv(o / "no_value_null.csv")      # the multilevel models with no value chosen, on their own data sets without a change (code/119, code/120)
    nv = nv.assign(design=nv.spec.map({"post_both": "multilevel, no calendar slopes", "cal_both": "multilevel, calendar slopes"}), term=nv.term.map({"distress:post": "hardship", "interstate:post": "interstate"}), fill="none").dropna(subset="term")
    z, n0 = pd.concat([z, nv]), int(nv.worlds.min())
    shift = nv[nv.design == "multilevel, no calendar slopes"].set_index("term")
    rows, fills = [], ("none", "1", "3", "5", "9")
    for des, dl in (("net of calendar", "County effects"), ("stacked", "Stacked"), ("hardship by interstate", "Interaction"),
                    ("multilevel, no calendar slopes", "Multilevel, no year-specific slopes"), ("multilevel, calendar slopes", "Multilevel, year-specific slopes")):
        if rows:
            rows.append("MID")
        rows.append([f"\\multicolumn{{6}}{{l}}{{{dl}}}"])
        for t, tl in ((("hardship_by_interstate", "Distress $\\times$ interstate"),) if des == "hardship by interstate" else (("hardship", "Distress"), ("interstate", "Interstate"))):
            seen, span, beyond = [], [], []
            for fl in fills:
                k = z[(z.design == des) & (z.fill == fl) & (z.term == t)]
                if k.empty or (des, fl, t) not in obs:
                    for x in (seen, span, beyond):
                        x.append("--")
                    continue
                b, lo, hi = obs[(des, fl, t)], k.q05.iloc[0], k.q95.iloc[0]
                seen.append(f"{num(b, 2)}{'$^*$' if b < lo or b > hi else ''}")
                span.append(f"{num(lo, 2)} to {num(hi, 2)}")
                beyond.append(num(b - k["mean"].iloc[0], 2))
            rows += [["\\quad " + tl + ", observed change"] + seen, ["\\quad \\quad simulated range"] + span]
            if t == "hardship":      # 2026-12-24: what is left of the change once the simulations' mean is taken off
                rows.append(["\\quad \\quad observed less the simulations' mean"] + beyond)
    return table(f"The change at arrival in each design against simulations without a change, half-year dates, synthetic-opioid deaths (log rate per SD): the observed change, and the 5th to 95th percentile of the changes in the simulations, {nw:,} for each value of hidden counts and {n0} with no value chosen.",
                 "tab:s_noeffect_designs", "lrrrrr", "Design and gradient & No value & Hidden 1 & 3 & 5 & 9", rows,
                 "$^*$ outside the simulated range. Stacked: the design stacked by arrival cohort. Interaction: the county-effects design with economic distress by interstate access and no year-specific slopes. Deaths were simulated from the county-effects design for the first three designs, and from the multilevel model without year-specific slopes for the other two, each without its terms at arrival. In a design without year-specific slopes, an asterisk can also mark a change shared by the whole country. The simulations' mean comes mostly from the treatment of hidden counts, and Table~\\ref{tab:s_addterms} uses 1,000 simulations of its own. " + NOVAL + f" In the multilevel model without year-specific slopes, the simulated changes in the distress gradient then average {num(shift['mean']['hardship'])}, and {num(shift.seen['hardship'])} when every simulated count is seen.",
                 size="\\scriptsize")


def division(o):
    """2026-11-19: a Census-division intercept beside state and market."""
    f = o / "ref_division_variance.csv"
    if not f.exists():
        return ""
    d = pd.read_csv(f, dtype={"cell": str}).pivot_table(index=["panel", "cell", "spec"], columns="term", values="value")
    v = pd.read_csv(o / "multilevel_us_variance.csv", dtype={"cell": str}).set_index(["panel", "cell", "spec"])
    tot = lambda r: r[["time", "st", "market", "fips", "division", "st:tf", "market:tf", "fips:tf", "division:tf"]].sum()
    rows = []
    for panel, spec0, spec1, lab in (("windows", "base", "base_div", "All overdoses, windows, no predictors"), ("windows", "ctl", "ctl_div", "All overdoses, windows, controls"),
                                     ("years", "post_ctl", "post_ctl_div", "Synthetic opioids, years, controls after arrival")):
        for k, kl, k0 in (("division", "Division", None), ("st", "State", "state"), ("market", "Market", "market"), ("division:tf", "Division $\\times$ time", None),
                          ("st:tf", "State $\\times$ time", "state_time"), ("market:tf", "Market $\\times$ time", "market_time")):
            cells = []
            for c in CELLS:
                r = d.loc[(panel, c, spec1)]
                new = num(100 * r[k] / tot(r), 1)
                cells.append(new if k0 is None else f"{num(v.loc[(panel, c, spec0), k0], 1)} / {new}")
            rows.append([lab if k == "division" else "", kl] + cells)
        rows.append("MID")
    return table("Shares of variance (\\%) with a Census-division intercept and division-by-time term added beside state and heroin market: share without divisions / with them.",
                 "tab:s_division", "llrrrr", "Model & Component & " + HEAD, rows[:-1],
                 "The nine Census divisions. Shares are of all variance in log death rates, as in Table~\\ref{tab:s_shares}. " + NOVAL, size="\\scriptsize")


def shapley(o):
    """2026-11-19: economic distress's share of lasting variance by order of entry."""
    f = o / "ref_shapley_lasting.csv"
    if not f.exists():
        return ""
    z = pd.read_csv(f, dtype={"cell": str})
    rows, iv = [], pd.read_csv(o / "no_value_shapley_intervals.csv").set_index(["block", "entered"])
    span = lambda b, e: f"{num(iv.lo[b, e], 1)} to {num(iv.hi[b, e], 1)}"
    for b, bl in (("economic distress", "Economic distress"), ("demography", "Age, race, size, urban class"), ("prescribing", "Prescribing"), ("connectivity", "Connectivity")):
        k = z[z.block == b].set_index("cell")
        x = [f"{num(k.loc[c, 'first'], 1)} / {num(k.loc[c, 'last'], 1)} / {num(k.loc[c, 'shapley'], 1)}" for c in CELLS]
        rows.append([bl, x[0], span(b, "shapley")] + x[1:])
    d = ("prescribing less economic distress", "shapley")
    k = z.set_index(["block", "cell"]).shapley
    x = [num(k["prescribing", c] - k["economic distress", c], 1) for c in CELLS]
    rows.append(["Prescribing less economic distress, averaged", x[0], span(*d)] + x[1:])
    k = z[z.block == "economic distress"].set_index("cell")
    x = [num(k.loc[c, "no_rx"], 1) for c in CELLS]
    rows.append(["Economic distress after age, race, size, urban class and connectivity, prescribing left out", x[0], span("economic distress", "no_rx")] + x[1:])
    x = [num(k.loc[c, "all_four"], 1) for c in CELLS]
    rows.append(["All four blocks together", x[0], span("all", "all_four")] + x[1:])
    return table("Share of all lasting variance between places (\\%) removed by each block of predictors: entered first / entered last / averaged over every order of entry (Shapley). All overdose deaths, seven three-year windows, 1999--2019.",
                 "tab:s_shapley", "P{4.3cm}rrrrr", "Block & No value & 95\\% interval, averaged & Hidden 1 & 5 & 9", rows,
                 "From the 16 models with every subset of the four blocks. Entered first: the share a block removes from the model with no predictors; entered last: from the model with the other three. " + NOVAL + f" The intervals come from {int(iv.draws.min()):,} replicates that resample states; in the first four rows they are for the average over orders.",
                 size="\\scriptsize")


def disability(o):
    """The within-state hardship gradient with and without work disability in the index."""
    d = pd.read_csv(o / "two_checks_2026-11-12.csv")
    d = d[(d.check == "B") & d.test.str.contains("within states")]
    rows = []
    for oc in ("fentanyl 2014-2020", "all overdoses 2010-2020"):
        for cl in ("no controls", "controls"):
            cells = []
            for name in ("six-part index", "five parts, without disability", "work disability alone"):
                k = d[d.test == f"{oc}, within states, {cl}: {name}"].sort_values("bound")
                cells.append("; ".join(bse(r.est, r.se) for r in k.itertuples()))
            rows.append([esc(oc.replace("-", "--")).capitalize(), cl.capitalize()] + cells)
    return table("The economic distress gradient within states with and without disability (any disability at ages 21--64) in the index: log rate per SD (SE), hidden counts at 1; at 9.",
                 "tab:s_disability", "P{3.4cm}P{1.9cm}P{3.2cm}P{3.2cm}P{3.2cm}", "Deaths & Controls & Six-part index & Without disability & Disability alone", rows,
                 "Pseudo-Poisson models with state effects and population weights, errors clustered by state. The five-part index is the first principal component of the other five measures; it correlates .99 with the six-part index and .76 with disability. Controls here are age 65 and over, white share, log population and its square, urban class and prescribing. The standard deviation is across all counties; in Tables~\\ref{tab:s_ladder} and~\\ref{tab:s_index2010} it is within states, and urban class is not among the controls. A hidden count has one value for all the years together, against one for each year in Tables~\\ref{tab:s_onecontrol} and~\\ref{tab:s_zones}.",
                 size="\\scriptsize")


def border(o):
    """Distance from the Mexican border and the lasting differences between places."""
    d = pd.read_csv(o / "border_distance_multilevel.csv", dtype={"cell": str})
    cells = CELLS
    rows = []
    for spec, lab in (("border", "Border travel time"), ("distress", "Economic distress"), ("border_distress", "Both")):
        for part, pl in (("lasting place", "Lasting place"), ("state", "State"), ("market", "Heroin market"), ("county", "County")):
            k = d[(d.spec == spec) & (d.part == part)].set_index("cell").removed
            rows.append([lab if part == "lasting place" else "", pl] + [num(k[c], 1) for c in cells])
        rows.append("MID")
    for part, pl in (("coefficient border", "Border travel time"), ("coefficient border2", "Its square")):
        k = d[(d.spec == "border") & (d.part == part)].set_index("cell")
        rows.append(["Coefficient (SE)" if part.endswith("border") else "", pl] + [bse(k.loc[c, "b"], k.loc[c, "se"], 3) for c in cells])
    return table("Distance from the Mexican border: variance removed beyond the controls (\\%) when road travel time to the nearest Mexican-border port of entry is added to the models of lasting differences between places.",
                 "tab:s_border", "llrrrr", "Added to the controls & Component & " + HEAD, rows,
                 "Cross-classified Poisson models of all overdoses in seven three-year windows, as in Table~\\ref{tab:s_removed}. Border travel time is the log of road travel time from the county to the nearest port of entry on the Mexican border, standardized, entered with its square. It correlates $-.24$ with economic distress and .12 with interstate access. A negative value means a larger component. Coefficients are log rate per SD. " + NOVAL + " " + OWN_SE)


def yearly(o):
    """Arrival's share of the variation between states, year by year."""
    import re
    f = pd.read_csv(o / "arrival_fixed_span_2026-11-12.csv")
    f = f[f.test.str.startswith("by year")]
    f["year"] = f.test.str.extract(r"by year, (\d{4})")[0]
    k = f.set_index(["year", "hidden"])
    rows = [[y] + [num(100 * k.loc[(y, b), "est"], 0) for b in (1, 9)] + [re.search(r"(-?\d+)% lower", k.loc[(y, b), "note"]).group(1) for b in (1, 9)] for y in dict.fromkeys(f.year)]
    return table("Between states, year by year: the share of the variation in log fentanyl death rates that the arrival date explains (\\%), and how much lower the rate was per year of later arrival (\\%).",
                 "tab:s_yearly", "l" + "R{1.5cm}" * 4, "Year & \\multicolumn{2}{c}{Arrival, $R^2$} & \\multicolumn{2}{c}{Lower per year later} \\\\ & Hidden 1 & 9 & 1 & 9", rows,
                 "The 48 contiguous states and the District of Columbia, weighted by population, with the half-year arrival dates. Deaths and populations as in Table~\\ref{tab:s_fixedspan}. " + NC + "; without that state no figure for 2023 moves by more than .3 points.")


def staggered(o):
    """2026-11-20: the change in the gradient at arrival under the cohort-by-cohort estimator (code/73, Sun and Abraham)."""
    f = o / "ref_a_summary.csv"
    if not f.exists():
        return ""
    a = pd.read_csv(f)
    a = a[a.quantity == "overall"]
    sa = a[a.design.eq("county, change in the index gradient, weights pop2000") & a.rule.eq("half") & a.estimator.str.contains("county Poisson")]
    sets = [("Two-way fixed effects", a[a.design.eq("county, paper's model") & a.rule.eq("post share")]),
            ("Cohort by cohort, six late states as controls", sa[sa.estimator.str.contains("never treated, 6 states")]),
            ("Cohort by cohort, with the 2020 cohort as well", sa[sa.estimator.str.contains("last cohort 2020")])]
    rows = []
    for lab, k in sets:
        k = k.set_index("fill")
        assert len(k) == 4
        rows.append([lab] + [f"{num(k.b[fl])} [{num(k.lo[fl])}, {num(k.hi[fl])}]" for fl in (1, 3, 5, 9)])
    j = pd.read_csv(o / "ref_chk_jk_sa.csv", dtype={"dropped": str})
    j = j[(j.ctrl == 0) & (j.dropped != "none")]
    se = float(np.sqrt((len(j) - 1) / len(j) * ((j.b - j.b.mean()) ** 2).sum()))
    return table("Change in the economic distress gradient of synthetic-opioid deaths at fentanyl's arrival, county Poisson models with the paper's fixed effects and year-specific slopes: two-way fixed effects and the cohort-by-cohort estimator (log rate per SD, 95\\% interval).",
                 "tab:s_staggered", "lrrrr", "Estimator & Hidden 1 & 3 & 5 & 9", rows,
                 f"Intervals use errors clustered by state. The first row is the paper's model. In the cohort-by-cohort rows a state counts as reached from the first year at least half of which lies after its arrival date. The controls of the second row are the six states that this rule places after 2020, and those of the third add the 2020 cohort in the years before 2020. Leaving out one state at a time, with hidden counts at 5 and the six late states as controls, gives a jackknife standard error of {num(se)}.",
                 size="\\scriptsize\\setlength{\\tabcolsep}{3pt}")


def first_dates(o):
    """2026-11-20: arrival dated by first detection in NFLIS (code/74) and in DEA's LIMS public use file (code/77)."""
    f = o / "ref_d_lims_between.csv"
    if not f.exists():
        return ""
    from scipy.stats import spearmanr
    r = pd.read_csv(f)
    r = r[(r.hidden == 5) & (r.test == "on arrival") & (r.source == "code/54 route")].set_index(["rule", "span"])
    d = pd.read_csv(o / "ref_d_lims_dates.csv")
    n = pd.read_csv(o / "ref_b_arrival_halfyear.csv")
    rows = []
    for rule, lab in (("arr_p1_persist", "The paper's date, 1\\% of NFLIS reports"), ("arr_first1", "First NFLIS report"), ("lims_first1", "First DEA exhibit"),
                      ("lims_persist", "First of two half-years, DEA"), ("lims_share10", "A tenth of DEA exhibits")):
        if rule.startswith("lims"):
            v = d[rule].dropna()
            dated, first = len(v), int((v == 2010.25).sum())
            k = d.dropna(subset=[rule])
            rho = num(spearmanr(k[rule], k.arr_p1_persist)[0])
        elif rule == "arr_first1":
            dated, first = int(n.arr_first1.notna().sum()), int((n.arr_first1 == 2011.25).sum())
            rho = num(spearmanr(n.arr_first1, n.arr_p1_persist)[0])
        else:
            dated, first, rho = int(n.arr_p1_persist.notna().sum()), int((n.arr_p1_persist == 2011.25).sum()), "--"
        a, b = r.loc[(rule, "2014-2020 pooled")], r.loc[(rule, "years 1 to 3 after the arrival year")]
        rows.append([lab, str(dated), str(first), rho, num(a.r2), num(a.rate_ratio_per_year_earlier), num(b.r2), num(b.rate_ratio_per_year_earlier)])
    nst = int(r.loc[("lims_first1", "2014-2020 pooled")].n)
    return table("Arrival dated by first detection and by prevalence in two laboratory systems: how each date relates to the paper's date and how much of the differences between states in fentanyl death rates it explains.",
                 "tab:s_dates", "lrrrrrrr", "Date & Dated & At start & Rank & $R^2$ 2014--2020 & Ratio & $R^2$ after & Ratio after",
                 rows, f"Dated: states with a date. At start: states dated in the series' first half-year. Rank: rank correlation with the paper's date. $R^2$ 2014--2020 and Ratio: the share of the differences between states in 2014--2020 death rates that the date explains, and the rate ratio per year of earlier arrival. $R^2$ after and Ratio after: the same over years 1 to 3 after arrival. The DEA rows use fentanyl exhibits: the first, the first of two consecutive half-years with one, and the first of two in which fentanyl was a tenth of fentanyl and heroin exhibits. NFLIS is the public half-year series from 2011, and the DEA file gives analysed exhibits by state and month for 2010--2022, by a drug category that contains almost no fentanyl before 2014. The $R^2$ and rate ratios are from weighted regressions of the log state death rate on the date, hidden counts at 5, for the {nst} of the 49 units with every date; the DEA file pools four states, which are left out.",
                 size="\\scriptsize")


def ct_towns(o):
    """2026-11-20: the gradient among Connecticut's 169 towns before and from 2016 (code/75)."""
    f = o / "ref_c_models.csv"
    if not f.exists():
        return ""
    c = pd.read_csv(f)
    y = pd.read_csv(o / "ref_c_by_year.csv")
    rows = []
    for lab, q in (("All drugs", "sample == 'residents' and spec == 'main' and outcome == 'all_drugs' and fe == 'county_x_year'"),
                   ("Fentanyl found", "sample == 'residents' and spec == 'main' and outcome == 'fentanyl' and fe == 'county_x_year'"),
                   ("No fentanyl found", "sample == 'residents' and spec == 'main' and outcome == 'no_fentanyl' and fe == 'county_x_year'"),
                   ("All drugs, planning-region-by-year effects", "sample == 'residents' and spec == 'main' and outcome == 'all_drugs' and fe == 'region_x_year'"),
                   ("All drugs, without the five largest cities", "spec == 'no_big5' and outcome == 'all_drugs'"),
                   ("All drugs, through 2023", "spec == 'to_2023' and outcome == 'all_drugs'"),
                   ("All drugs, residence filled from the town of injury", "spec == 'filled' and outcome == 'all_drugs'")):
        k = c.query(q).set_index("period")
        assert len(k) == 4
        rows.append([lab, f"{int(k.deaths['all']):,}", bse(k.b["before"], k.se["before"]), bse(k.b["after"], k.se["after"]), f"{num(k.b['change'])} [{num(k.lo['change'])}, {num(k.hi['change'])}]"])
    allp = c.query("sample == 'residents' and spec == 'main' and outcome == 'all_drugs' and fe == 'county_x_year'").set_index("period").loc["all"]
    yy = y[(y.outcome == "all_drugs") & (y["index"] == "distress_town")].sort_values("year")
    by = ", ".join(f"{num(b)} in {int(t)}" for t, b in zip(yy.year, yy.b))
    return table("The economic distress gradient of accidental drug deaths among Connecticut's 169 towns, 2012--2024, before and from 2016, the first year fentanyl was found in half of deaths (log rate per town SD; standard errors in parentheses, 95\\% interval in brackets).",
                 "tab:s_ct", "lrrrr", "Deaths & Number & 2012--2015 & 2016--2024 & Change", rows,
                 f"Poisson models of residents' deaths by town and year with a population offset and county-by-year effects, errors clustered by town. Over 2012--2024 together the all-drug gradient was {num(allp.b)} ({num(allp.lo)} to {num(allp.hi)}). Year by year it was {by}.",
                 size="\\scriptsize")


def ma_towns(o):
    """2026-11-20: the registered test among Massachusetts' 351 cities and towns (code/80)."""
    f = o / "ref_f_ma_models.csv"
    if not f.exists():
        return ""
    c = pd.read_csv(f)
    y = pd.read_csv(o / "ref_f_ma_by_year.csv")
    rows = []
    for lab, s in (("Registered model", "registered model"), ("Without the five largest cities", "check: without"), ("Index on the national county scale", "check: index"),
                   ("County and year effects entered separately", "check: county and year"), ("By town of occurrence, 2015--2021", "check: deaths by town")):
        k = c[c.spec.str.startswith(s)]
        assert len(k) == 5
        g = {a: k[k.prediction.str.startswith(a)].iloc[0] for a in ("P1", "gradient, earlier", "gradient, later", "P2", "P3")}
        iv = lambda r: f"{num(r.b)} [{num(r.lo)}, {num(r.hi)}]"
        rows.append([lab, f"{int(g['P1'].deaths):,}", iv(g["P1"]), bse(g["gradient, earlier"].b, g["gradient, earlier"].se), bse(g["gradient, later"].b, g["gradient, later"].se), iv(g["P2"]), iv(g["P3"])])
    yy = y[y.spec.str.startswith("registered model")].sort_values("year")
    by = ", ".join(f"{num(b)} in {int(t)}" for t, b in zip(yy.year, yy.b))
    w = pd.read_csv(o / "ref_own_towns.csv").set_index(["what", "model"]).loc["Massachusetts, opioids, 2012-2016 to 2017-2021"]      # changes inside counties and inside towns (code/123)
    inside = lambda m: f"{num(w.b[m])} [{num(w.lo[m])}, {num(w.hi[m])}]"
    return table("The registered test among Massachusetts' 351 cities and towns: the economic distress gradient of opioid-related overdose deaths, 2012--2021, its level, its change from 2012--2016 to 2017--2021 and its path (log rate per town SD; standard errors in parentheses, 95\\% interval in brackets).",
                 "tab:s_ma", "lrrrrrr", "Model & Deaths & Level & Earlier & Later & Change & Path", rows,
                 f"Poisson models of residents' deaths by town and year with a population offset and county-by-year effects, errors clustered by town. Level: all years. Earlier and Later: 2012--2016 and 2017--2021. Path: the mean yearly gradient of 2019--2021 less that of the earlier period. The series by town of occurrence begins in 2015, so its earlier period is 2015--2016. Earlier and Later are each fitted alone, so their difference need not equal the change. Year by year the registered model's gradient was {by}. "
                 f"The registered model gives all counties one gradient in each period. With a gradient for each county the change was {inside('county')}, and with an effect for each town {inside('town')}.",
                 size="\\scriptsize")


def _end(x):
    """The end of an interval; one that would print as zero keeps three decimals, so that its sign shows."""
    return num(x, 3) if abs(x) < .005 else num(x)


def indiana(o):
    """2026-11-20: Indiana's counties with the market measured from seizures (code/83, refitted by code/83b)."""
    f = o / "ref_g_in_check_fixest.csv"
    if not f.exists():
        return ""
    c = pd.read_csv(f)
    rows = []
    for head, spec, terms in (("Level, 2017--2019", "L 2017: distress alone", [("Economic distress, alone", "distress")]),
                              ("", "L 2017: with the market", [("Economic distress", "distress"), ("Heroin market, 2010--2013", "H"), ("Pill market, 2010--2013", "P"), ("Other records, 2010--2013", "V")]),
                              ("Change, 2011--2013 to 2017--2019", "C: change, with the market", [("Economic distress", "distress:late"), ("Heroin market, 2010--2013", "late:H"), ("Pill market, 2010--2013", "late:P"), ("Other records, 2010--2013", "late:V")]),
                              ("Change, 45 counties", "S: counties with F", [("Economic distress", "distress:late"), ("Heroin market, 2010--2013", "late:H"), ("Fentanyl's share, 2017--2019", "late:F")])):
        for i, (lab, term) in enumerate(terms):
            k = c[(c.spec == spec) & (c.term == term)].set_index("fill")
            assert len(k) == 3, (spec, term)
            rows.append([head if i == 0 else "", lab] + [bse(k.b[v], k.se[v]) for v in (1, 5, 9)] + [f"[{num(k.lo[5])}, {num(k.hi[5])}]"])
    wide = lambda spec, term: ", ".join(f"{_end(r.lo_full)} to {_end(r.hi_full)}" for r in c[(c.spec == spec) & (c.term == term)].sort_values("fill").itertuples())
    return table("Indiana's counties, with the local drug market measured from state police laboratory records: economic distress and the market as predictors of overdose deaths and of their change (log rate per SD; standard errors in parentheses).",
                 "tab:s_in", "llrrrr", "Model & Term & Hidden 1 & 5 & 9 & 95\\% interval (5)", rows,
                 "Poisson models of all overdose deaths with person-years as the offset, 91 counties without Marion. Level: robust errors. Change: county and window effects, each term interacted with the later window, errors clustered by county. Market measures are log records per resident, standardized; fentanyl's share runs from 0 to 1 and is not standardized. "
                 f"With a small-sample correction that counts the county effects as parameters, the intervals at 1, 5 and 9 are {wide('C: change, with the market', 'late:H')} for the heroin market over the 91 counties, {wide('S: counties with F', 'late:H')} for it among the 45, and {wide('S: counties with F', 'late:F')} for fentanyl's share.",
                 size="\\scriptsize")


def event_time(o):
    """2026-11-27: the gradient by years since arrival (code/84)."""
    f = o / "ref_h_event_gradient.csv"
    if not f.exists():
        return ""
    r = pd.read_csv(f)
    r = r[r.model == "controls"]
    A, B = "all states", "balanced, arrived 2014-2018"

    def cell(k, smp, fill):
        x = k[(k["sample"] == smp) & (k.fill == fill)]
        assert len(x) == 1, (smp, fill, len(x))
        return bse(x.b.iloc[0], x.se.iloc[0])
    rows = []
    for e in range(-4, 7):
        k = r[(r.kind == "level") & (r.e == e)]
        lab = "$-$4 or earlier" if e == -4 else "6 or later" if e == 6 else (f"$-${-e}" if e < 0 else str(e))
        rows.append([lab, cell(k, A, 1), cell(k, A, 5), cell(k, A, 9), cell(k, B, 5)])
    rows.append("MID")
    for kind, lab in (("years 0 to 2 against -3 to -1", "Years 0 to 2, against $-$3 to $-$1"), ("years 3 to 5 against -3 to -1", "Years 3 to 5, against $-$3 to $-$1"),
                      ("year 6 and later against -3 to -1", "Year 6 or later, against $-$3 to $-$1")):
        k = r[r.kind == kind]
        rows.append([lab, cell(k, A, 1), cell(k, A, 5), cell(k, A, 9), cell(k, B, 5)])
    own = pd.read_csv(o / "ref_own_arrival.csv", dtype={"fill": str}).set_index(["sample", "model", "fill", "kind"])      # code/121
    same = lambda s, f, k: own.loc[(s, "one", f, k), "b"] - r[(r["sample"] == s) & (r.fill == int(f)) & (r.kind == k)].b.iloc[0]
    contrasts = [("years 0 to 2 against -3 to -1", "Years 0 to 2"), ("years 3 to 5 against -3 to -1", "Years 3 to 5"), ("year 6 and later against -3 to -1", "Year 6 or later")]
    assert max(abs(same(s, f, k)) for s, f in ((A, "1"), (A, "5"), (A, "9"), (B, "5")) for k, _ in contrasts) < .001      # with one gradient for all states it gives the rows above
    for model, head in (("own", "A gradient for each state"), ("county", "An effect for each county")):
        rows += ["MID", [f"\\multicolumn{{5}}{{l}}{{{head}, against $-$3 to $-$1}}"]]
        rows += [["\\quad " + lab] + [bse(own.loc[(s, model, f, k), "b"], own.loc[(s, model, f, k), "se"]) for s, f in ((A, "1"), (A, "5"), (A, "9"), (B, "5"))] for k, lab in contrasts]
    return table("The economic distress gradient of synthetic-opioid deaths within states by years since fentanyl arrived, US counties, 2010--2024 (log rate per SD; standard errors in parentheses).",
                 "tab:s_event", "lrrrr", "Years since arrival & Hidden 1 & 5 & 9 & States reached 2014--2018, hidden 5", rows,
                 "Poisson models with a log population offset, state-by-year effects, the controls by year and urban class by year; errors clustered by state. Year 0 is the calendar year of arrival. "
                 "The first three columns use every state; the last keeps the 34 states reached in 2014--2018. The three rows after the years are differences between mean gradients from the same model. "
                 "The last six rows are the same differences when the model also gives each state a gradient of its own, or each county an effect of its own, so that they come only from changes inside states. "
                 + NC + ", and WONDER has no population for Connecticut's counties after 2021, so they drop out of 2022--2024. Without North Carolina's 2023 none of the differences between years moves by more than .002.",
                 size="\\scriptsize")


def state_slopes(o):
    """2026-11-27: the gradient state by state (code/85)."""
    f = o / "ref_i_state_slopes_summary.csv"
    if not f.exists():
        return ""
    s = pd.read_csv(f)
    rows = []
    for oc in s.outcome.unique():
        for ctl, cl in (("none", "No controls"), ("controls", "Controls")):
            for b in (1, 5, 9):
                x = s[(s.outcome == oc) & (s.model == ctl) & (s.fill == b)].iloc[0]
                rows.append([esc(oc.replace("-", "--")) if (ctl, b) == ("none", 1) else "", cl if b == 1 else "", str(b), f"{int(x.positive)} of {int(x.states)}", str(int(x.clearly_positive)), str(int(x.clearly_negative)),
                             num(x["median"]), f"{num(x.q25)} to {num(x.q75)}", num(x.tau), f"{100 * x.share_true_below_zero:.0f}"])
    return table("The economic distress gradient within each state: how many of the 45 states with ten or more counties have a positive gradient, and how much the states' gradients differ (log rate per SD).",
                 "tab:s_states", "P{2.5cm}lrrR{1.2cm}R{1.2cm}rrR{1.4cm}R{1.1cm}", "Deaths & Model & Hidden & Positive & Interval above 0 & Interval below 0 & Median & Middle half & SD between states & Below 0 (\\%)", rows,
                 "One Poisson model per row with state-by-period effects and the index interacted with state; the controls enter by period and are common to all states; errors clustered by county. "
                 "SD between states is DerSimonian and Laird's estimate of the spread of the states' true gradients, and the last column the share of true gradients it implies below zero.",
                 size="\\scriptsize")


def no_drug(o):
    """2026-11-27: the between-state models allowing for overdose deaths with no drug named (code/87)."""
    f = o / "ref_k_no_drug_named.csv"
    if not f.exists():
        return ""
    k = pd.read_csv(f).set_index(["part", "item"]).est
    P, S = "2014-2020 pooled", "years 1 to 3 after arrival"
    rows = []
    for item, lab in (("as reported", "As reported"), ("scaled up for deaths with no drug named", "Synthetic-opioid deaths scaled up"),
                      ("share with no drug named added", "Share with the drug unnamed added"), ("without states above a fifth", "Without states above a fifth")):
        east = lambda span: num(k[(f"eastern powder markets, {span}", item)]) if (f"eastern powder markets, {span}", item) in k.index else "--"
        rows.append([lab, f"{k[(f'arrival, {P}', item)]:.0f}", f"{k[(f'arrival, {S}', item)]:.0f}", east(P), east(S)])
    return table("Between states, allowing for overdose deaths with the drug unnamed: the share of differences in synthetic-opioid death rates that the arrival date explains (\\%), and the eastern powder-heroin markets (log points).",
                 "tab:s_nodrug", "lrrrr", "Treatment & Arrival, 2014--2020 & Arrival, years 1--3 & East, 2014--2020 & East, years 1--3", rows,
                 "Models as in Table~\\ref{tab:s_fixedspan}, 49 units, hidden counts at 1. Scaled up: each state-year's synthetic-opioid deaths divided by one minus its share of overdose deaths with the drug unnamed. "
                 "Seven states are above a fifth in 2014--2020 and three over the years after arrival. East: the white-powder states of Table~\\ref{tab:s_review}.",
                 size="\\scriptsize")


def placebo_note(o):
    """The heroin markets against 200 placebo maps of random regions, with no value chosen."""
    k = pd.read_csv(o / "no_value_maps.csv").set_index("map").loc["market"]
    return (f" With no value chosen, the heroin markets' lasting variance was {k.variance:.4f}, against a median of {k.random_median:.4f} across {int(k.maps)} placebo maps of random regions, "
            f"and exceeded {int(k.beaten)} of the {int(k.maps)}.")


def state_dates(o):
    """2026-11-27: each state's half-year arrival date and its bootstrap SD."""
    root = o.resolve().parent
    f, u = root / "data/strengthen/analogue_state_timing.csv", root / "companion/out/halfyear/arrival_dates_uncertainty.csv"
    if not (f.exists() and u.exists()):
        return ""
    t = pd.read_csv(f).merge(pd.read_csv(u)[["state", "arr_p1_persist_sd"]], on="state").sort_values(["arr_p1_persist", "state"])
    assert len(t) == 51
    cell = [[r.state, f"{int(r.arr_p1_persist)}, {'first' if r.arr_p1_persist % 1 < .5 else 'second'} half", num(r.arr_p1_persist_sd)] for r in t.itertuples()]
    rows = [cell[i] + cell[i + 17] + cell[i + 34] for i in range(17)]
    late = int((t[~t.state.isin(["AK", "HI"])].arr_p1_persist >= 2019).sum())
    return table("Fentanyl's arrival by state: the first of two half-years in a row in which fentanyl was at least 1\\% of the state's laboratory reports of the 50 drugs reported most often nationally, in order of arrival.",
                 "tab:s_statedates", "llrllrllr", " & ".join(["State & Arrived & SD"] * 3), rows,
                 f"SD: the standard deviation of the date, in years, when the state's laboratory reports are resampled. Of the 49 contiguous units, {late} were reached in 2019 or later.",
                 size="\\scriptsize")


def random_fills(o):
    """2026-12-02: random fills of the hidden county-years in the three county designs (code/91, code/92)."""
    f = o / "ref_random_fills_summary.csv"
    if not f.exists():
        return ""
    z = pd.read_csv(f)
    nd = int(z.draws.min())
    assert nd == int(z.draws.max())
    kinds = {"poisson": "Realistic", "uniform": "Uniform"}
    rows = []
    for design in ("net of calendar", "stacked", "hardship by interstate"):
        for kind in ("poisson", "uniform"):
            g = z[(z.design == design) & (z.kind == kind)].set_index("term")
            h, i = g.loc["hardship"], g.loc["interstate"]
            rows.append([{'net of calendar': 'County effects', 'stacked': 'Stacked', 'hardship by interstate': 'Interaction'}[design] if kind == "poisson" else "", kinds[kind], num(h.hidden_mean, 1), num(h["mean"]),
                         f"{num(h.q025)} to {num(h.q975)}", f"{num(h['min'])} to {num(h['max'])}", f"{100 * h.share_below_zero:.0f}",
                         num(i["mean"]), f"{num(i.q025)} to {num(i.q975)}"])
    return table(f"Hidden county-years filled in at random: the change in each gradient of synthetic-opioid deaths at arrival (log rate per SD) over {nd:,} draws, half-year dates.",
                 "tab:s_rfill", "llrrllrrl", "Design & Draw & Mean hidden & Distress & 95\\% of draws & All draws & Negative (\\%) & Interstate & 95\\% of draws", rows,
                 "Realistic: each hidden county-year drawn from its own Poisson mean, truncated to 1--9, from the county-effects design with hidden counts at 3; "
                 "uniform: every value from 1 to 9 equally likely. Mean hidden: the average drawn value; national totals imply 2.3 to 3.1. Each draw refits the design; "
                 "the single values 1, 3, 5 and 9 refitted the same way reproduce Table~\\ref{tab:s_arrival}. Negative: the share of draws with a negative change in the distress gradient. "
                 "Interaction: economic distress by interstate access, without year-specific slopes, so its distress term is the change at mean interstate access and is not net of the national path.",
                 size="\\scriptsize")


def stride_origin(o):
    """2026-12-02: heroin origin measured from DEA's STRIDE samples beside the white-powder flag (code/96)."""
    f = o / "ref_stride_origin.csv"
    if not f.exists():
        return ""
    z = pd.read_csv(f)
    v = z[z.part.str.startswith("codes against")].set_index("item").est
    k = z[(z.hidden == 1) & z.model.notna()]
    lab = {("all coded records", "share"): "All coded records, states with 20 or more", ("all coded records", "shrunk"): "All coded records, every state with records, shrunk",
           ("monitor-program purchases only", "share"): "Monitor-program purchases, states with 20 or more", ("monitor-program purchases only", "shrunk"): "Monitor-program purchases, every state with records, shrunk"}
    rows = []
    for (s, ver), name in lab.items():
        g = k[(k["sample"] == s) & (k.version == ver)].set_index("model")
        rows.append([name, str(int(g.loc["share", "n"])), f"{100 * g.loc['share', 'est']:.0f}", num(g.loc["share", "b_share"], 3), f"{100 * g.loc['flag', 'est']:.0f}",
                     num(g.loc["flag", "b_flag"]), num(g.loc["both", "b_share"], 3), num(g.loc["both", "b_flag"]), num(g.loc["share", "corr"])])
    return table("Heroin origin measured from DEA's samples: log fentanyl death rates over years 1 to 3 after each state's arrival year on the South American share of its origin-coded heroin, 1998--2007, "
                 "beside the eastern white-powder classification of the main text.",
                 "tab:s_stride", "P{4.6cm}rrrrrrrr", "Sample & States & Share, $R^2$ (\\%) & Per 10 points & Class, $R^2$ (\\%) & Class & Both: share & Both: class & Correlation", rows,
                 "Population-weighted least squares, hidden counts at 1; at 9 the figures are the same. Share: per 10 percentage points of South American heroin. Class: the white-powder classification, in log points, "
                 "which over all 49 units gives the main text's .36 and 18\\%. Shrunk: each state's share pulled toward the national share with the weight of 20 records. "
                 f"The signature codes, which the deposit gives without a legend, were compared with the origins in DEA's Domestic Monitor Program reports for 2000--2003, by state: "
                 f"correlations {num(v['share sa: correlation'])} for South American, {num(v['share mex: correlation'])} for Mexican, {num(v['share swa: correlation'])} for Southwest Asian "
                 f"and {num(v['share sea: correlation'])} for Southeast Asian.",
                 size="\\scriptsize")


def sci_regions(o):
    """2026-12-02: regions drawn from social ties against the heroin markets and the 200 placebo maps (code/93, code/94, code/95).
    Two panels with their own columns, so the LaTeX is written here rather than through table()."""
    f1, f2 = o / "ref_sci_summary.csv", o / "ref_sci_placebo_outcomes.csv"
    if not (f1.exists() and f2.exists()):
        return ""
    a, b = pd.read_csv(f1), pd.read_csv(f2)
    nv, no = pd.read_csv(o / "no_value_maps.csv").set_index("map"), pd.read_csv(o / "no_value_map_outcomes.csv").set_index(["outcome", "map"]).below      # every comparison with no value chosen
    maps = [("heroin markets", 22, "market", "Heroin markets, 22"), ("social connectedness", 10, "sci10", "Social ties, 10"),
            ("social connectedness", 22, "sci22", "Social ties, 22"), ("social connectedness", 50, "sci50", "Social ties, 50")]
    pa, pb = [], []
    for m, k, key, name in maps:
        g = a[(a["map"] == m) & (a.regions == k)].set_index("hidden")
        n = nv.loc[key]
        assert n.regions == k
        pa.append(" & ".join([name, f"{n.region_share:.1f}"] + [f"{100 * g.loc[h, 'region_share']:.1f}" for h in (1, 5, 9)] + [str(int(n.beaten)), f"{n.by_window_share:.1f}", str(int(n.beaten_by_window))]
                             + ([str(int(n.same_size_beaten)), str(int(n.same_size_beaten_by_window))] if m != "heroin markets" else ["", ""])) + " \\\\")
        c = b[b["map"] == key].set_index(["outcome", "hidden"]).placebos_below
        pb.append(" & ".join([name] + [x for oc in ("od", "alcohol", "suicide") for x in [num(no[oc, key])] + [num(c[(oc, h)]) for h in (1, 5, 9)]]) + " \\\\")
    return "\n".join([
        "\\begin{table}[H]", "\\centering", "\\scriptsize",
        "\\caption{Regions drawn from social ties between counties against the heroin markets and 200 placebo maps of random regions: (A) in the model of seven windows; "
        "(B) in county deaths summed over 2010--2020 from overdose and two placebo outcomes.}", "\\label{tab:s_sci}",
        "\\par\\noindent A. Model of seven windows, all overdose deaths, 1999--2019\\par\\vspace{0.2em}",
        "\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
        "Regions & \\multicolumn{4}{c}{Share of all variance (\\%)} & Maps beaten & By window (\\%) & Maps beaten & \\multicolumn{2}{c}{Same-size maps beaten} \\\\",
        " & No value & Hidden 1 & 5 & 9 & & & by window & Lasting & By window \\\\", "\\midrule", *pa, "\\bottomrule", "\\end{tabular}",
        "\\par\\vspace{0.6em}\\noindent B. County deaths summed over 2010--2020: share of the 200 placebo maps with less regional variance, with no value chosen and with hidden counts at 1, 5 and 9\\par\\vspace{0.2em}",
        "\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lrrrrrrrrrrrr}", "\\toprule",
        "Regions & \\multicolumn{4}{c}{Overdose} & \\multicolumn{4}{c}{Alcohol-induced} & \\multicolumn{4}{c}{Suicide} \\\\",
        " & No value & 1 & 5 & 9 & No value & 1 & 5 & 9 & No value & 1 & 5 & 9 \\\\", "\\midrule", *pb, "\\bottomrule", "\\end{tabular}",
        "\\par\\vspace{0.3em}\\begin{minipage}{0.95\\textwidth}\\footnotesize A: the base cross-classified model of Table~\\ref{tab:s_shares} with the heroin-market level replaced by each map; "
        "maps beaten: of the 200 placebo maps, how many have less regional variance, with no value chosen. " + NOVAL + " B: Poisson models of county deaths by underlying cause with random intercepts for state, region and county. "
        "Social ties: counties grouped by average linkage on the inverse of Meta's Social Connectedness Index; the placebo maps have about 22 regions each, so the contest with 10 or 50 regions is unequal; the last two columns set each map of ties against 200 placebo maps with its own number of regions.\\end{minipage}",
        "\\end{table}", ""])


def main(o, tex):
    o = pathlib.Path(o)
    parts = [variance(o), levels(o), arrival(o), race(o), geographies(o), rel_abs(o), settings(o), ladder(o), history(o), blows(o), urban(o), market(o), index2010(o), fixed_span(o), review_checks(o), noeffect(o), disability(o), border(o), yearly(o), noeffect_designs(o), shapley(o), division(o)]
    pathlib.Path(tex).write_text("% Written by code/44_supplement_tables.py from out/; do not edit by hand.\n\n" + "\n".join(parts))
    extra = [staggered(o), first_dates(o), ct_towns(o)]   # numbered after the Europe table that supplement.tex inputs itself
    pathlib.Path(tex).with_name("supplement_tables_b.tex").write_text("% Written by code/44_supplement_tables.py from out/; do not edit by hand.\n\n" + "\n".join(extra))
    last = [ma_towns(o)]   # after the Massachusetts text in supplement.tex
    pathlib.Path(tex).with_name("supplement_tables_c.tex").write_text("% Written by code/44_supplement_tables.py from out/; do not edit by hand.\n\n" + "\n".join(last))
    final = [indiana(o)]   # after the Indiana text in supplement.tex
    pathlib.Path(tex).with_name("supplement_tables_d.tex").write_text("% Written by code/44_supplement_tables.py from out/; do not edit by hand.\n\n" + "\n".join(final))
    more = [event_time(o), state_slopes(o)]   # after "The gradient state by state" in supplement.tex
    pathlib.Path(tex).with_name("supplement_tables_e.tex").write_text("% Written by code/44_supplement_tables.py from out/; do not edit by hand.\n\n" + "\n".join(more))
    nd = [no_drug(o)]   # after "Overdose deaths with no drug named" in supplement.tex
    pathlib.Path(tex).with_name("supplement_tables_f.tex").write_text("% Written by code/44_supplement_tables.py from out/; do not edit by hand.\n\n" + "\n".join(nd))
    sd = [state_dates(o)]   # after "Arrival dates by state" in supplement.tex
    pathlib.Path(tex).with_name("supplement_tables_g.tex").write_text("% Written by code/44_supplement_tables.py from out/; do not edit by hand.\n\n" + "\n".join(sd))
    rf = [random_fills(o)]   # after "Random fills of the hidden counts" in supplement.tex
    pathlib.Path(tex).with_name("supplement_tables_h.tex").write_text("% Written by code/44_supplement_tables.py from out/; do not edit by hand.\n\n" + "\n".join(rf))
    so = [stride_origin(o)]   # after "Heroin origin measured from DEA's samples" in supplement.tex
    pathlib.Path(tex).with_name("supplement_tables_i.tex").write_text("% Written by code/44_supplement_tables.py from out/; do not edit by hand.\n\n" + "\n".join(so))
    sc = [sci_regions(o)]   # after "Regions drawn from social ties" in supplement.tex
    pathlib.Path(tex).with_name("supplement_tables_j.tex").write_text("% Written by code/44_supplement_tables.py from out/; do not edit by hand.\n\n" + "\n".join(sc))
    print("tables:", sum(p.count("\\caption{") for p in parts + extra + last + final + more + nd + sd + rf + so + sc))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
