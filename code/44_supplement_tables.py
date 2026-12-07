"""Tables for the online supplementary material, written straight from the saved results so no number is retyped.

Model estimates and rates only; no death counts. Output: LaTeX tables that paper/supplement.tex inputs.

  python code/44_supplement_tables.py <out dir> <tex out>
"""
import pathlib
import re
import sys

import numpy as np
import pandas as pd

CELLS = ["1", "5", "9", "imputed"]
BOUNDS_AR = ["1", "9", "lo", "hi"]
CELL_LAB = {"1": "1", "5": "5", "9": "9", "imputed": "Imputed", "1x9": "1 then 9", "9x1": "9 then 1"}


def esc(s):
    return str(s).replace("\\", "/").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#").replace("^", "\\^{}")


def num(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{abs(x):.{d}f}"
    return f"$-${s}" if round(x, d) < 0 else s


def bse(b, se, d=2):
    return f"{num(b, d)} ({num(se, d)})"


FIT = {"tab:s_plants", "tab:s_medicaid", "tab:s_index2010_arrival", "tab:s_noeffect_designs", "tab:s_staggered", "tab:s_ma", "tab:s_states", "tab:s_rfill", "tab:s_stride"}


def table(caption, label, cols, header, rows, note=None, long=False, size="\\footnotesize"):
    out = []
    if long:
        out += [f"{{{size}", f"\\begin{{longtable}}{{{cols}}}", f"\\caption{{{caption}}}\\label{{{label}}}\\\\", "\\toprule", header + " \\\\", "\\midrule", "\\endfirsthead",
                "\\toprule", header + " \\\\", "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
        out += [(" & ".join(r) + " \\\\") if r != "MID" else "\\midrule" for r in rows]
        out += ["\\end{longtable}"]
        if note:
            out += [f"\\vspace{{-0.5em}}\\noindent {note}\\par"]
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
    rows = []
    for c in CELLS:
        r = w.loc[(c, "base")]
        rows.append([CELL_LAB[c]] + [num(r[k], 1) for k in ("time", "state", "market", "county", "state_time", "market_time", "county_time", "lasting_place", "place_by_time")])
    bs = pd.read_csv(o / "multilevel_us_boot_shares.csv", index_col=0)
    rows.append(["Bootstrap, 5"] + [f"{num(bs.loc[k, '2.5%'], 1)}--{num(bs.loc[k, '97.5%'], 1)}" for k in ("time", "state", "market", "county", "state_time", "market_time", "county_time", "lasting_place", "place_by_time")])
    t1 = table("Shares of variance in log overdose death rates (\\%), US counties, seven three-year windows, 1999--2019, from the cross-classified model with no predictors.",
               "tab:s_shares", "lrrrrrrrrr", "Hidden cells & Time & State & Market & County & State $\\times$ time & Market $\\times$ time & County $\\times$ time & Lasting & Place $\\times$ time",
               rows, "Lasting = state + market + county; place $\\times$ time = the three terms by window. The bootstrap row gives 95\\% intervals from 1,000 replicates resampling states, with hidden cells at 5." + placebo_note(o), size="\\scriptsize")
    r = pd.read_csv(o / "multilevel_us_removed.csv", dtype={"cell": str})
    r = r[(r.panel == "windows")].set_index(["cell", "from", "to"])
    br = pd.read_csv(o / "multilevel_us_boot_removed.csv", index_col=0)
    rows = []
    ctl = [100 * (1 - w.loc[(c, "ctl"), "var_lasting"] / w.loc[(c, "base"), "var_lasting"]) for c in CELLS]
    rows.append(["Controls (age, race, size, urban class, prescribing)"] + [num(x, 1) for x in ctl] + [f"{num(br.loc['controls_lasting', '2.5%'], 1)} to {num(br.loc['controls_lasting', '97.5%'], 1)}"])
    for to, lab, bk in (("distress", "Economic distress", "distress_lasting"), ("connect", "Connectivity (interstate, mail)", "connect_lasting"), ("early", "Earlier deaths, own hidden values", "early_lasting"), ("all", "All three", "all_lasting")):
        rows.append([lab] + [num(r.loc[(c, "ctl", to), "lasting_place"], 1) for c in CELLS] + [f"{num(br.loc[bk, '2.5%'], 1)} to {num(br.loc[bk, '97.5%'], 1)}"])
    rows.append("MID")
    for to, lab, bk in (("distress_t", "Economic distress by window", "distress_t_place_time"), ("connect_t", "Connectivity by window", "connect_t_place_time"), ("both_t", "Both by window", "both_t_place_time")):
        rows.append([lab + ", place $\\times$ time"] + [num(r.loc[(c, "ctl_t", to), "place_by_time"], 1) for c in CELLS] + [f"{num(br.loc[bk, '2.5%'], 1)} to {num(br.loc[bk, '97.5%'], 1)}"])
    t2 = table("Variance removed (\\%) when each predictor is added. Upper rows: lasting differences between places, beyond the controls (the controls row is relative to the model with no predictors). Lower rows: place $\\times$ time variance, when each predictor is allowed to vary by window.",
               "tab:s_removed", "lrrrrr", "Added & Hidden 1 & 5 & 9 & Imputed & Bootstrap 95\\% (5)", rows,
               "Negative values mean the component grew. Earlier deaths are 1985--1998 overdose deaths, each period with its own hidden values.")
    y = v[v.panel == "years"].set_index(["cell", "spec"])
    rows = []
    # 2026-11-19: once code/63's calendar fits are in the years variance table, the calendar-slope rows are measured
    # against cal_ctl, which has the calendar slopes too; until then the single cal_both row is measured against post_ctl and says so.
    has_cal = all((c, "cal_ctl") in y.index for c in CELLS)
    specs = [("post_distress", "Economic distress $\\times$ after arrival", "post_ctl"), ("post_connect", "Connectivity $\\times$ after arrival", "post_ctl"), ("post_both", "Both", "post_ctl")]
    specs += ([("cal_distress", "Economic distress $\\times$ after arrival, with calendar slopes", "cal_ctl"), ("cal_connect", "Connectivity $\\times$ after arrival, with calendar slopes", "cal_ctl"),
               ("cal_both", "Both, with calendar slopes", "cal_ctl")] if has_cal else [("cal_both", "Both, with calendar slopes, against a model without them", "post_ctl")])
    for spec, lab, base in specs:
        cells = []
        for c in CELLS:
            for k in ("st.tf", "market.tf"):
                cells.append(num(100 * (1 - y.loc[(c, spec), k] / y.loc[(c, base), k]), 1))
        rows.append([lab] + cells)
    t3 = table("Change after arrival: variance removed (\\%) from state-by-year and market-by-year departures in synthetic-opioid deaths, 2010--2020, relative to a model with the controls interacted with the years after arrival" + (", and the calendar-slope rows relative to that model with calendar slopes added." if has_cal else ". The last row adds calendar slopes as well, so it also counts what those slopes remove."),
               "tab:s_timing", "lrrrrrrrr", "Added & \\multicolumn{2}{c}{Hidden 1} & \\multicolumn{2}{c}{5} & \\multicolumn{2}{c}{9} & \\multicolumn{2}{c}{Imputed} \\\\ & State & Market & State & Market & State & Market & State & Market", rows)
    return t1 + t2 + t3


def levels(o):
    s = pd.read_csv(o / "multilevel_us_split_levels.csv")
    s = s[(s.panel == "windows") & (s.era == "all")]
    rows = []
    for ctl, lab in (("none", "No controls"), ("ctl", "Controls")):
        for term, tl in (("d_county", "County, gap from its zone"), ("d_zone", "Zone, gap from its state"), ("d_state", "State")):
            k = s[(s.controls == ctl) & (s.term == term)].set_index("bound")
            rows.append([lab if term == "d_county" else "", tl] + [bse(k.loc[b, "b"], k.loc[b, "se"]) for b in (1, 5, 9)])
    t1 = table("Economic distress at each level: county economic distress split into its gap from the commuting zone, the zone's gap from the state, and the state's level, in the same units (log rate per SD), all overdoses, 1999--2019.",
               "tab:s_levels", "llrrr", "& Level & Hidden 1 & 5 & 9", rows)
    p = pd.read_csv(o / "multilevel_us_by_period.csv").drop_duplicates(["bound", "window"])
    rows = [[f"{w}--{str(w + 2)[2:]}"] + [bse(p[(p.bound == b) & (p.window == w)].distress.iloc[0], p[(p.bound == b) & (p.window == w)].se.iloc[0]) for b in (1, 5, 9)] for w in sorted(p.window.unique())]
    t2 = table("Economic distress coefficient by window (log rate per SD), with the controls, from separate cross-classified models of each three-year window.",
               "tab:s_period", "lrrr", "Window & Hidden 1 & 5 & 9", rows)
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
        if oc == "synthetic":
            k = s[(s.run == "half-year clock, distress by connectivity") & (s.outcome == oc) & (s.term == "distress by interstate")].set_index("bound")
            rows.append(["", "Half-year dates, interaction", "Distress $\\times$ interstate"] + [bse(k.loc[b, "b"], k.loc[b, "se"]) if b in k.index else "--" for b in ("1", "3", "5", "9")])
            for spec, lab in (("post_both", "Multilevel, no calendar slopes"), ("cal_both", "Multilevel, calendar slopes")):
                for term, tl in (("distress:post", "Distress"), ("interstate:post", "Interstate")):
                    k = m[(m.panel == "years") & (m.spec == spec) & (m.term == term)].set_index("cell")
                    rows.append(["", lab if term.startswith("distress") else "", tl] + [bse(k.loc[c, "b"], k.loc[c, "se"]) if c in k.index else "--" for c in ("1", "imputed", "5", "9")])
            for run, lab in (("corner: hidden 1 before arrival, 9 after", "Hidden 1 before, 9 after, older dates"), ("corner: hidden 9 before arrival, 1 after", "Hidden 9 before, 1 after, older dates")):
                for term, tl in (("econ_distress", "Distress"), ("interstate", "Interstate")):
                    k = s[(s.run == run) & (s.term == term)]
                    rows.append(["", lab if term == "econ_distress" else "", tl, bse(k.b.iloc[0], k.se.iloc[0]), "", "", ""])
            # 2026-11-19: the same corners on the half-year dates, county and stacked designs
            if (o / "ref_corners_halfyear.csv").exists():
                hc = pd.read_csv(o / "ref_corners_halfyear.csv")
                for a_, b_ in ((1, 9), (9, 1)):
                    for des, dl in (("net of calendar", ""), ("stacked", ", stacked")):
                        run = f"half-year dates, hidden {a_} before and {b_} after, {des}"
                        for term, tl in (("hardship", "Distress"), ("interstate", "Interstate")):
                            k = hc[(hc.run == run) & (hc.term == term)]
                            rows.append(["", (f"Hidden {a_}, then {b_}, half-year" if not dl else "Same, stacked") if term == "hardship" else "", tl, bse(k.b.iloc[0], k.se.iloc[0]), "", "", ""])
            for term, tl in (("econ_distress", "Distress"), ("interstate", "Interstate")):
                k = s[(s.run == "clean counts, arrival net of calendar") & (s.term == term)].set_index("bound")
                rows.append(["", "Nothing hidden, older dates" if term == "econ_distress" else "", tl, bse(k.loc["lo", "b"], k.loc["lo", "se"]), bse(k.loc["hi", "b"], k.loc["hi", "se"]), "", ""])
            rows.append("MID")
    return table("Change in the economic distress and interstate-access gradients (log rate per SD) when fentanyl arrived in the state, by outcome and design. County effects, state-by-year and urban-class-by-year effects; ``net of calendar'' designs add year-specific slopes on economic distress, connectivity, prescribing, urban share and density. Errors clustered by state. Half-year dates are the first of two consecutive half-years with fentanyl at 1\\% of the state's 50 most reported drugs; the older annual dates are the first year with one fentanyl report per 100,000 residents. The multilevel rows use the half-year dates.",
                 "tab:s_arrival", "lllrrrr", "Outcome & Design & Gradient & Hidden 1 & 3 & 5 & 9", rows,
                 "Multilevel rows: columns are hidden cells at 1, imputed, 5 and 9; they enter the distress and interstate terms together, where model 6 of Table~4 in the article enters distress alone and gives $-$0.15. Corner rows use one hidden value before arrival and another after; the estimate is in the first column. Counties with nothing hidden: two samples of counties without hidden cells (first two columns). Heroin and prescription deaths are not clean comparisons after 2016, when many also involve fentanyl.",
                 long=True, size="\\scriptsize")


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
    t1 = table("Within racial groups: overdose deaths of each group on county economic distress (log rate per SD), with each group's own deaths and population, state effects and the model's controls.",
               "tab:s_race", "lllrrr", "Group & Part & Term & Hidden 1 & 3 & 9", rows, "$^*$ $p<.05$, errors clustered by state. Black deaths are zero in 45--59\\% of counties, and economic distress is the county's, not the group's.")
    a = pd.read_csv(o / "age_race_check_results.csv", dtype={"bound": str})
    rows = []
    for data in a.data.unique():
        for oc in a.outcome.unique():
            k = a[(a.data == data) & (a.outcome == oc)]
            if len(k) == 0:
                continue
            for spec in k.spec.unique():
                kk = k[k.spec == spec].set_index("bound")
                first_of_data = oc == a[a.data == data].outcome.iloc[0] and spec == k.spec.iloc[0]
                rows.append([esc(data) if first_of_data else "", esc(oc) if spec == k.spec.iloc[0] else "", esc(spec)] + [bse(kk.loc[b, "distress"], kk.loc[b, "se"]) if b in kk.index else "--" for b in BOUNDS_AR])
    t2 = table("Age and race composition and the economic distress gradient: economic distress coefficient (log rate per SD) as age and race shares are added.",
               "tab:s_agerace", "lll" + "r" * len(BOUNDS_AR), "Data & Outcome & Controls & Hidden 1 & Hidden 9 & State low & State high", rows,
               "Six states: deaths in 2021--2023 from six states' own published county counts, which are not suppressed like WONDER's; where a state shows a range, the low and high columns use its two ends.", long=True, size="\\scriptsize")
    return t1 + t2


def geographies(o):
    g = pd.read_csv(o / "two_geographies_results.csv")
    rows = [[esc(r.part), esc(r.test.replace("distress", "hardship")), str(int(r.n)), num(r.est, 2), num(r.se, 2) if not np.isnan(r.se) else "--", esc(str(r.extra).replace("za ", "earlier arrival ").replace("zx ", "hardship ").replace("distressed", "deprived"))] for r in g.itertuples()]
    ew = pd.read_csv(o / "europe_distress_results.csv")
    ew = ew[(ew["sample"] == "all") & (ew.outcome == "TOXICO") & (ew.measure == "distress")].iloc[0]
    rows.append(["Europe", "pooled hardship, country effects: other tests", str(int(ew.regions)), num(ew.b, 2), num(ew.se, 2), f"cluster p {ew.p:.4f}; wild bootstrap p {ew.p_wild:.2f}; jackknife p {ew.p_jackknife:.3f}"])
    t1 = table("Between and within markets: US state fentanyl deaths on arrival and hardship, Canada's provinces, and Europe's capital regions.", "tab:s_geo", "p{2.2cm}p{5.2cm}rrrp{4.6cm}", "Setting & Test & $n$ & Estimate & SE & Detail", rows,
               "US: pseudo-Poisson regressions of state fentanyl death rates on how early fentanyl arrived (standardized half-year date) and on population-weighted state economic distress; $R^2$ of log rates from weighted least squares. Europe: country slopes pooled by DerSimonian--Laird random effects; ``capital'' is the region holding the capital city.",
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
               "Capital hardship is in SD within the country. Capital rate ratio: the capital's death rate over the rest of the country's. Countries with three or four regions have wide intervals.",
               long=True, size="\\scriptsize")
    return t1 + t2


def rel_abs(o):
    r = pd.read_csv(o / "relative_absolute_results.csv")
    rows = []
    for s_ in r.setting.unique():
        k = r[r.setting == s_]
        for x in k.itertuples():
            lab = "US" if s_.startswith("US") else "England and Wales"
            rows.append([lab if x.Index == k.index[0] else "", x.period, str(x.hidden) if x.hidden else "--", num(x.rate_all, 1), num(x.q1, 1), num(x.q5, 1), num(x.ratio_q5_q1, 2), num(x.diff_q5_q1, 1), bse(x.slope, x.se)])
        rows.append("MID")
    return table("Relative and absolute gaps over time, without controls: death rates per 100,000 per year by quintile of hardship, the ratio and difference between the most and least deprived fifths, and the slope within states or regions (log rate per SD).",
                 "tab:s_relabs", "llrrrrrrr", "Setting & Period & Hidden & All & Q1 & Q5 & Q5/Q1 & Q5$-$Q1 & Slope (SE)", rows[:-1],
                 "US: all overdoses, counties; England and Wales: deaths involving any opiate, local authorities.", long=True)


def settings(o):
    e = pd.read_csv(o / "england_wales_results.csv")
    rows = []
    for run, lab in (("distress alone", "England and Wales: hardship alone"), ("distress, controls", "With age, ethnicity and size"), ("distress, controls, region", "With controls, within region"), ("distress, controls, force", "With controls, within police force")):
        k = e[(e.run == run) & (e.term == "distress")].set_index("window")
        rows.append([lab] + [f"{num(k.loc[w, 'rr'], 2)} ({num(k.loc[w, 'se'], 2)})" if w in k.index else "--" for w in ("1993-2000", "2001-2007", "2008-2013", "2014-2020")])
    t1 = table("England and Wales: deaths involving any opiate, 331 local authorities, on 2001 hardship. Rate ratio per SD (SE of the log coefficient).",
               "tab:s_ew", "lrrrr", "Model & 1993--2000 & 2001--2007 & 2008--2013 & 2014--2020", rows, "Errors clustered by police force, with a $G/(G-1)$ correction.")
    s = pd.read_csv(o / "other_settings_distress_results.csv")
    rows = []
    for r in s.itertuples():
        if r.setting.startswith("Scotland") or r.setting.startswith("England"):
            rows.append([esc(r.setting), r.period, str(r.units), f"{num(r.rr, 2)} ({num(r.se, 2)})", f"{num(r.rr_with_2000_04, 2)} ({num(r.se_with, 2)})" if not np.isnan(r.rr_with_2000_04) else "--", num(r.spearman, 2) if not np.isnan(r.spearman) else "--"])
        else:
            rows.append([esc(r.setting), r.period, str(r.units), "--", "--", f"{num(r.spearman, 2)} ($p$ = {num(r.perm_p, 2)})"])
    t2 = table("Scotland, Canada and Australia: rate ratio per SD of hardship, and rank correlations where units are few.",
               "tab:s_other", "p{5.2cm}lrrrr", "Setting & Period & Units & Rate ratio (SE) & With 2000--04 deaths & Rank correlation", rows,
               "Scotland: drug use deaths by council area, Annual Population Survey hardship. Canada and Australia: permutation $p$ is the share of permutations at or above the observed correlation, so values near 1 mean a strongly negative correlation."
               + canada_yearly(o),
               long=True, size="\\scriptsize")
    return t1 + t2


def ladder(o):
    k = pd.read_csv(o / "scale_ladder_results.csv")
    k = k[k.controls.isin(["none", "yes"])]
    # NRS renamed drug misuse deaths drug use deaths in its 2025 edition, with the same counts; the saved ladder keeps the old label.
    rows = [[esc(r.setting), esc(r.outcome.replace("drug misuse", "drug use")), esc(r.scale), esc(r.controls), str(int(r.units)), f"{r.mean_pop / 1e3:,.0f}" if r.mean_pop > 10 else "--", num(r.rr, 2), num(r.se, 2)] for r in k.itertuples()]
    t1 = table("The hardship link at every unit size each setting allows: Poisson rate ratio per SD of hardship within the parent units, with population weights.",
               "tab:s_ladder", "p{2.4cm}p{4.0cm}p{2.8cm}lrrrr", "Setting & Deaths & Units & Controls & $n$ & Mean pop. (000s) & Rate ratio & SE", rows,
               "Controls: US, share 65+, non-Hispanic white share and log prescribing; England and Wales, age and ethnicity shares; both with log population and its square. Australia's estimate is unweighted, so its mean population is left blank.",
               long=True, size="\\scriptsize")
    mt = pd.read_csv(o / "scale_ladder_results_meta.csv")
    rows = [[esc(r.set), str(int(r.settings)), str(int(r.positive)), num(r.rr, 3), num(r.se, 3), num(r.tau, 3), f"{num(r.pi_lo, 2)}--{num(r.pi_hi, 2)}", num(r.share_new_setting_negative, 2), num(r.i2, 2)] for r in mt.itertuples()]
    ms = pd.read_csv(o / "multilevel_settings.csv").drop_duplicates("sample")
    rows.append("MID")
    rows += [[f"One-stage multilevel: {esc(r.sample)}", "--", "--", num(np.exp(r.mean_slope), 3), num(r.se, 3), num(r.slope_sd, 3), "--", "--", "--"] for r in ms.itertuples()]
    t2 = table("Across settings at each one's finest scale: random-effects mean (rate ratio), between-setting SD ($\\tau$), 95\\% prediction interval for a new setting, and the expected share of new settings below 1.",
               "tab:s_meta", "p{4.6cm}rrrrrrrr", "Set & Settings & Positive & Mean & SE & $\\tau$ & Prediction interval & New $<1$ & $I^2$", rows,
               "One-stage rows: Poisson multilevel model with a random hardship slope by setting, so regions are weighted equally rather than by precision.", size="\\scriptsize")
    return t1 + t2


def history(o):
    p = pd.read_csv(o / "place_history_results.csv")
    rows = []
    for r in p.itertuples():
        rows.append([esc(r.setting), esc(r.fe), esc(r.later), num(r.none, 2), num(r.lag, 2), num(r.corr, 2), f"{num(r.corr_lo, 2)} to {num(r.corr_hi, 2)}", num(r.hist, 2), num(r.corr_hist, 2)])
    t1 = table("Earlier deaths: the economic distress coefficient (log rate per SD) without earlier deaths, with earlier deaths as a covariate, and corrected for noise in earlier deaths (control function); and the earlier-deaths coefficient.",
               "tab:s_history", "p{1.7cm}p{2.1cm}p{2.3cm}rrrrrr", "Setting & Comparison & Later period & None & With earlier & Corrected & 95\\% & History & History, corrected", rows,
               "England and Wales: earlier deaths are 1993--2000 opiate deaths. US: earlier deaths are 1985--1998 overdose deaths, with hidden values for earlier and later periods as listed.",
               long=True, size="\\scriptsize")
    w = pd.read_csv(o / "place_history_results_worlds.csv")
    rows = [[num(r.lasting, 2), esc(r.world), num(r.truth_direct, 2), num(r.no_control, 2), num(r.with_history, 2), num(r.corrected, 2), num(r.history_coef, 2)] for r in w.itertuples()]
    t2 = table("Simulated England and Wales: how the history test behaves when the true direct effect of hardship and the share of 1990s variation that lasts are known.",
               "tab:s_worlds", "lp{3cm}rrrrr", "Share lasting & World & True direct & No control & With history & Corrected & History coef.", rows,
               "Observed values: .28 without history, .18 with history and .21 to .18 after correction. A world without a direct effect in which half the 1990s variation lasts reproduces them.", size="\\scriptsize")
    return t1 + t2


def blows(o):
    p = pd.read_csv(o / "plant_loss_results.csv")
    rows = []
    for run in [x for x in p.run.unique() if x.startswith("continuous")]:
        k = p[p.run == run].set_index("bound")
        rows.append([esc(run.replace("continuous, ", "")[:95])] + [bse(k.loc[b, "b"], k.loc[b, "se"]) + f" [{num(k.loc[b, 'p'], 3)}]" for b in (1, 5, 9)])
    for run in ("after, windows 1-3, 2005-2011 events", "before: reference vs prior window"):
        for thr in (0.01, 0.02):
            k = p[(p.run == run) & (p.thr == thr)].set_index("bound")
            if len(k):
                rows.append([esc(f"Large-plant events ({thr:.0%} of jobs): {run}")] + [bse(k.loc[b, "b"], k.loc[b, "se"]) + f" [{num(k.loc[b, 'p'], 3)}]" if b in k.index else "--" for b in (1, 5, 9)])
    t1 = table("Manufacturing job loss and large-plant events, County Business Patterns, commuting zones: later overdose deaths (log rate per SD or per event).",
               "tab:s_plants", "p{8.6cm}rrr", "Measure and comparison & Hidden 1 & 5 & 9", rows,
               "[$p$] in brackets. Jobs withheld for disclosure are filled at the midpoint of the size class; at the floor and ceiling the later change is .07 and .08--.09.", size="\\scriptsize")
    t = pd.read_csv(o / "trade_shock_results.csv")
    rows = [[str(r.suppressed_as), bse(r.T1_rf, r.T1_se) + f" [{num(r.T1_p, 3)}]", num(r.F, 1), bse(r.T2_rf, r.T2_se) + f" [{num(r.T2_p, 3)}]", bse(r.PRE_rf, r.PRE_se) + f" [{num(r.PRE_p, 3)}]", bse(r.T3_rf, r.T3_se) + f" [{num(r.T3_p, 3)}]", esc(r.reading)] for r in t.itertuples()]
    t2 = table("Import competition from China (commuting zones, Autor, Dorn and Hanson's shock): reduced-form effect on later overdose deaths (T1), first-stage $F$, a second outcome window (T2), a pre-period placebo (PRE), and the hardship-gradient test (T3).",
               "tab:s_trade", "lrrrrrl", "Hidden & T1 & $F$ & T2 & Pre-period & T3 & Reading", rows, "[$p$] in brackets.", size="\\scriptsize")
    m = pd.read_csv(o / "medicaid_results.csv")
    rows = []
    for run, term, lab in (("average effect of expansion", "ex", "Average effect of expansion"), ("by distress", "ex:econ_distress", "Expansion $\\times$ economic distress"), ("by distress and uninsurance", "ex:ui13", "Expansion $\\times$ 2013 uninsurance"), ("average effect, within division", "ex", "Average effect, within census division")):
        for oc in ("all_overdose", "synthetic"):
            k = m[(m.run == run) & (m.term == term) & (m.outcome == oc)].set_index("bound")
            if len(k):
                rows.append([lab if oc == "all_overdose" else "", esc(oc.replace("_", " "))] + [bse(k.loc[b, "b"], k.loc[b, "se"]) + f" [{num(k.loc[b, 'p'], 3)}]" if b in k.index else "--" for b in (1, 3, 5, 9)])
    t3 = table("Medicaid expansion: county overdose deaths, state expansion dates (KFF), county and year effects.",
               "tab:s_medicaid", "p{4.2cm}lrrrr", "Term & Outcome & Hidden 1 & 3 & 5 & 9", rows,
               "[$p$] in brackets. Expansion states' deaths were already rising before 2014, so the average effect is read as descriptive.", size="\\scriptsize")
    return t1 + t2 + t3


def urban(o):
    u = pd.read_csv(o / "urban_check_results.csv")
    bounds = [b for b in sorted(u.bound.dropna().unique())]
    rows = []
    for run in u.run.unique():
        for oc in u[u.run == run].outcome.unique():
            k = u[(u.run == run) & (u.outcome == oc)]
            for term in ("econ_distress", "urban", "interstate"):
                kk = k[k.term == term].set_index("bound")
                if len(kk):
                    nh = kk[kk.index.isna()]
                    rows.append([esc(run) if term == "econ_distress" else "", esc(oc.replace("_", " ")) if term == "econ_distress" else "", {"econ_distress": "Distress", "urban": "Urban share", "interstate": "Interstate"}.get(term, esc(term))] + [bse(kk.loc[b, "b"], kk.loc[b, "se"]) if b in kk.index else "--" for b in bounds] + [bse(nh.b.iloc[0], nh.se.iloc[0]) if len(nh) else "--"])
    return table("Urbanness: change in synthetic-opioid gradients after arrival for urban share, economic distress and interstate access, with and without size by arrival, and among counties with nothing hidden.",
                 "tab:s_urban", "p{3.4cm}p{2.0cm}l" + "r" * (len(bounds) + 1), "Run & Outcome & Term & " + " & ".join(f"Hidden {b:.0f}" for b in bounds) + " & Nothing hidden", rows,
                 "Urban share's term falls with the hidden value and with size controls, and is .12 among counties with nothing hidden.", long=True, size="\\scriptsize")


def market(o):
    d = pd.read_csv(o / "market_distress_results.csv")
    rows = [[str(r.suppressed_as), bse(r.D1_beta, r.D1_se) + f" [{num(r.D1_p, 4)}]", bse(r.D0_beta, r.D0_se), bse(r.M1_beta, r.M1_se) + f" [{num(r.M1_p, 3)}]", num(r.M2_p, 3), f"{num(r.A, 2)} ({num(r.A_lo, 2)} to {num(r.A_hi, 2)})", num(r.A_placebo_pct, 2), esc(r.reading)] for r in d.itertuples()]
    return table("Market supply test: overdose deaths 2010--2021 pooled, US counties. D1, economic distress within drug market (wild score bootstrap over states); D0, economic distress within state only; M1, the market's 2000--2003 heroin-supply score within state (permutation); M2, real market catchments against placebo catchments; A, the share of the economic distress coefficient that market effects remove.",
                 "tab:s_market", "lrrrrrrl", "Hidden & D1 & D0 & M1 & M2 $p$ & A (95\\%) & A, placebo pct. & Reading", rows,
                 "[$p$] in brackets. The reading ``despair'' means that economic distress keeps its gradient within markets and that the market measure leaves deaths unexplained.", size="\\scriptsize")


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
               "Controls: share aged 65 and over, non-Hispanic white share, prescribing, and log population with its square.", long=True)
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
               "tab:s_index2010_multilevel", "llrrrr", "Component & Economic distress index & Hidden 1 & 5 & 9 & Imputed", rows,
               "For departures after arrival, the 2008--2012 index replaces the 2000 index in both its main effect and its post-arrival term, and the comparison is with the controls model that holds the same index. Negative values: the component grew. "
               + ("Departures after arrival use the half-year dates." if (o / "ref_index_2010_multilevel.csv").exists() else "The years panel was not run with imputed cells."))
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
        rows.append([esc(span[0].upper() + span[1:])] + [num(100 * k.loc[("arrival", b), "est"], 0) for b in (1, 9)] + times
                    + [num(100 * k.loc[("state hardship", b), "est"], 0) for b in (1, 9)])
    return table("Between states: the share of the variation in log fentanyl death rates that arrival and state economic distress explain (\\%), for the pooled years and for the same span after each state's own arrival.",
                 "tab:s_fixedspan", "p{6.4cm}rrrrrr",
                 "Rate measured over & \\multicolumn{2}{c}{Arrival, $R^2$} & \\multicolumn{2}{c}{Rate per year earlier} & \\multicolumn{2}{c}{Economic distress, $R^2$} \\\\ & Hidden 1 & 9 & 1 & 9 & 1 & 9", rows,
                 "The 48 contiguous states and the District of Columbia, weighted by population. Deaths with a drug-poisoning underlying cause and T40.4 among the multiple causes, by state and year: 1999--2020 from the Multiple Cause of Death file, and 2021--2024 from annual counts in the provisional file. For a state whose arrival falls in year $Y$, years 1 to $k$ are the calendar years $Y+1$ to $Y+k$. Hidden cells of 1--9 are set to 1 or to 9.",
                 size="\\scriptsize")


def review_checks(o):
    """Checks the cross-paper review of 2026-11-13 asked for: the fixed span without uncertain dates and with the eastern heroin market (code/54), and Europe by period (code/30)."""
    import re
    f = pd.read_csv(o / "arrival_fixed_span_2026-11-12.csv")
    f = f[f.test.str.startswith("check")]
    rows = []
    for key, lab in (("2014-2020 pooled", "2014--2020 pooled"), ("years 1 to 3 after the arrival year", "Years 1 to 3 after the arrival year"), ("2022-2024, when every state had been reached", "2022--2024")):
        k = f[f.test.str.contains(key, regex=False)]
        def cell(what, pat=None):
            v = k[k.test.str.endswith(what)].sort_values("hidden")
            if pat is None:
                return " to ".join(num(100 * x, 0) for x in sorted(v.est))
            return " to ".join(sorted(re.search(pat, n).group(1) for n in v.note))
        rows.append([lab, cell("without four states with uncertain dates"), cell("on eastern powder market"), cell("on eastern powder market", r"([+-][0-9.]+) log"),
                     cell("on arrival and eastern powder market", r"([0-9.]+) times")])
    t1 = table("Between states, two checks: arrival's share without the four states whose arrival dates are least certain, and the eastern powder-heroin markets at each span.",
               "tab:s_review", "p{5.2cm}p{2.6cm}p{2.2cm}p{2.4cm}p{2.6cm}",
               "Rate measured over & Arrival, $R^2$ (\\%), 45 states & East, $R^2$ (\\%) & East, log points & Rate per year earlier, with East", rows,
               "Ranges cover hidden cells at 1 and 9. The four states are Nevada, North Dakota, South Dakota and Utah, whose arrival dates have a bootstrap SD above a year. East marks the states whose heroin markets sold white powder. Models as in Table~\\ref{tab:s_fixedspan}." + powder_unweighted(o),
               size="\\scriptsize")
    e = pd.read_csv(o / "europe_distress_results.csv")
    e = e[(e["sample"] == "all") & (e.outcome == "TOXICO") & (e.measure == "distress")]
    rows = [[r.period.replace("-", "--"), str(int(r.regions)), str(int(r.countries)), bse(r.b, r.se), num(100 * (r.rr - 1), 0)] for r in e.itertuples()]
    t2 = table("Europe by period: drug-dependence deaths on regional hardship within countries (log rate per SD).", "tab:s_europe_period", "lrrrr",
               "Years & Regions & Countries & Coefficient (SE) & \\% per SD", rows, size="\\scriptsize")
    return t1 + t2


def noeffect(o):
    """What filling hidden counts alone does to the change at arrival (code/55, 100 simulated worlds with no change)."""
    z = pd.read_csv(o / "noeffect_sim_summary.csv").set_index(["design", "fill", "term"])
    cell = lambda d, f, t: f"{num(z.loc[(d, f, t), 'mean'], 2)} ({num(z.loc[(d, f, t), 'q05'], 2)} to {num(z.loc[(d, f, t), 'q95'], 2)})"
    rows = [["Nothing hidden" if f == 0 else str(f)] + [cell(d, f, t) for d in ("half-year", "annual") for t in ("hardship", "interstate")] for f in (0, 1, 3, 5, 9)]
    return table("What filling hidden counts alone produces: the change in each gradient at arrival (log rate per SD) in 100 simulated worlds with the gradient unchanged, mean and 5th to 95th percentile.",
                 "tab:s_noeffect", "lrrrr", "Hidden cells filled with & \\multicolumn{2}{c}{Half-year dates} & \\multicolumn{2}{c}{Older annual dates} \\\\ & Economic distress & Interstate & Economic distress & Interstate", rows,
                 "Deaths were drawn from the county model of Table~\\ref{tab:s_arrival} with its terms at arrival removed and hidden cells at 3; counts of 1--9 were then hidden and filled, and the model refitted.",
                 size="\\scriptsize")


def noeffect_designs(o):
    """2026-11-19: every design of change at arrival against its own no-effect worlds.
    Each cell gives the observed change and, below it, the 5th to 95th percentile of 100 worlds with no change; an asterisk marks an
    observed change outside that band, the rule shared with the companion county study."""
    # 2026-12-02: the 1,000 worlds replace the first 100; the imputed fills stay at 100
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
    fi = o / "ref_mlsim_imp_summary.csv"   # the multilevel models' imputed fills
    if fi.exists():
        zi = pd.read_csv(fi, dtype={"fill": str})
        zi["design"] = zi.design.str.strip().str.replace(r"\s+", " ", regex=True)
        z = pd.concat([z, zi[zi.fill == "imputed"]])
    rows = []
    for des, dl in (("net of calendar", "County effects"), ("stacked", "Stacked"), ("hardship by interstate", "Interaction"),
                    ("multilevel, no calendar slopes", "Multilevel"), ("multilevel, calendar slopes", "Multilevel, calendar")):
        terms = (("hardship_by_interstate", "Distress $\\times$ interstate"),) if des == "hardship by interstate" else (("hardship", "Distress"), ("interstate", "Interstate"))
        for i, (t, tl) in enumerate(terms):
            cells = []
            for fl in ("1", "3", "5", "9"):
                k = z[(z.design == des) & (z.fill == fl) & (z.term == t)]
                if k.empty or (des, fl, t) not in obs:
                    cells.append("--")
                    continue
                b, lo, hi = obs[(des, fl, t)], k.q05.iloc[0], k.q95.iloc[0]
                cells.append(f"{num(b, 2)}{'*' if b < lo or b > hi else ''} [{num(lo, 2)}, {num(hi, 2)}]")
            rows.append([dl if i == 0 else "", tl] + cells)
    imp = []
    for des, dl in (("multilevel, no calendar slopes", "without calendar slopes"), ("multilevel, calendar slopes", "with calendar slopes")):
        for t, tl in (("hardship", "distress"), ("interstate", "interstate")):
            k = z[(z.design == des) & (z.fill == "imputed") & (z.term == t)]
            if len(k) and (des, "imputed", t) in obs:
                b, lo, hi = obs[(des, "imputed", t)], k.q05.iloc[0], k.q95.iloc[0]
                imp.append(f"{num(b, 2)}{'*' if b < lo or b > hi else ''} [{num(lo, 2)}, {num(hi, 2)}] for {tl} {dl}")
    imp = (" With imputed cells, simulated in 100 worlds, the multilevel models gave " + ", ".join(imp) + ".") if imp else ""
    return table(f"Each design of change at arrival against its own no-effect worlds, half-year dates, synthetic-opioid deaths: the observed change (log rate per SD) and, in brackets, the 5th to 95th percentile of the change that filling hidden counts produces in {nw:,} simulated worlds with no change.",
                 "tab:s_noeffect_designs", "llrrrr", "Design & Gradient & Hidden 1 & 3 & 5 & 9", rows,
                 "An asterisk marks an observed change outside the band. Stacked is the design stacked by arrival cohort, and the multilevel model is shown without and with calendar slopes. Worlds were drawn from each design's own model with its terms at arrival removed. The multilevel models were simulated with hidden cells at 1, 5 and 9 and with imputed cells." + imp,
                 size="\\scriptsize\\setlength{\\tabcolsep}{3pt}")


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
    return table("Shares of variance (\\%) with a Census-division intercept and division-by-time term added beside state and drug market: share without divisions / with them.",
                 "tab:s_division", "llrrrr", "Model & Component & Hidden 1 & 5 & 9 & Imputed", rows[:-1],
                 "The nine Census divisions. Shares are of all variance in log death rates, as in Table~\\ref{tab:s_shares}.", size="\\scriptsize")


def shapley(o):
    """2026-11-19: economic distress's share of lasting variance by order of entry."""
    f = o / "ref_shapley_lasting.csv"
    if not f.exists():
        return ""
    z = pd.read_csv(f, dtype={"cell": str})
    rows = []
    for b, bl in (("economic distress", "Economic distress"), ("demography", "Age, race, size, urban class"), ("prescribing", "Prescribing"), ("connectivity", "Connectivity")):
        k = z[z.block == b].set_index("cell")
        rows.append([bl] + [f"{num(k.loc[c, 'first'], 1)} / {num(k.loc[c, 'last'], 1)} / {num(k.loc[c, 'shapley'], 1)}" for c in CELLS])
    k = z[z.block == "economic distress"].set_index("cell")
    rows.append(["Economic distress, prescribing left out (Shapley)"] + [num(k.loc[c, "no_rx"], 1) for c in CELLS])
    rows.append(["All four blocks together"] + [num(k.loc[c, "all_four"], 1) for c in CELLS])
    return table("Share of all lasting variance between places (\\%) removed by each block of predictors: entered first / entered last / averaged over every order of entry (Shapley). All overdose deaths, seven three-year windows, 1999--2019.",
                 "tab:s_shapley", "lrrrr", "Block & Hidden 1 & 5 & 9 & Imputed", rows,
                 "From the 16 models with every subset of the four blocks. Entered first: the share a block removes from the model with no predictors; entered last: from the model with the other three.",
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
    return table("The economic distress gradient within states with and without disability (any disability at ages 21--64) in the index: log rate per SD (SE), hidden cells at 1; at 9.",
                 "tab:s_disability", "p{3.4cm}p{1.9cm}p{3.2cm}p{3.2cm}p{3.2cm}", "Deaths & Controls & Six-part index & Without disability & Disability alone", rows,
                 "Pseudo-Poisson models with state effects and population weights, errors clustered by state. The five-part index is the first principal component of the other five measures; it correlates .99 with the six-part index and .76 with disability. Controls here are age 65 and over, white share, log population and its square, urban class and prescribing.",
                 size="\\scriptsize")


def border(o):
    """Distance from the Mexican border and the lasting differences between places."""
    d = pd.read_csv(o / "border_distance_multilevel.csv", dtype={"cell": str})
    cells = ("1", "5", "9", "imputed")
    rows = []
    for spec, lab in (("border", "Border travel time"), ("distress", "Economic distress"), ("border_distress", "Both")):
        for part, pl in (("lasting place", "Lasting place"), ("state", "State"), ("market", "Drug market"), ("county", "County")):
            k = d[(d.spec == spec) & (d.part == part)].set_index("cell").removed
            rows.append([lab if part == "lasting place" else "", pl] + [num(k[c], 1) for c in cells])
        rows.append("MID")
    for part, pl in (("coefficient border", "Border travel time"), ("coefficient border2", "Its square")):
        k = d[(d.spec == "border") & (d.part == part)].set_index("cell")
        rows.append(["Coefficient (SE)" if part.endswith("border") else "", pl] + [bse(k.loc[c, "b"], k.loc[c, "se"], 3) for c in cells])
    return table("Distance from the Mexican border: variance removed beyond the controls (\\%) when road travel time to the nearest Mexican-border port of entry is added to the models of lasting differences between places.",
                 "tab:s_border", "llrrrr", "Added to the controls & Component & Hidden 1 & 5 & 9 & Imputed", rows,
                 "Cross-classified Poisson models of all overdoses in seven three-year windows, as in Table~\\ref{tab:s_removed}. Border travel time is the log of road travel time from the county to the nearest port of entry on the Mexican border, standardized, entered with its square. It correlates $-.25$ with economic distress and .12 with interstate access. A negative value means the component grew. Coefficients are log rate per SD.")


def yearly(o):
    """Arrival's share of the variation between states, year by year."""
    import re
    f = pd.read_csv(o / "arrival_fixed_span_2026-11-12.csv")
    f = f[f.test.str.startswith("by year")]
    f["year"] = f.test.str.extract(r"by year, (\d{4})")[0]
    k = f.set_index(["year", "hidden"])
    rows = [[y] + [num(100 * k.loc[(y, b), "est"], 0) for b in (1, 9)] + [re.search(r"(-?\d+)% lower", k.loc[(y, b), "note"]).group(1) for b in (1, 9)] for y in dict.fromkeys(f.year)]
    return table("Between states, year by year: the share of the variation in log fentanyl death rates that the arrival date explains (\\%), and how much lower the rate was per year of later arrival (\\%).",
                 "tab:s_yearly", "lrrrr", "Year & \\multicolumn{2}{c}{Arrival, $R^2$} & \\multicolumn{2}{c}{Lower per year later} \\\\ & Hidden 1 & 9 & 1 & 9", rows,
                 "The 48 contiguous states and the District of Columbia, weighted by population, with the half-year arrival dates. Deaths and populations as in Table~\\ref{tab:s_fixedspan}, with annual counts in every year.")


def staggered(o):
    """2026-11-20: the change in the gradient at arrival under the cohort-by-cohort estimator (code/73, Sun and Abraham)."""
    f = o / "ref_a_summary.csv"
    if not f.exists():
        return ""
    a = pd.read_csv(f)
    a = a[a.quantity == "overall"]
    sa = a[a.design.eq("county, change in the index gradient, weights pop2000") & a.rule.eq("half") & a.estimator.str.contains("county Poisson")]
    sets = [("Two-way fixed effects", a[a.design.eq("county, paper's model") & a.rule.eq("post share")]),
            ("Cohort by cohort, never-reached controls", sa[sa.estimator.str.contains("never treated, 6 states")]),
            ("Cohort by cohort, with the 2020 cohort", sa[sa.estimator.str.contains("last cohort 2020")])]
    rows = []
    for lab, k in sets:
        k = k.set_index("fill")
        assert len(k) == 4
        rows.append([lab] + [f"{num(k.b[fl])} [{num(k.lo[fl])}, {num(k.hi[fl])}]" for fl in (1, 3, 5, 9)])
    j = pd.read_csv(o / "ref_chk_jk_sa.csv", dtype={"dropped": str})
    j = j[(j.ctrl == 0) & (j.dropped != "none")]
    se = float(np.sqrt((len(j) - 1) / len(j) * ((j.b - j.b.mean()) ** 2).sum()))
    return table("Change in the economic distress gradient of synthetic-opioid deaths at fentanyl's arrival, county Poisson models with the paper's fixed effects and calendar slopes: two-way fixed effects and the cohort-by-cohort estimator (log rate per SD, 95\\% interval).",
                 "tab:s_staggered", "lrrrr", "Estimator & Hidden 1 & 3 & 5 & 9", rows,
                 f"Intervals use errors clustered by state. The first row is the paper's model. The controls of the second row are the six states not reached by 2020, and those of the third add the 2020 cohort in the years before 2020. In the cohort-by-cohort rows a state counts as reached from the first year at least half of which lies after its arrival date. Leaving out one state at a time, with hidden cells at 5 and the six never-reached states as controls, gives a jackknife standard error of {num(se)}.",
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
        rows.append([lab, str(dated), str(first), rho, num(a.r2), num(a.rate_ratio_per_year_earlier), num(b.r2)])
    nst = int(r.loc[("lims_first1", "2014-2020 pooled")].n)
    return table("Arrival dated by first detection and by prevalence in two laboratory systems: how each date relates to the paper's date and how much of the differences between states in fentanyl death rates it explains.",
                 "tab:s_dates", "lrrrrrr", "Date & Dated & At start & Rank & $R^2$ pooled & Ratio & $R^2$ after",
                 rows, f"Dated: states with a date. At start: states dated in the series' first half-year. Rank: rank correlation with the paper's date. $R^2$ pooled and Ratio: the share of the differences between states in 2014--2020 death rates that the date explains, and the rate ratio per year of earlier arrival. $R^2$ after: the share explained over years 1 to 3 after arrival. The DEA rows use fentanyl exhibits: the first, the first of two consecutive half-years with one, and the first of two in which fentanyl was a tenth of fentanyl and heroin exhibits. NFLIS is the public half-year series from 2011, and the DEA file gives analysed exhibits by state and month for 2010--2022, by a drug category that holds almost no fentanyl before 2014. The $R^2$ and rate ratios are from weighted regressions of the log state death rate on the date, hidden cells at 5, for the {nst} of the 49 units with every date; the DEA file pools four states, which are left out.",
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
    return table("The registered test among Massachusetts' 351 cities and towns: the economic distress gradient of opioid-related overdose deaths, 2012--2021, its level, its change from 2012--2016 to 2017--2021 and its path (log rate per town SD; standard errors in parentheses, 95\\% interval in brackets).",
                 "tab:s_ma", "lrrrrrr", "Model & Deaths & Level & Earlier & Later & Change & Path", rows,
                 f"Poisson models of residents' deaths by town and year with a population offset and county-by-year effects, errors clustered by town. Level: all years. Earlier and Later: 2012--2016 and 2017--2021. Path: the mean yearly gradient of 2019--2021 less that of the earlier period. The series by town of occurrence begins in 2015, so its earlier period is 2015--2016. Year by year the registered model's gradient was {by}.",
                 size="\\scriptsize")


def indiana(o):
    """2026-11-20: Indiana's counties with the market measured from seizures (code/83, refitted by code/83b)."""
    f = o / "ref_g_in_check_fixest.csv"
    if not f.exists():
        return ""
    c = pd.read_csv(f)
    rows = []
    for head, spec, terms in (("Level, 2017--2019", "L 2017: distress alone", [("Economic distress, alone", "distress")]),
                              ("", "L 2017: with the market", [("Economic distress", "distress"), ("Heroin market, 2010--2013", "H"), ("Pill market, 2010--2013", "P"), ("Other rows, 2010--2013", "V")]),
                              ("Change, 2011--2013 to 2017--2019", "C: change, with the market", [("Economic distress", "distress:late"), ("Heroin market, 2010--2013", "late:H"), ("Pill market, 2010--2013", "late:P"), ("Other rows, 2010--2013", "late:V")]),
                              ("Change, 45 counties", "S: counties with F", [("Economic distress", "distress:late"), ("Heroin market, 2010--2013", "late:H"), ("Fentanyl's share, 2017--2019", "late:F")])):
        for i, (lab, term) in enumerate(terms):
            k = c[(c.spec == spec) & (c.term == term)].set_index("fill")
            assert len(k) == 3, (spec, term)
            rows.append([head if i == 0 else "", lab] + [bse(k.b[v], k.se[v]) for v in (1, 5, 9)] + [f"[{num(k.lo[5])}, {num(k.hi[5])}]"])
    return table("Indiana's counties, with the drug market measured from state police laboratory rows: economic distress and the market as predictors of overdose deaths and of their change (log rate per SD; standard errors in parentheses).",
                 "tab:s_in", "llrrrr", "Model & Term & Hidden 1 & 5 & 9 & 95\\% interval (5)", rows,
                 "Poisson models of all overdose deaths with person-years as the offset, 91 counties without Marion. Level: robust errors. Change: county and window effects, each term interacted with the later window, errors clustered by county. Market measures are log rows per resident, standardized; fentanyl's share runs from 0 to 1 and is not standardized.",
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
    return table("The economic distress gradient of synthetic-opioid deaths within states by years since fentanyl arrived, US counties, 2010--2024 (log rate per SD; standard errors in parentheses).",
                 "tab:s_event", "lrrrr", "Years since arrival & Hidden 1 & 5 & 9 & States reached 2014--2018, hidden 5", rows,
                 "Poisson models with a log population offset, state-by-year effects, the controls by year and urban class by year; errors clustered by state. Year 0 is the calendar year of arrival. "
                 "The first three columns use every state; the last keeps the 34 states reached in 2014--2018. The lower rows are differences between mean gradients from the same model.",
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
                 "tab:s_states", "lllrrrrrrr", "Deaths & Model & Hidden & Positive & Interval above 0 & Interval below 0 & Median & Middle half & SD between states & Below 0 (\\%)", rows,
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
                 "Seven states are above a fifth in 2014--2020 and three over the years after arrival.",
                 size="\\scriptsize")


def placebo_note(o):
    """2026-11-27: the real drug markets against the placebo maps, from the summary line of the placebo fits."""
    f = o / "ref_placebo200_19039199.out"
    if not f.exists():
        return ""
    line = [l for l in f.read_text().splitlines() if l.startswith("placebos")][0]
    n = int(re.search(r"placebos (\d+)", line).group(1))
    real, med, share = (float(x) for x in re.search(r"market variance real ([0-9.]+) placebo median ([0-9.]+) share of placebos below real ([0-9.]+)", line).groups())
    return (f" With hidden cells at 5, the drug markets' variance was {real:.4f}, against a median of {med:.4f} across {n} placebo maps of random regions, "
            f"and exceeded {round(share * n)} of the {n}.")


def state_dates(o):
    """2026-11-27: each state's half-year arrival date and its bootstrap SD."""
    root = o.resolve().parent
    f, u = root / "data/strengthen/analogue_state_timing.csv", root / "companion/out/halfyear/arrival_dates_uncertainty.csv"
    if not (f.exists() and u.exists()):
        return ""
    t = pd.read_csv(f).merge(pd.read_csv(u)[["state", "arr_p1_persist_sd"]], on="state").sort_values(["arr_p1_persist", "state"])
    assert len(t) == 51
    cell = [[r.state, f"{int(r.arr_p1_persist)}, {'first' if r.arr_p1_persist % 1 < .5 else 'second'} half", num(r.arr_p1_persist_sd, 1)] for r in t.itertuples()]
    rows = [cell[i] + cell[i + 17] + cell[i + 34] for i in range(17)]
    late = int((t[~t.state.isin(["AK", "HI"])].arr_p1_persist >= 2019).sum())
    return table("Fentanyl's arrival by state: the first half-year in which fentanyl was at least 1\\% of the 50 most reported drugs in the state's laboratory reports and stayed there, in order of arrival.",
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
            rows.append([esc(design.capitalize()) if kind == "poisson" else "", kinds[kind], num(h.hidden_mean, 1), num(h["mean"]),
                         f"{num(h.q025)} to {num(h.q975)}", f"{num(h['min'])} to {num(h['max'])}", f"{100 * h.share_below_zero:.0f}",
                         num(i["mean"]), f"{num(i.q025)} to {num(i.q975)}"])
    return table(f"Random fills of the hidden county-years: the change in each gradient of synthetic-opioid deaths at arrival (log rate per SD) over {nd:,} draws, half-year dates.",
                 "tab:s_rfill", "llrrllrrl", "Design & Draw & Mean hidden & Distress & 95\\% of draws & All draws & Negative (\\%) & Interstate & 95\\% of draws", rows,
                 "Realistic: each hidden county-year drawn from its own Poisson mean, truncated to 1--9, from the net-of-calendar model with hidden cells at 3; "
                 "uniform: every value from 1 to 9 equally likely. Mean hidden: the average drawn value; national totals imply 2.3 to 3.1. Each draw refits the design; "
                 "the fixed fills 1, 3, 5 and 9 refitted the same way reproduce Table~\\ref{tab:s_arrival}. Negative: the share of draws with a negative change in the distress gradient. "
                 "The hardship-by-interstate design has no calendar slopes, so its distress term is the change at mean interstate access, as in Table~\\ref{tab:s_noeffect_designs}.",
                 size="\\scriptsize")


def stride_origin(o):
    """2026-12-02: heroin origin measured from DEA's STRIDE samples beside the white-powder flag (code/96)."""
    f = o / "ref_stride_origin.csv"
    if not f.exists():
        return ""
    z = pd.read_csv(f)
    v = z[z.part.str.startswith("codes against")].set_index("item").est
    k = z[(z.hidden == 1) & z.model.notna()]
    lab = {("all coded records", "share"): "All coded records, states with 20 or more", ("all coded records", "shrunk"): "All coded records, every state, shrunk",
           ("monitor-program purchases only", "share"): "Monitor-program purchases, states with 20 or more", ("monitor-program purchases only", "shrunk"): "Monitor-program purchases, every state, shrunk"}
    rows = []
    for (s, ver), name in lab.items():
        g = k[(k["sample"] == s) & (k.version == ver)].set_index("model")
        rows.append([name, str(int(g.loc["share", "n"])), f"{100 * g.loc['share', 'est']:.0f}", num(g.loc["share", "b_share"], 3), f"{100 * g.loc['flag', 'est']:.0f}",
                     num(g.loc["flag", "b_flag"]), num(g.loc["both", "b_share"], 3), num(g.loc["both", "b_flag"]), num(g.loc["share", "corr"])])
    return table("Heroin origin measured from DEA's samples: log fentanyl death rates over years 1 to 3 after each state's arrival year on the South American share of its origin-coded heroin, 1998--2007, "
                 "beside the eastern white-powder classification of the main text.",
                 "tab:s_stride", "p{4.6cm}rrrrrrrr", "Sample & States & Share, $R^2$ (\\%) & Per 10 points & Flag, $R^2$ (\\%) & Flag & Both: share & Both: flag & Correlation", rows,
                 "Population-weighted least squares, hidden counts at 1; at 9 the figures are the same. Share: per 10 percentage points of South American heroin. Flag: log points for the white-powder states, "
                 "which over all 49 units gives the main text's .36 and 18\\%. Shrunk: each state's share pulled toward the national share with the weight of 20 records. "
                 f"The signature codes, which the deposit gives without a legend, were read against DEA's Domestic Monitor Program reports for 2000--2003, by state: "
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
    f3 = o / "ref_placebo_k_summary.csv"   # placebo maps with the same number of regions
    k3 = pd.read_csv(f3).set_index("regions") if f3.exists() else None
    maps = [("heroin markets", 22, "market", "Heroin markets, 22"), ("social connectedness", 10, "sci10", "Social ties, 10"),
            ("social connectedness", 22, "sci22", "Social ties, 22"), ("social connectedness", 50, "sci50", "Social ties, 50")]
    pa, pb = [], []
    for m, k, key, name in maps:
        g = a[(a["map"] == m) & (a.regions == k)].set_index("hidden")
        five = g.loc[5]
        pa.append(" & ".join([name] + [f"{100 * g.loc[h, 'region_share']:.1f}" for h in (1, 5, 9)]
                             + [str(int(round(200 * five.placebos_below))), f"{100 * five.region_by_window_share:.1f}", str(int(round(200 * five.placebos_below_by_window)))]
                             + ([str(int(k3.loc[k, 'maps_beaten'])), str(int(k3.loc[k, 'maps_beaten_by_window']))] if (k3 is not None and m != 'heroin markets') else ['', ''])) + " \\\\")
        c = b[b["map"] == key].set_index(["outcome", "hidden"]).placebos_below
        pb.append(" & ".join([name] + [num(c[(oc, h)]) for oc in ("od", "alcohol", "suicide") for h in (1, 5, 9)]) + " \\\\")
    return "\n".join([
        "\\begin{table}[H]", "\\centering", "\\scriptsize",
        "\\caption{Regions drawn from social ties between counties against the heroin markets and 200 placebo maps of random regions: (A) in the model of seven windows; "
        "(B) in county deaths pooled over 2010--2020 from overdose and two placebo outcomes.}", "\\label{tab:s_sci}",
        "\\par\\noindent A. Model of seven windows, all overdose deaths, 1999--2019\\par\\vspace{0.2em}",
        "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
        "Regions & \\multicolumn{3}{c}{Share of all variance (\\%)} & Maps beaten & By window (\\%) & Maps beaten & \\multicolumn{2}{c}{Same-size maps beaten} \\\\",
        " & Hidden 1 & 5 & 9 & at 5 & at 5 & by window & Lasting & By window \\\\", "\\midrule", *pa, "\\bottomrule", "\\end{tabular}",
        "\\par\\vspace{0.6em}\\noindent B. County deaths pooled over 2010--2020: share of the 200 placebo maps with less regional variance, at hidden 1, 5 and 9\\par\\vspace{0.2em}",
        "\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
        "Regions & \\multicolumn{3}{c}{Overdose} & \\multicolumn{3}{c}{Alcohol-induced} & \\multicolumn{3}{c}{Suicide} \\\\",
        " & 1 & 5 & 9 & 1 & 5 & 9 & 1 & 5 & 9 \\\\", "\\midrule", *pb, "\\bottomrule", "\\end{tabular}",
        "\\par\\vspace{0.3em}\\begin{minipage}{0.95\\textwidth}\\footnotesize A: the base cross-classified model of Table~\\ref{tab:s_shares} with the drug-market level replaced by each map; "
        "maps beaten: of the 200 placebo maps, hidden cells at 5, how many hold less regional variance. B: Poisson models of county deaths by underlying cause with random intercepts for state, region and county. "
        "Social ties: counties grouped by average linkage on the inverse of Meta's Social Connectedness Index; the placebo maps have about 22 regions each, so the contest with 10 or 50 regions is unequal; the last two columns set each map of ties against 200 placebo maps with its own number of regions, at hidden 5.\\end{minipage}",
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
