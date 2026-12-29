"""Supplement tables for the later checks, written straight
from out_ref/r1, out_ref/rfill_null and out_ref/rfill so no number is retyped. Estimates only.

  python3.13 -I code/101_r1_tables.py <paper folder's out_ref> <paper folder's out_h> <paper/supplement_tables_k.tex>
"""
import pathlib
import sys

import pandas as pd


def num(x, d=2):
    if x is None or pd.isna(x):
        return "--"
    s = f"{abs(x):.{d}f}"
    return f"$-${s}" if x < 0 and float(s) else s      # the sign follows the printed digits


def table(caption, label, cols, header, rows, note):
    out = ["\\begin{table}[H]", "\\centering", "\\scriptsize", f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\resizebox{{\\ifdim\\width>\\textwidth\\textwidth\\else\\width\\fi}}{{!}}{{\\begin{{tabular}}{{{cols}}}",
           "\\toprule", header + " \\\\", "\\midrule"]
    out += [(" & ".join(r) + " \\\\") if r != "MID" else "\\midrule" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}}", f"\\par\\vspace{{0.3em}}\\begin{{minipage}}{{0.95\\textwidth}}\\footnotesize {note}\\end{{minipage}}", "\\end{table}", ""]
    return "\n".join(out)


def span(r1):
    z = pd.read_csv(r1 / "fixed_span_calendar.csv")
    z = z[z.hidden == 1]
    worlds = [("observed", "Observed"), ("common curve, own levels", "One common curve, states' own levels"), ("common curve, levels shuffled (median of 500)", "One common curve, levels shuffled")]
    meas = ["rate over years 1 to 3", "against the national rate of the same years", "against states reached two or more years earlier, same years"]
    rows = []
    for w, lab in worlds:
        g = z[z.world == w].set_index("measure")
        rows.append([lab] + [x for m in meas for x in (f"{100 * g.loc[m, 'r2']:.0f}", num(g.loc[m, "times_per_year_earlier"]))])
    n_m = int(z[(z.world == "observed") & (z.measure == meas[2])].states.iloc[0])
    return table("Arrival date and calendar period in the first three years: the share of the differences between states in fentanyl death rates over years 1 to 3 after arrival that the arrival date explains (\\%), "
                 "and the rate ratio per year of earlier arrival, under three measures, in the data and in constructed data without any calendar effect.",
                 "tab:s_span", "P{5.2cm}" + "R{1.35cm}" * 6, "Data & \\multicolumn{2}{c}{The rate itself} & \\multicolumn{2}{c}{Over the national rate} & \\multicolumn{2}{c}{Over states reached earlier} \\\\ & $R^2$ & Ratio & $R^2$ & Ratio & $R^2$ & Ratio",
                 rows, "Weighted least squares of log rates on the arrival date, hidden counts at 1; at 9 the figures are the same. Over the national rate: each state's rate divided by the national rate of the same calendar years. "
                 f"Over states reached earlier: divided by the combined rate, in the same years, of states reached two or more years before it, available for {n_m} states. "
                 "One common curve: every state is given the same path of rates by years since arrival, estimated from all states together, times its own level, so the calendar year has no effect of its own; "
                 "shuffled: those levels reassigned to states at random, medians of 500 draws.")


def event(r1):
    """2026-12-24: the path is also given with no value chosen, and matched to state totals (code/121, part path)."""
    p = pd.read_csv(r1.parent / "no_value/own_path.csv", dtype={"fill": str})
    p = p[p.kind.str.fullmatch(r"year -?\d+ against -1")].assign(e=lambda d: d.kind.str.extract(r"year (-?\d+)")[0].astype(int)).set_index(["fill", "e"])
    draws = int(p.loc[["none", "totals"]].draws.min())
    assert draws >= 990, draws
    o = pd.read_csv(r1 / "event/event_netcal_2024_observed.csv").pivot(index="fill", columns="e", values="est")
    z = pd.read_csv(r1 / "event/event_netcal_2024_null_summary.csv")
    nw = int(z.worlds.min())
    es = [-4, -3, -2, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    rows = []
    for fl, lab in (("none", "No value chosen"), ("totals", "Matched to state totals")):
        rows.append([lab] + [num(p.b[fl, e]) + ("$^\\dagger$" if p.lo[fl, e] > 0 or p.hi[fl, e] < 0 else "") for e in es])
        rows.append(["\\quad standard error"] + [num(p.se[fl, e]) for e in es])
    rows.append("MID")
    assert max(abs(p.b[str(f), e] - o.loc[f, e]) for f in (3, 5) for e in es) < .002      # the same model with one value for every hidden count gives the rows below
    for fl in (3, 5):
        g = z[z.fill == fl].set_index("e")
        rows.append([f"Observed, hidden at {fl}"] + [num(o.loc[fl, e]) + ("$^*$" if o.loc[fl, e] < g.loc[e, "q05"] or o.loc[fl, e] > g.loc[e, "q95"] else "") for e in es])
        rows.append([f"Simulated without a change, hidden at {fl}: mean"] + [num(g.loc[e, "mean"]) for e in es])
        rows.append(["\\quad 5th percentile"] + [num(g.loc[e, "q05"]) for e in es])
        rows.append([f"Observed less the simulated mean, hidden at {fl}"] + [num(o.loc[fl, e] - g.loc[e, "mean"]) for e in es])
        rows.append("MID")
    g = z[z.fill == 0].set_index("e")
    rows.append(["Simulated without a change, nothing hidden: mean"] + [num(g.loc[e, "mean"]) for e in es])
    return table("The distress gradient by years since arrival against the national path, 2010--2024: county effects and year-specific slopes, synthetic-opioid deaths, "
                 f"with no value chosen for hidden counts, and with one value for all of them beside {nw} simulations without any change at arrival (log rate per SD, relative to the year before arrival).",
                 "tab:s_evnet", "P{5.6cm}" + "r" * len(es), "Years since arrival & " + " & ".join(["$\\leq-4$", "$-3$", "$-2$"] + [str(e) for e in es[3:-1]] + ["8+"]), rows,
                 "Poisson models with county, state-by-year and urban-class-by-year effects and year-specific slopes on distress, interstate access, prescribing, urban share and density; "
                 "the county panel of 2010--2020 joined to the final county counts of 2021--2024. Simulated: deaths drawn from the same model without the terms for years since arrival, counts of 1 to 9 hidden again and set to the value shown. "
                 "$^*$ outside the simulations' 5th to 95th percentile. No value chosen and matched to state totals: as in Table~\\ref{tab:s_event_hidden}. Nothing is filled in there, so no simulation is subtracted; "
                 f"$^\\dagger$ the 95\\% interval from {draws:,} bootstrap draws that resample states excludes zero, and the standard errors come from the same draws. "
                 "The first column takes every year from the fourth before arrival back, and the last every year from the eighth after it. Every state had been reached by mid-2021, so later years compare states reached early with states reached late. "
                 "North Carolina's 2023 deaths are too low (Section~\\ref{sec:late}); without them no gradient in the first four rows moves by more than .01.")


def dating(r1, h):
    c = pd.read_csv(r1 / "county/county_design_by_dating.csv")
    c = c[c.spec == "net of calendar"].pivot(index="dating", columns="fill", values="b")
    b = pd.read_csv(r1 / "r1_between_states.csv")
    b = b[(b.hidden == 1) & (b.model == "arrival, weighted")]
    pooled = b[b.span == "2014-2020 pooled"].set_index("dating").r2
    after = b[b.span == "years 1 to 3 after arrival year"].set_index("dating").r2
    labs = [("paper_p1_persist", "arr_p1_persist (paper)", "1\\% of reports, and the next half-year (the paper's)"), ("p1", "arr_p1", "1\\% of reports"), ("p2", "arr_p2", "2\\% of reports"),
            ("p05", "arr_p05", "0.5\\% of reports"), ("percap_1", None, "One report per 100,000 residents a half-year"), ("percap_0.5", None, "Half a report per 100,000 a half-year"),
            ("hinge", "arr_hinge", "Hinge in the report series"), ("zoorob", "arr_zoorob", "Zoorob's date"), ("annual_frame", None, "Annual, one report per 100,000 a year")]
    rows = [[lab] + [num(c.loc[k, f]) for f in (1, 3, 5, 9)] + [f"{100 * pooled[kb]:.0f}" if kb else "--", f"{100 * after[kb]:.0f}" if kb else "--"] for k, kb, lab in labs]
    r = pd.read_csv(r1 / "county/county_design_region.csv").pivot(index="spec", columns="fill", values="b")
    rows.append("MID")
    for k, lab in (("+ post x urban, density, rx", "The paper's date, with urban share, density and prescribing after arrival"), ("+ region-by-year distress slopes", "The paper's date, with distress slopes by Census region and year"),
                   ("+ division-by-year distress slopes", "The paper's date, with distress slopes by Census division and year")):
        rows.append([lab] + [num(r.loc[k, f]) for f in (1, 3, 5, 9)] + ["--", "--"])
    lo = r[r.index.str.startswith("paper, without")]
    rows.append(["The paper's date, leaving out each Census region in turn, range"] + [f"{num(lo[f].min())} to {num(lo[f].max())}" for f in (1, 3, 5, 9)] + ["--", "--"])
    # 2026-12-05: datings from death certificates (code/106); between-state shares are not given, as the date is built from the outcome
    dd = r1 / "county/county_design_death_datings.csv"
    if dd.exists():
        e = pd.read_csv(dd)
        e = e[e.spec == "net of calendar"].pivot(index="dating", columns="fill", values="b")
        rows.append("MID")
        ses = pd.concat([pd.read_csv(r1 / f"county/{n}.csv").query("spec == 'net of calendar'") for n in ("county_design_by_dating", "county_design_death_datings")] + [pd.read_csv(r1 / "county/county_design_region.csv")]).se
        for k, lab in (("deaths_share25", "Death certificates: synthetic opioids 25\\% of drug-named deaths"), ("deaths_rate2x", "Death certificates: synthetic-opioid rate doubled, 1 per 100,000 or more"),
                       ("deaths_share10", "Death certificates: synthetic opioids 10\\% of drug-named deaths")):
            rows.append([lab] + [num(e.loc[k, f]) for f in (1, 3, 5, 9)] + ["--", "--"])
    s = pd.read_csv(h / "arrival_fixed_span_2026-11-12.csv").query("hidden == 1").set_index("test").est      # code/54, Table S28
    s28 = 100 * s["log rate, years 1 to 3 after the arrival year: on arrival"]
    c = pd.read_csv(r1.parent / "no_value/index_correlations.csv").set_index("item")      # code/125
    both = lambda k: f"{num(c.across_counties[k])} and {num(c.within_states[k])}"
    other = [c.across_counties[k] for k in ("nm_adj", "nm_nonadj", "rural")]
    return table("The change in the distress gradient at arrival, and arrival's share of the differences between states, under other arrival dates and other specifications.",
                 "tab:s_dating", "P{6.4cm}rrrrrr", "Arrival date or specification & \\multicolumn{4}{c}{Change at arrival, hidden at} & \\multicolumn{2}{c}{Between states, $R^2$ (\\%)} \\\\ & 1 & 3 & 5 & 9 & 2014--2020 & Years 1--3",
                 rows, "Change at arrival: the county-effects design with year-specific slopes, log rate per SD. Between states: weighted least squares of log fentanyl death rates on the date, hidden counts at 1. A dash marks dates that only the county design uses. "
                 f"Standard errors, clustered by state, run from {num(ses.min())} to {num(ses.max())}. "
                 "The dates in the first block come from the laboratory-report series; the per-capita dates are the first of two half-years at that rate, the hinge date is the half-year from which the log-odds of fentanyl's share begin a steady rise, and Zoorob's date is the half-year in which its mean share changes most, the rule of \\citet{zoorob2024}. "
                 "The death-certificate dates are the first year, put at mid-year, in which a state's deaths with T40.4 met the rule, from WONDER by state and year; built from deaths, they give no between-state share. "
                 f"Over years 1--3 the paper's date explains {100 * after['arr_p1_persist (paper)']:.1f}\\% here and {s28:.1f}\\% in Table~\\ref{{tab:s_fixedspan}}, whose state totals and weights differ slightly. "
                 f"Deprived counties are the less urban and less connected ones. Across counties and within states, economic distress correlates {both('urban')} with urban share, {both('density')} with density and {both('interstate')} with interstate access. "
                 f"Its mean is {num(c.across_counties['lg_metro'])} in large metropolitan counties, {num(c.across_counties['sm_metro'])} in small ones and {num(min(other))} to {num(max(other))} in the other three classes.")


def within(r1):
    a = pd.read_csv(r1 / "within_controls_one_at_a_time.csv")
    labs = [("none", "None"), ("age", "Age 65 and over"), ("white", "White share"), ("size", "Population and its square"), ("urban_class", "Urban class"), ("prescribing", "Prescribing"), ("all", "All")]
    rows = []
    for k, lab in labs:
        row = [lab]
        for oc in ("all overdoses, 1999-2019", "synthetic opioids, 2014-2020"):
            for f in (1, 5, 9):
                g = a[(a.outcome == oc) & (a.fill == f) & (a.controls == k)].iloc[0]
                row.append(f"{int(g.positive)}; {num(g.pooled)}")
        rows.append(row)
    return table("The within-state distress gradient with the controls added one at a time: of the 45 states with ten or more counties, the number with a positive slope; and the within-state slope over all states (log rate per SD).",
                 "tab:s_onecontrol", "l" + "R{1.55cm}" * 6, "Controls, each by period & \\multicolumn{3}{c}{All overdoses, 1999--2019, hidden at} & \\multicolumn{3}{c}{Synthetic opioids, 2014--2020, hidden at} \\\\ & 1 & 5 & 9 & 1 & 5 & 9",
                 rows, "Poisson models with state-by-period effects; urban class enters as class-by-period effects. Each cell: states with a positive slope; the slope over all states.")


def zones(r1):
    b = pd.read_csv(r1 / "within_commuting_zones.csv")
    labs = [("within states", "distress", "Counties within states"), ("within commuting zones", "distress", "Counties within commuting zones"),
            ("core and periphery counties, within states", "distress:core::1", "Within states: each zone's most populous county"), ("core and periphery counties, within states", "distress:core::0", "Within states: the other counties")]
    rows = []
    for cc, cl in (("none", "No controls"), ("controls", "Controls")):
        for sp, term, lab in labs:
            row = [cl if sp == "within states" and term == "distress" else "", lab]
            for oc in ("all overdoses, 1999-2019", "synthetic opioids, 2014-2020"):
                for f in (1, 5, 9):
                    g = b[(b.outcome == oc) & (b.fill == f) & (b.spec == sp) & (b.controls == cc) & (b.term == term)].iloc[0]
                    row.append(f"{num(g.b)} ({num(g.se)})")
            rows.append(row)
        rows.append("MID")
    nz = int(b[b.spec == "within commuting zones"].zones.iloc[0])
    nc = int(b[b.spec == "within commuting zones"].counties.iloc[0])
    return table("The county distress gradient within commuting zones, and among each zone's most populous county and the rest (log rate per SD; standard errors in parentheses).",
                 "tab:s_zones", "lP{4.6cm}" + "R{1.5cm}" * 6, "& Comparison & \\multicolumn{3}{c}{All overdoses, 1999--2019, hidden at} & \\multicolumn{3}{c}{Synthetic opioids, 2014--2020, hidden at} \\\\ & & 1 & 5 & 9 & 1 & 5 & 9",
                 rows[:-1], f"Poisson models, errors clustered by state. Within commuting zones: zone-by-period effects, the {nc:,} counties in the {nz} zones with two or more counties. "
                 "The last two rows come from one model with state-by-period effects and separate period effects for the two kinds of county.")


def fills_null(ref):
    z = pd.read_csv(ref / "rfill_null/random_fills_summary.csv")
    nd = int(z.draws.min())
    rows = []
    for design in ("net of calendar", "stacked", "hardship by interstate"):
        g = z[(z.design == design) & (z.kind == "poisson")].set_index("term")
        h, i = g.loc["hardship"], g.loc["interstate"]
        rows.append([{'net of calendar': 'County effects', 'stacked': 'Stacked', 'hardship by interstate': 'Interaction'}[design], num(h.hidden_mean, 1), num(h["mean"]), f"{num(h.q025)} to {num(h.q975)}", f"{num(h['min'])} to {num(h['max'])}", f"{100 * h.share_below_zero:.0f}", num(i["mean"]), f"{num(i.q025)} to {num(i.q975)}"])
    return table(f"Hidden county-years filled in at random from a model without a change at arrival: the change in each gradient at arrival (log rate per SD) over {nd:,} draws, half-year dates.",
                 "tab:s_rfillnull", "lrrllrrl", "Design & Mean hidden & Distress & 95\\% of draws & All draws & Negative (\\%) & Interstate & 95\\% of draws", rows,
                 "As Table~\\ref{tab:s_rfill}, with each hidden county-year drawn from a model fitted without any change in the distress gradient at arrival, so that the draws cannot carry a fitted fall.")


def towns(r1):
    t = pd.read_csv(r1 / "r1_towns.csv").set_index("model")
    labs = [("CT change at 2016, 2012-2024 (paper)", "Connecticut, 2012--2024, from 2016 (the main text's)"), ("CT change at 2016, 2012-2021 (MA's years)", "Connecticut, 2012--2021, from 2016"),
            ("CT change at 2017, 2012-2021 (MA's years and break)", "Connecticut, 2012--2021, from 2017"), ("CT change at 2016, 2012-2017 only", "Connecticut, 2012--2017, from 2016"),
            ("MA change, late 2017-2021 (registered)", "Massachusetts, 2012--2021, from 2017 (registered)"), ("MA change, county and year entered separately", "Massachusetts, county and year effects entered separately")]
    rows = [[lab, num(t.loc[k, "b"], 3), f"{num(t.loc[k, 'lo'], 3)} to {num(t.loc[k, 'hi'], 3)}"] for k, lab in labs]
    # 2026-12-05: Connecticut on opioid-involved accidental deaths (code/104), Massachusetts' outcome
    op = r1 / "ct_opioid_towns.csv"
    if op.exists():
        o = pd.read_csv(op)
        o = o[o.outcome == "opioid"].set_index("model")
        rows.append("MID")
        for k, lab in (("CT change at 2016, 2012-2024", "Connecticut, opioid-involved, 2012--2024, from 2016"), ("CT change at 2016, 2012-2021 (MA's years)", "Connecticut, opioid-involved, 2012--2021, from 2016"),
                       ("CT change at 2017, 2012-2021 (MA's years and break)", "Connecticut, opioid-involved, 2012--2021, from 2017")):
            rows.append([lab, num(o.loc[k, "b"], 3), f"{num(o.loc[k, 'lo'], 3)} to {num(o.loc[k, 'hi'], 3)}"])
    yr = lambda s, y: t.loc[f"{s} gradient in {y}", "b"]
    return table("The towns on the same years: the change in the town distress gradient in Connecticut over Massachusetts' years and break (log rate per town SD).",
                 "tab:s_townsyears", "lrl", "State, years and break & Change & 95\\% interval", rows,
                 "Poisson models with county-by-year effects unless stated, errors clustered by town; refitted independently of the main models. Opioid-involved: accidental drug deaths with any opioid "
                 "marked in the medical examiner's record, to match Massachusetts' opioid-related deaths. Year by year, Connecticut's gradient was "
                 f"{num(min(yr('CT', y) for y in range(2012, 2018)))} to {num(max(yr('CT', y) for y in range(2012, 2018)))} in 2012--2017 and {num(min(yr('CT', y) for y in range(2019, 2022)))} to {num(max(yr('CT', y) for y in range(2019, 2022)))} in 2019--2021, "
                 f"against {num(min(yr('MA', y) for y in range(2012, 2022)))} to {num(max(yr('MA', y) for y in range(2012, 2022)))} in Massachusetts over 2012--2021.")


def addterms(ref):
    """2026-12-05: no-effect worlds for the design with post-arrival urban share, density and prescribing (code/103)."""
    d = ref / "addterms"
    s = pd.concat(pd.read_csv(f) for f in sorted(d.glob("noeffect_added_terms_*.csv")))
    o = pd.read_csv(d / "observed_added_terms.csv").set_index(["spec", "fill"])
    nw = s.world.nunique()
    rows = []
    for sp, lab in (("paper (eq. S2)", "The paper's design"), ("+ post x urban, density, rx", "With urban share, density and prescribing after arrival")):
        for f in (1, 3, 5, 9):
            g = s[(s.spec == sp) & (s.fill == f)].hardship
            b = o.loc[(sp, f), "b"]
            rows.append([lab if f == 1 else "", str(f), num(b), num(g.mean()), f"{num(g.quantile(.05))} to {num(g.quantile(.95))}", num(b - g.mean()), f"{100 * (g < b).mean():.1f}"])
        rows.append("MID")
    return table(f"The change in the distress gradient at arrival against {nw:,} simulations without a change, in the paper's design and with urban share, density and prescribing allowed to change at arrival (log rate per SD).",
                 "tab:s_addterms", "P{5.4cm}rrrlrr", "Design & Hidden at & Observed & Simulated mean & Simulated 5th to 95th & Beyond the mean & Simulations below (\\%)", rows[:-1],
                 "Each simulation draws county-year counts from the model with year-specific slopes and no arrival term, hides counts of 1--9 as WONDER does and sets them to the value shown; both designs are fitted to the same simulations. "
                 "Beyond the mean: the observed change less the simulated mean. Table~\\ref{tab:s_noeffect_designs} uses other simulations, so its figures for the paper's design differ slightly.")


def rivals(r1):
    """2026-12-05, rivals (c)5 and (c)7: state policy timing and death-investigation systems beside arrival between states (code/105)."""
    z = pd.read_csv(r1 / "between_state_policy.csv")
    z = z[z.hidden == 1]
    labs = [("arrival alone", "Arrival alone"), ("four policies alone", "Four policies alone"), ("arrival and four policies", "Arrival and four policies"),
            ("death-investigation system alone", "Death-investigation system alone"), ("arrival and death-investigation system", "Arrival and death-investigation system"),
            ("arrival, four policies and death-investigation system", "Arrival, four policies and death-investigation system")]
    rows = []
    for k, lab in labs:
        row = [lab]
        for w in ("2014-2020 pooled", "years 1 to 3 after the arrival year"):
            g = z[(z.window == w) & (z.model == k)].iloc[0]
            row += [f"{100 * g.r2:.0f}", f"{100 * g.added_by_arrival:.0f}" if pd.notna(g.added_by_arrival) else "--", num(g.arrival_rr_per_year_earlier) if pd.notna(g.arrival_rr_per_year_earlier) else "--"]
        rows.append(row)
    late = z[z.window == "years 1 to 3 after the arrival year"].set_index("model").r2
    adj = [100 * (1 - (1 - late[m]) * 48 / (48 - k)) for m, k in (("four policies alone", 4), ("death-investigation system alone", 3), ("arrival alone", 1))]      # 49 units
    return table("Arrival beside state policy timing and the death-investigation system: the share of the differences between states in log fentanyl death rates explained (\\%), "
                 "the part arrival adds over the rivals (\\%), and the rate ratio per year of earlier arrival.",
                 "tab:s_rivals", "P{5.6cm}rrrrrr", "Model & \\multicolumn{3}{c}{2014--2020} & \\multicolumn{3}{c}{Years 1--3 after arrival} \\\\ & $R^2$ & Added & Ratio & $R^2$ & Added & Ratio",
                 rows, "Weighted least squares over the 48 contiguous states and the District of Columbia, hidden counts at 1; at 9 the figures are the same. Policies: any naloxone access law, any Good Samaritan law, a prescription monitoring program prescribers must check "
                 "(OPTIC-Vetted Policy Data Sets), and Medicaid expansion (KFF), each as the share of the window's years in force by 1 July. Death-investigation system as of December 2023 \\citep{comec2023}: a centralized state "
                 "medical examiner (11), county or regional medical examiners in every county (11), coroners in every county (11), or a mix (16), entered against coroner states. "
                 "Laws passed in response to rising deaths can take up part of the epidemic itself, which works against arrival. "
                 f"The policies use four terms, the systems three and arrival one. Adjusted for the number of terms, the policies, the systems and arrival, each alone, explain {adj[0]:.0f}, {adj[1]:.0f} and {adj[2]:.0f}\\% over years 1--3.")


def pooled(ref, h):
    """2026-12-05: the variance split on pulls pooled over many years, which hide fewer counties (code/107)."""
    one, two = ref / "pooled/pooled_variance_one.csv", ref / "pooled/pooled_variance_two.csv"
    if not one.exists():
        return ""
    z = pd.concat([pd.read_csv(f) for f in (one, two) if f.exists()]).drop_duplicates(["pull", "model", "fill"])
    z = pd.concat([pd.read_csv(h / "no_value_pooled_variance.csv"), z])      # no value chosen leads
    z["at"] = z.fill.map(lambda v: 0 if v == "none" else int(v))
    # The first file's model across 2010-2020 and the two windows inside it pools overlapping years, so it is left out; the windows are shown
    # one by one as the contrast with more hidden cells.
    order = [("1999-2009", "one pull"), ("2010-2020", "one pull"), ("1999-2009 + 2010-2020", "across pulls, lasting parts"),
             ("2011-2013", "one pull"), ("2017-2019", "one pull")]
    w = pd.read_csv(h / "multilevel_us_variance.csv", dtype={"cell": str}).query("panel == 'windows' and spec == 'base'").set_index("cell")
    main = {c: (round(100 * w.st[c] / w.var_lasting[c]), round(100 * w.fips[c] / w.var_lasting[c])) for c in ("none", "1", "5", "9")}
    span7 = lambda i: f"{min(main[c][i] for c in ('1', '5', '9'))} to {max(main[c][i] for c in ('1', '5', '9'))}"
    rows = []
    for pl, md in order:
        g = z[(z.pull == pl) & (z.model == md)].sort_values("at")
        if g.empty:
            continue
        for _, r in g.iterrows():
            first = r["at"] == 0
            rows.append([pl.replace("-", "--") if first else "", ("Both periods together" if md.startswith("across") else "One period") if first else "",
                         f"{100 * r.hidden_share:.0f}" if first else "", "No value" if first else str(r["at"]), f"{100 * r.state_share:.0f}", f"{100 * r.market_share:.0f}", f"{100 * r.county_share:.0f}"])
        rows.append("MID")
    return table("The split of lasting differences between places among states, heroin markets and counties, in deaths summed over eleven years, which hide fewer counties, and in two three-year windows (\\% of the variance between places).",
                 "tab:s_pooled", "llrrrrr", "Years & Model & Hidden (\\%) & Hidden at & State & Market & County", rows[:-1],
                 "Cross-classified Poisson models of all overdose deaths with random intercepts for state, heroin market and county and log person-years as offset; for both periods together, with period effects and "
                 "random period terms for each level, the shares are of the lasting parts. WONDER hides counts of 1--9; Hidden (\\%) is the share of county cells hidden. No value: a hidden count enters the likelihood as a number from 1 to 9. "
                 f"The paper's model of seven three-year windows, 45\\% hidden, gives states {main['none'][0]}\\% and counties {main['none'][1]}\\% with no value chosen, and {span7(0)}\\% and {span7(1)}\\% with hidden counts set to one value (Table~\\ref{{tab:s_shares}}). The shares are point estimates without intervals.")


def pooled_hardship(ref, h):
    """2026-12-06: hardship's share of the lasting differences on the pooled pulls (code/108), in code/38's sequence."""
    f = ref / "pooled/pooled_hardship_share.csv"
    if not f.exists():
        return ""
    z = pd.concat([pd.read_csv(h / "no_value_pooled_hardship.csv"), pd.read_csv(f)])      # no value chosen leads
    z["at"] = z.fill.map(lambda v: 0 if v == "none" else int(v))
    v = pd.read_csv(h / "multilevel_us_variance.csv", dtype={"cell": str}).query("panel == 'windows'").set_index(["cell", "spec"]).var_lasting
    main = lambda c: [100 * (1 - v[c, "ctl"] / v[c, "base"]), 100 * (1 - v[c, "distress"] / v[c, "ctl"]), 100 * (v[c, "ctl"] - v[c, "distress"]) / v[c, "base"]]
    rng = [f"{min(x):.0f} to {max(x):.0f}\\%" for x in zip(*(main(c) for c in ("1", "5", "9")))]
    rows = []
    for pl in ("1999-2009", "2010-2020", "1999-2009 + 2010-2020"):
        g = z[z.pull == pl].sort_values("at")
        for _, r in g.iterrows():
            first = r["at"] == 0
            rows.append([pl.replace("-", "--") if first else "", f"{100 * r.hidden_share:.0f}" if first else "", "No value" if first else str(r["at"]),
                         f"{100 * r.controls_removed:.0f}", f"{100 * r.distress_removed_after_controls:.0f}", f"{100 * r.distress_share_of_lasting:.0f}",
                         f"{r.distress_b:.2f} ({r.distress_se:.2f})"])
        rows.append("MID")
    return table("Hardship's share of the lasting differences between places in deaths summed over eleven years, which hide fewer counties (\\%).",
                 "tab:s_pooled_hardship", "l" + "R{1.2cm}" * 2 + "R{1.7cm}" * 3 + "R{2.0cm}", "Years & Hidden (\\%) & Hidden at & Controls removed & Hardship removed after controls & Hardship's share of all lasting & Hardship, log rate per SD (SE)", rows[:-1],
                 "The models of Table~\\ref{tab:s_pooled} with the sequence of the main text's Table~3: period effects only; with age 65 and over, white share, "
                 "population and its square, urban class and prescribing; and with economic distress added. Lasting = state + market + county. Hardship's share "
                 "of all lasting is the variance it removes after the controls over the lasting variance without any predictor. The main model of seven windows "
                 f"gives {main('none')[0]:.0f}\\%, {main('none')[1]:.0f}\\% and {main('none')[2]:.0f}\\% with no value chosen, and {rng[0]}, {rng[1]} and {rng[2]} with hidden counts at 1, 5 and 9. Standard errors in parentheses are the model's own and are smaller than those from resampling states (Table~\\ref{{tab:s_period}}); the shares are point estimates without intervals.")


def main(ref, h, tex):
    ref, h = pathlib.Path(ref), pathlib.Path(h)
    r1 = ref / "r1"
    parts = [span(r1), event(r1), dating(r1, h), fills_null(ref), towns(r1), within(r1), zones(r1), addterms(ref), rivals(r1), pooled(ref, h), pooled_hardship(ref, h)]
    pathlib.Path(tex).write_text("% Written by code/101_r1_tables.py from out_ref/; do not edit by hand.\n\n" + "\n".join(parts))
    print("tables:", len(parts))


if __name__ == "__main__":
    main(*sys.argv[1:4])
