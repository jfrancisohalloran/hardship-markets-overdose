"""Supplement Tables S68 and S69, written straight from out_ref/no_value so no number is retyped.

S68, what the multilevel models give when hidden counts are known, unknown or set to one value (code/122); S69, the change in the hardship
gradient of synthetic-opioid deaths from 2018 to 2022 and from 2022 to 2024 (code/121), beside Connecticut's towns (code/123).
Estimates, shares and counts of counties only.

  python3.13 -I code/124_v55_tables.py <paper folder's out_ref> <paper folder's out_h> <paper/supplement_tables_n.tex>
"""
import importlib.util
import pathlib
import sys

import pandas as pd

spec = importlib.util.spec_from_file_location("r1_tables", pathlib.Path(__file__).with_name("101_r1_tables.py"))
r1t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1t)
num, table = r1t.num, r1t.table


def bse(b, se):
    return f"{num(b)} ({se:.2f})"


def treatments(nv, h):
    """The same sequence of models three times: on simulated deaths, on eleven-year totals and on the paper's seven windows."""
    c = nv / "checks"
    s = pd.read_csv(c / "simulate.csv").set_index("treatment")
    worlds = int(s.worlds.iloc[0])
    assert (s.worlds == worlds).all()
    head = lambda text: [f"\\multicolumn{{8}}{{l}}{{{text}}}"]
    cells = lambda r, sfx="", below="": [num(r["lasting" + sfx], 1), num(r["controls" + sfx], 1), num(r["of_left" + sfx], 1), num(r["of_all" + sfx], 1), below, num(r["states" + sfx], 1), num(r["slope" + sfx])]
    rows = [head(f"A. Simulated deaths, seven windows: means over {worlds} data sets")]
    for t, lab in (("seen", "Every count seen"), ("no value", "Counts of 1--9 hidden, no value"), ("1", "Set to 1"), ("3", "Set to 3"), ("5", "Set to 5"), ("9", "Set to 9")):
        rows.append(["\\quad " + lab] + cells(s.loc[t], "_mean", "--" if t == "seen" else str(int(s.loc[t, "of_all_below_seen"]))))
    d = pd.read_csv(c / "hide_9.csv")
    rows += ["MID", head("B. Deaths summed over 1999--2009 and 2010--2020: more counts hidden, with no value and with a middle value")]
    for top in sorted(d.limit.unique()):
        g = d[d.limit == top].set_index("treatment")
        lab = f"1--{top} hidden, {100 * g.hidden.iloc[0]:.0f}\\% of county-periods"
        rows.append(["\\quad " + lab + ": no value"] + cells(g.loc["no value"]))
        rows.append([f"\\quad \\quad set to {(top + 1) / 2:.0f}"] + cells(g.loc["middle"]))
    v = pd.read_csv(h / "multilevel_us_variance.csv", dtype={"cell": str}).set_index(["panel", "cell", "spec"]).loc["windows"].loc["none"]
    b = pd.read_csv(h / "multilevel_us_coefs.csv", dtype={"cell": str}).set_index(["panel", "cell", "spec", "term"]).b["windows", "none", "distress", "distress"]
    a, k, x = (v.var_lasting[m] for m in ("base", "ctl", "distress"))
    own = dict(lasting=v.lasting_place["base"], controls=100 * (1 - k / a), of_left=100 * (1 - x / k), of_all=100 * (k - x) / a, states=100 * v.st["base"] / a, slope=b)
    r = pd.read_csv(c / "rounds.csv", dtype={"rounds": str})
    rows += ["MID", head("C. The paper's deaths, seven windows"), ["\\quad No value (Tables~\\ref{tab:s_shares} and~\\ref{tab:s_removed})"] + cells(own)]
    end = r[r.rounds == "81 to 120"].drop(columns="rounds").set_index("start")
    assert sorted(end.index) == [1, 5, 9] and (end.max() - end.min()).max() < .005, "the three starts end at different values"
    rows.append(["\\quad Drawn from the model, starting at 1, 5 or 9"] + cells(end.loc[5]))
    return table("Hidden counts and the multilevel models: the lasting differences between places, and what the controls and economic distress remove from them, under different treatments of hidden counts.",
                 "tab:s_hidden_shares", "P{6.0cm}" + "R{1.15cm}" * 7,
                 "Deaths and treatment of hidden counts & Lasting & Removed by controls & Removed by distress after controls & Distress, share of all lasting & Data sets below the full count & States' share of lasting & Distress, log rate per SD",
                 rows,
                 "The models of Tables~\\ref{tab:s_shares} and~\\ref{tab:s_removed}. Lasting: state, market and county variance as a share of all variance. Shares and variance removed are percentages. A: deaths drawn from the model fitted with the controls and economic distress, so the share with every count "
                 "seen is the answer the other rows should give; data sets below the full count: in how many economic distress's share of all lasting variance is smaller than with every count seen. B: all overdose deaths in "
                 "the counties with both periods; besides WONDER's hidden counts, counts up to 19, 29 or 39 are treated as hidden. No value: a hidden count enters the likelihood as a number from 1 to the limit. C: each hidden count is drawn from the "
                 "fitted model's Poisson distribution, truncated to 1--9, and the model refitted, 120 times; the row gives means over the last 40, which are the same from each start.")


def late(nv):
    """The gradient's rise from 2018 to 2022 and its path to 2024."""
    z = pd.read_csv(nv / "own_late.csv", dtype={"fill": str}).set_index(["outcome", "model", "fill", "kind"])
    t = pd.read_csv(nv / "own_towns.csv").set_index(["what", "model"])
    draws = int(z.draws.min())
    assert draws >= 990, draws
    alone = pd.read_csv(nv / "own_late_states.csv").iloc[0]
    rose, n_alone = int(alone.rose_2018_2022), int(alone.states)
    syn, high = "synthetic opioids", "synthetic opioids, fentanyl in 70% or more of 2018 deaths"
    kinds = ["2018 to 2022", "2022 to 2024", "2018-2020 to 2021-2024"]

    def row(lab, *key):
        g = [z.loc[(*key, k)] for k in kinds]
        return [lab, f"{int(g[0].counties):,}"] + [bse(x.b, x.se) for x in g]
    head = lambda text: [f"\\multicolumn{{5}}{{l}}{{{text}}}"]
    rows = [head("Synthetic-opioid deaths, hidden counts matched to state totals"), row("\\quad An effect for each county", syn, "county", "totals"), row("\\quad An effect for each county, with the controls", syn, "county_controls", "totals"),
            row("\\quad A gradient for each state, with the controls", syn, "own", "totals"), row("\\quad One gradient for all states, with the controls", syn, "one", "totals"),
            row("\\quad An effect for each county, where fentanyl was already in 70\\% of deaths", high, "county", "totals"), "MID",
            head("Synthetic-opioid deaths, no value for hidden counts"), row("\\quad An effect for each county", syn, "county", "none"), row("\\quad An effect for each county, with the controls", syn, "county_controls", "none"),
            row("\\quad A gradient for each state, with the controls", syn, "own", "none"), "MID", head("Synthetic-opioid deaths, one value for every hidden count, an effect for each county")]
    rows += [row(f"\\quad Hidden counts set to {k}", syn, "county", k) for k in ("1", "3", "5", "9")]
    rows += ["MID", head("All overdose deaths, no value for hidden counts"), row("\\quad An effect for each county", "all drugs", "county", "none"), row("\\quad An effect for each county, with the controls", "all drugs", "county_controls", "none"), "MID",
             head("Connecticut's towns, all drug deaths, none hidden"), ["\\quad An effect for each town", "169 towns"] + [bse(t.loc[(f"Connecticut, all drugs, {k}", "town"), "b"], t.loc[(f"Connecticut, all drugs, {k}", "town"), "se"]) for k in kinds]]
    return table("The change in the economic distress gradient within states, 2018--2024: log rate per SD, with standard errors in parentheses.",
                 "tab:s_late", "P{7.6cm}rrrr", "Deaths and model & Counties & 2018 to 2022 & 2022 to 2024 & 2018--2020 to 2021--2024", rows,
                 "Poisson models of deaths by county and year with log person-years as the offset, state-by-year effects and a gradient for each year. An effect for each county, or a gradient of its own for each state, leaves only changes inside places; with one "
                 "gradient for all states, the gradient also moves when deaths move between states. The controls enter by year, with urban class by year. Matched to state totals: each state-year's expected hidden counts sum to the state's published "
                 "total less the deaths in the counties shown. Fentanyl already in 70\\% of deaths: counties with both 2018 counts shown, where synthetic opioids were in 70\\% or more of overdose deaths. Errors are clustered by state where hidden counts have one value or all states one gradient, and by town in "
                 f"Connecticut, and otherwise are standard deviations over {draws:,} draws that resample states. Connecticut's counties have no population after 2021 in WONDER, so the county rows leave the state out from 2022. North Carolina's 2023 deaths are too low (Section~\\ref{{sec:late}}); without them no estimate moves by more than .001. "
                 f"Fitted one state at a time and without controls, the gradient rose from 2018 to 2022 in {rose} of the {n_alone} states with ten or more counties, which had {100 * alone.share_of_2018_deaths:.0f}\\% of those states' deaths in 2018. "
                 f"Weighted by the states' 2018 deaths, its average rose from {num(alone.mean_2018)} to {num(alone.mean_2022_at_2018_deaths)}; weighted by each year's own deaths, only to {num(alone.mean_2022)}. "
                 "The yearly gradients in Table~\\ref{tab:s_ct} come from a model without town effects.")


def main(ref, h, tex):
    nv, h = pathlib.Path(ref) / "no_value", pathlib.Path(h)
    parts = [treatments(nv, h), late(nv)]
    pathlib.Path(tex).write_text("% Written by code/124_v55_tables.py from out_ref/no_value and out_h; do not edit by hand.\n\n" + "\n".join(parts))
    print("tables:", len(parts))


if __name__ == "__main__":
    main(*sys.argv[1:4])
