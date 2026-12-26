"""Supplement Tables S65 to S67, written straight from the saved outputs so no number is retyped.

S65, the hardship gradient by years since arrival under three more treatments of hidden counts (code/113), with a gradient for each state or an
effect for each county (code/121), and in six states' published county counts (code/33, already in out_h/distress_after_supply_results.csv); S66, the commuting-zone row of Table S16 under three
weightings and its state row under two (code/114); S67, Scotland's council gradient with and without Glasgow City (code/115). Estimates and counts of units only.

  python3.13 -I code/117_r3_tables.py <paper folder's out_ref> <paper folder's out_h> <paper/supplement_tables_m.tex>
"""
import importlib.util
import math
import pathlib
import sys

import pandas as pd

spec = importlib.util.spec_from_file_location("r1_tables", pathlib.Path(__file__).with_name("101_r1_tables.py"))
r1t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1t)
num, table = r1t.num, r1t.table


def bse(b, se):
    return f"{num(b)} ({se:.2f})"


def event_hidden(st, outh):
    r = pd.read_csv(st / "h_event_gradient_hidden.csv", dtype={"fill": str})
    draws = int(r[r.fill != "3"].draws.min())
    assert draws >= 990, draws
    c = pd.read_csv(outh / "distress_after_supply_results.csv", dtype={"bound": str})
    c = c[(c.run == "clean counts, years since arrival") & ~c.term.str.contains("interstate")].set_index(["bound", "term"])
    six = {-4: "m4", -3: "m3", -2: "m2", 0: "p0", 1: "p1", 2: "p2", 3: "p3", 4: "p4", 5: "p5"}

    def cell(kind, e, fill):
        x = r[(r.kind == kind) & (r.fill == fill) & ((r.e == e) if e is not None else r.e.isna())]
        assert len(x) == 1, (kind, e, fill, len(x))
        return bse(x.b.iloc[0], x.se.iloc[0])

    def sixcell(e, bound):
        if e == -1:
            return "0 (reference)"
        if e not in six:
            return "--"
        return bse(c.loc[(bound, six[e]), "b"], c.loc[(bound, six[e]), "se"])
    rows = []
    for e in range(-4, 7):
        lab = "$-$4 or earlier" if e == -4 else "6 or later" if e == 6 else (f"$-${-e}" if e < 0 else str(e))
        if e == 5:
            lab = "5 (six states: 5 or later)"
        rows.append([lab, cell("level", e, "3"), cell("level", e, "none"), cell("level", e, "totals"), sixcell(e, "lo"), sixcell(e, "hi")])
    rows.append("MID")
    for kind, lab in (("years 0 to 2 against -3 to -1", "Years 0 to 2, against $-$3 to $-$1"), ("years 3 to 5 against -3 to -1", "Years 3 to 5, against $-$3 to $-$1"),
                      ("year 6 and later against -3 to -1", "Year 6 or later, against $-$3 to $-$1")):
        rows.append([lab, cell(kind, None, "3"), cell(kind, None, "none"), cell(kind, None, "totals"), "--", "--"])
    own = pd.read_csv(st.parent / "no_value/own_arrival.csv", dtype={"fill": str}).set_index(["sample", "model", "fill", "kind"]).loc["all states"]
    assert int(own.draws.min()) >= 990, own.draws.min()
    contrasts = [("years 0 to 2 against -3 to -1", "Years 0 to 2"), ("years 3 to 5 against -3 to -1", "Years 3 to 5"), ("year 6 and later against -3 to -1", "Year 6 or later")]
    assert max(abs(own.b["one", f, k] - r[(r.kind == k) & (r.fill == f)].b.iloc[0]) for f in ("3", "none", "totals") for k, _ in contrasts) < .003      # one gradient for all states gives the rows above
    for model, head in (("own", "A gradient for each state"), ("county", "An effect for each county")):
        rows += ["MID", [f"\\multicolumn{{6}}{{l}}{{{head}, against $-$3 to $-$1}}"]]
        rows += [["\\quad " + lab] + [bse(own.b[model, f, k], own.se[model, f, k]) for f in ("3", "none", "totals")] + ["--", "--"] for k, lab in contrasts]
    m = pd.read_csv(st / "h_event_hidden_means.csv", dtype={"fill": str}).set_index(["fill", "period"]).v
    per = ["before arrival", "years 0 to 2", "years 3 to 5", "year 6 or later"]
    means = "; ".join(f"{lab}, {', '.join(f'{m.loc[(f, p)]:.1f}' for p in per)}" for f, lab in (("none", "no value chosen"), ("totals", "matched to state totals")))
    late = [own.loc[(m_, f_, "year 6 and later against -3 to -1")] for m_ in ("own", "county") for f_ in ("none", "totals")]
    assert sum(x.lo < 0 < x.hi for x in late) == 2 and all(x.lo < 0 < x.hi for x in late[:2])
    spans = [f"{num(x.lo) if abs(x.lo) >= .005 else num(x.lo, 3)} to {num(x.hi)}" for x in late]
    return table("The economic distress gradient of synthetic-opioid deaths within states by years since fentanyl arrived, under three more treatments of hidden counts, "
                 "and in six states' published county counts (log rate per SD; standard errors in parentheses).",
                 "tab:s_event_hidden", "lrrrrr", "Years since arrival & Hidden 3 & No value chosen & Matched to state totals & Six states, lower & Six states, upper", rows,
                 "First three columns: the model and counties of Table~\\ref{tab:s_event}, 2010--2024. Hidden 3: every hidden count set to 3, errors clustered by state. No value chosen: a hidden count enters the likelihood "
                 "as a number from 1 to 9. Matched to state totals: the same, with each state-year's expected hidden counts moved together until they sum to the state's published total less its counties shown; "
                 "Colorado, North Dakota and South Dakota, where the sample holds under 99.5\\% of the state's people, and state-years whose own total is hidden are left as no value chosen. "
                 f"For these two columns the errors are standard deviations over {draws:,} bootstrap draws that resample states. "
                 f"Mean expected hidden count before arrival and in years 0 to 2, 3 to 5 and 6 or later: {means}. "
                 "The last six rows of these columns come from the same model with a gradient of its own for each state, or an effect of its own for each county, so that they hold only changes inside states. "
                 f"From the sixth year, their 95\\% bootstrap intervals with no value chosen and matched to state totals are {spans[0]} and {spans[1]} with a gradient for each state, and {spans[2]} and {spans[3]} with an effect for each county. "
                 "Table~\\ref{tab:s_event} describes two gaps in the data, which these columns share. "
                 "Six states: fentanyl deaths in the counties of Kentucky, Maryland, Minnesota, Tennessee, Virginia and Wisconsin from the states' own publications, with county effects, state-by-year effects and "
                 "year-specific slopes on prescribing, urban share and density; coefficients are differences from the year before arrival, with errors clustered by county. Kentucky and Wisconsin publish a range "
                 "for about a third of county-years, set to its lower and upper end.",
                 )


def zone_weights(st, outh):
    z = pd.read_csv(st / "r3_zone_weights.csv").set_index(["zones", "controls", "hidden"])
    labs = [("all, weighted by population", "All zones, weighted by population (Table~\\ref{tab:s_ladder})"),
            ("without zones of over 1 million people, weighted by population", "Without the zones of over one million people, weighted by population"),
            ("all, every zone counted equally", "All zones, each counted equally"),
            ("states, weighted by population", "States, weighted by population (Table~\\ref{tab:s_ladder})"),
            ("states, every state counted equally", "States, each counted equally")]
    rows = [[lab, str(int(z.loc[(k, "none", 1), "units"]))] + [f"{z.loc[(k, c, h), 'rr']:.2f} ({z.loc[(k, c, h), 'se']:.2f})" for c in ("none", "yes") for h in (1, 9)] for k, lab in labs]
    rows.insert(3, "MID")
    lv = pd.read_csv(outh / "multilevel_us_split_levels.csv", dtype={"bound": str})
    lv = lv[(lv.panel == "windows") & (lv.era == "all") & (lv.controls == "ctl")].set_index(["term", "bound"]).b
    unit = {t: z.loc[(k, "none", 1), "sd_index"] for t, k in (("d_zone", "all, weighted by population"), ("d_state", "states, weighted by population"))}
    ratio = lambda t: ", ".join(f"{math.exp(lv[t, b] * unit[t]):.2f}" for b in ("none", "1", "9"))
    return table("US commuting zones within states, and US states, by weighting: rate ratio of all overdose deaths, 2010--2020, per SD of hardship (SE of the log coefficient).",
                 "tab:s_zone_weights", "P{6.6cm}rrrrr", "Units & $n$ & No controls, hidden 1 & Hidden 9 & Controls, hidden 1 & Hidden 9", rows,
                 "Pseudo-Poisson models of death rates. Zones: state effects, a zone being placed in the state that holds most of its counties, and errors clustered by state. States: no state effects, and robust errors. "
                 "Hardship is standardized across zones within states or across states, and the controls are those of Table~\\ref{tab:s_ladder}. $n$: the units that enter the model, without those alone in their state. The 69 zones of over one million people, 68 of which enter, hold 64\\% of the population. "
                 f"The standard deviation of the hardship index is {num(unit['d_zone'])} across zones within states and {num(unit['d_state'])} across states. In these units the gradients of the multilevel model with the controls (Table~\\ref{{tab:s_levels}}), for 1999--2019, are {ratio('d_zone')} between zones and {ratio('d_state')} between states, with no value chosen and with hidden counts at 1 and 9.")


def scotland(st):
    s = pd.read_csv(st / "r3_scotland_glasgow.csv").set_index(["councils", "period"])
    per = ["2000-2004", "2005-2009", "2010-2014", "2015-2019", "2020-2024"]
    rows = [[lab, str(int(s.loc[(k, per[0]), "units"]))] + [f"{s.loc[(k, p), 'rr']:.2f} ({s.loc[(k, p), 'se']:.2f})" for p in per] for k, lab in (("all councils", "All council areas"), ("without Glasgow City", "Without Glasgow City"))]
    return table("Scotland's council areas with and without Glasgow City: rate ratio of drug use deaths per SD of hardship (SE of the log coefficient).",
                 "tab:s_scot_glasgow", "lrrrrrr", "Council areas & $n$ & " + " & ".join(p.replace("-", "--") for p in per), rows,
                 "The model of Table~\\ref{tab:s_other}. The hardship index is built on every council area in both rows.")


def main(ref, outh, tex):
    st = pathlib.Path(ref) / "strengthen"
    pathlib.Path(tex).write_text("% Written by code/117_r3_tables.py from out_ref/strengthen and out_h; do not edit by hand.\n\n" + "\n".join([event_hidden(st, pathlib.Path(outh)), zone_weights(st, pathlib.Path(outh)), scotland(st)]))
    print("tables: 3")


if __name__ == "__main__":
    main(*sys.argv[1:4])
