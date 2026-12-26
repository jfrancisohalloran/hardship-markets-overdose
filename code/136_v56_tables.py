"""Supplement Tables S70 to S72, the hardship gradient in metropolitan and nonmetropolitan counties, written straight from the saved results so no
number is retyped. Slopes and shares only.

  Table S70   all overdose deaths, two kinds of model, each fitted to both groups together and to each group alone (code/132)
  Table S71   synthetic-opioid deaths in the multilevel model (code/132), and synthetic-opioid and other overdose deaths in one model (code/133)
  Table S72   changes with an effect for each county: all overdose deaths (code/134b) and synthetic-opioid deaths (code/134); for all counties together the last come from the results
              behind Tables S62 (code/110) and S69 (code/121)

  python3.13 -I code/136_v56_tables.py <paper folder's out_ref> <paper/supplement_tables_o.tex>
"""
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("r1_tables", pathlib.Path(__file__).with_name("101_r1_tables.py"))
r1t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r1t)
num, table = r1t.num, r1t.table
GROUPS = ("metro", "nonmetro", "less")
WAYS = (("shared", "both groups together"), ("alone", "each group alone"))
SINCE = "Connecticut's counties have no population after 2021 in CDC WONDER, so 2022 and 2024 leave the state out"


def cell(r):
    return f"{num(r.b)} ({num(r.lo)} to {num(r.hi)})"


def head(text, cols):
    return [f"\\addlinespace[1.5pt]\\multicolumn{{{cols}}}{{l}}{{{text}}}"]


def line(lab, src, *key, every=None):
    """One row: the label, the gradient of all counties if the table has that column, and the two groups with their difference."""
    return ["\\quad " + lab] + ([] if every is None else [every if isinstance(every, str) else cell(every)]) + [cell(src.loc[(*key, g)]) for g in GROUPS]


def narrow(text, stretch=1):
    return text.replace("\\scriptsize", f"\\scriptsize\\setlength{{\\tabcolsep}}{{3.5pt}}\\renewcommand{{\\arraystretch}}{{{stretch}}}", 1)


def enough(*frames):
    draws = min(f.draws.min() for f in frames)
    assert draws >= 990, draws
    return f"{draws:,}"


def metro(nv):
    s = pd.read_csv(nv / "metro_slopes.csv", dtype={"what": str})
    s = s[s.deaths.eq("all overdoses")].set_index(["controls", "model", "way", "what", "group"]).sort_index()
    share = pd.read_csv(nv / "metro_shares.csv").set_index("of")
    n_far, n_near = (int(share.loc["people in 2000", f"{g}metropolitan_counties"]) for g in ("non", ""))
    without = pd.read_csv(nv / "metro_why.csv").set_index("what").value
    moved = without[without.index.str.contains("without Connecticut")].iloc[0]
    assert moved < .015
    fits = [(m, w, f"{lab}, {how}") for m, lab in (("multilevel", "Multilevel model"), ("within states", "Model with state effects")) for w, how in WAYS]
    change = (("Change, 2005--2007 to 2017--2019", "2005 to 2017"), ("Change, 2018 to 2024", "2018 to 2024"), ("Change, 2005--2007 to 2024", "2005 to 2024"))
    parts = (("Change, 2005--2007 to 2011--2013", "2005 to 2011"), ("Change, 2011--2013 to 2017--2019", "2011 to 2017"))
    level = (("2005--2007", "2005"), ("2011--2013", "2011"), ("2017--2019", "2017"), ("2018", "2018"), ("2024", "2024"))

    def block(controls, what):
        out = []
        for m, w, lab in fits:
            out.append(head(lab, 5))
            out += [line(name, s, controls, m, w, k, every=s.loc[(controls, m, "one", k, "all")] if w == "shared" else "") for name, k in what]
        return out
    rows = [head("A. With the controls", 5)] + block(True, level + parts + change) + ["MID", head("B. Without the controls, changes only", 5)] + block(False, change[:2])
    note = (f"95\\% intervals from {enough(s)} draws that resample states. An end printed as 0.00 can lie on either side of zero. The SD is that of hardship across all {n_far + n_near:,} counties. Changes and differences are computed before rounding. "
            f"Metropolitan: the {n_near:,} counties in the large and small metropolitan urban classes. Nonmetropolitan: the {n_far:,} in the other three classes. Difference: metropolitan less nonmetropolitan, so in a change it is positive where the nonmetropolitan gradient fell more or rose less. All counties: one gradient shared by all counties. "
            "Both groups together: a gradient for each group, and the same coefficients for the controls in both; without the controls, a level for each group. Each group alone: a separate model for each group. "
            "The models are those of Tables~\\ref{tab:s_period} and~\\ref{tab:s_nofill_within}, fitted to one three-year window or one year at a time, with no value for hidden counts. The deaths of 2018 and 2024 come from CDC WONDER's file for 2018--2024. "
            f"Connecticut's counties have no population after 2021 there, so 2024 leaves the state out. Leaving it out of the earlier years moves no gradient by more than {np.ceil(1000 * moved) / 1000:.3f}. The first four checks of section~\\ref{{sec:metro}} and the changes from 1999--2001 are not tabulated.")
    return narrow(table("The hardship gradient of overdose deaths in metropolitan and nonmetropolitan US counties: log rate per SD of hardship (95\\% interval).", "tab:s_metro", "P{4.7cm}rrrr",
                        "Model and years & All counties & Metropolitan & Nonmetropolitan & Difference", rows, note), stretch=.92)


def kinds(nv):
    s = pd.read_csv(nv / "metro_slopes.csv", dtype={"what": str})
    s = s[s.deaths.eq("synthetic opioids") & s.model.eq("multilevel") & s.controls].set_index(["way", "what", "group"]).sort_index()
    k = pd.read_csv(nv / "kinds_slopes.csv", dtype={"what": str}).set_index(["deaths", "way", "what", "group"]).sort_index()
    when = (("2018", "2018"), ("2022", "2022"), ("2024", "2024"), ("Change, 2018 to 2024", "2018 to 2024"))
    rows = [head("A. Synthetic-opioid deaths, multilevel model", 4)]
    for w, how in WAYS:
        rows.append(head(how[0].upper() + how[1:], 4))
        rows += [line(lab, s, w, t) for lab, t in when]
    rows += ["MID", head("B. Synthetic-opioid deaths and other overdose deaths, one model with state effects", 4)]
    for w, how in WAYS:
        for deaths, lab in (("synthetic opioids", "Synthetic-opioid deaths"), ("overdoses without a synthetic opioid", "Other overdose deaths"), ("the first less the second", "Gradient of other deaths less that of synthetic-opioid deaths")):
            rows.append(head(f"{lab}, {how}", 4))
            rows += [line(name, k, deaths, w, t) for name, t in when]
    note = (f"95\\% intervals from {enough(s, k)} draws that resample states. The groups, the SD, the two ways of fitting and the difference are those of Table~\\ref{{tab:s_metro}}, and every model has the controls and is fitted to one year at a time. Changes and differences are computed before rounding, and an end printed as 0.00 can lie on either side of zero. "
            "Other overdose deaths: overdose deaths without a synthetic opioid. A: the multilevel model of Table~\\ref{tab:s_metro}, fitted to synthetic-opioid deaths. "
            "B: a Poisson model of the two kinds of death, each with its own gradients, controls and state effects. An overdose or synthetic-opioid count that CDC WONDER hides is a number from 1 to 9, and synthetic-opioid deaths are never more than all overdose deaths. "
            f"In both panels a gradient is shared by all states, so it can move when deaths move between states (section~\\ref{{sec:late}}). {SINCE}.")
    return table("The hardship gradient of synthetic-opioid deaths and of other overdose deaths in metropolitan and nonmetropolitan US counties: log rate per SD of hardship (95\\% interval).", "tab:s_metro_kinds",
                 "P{5.6cm}rrr", "Deaths, model and years & Metropolitan & Nonmetropolitan & Difference", rows, note)


def within(ref):
    nv, r2 = ref / "no_value", ref / "r2"
    c = pd.concat([pd.read_csv(nv / f"metro_{p}.csv") for p in ("within", "arrival", "late")]).set_index(["model", "kind", "way", "group"]).sort_index()
    assert c.index.is_unique
    a = pd.read_csv(r2 / "own_arrival.csv").query("start == 1").set_index("design").b                          # Table S62's first row
    q = pd.read_csv(r2 / "no_fill_bootstrap.csv").groupby("design").est.quantile([.025, .975]).unstack()
    l = pd.read_csv(nv / "own_late.csv", dtype={"fill": str}).set_index(["outcome", "model", "fill", "kind"]).loc[("synthetic opioids",)]      # Table S69's first two rows
    arrive = {d: SimpleNamespace(b=a[d], lo=q.loc[d, .025], hi=q.loc[d, .975]) for d in ("paper", "added")}
    rows = [head("A. All overdose deaths", 5)]
    for ctl, model in (("no controls", "county"), ("with the controls", "county_controls")):
        for w, how in WAYS:
            rows.append(head(f"{how[0].upper()}{how[1:]}, {ctl}", 5))
            rows += [line(lab, c, model, kind, w, every=c.loc[(model, kind, "one", "all")] if w == "shared" else "") for lab, kind in (("2005--2007 to 2017--2019", "2005 to 2017"), ("2018 to 2024", "2018 to 2024"))]
    rows += ["MID", head("B. Synthetic-opioid deaths", 5)]
    for w, how in WAYS:
        rows.append(head(f"At fentanyl's arrival, {how}", 5))
        rows += [line(lab, c, d, "at arrival", w, every=arrive[d] if w == "shared" else "") for lab, d in (("County-effects design", "paper"), ("With the added terms", "added"))]
    for w, how in WAYS:
        rows.append(head(f"2018 to 2022, {how}", 5))
        rows += [line(lab, c, m, "2018 to 2022", w, every=l.loc[(m, "totals", "2018 to 2022")] if w == "shared" else "") for lab, m in (("No controls", "county"), ("With the controls", "county_controls"))]
    note = (f"95\\% intervals from {enough(c)} draws that resample states. The groups, the SD and the difference are those of Table~\\ref{{tab:s_metro}}. Differences are computed before rounding, and an end printed as 0.00 can lie on either side of zero. Every model is a Poisson model with an effect for each county and "
            "effects for each state in each period, so only changes within counties count. All counties: one gradient shared by all counties. Both groups together: the state effects, the controls and the effects of urban class by period are alike in both groups, and each group has a gradient of its own; "
            "without the controls, each group has a period effect of its own. Each group alone: every term is a group's own. "
            "A: one model for each pair of periods, with no value for hidden counts. B, at arrival: the design of Table~\\ref{tab:s_nofill}, by the paper's dates, with no value for hidden counts. Every measure has a slope in every year, and hardship has one for each group in every year, so its change at arrival is net of each group's own national path. "
            "The gradients of hardship and interstate access may change at arrival, and with the added terms so may those of urban share, density and prescribing. "
            f"B, 2018 to 2022: the models of Table~\\ref{{tab:s_late}}, with each state's hidden counts matched to its total. {SINCE}.")
    return narrow(table("Changes in the hardship gradient in metropolitan and nonmetropolitan US counties, with an effect for each county: log rate per SD of hardship (95\\% interval).", "tab:s_metro_within", "P{4.7cm}rrrr",
                        "Deaths, model and years & All counties & Metropolitan & Nonmetropolitan & Difference", rows, note))


def main(ref, tex):
    ref = pathlib.Path(ref)
    pathlib.Path(tex).write_text("% Written by code/136_v56_tables.py from out_ref/no_value and out_ref/r2; do not edit by hand.\n\n" + "\n".join([metro(ref / "no_value"), kinds(ref / "no_value"), within(ref)]))
    print("tables: 3")


if __name__ == "__main__":
    main(*sys.argv[1:3])
