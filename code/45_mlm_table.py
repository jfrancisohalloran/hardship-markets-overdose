"""Main-text tables of the US multilevel models: the added terms, variance components, shares of variance and variance removed.

Two tables: lasting differences between places (all overdoses, seven windows) and change after arrival (synthetic opioids by year). Within each,
the models differ only in the block added, so the change in each variance component measures what that block explains.
Written straight from the saved results, so no number is retyped. The body is the models without a value for hidden
counts (code/118 to 120), and Tables S3 to S5 give the same models with every hidden count at 1, 5 and 9. Model estimates only; no death counts.

  python code/45_mlm_table.py <out dir> <tex dir>     writes table_mlm_lasting.tex and table_mlm_timing.tex
"""
import pathlib
import sys

import pandas as pd

CELLS = ["1", "5", "9"]
FROM = {"ctl": "base", "distress": "ctl", "connect": "ctl", "post_distress": "post_ctl", "post_connect": "post_ctl"}


def dec(x, d=3):
    """Coefficients and variances, without the leading zero, as in the text."""
    s = f"{abs(x):.{d}f}"
    s = s[1:] if s.startswith("0.") else s
    return f"$-${s}" if x < 0 and float(s) else s      # the sign follows the printed digits


def pct(x):
    x = round(float(x), 1)
    return f"$-${abs(x):.1f}" if x < 0 else f"{abs(x):.1f}"


def span(xs):
    lo, hi = min(xs), max(xs)
    return f"{pct(lo)} to {pct(hi)}" if lo < 0 else f"{pct(lo)}--{pct(hi)}"


def float_table(caption, label, ncol, rows, note):
    cols = "@{}L" + "R{2.0cm}" * ncol + "@{}"
    out = ["% Written by code/45_mlm_table.py from out/multilevel_us_*.csv; do not edit by hand.",
           "\\begin{table}[!htbp]", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           "\\footnotesize\\renewcommand{\\baselinestretch}{1.0}\\selectfont\\renewcommand{\\arraystretch}{1.0}\\setlength{\\tabcolsep}{4pt}",
           f"\\begin{{tabularx}}{{\\textwidth}}{{{cols}}}", "\\toprule"]
    out += ["\\midrule" if row == "MID" else " & ".join(row) + " \\\\" for row in rows]
    out += ["\\bottomrule", "\\end{tabularx}", f"\\begin{{flushleft}}\\footnotesize {note}\\end{{flushleft}}", "\\end{table}", ""]
    return "\n".join(out)


def main(o, d):
    v = pd.read_csv(o / "multilevel_us_variance.csv", dtype={"cell": str}).set_index(["panel", "cell", "spec"])
    r = pd.read_csv(o / "multilevel_us_removed.csv", dtype={"cell": str}).set_index(["panel", "cell", "from", "to"])
    c = pd.read_csv(o / "multilevel_us_coefs.csv", dtype={"cell": str}).set_index(["panel", "cell", "spec", "term"])
    br = pd.read_csv(o / "multilevel_us_boot_removed.csv", index_col=0)

    def coef(panel, spec, term):
        k = (panel, "none", spec, term)
        return f"{dec(c.loc[k, 'b'])} ({dec(c.loc[k, 'se'])})"

    def block(panel, specs, t, removed, added):
        n = len(specs)
        group = lambda lab: [f"\\multicolumn{{{n + 1}}}{{@{{}}l}}{{{lab}}}"]
        rows = [group("Added terms, log rate per SD (SE)")] + added
        rows += [group("Variance, log scale")]
        for lab, k in (("National path", "var_time"), ("State", "st"), ("Heroin market", "market.1"), ("County", "fips"),
                       (f"State $\\times$ {t}", "st.tf"), (f"Market $\\times$ {t}", "market.tf"), (f"County $\\times$ {t}", "fips.tf")):
            rows.append([f"\\quad {lab}"] + [dec(v.loc[(panel, "none", s), k], 4) for s in specs])
        rows += [group("Share of variance, \\%")]
        for lab, k in (("National path", "time"), ("Lasting place", "lasting_place"), (f"Place $\\times$ {t}", "place_by_time")):
            rows.append([f"\\quad {lab}"] + [pct(v.loc[(panel, "none", s), k]) for s in specs])
        rows += [group("Variance removed, \\%")]
        for lab, k in removed:
            rows.append([f"\\quad {lab}"] + ["" if s not in FROM else pct(r.loc[(panel, "none", FROM[s], s), k]) for s in specs])
        return rows

    def rng(panel, frm, to, k):
        return span([r.loc[(panel, cl, frm, to), k] for cl in CELLS])

    lasting = [["", "(1)", "(2)", "(3)", "(4)"], ["Model", "Window effects", "(1) + controls", "(2) + economic distress", "(2) + connectivity"], "MID"]
    lasting += block("windows", ["base", "ctl", "distress", "connect"], "window",
                     [("Lasting place", "lasting_place"), ("State", "state"), ("Heroin market", "market"), ("County", "county"), ("Place $\\times$ window", "place_by_time")],
                     [["\\quad Economic distress", "", "", coef("windows", "distress", "distress"), ""],
                      ["\\quad Interstate access", "", "", "", coef("windows", "connect", "interstate")],
                      ["\\quad Nearness to a mail facility", "", "", "", coef("windows", "connect", "mail_near")]])
    # 2026-11-11, version 7: the ranges across hidden-count treatments and the bootstrap left the note, since the text gives
    # them (Tables S3-S5 hold every value); the states named as the 48 contiguous states and the District of Columbia.
    # version 63: the 12% of the text beside this table's 15.8%
    whole = 100 * (v.loc[("windows", "none", "ctl"), "var_lasting"] - v.loc[("windows", "none", "distress"), "var_lasting"]) / v.loc[("windows", "none", "base"), "var_lasting"]
    of_all = f"The {pct(r.loc[('windows', 'none', 'ctl', 'distress'), 'lasting_place'])}\\% for economic distress is {pct(whole)}\\% of the lasting variance in model 1. "
    note_l = ("Cross-classified Poisson models with log person-years as the offset and random intercepts for state, regional heroin market and county, each also by window; "
              "the county-by-window term is observation-level. The four models share the sample, outcome and random effects, with no value chosen for hidden counts. "
              "Model 2 adds the controls, and models 3 and 4 each add one block to model 2: economic distress, or connectivity. "
              "National path is the variance of the window effects, and shares are of it plus all random intercepts, on the log scale. The lasting share, "
              "state plus market plus county, is also the correlation between two windows of a county. Variance removed is $1-\\sigma^2_{\\text{with}}/\\sigma^2_{\\text{without}}$, "
              "relative to the model each one adds to, and a negative value means a larger component. "
              + of_all +
              "3,055 counties in the 48 contiguous states and the District of Columbia, and 22 regional heroin markets: 21,385 county-windows, 45\\% of them with hidden counts.")

    # 2026-11-19: connectivity after arrival, model 7, moved to the Supplement under the rule shared with the companion county study
    timing = [["", "(5)", "(6)"], ["Model", "Controls $\\times$ after", "(5) + economic distress $\\times$ after"], "MID"]
    timing += block("years", ["post_ctl", "post_distress"], "year",
                    [("Place $\\times$ year", "place_by_time"), ("State $\\times$ year", "state_time"), ("Market $\\times$ year", "market_time"), ("County $\\times$ year", "county_time")],
                    [["\\quad Economic distress $\\times$ after", "", coef("years", "post_distress", "distress:post")]])
    note_t = ("Random effects as in Table~\\ref{tab:mlm_lasting}, by year; the county-by-year term is observation-level. After is the share of each year "
              "that follows fentanyl's arrival in the state, by the half-year dates, and national path is the variance of the year effects. Model 5 has year effects, the controls, economic distress, connectivity, overdose deaths in 1985--1998, After "
              "and the controls interacted with it, and model 6 adds economic distress interacted with After. "
              "The two models share the sample, outcome and random effects, with no value chosen for hidden counts. Shares and variance removed are as in "
              "Table~\\ref{tab:mlm_lasting}, relative to model 5. Both leave out year-specific slopes on the predictors, which Fig.~\\ref{fig:arrival} and Table S8 add; connectivity after arrival is in Table S5. "
              "3,055 counties in the 48 contiguous states and the District of Columbia, and 22 regional heroin markets: 33,605 county-years, 37\\% of them with hidden counts.")

    d = pathlib.Path(d)
    (d / "table_mlm_lasting.tex").write_text(float_table(
        "Lasting differences between places: multilevel models of US county overdose deaths, seven three-year windows, 1999--2019.",
        "tab:mlm_lasting", 4, lasting, note_l))
    (d / "table_mlm_timing.tex").write_text(float_table(
        "Change after arrival: multilevel models of US county synthetic-opioid deaths by year, 2010--2020.",
        "tab:mlm_timing", 2, timing, note_t))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), sys.argv[2])
