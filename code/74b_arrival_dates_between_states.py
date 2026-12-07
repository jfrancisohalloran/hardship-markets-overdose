"""The paper's between-state arrival analyses rerun on the dates of
code/74_arrival_first_detection.R, which add count dates (first detection and ten reports) to the 1% share dates.

What is rerun, from the paper's own code and with its data handling unchanged:
- code/54_arrival_fixed_span.py: the share of the variation in state log fentanyl death rates (T40.4 among the multiple causes, drug-poisoning
  underlying cause) that arrival explains (weighted R2 and the rate ratio per year earlier), for 2014-2020 pooled, for the one, two and three
  calendar years after each state's arrival year, for the arrival year and the two before it, for 2022-2024, and year by year 2014-2024; with
  arrival and state hardship together; and without the four states whose 1% date is uncertain (NV, ND, SD, UT). Deaths: WONDER D77 1999-2020
  and the D176 annual file for 2018-2024, as code/54 reads them (2021-2024 from the annual file). Hidden cells of 1-9 set to 1, 5 and 9.
  Left out: code/54's eastern powder market checks and its draws from the 1% date's bootstrap SD, which belong to the 1% date only.
- code/41_two_geographies.py: arrival's share of the 2014-2020 pooled rates by its own route (county deaths summed to the state, in
  out/two_geographies_us_states_hidden{1,9}.csv, which hold y, py and state hardship x), with the pseudo-Poisson coefficient per SD of
  earlier arrival, and the Spearman correlation of arrival with state hardship.
The 49 units are code/41's: the 48 contiguous states and DC. Outputs are R2, slopes and correlations only, never a count or rate.

Each analysis is run on arr_p1_persist first and compared with the paper's outputs (out/arrival_fixed_span_2026-11-12.csv,
out/two_geographies_results.csv) before the new dates are used.

Outputs, in <out dir>: b_between_states.csv (every rule, analysis and fill), b_between_reproduce.csv (the paper's numbers against this
script's on arr_p1_persist).
  python3.13 -I code/74b_arrival_dates_between_states.py $R/wonder_state_year_t404/20261112 $R/wonder_state_month/20261106 \
      out out_ref/strengthen/b_arrival_halfyear.csv out_ref/strengthen
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_spec = importlib.util.spec_from_file_location("eu", pathlib.Path(__file__).resolve().parent / "30_europe_distress.py")
EU = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EU)

RULES = ["arr_p1_persist", "arr_p1", "arr_first1", "arr_first3", "arr_first1_persist", "arr_count10"]
FOUR = [32, 38, 46, 49]


def wls(y, X, w):
    """code/54's weighted least squares: weighted R2 and the slopes."""
    X = np.column_stack([np.ones(len(y))] + X)
    b = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    e = y - X @ b
    m = np.average(y, weights=w)
    return 1 - (w * e ** 2).sum() / (w * (y - m) ** 2).sum(), b[1:]


def deaths(d77, d176, b):
    """code/54's state-year panel of deaths and population, hidden cells at b (lines 34-69 of code/54)."""
    a = pd.read_csv(d77 / "wonder_t404_state_year_1999_2020.tsv", sep="\t", dtype=str)
    a["st"] = a.state.str.extract(r"\((\d\d)\)")[0].astype(int)
    a["year"] = a.year.str[:4].astype(int)
    a["pop"] = a.population.str.replace(",", "").astype(float)
    a["hidden"] = a.deaths.eq("Suppressed")
    a["d"] = pd.to_numeric(a.deaths.str.replace(",", ""), errors="coerce")
    ya = a.assign(y=a.d.fillna(b).where(~a.hidden, b))[["st", "year", "y", "pop"]]
    n = pd.read_csv(d77 / "wonder_t404_state_year_2018_2024.tsv", sep="\t", dtype=str)
    n["st"] = n.state.str.extract(r"\((\d\d)\)")[0].astype(int)
    n["year"] = n.year.str[:4].astype(int)
    n["pop"] = n.population.str.replace(",", "").astype(float)
    n["y"] = pd.to_numeric(n.deaths.str.replace(",", ""), errors="coerce").where(~n.deaths.eq("Suppressed"), b)
    late = n[n.year.between(2021, 2024)][["st", "year", "y", "pop"]]
    return pd.concat([ya, late]).set_index(["st", "year"]).sort_index()


def fixed_span(p, t, rule, b, rows):
    t = t.copy()
    t["arrival"] = t[rule]
    t["Y"] = np.floor(t.arrival).astype(int)
    w = (t.py / t.py.mean()).to_numpy()

    def rate(st, y0, y1):
        k = p.loc[(st, slice(y0, y1)), :]
        return k.y.sum() / k["pop"].sum() * 1e5

    specs = [("2014-2020 pooled", lambda r: rate(r.name, 2014, 2020))]
    specs += [("the year after the arrival year" if k == 1 else f"years 1 to {k} after the arrival year", (lambda k: lambda r: rate(r.name, r.Y + 1, r.Y + k))(k)) for k in (1, 2, 3)]
    specs += [("the arrival year and the two before it", lambda r: rate(r.name, r.Y - 2, r.Y)),
              ("2022-2024, when every state had been reached", lambda r: rate(r.name, 2022, 2024))]
    for yr in range(2014, 2025):
        specs.append((f"by year, {yr}", (lambda yr: lambda r: rate(r.name, yr, yr))(yr)))
    for lab, fn in specs:
        lr = np.log(t.apply(fn, axis=1).to_numpy(float))
        ok = np.isfinite(lr)
        arr = t.arrival.to_numpy()
        r_a, b_a = wls(lr[ok], [arr[ok]], w[ok])
        r_ax, b_ax = wls(lr[ok], [arr[ok], t.zx.to_numpy()[ok]], w[ok])
        keep = ok & ~t.index.isin(FOUR)
        r_k, b_k = wls(lr[keep], [arr[keep]], w[keep])
        base = dict(rule=rule, hidden=b, source="code/54 route", span=lab, n=int(ok.sum()), distinct_dates=int(t.arrival[ok].nunique()))
        rows.append(dict(base, test="on arrival", r2=r_a, rate_ratio_per_year_earlier=np.exp(-b_a[0])))
        rows.append(dict(base, test="on arrival and state hardship", r2=r_ax, rate_ratio_per_year_earlier=np.exp(-b_ax[0]), hardship_pct_per_sd=100 * (np.exp(b_ax[1]) - 1)))
        rows.append(dict(base, test="on arrival, without four states with uncertain 1% dates", n=int(keep.sum()), r2=r_k, rate_ratio_per_year_earlier=np.exp(-b_k[0])))


def pooled_41(s, rule, b, rows):
    """code/41's route for 2014-2020 pooled: PPML of the state rate on earlier arrival (SD units), and R2 of the log rate."""
    s = s.copy()
    s["arrival"] = s[rule]
    s["za"] = -(s.arrival - s.arrival.mean()) / s.arrival.std()
    w = (s.py / s.py.mean()).to_numpy()
    rate = (s.y / s.py).to_numpy()
    lr = np.log(rate * 1e5)
    r2 = wls(lr, [s.za.to_numpy()], w)[0]
    X = np.column_stack([s.za.to_numpy(float), np.ones(len(s))])
    f = EU.ppml(rate / rate.mean(), X, w)   # code/41 uses code/30's ppml, robust (HC1) errors
    rho = spearmanr(s.arrival, s.x)
    base = dict(rule=rule, hidden=b, source="code/41 route", span="2014-2020 pooled", n=len(s), distinct_dates=int(s.arrival.nunique()))
    rows.append(dict(base, test="on earlier arrival (SD)", r2=r2, ppml_per_sd_earlier=f.params[0], ppml_se=f.bse[0]))
    rows.append(dict(base, test="Spearman of arrival with state hardship", spearman=rho[0], spearman_p=rho[1]))


def main(d77, d176, outdir, dates, out):
    d77, d176, outdir, out = map(pathlib.Path, (d77, d176, outdir, out))
    dt = pd.read_csv(dates).set_index("st_fips")[RULES]
    rows = []
    for b in (1, 5, 9):
        p = deaths(d77, d176, b)
        s = pd.read_csv(outdir / f"two_geographies_us_states_hidden{1 if b == 1 else 9}.csv").set_index("st")
        if b == 5:   # code/41 wrote fills 1 and 9 only; at 5 the state sums are rebuilt below, so the code/41 route is skipped
            s41 = None
        else:
            s41 = s.join(dt, how="left")
        t = s[["py", "zx"]].join(dt, how="left")
        assert t[RULES].notna().all().all() and len(t) == 49
        # the paper's clock must be the one code/41 wrote
        assert np.allclose(s.arrival, t.arr_p1_persist)
        for rule in RULES:
            fixed_span(p, t, rule, b, rows)
            if s41 is not None:
                pooled_41(s41, rule, b, rows)
    r = pd.DataFrame(rows)
    r.to_csv(out / "b_between_states.csv", index=False)

    # reproduction against the paper's outputs, on arr_p1_persist
    ref = pd.read_csv(outdir / "arrival_fixed_span_2026-11-12.csv")
    mine = r[(r.rule == "arr_p1_persist") & (r.source == "code/54 route")]
    rep = []
    for _, q in ref.iterrows():
        tst = q.test
        if tst.startswith("log rate, ") and tst.endswith(": on arrival"):
            span, kind = tst[len("log rate, "):-len(": on arrival")], "on arrival"
        elif tst.startswith("log rate, ") and tst.endswith(": on both"):
            span, kind = tst[len("log rate, "):-len(": on both")], "on arrival and state hardship"
        elif tst.startswith("check, ") and tst.endswith(": on arrival, without four states with uncertain dates"):
            span, kind = tst[len("check, "):-len(": on arrival, without four states with uncertain dates")], "on arrival, without four states with uncertain 1% dates"
        elif tst.startswith("by year, ") and tst.endswith(": log rate on arrival"):
            span, kind = tst[:-len(": log rate on arrival")], "on arrival"
        else:
            continue
        m = mine[(mine.span == span) & (mine.test == kind) & (mine.hidden == q.hidden)]
        rep.append(dict(paper_file="out/arrival_fixed_span_2026-11-12.csv", test=tst, hidden=q.hidden, paper_r2=q.est,
                        this_r2=m.r2.iloc[0] if len(m) else np.nan, abs_diff=abs(q.est - m.r2.iloc[0]) if len(m) else np.nan))
    tg = pd.read_csv(outdir / "two_geographies_results.csv")
    for b in (1, 9):
        q = tg[tg.test == f"fentanyl deaths 2014-2020 on earlier arrival, hidden at {b}"].iloc[0]
        m = r[(r.rule == "arr_p1_persist") & (r.source == "code/41 route") & (r.hidden == b) & (r.test == "on earlier arrival (SD)")].iloc[0]
        r2p = float(q.extra.split("R2 of log rate ")[1])
        rep.append(dict(paper_file="out/two_geographies_results.csv", test=q.test + " (PPML coefficient)", hidden=b, paper_r2=q.est, this_r2=m.ppml_per_sd_earlier,
                        abs_diff=abs(q.est - m.ppml_per_sd_earlier)))
        rep.append(dict(paper_file="out/two_geographies_results.csv", test=q.test + " (R2 of log rate, 2 decimals in the file)", hidden=b, paper_r2=r2p, this_r2=m.r2,
                        abs_diff=abs(r2p - m.r2)))
        q = tg[tg.test == f"arrival year against state distress, hidden at {b}"].iloc[0]
        m = r[(r.rule == "arr_p1_persist") & (r.source == "code/41 route") & (r.hidden == b) & (r.test == "Spearman of arrival with state hardship")].iloc[0]
        rep.append(dict(paper_file="out/two_geographies_results.csv", test=q.test, hidden=b, paper_r2=q.est, this_r2=m.spearman, abs_diff=abs(q.est - m.spearman)))
    rp = pd.DataFrame(rep)
    rp.to_csv(out / "b_between_reproduce.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 500)
    print(rp.round(4).to_string(index=False))
    show = r[(r.test == "on arrival") & r.span.isin(["2014-2020 pooled", "years 1 to 3 after the arrival year", "the year after the arrival year", "years 1 to 2 after the arrival year"])]
    print(show.pivot_table(index=["span", "rule"], columns="hidden", values="r2").round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:6])
