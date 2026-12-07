"""Do the between-state results survive the states'
differences in how often an overdose certificate names no drug?

Synthetic-opioid deaths need T40.4 on the certificate, and states differ in the share of overdose certificates that name no specific
drug. That share is all overdose deaths less those with any of T36-T50.8 among the multiple causes, over all overdose deaths
(folder wonder_state_year_unspecified, CDC WONDER D77 for 1999-2020 and D176 for 2021-2024).

Expected:
  N1  the share falls over time, from about a fifth around 2014 to under a tenth by 2020, and is high in a handful of states;
  N2  it is somewhat higher in states with more economic distress (correlation .1 to .4);
  N3  arrival's share of the pooled 2014-2020 differences stays within five points of 82% and its share over years 1-3 after arrival
      stays under 15%, whether synthetic-opioid deaths are scaled up by 1 / (1 - share), the share is added to the model, or the states
      with a share above a fifth are left out; the eastern powder markets keep a positive term.
Reading: the between-state results stand if N3 holds in all three treatments.

Models are code/54's: least squares of the log state rate, weighted by population, on the arrival date, 49 units. Hidden counts at 1.
The scaling assumes that deaths with no drug named involve synthetic opioids as often as the state's other overdose deaths that year.
Output is coefficients and shares of deaths in percent, none a count.

  python3.13 -I code/87_no_drug_named.py $R/wonder_state_year_unspecified/20261127 $R/wonder_state_year_t404/20261112 out \
      companion/out/heroin_market_state.csv out_ref/strengthen/k_no_drug_named.csv
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

here = pathlib.Path(__file__).parent
spec = importlib.util.spec_from_file_location("b74", here / "74b_arrival_dates_between_states.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
und, d77, outdir, wfile, out = map(pathlib.Path, sys.argv[1:6])


def read(f):
    t = pd.read_csv(f, sep="\t", dtype=str)
    st = [c for c in t.columns if c.endswith("Code") and "Year" not in c][0]
    t = t[t[st].notna() & t["Year Code"].notna()]
    return pd.DataFrame(dict(st=t[st].astype(int), year=t["Year Code"].str[:4].astype(int), d=pd.to_numeric(t.Deaths, errors="coerce"))).set_index(["st", "year"]).d


def both(span):
    a, n = read(und / f"wonder_overdose_all_state_year_{span}.tsv"), read(und / f"wonder_overdose_drug_named_state_year_{span}.tsv")
    return pd.DataFrame(dict(all=a, named=n))


e, l = both("1999_2020"), both("2018_2024")
o = e.join(l, lsuffix="_e", rsuffix="_l", how="inner").dropna()
print("overlap 2018-2020, state-years:", len(o), "; all equal:", int((o.all_e == o.all_l).sum()), "; named equal:", int((o.named_e == o.named_l).sum()))
u = pd.concat([e, l[l.index.get_level_values("year") >= 2021]]).sort_index()
print("state-years", len(u), "; with a hidden count in either table", int(u.isna().any(axis=1).sum()))
u["share"] = 1 - u.named / u["all"]
rows = []
nat = u.dropna().groupby("year")[["all", "named"]].sum()
for y in (1999, 2005, 2010, 2014, 2017, 2020, 2024):
    rows.append(dict(part="national share of overdose deaths with no drug named, %", item=str(y), est=100 * (1 - nat.named[y] / nat["all"][y])))

t = pd.read_csv(outdir / "two_geographies_us_states_hidden1.csv").set_index("st")
t["Y"] = np.floor(t.arrival).astype(int)
t["white"] = pd.read_csv(wfile).set_index("st").white.reindex(t.index).astype(float)
p = B.deaths(d77, d77, 1)


def pooled_share(st, y0, y1):
    k = u.loc[(st, slice(y0, y1)), :].dropna()
    return 1 - k.named.sum() / k["all"].sum()


def rate(st, y0, y1, scale):
    k = p.loc[(st, slice(y0, y1)), :]
    s = u.loc[(st, slice(y0, y1)), "share"].reindex(k.index).fillna(0).clip(0, .9)
    return ((k.y / (1 - s)).sum() if scale else k.y.sum()) / k["pop"].sum() * 1e5


t["s_pool"] = [pooled_share(st, 2014, 2020) for st in t.index]
t["s_span"] = [pooled_share(st, y + 1, y + 3) for st, y in zip(t.index, t.Y)]
w = (t.py / t.py.mean()).to_numpy()
q = t.s_pool.quantile([0, .25, .5, .75, 1])
for lab, v in zip(("lowest", "25th", "median", "75th", "highest"), q):
    rows.append(dict(part="state share with no drug named, 2014-2020, %", item=lab, est=100 * v))
rows.append(dict(part="states with a share above a fifth, 2014-2020", item="count", est=int((t.s_pool > .2).sum())))
rows.append(dict(part="states with a share above a fifth, years 1-3 after arrival", item="count", est=int((t.s_span > .2).sum())))
rows.append(dict(part="correlation across states", item="share 2014-2020 with state economic distress", est=np.corrcoef(t.s_pool, t.zx)[0, 1]))
rows.append(dict(part="correlation across states", item="share 2014-2020 with arrival date", est=np.corrcoef(t.s_pool, t.arrival)[0, 1]))
rows.append(dict(part="correlation across states", item="share years 1-3 with arrival date", est=np.corrcoef(t.s_span, t.arrival)[0, 1]))

for span, fn, sh in (("2014-2020 pooled", lambda st, y, sc: rate(st, 2014, 2020, sc), "s_pool"), ("years 1 to 3 after arrival", lambda st, y, sc: rate(st, y + 1, y + 3, sc), "s_span")):
    raw = np.log([fn(st, y, False) for st, y in zip(t.index, t.Y)])
    scl = np.log([fn(st, y, True) for st, y in zip(t.index, t.Y)])
    keep = (t[sh] <= .2).to_numpy()
    arr, east, s = t.arrival.to_numpy(), t.white.to_numpy(), t[sh].to_numpy()
    for lab, y, X, ww, term in (("as reported", raw, [arr], w, 0), ("scaled up for deaths with no drug named", scl, [arr], w, 0),
                                ("share with no drug named added", raw, [arr, s], w, 0), ("without states above a fifth", raw[keep], [arr[keep]], w[keep], 0)):
        r2, b = B.wls(y, X, ww)
        rows.append(dict(part=f"arrival, {span}", item=lab, est=100 * r2, note=f"R2 %; {np.exp(-b[term]):.2f} times the rate per year earlier; n {len(y)}"))
    for lab, y, X, ww in (("as reported", raw, [east], w), ("scaled up for deaths with no drug named", scl, [east], w), ("without states above a fifth", raw[keep], [east[keep]], w[keep])):
        r2, b = B.wls(y, X, ww)
        rows.append(dict(part=f"eastern powder markets, {span}", item=lab, est=b[0], note=f"log points; R2 {100 * r2:.0f}%; n {len(y)}"))
    r2, b = B.wls(raw, [s], w)
    rows.append(dict(part=f"share with no drug named alone, {span}", item="as reported", est=100 * r2, note=f"R2 %; coefficient {b[0]:.2f} per unit share"))
r = pd.DataFrame(rows)
r.to_csv(out, index=False)
with pd.option_context("display.width", 220, "display.max_colwidth", 90):
    print(r.assign(est=r.est.round(2)).to_string(index=False))
