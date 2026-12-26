"""If supply multiplies every place's rate and hardship sets each place's relative risk, the relative gradient holds while the absolute gap tracks the level.

US: all overdose deaths in seven pooled windows, 1999-2019, by quintile of county economic distress (2000). England and Wales: deaths involving any opiate by local authority,
in seven four-year periods, 1993-2020, by quintile of 2001 distress. For each period: the rate in each quintile, the ratio and difference between the top and bottom quintiles,
and the Poisson slope per SD within states or regions.

  python code/43_relative_absolute.py <companion out folder> <england_wales dir> <out csv>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eu = load("eu", "30_europe_distress.py")


def summarize(setting, period, bound, deaths, py, x, parent, rows):
    q = pd.qcut(pd.Series(x).rank(method="first"), 5, labels=False).to_numpy()
    r = np.array([deaths[q == k].sum() / py[q == k].sum() * 1e5 for k in range(5)])
    df = pd.DataFrame(dict(d=deaths, py=py, x=x, p=parent))
    rx = df.x - df.groupby("p").x.transform("mean")
    v = (rx / rx.std()).to_numpy()
    fe = pd.get_dummies(df.p, dtype=float).to_numpy()
    rate = (df.d / df.py).to_numpy()
    f = eu.ppml(rate / rate.mean(), np.column_stack([v, fe]), (df.py / df.py.mean()).to_numpy(), pd.factorize(df.p)[0])
    # 2026-12-23: the absolute slope within states or regions, in deaths per 100,000 a year per SD of hardship.
    # Weighted least squares of the rate on the same regressors with population weights; errors clustered by state or region, G/(G-1).
    X = np.column_stack([v, fe])
    w = df.py.to_numpy()
    y5 = rate * 1e5
    A = np.linalg.pinv((X * w[:, None]).T @ X)
    ba = A @ (X * w[:, None]).T @ y5
    lab = pd.factorize(df.p)[0]
    sg = np.zeros((lab.max() + 1, X.shape[1]))
    np.add.at(sg, lab, X * (w * (y5 - X @ ba))[:, None])
    G = lab.max() + 1
    sea = np.sqrt(np.diag(A @ (sg.T @ sg * G / (G - 1)) @ A))
    rows.append(dict(setting=setting, period=period, hidden=bound, rate_all=deaths.sum() / py.sum() * 1e5, **{f"q{k + 1}": r[k] for k in range(5)},
                     ratio_q5_q1=r[4] / r[0], diff_q5_q1=r[4] - r[0], slope=f.params[0], se=f.bse[0], abs_slope=ba[0], abs_se=sea[0]))


def us(onea, rows):
    fu = load("fu", "25_trade_followup.py")
    a = pd.read_csv(pathlib.Path(onea) / "county_analysis.csv", dtype={"fips": str}, usecols=["fips", "econ_distress"]).dropna()
    fips = a.fips.str.zfill(5).to_numpy()
    st = np.array([f[:2] for f in fips])
    for w in ("1999_2001", "2002_2004", "2005_2007", "2008_2010", "2011_2013", "2014_2016", "2017_2019"):
        y, py = fu.read_pooled(fu.POOLED / f"ucd_od_{w}_county.tsv", fips)
        for b in (1, 9):
            summarize("US counties, all overdoses", w.replace("_", "-"), b, y[b], py, a.econ_distress.to_numpy(float), st, rows)


def england(ewraw, rows):
    ew = load("ew", "27_england_wales.py")
    d = ew.prepare(ewraw)[0]
    for a_, b_ in ((1993, 1996), (1997, 2000), (2001, 2004), (2005, 2008), (2009, 2012), (2013, 2016), (2017, 2020)):
        ys = [c for c in d.columns if isinstance(c, (int, np.integer)) and a_ <= c <= b_]
        y = d[ys].sum(axis=1).to_numpy(float)
        summarize("England and Wales local authorities, any opiate", f"{a_}-{b_}", 0, y, d["pop"].to_numpy(float) * len(ys), d.distress.to_numpy(float), d.region.astype(str).to_numpy(), rows)


if __name__ == "__main__":
    rows = []
    us(sys.argv[1], rows)
    england(pathlib.Path(sys.argv[2]), rows)
    r = pd.DataFrame(rows)
    r.round(4).to_csv(sys.argv[3], index=False)
    pd.set_option("display.width", 200)
    print(r[["setting", "period", "hidden", "rate_all", "q1", "q5", "ratio_q5_q1", "diff_q5_q1", "slope", "se"]].round(3).to_string(index=False))
