"""Is the distress link really earlier drug deaths? Controls each place's 1990s deaths and asks what's left of distress.

A noisy control leaves some of what it should absorb, so a second version uses one half of the 1990s to correct the other (a control function), and fake worlds show how much distress would be left if history were the whole story.

  python code/28_place_history.py <england_wales raw dir> <companion out folder> <ADH dta dir> <companion data folder> <out csv>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

HERE = pathlib.Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ew = load("ew", "27_england_wales.py")
fu = load("fu", "25_trade_followup.py")
ts, mdt = fu.ts, fu.mdt
SEED = 20261106


def poisson(y, off, X):
    return sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit()


def design(x, base):
    return np.column_stack([x, base])


def corrected(y, off, dist, lag_a, lag_b, base):
    """Second half of the 1990s as the history measure, first half as its instrument; the first-stage residual enters the death equation."""
    Z = np.column_stack([lag_a, dist, base])
    res = lag_b - Z @ np.linalg.lstsq(Z, lag_b, rcond=None)[0]
    return poisson(y, off, np.column_stack([dist, lag_b, res, base])).params[:2]


def cluster_boot(fn, groups, reps, seed):
    rng = np.random.default_rng(seed)
    labs = np.unique(groups)
    where = {g: np.where(groups == g)[0] for g in labs}
    out = []
    for _ in range(reps):
        idx = np.concatenate([where[g] for g in rng.choice(labs, len(labs))])
        try:
            out.append(fn(idx))
        except Exception:
            continue
    return np.array(out)


def run(y, py, dist, lag_a_n, lag_a_py, lag_b_n, lag_b_py, base, groups, reps, seed):
    """Distress with no history, with history, and with history corrected for noise."""
    off = np.log(py)
    la, lb = np.log((lag_a_n + .5) / lag_a_py), np.log((lag_b_n + .5) / lag_b_py)
    lag = np.log((lag_a_n + lag_b_n + .5) / (lag_a_py + lag_b_py))
    r = {}
    g_ = pd.factorize(groups)[0]
    adj = np.sqrt((g_.max() + 1) / g_.max())

    def fit(X):  # clustered errors with G/(G-1) only, since the usual factor would count dummies nested in clusters
        m = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit(cov_type="cluster", cov_kwds=dict(groups=g_, use_correction=False))
        return m.params, m.bse * adj
    b0, s0 = fit(design(dist, base))
    b1, s1 = fit(np.column_stack([dist, lag, base]))
    r.update(none=b0[0], none_se=s0[0], lag=b1[0], lag_se=s1[0], lag_p=2 * norm.sf(abs(b1[0] / s1[0])), hist=b1[1], hist_se=s1[1])
    b = corrected(y, off, dist, la, lb, base)
    B = cluster_boot(lambda i: corrected(y[i], off[i], dist[i], la[i], lb[i], base[i]), groups, reps, seed)
    r.update(corr=b[0], corr_lo=np.percentile(B[:, 0], 2.5), corr_hi=np.percentile(B[:, 0], 97.5), corr_hist=b[1], corr_hist_lo=np.percentile(B[:, 1], 2.5), corr_hist_hi=np.percentile(B[:, 1], 97.5))
    r["corr_split"] = float(np.corrcoef(la, lb)[0, 1])
    return r


def england(raw):
    d, ctl, R, F = ew.prepare(raw)
    pop = d["pop"].to_numpy(float)
    a, b = range(1993, 1997), range(1997, 2001)
    na, nb = d[list(a)].sum(axis=1).to_numpy(float), d[list(b)].sum(axis=1).to_numpy(float)
    groups = d.force.to_numpy()
    rows = []
    for lab, Fe in (("region", R), ("force", F)):
        base = np.column_stack([np.ones(len(d)), d[ctl + Fe].to_numpy(float)])
        for w, ys in {"2001-2007": range(2001, 2008), "2008-2013": range(2008, 2014), "2014-2020": range(2014, 2021), "2008-2020": range(2008, 2021)}.items():
            y = d[list(ys)].sum(axis=1).to_numpy(float)
            rows.append(dict(setting="England and Wales", fe=lab, later=w, **run(y, pop * len(ys), d.distress.to_numpy(float), na, pop * 4, nb, pop * 4, base, groups, 499, SEED)))
    # fake worlds: what would we see if distress had no direct effect? Places differ in a lasting trait tied to distress. The 1990s deaths reflect that trait plus something passing, so "lasting" is the share of 1990s variation beyond chance that lasts.
    base = np.column_stack([np.ones(len(d)), d[ctl + R].to_numpy(float)])
    dist = d.distress.to_numpy(float)
    y0 = d[list(range(2014, 2021))].sum(axis=1).to_numpy(float)
    m = poisson(y0, np.log(pop * 7), design(dist, base))
    gamma = float(m.params[0])
    rest = base @ m.params[1:]
    resid_sd = float(np.std(np.log((y0 + .5) / (pop * 7)) - (gamma * dist + rest)))
    sims = []
    for lasting in (1.0, .75, .5, .35):
        for w, direct in (("no direct effect", 0.0), ("half direct", gamma / 2), ("all direct", gamma)):
            o = []
            for rep in range(200):
                g = np.random.default_rng([SEED, int(lasting * 100), rep])
                trait = (gamma - direct) * dist + g.normal(0, resid_sd, len(d))
                passing = g.normal(0, np.std(trait) * np.sqrt(1 / lasting - 1) if lasting < 1 else 0, len(d))
                early = rest - rest.mean() + np.log(na.sum() / (pop.sum() * 4)) + trait + passing
                late = rest + trait + direct * dist
                fa, fb, fy = g.poisson(np.exp(early) * pop * 4), g.poisson(np.exp(early) * pop * 4), g.poisson(np.exp(late) * pop * 7)
                off = np.log(pop * 7)
                la, lb = np.log((fa + .5) / (pop * 4)), np.log((fb + .5) / (pop * 4))
                lag = np.log((fa + fb + .5) / (pop * 8))
                f1 = poisson(fy, off, np.column_stack([dist, lag, base])).params
                c1 = corrected(fy, off, dist, la, lb, base)
                o.append((poisson(fy, off, design(dist, base)).params[0], f1[0], c1[0], f1[1], c1[1], np.corrcoef(la, lb)[0, 1]))
            o = np.array(o).mean(0)
            sims.append(dict(lasting=lasting, world=w, truth_direct=round(direct, 3), no_control=round(o[0], 3), with_history=round(o[1], 3), corrected=round(o[2], 3), history_coef=round(o[3], 3), history_corrected=round(o[4], 3), split_corr=round(o[5], 2)))
    return rows, sims


def usa(onea, dta, data):
    m = ts.inputs(onea, dta)
    d = m["d"]
    rd = lambda n: fu.read_pooled(fu.POOLED / n, d["fips"])
    y21, py21 = mdt.read_deaths(data, d["fips"], (("wonder_sr_od_2018_2024.tsv", (2021,)),))
    pool, ppy = rd("ucd_od_2010_2020_county.tsv")
    w = {k: rd(f"cmf_od_{k}_county.tsv") for k in ("1985_1989", "1990_1994", "1995_1998")}
    ctl = mdt.controls(d)
    keep = np.abs(ctl).sum(0) > 0
    st = np.eye(d["state_i"].max() + 1)[d["state_i"]][:, 1:]
    base = np.column_stack([np.ones(len(d["fips"])), ctl[:, keep], st])
    # drop anything already collinear
    q, r_ = np.linalg.qr(base)
    base = base[:, np.abs(np.diag(r_)) > 1e-8]
    rows = []
    for later_b, lag_b_ in ((1, 1), (9, 9), (1, 9), (9, 1)):
        y, py = pool[later_b] + y21[later_b], ppy + py21
        na, pa = w["1985_1989"][0][lag_b_] + w["1990_1994"][0][lag_b_], w["1985_1989"][1] + w["1990_1994"][1]
        nb, pb = w["1995_1998"][0][lag_b_], w["1995_1998"][1]
        for lab, f in (("county history", lambda n, p: (n, p)), ("commuting zone history", lambda n, p: (np.bincount(m["inv"], n, m["k"])[m["inv"]], np.bincount(m["inv"], p, m["k"])[m["inv"]]))):
            a_n, a_p = f(na, pa)
            b_n, b_p = f(nb, pb)
            rows.append(dict(setting="US", fe=lab, later=f"later bound {later_b}, history bound {lag_b_}", **run(y, py, d["distress"], a_n, a_p, b_n, b_p, base, d["state_i"], 199, SEED)))
    return rows


def main(raw, onea, dta, data, out):
    rows, sims = england(raw)
    rows += usa(onea, dta, data)
    r = pd.DataFrame(rows).round(3)
    r.to_csv(out, index=False)
    pd.set_option("display.width", 220, "display.max_rows", 100, "display.max_colwidth", 40, "display.max_columns", 30)
    print(r.to_string(index=False))
    print(pd.DataFrame(sims).to_string(index=False))
    pd.DataFrame(sims).to_csv(str(out).replace(".csv", "_worlds.csv"), index=False)


if __name__ == "__main__":
    main(*sys.argv[1:6])
