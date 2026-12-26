"""Arrival's share of the differences between states in fentanyl death rates, under six sets of arrival dates (Table S53).

For each set of dates, weighted least squares of a state's log death rate on its date, over 2014-2020, the first three calendar years
after its own arrival, the same years set against the national rate, the arrival year and the two before it, and 2022-2024. With the
paper's dates also: hardship and the white-powder flag as predictors, a population-weighted Poisson fit, each state left out in turn, and
2,000 permutations of the dates. Hidden counts at 1 and 9; 48 contiguous states and the District of Columbia. Writes no death counts.


  python3.13 -I code/128_between_states_by_date.py $R/wonder_state_year_t404/20261112 data/strengthen \
      companion/out/heroin_market_state.csv out_h/two_geographies_us_states_hidden1.csv out_ref/r1/r1_between_states.csv
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

RAW, DATA, WHITE, STATES, OUT = map(pathlib.Path, sys.argv[1:6])


def read_wonder(f, b):
    a = pd.read_csv(f, sep="\t", dtype=str)
    a["st"] = a.state.str.extract(r"\((\d\d)\)")[0].astype(int)
    a["year"] = a.year.str[:4].astype(int)
    a["pop"] = a.population.str.replace(",", "").astype(float)
    a["y"] = pd.to_numeric(a.deaths.str.replace(",", ""), errors="coerce")
    a.loc[a.deaths.eq("Suppressed"), "y"] = b
    return a[["st", "year", "y", "pop"]]


def panel(b):
    a = read_wonder(RAW / "wonder_t404_state_year_1999_2020.tsv", b)
    n = read_wonder(RAW / "wonder_t404_state_year_2018_2024.tsv", b)
    p = pd.concat([a, n[n.year >= 2021]])
    p = p[~p.st.isin([2, 15])]  # 48 contiguous states and DC
    return p.set_index(["st", "year"]).sort_index()


def wls_r2(y, X, w):
    X = sm.add_constant(np.column_stack(X))
    m = sm.WLS(y, X, weights=w).fit()
    return m.rsquared, m.params[1:], m


# arrival dates (several datings) and state hardship built from the county file
arr = pd.read_csv(DATA / "b/products_v5_arrival_halfyear.csv").set_index("st_fips")
cty = pd.read_csv(DATA / "counties.csv", dtype={"fips": str, "st": str})
cty["st"] = cty.st.astype(int)
sx = cty.groupby("st").apply(lambda g: np.average(g.distress, weights=g.pop2000), include_groups=False)
spop = cty.groupby("st").pop2000.sum()
white = pd.read_csv(WHITE).set_index("st").white
paper_states = pd.read_csv(STATES).set_index("st")

rows = []


def add(**k):
    rows.append(k)


for b in (1, 9):
    p = panel(b)
    nat = p.groupby("year").sum()
    nat_rate = nat.y / nat["pop"]
    sts = sorted(set(p.index.get_level_values(0)) & set(arr.index))
    t = pd.DataFrame(index=sts)
    t["pop"] = [p.loc[(s, slice(2014, 2020)), "pop"].sum() for s in sts]
    m_ = np.average(sx.reindex(sts), weights=spop.reindex(sts))
    sd_ = np.sqrt(np.average((sx.reindex(sts) - m_) ** 2, weights=spop.reindex(sts)))
    t["zx"] = ((sx.reindex(sts) - m_) / sd_).to_numpy()
    t["white"] = white.reindex(sts).to_numpy(float)
    w = t["pop"].to_numpy() / t["pop"].mean()

    def rate(s, y0, y1):
        k = p.loc[(s, slice(y0, y1)), :]
        return k.y.sum() / k["pop"].sum()

    def rel_rate(s, y0, y1):  # rate relative to the national rate of the same calendar years (calendar-time control)
        k = p.loc[(s, slice(y0, y1)), :]
        nk = nat.loc[y0:y1]
        return (k.y.sum() / k["pop"].sum()) / (nk.y.sum() / nk["pop"].sum())

    datings = {"arr_p1_persist (paper)": arr.arr_p1_persist, "arr_p1": arr.arr_p1, "arr_p05": arr.arr_p05, "arr_p2": arr.arr_p2,
               "arr_hinge": arr.arr_hinge, "arr_zoorob": arr.arr_zoorob}
    for dname, dser in datings.items():
        a_ = dser.reindex(sts).to_numpy(float)
        Y = np.floor(a_).astype(int)
        specs = {"2014-2020 pooled": [rate(s, 2014, 2020) for s in sts],
                 "years 1 to 3 after arrival year": [rate(s, y + 1, min(y + 3, 2024)) for s, y in zip(sts, Y)],
                 "years 1 to 3 after, relative to national rate same years": [rel_rate(s, y + 1, min(y + 3, 2024)) for s, y in zip(sts, Y)],
                 "arrival year and two before": [rate(s, y - 2, y) for s, y in zip(sts, Y)],
                 "2022-2024": [rate(s, 2022, 2024) for s in sts]}
        for lab, v in specs.items():
            lr = np.log(np.array(v))
            ok = np.isfinite(lr) & np.isfinite(a_)
            r2, bb, _ = wls_r2(lr[ok], [a_[ok]], w[ok])
            add(hidden=b, dating=dname, span=lab, model="arrival, weighted", n=int(ok.sum()), r2=r2, coef=bb[0], ratio_per_year_earlier=np.exp(-bb[0]))
            if dname.startswith("arr_p1_persist"):
                r2u, bu, _ = wls_r2(lr[ok], [a_[ok]], np.ones(ok.sum()))
                add(hidden=b, dating=dname, span=lab, model="arrival, unweighted", n=int(ok.sum()), r2=r2u, coef=bu[0], ratio_per_year_earlier=np.exp(-bu[0]))
                r2x, bx, mx = wls_r2(lr[ok], [t.zx.to_numpy()[ok]], w[ok])
                add(hidden=b, dating=dname, span=lab, model="state hardship, weighted", n=int(ok.sum()), r2=r2x, coef=bx[0], se=mx.bse[1])
                r2w, bw, _ = wls_r2(lr[ok], [t.white.to_numpy()[ok]], w[ok])
                add(hidden=b, dating=dname, span=lab, model="white powder, weighted", n=int(ok.sum()), r2=r2w, coef=bw[0])
                r2aw, baw, _ = wls_r2(lr[ok], [a_[ok], t.white.to_numpy()[ok]], w[ok])
                add(hidden=b, dating=dname, span=lab, model="arrival + white, weighted", n=int(ok.sum()), r2=r2aw, coef=baw[1], ratio_per_year_earlier=np.exp(-baw[0]))
                # PPML (as the Methods text says) with a deviance-based pseudo R2 and squared correlation on the log scale
                yy = np.array(v)[ok]
                g = sm.GLM(yy, sm.add_constant(a_[ok]), family=sm.families.Poisson(), var_weights=w[ok]).fit()
                g0 = sm.GLM(yy, np.ones((ok.sum(), 1)), family=sm.families.Poisson(), var_weights=w[ok]).fit()
                lin = g.predict(which="linear") if hasattr(g, "predict") else np.log(g.fittedvalues)
                c = np.cov(np.log(yy), np.log(g.fittedvalues), aweights=w[ok])
                add(hidden=b, dating=dname, span=lab, model="arrival, PPML", n=int(ok.sum()), r2=1 - g.deviance / g0.deviance,
                    r2_logcorr=c[0, 1] ** 2 / (c[0, 0] * c[1, 1]), coef=g.params[1], ratio_per_year_earlier=np.exp(-g.params[1]))
                # leave-one-out influence on the weighted R2
                loo = []
                for i in np.where(ok)[0]:
                    k = ok.copy(); k[i] = False
                    loo.append((sts[i], wls_r2(lr[k], [a_[k]], w[k])[0]))
                lo = min(loo, key=lambda z: z[1]); hi = max(loo, key=lambda z: z[1])
                add(hidden=b, dating=dname, span=lab, model="arrival, weighted, leave-one-state-out range", n=int(ok.sum()) - 1, r2=lo[1], r2_max=hi[1],
                    note=f"min when dropping st {lo[0]}, max when dropping st {hi[0]}")
                # randomization: permute arrival dates across states 2,000 times
                rng = np.random.default_rng(1203)
                perm = np.array([wls_r2(lr[ok], [rng.permutation(a_[ok])], w[ok])[0] for _ in range(2000)])
                add(hidden=b, dating=dname, span=lab, model="arrival, permutation p (R2 >= observed)", n=int(ok.sum()), r2=float((perm >= r2).mean()),
                    note=f"95th pct of permuted R2 {np.quantile(perm, .95):.3f}")
    # Spearman between arrival and hardship
    from scipy.stats import spearmanr
    rho = spearmanr(arr.arr_p1_persist.reindex(sts), t.zx)
    add(hidden=b, dating="arr_p1_persist (paper)", span="-", model="Spearman arrival vs state hardship", n=len(sts), r2=rho.statistic, note=f"p={rho.pvalue:.3f}")
    # check own hardship against the paper's state file
    pz = paper_states.zx.reindex(sts)
    add(hidden=b, dating="-", span="-", model="corr(own state hardship z, paper zx)", n=len(sts), r2=np.corrcoef(pz, t.zx)[0, 1],
        note=f"max abs diff {np.abs(pz.to_numpy() - t.zx.to_numpy()).max():.4f}")

r = pd.DataFrame(rows)
r.to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print(r.drop(columns=[c for c in ["coef"] if c in r]).round(3).to_string(index=False))
