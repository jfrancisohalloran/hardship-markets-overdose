"""The eastern powder-heroin markets at the same span after arrival, with and without population weights.

Table S29 gives +.36 log points from least squares weighted by population. An unweighted fit is the check, since
weighting decides how much the small eastern states count. This refits code/54's row for years 1 to 3 after the arrival year both ways
on the same 49 units, the unweighted fit with HC3 errors, and first reproduces code/54's weighted figure. Output is coefficients only.

  python3.13 -I code/86_powder_unweighted.py $R/wonder_state_year_t404/20261112 out companion/out/heroin_market_state.csv out_ref/strengthen/j_powder_unweighted.csv
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

here = pathlib.Path(__file__).parent
spec = importlib.util.spec_from_file_location("b74", here / "74b_arrival_dates_between_states.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

d77, outdir, wfile, out = map(pathlib.Path, sys.argv[1:5])
rows = []
for b in (1, 9):
    p = B.deaths(d77, d77, b)
    t = pd.read_csv(outdir / f"two_geographies_us_states_hidden{b}.csv").set_index("st")
    t["Y"] = np.floor(t.arrival).astype(int)
    t["white"] = pd.read_csv(wfile).set_index("st").white.reindex(t.index).astype(float)

    def rate(st, y0, y1):
        k = p.loc[(st, slice(y0, y1)), :]
        return k.y.sum() / k["pop"].sum() * 1e5

    t["ly"] = np.log([rate(st, y + 1, y + 3) for st, y in zip(t.index, t.Y)])
    w = t.py / t.py.mean()
    for lab, cols in (("powder market alone", ["white"]), ("arrival alone", ["arrival"]), ("arrival and powder market", ["arrival", "white"])):
        X = sm.add_constant(t[cols])
        for wl, m in (("population weights", sm.WLS(t.ly, X, weights=w).fit(cov_type="HC3")), ("unweighted", sm.OLS(t.ly, X).fit(cov_type="HC3"))):
            for c in cols:
                lo, hi = m.conf_int().loc[c]
                rows.append(dict(hidden=b, model=lab, weights=wl, term=c, b=m.params[c], lo=lo, hi=hi, r2=m.rsquared, n=int(m.nobs)))
r = pd.DataFrame(rows)
r.to_csv(out, index=False)
print("eastern states:", int(t.white.sum()), "of", len(t))
print(r.round(3).to_string(index=False))
