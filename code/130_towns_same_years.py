"""The towns of Connecticut and Massachusetts on the same years (Table S55): a second fit of the town models of code/75 and code/80.

Poisson models of deaths by town and year with a log population offset, county-by-year effects and errors clustered by town. Connecticut's
change at 2016 over all its years, over Massachusetts' years, with Massachusetts' break, and over 2012-2017 only;
Massachusetts' level and change, also with county and year effects entered separately; and each state's gradient year by year.
Coefficients only, no death counts.

  python3.13 -I code/130_towns_same_years.py data/strengthen/c_ct/c_panel.csv data/strengthen/f_ma_panel.csv out_ref/r1/r1_towns.csv
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

CT, MA, OUT = map(pathlib.Path, sys.argv[1:4])
ct = pd.read_csv(CT, dtype={"cousub": str, "county2000": str})
ma = pd.read_csv(MA, dtype={"cousub": str, "county": str})
rows = []


def fit(d, y, rhs, town, fe):
    d = d.copy()
    d["fe"] = d[fe].astype(str)
    m = smf.glm(f"{y} ~ {rhs} + C(fe)", d, family=sm.families.Poisson(), offset=np.log(d["pop"])).fit(
        cov_type="cluster", cov_kwds={"groups": d[town].astype("category").cat.codes})
    return m


def add(state, label, m, term, n):
    b, se = m.params[term], m.bse[term]
    rows.append(dict(state=state, model=label, term=term, b=b, se=se, lo=b - 1.96 * se, hi=b + 1.96 * se, irr=np.exp(b), n=n))


ct["cy"] = ct.county2000 + "_" + ct.year.astype(str)
ma["cy"] = ma.county + "_" + ma.year.astype(str)
# Connecticut, as the paper: before 2012-2015, after 2016-2024
for lab, d in [("CT before 2012-2015", ct[ct.year <= 2015]), ("CT after 2016-2024", ct[ct.year >= 2016])]:
    add("CT", lab, fit(d, "all_drugs", "distress_town", "cousub", "cy"), "distress_town", len(d))
ct["after16"] = (ct.year >= 2016).astype(int)
ct["after17"] = (ct.year >= 2017).astype(int)
add("CT", "CT change at 2016, 2012-2024 (paper)", fit(ct, "all_drugs", "distress_town + distress_town:after16", "cousub", "cy"), "distress_town:after16", len(ct))
c21 = ct[ct.year <= 2021]
add("CT", "CT change at 2016, 2012-2021 (MA's years)", fit(c21, "all_drugs", "distress_town + distress_town:after16", "cousub", "cy"), "distress_town:after16", len(c21))
add("CT", "CT change at 2017, 2012-2021 (MA's years and break)", fit(c21, "all_drugs", "distress_town + distress_town:after17", "cousub", "cy"), "distress_town:after17", len(c21))
c16 = ct[ct.year <= 2017]
add("CT", "CT change at 2016, 2012-2017 only", fit(c16, "all_drugs", "distress_town + distress_town:after16", "cousub", "cy"), "distress_town:after16", len(c16))
# Massachusetts, as registered: level, and change after 2016 (late = 2017-2021)
add("MA", "MA level 2012-2021", fit(ma, "n", "distress_town", "cousub", "cy"), "distress_town", len(ma))
add("MA", "MA change, late 2017-2021 (registered)", fit(ma, "n", "distress_town + distress_town:late", "cousub", "cy"), "distress_town:late", len(ma))
ma["cty"] = ma.county
m = smf.glm("n ~ distress_town + distress_town:late + C(cty) + C(year)", ma, family=sm.families.Poisson(), offset=np.log(ma["pop"])).fit(
    cov_type="cluster", cov_kwds={"groups": ma.cousub.astype("category").cat.codes})
add("MA", "MA change, county and year entered separately", m, "distress_town:late", len(ma))
# year-by-year gradients in both states
for st, d, y in [("CT", ct, "all_drugs"), ("MA", ma, "n")]:
    for yr in sorted(d.year.unique()):
        k = d[d.year == yr]
        try:
            add(st, f"{st} gradient in {yr}", fit(k, y, "distress_town", "cousub", "cy"), "distress_town", len(k))
        except Exception as e:  # noqa: BLE001
            rows.append(dict(state=st, model=f"{st} gradient in {yr}", note=str(e)[:80]))
r = pd.DataFrame(rows)
r.to_csv(OUT, index=False)
print(r.round(4).to_string(index=False))
