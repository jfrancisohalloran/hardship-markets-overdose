"""Connecticut's town models on opioid-involved accidental deaths, to match Massachusetts' opioid-related deaths. Same models as
Table S55's town models: Poisson, log population offset, county-by-year dummies, errors clustered by town; the change in the
town distress gradient at 2016 over 2012-2024 and over Massachusetts' years 2012-2021, and at Massachusetts' break, 2017; the level over
2012-2021; and the gradient year by year. Each row is fitted for all drug deaths too, which must reproduce r1_towns.csv. Coefficients only.

  python3.13 -I code/104_ct_opioid_towns.py data/strengthen/c_ct/c_panel.csv out_ref/r1/ct_opioid_towns.csv
The panel's opioid column is written by code/75 (any opioid column or 'Any Opioid' marked).
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

ct = pd.read_csv(sys.argv[1], dtype={"cousub": str, "county2000": str})
ct["cy"] = ct.county2000 + "_" + ct.year.astype(str)
ct["after16"] = (ct.year >= 2016).astype(int)
ct["after17"] = (ct.year >= 2017).astype(int)
rows = []


def fit(d, y, rhs, term, label, outcome):
    d = d.copy()
    m = smf.glm(f"{y} ~ {rhs} + C(cy)", d, family=sm.families.Poisson(), offset=np.log(d["pop"])).fit(
        cov_type="cluster", cov_kwds={"groups": d["cousub"].astype("category").cat.codes})
    b, se = m.params[term], m.bse[term]
    rows.append(dict(outcome=outcome, model=label, b=b, se=se, lo=b - 1.96 * se, hi=b + 1.96 * se, deaths=int(d[y].sum()), n=len(d)))


c21 = ct[ct.year <= 2021]
for y in ("all_drugs", "opioid"):
    fit(ct, y, "distress_town + distress_town:after16", "distress_town:after16", "CT change at 2016, 2012-2024", y)
    fit(c21, y, "distress_town + distress_town:after16", "distress_town:after16", "CT change at 2016, 2012-2021 (MA's years)", y)
    fit(c21, y, "distress_town + distress_town:after17", "distress_town:after17", "CT change at 2017, 2012-2021 (MA's years and break)", y)
    fit(c21, y, "distress_town", "distress_town", "CT level 2012-2021", y)
    for yr in range(2012, 2025):
        fit(ct[ct.year == yr], y, "distress_town", "distress_town", f"CT gradient in {yr}", y)
r = pd.DataFrame(rows)
assert (r.deaths >= 10).all()
r.round(5).to_csv(sys.argv[2], index=False)
print(r.pivot(index="model", columns="outcome", values="b").round(3).to_string())
