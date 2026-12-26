"""Scotland's council gradient with and without Glasgow City.

Glasgow City is Scotland's most populous council area. This fits the Scottish model with the paper's own functions (code/31): the hardship index is built on every council, as in the paper, and the
Poisson model of deaths is then fitted with all councils and without Glasgow City.

  python -I code/115_scotland_without_glasgow.py <canada_scotland dir> <NRS workbook with Table_C4> <out csv>
Prints and writes rate ratios and counts of councils only.
"""
import importlib.util
import pathlib
import sys

import numpy as np
import openpyxl
import pandas as pd
import statsmodels.api as sm

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ot", HERE / "31_other_settings_distress.py")
ot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ot)


def main(raw, nrs, out):
    raw = pathlib.Path(raw)
    rows = list(openpyxl.load_workbook(nrs, read_only=True, data_only=True)["Table_C4"].iter_rows(values_only=True))
    h = next(i for i, r in enumerate(rows) if r[0] == "Council area")
    c = pd.DataFrame([r[:6] for r in rows[h + 1:] if r[0]], columns=["area", "period", "rate", "lo", "hi", "n"])
    c["area"] = c.area.str.strip()
    c["rate"] = pd.to_numeric(c.rate, errors="coerce")
    c["n"] = pd.to_numeric(c.n, errors="coerce")
    c["period"] = c.period.str.replace(" ", "")
    a = ot.aps(raw)
    names = pd.read_csv(raw / "aps_2005_07.csv").drop_duplicates("GEOGRAPHY_CODE").set_index("GEOGRAPHY_CODE").GEOGRAPHY_NAME
    s = a[a.index.str.startswith("S12")].copy()
    s["area"] = names.reindex(s.index).str.replace(" & ", " and ").str.strip()
    s = s.set_index("area").dropna()
    fix = {"Edinburgh, City of": "City of Edinburgh", "Eilean Siar": "Na h-Eileanan Siar", "Na h-Eileanan an Iar": "Na h-Eileanan Siar", "Glasgow": "Glasgow City", "Dundee": "Dundee City", "Aberdeen": "Aberdeen City"}
    s.index = [fix.get(i, i) for i in s.index]
    s["distress"] = ot.pc1(s[["notemp", "unemp", "noqual", "nohigh", "sick"]])[0]
    c["implied"] = c.n / c.rate * 1e5 / 5
    popn = c[c.rate > 0].groupby("area").implied.median().reindex(s.index)
    res = []
    for p in ("2000-2004", "2005-2009", "2010-2014", "2015-2019", "2020-2024"):
        k = c[c.period == p].set_index("area").reindex(s.index)
        for lab, keep in (("all councils", np.ones(len(s), bool)), ("without Glasgow City", np.asarray(s.index != "Glasgow City"))):
            ok = (k.n.notna() & popn.notna()).to_numpy() & keep
            m = sm.GLM(k.n[ok], sm.add_constant(s.distress[ok].to_numpy()), family=sm.families.Poisson(), offset=np.log(popn[ok] * 5)).fit(cov_type="HC1")
            res.append(dict(period=p, councils=lab, units=int(ok.sum()), rr=np.exp(m.params.iloc[1]), b=m.params.iloc[1], se=m.bse.iloc[1]))
    r = pd.DataFrame(res)
    r.round(4).to_csv(out, index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
