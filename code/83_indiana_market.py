"""Hardship and a seizure-measured drug market among Indiana's counties.

PLAN AND READING RULES.

Why. The paper's market measure is a map of 22 named heroin markets, and it explained no more of the lasting differences than random
regions. The Indiana State Police laboratory file measures a market by what was seized in each county. The question is whether the
paper's two claims about counties hold inside one state when the market is measured that way: hardship sorts deaths within a market,
and its gradient does not steepen when fentanyl takes over.

Data. Counties: Indiana's, Marion left out since its cases go to another laboratory. Deaths: all overdose deaths in the paper's own
three-year windows 2011-2013, 2014-2016 and 2017-2019 (code/38's panel; hidden counts filled at 1, 5 and 9). Hardship: the paper's
economic distress index on the national county scale. Market, from rows with a submit date, withdrawn rows dropped:
  H   log heroin rows per resident, 2010-2013, the heroin market before fentanyl;
  P   log hydrocodone and oxycodone rows per resident, 2010-2013, the pill market;
  V   log of all other rows per resident, 2010-2013, to hold police and laboratory volume fixed;
  F   fentanyl and analogue rows as a share of heroin and fentanyl rows, 2017-2019, for counties with 30 or more such rows.
Each of H, P and V is standardized across the counties used.

Models. Poisson, log person-years as the offset.
  L   level, each window: deaths on distress; then with H, P and V. Robust errors.
  C   change, windows 2011-2013 and 2017-2019 stacked, county and window effects: distress x late, and H, P, V each x late.
      Errors clustered by county.
  S   as C among the counties with F, adding F x late.

Reading rules.
  1. The gradient within the state is supported if distress in L is positive with a 95% interval above zero at every fill in
     2017-2019, and it survives the market if that still holds with H, P and V in the model.
  2. Steepening is shown only if distress x late in C is positive with an interval above zero at every fill. An interval that
     covers zero is read as no steepening shown, with the width stated, since 91 counties cannot rule out a small change.
  3. The seizure market predicts the rise if H x late in C is positive with an interval above zero at every fill; the same rule
     reads P x late and, in S, F x late.
  4. Whatever the result, this is one state: it can stand beside the main designs as a check and cannot replace them.

  python code/83_indiana_market.py <lab csv> <counties.csv> <panel_windows.csv> <out dir>
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def market(lab):
    d = pd.read_csv(lab, dtype=str, keep_default_na=False)
    d = d[(d.SUBMIT_DATE != "") & ~d.DRUG.str.startswith("Withdrawn")].copy()
    d["year"] = pd.to_datetime(d.SUBMIT_DATE, format="%m/%d/%Y").dt.year
    d["fips"] = "18" + d.COUNTY_FIPS.str.zfill(3)
    n = d.DRUG.str.lower()
    d["her"] = (n == "heroin").astype(int)
    d["fen"] = n.str.contains("fentan").astype(int)
    d["pill"] = n.str.contains("hydrocodone|oxycodone").astype(int)
    d["oth"] = 1 - d[["her", "fen", "pill"]].max(axis=1)
    e, l = d[d.year.between(2010, 2013)], d[d.year.between(2017, 2019)]
    m = e.groupby("fips")[["her", "pill", "oth"]].sum().join(l.groupby("fips")[["her", "fen"]].sum().add_suffix("_late"), how="outer").fillna(0)
    return m.reset_index(), len(d)


def z(s):
    return (s - s.mean()) / s.std(ddof=0)


def row(spec, fill, term, r, n, deaths):
    b, se = r.params[term], r.bse[term]
    return dict(spec=spec, fill=fill, term=term, b=round(b, 4), se=round(se, 4), lo=round(b - 1.96 * se, 4), hi=round(b + 1.96 * se, 4), counties=n, deaths=int(deaths))


def main(lab, counties, windows, out):
    out = pathlib.Path(out)
    m, rows_used = market(lab)
    c = pd.read_csv(counties, dtype={"fips": str}, usecols=["fips", "st", "pop2000", "distress"])
    c = c[(c.fips.str[:2] == "18") & (c.fips != "18097")].merge(m, on="fips", how="left").fillna(0)
    for k, col in (("H", "her"), ("P", "pill"), ("V", "oth")):
        c[k] = z(np.log((c[col] + 1) / c.pop2000))
    c["both_late"] = c.her_late + c.fen_late
    c["F"] = np.where(c.both_late >= 30, c.fen_late / c.both_late.clip(lower=1), np.nan)
    p = pd.read_csv(windows, dtype={"fips": str})
    p = p[p.fips.isin(c.fips) & p.t.isin([2011, 2014, 2017]) & (p.py > 0)].merge(c, on="fips")
    info = [("lab rows used", rows_used), ("counties", c.fips.nunique()), ("counties with F", int(c.F.notna().sum())),
            ("hidden county-windows of %d" % len(p), int(p.hidden.sum())), ("deaths shown, by window", p[p.hidden == 0].groupby("t").n.sum().astype(int).to_dict()),
            ("correlation of distress with H, P, V", [round(float(np.corrcoef(c.distress, c[k])[0, 1]), 2) for k in "HPV"]),
            ("SD of distress across these counties", round(float(c.distress.std(ddof=0)), 3)),
            ("F: mean, min, max", [round(float(v), 2) for v in (c.F.mean(), c.F.min(), c.F.max())])]
    res = []
    for fill in (1, 5, 9):
        p["y"] = np.where(p.hidden == 1, fill, p.n)
        p["late"] = (p.t == 2017).astype(int)
        for t in (2011, 2014, 2017):
            q = p[p.t == t]
            for spec, f in ((f"L {t}: distress alone", "y ~ distress"), (f"L {t}: with the market", "y ~ distress + H + P + V")):
                r = smf.glm(f, q, family=sm.families.Poisson(), offset=np.log(q.py)).fit(cov_type="HC1")
                for term in r.params.index[1:]:
                    res.append(row(spec, fill, term, r, len(q), q.y.sum()))
        q = p[p.t != 2014]
        for spec, f, qq in (("C: change, distress alone", "y ~ distress:late + C(fips) + late", q),
                            ("C: change, with the market", "y ~ distress:late + H:late + P:late + V:late + C(fips) + late", q),
                            ("S: counties with F", "y ~ distress:late + H:late + P:late + V:late + F:late + C(fips) + late", q[q.F.notna()])):
            r = smf.glm(f, qq, family=sm.families.Poisson(), offset=np.log(qq.py)).fit(cov_type="cluster", cov_kwds=dict(groups=qq.fips.astype("category").cat.codes))
            for term in [k for k in r.params.index if ":late" in k]:
                res.append(row(spec, fill, term, r, qq.fips.nunique(), qq.y.sum()))
    pd.DataFrame(res).to_csv(out / "g_in_models.csv", index=False)
    pd.DataFrame(info, columns=["what", "value"]).to_csv(out / "g_in_info.csv", index=False)
    p[["fips", "t", "n", "hidden", "py", "distress", "H", "P", "V", "F"]].to_csv(out / "g_in_panel.csv", index=False)
    for a in info:
        print(a)
    print(pd.DataFrame(res).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
