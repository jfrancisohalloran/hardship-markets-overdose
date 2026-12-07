"""In Canada, does the distress gradient turn positive where and when fentanyl supply is present? Province-year opioid toxicity deaths against Health Canada's share of samples with fentanyl, 2019-2024.

  python code/34_canada_supply_spread.py <canada_scotland dir> <health_canada_das dir> <out csv>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

spec = importlib.util.spec_from_file_location("os31", pathlib.Path(__file__).resolve().parent / "31_other_settings_distress.py")
o = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o)
CODE = {"BC": "British Columbia", "AB": "Alberta", "SK": "Saskatchewan", "MB": "Manitoba", "ON": "Ontario", "QC": "Quebec", "NB": "New Brunswick", "NS": "Nova Scotia", "PE": "Prince Edward Island", "NL": "Newfoundland and Labrador"}


def main(raw, das, out):
    raw, das = pathlib.Path(raw), pathlib.Path(das)
    h = pd.read_csv(raw / "ca_harms.csv", low_memory=False, encoding="latin-1")
    h = h[(h.Substance == "Opioids") & (h.Source == "Deaths") & (h.Specific_Measure == "Overall numbers") & (h.Time_Period == "By year") & (h.Unit == "Crude rate")].copy()
    h["rate"] = pd.to_numeric(h.Value, errors="coerce")
    h["year"] = pd.to_numeric(h.Year_Quarter, errors="coerce")
    x = o.oecd(raw, "CA")
    x.index = x.index.str.split(": ").str[1].str.strip()
    x = x.rename(index={"Québec": "Quebec"}).reindex(list(CODE.values()))
    dist = o.pc1(x)[0]
    f = pd.read_csv(das / "FENT_samples_by_year_quarter_province.csv", encoding="utf-8-sig")
    f = f[f.Province.isin(CODE) & f.Quarter.astype(str).str.upper().str.startswith("Q")]
    s = f.groupby(["Province", "year"])[["FENT_sample_count", "total_sample_count"]].sum().reset_index()
    s["share"] = 100 * s.FENT_sample_count / s.total_sample_count
    s["Region"] = s.Province.map(CODE)
    d = h[h.Region.isin(CODE.values())][["Region", "year", "rate"]].merge(s[["Region", "year", "share", "total_sample_count"]], on=["Region", "year"]).dropna(subset=["rate", "share"])
    d = d[d.year <= 2024]
    d["distress"] = d.Region.map(dist)
    print("years", sorted(d.year.unique()), "rows", len(d), "provinces", d.Region.nunique())
    print(d.groupby("Region").agg(share=("share", "mean"), rate=("rate", "mean"), n=("total_sample_count", "mean"), distress=("distress", "first")).round(2).sort_values("distress").to_string())
    rows = []
    for y, k in d.groupby("year"):
        rows.append(dict(year=y, rank_distress_deaths=spearmanr(k.distress, k.rate)[0], rank_share_deaths=spearmanr(k.share, k.rate)[0], rank_distress_share=spearmanr(k.distress, k.share)[0], provinces=len(k)))
    r = pd.DataFrame(rows).round(2)
    print(r.to_string(index=False))
    g = pd.factorize(d.Region)[0]
    d["sz"] = (d.share - d.share.mean()) / d.share.std()
    ye = pd.get_dummies(d.year, drop_first=True, dtype=float).to_numpy()
    for lab, xs in (("share only", ["sz"]), ("distress only", ["distress"]), ("both", ["sz", "distress"])):
        m = sm.GLM(d.rate, np.column_stack([np.ones(len(d)), d[xs].to_numpy(float), ye]), family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds=dict(groups=g))
        print(lab, {x: (round(m.params[i + 1], 3), round(m.bse[i + 1], 3), round(m.pvalues[i + 1], 3)) for i, x in enumerate(xs)})
    d["i"] = d.sz * d.distress
    m = sm.GLM(d.rate, np.column_stack([np.ones(len(d)), d[["sz", "distress", "i"]].to_numpy(float), ye]), family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds=dict(groups=g))
    print("interaction", {x: (round(m.params[i + 1], 3), round(m.bse[i + 1], 3), round(m.pvalues[i + 1], 3)) for i, x in enumerate(["share", "distress", "share x distress"])})
    r.to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
