"""Distress and drug deaths in Scotland, Canada and Australia.

Scotland: NRS drug misuse deaths by council area in five-year periods, as counts over a population implied by counts and age-standardized rates, with Annual Population Survey 2005-2007 (not employed, unemployed, no qualifications, no NVQ4+, long-term sick among the inactive).
Canada: Health Infobase apparent opioid toxicity deaths, crude rate by province, 2016-2024; OECD regional labour and attainment, 2011-2013. Australia: Penington unintentional opioid death rates by state, 2001-2023, OECD labour measures only.
Few units in Canada and Australia, so ranks and permutation tests only, and those are descriptive.

  python code/31_other_settings_distress.py <canada_scotland dir> <products v15 dir> <england_wales raw dir> <out csv> [<NRS workbook with Table_C4>]
  Since 2026-12-06 the paper passes NRS's 2025 edition, raw/nrs_drug_related_deaths/20261206/drug-related-deaths-main-tables.xlsx.
"""
import importlib.util
import pathlib
import sys

import numpy as np
import openpyxl
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

spec = importlib.util.spec_from_file_location("ew", pathlib.Path(__file__).resolve().parent / "27_england_wales.py")
ew = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ew)
z = ew.z
SEED = 20261107


def pc1(df):
    X = df.apply(z).to_numpy()
    u, s, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    sg = np.sign(vt[0].sum())
    return z(pd.Series(u[:, 0] * s[0] * sg, index=df.index)), np.round(vt[0] * sg, 2), round(float(s[0] ** 2 / (s ** 2).sum()), 2)


def perm(x, y, reps=9999):
    """Spearman and a one-sided permutation p for a positive relation."""
    r = spearmanr(x, y)[0]
    g = np.random.default_rng(SEED)
    v = np.array([spearmanr(g.permutation(x), y)[0] for _ in range(reps)])
    return float(r), float((1 + (v >= r).sum()) / (reps + 1))


def aps(raw):
    a = pd.read_csv(raw / "aps_2005_07.csv")
    a = a.pivot_table(index="GEOGRAPHY_CODE", columns="VARIABLE", values="OBS_VALUE", aggfunc="mean")
    return pd.DataFrame({"notemp": 100 - a[45], "unemp": a[84], "noqual": a[344], "nohigh": 100 - a[290], "sick": a[1496]})


def scotland(raw, nrs=None):
    ws = openpyxl.load_workbook(nrs or raw / "nrs_drug-related-deaths-data.xlsx", read_only=True, data_only=True)["Table_C4"]
    rows = list(ws.iter_rows(values_only=True))
    h = next(i for i, r in enumerate(rows) if r[0] == "Council area")
    c = pd.DataFrame([r[:6] for r in rows[h + 1:] if r[0]], columns=["area", "period", "rate", "lo", "hi", "n"])
    c["area"] = c.area.str.strip()
    c["rate"] = pd.to_numeric(c.rate, errors="coerce")
    c["n"] = pd.to_numeric(c.n, errors="coerce")
    c["period"] = c.period.str.replace(" ", "")
    a = aps(raw)
    names = pd.read_csv(raw / "aps_2005_07.csv").drop_duplicates("GEOGRAPHY_CODE").set_index("GEOGRAPHY_CODE").GEOGRAPHY_NAME
    s = a[a.index.str.startswith("S12")].copy()
    s["area"] = names.reindex(s.index).str.replace(" & ", " and ").str.strip()
    s = s.set_index("area").dropna()
    fix = {"Edinburgh, City of": "City of Edinburgh", "Eilean Siar": "Na h-Eileanan Siar", "Na h-Eileanan an Iar": "Na h-Eileanan Siar", "Glasgow": "Glasgow City", "Dundee": "Dundee City", "Aberdeen": "Aberdeen City"}
    s.index = [fix.get(i, i) for i in s.index]
    print("Scotland unmatched", sorted(set(s.index) - set(c.area))[:8], sorted(set(c.area) - set(s.index) - {"Scotland"})[:8])
    s["distress"], load, var = pc1(s[["notemp", "unemp", "noqual", "nohigh", "sick"]])
    print("Scotland loadings", load, "variance", var, "councils", len(s))
    rows = []
    # counts on every council, with a population implied by counts and age-standardized rates, so small councils whose rates are withheld stay in
    c["implied"] = c.n / c.rate * 1e5 / 5
    popn = c[c.rate > 0].groupby("area").implied.median().reindex(s.index)
    early = None
    for p in ("2000-2004", "2005-2009", "2010-2014", "2015-2019", "2020-2024"):
        k = c[c.period == p].set_index("area").reindex(s.index)
        ok = k.n.notna() & popn.notna()
        m = sm.GLM(k.n[ok], sm.add_constant(s.distress[ok].to_numpy()), family=sm.families.Poisson(), offset=np.log(popn[ok] * 5)).fit(cov_type="HC1")
        okr = k.rate.notna()
        r, pv = perm(s.distress[okr].to_numpy(), k.rate[okr].to_numpy())
        row = dict(setting="Scotland", period=p, units=int(ok.sum()), rr=np.exp(m.params.iloc[1]), b=m.params.iloc[1], se=m.bse.iloc[1], spearman=r, perm_p=pv, units_with_rates=int(okr.sum()))
        if early is None:
            early = np.log((k.n + .5) / (popn * 5))
        else:
            ok2 = ok & early.notna()
            m2 = sm.GLM(k.n[ok2], sm.add_constant(np.column_stack([s.distress[ok2], early[ok2]])), family=sm.families.Poisson(), offset=np.log(popn[ok2] * 5)).fit(cov_type="HC1")
            row.update(rr_with_2000_04=np.exp(m2.params.iloc[1]), b_with=m2.params.iloc[1], se_with=m2.bse.iloc[1])
        rows.append(row)
    return rows


def england_same_measure(raw, ewraw):
    """England and Wales on the survey measure used for Scotland, as a check that the measure behaves like the census one."""
    d, ctl, R, F = ew.prepare(ewraw)
    a = aps(raw).reindex(d.index).dropna()
    k = d.loc[a.index]
    v, _, _ = pc1(a[["notemp", "unemp", "noqual", "nohigh", "sick"]])
    y = k[list(range(2008, 2021))].sum(axis=1).to_numpy(float)
    m = sm.GLM(y, sm.add_constant(v.to_numpy()), family=sm.families.Poisson(), offset=np.log(k["pop"].to_numpy(float) * 13)).fit(cov_type="cluster", cov_kwds=dict(groups=pd.factorize(k.force)[0]))
    return dict(setting="England and Wales, Scottish measure, no controls", period="2008-2020", units=len(k), rr=np.exp(m.params[1]), b=m.params[1], se=m.bse[1])


def oecd(raw, cc):
    L = pd.read_csv(raw / "oecd_lab.csv", low_memory=False)
    A = pd.read_csv(raw / "oecd_attain.csv", low_memory=False)
    key = lambda s: s.astype(str).str.split(":").str[0]
    def one(d, **f):
        for c, v in f.items():
            col = next(x for x in d.columns if x.startswith(c + ":"))
            d = d[key(d[col]) == v]
        area = d[next(x for x in d.columns if x.startswith("REF_AREA:"))]
        return d.assign(area=area).groupby("area").OBS_VALUE.mean()
    tl = dict(TERRITORIAL_LEVEL="TL2")
    u = one(L, MEASURE="UNE_RATE", AGE="Y15T64", SEX="_T", **tl)
    e = one(L, MEASURE="EMP_RATIO", AGE="Y15T64", SEX="_T", **tl)
    low = one(A, EDUCATION_LEV="ISCED11_0T2", AGE="Y25T64", SEX="_T", **tl)
    hi = one(A, EDUCATION_LEV="ISCED11_5T8", AGE="Y25T64", SEX="_T", **tl)
    o = pd.DataFrame({"unemp": u, "notemp": 100 - e, "low": low, "nohigh": 100 - hi})
    return o[o.index.str.startswith(cc)]


def canada(raw):
    h = pd.read_csv(raw / "ca_harms.csv", low_memory=False, encoding="latin-1")
    h = h[(h.Substance == "Opioids") & (h.Source == "Deaths") & (h.Specific_Measure == "Overall numbers") & (h.Time_Period == "By year") & (h.Unit == "Crude rate")]
    h["Value"] = pd.to_numeric(h.Value, errors="coerce")
    h["year"] = pd.to_numeric(h.Year_Quarter, errors="coerce")
    o = oecd(raw, "CA")
    o.index = o.index.str.split(": ").str[1]
    o = o.rename(index=lambda s: s.strip())
    print("Canada OECD", o.round(1).to_string())
    rows = []
    prov = ["British Columbia", "Alberta", "Saskatchewan", "Manitoba", "Ontario", "Quebec", "New Brunswick", "Nova Scotia", "Prince Edward Island", "Newfoundland and Labrador"]
    o = o.rename(index={"Québec": "Quebec"})
    x = o.reindex(prov).dropna()
    v, load, var = pc1(x)
    print("Canada loadings", load, "variance", var, "provinces", len(x), "regions in deaths", sorted(h.Region.unique())[:16])
    x2 = x[["unemp", "notemp"]]
    labour = pc1(x2)[0]
    for p, (a, b) in {"2016-2024": (2016, 2024), "2016-2019": (2016, 2019), "2020-2024": (2020, 2024)}.items():
        k = h[h.year.between(a, b)].groupby("Region").Value.mean().reindex(x.index)
        ok = k.notna()
        r, pv = perm(v[ok].to_numpy(), k[ok].to_numpy())
        rl, pl = perm(labour[ok].to_numpy(), k[ok].to_numpy())
        rows.append(dict(setting="Canada, provinces", period=p, units=int(ok.sum()), spearman=r, perm_p=pv, spearman_labour_only=rl, perm_p_labour=pl))
    return rows


def australia(raw, prod):
    d = pd.read_csv(prod / "au_deaths_state_year.csv")
    d = d[d.preliminary == 0]
    o = oecd(raw, "AU")
    o.index = o.index.str.split(": ").str[1]
    print("Australia OECD", o.round(1).to_string())
    name = {"New South Wales": "NSW", "Victoria": "VIC", "Queensland": "QLD", "South Australia": "SA", "Western Australia": "WA"}
    x = o.rename(index=name).reindex(list(name.values()))[["unemp", "notemp"]]  # the OECD has no attainment for Australian states
    v, load, var = pc1(x)
    print("Australia loadings", load, "variance", var)
    rows = []
    d["op"] = d.series.isin(["heroin", "methadone", "natural_semisynthetic", "synthetic"])
    for lab, q in (("all opioid series summed", d[d.op].groupby(["unit", "year"]).rate_per_100k.sum().reset_index()), ("heroin", d[d.series == "heroin"]), ("all drugs", d[d.series == "all_drugs"])):
        for p, (a, b) in {"2001-2010": (2001, 2010), "2011-2021": (2011, 2021)}.items():
            k = q[q.year.between(a, b)].groupby("unit").rate_per_100k.mean().reindex(x.index)
            r, pv = perm(v.to_numpy(), k.to_numpy())
            rows.append(dict(setting=f"Australia, five states, {lab}", period=p, units=len(x), spearman=r, perm_p=pv))
    return rows


def main(raw, prod, ewraw, out, nrs=None):
    raw, prod, ewraw = pathlib.Path(raw), pathlib.Path(prod), pathlib.Path(ewraw)
    rows = scotland(raw, pathlib.Path(nrs) if nrs else None) + [england_same_measure(raw, ewraw)] + canada(raw) + australia(raw, prod)
    r = pd.DataFrame(rows).round(3)
    r.to_csv(out, index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 50)
    print(r.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:6])
