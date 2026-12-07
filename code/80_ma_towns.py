"""The registered out-of-sample test among Massachusetts's 351 cities and towns.

The plan was registered on OSF before any town count was read. This script follows it:
  deaths      the Department of Public Health's counts of opioid-related overdose deaths, all intents, by city or town of residence:
              2012-2014 from the table posted May 2017 and 2015-2021 from the table posted June 2022, the more recent figure for each year;
  hardship    the economic distress index built for the 351 cities and towns from the 2000 Census SF3 exactly as code/75 builds it for
              Connecticut (its functions are imported), standardized across them;
  population  Census subcounty estimates, vintages 2019 and 2024;
  T           2015, fixed from the Department's statewide briefs, so the earlier period is 2012-2016 and the later 2017 on;
  model       Poisson, log population offset, county-by-year effects, errors clustered by town.
P1: the coefficient on the index over all years. P2: the index by later period. P3: the mean yearly coefficient of the last three years
less the mean of the earlier period's. Checks, which do not change a verdict: without the five largest cities, county and year effects
entered separately, deaths by town of occurrence (2015-2021), and the index on the national county scale.
Outputs are coefficients and totals only: f_ma_models.csv, f_ma_by_year.csv, f_ma_info.csv, f_ma_town_distress.csv (no deaths).

  python3.13 -I code/80_ma_towns.py <towns docx dir> <sf3 ma raw dir> <sf3 table matrix txt> <popest raw dir> <companion county_analysis.csv> <out dir>
"""
import csv
import importlib.util
import io
import pathlib
import re
import sys
import zipfile

import docx
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

here = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ct75", here / "75_ct_towns.py")
CT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CT)
PARTS = CT.PARTS
T = 2015
towns_dir, raw, matpath, popdir, county_csv, out = map(pathlib.Path, sys.argv[1:7])
info = {}


def sf3(raw, mat, pre):
    """code/75's sf3(), with the state's file prefix as an argument; the fields, offsets and checks are the same."""
    geo = {}
    z = zipfile.ZipFile(raw / f"{pre}geo_uf3.zip")
    for line in io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1"):
        sl, gc = line[8:11], line[11:13]
        if gc == "00" and sl in ("040", "050", "060"):
            geo[line[18:25]] = dict(sumlev=sl, county=line[31:34], cousub=line[36:41], name=line[200:290].strip())
    want = {"01": ["P001001"], "03": [f"P037{i:03d}" for i in range(1, 36)], "04": [f"P042{i:03d}" for i in range(1, 50)] + [f"P043{i:03d}" for i in range(1, 16)],
            "06": ["P053001", "P064001", "P064002", "P064003"], "07": [f"P087{i:03d}" for i in range(1, 18)]}
    vals = {k: {} for k in geo}
    for s, fields in want.items():
        names = mat[s]
        z = zipfile.ZipFile(raw / f"{pre}000{s}_uf3.zip")
        for r in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1")):
            assert len(r) == 5 + len(names)
            if r[4] in vals:
                for f in fields:
                    vals[r[4]][f] = float(r[5 + names.index(f)])
    d = pd.DataFrame([{**geo[k], **vals[k]} for k in geo])
    assert np.allclose(d.P037001, d.P037002 + d.P037019) and np.allclose(d.P042001, d.P042002 + d.P042026) and np.allclose(d.P043001, d.P043002 + d.P043009)
    assert np.allclose(d.P064001, d.P064002 + d.P064003) and np.allclose(d.P087001, d.P087002 + d.P087010)
    state_mhhi = float(d.loc[d.sumlev == "040", "P053001"].iloc[0])
    d["pov"] = d.P087002 / d.P087001 * 100
    d["inc_ratio"] = state_mhhi / d.P053001 * 100
    d["pubassist"] = d.P064002 / d.P064001 * 100
    ba = d[[f"P037{i:03d}" for i in (15, 16, 17, 18, 32, 33, 34, 35)]].sum(axis=1)
    d["nodegree"] = 100 - ba / d.P037001 * 100
    d["notworking"] = (1 - (d.P043006 + d.P043013) / d.P043001) * 100
    dis = d.P042014 + d.P042038
    d["workdis"] = dis / (dis + d.P042017 + d.P042041) * 100
    d["pop2000"] = d.P001001
    return d


def norm(s):
    s = re.sub(r"[\d*†‡]+$", "", str(s).strip())
    s = re.sub(r"\s+", " ", s.upper().replace(".", "").replace("-", " ")).strip()
    for suf in (" TOWN CITY", " TOWN", " CITY"):
        if s.endswith(suf):
            s = s[:-len(suf)]
    return {"MANCHESTER": "MANCHESTER BY THE SEA", "NORTH ATTLEBORO": "NORTH ATTLEBOROUGH"}.get(s, s)


# ---- the index
d = sf3(raw, CT.matrix(matpath), "ma")
t = d[(d.sumlev == "060") & (d.cousub != "00000") & (d.pop2000 > 0)].copy()
info["cities and towns with a 2000 population"] = len(t)
zt = lambda s: (s - s.mean()) / s.std()
Z = t[PARTS].apply(zt)
w, share = CT.pc1(Z.to_numpy())
t["distress_town"] = zt(Z.to_numpy() @ w)
c = pd.read_csv(county_csv, dtype={"fips": str})
mu, sd = c[PARTS].mean(), c[PARTS].std()
Zc = ((c[PARTS] - mu) / sd).to_numpy()
wc, _ = CT.pc1(Zc)
t["distress_national"] = (((t[PARTS] - mu) / sd).to_numpy() @ wc) / (Zc @ wc).std(ddof=1)
t["key"] = t.name.map(norm)
assert t.key.is_unique
info["first component's share of variance"] = round(float(share), 4)
info["index weights, " + ", ".join(PARTS)] = " ".join(f"{x:.3f}" for x in w)
t[["cousub", "county", "name", "pop2000"] + PARTS + ["distress_town", "distress_national"]].to_csv(out / "f_ma_town_distress.csv", index=False)


# ---- deaths
def table(doc, kind):
    """Rows of (town, year, count) from the tables whose first header cell names the kind; every cell must be a whole number."""
    rows = []
    for tb in doc.tables:
        head = [x.text.strip() for x in tb.rows[0].cells]
        if not head[0].startswith(kind) or len(tb.rows) < 3:
            continue
        yrs = [int(re.match(r"(20\d\d)", x.text.strip()).group(1)) for x in tb.rows[1].cells[1:]]
        for r in tb.rows[2:]:
            cells = [x.text.strip() for x in r.cells]
            if cells[0] in ("", head[0]) or not cells[1].replace(",", "").isdigit():
                continue
            rows += [(cells[0], y, int(v.replace(",", ""))) for y, v in zip(yrs, cells[1:])]
    return pd.DataFrame(rows, columns=["town", "year", "n"])


a = table(docx.Document(towns_dir / "town-by-town-listings-may-2017.docx"), "City/Town")
b = docx.Document(towns_dir / "Opioid-related-Overdose-Deaths-by-City-Town-June-2022.docx")
res, occ = table(b, "City/Town of Residence"), table(b, "City/Town of Death Occurrence")
info["rows read: May 2017 table, June 2022 residence, June 2022 occurrence"] = f"{len(a)} {len(res)} {len(occ)}"
both = a[a.year.isin([2015, 2016])].merge(res, on=["town", "year"], suffixes=("_2017", "_2022"))
info["2015-2016 town-years in both tables; equal"] = f"{len(both)}; {int((both.n_2017 == both.n_2022).sum())}"
dr = pd.concat([a[a.year <= 2014], res])
panels = {}
for lab, x in (("residence", dr), ("occurrence", occ)):
    x = x.assign(key=x.town.map(norm))
    tot = x[x.key.str.contains("TOTAL")]
    x = x[~x.key.str.contains("TOTAL")]
    un = sorted(set(x.key) - set(t.key))
    info[f"{lab}: names not matched to a city or town"] = "; ".join(un) if un else "none"
    info[f"{lab}: deaths in unmatched rows"] = int(x[~x.key.isin(t.key)].n.sum())
    x = x[x.key.isin(t.key)]
    info[f"{lab}: cities and towns in the tables"] = int(x.key.nunique())
    info[f"{lab}: deaths assigned, by year"] = " ".join(f"{y}:{n}" for y, n in x.groupby("year").n.sum().items())
    if len(tot):
        info[f"{lab}: printed totals, by year"] = " ".join(f"{y}:{n}" for y, n in tot.groupby("year").n.max().items())
    panels[lab] = x

# ---- populations
pa = pd.read_csv(popdir / "sub-est2019_25.csv", dtype=str, encoding="latin-1")
pb = pd.read_csv(popdir / "sub-est2024_25.csv", dtype=str, encoding="latin-1")
pa, pb = pa[pa.SUMLEV == "061"], pb[pb.SUMLEV == "061"]
# joined by name, not by code: a town that changes its legal form, as Framingham did, gets a new county-subdivision code
pop = pd.concat([pa[["NAME"]].assign(year=y, pop=pa[f"POPESTIMATE{y}"].astype(float)) for y in range(2012, 2020)] +
                [pb[["NAME"]].assign(year=y, pop=pb[f"POPESTIMATE{y}"].astype(float)) for y in range(2020, 2022)])
pop["key"] = pop.NAME.map(norm)
assert not pop.duplicated(["key", "year"]).any() and set(pop.key) == set(t.key), sorted(set(pop.key) ^ set(t.key))
pop = pop[["key", "year", "pop"]]


def panel(x):
    p = pop.merge(t[["cousub", "county", "key", "pop2000", "distress_town", "distress_national"]], on="key").merge(x[["key", "year", "n"]], on=["key", "year"], how="left")
    p = p[p.year.isin(sorted(x.year.unique()))]
    p["n"] = p.n.fillna(0)
    p = p[p["pop"] > 0].copy()
    p["late"] = (p.year >= T + 2).astype(int)
    p["cy"] = p.county + "_" + p.year.astype(str)
    return p


def fit(p, rhs, fe="C(cy)"):
    return smf.glm(f"n ~ {rhs} + {fe}", p, family=sm.families.Poisson(), offset=np.log(p["pop"])).fit(cov_type="cluster", cov_kwds={"groups": p.cousub.astype("category").cat.codes})


rows, by = [], []


def run(lab, p, x="distress_town", fe="C(cy)"):
    m1 = fit(p, x, fe)
    rows.append(dict(spec=lab, prediction="P1 level, all years", b=m1.params[x], se=m1.bse[x], lo=m1.conf_int().loc[x, 0], hi=m1.conf_int().loc[x, 1], deaths=int(p.n.sum()), town_years=len(p), towns=p.cousub.nunique()))
    for nm, q in (("earlier period", p[p.late == 0]), ("later period", p[p.late == 1])):
        if len(q):
            m = fit(q, x, fe)
            rows.append(dict(spec=lab, prediction=f"gradient, {nm}", b=m.params[x], se=m.bse[x], lo=m.conf_int().loc[x, 0], hi=m.conf_int().loc[x, 1], deaths=int(q.n.sum()), town_years=len(q), towns=q.cousub.nunique()))
    if p.late.nunique() == 2:
        m2 = fit(p, f"{x} + {x}:late", fe)
        k = f"{x}:late"
        rows.append(dict(spec=lab, prediction="P2 change, later less earlier", b=m2.params[k], se=m2.bse[k], lo=m2.conf_int().loc[k, 0], hi=m2.conf_int().loc[k, 1], deaths=int(p.n.sum()), town_years=len(p), towns=p.cousub.nunique()))
    # by year, from one model, with the covariance needed for P3
    yrs = sorted(p.year.unique())
    q = p.copy()
    for y in yrs:
        q[f"d{y}"] = q[x] * (q.year == y)
    m3 = fit(q, " + ".join(f"d{y}" for y in yrs), fe)
    for y in yrs:
        by.append(dict(spec=lab, year=y, b=m3.params[f"d{y}"], se=m3.bse[f"d{y}"], deaths_year=int(p[p.year == y].n.sum())))
    early, last = [y for y in yrs if y <= T + 1], yrs[-3:]
    if early:
        L = np.zeros(len(m3.params))
        for y in last:
            L[list(m3.params.index).index(f"d{y}")] += 1 / len(last)
        for y in early:
            L[list(m3.params.index).index(f"d{y}")] -= 1 / len(early)
        est, se = float(L @ m3.params.to_numpy()), float(np.sqrt(L @ m3.cov_params().to_numpy() @ L))
        rows.append(dict(spec=lab, prediction=f"P3 path, mean of {last[0]}-{last[-1]} less mean of {early[0]}-{early[-1]}", b=est, se=se, lo=est - 1.96 * se, hi=est + 1.96 * se,
                         deaths=int(p.n.sum()), town_years=len(p), towns=p.cousub.nunique()))


p = panel(panels["residence"])
info["panel: town-years, towns, years"] = f"{len(p)}, {p.cousub.nunique()}, {p.year.min()}-{p.year.max()}"
if len(sys.argv) > 7:   # the town-year panel for the check in code/80b; it goes under data/, never out_ref/
    p[["key", "cousub", "county", "year", "n", "pop", "distress_town", "late"]].to_csv(sys.argv[7], index=False)
run("registered model: residence, county-by-year effects", p)
big5 = t.sort_values("pop2000").cousub.tail(5)
info["five largest cities, left out in one check"] = ", ".join(t[t.cousub.isin(big5)].name)
run("check: without the five largest cities", p[~p.cousub.isin(big5)])
run("check: county and year effects entered separately", p, fe="C(county) + C(year)")
run("check: index on the national county scale", p, x="distress_national")
run("check: deaths by town of occurrence, 2015-2021", panel(panels["occurrence"]))
pd.DataFrame(rows).round(4).to_csv(out / "f_ma_models.csv", index=False)
pd.DataFrame(by).round(4).to_csv(out / "f_ma_by_year.csv", index=False)
pd.Series(info).to_csv(out / "f_ma_info.csv", header=["value"])
pd.set_option("display.width", 250, "display.max_colwidth", 80)
print(pd.Series(info).to_string())
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(pd.DataFrame(by).query("spec.str.startswith('registered')").round(3).to_string(index=False))
