"""England and Wales, which had deindustrialization and heroin but no fentanyl epidemic.

Does local distress in 2001 predict later opiate deaths? Does a market measure add anything?
Deaths: ONS, deaths involving any opiate by local authority, by registration year, 1993-2020. Distress: Census 2001, as close to Monnat's index as the census allows (not in work, long-term sick,
no qualifications, no degree), first principal component. Market: distance to the three forces the National Crime Agency names as the main county lines exporters (Metropolitan, West Midlands, Merseyside),
and force effects, the nearest thing to a market region. Poisson regressions with a population offset; standard errors clustered by police force.

  python code/27_england_wales.py <england_wales raw dir> <out csv>
"""
import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import openpyxl
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

WINDOWS = {"1993-2000": range(1993, 2001), "2001-2007": range(2001, 2008), "2008-2013": range(2008, 2014), "2014-2020": range(2014, 2021)}
# 2015-2020 changes from the census file's areas to the deaths file's
SUCCESSOR = {"E06000048": "E06000057", "E08000020": "E08000037", "E07000097": "E07000242", "E07000101": "E07000243", "E07000100": "E07000240", "E07000104": "E07000241",
             "E06000028": "E06000058", "E06000029": "E06000058", "E07000048": "E06000058", "E07000049": "E06000059", "E07000050": "E06000059", "E07000051": "E06000059", "E07000052": "E06000059", "E07000053": "E06000059",
             "E07000004": "E06000060", "E07000005": "E06000060", "E07000006": "E06000060", "E07000007": "E06000060", "E07000205": "E07000244", "E07000206": "E07000244", "E07000201": "E07000245", "E07000204": "E07000245",
             "E07000190": "E07000246", "E07000191": "E07000246", "E07000150": "E06000061", "E07000152": "E06000061", "E07000153": "E06000061", "E07000156": "E06000061",
             "E07000151": "E06000062", "E07000154": "E06000062", "E07000155": "E06000062"}
HUBS = {"Metropolitan Police": "E09000033", "West Midlands": "E08000025", "Merseyside": "E08000012"}  # Westminster, Birmingham, Liverpool


def z(v):
    return (v - v.mean()) / v.std()


def deaths(raw):
    ws = openpyxl.load_workbook(raw / "deathsinvolvinganyopiatebylocalauthority19932020.xlsx", read_only=True, data_only=True)["Table 1"]
    rows = list(ws.iter_rows(values_only=True))
    h = next(i for i, r in enumerate(rows) if r[0] == "Area Codes")
    yrs = {j: int(str(x)[:4]) for j, x in enumerate(rows[h]) if x is not None and str(x)[:4].isdigit()}
    out = {}
    other = set()
    region = None
    for r in rows[h + 1:]:
        code = r[0]
        if not code:
            continue
        code = str(code).strip()
        if code.startswith("E12") or code == "W92000004":
            region = str(r[1]).strip().title()
        if code[:3] in ("E06", "E07", "E08", "E09", "W06"):
            row = {"region": region}
            for j, y in yrs.items():
                v = r[j]
                if not isinstance(v, (int, float)):
                    other.add(str(v).strip())
                    v = 0.0 if str(v).strip() in (":", "-", "None", "") else float(str(v).replace(",", ""))
                row[y] = float(v)
            out[code] = row
    print("non-numeric death cells", other)
    return pd.DataFrame(out).T


def census(raw):
    g = raw / "geo_census"

    def rd(f, col):
        d = pd.read_csv(g / f, dtype={"GEOGRAPHY_CODE": str})
        return d.pivot_table(index="GEOGRAPHY_CODE", columns=col, values="OBS_VALUE", aggfunc="first")

    a, q, h, ag, e = rd("ks009a.csv", "CELL_NAME"), rd("ks013.csv", "CELL_NAME"), rd("ks008.csv", "C_CARER_NAME"), rd("ks002.csv", "CELL_NAME"), rd("ks006.csv", "C_ETHPUK11_NAME")
    c = pd.DataFrame({"pop": ag["All usual residents"], "n1674": a["All usual residents aged 16 to 74"], "inwork": a["Economically active: In employment"], "sick": a["Economically inactive: Long-term sick or disabled"],
                      "noqual": q["No qualifications"], "degree": q["Highest level of qualification: Level 4 qualifications and above"],
                      "old": ag[["Age 65 to 74", "Age 75 to 84", "Age 85 to 89", "Age 90 and over"]].sum(axis=1), "age2544": ag[["Age 25 to 29", "Age 30 to 44"]].sum(axis=1), "wbrit": e["White: British"]})
    c.index = [SUCCESSOR.get(i, i) for i in c.index]
    c = c.groupby(level=0).sum()
    return c


def fit(d, y, xs, cluster, offset):
    """Errors clustered by force, with G/(G-1) only: the usual (n-1)/(n-k) factor would count dummies nested in forces."""
    X = sm.add_constant(d[xs].astype(float), has_constant="add")
    g = pd.factorize(d[cluster])[0]
    m = sm.GLM(d[y].astype(float), X, family=sm.families.Poisson(), offset=np.log(d[offset].astype(float))).fit(cov_type="cluster", cov_kwds=dict(groups=g, use_correction=False))
    G = g.max() + 1
    bse = m.bse * np.sqrt(G / (G - 1))
    return SimpleNamespace(params=m.params, bse=bse, pvalues=pd.Series(2 * norm.sf(np.abs(m.params / bse)), index=m.params.index), nobs=m.nobs, deviance=m.deviance)


def prepare(raw):
    raw = pathlib.Path(raw)
    D, C = deaths(raw), census(raw)
    print("deaths areas", len(D), "census areas", len(C), "unmatched in deaths", sorted(set(D.index) - set(C.index))[:12], "unmatched in census", sorted(set(C.index) - set(D.index))[:12])
    d = D.join(C, how="inner")
    lk = pd.DataFrame([f["attributes"] for f in json.load(open(raw / "geo_census/lad20_pfa20.json"))["features"]]).drop_duplicates("LAD20CD").set_index("LAD20CD")
    d["force"] = lk.PFA20NM.reindex(d.index)
    d.loc[["E06000061", "E06000062"], "force"] = "Northamptonshire"
    print("no force", list(d.index[d.force.isna()]), "forces", d.force.nunique())
    ce = {f["attributes"]["lad18cd"]: (f["centroid"]["x"], f["centroid"]["y"]) for f in json.load(open(raw / "geo_census/lad18_centroid.json"))["features"]}
    miss = [i for i in d.index if i not in ce]
    print("no centroid in 2018 file", miss)
    for i in miss:  # merged areas: mean of their former districts
        ce[i] = tuple(np.mean([ce[k] for k, v in SUCCESSOR.items() if v == i and k in ce], axis=0))
    xy = np.array([ce[i] for i in d.index])
    hub = np.array([ce[v] for v in HUBS.values()])
    km = np.sqrt(((xy[:, None, :] - hub[None, :, :]) ** 2).sum(2)).min(1) / 1000
    d["km_hub"] = km
    d["log_km"] = z(np.log(km + 10))
    d["exporter_force"] = d.force.isin(list(HUBS)).astype(float)
    p = d["n1674"].astype(float)
    d["notwork_s"], d["sick_s"], d["noqual_s"], d["nodegree_s"] = 1 - d.inwork / p, d.sick / p, d.noqual / p, 1 - d.degree / p
    S = np.column_stack([z(d[c].astype(float)) for c in ("notwork_s", "sick_s", "noqual_s", "nodegree_s")])
    u, s, vt = np.linalg.svd(S - S.mean(0), full_matrices=False)
    pc = u[:, 0] * s[0] * np.sign(vt[0].sum())
    d["distress"] = z(pc)
    print("loadings", np.round(vt[0] * np.sign(vt[0].sum()), 2), "share of variance", round(float(s[0] ** 2 / (s ** 2).sum()), 2), "corr distress, km", round(float(np.corrcoef(d.distress, d.log_km)[0, 1]), 2))
    d["old"] = z(d.old.astype(float) / d["pop"].astype(float))
    d["young"] = z(d.age2544.astype(float) / d["pop"].astype(float))
    d["wbrit"] = z(d.wbrit.astype(float) / d["pop"].astype(float))
    d["lpop"] = z(np.log(d["pop"].astype(float)))
    d["lpop2"] = d.lpop ** 2
    ctl = ["old", "young", "wbrit", "lpop", "lpop2"]
    reg = pd.get_dummies(d.region, drop_first=True, dtype=float)
    reg.columns = ["R_" + c for c in reg.columns]
    frc = pd.get_dummies(d.force, drop_first=True, dtype=float)
    frc.columns = ["F_" + c for c in frc.columns]
    d = pd.concat([d, reg, frc], axis=1)
    R, F = list(reg.columns), list(frc.columns)
    for w, ys in WINDOWS.items():
        d["y_" + w] = d[list(ys)].sum(axis=1)
        d["py_" + w] = d["pop"].astype(float) * len(ys)
    print("deaths by window", {w: int(d["y_" + w].sum()) for w in WINDOWS}, "areas", len(d))
    return d, ctl, R, F


def main(raw, out):
    d, ctl, R, F = prepare(raw)
    rows = []

    def rec(run, w, m, x):
        rows.append(dict(run=run, window=w, term=x, b=round(float(m.params[x]), 4), se=round(float(m.bse[x]), 4), p=round(float(m.pvalues[x]), 4), rr=round(float(np.exp(m.params[x])), 3), n=int(m.nobs)))

    for w in WINDOWS:
        y, o = "y_" + w, "py_" + w
        rec("distress alone", w, fit(d, y, ["distress"], "force", o), "distress")
        rec("distress, controls", w, fit(d, y, ["distress"] + ctl, "force", o), "distress")
        rec("distress, controls, region", w, fit(d, y, ["distress"] + ctl + R, "force", o), "distress")
        rec("distress, controls, force", w, fit(d, y, ["distress"] + ctl + F, "force", o), "distress")
        m = fit(d, y, ["distress", "log_km"] + ctl + R, "force", o)
        rec("distress and distance, region", w, m, "distress")
        rec("distress and distance, region", w, m, "log_km")
        m = fit(d, y, ["log_km"] + ctl + R, "force", o)
        rec("distance alone, region", w, m, "log_km")
        m = fit(d, y, ["distress", "exporter_force"] + ctl + R, "force", o)
        rec("exporter force, region", w, m, "exporter_force")
        for c in ("notwork_s", "sick_s", "noqual_s", "nodegree_s"):
            d["_c"] = z(d[c].astype(float))
            rec("one component, controls, region", w, fit(d, y, ["_c"] + ctl + R, "force", o), "_c")
            rows[-1]["term"] = c
        d["_a"], d["_b"] = z(d.sick_s.astype(float)), z(d.notwork_s.astype(float))
    # how much each explains: share of the null deviance left after controls and region
    for w in WINDOWS:
        y, o = "y_" + w, "py_" + w
        dv = lambda xs: float(fit(d, y, xs, "force", o).deviance)
        d0, dc = dv(["lpop"]), dv(ctl)
        print(w, "deviance: controls", round(dc), "+distress", round(dv(ctl + ["distress"])), "+region", round(dv(ctl + R)), "+distress+region", round(dv(ctl + R + ["distress"])), "+force", round(dv(ctl + F)), "+force+distress", round(dv(ctl + F + ["distress"])), "+region+distance", round(dv(ctl + R + ["log_km"])))
    # changes: did the distress gradient or distance change between windows? area effects, force-clustered
    long = d.reset_index().melt(id_vars=["index", "force", "distress", "log_km", "exporter_force", "sick_s", "notwork_s"] + R, value_vars=["y_" + w for w in WINDOWS], var_name="w", value_name="y")
    long["w"] = long.w.str[2:]
    long["py"] = [d.loc[i, "py_" + w] for i, w in zip(long["index"], long.w)]
    for a, b in (("1993-2000", "2001-2007"), ("2001-2007", "2008-2013"), ("2008-2013", "2014-2020"), ("1993-2000", "2014-2020")):
        l = long[long.w.isin([a, b])].copy()
        l["post"] = (l.w == b).astype(float)
        keep = l.groupby("index").y.transform("sum") > 0
        l = l[keep]
        ae = pd.get_dummies(l["index"], drop_first=True, dtype=float)
        ae.columns = [f"A{c}" for c in ae.columns]
        for x in ("distress", "log_km"):
            l["i_" + x] = l[x] * l.post
        rg = [c for c in R]
        for c in rg:
            l["t_" + c] = l[c] * l.post
        L = pd.concat([l, ae], axis=1)
        m = fit(L, "y", ["post", "i_distress", "i_log_km"] + ["t_" + c for c in rg] + list(ae.columns), "force", "py")
        for x in ("i_distress", "i_log_km"):
            rec(f"change {a} to {b}, within region", b, m, x)
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 50)
    print(r.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
