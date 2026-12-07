"""Connecticut's 169 towns, a within-market test of the hardship gradient without suppression. 

What it does
  1. Builds the six parts of the economic distress index for Connecticut's county subdivisions (towns) from the 2000 Census Summary File 3 bulk
     files, the way the companion county study builds them for counties, and the index as the first principal component of the parts'
     correlation matrix across the 169 towns, signed so its weights sum positive, then standardized (one unit = one SD across towns).
     Poverty is SF3 P87 (persons below poverty in 1999), because SAIPE 2000, the county source, has no town estimates. A second index puts the
     towns on the paper's national scale: each part standardized by the 3,055 counties' mean and SD, weighted by the counties' first component,
     divided by the county index's SD (one unit = one SD across US counties). The same SF3 build for Connecticut's eight counties is compared
     with the companion study's county parts as a check on the column offsets.
  2. Reads the Office of the Chief Medical Examiner's accidental drug-related deaths (data.ct.gov rybz-nyjw, 2012-2024), keeps Connecticut
     residents, assigns each to its town of residence (village and misspelt names mapped by hand, below), and counts deaths by town and year,
     all drugs, with fentanyl or a fentanyl analogue found, and without.
  3. Poisson models with log town population as offset (Census subcounty estimates, vintages 2019 and 2024), county-by-year fixed effects
     (main; also county and year, planning region by year, and year only), standard errors clustered by town. Gradient per SD of distress
     before fentanyl took over and after (the takeover year is the first year in which half or more of residents' deaths had fentanyl found),
     the change between them, and the gradient by year. Also each part alone, 2012-2023 only, residence filled from the injury town, and
     without the five largest cities by 2000 population.
  Output is aggregate only: coefficients, statewide totals, and town distress parts (no deaths). Every count written is 10 or more.

Usage
  python3.13 -I code/75_ct_towns.py <deaths rows.csv> <sf3 raw dir> <sf3 table matrix txt> <popest raw dir> <companion county_analysis.csv> <out dir> [<panel csv>]
  The optional last argument writes the town-year panel (counts by town) for code/75b; put it under data/, never out_ref/.
Inputs
  $R/ct_ocme_adrd/2026-11-19/adrd_rybz-nyjw_rows.csv
  $R/census2000_sf3_ct/2026-11-19/ (ctgeo_uf3.zip, ct000{01,03,04,06,07}_uf3.zip)
  data/strengthen/c_ct/sf3_table_matrix.txt (0SF3_table_matrix.doc converted by textutil)
  $R/census_subcounty_popest/2026-11-19/ (sub-est2019_9.csv, sub-est2024_9.csv)
  companion/out/county_analysis.csv
Outputs (out dir, normally out_ref/strengthen/)
  c_town_distress.csv, c_index_weights.csv, c_county_check.csv, c_assignment.csv, c_year_totals.csv, c_models.csv, c_by_year.csv,
  c_quintile_rates.csv, c_unmatched_names.csv
"""
import csv
import io
import pathlib
import re
import sys
import zipfile

import numpy as np
import pandas as pd
import statsmodels.api as sm

PARTS = ["pov", "inc_ratio", "pubassist", "nodegree", "notworking", "workdis"]
OPIOID_COLS = ["Heroin", "Heroin death certificate (DC)", "Fentanyl", "Fentanyl Analogue", "Oxycodone", "Oxymorphone", "Hydrocodone", "Methadone", "Tramad",
               "Hydromorphone", "Morphine (Not Heroin)", "Opiate NOS", "Heroin/Morph/Codeine", "Other Opioid"]
CT_COUNTIES = {"FAIRFIELD", "HARTFORD", "LITCHFIELD", "MIDDLESEX", "NEW HAVEN", "NEW LONDON", "TOLLAND", "WINDHAM"}
# Villages, sections and misspellings -> the town they lie in. Names that straddle towns (Mystic, Old Mystic) are left unassigned.
ALIAS = {
    "WILLIMANTIC": "WINDHAM", "WILLIAMNTIC": "WINDHAM", "WILIMANTIC": "WINDHAM", "NORTH WINDHAM": "WINDHAM", "NORTH WINDAM": "WINDHAM",
    "SOUTH WINDHAM": "WINDHAM", "JEWETT CITY": "GRISWOLD", "UNCASVILLE": "MONTVILLE", "OAKDALE": "MONTVILLE", "WINSTED": "WINCHESTER",
    "WINCHESTER CENTER": "WINCHESTER", "TERRYVILLE": "PLYMOUTH", "PEQUABUCK": "PLYMOUTH", "DANIELSON": "KILLINGLY", "DAYVILLE": "KILLINGLY",
    "ROGERS": "KILLINGLY", "OAKVILLE": "WATERTOWN", "NIANTIC": "EAST LYME", "MOOSUP": "PLAINFIELD", "CENTRAL VILLAGE": "PLAINFIELD",
    "WAUREGAN": "PLAINFIELD", "STAFFORD SPRINGS": "STAFFORD", "STAFFORD SPGS": "STAFFORD", "STAFFORDVILLE": "STAFFORD", "TAFTVILLE": "NORWICH",
    "OCCUM": "NORWICH", "YANTIC": "NORWICH", "PAWCATUCK": "STONINGTON", "BROAD BROOK": "EAST WINDSOR", "BROADBROOK": "EAST WINDSOR",
    "WAREHOUSE POINT": "EAST WINDSOR", "PLANTSVILLE": "SOUTHINGTON", "MILLDALE": "SOUTHINGTON", "UNIONVILLE": "FARMINGTON",
    "MOODUS": "EAST HADDAM", "GALES FERRY": "LEDYARD", "MASHANTUCKET": "LEDYARD", "NORTHFORD": "NORTH BRANFORD", "SANDY HOOK": "NEWTOWN",
    "VERNON-ROCKVILLE": "VERNON", "VERNON ROCKVILLE": "VERNON", "ROCKVILLE": "VERNON", "VERNON ROCKVL": "VERNON", "BALTIC": "SPRAGUE",
    "VERSAILLES": "SPRAGUE", "HIGGANUM": "HADDAM", "NORTH GROSVENORDALE": "THOMPSON", "GROSVENORDALE": "THOMPSON", "QUINEBAUG": "THOMPSON",
    "KENSINGTON": "BERLIN", "EAST BERLIN": "BERLIN", "QUAKER HILL": "WATERFORD", "WEST SUFFIELD": "SUFFIELD", "COS COB": "GREENWICH",
    "RIVERSIDE": "GREENWICH", "OLD GREENWICH": "GREENWICH", "BYRAM": "GREENWICH", "IVORYTON": "ESSEX", "CENTERBROOK": "ESSEX",
    "SOUTH GLASTONBURY": "GLASTONBURY", "S GLASTONBURY": "GLASTONBURY", "N HAVEN": "NORTH HAVEN", "NO HAVEN": "NORTH HAVEN",
    "W HAVEN": "WEST HAVEN", "WEATOGUE": "SIMSBURY", "TARIFFVILLE": "SIMSBURY", "AMSTON": "HEBRON", "FALLS VILLAGE": "CANAAN",
    "GAYLORDSVILLE": "NEW MILFORD", "BANTAM": "LITCHFIELD", "ROCKFALL": "MIDDLEFIELD", "EAST CANAAN": "NORTH CANAAN",
    "MANSFIELD CENTER": "MANSFIELD", "STORRS": "MANSFIELD", "STORRS MANSFIELD": "MANSFIELD", "NORTH GRANBY": "GRANBY",
    "POMFRET CENTER": "POMFRET", "EAST HARTLAND": "HARTLAND", "WEST HARTLAND": "HARTLAND", "WEST CORNWALL": "CORNWALL",
    "CORNWALL BRIDGE": "CORNWALL", "COLLINSVILLE": "CANTON", "ONECO": "STERLING", "WEATHERSFIELD": "WETHERSFIELD",
    "NEW PRESTON": "WASHINGTON", "NEW PRESTON MARBLE DALE": "WASHINGTON", "WATERBRUY": "WATERBURY", "NORTH FRANKLIN": "FRANKLIN",
    "SOUTH LYME": "OLD LYME", "SOUTHPORT": "FAIRFIELD", "NOANK": "GROTON", "GROTON LONG POINT": "GROTON", "EAST WOODSTOCK": "WOODSTOCK",
    "NEW BRIT": "NEW BRITAIN", "FAIR HAVEN": "NEW HAVEN", "WESTVILLE": "NEW HAVEN", "PINE MEADOW": "NEW HARTFORD", "RIVERTON": "BARKHAMSTED",
    "LAKEVILLE": "SALISBURY", "TACONIC": "SALISBURY", "FORESTVILLE": "BRISTOL", "HAZARDVILLE": "ENFIELD", "THOMPSONVILLE": "ENFIELD",
    "WEST MYSTIC": "GROTON", "GROTON CITY": "GROTON", "BALLOUVILLE": "KILLINGLY", "WILLINGTON": "WILLINGTON",
}


def norm(s):
    if not isinstance(s, str):
        return ""
    s = re.sub(r"\s+", " ", s.upper().strip())
    s = s.replace(".", "")
    for a, b in ((r"^E ", "EAST "), (r"^W ", "WEST "), (r"^N ", "NORTH "), (r"^S ", "SOUTH "), (r"^NO ", "NORTH "), (r"^NEW HAVEN CT$", "NEW HAVEN")):
        s = re.sub(a, b, s)
    return s.replace(" TOWN", "") if s.endswith(" TOWN") else s


# ---------------------------------------------------------------- 2000 Census SF3
def matrix(path):
    """Field names by segment, in file order, from the SF3 table matrix."""
    seg = {}
    pat = re.compile(r"\b((?:PCT|HCT|P|H)\d{3}[A-Z]?\d{3})\s+(\d{2})\s+\d+\s*$")
    for line in open(path, encoding="utf-8", errors="replace"):
        m = pat.search(line)
        if m:
            seg.setdefault(m.group(2), []).append(m.group(1))
    return seg


def sf3(raw, mat):
    geo = {}
    z = zipfile.ZipFile(raw / "ctgeo_uf3.zip")
    for line in io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1"):
        sl, gc = line[8:11], line[11:13]
        if gc == "00" and sl in ("040", "050", "060"):
            geo[line[18:25]] = dict(sumlev=sl, county=line[31:34], cousub=line[36:41], name=line[200:290].strip())
    want = {"01": ["P001001"], "03": [f"P037{i:03d}" for i in range(1, 36)], "04": [f"P042{i:03d}" for i in range(1, 50)] + [f"P043{i:03d}" for i in range(1, 16)],
            "06": ["P053001", "P064001", "P064002", "P064003"], "07": [f"P087{i:03d}" for i in range(1, 18)]}
    vals = {k: {} for k in geo}
    for s, fields in want.items():
        names = mat[s]
        z = zipfile.ZipFile(raw / f"ct000{s}_uf3.zip")
        for r in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), encoding="latin-1")):
            assert len(r) == 5 + len(names), f"segment {s}: {len(r)} columns, matrix has {len(names)} fields"
            if r[4] in vals:
                for f in fields:
                    vals[r[4]][f] = float(r[5 + names.index(f)])
    d = pd.DataFrame([{**geo[k], **vals[k]} for k in geo])
    # offsets: totals equal their parts
    assert np.allclose(d.P037001, d.P037002 + d.P037019)
    assert np.allclose(d.P042001, d.P042002 + d.P042026)
    assert np.allclose(d.P043001, d.P043002 + d.P043009)
    assert np.allclose(d.P064001, d.P064002 + d.P064003)
    assert np.allclose(d.P087001, d.P087002 + d.P087010)
    assert np.allclose(d.P087002, d[[f"P087{i:03d}" for i in range(3, 10)]].sum(axis=1))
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
    return d, state_mhhi


def pc1(Z):
    ev, evec = np.linalg.eigh(np.corrcoef(Z.T))
    w = evec[:, -1]
    return w * np.sign(w.sum()), ev[-1] / Z.shape[1]


def build_index(raw, matpath, county_csv):
    d, state_mhhi = sf3(raw, matrix(matpath))
    t = d[d.sumlev == "060"].copy()
    t = t[t.cousub != "00000"]
    assert len(t) == 169, len(t)
    zt = lambda s: (s - s.mean()) / s.std()
    Z = t[PARTS].apply(zt)
    w, share = pc1(Z.to_numpy())
    t["distress_town"] = zt(Z.to_numpy() @ w)
    # the paper's national scale: county means, SDs and weights
    c = pd.read_csv(county_csv, dtype={"fips": str})
    c["fips"] = c.fips.str.zfill(5)
    mu, sd = c[PARTS].mean(), c[PARTS].std()
    Zc = ((c[PARTS] - mu) / sd).to_numpy()
    wc, sharec = pc1(Zc)
    sc = (Zc @ wc).std(ddof=1)
    rebuilt = (Zc @ wc) / sc
    r_rebuilt = float(np.corrcoef(rebuilt, c.econ_distress)[0, 1])
    maxdiff = float(np.abs(rebuilt - c.econ_distress).max())
    t["distress_national"] = (((t[PARTS] - mu) / sd).to_numpy() @ wc) / sc
    t["distress_equal"] = zt(Z.mean(axis=1))
    weights = pd.DataFrame(dict(part=PARTS + ["first component's share of variance"], weight_towns=list(w.round(4)) + [round(share, 4)],
                                weight_us_counties=list(wc.round(4)) + [round(sharec, 4)]))
    # check: the same SF3 build for the eight counties against the companion study's county parts (poverty there is SAIPE 2000)
    k = d[d.sumlev == "050"].copy()
    k["fips"] = "09" + k.county
    k = k.merge(c[["fips"] + PARTS + ["econ_distress"]], on="fips", suffixes=("_sf3", "_1a"))
    chk = k[["fips", "name"] + [p + s for p in PARTS for s in ("_sf3", "_1a")] + ["econ_distress"]].round(4)
    info = dict(state_mhhi=state_mhhi, r_rebuilt_county_index=r_rebuilt, maxdiff_rebuilt=maxdiff, us_index_sd_raw=sc,
                sd_national_across_towns=float(t.distress_national.std()), mean_national_across_towns=float(t.distress_national.mean()))
    return t, weights, chk, info


# ---------------------------------------------------------------- populations
def populations(popdir):
    a = pd.read_csv(popdir / "sub-est2019_9.csv", dtype=str, encoding="latin-1")
    b = pd.read_csv(popdir / "sub-est2024_9.csv", dtype=str, encoding="latin-1")
    a, b = a[a.SUMLEV == "061"], b[b.SUMLEV == "061"]
    rows = []
    for y in range(2012, 2020):
        rows += [dict(cousub=r.COUSUB, year=y, pop=float(r[f"POPESTIMATE{y}"])) for _, r in a.iterrows()]
    for y in range(2020, 2025):
        rows += [dict(cousub=r.COUSUB, year=y, pop=float(r[f"POPESTIMATE{y}"])) for _, r in b.iterrows()]
    region = b.set_index("COUSUB").COUNTY.to_dict()
    names24 = b.set_index("COUSUB").NAME.to_dict()
    return pd.DataFrame(rows), region, names24


# ---------------------------------------------------------------- deaths
def deaths(path, towns):
    d = pd.read_csv(path, dtype=str)
    d["year"] = pd.to_datetime(d.Date, format="%m/%d/%Y", errors="coerce").dt.year
    flag = lambda c: d[c].fillna("").str.strip().str.upper().str.startswith("Y")
    d["fent"] = flag("Fentanyl") | flag("Fentanyl Analogue")
    # opioid-involved, to match Massachusetts' opioid-related deaths. 'Any Opioid' is blank in 2012-2014 and 2017, so any opioid
    # column marked, or 'Any Opioid', counts.
    d["opioid"] = pd.concat([flag(c) for c in OPIOID_COLS], axis=1).any(axis=1) | flag("Any Opioid")
    names = {n: k for k, n in towns.items()}
    st = d["Residence State"].fillna("").str.strip().str.upper()
    cty = d["Residence County"].fillna("").str.strip().str.upper()

    def assign(city, state, county):
        n = norm(city)
        if not n:
            return None, "no residence town"
        n = ALIAS.get(n, n)
        if n not in names:
            return None, "name not a Connecticut town"
        if state == "CT" or (state == "" and (county == "" or county in CT_COUNTIES)):
            return names[n], "assigned"
        return None, "resident of another state"

    res = [assign(c, s, k) for c, s, k in zip(d["Residence City"], st, cty)]
    d["cousub"], d["how"] = [r[0] for r in res], [r[1] for r in res]
    # residents of other states, so they are not counted as unassigned Connecticut residents
    d.loc[(st != "") & (st != "CT"), "how"] = "resident of another state"
    d.loc[(st != "") & (st != "CT"), "cousub"] = None
    # sensitivity: an unknown residence filled from the injury town when the injury was in Connecticut
    ist = d["Injury State"].fillna("").str.strip().str.upper()
    fill = [assign(c, "CT" if s in ("CT", "") else s, "")[0] for c, s in zip(d["Injury City"], ist)]
    d["cousub_fill"] = d.cousub
    m = d.how.isin(["no residence town"]) & pd.Series(fill, index=d.index).notna()
    d.loc[m, "cousub_fill"] = pd.Series(fill, index=d.index)[m]
    unmatched = d[d.how == "name not a Connecticut town"]
    unmatched = unmatched[(unmatched["Residence State"].fillna("").str.upper().isin(["CT", ""]))]
    return d, unmatched


# ---------------------------------------------------------------- models
def fit(df, y, x, fe, cluster):
    """Poisson, log population offset, fixed-effect dummies, SE clustered by town. FE cells with no deaths are dropped (they carry no
    information on a within-cell slope and make the FE diverge)."""
    tot = df.groupby(fe)[y].transform("sum")
    df = df[tot > 0]
    if len(fe) == 1:  # one set of dummies, no constant
        X = pd.get_dummies(df[fe].astype(str), drop_first=False, dtype=float)
    else:  # two crossed sets: drop a level of each and add a constant, so the design has full rank
        X = pd.get_dummies(df[fe].astype(str), drop_first=True, dtype=float)
        X.insert(0, "const", 1.0)
    X = pd.concat([df[x].astype(float), X], axis=1)
    m = sm.GLM(df[y].to_numpy(float), X.to_numpy(float), family=sm.families.Poisson(), offset=np.log(df["pop"].to_numpy(float)))
    r = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df[cluster])[0]}, maxiter=200)
    out = {}
    for i, v in enumerate(x):
        b, se = float(r.params[i]), float(r.bse[i])
        out[v] = dict(b=b, se=se, lo=b - 1.96 * se, hi=b + 1.96 * se, n_obs=len(df), n_towns=df[cluster].nunique(), deaths=int(df[y].sum()),
                      cov=r.cov_params()[: len(x), : len(x)])
    return out


def main(deaths_csv, sf3dir, matpath, popdir, county_csv, outdir, panel_out=None):
    out = pathlib.Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    t, weights, chk, info = build_index(pathlib.Path(sf3dir), matpath, county_csv)
    pops, region, names24 = populations(pathlib.Path(popdir))
    t["county2000"] = "09" + t.county
    t["region2022"] = t.cousub.map(region)
    t["town"] = t.name.str.replace(r" town$", "", regex=True).str.upper()
    assert t.region2022.notna().all(), "town codes differ between 2000 and 2024"
    assert set(pops.cousub) == set(t.cousub), "town codes differ between SF3 and estimates"
    weights.to_csv(out / "c_index_weights.csv", index=False)
    chk.to_csv(out / "c_county_check.csv", index=False)
    t[["cousub", "town", "county2000", "region2022", "pop2000"] + PARTS + ["distress_town", "distress_national", "distress_equal"]].round(5).to_csv(out / "c_town_distress.csv", index=False)

    d, unmatched = deaths(deaths_csv, dict(zip(t.cousub, t.town)))
    unm = unmatched["Residence City"].map(norm).value_counts()
    unm.rename_axis("name").reset_index(name="deaths").assign(deaths=lambda x: np.where(x.deaths >= 10, x.deaths.astype(str), "1-9")).to_csv(out / "c_unmatched_names.csv", index=False)
    ass = d.groupby(["year", "how"]).size().unstack(fill_value=0)
    ass.loc["2012-2024"] = ass.sum()
    ass.astype(object).where((ass >= 10) | (ass == 0), "1-9").to_csv(out / "c_assignment.csv")

    # statewide totals and fentanyl share, residents assigned to towns
    r = d[d.cousub.notna()]
    yt = r.groupby("year").agg(deaths=("fent", "size"), fentanyl=("fent", "sum"))
    yt["no_fentanyl"] = yt.deaths - yt.fentanyl
    yt["fentanyl_share"] = (yt.fentanyl / yt.deaths).round(4)
    allrows = d.groupby("year").agg(all_rows=("fent", "size"), all_rows_fentanyl=("fent", "sum"))
    yt = yt.join(allrows)
    yt["all_rows_fentanyl_share"] = (yt.all_rows_fentanyl / yt.all_rows).round(4)
    takeover = int(yt.index[yt.fentanyl_share >= 0.5].min())
    yt["post"] = (yt.index >= takeover).astype(int)
    assert (yt[["deaths", "fentanyl", "no_fentanyl"]] >= 10).all().all()
    yt.to_csv(out / "c_year_totals.csv")
    print("takeover year", takeover, "\n", yt)

    # panel: every town and year, zeros included
    def panel(col):
        c = d[d[col].notna()].groupby([col, "year"]).agg(all_drugs=("fent", "size"), fentanyl=("fent", "sum"), opioid=("opioid", "sum")).reset_index().rename(columns={col: "cousub"})
        p = pops.merge(c, on=["cousub", "year"], how="left").fillna({"all_drugs": 0, "fentanyl": 0, "opioid": 0})
        p["no_fentanyl"] = p.all_drugs - p.fentanyl
        p = p.merge(t[["cousub", "county2000", "region2022", "distress_town", "distress_national", "distress_equal"] + PARTS], on="cousub")
        p["post"] = (p.year >= takeover).astype(int)
        p["cy"] = p.county2000 + "_" + p.year.astype(str)
        p["ry"] = p.region2022 + "_" + p.year.astype(str)
        p["ys"] = p.year.astype(str)
        return p

    P = panel("cousub")
    PF = panel("cousub_fill")
    if panel_out:  # town-year counts for the fixest check (code/75b); kept in data/, never in out_ref/
        P.to_csv(panel_out, index=False)
    zt = lambda s: (s - s.mean()) / s.std()
    for p in (P, PF):
        for v in PARTS:
            p[v + "_z"] = p.cousub.map(dict(zip(t.cousub, zt(t[v]))))

    big5 = set(t.nlargest(5, "pop2000").cousub)
    print("five largest towns in 2000:", sorted(t.loc[t.cousub.isin(big5), "town"]))
    rows = []
    fes = {"county_x_year": ["cy"], "county_and_year": ["county2000", "ys"], "region_x_year": ["ry"], "year_only": ["ys"]}

    def add(spec, outcome, fe, idx, period, years, res, sample="residents"):
        for v, o in res.items():
            rows.append(dict(sample=sample, spec=spec, outcome=outcome, fe=fe, index=idx, period=period, years=years, term=v, b=round(o["b"], 4), se=round(o["se"], 4),
                             lo=round(o["lo"], 4), hi=round(o["hi"], 4), irr=round(np.exp(o["b"]), 4), irr_lo=round(np.exp(o["lo"]), 4), irr_hi=round(np.exp(o["hi"]), 4),
                             n_obs=o["n_obs"], n_towns=o["n_towns"], deaths=o["deaths"]))

    def period_set(p, outcome, fe, idx, years, sample="residents", spec="main"):
        q = p[(p.year >= years[0]) & (p.year <= years[1])].copy()
        ytxt = f"{years[0]}-{years[1]}"
        for period, sub in (("all", q), ("before", q[q.post == 0]), ("after", q[q.post == 1])):
            add(spec, outcome, fe, idx, period, ytxt, {"distress": fit(sub.assign(distress=sub[idx]), outcome, ["distress"], fes[fe], "cousub")["distress"]}, sample)
        q["distress"] = q[idx]
        q["distress_x_after"] = q[idx] * q.post
        res = fit(q, outcome, ["distress", "distress_x_after"], fes[fe], "cousub")
        add(spec, outcome, fe, idx, "change", ytxt, {"distress_x_after": res["distress_x_after"]}, sample)

    for outcome in ("all_drugs", "fentanyl", "no_fentanyl", "opioid"):
        for fe in fes:
            period_set(P, outcome, fe, "distress_town", (2012, 2024))
        period_set(P, outcome, "county_x_year", "distress_national", (2012, 2024), spec="national_scale")
        period_set(P, outcome, "county_x_year", "distress_equal", (2012, 2024), spec="equal_weights")
        period_set(P, outcome, "county_x_year", "distress_town", (2012, 2023), spec="to_2023")
        period_set(PF, outcome, "county_x_year", "distress_town", (2012, 2024), sample="residence_filled_from_injury_town", spec="filled")
        period_set(P[~P.cousub.isin(big5)], outcome, "county_x_year", "distress_town", (2012, 2024), sample="without_five_largest_cities", spec="no_big5")
        for v in PARTS:
            period_set(P, outcome, "county_x_year", v + "_z", (2012, 2024), spec="part_alone")
    M = pd.DataFrame(rows)
    M.to_csv(out / "c_models.csv", index=False)

    # gradient by year, county-by-year fixed effects, one model per outcome with distress x year
    by = []
    for outcome in ("all_drugs", "fentanyl", "no_fentanyl", "opioid"):
        for idx in ("distress_town", "distress_national"):
            q = P.copy()
            terms = []
            for y in range(2012, 2025):
                q[f"d{y}"] = q[idx] * (q.year == y)
                terms.append(f"d{y}")
            res = fit(q, outcome, terms, fes["county_x_year"], "cousub")
            for y, v in zip(range(2012, 2025), terms):
                o = res[v]
                by.append(dict(outcome=outcome, index=idx, year=y, b=round(o["b"], 4), se=round(o["se"], 4), lo=round(o["lo"], 4), hi=round(o["hi"], 4),
                               irr=round(np.exp(o["b"]), 4), deaths_year=int(P.loc[P.year == y, outcome].sum())))
    B = pd.DataFrame(by)
    assert (B.deaths_year >= 10).all()
    B.to_csv(out / "c_by_year.csv", index=False)

    # arithmetic: rates by town distress quintile, before and after; counts under 10 blanked
    P["quintile"] = P.cousub.map(dict(zip(t.cousub, pd.qcut(t.distress_town, 5, labels=[1, 2, 3, 4, 5]).astype(int))))
    P["period"] = np.where(P.post == 1, f"{takeover}-2024", f"2012-{takeover - 1}")
    g = P.groupby(["period", "quintile"]).agg(towns=("cousub", "nunique"), person_years=("pop", "sum"), all_drugs=("all_drugs", "sum"), fentanyl=("fentanyl", "sum"),
                                               no_fentanyl=("no_fentanyl", "sum")).reset_index()
    for c_ in ("all_drugs", "fentanyl", "no_fentanyl"):
        g[c_ + "_rate"] = (g[c_] / g.person_years * 1e5).round(2)
        small = g[c_] < 10
        g.loc[small, c_ + "_rate"] = np.nan
        g[c_] = g[c_].astype(object)
        g.loc[small, c_] = None
    g.to_csv(out / "c_quintile_rates.csv", index=False)

    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()})
    print(weights)
    print(chk.to_string())
    print(ass)
    main_rows = M[(M.spec == "main") & (M.fe == "county_x_year")]
    print(main_rows[["outcome", "period", "term", "b", "lo", "hi", "irr", "n_obs", "deaths"]].to_string())
    print(B[B["index"] == "distress_town"].to_string())
    print(g.to_string())
    print("unmatched CT-or-blank names (deaths):", int(unmatched.shape[0]))
    pd.Series({**info, "takeover_year": takeover, "unmatched_ct_or_blank_rows": int(unmatched.shape[0])}).to_csv(out / "c_info.csv", header=["value"])


if __name__ == "__main__":
    main(*sys.argv[1:8])
