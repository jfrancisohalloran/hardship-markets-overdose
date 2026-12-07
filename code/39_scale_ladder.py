"""Does the distress link depend on the size of the unit? And what would it be in a new country?

The same Poisson of deaths on population-weighted distress, per SD within the parent group, at every scale each setting allows: US counties, commuting zones, regions of about two million people, states and drug markets; England and Wales local authorities, police forces and regions; Scottish councils; European NUTS-2 and NUTS-1 regions; Canadian provinces; Australian states.
No controls beyond the parent group, because most settings have none to offer. Rates with population weights give the same estimates as counts with an offset; errors are clustered by parent group, or HC1 when there's no parent.
Then a random-effects mean across settings at each one's finest scale, with a prediction interval for a new setting.

  python code/39_scale_ladder.py <companion out folder> <ADH dta dir> <eurostat_regional dir> <products v15 dir> <canada_scotland dir> <england_wales dir> <out csv> <units csv>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import norm, spearmanr, t as tdist

HERE = pathlib.Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fu = load("fu", "25_trade_followup.py")
ew = load("ew", "27_england_wales.py")
eu = load("eu", "30_europe_distress.py")
ot = load("ot", "31_other_settings_distress.py")
ts, mdt = fu.ts, fu.mdt
SEED = 20261109
NUTS_SIZE = 2e6


def ppml(y, X, w, g=None):
    f = eu.ppml(y, X, w, g)
    return f.params, f.bse


def slope(setting, outcome, scale, unit, deaths, py, x, parent=None, years=1, ctl=None, label=None):
    """Rate on x, per SD of x within parent. deaths and py can be counts and person-years, or rates (per anything) with population as py. ctl: base-level controls, averaged by person-years; each unit's log population is added."""
    df = pd.DataFrame(dict(u=unit, d=deaths, py=py, x=x, parent=parent if parent is not None else "all"))
    names = []
    if ctl is not None:
        for k, v in ctl.items():
            df[k] = v
            names.append(k)
    df = df.groupby(["u", "parent"], as_index=False).apply(lambda k: pd.Series({"d": k.d.sum(), "py": k.py.sum(), "x": np.average(k.x, weights=k.py), **{n: np.average(k[n], weights=k.py) for n in names}})).reset_index(drop=True) if len(np.unique(unit)) < len(unit) else df
    df = df[df.groupby("parent").d.transform("sum") > 0]
    if parent is not None:
        df = df[df.groupby("parent").u.transform("size") >= 2]
    fe = pd.get_dummies(df.parent, dtype=float).to_numpy()
    rx = df.x - df.groupby("parent").x.transform("mean")
    sd = np.sqrt((rx ** 2).sum() / max(len(df) - fe.shape[1], 1))
    v = rx.to_numpy() / sd if parent is not None else ((df.x - df.x.mean()) / sd).to_numpy()
    rate = (df.d / df.py).to_numpy()
    y = rate / rate.mean()
    X = np.column_stack([v, fe])
    if names:
        lp = np.log(df.py.to_numpy())
        lp = (lp - lp.mean()) / lp.std()
        C = np.column_stack([df[n].to_numpy(float) for n in names] + [lp, lp ** 2])
        C = C[:, C.std(0) > 0]
        C = (C - C.mean(0)) / C.std(0)
        X = np.column_stack([X, C])
    G = df.parent.to_numpy() if parent is not None and df.parent.nunique() >= 15 else None
    b, se = ppml(y, X, df.py.to_numpy() / df.py.mean(), G)
    sp = spearmanr(df.x, rate)[0]
    return dict(setting=setting, outcome=outcome, scale=scale, controls=label or ("yes" if names else "none"), within=("yes" if parent is not None else "no"), units=len(df), parents=df.parent.nunique(), mean_pop=df.py.mean() / years, b=b[0], se=se[0], rr=np.exp(b[0]), spearman=sp)


def us(onea, dta, rows, units):
    m = ts.inputs(onea, dta)
    d = m["d"]
    a = pd.read_csv(pathlib.Path(onea) / "county_analysis.csv", dtype={"fips": str}, usecols=["fips", "cx", "cy"])
    a["fips"] = a.fips.str.zfill(5)
    xy = a.set_index("fips").reindex(d["fips"])[["cx", "cy"]].to_numpy(float)
    pop = d["pop2000"]
    f = pd.DataFrame(dict(fips=d["fips"], st=d["state"], market=d["city"], zone=m["cz"][m["inv"]], pop=pop, x=d["distress"]))
    # regions of about two million people inside each state, by weighted k-means on county centres
    g = np.random.default_rng(SEED)
    lab = np.empty(len(f), dtype=object)
    for s, i in f.groupby("st").indices.items():
        k = max(1, int(round(pop[i].sum() / NUTS_SIZE)))
        c = xy[i][g.choice(len(i), k, replace=False, p=pop[i] / pop[i].sum())]
        for _ in range(50):
            q = ((xy[i][:, None, :] - c[None, :, :]) ** 2).sum(2).argmin(1)
            c = np.array([np.average(xy[i][q == j], axis=0, weights=pop[i][q == j]) if (q == j).any() else c[j] for j in range(k)])
        lab[i] = [f"{s}_{j}" for j in q]
    f["region2m"] = lab
    REGION4 = {"09": 1, "23": 1, "25": 1, "33": 1, "44": 1, "50": 1, "34": 1, "36": 1, "42": 1, "17": 2, "18": 2, "26": 2, "39": 2, "55": 2, "19": 2, "20": 2, "27": 2, "29": 2, "31": 2, "38": 2, "46": 2, "10": 3, "11": 3, "12": 3, "13": 3, "24": 3, "37": 3, "45": 3, "51": 3, "54": 3, "01": 3, "21": 3, "28": 3, "47": 3, "05": 3, "22": 3, "40": 3, "48": 3}
    f["census_region"] = f.fips.str[:2].map(REGION4).fillna(4).astype(int)
    print("US units: counties", len(f), "zones", f.zone.nunique(), "regions of about 2m", f.region2m.nunique(), "states", f.st.nunique(), "markets", f.market.nunique(), "matched centres", int(np.isfinite(xy).all(axis=1).sum()))
    data = {"all overdoses, 2010-2020": "ucd_od_2010_2020_county.tsv", "fentanyl, 2014-2020": "mcd_t404_2014_2020_county.tsv"}
    zc = dict(age65=mdt.z(d["age65_pct"]), nhw=mdt.z(d["nhw_pct"]), rx=mdt.z(d["rx_log"]))
    for lab_, fn in data.items():
        y, py = fu.read_pooled(fu.POOLED / fn, d["fips"])
        yrs = 11 if "2010" in lab_ else 7
        for b in (1, 9):
            o = f"{lab_}, hidden at {b}"
            modal = f.groupby("zone").st.transform(lambda s: s.mode()[0]).to_numpy()
            for ctl_ in (None, zc):
                rows.append(slope("US", o, "county", f.fips.to_numpy(), y[b], py, f.x.to_numpy(), f.st.to_numpy(), yrs, ctl_))
                rows.append(slope("US", o, "commuting zone", f.zone.to_numpy(), y[b], py, f.x.to_numpy(), modal, yrs, ctl_))
                rows.append(slope("US", o, "region of about 2m", f.region2m.to_numpy(), y[b], py, f.x.to_numpy(), f.st.to_numpy(), yrs, ctl_))
                rows.append(slope("US", o, "state, within census region", f.st.to_numpy(), y[b], py, f.x.to_numpy(), f.census_region.to_numpy(), yrs, ctl_))
                rows.append(slope("US", o, "state", f.st.to_numpy(), y[b], py, f.x.to_numpy(), None, yrs, ctl_))
                rows.append(slope("US", o, "drug market", f.market.to_numpy(), y[b], py, f.x.to_numpy(), None, yrs, ctl_))
            # which control moves the county estimate?
            if lab_.startswith("all"):
                for nm, c_ in (("age only", dict(age65=zc["age65"])), ("race only", dict(nhw=zc["nhw"])), ("prescribing only", dict(rx=zc["rx"])), ("size only", dict(k=np.zeros(len(f)))), ("age and race", dict(age65=zc["age65"], nhw=zc["nhw"]))):
                    rows.append(slope("US", o, "county", f.fips.to_numpy(), y[b], py, f.x.to_numpy(), f.st.to_numpy(), yrs, c_, nm))
        ym = (y[1] + y[9]) / 2
        if lab_.startswith("all"):
            sdw = f.x - f.groupby("st").x.transform("mean")
            units.append(pd.DataFrame(dict(setting="US", parent=f.st, unit=f.fips, pop=py / 11, py=py, deaths=np.round(ym), lograte=np.log((ym + .5) / py), x=sdw / sdw.std())))


def england(raw, rows, units):
    d, _, _, _ = ew.prepare(raw)
    pop = d["pop"].to_numpy(float)
    ys = list(range(2014, 2021))
    y = d[ys].sum(axis=1).to_numpy(float)
    py = pop * len(ys)
    x = d.distress.to_numpy(float)
    o = "any opiate, 2014-2020"
    zc = dict(old=d.old.to_numpy(float), young=d.young.to_numpy(float), wbrit=d.wbrit.to_numpy(float))
    fr = d.groupby("force").region.transform(lambda s: s.mode()[0]).to_numpy()
    for c_ in (None, zc):
        rows.append(slope("England and Wales", o, "local authority", d.index.to_numpy(), y, py, x, d.region.to_numpy(), 7, c_))
        rows.append(slope("England and Wales", o, "local authority, within force", d.index.to_numpy(), y, py, x, d.force.to_numpy(), 7, c_))
        rows.append(slope("England and Wales", o, "police force", d.force.to_numpy(), y, py, x, fr, 7, c_))
        rows.append(slope("England and Wales", o, "police force, no parent", d.force.to_numpy(), y, py, x, None, 7, c_))
    rows.append(slope("England and Wales", o, "region", d.region.to_numpy(), y, py, x, None, 7))
    sdw = d.distress - d.groupby("region").distress.transform("mean")
    units.append(pd.DataFrame(dict(setting="England and Wales", parent=d.region.astype(str), unit=d.index, pop=pop, py=py, deaths=y, lograte=np.log((y + .5) / py), x=sdw / sdw.std())))


def scotland(raw, rows, units):
    ws = openpyxl.load_workbook(raw / "nrs_drug-related-deaths-data.xlsx", read_only=True, data_only=True)["Table_C4"]
    r = list(ws.iter_rows(values_only=True))
    h = next(i for i, x in enumerate(r) if x[0] == "Council area")
    c = pd.DataFrame([x[:6] for x in r[h + 1:] if x[0]], columns=["area", "period", "rate", "lo", "hi", "n"])
    c["area"] = c.area.str.strip()
    c["period"] = c.period.str.replace(" ", "")
    c["rate"] = pd.to_numeric(c.rate, errors="coerce")
    c["n"] = pd.to_numeric(c.n, errors="coerce")
    a = ot.aps(raw)
    names = pd.read_csv(raw / "aps_2005_07.csv").drop_duplicates("GEOGRAPHY_CODE").set_index("GEOGRAPHY_CODE").GEOGRAPHY_NAME
    s = a[a.index.str.startswith("S12")].copy()
    s["area"] = names.reindex(s.index).str.replace(" & ", " and ").str.strip()
    s = s.set_index("area").dropna()
    s.index = [{"Edinburgh, City of": "City of Edinburgh", "Eilean Siar": "Na h-Eileanan Siar", "Na h-Eileanan an Iar": "Na h-Eileanan Siar", "Glasgow": "Glasgow City", "Dundee": "Dundee City", "Aberdeen": "Aberdeen City"}.get(i, i) for i in s.index]
    x = ot.pc1(s[["notemp", "unemp", "noqual", "nohigh", "sick"]])[0]
    k = c[c.period == "2015-2019"].set_index("area").reindex(x.index).dropna(subset=["rate", "n"])
    p = (k.n / k.rate) * 1e5 / 5  # implied by the age-standardized rate, so only roughly a population
    rows.append(slope("Scotland", "drug use, 2015-2019", "council", k.index.to_numpy(), k.rate.to_numpy() * p.to_numpy(), p.to_numpy(), x.reindex(k.index).to_numpy()))
    units.append(pd.DataFrame(dict(setting="Scotland", parent="Scotland", unit=k.index, pop=p.to_numpy(), py=p.to_numpy() * 5, deaths=k.n.to_numpy(), lograte=np.log(k.rate.to_numpy() / 1e5), x=(x.reindex(k.index) / x.reindex(k.index).std()).to_numpy())))


def europe(raw, prod, rows, units):
    d = eu.core_regions(raw, prod)[0]
    d["n1"] = d.index.str[:3]
    d["x"] = d.score
    k = d.dropna(subset=["TOXICO|2011-2023"])
    k = k[k.groupby("cc")["TOXICO|2011-2023"].transform("sum") > 0]
    o = "drug dependence, 2011-2023"
    rate = lambda t: (t["TOXICO|2011-2023"] * t["pop"]).to_numpy()
    rows.append(slope("Europe, all countries", o, "NUTS-2", k.index.to_numpy(), rate(k), k["pop"].to_numpy(), k.x.to_numpy(), k.cc.to_numpy()))
    rows.append(slope("Europe, all countries", o, "NUTS-1", k.n1.to_numpy(), rate(k), k["pop"].to_numpy(), k.x.to_numpy(), k.cc.to_numpy()))
    for cc, t in k.groupby("cc"):
        if len(t) >= 5:
            rows.append(slope(f"Europe: {cc}", o, "NUTS-2", t.index.to_numpy(), rate(t), t["pop"].to_numpy(), t.x.to_numpy()))
            if t.n1.nunique() >= 3 and t.n1.nunique() < len(t):
                rows.append(slope(f"Europe: {cc}", o, "NUTS-1", t.n1.to_numpy(), rate(t), t["pop"].to_numpy(), t.x.to_numpy()))
    z_ = k[k.cc != "UK"]
    sdw = z_.groupby("cc").x.transform(eu.z)
    deaths = (z_["TOXICO|2011-2023"] * z_["pop"] * z_.years_toxico / 1e5).round()
    units.append(pd.DataFrame(dict(setting="Europe: " + z_.cc, parent=z_.n1, unit=z_.index, pop=z_["pop"], py=z_["pop"] * z_.years_toxico, deaths=deaths, lograte=np.log((z_["TOXICO|2011-2023"] + .05) / 1e5), x=sdw)))


def canada(raw, rows, units):
    h = pd.read_csv(raw / "ca_harms.csv", low_memory=False, encoding="latin-1")
    h = h[(h.Substance == "Opioids") & (h.Source == "Deaths") & (h.Specific_Measure == "Overall numbers") & (h.Time_Period == "By year")].copy()
    h["Value"] = pd.to_numeric(h.Value, errors="coerce")
    h["year"] = pd.to_numeric(h.Year_Quarter, errors="coerce")
    h = h[h.year.between(2016, 2024)]
    x = ot.oecd(raw, "CA")
    x.index = x.index.str.split(": ").str[1].str.strip()
    x = x.rename(index={"Québec": "Quebec"})
    prov = ["British Columbia", "Alberta", "Saskatchewan", "Manitoba", "Ontario", "Quebec", "New Brunswick", "Nova Scotia", "Prince Edward Island", "Newfoundland and Labrador"]
    v = ot.pc1(x.reindex(prov).dropna())[0]
    n = h[h.Unit == "Number"].groupby("Region").Value.sum().reindex(prov)
    r = h[h.Unit == "Crude rate"].groupby("Region").Value.mean().reindex(prov)
    py = (n / r).to_numpy() * 1e5  # person-years implied by the counts and mean crude rate
    rows.append(slope("Canada", "apparent opioid toxicity, 2016-2024", "province", np.array(prov), n.to_numpy(), py, v.reindex(prov).to_numpy(), None, 9))
    units.append(pd.DataFrame(dict(setting="Canada", parent="Canada", unit=prov, pop=py / 9, py=py, deaths=n.to_numpy(), lograte=np.log(r.to_numpy() / 1e5), x=v.reindex(prov).to_numpy())))


def australia(raw, prod, rows):
    d = pd.read_csv(prod / "au_deaths_state_year.csv")
    d = d[(d.preliminary == 0) & (d.series == "all_drugs") & d.year.between(2011, 2021)]
    x = ot.oecd(raw, "AU")
    x.index = x.index.str.split(": ").str[1]
    name = {"New South Wales": "NSW", "Victoria": "VIC", "Queensland": "QLD", "South Australia": "SA", "Western Australia": "WA"}
    x = x.rename(index=name).reindex(list(name.values()))[["unemp", "notemp"]]
    v = ot.pc1(x)[0]
    r = d.groupby("unit").rate_per_100k.mean().reindex(x.index)
    w = np.ones(len(r))
    rows.append(slope("Australia", "all drugs, 2011-2021, five states, unweighted", "state", r.index.to_numpy(), r.to_numpy(), w, v.to_numpy()))


def meta(g):
    b, se = g.b.to_numpy(), g.se.to_numpy()
    w = 1 / se ** 2
    bf = (w * b).sum() / w.sum()
    q = (w * (b - bf) ** 2).sum()
    k = len(b)
    tau2 = max(0, (q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (se ** 2 + tau2)
    mu = (ws * b).sum() / ws.sum()
    s = np.sqrt(1 / ws.sum())
    pi = tdist.ppf(.975, k - 2) * np.sqrt(tau2 + s ** 2)
    return dict(settings=k, positive=int((b > 0).sum()), mean=mu, se=s, rr=np.exp(mu), tau=np.sqrt(tau2), pi_lo=np.exp(mu - pi), pi_hi=np.exp(mu + pi), share_new_setting_negative=norm.cdf(-mu / np.sqrt(tau2)) if tau2 > 0 else 0.0, i2=max(0, (q - (k - 1)) / q) if q > 0 else 0)


def main(onea, dta, euraw, prod, casc, ewraw, out, ucsv):
    euraw, prod, casc, ewraw = map(pathlib.Path, (euraw, prod, casc, ewraw))
    rows, units = [], []
    us(onea, dta, rows, units)
    england(ewraw, rows, units)
    scotland(casc, rows, units)
    europe(euraw, prod, rows, units)
    canada(casc, rows, units)
    australia(casc, prod, rows)
    r = pd.DataFrame(rows)
    r.round(4).to_csv(out, index=False)
    pd.concat(units).to_csv(ucsv, index=False)
    pd.set_option("display.width", 190, "display.max_rows", 200, "display.max_colwidth", 50)
    print(r.assign(mean_pop=(r.mean_pop).round(0)).round(3).to_string(index=False))
    finest = r[(r.setting.str.startswith("Europe: ") & (r.scale == "NUTS-2") & ~r.setting.eq("Europe: UK")) | ((r.setting == "US") & (r.scale == "county") & (r.controls == "none") & r.outcome.str.contains("all overdoses") & r.outcome.str.contains("hidden at 9")) | ((r.setting == "England and Wales") & (r.scale == "local authority") & (r.controls == "none")) | (r.setting == "Scotland") | (r.setting == "Canada")].copy()
    print(finest[["setting", "scale", "units", "rr", "se"]].round(3).to_string(index=False))
    me = {"all settings": finest, "without Canada": finest[finest.setting != "Canada"], "Europe only": finest[finest.setting.str.startswith("Europe")]}
    # the same list with US and England and Wales adjusted
    adj = r[((r.setting == "US") & (r.scale == "county") & (r.controls == "yes") & r.outcome.str.contains("all overdoses") & r.outcome.str.contains("hidden at 9")) | ((r.setting == "England and Wales") & (r.scale == "local authority") & (r.controls == "yes"))]
    me["all settings, US and England and Wales adjusted"] = pd.concat([finest[~finest.setting.isin(["US", "England and Wales"])], adj])
    M = pd.DataFrame([{"set": k, **meta(v)} for k, v in me.items()]).round(3)
    M.to_csv(str(out).replace(".csv", "_meta.csv"), index=False)
    print(M.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:9])
