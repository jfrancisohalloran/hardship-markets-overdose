"""Does regional distress predict drug deaths within European countries?

Deaths: Eurostat hlth_cd_asdr2 by NUTS-2 region, 2011-2023: drug dependence (TOXICO) and accidental poisoning (X40-X49, which also has non-drug poisons, and misses suicides), and their sum. Definitions differ between countries,
so everything is within country. NUTS-2 tables leave out years with no deaths, so a year a region's country reports, inside the years that region's code exists, counts as zero when the region has no row.
Distress: Eurostat, mean of 2010-2013: not employed, unemployed, low education and no tertiary education, first component, standardized within country. Population: 2011, or the earliest of 2014-2016 for codes that don't exist in 2011. Italy also has DCSA's overdose counts by region.
Poisson on the mean rate with population weights, country effects and errors clustered by country, plus a leave-one-country-out jackknife and a wild score test; each country alone with HC1 errors; and a random-effects mean of the countries.

  python code/30_europe_distress.py <eurostat_regional dir> <products v15 dir> <out csv>
"""
import json
import pathlib
import sys
from collections import namedtuple

import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist

Fit = namedtuple("Fit", "params bse pvalues")
SEED = 20261110
PERIODS = {"2011-2023": (2011, 2023), "2011-2015": (2011, 2015), "2016-2019": (2016, 2019), "2020-2023": (2020, 2023)}


def read(path):
    """Eurostat JSON to a geo by time table, keeping NUTS-2 codes. Every dimension but geo and time has one level."""
    d = json.load(open(path))
    g, t = d["dimension"]["geo"]["category"]["index"], d["dimension"]["time"]["category"]["index"]
    gs, ts = {v: k for k, v in g.items()}, {v: k for k, v in t.items()}
    sz = d["size"]
    rows = []
    for k, v in d["value"].items():
        i = int(k) // sz[-1]
        rows.append((gs[i % sz[-2]], int(ts[int(k) % sz[-1]]), float(v)))
    x = pd.DataFrame(rows, columns=["geo", "year", "v"])
    return x[x.geo.str.len() == 4]


def z(v):
    return (v - v.mean()) / v.std()


def ppml(y, X, w, groups=None):
    """Poisson pseudo-likelihood for a rate y with weights w. Sandwich errors: clustered with G/(G-1), or HC1."""
    eta = np.log(y + max(y[y > 0].mean() * 1e-3, 1e-9))
    b = np.zeros(X.shape[1])
    for _ in range(200):
        mu = np.exp(eta)
        W = w * mu
        wz = eta + (y - mu) / mu
        new = np.linalg.lstsq(X * np.sqrt(W)[:, None], wz * np.sqrt(W), rcond=None)[0]
        eta = np.clip(X @ new, -40, 40)
        done = np.abs(new - b).max() < 1e-10
        b = new
        if done:
            break
    mu = np.exp(X @ b)
    A = np.linalg.pinv((X * (w * mu)[:, None]).T @ X)
    s = X * (w * (y - mu))[:, None]
    n, k = X.shape
    if groups is None:
        meat = s.T @ s * n / max(n - np.linalg.matrix_rank(X), 1)
    else:
        lab = np.unique(groups, return_inverse=True)[1]
        G = lab.max() + 1
        sg = np.zeros((G, k))
        np.add.at(sg, lab, s)
        meat = sg.T @ sg * G / max(G - 1, 1)
    se = np.sqrt(np.maximum(np.diag(A @ meat @ A), 0))
    return Fit(b, se, 2 * norm.sf(np.abs(b / np.where(se > 0, se, np.nan))))


def meta(b, se):
    """DerSimonian-Laird: mean, its SE, between-setting SD."""
    w = 1 / se ** 2
    bf = (w * b).sum() / w.sum()
    q = (w * (b - bf) ** 2).sum()
    tau = max(0, (q - (len(b) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (se ** 2 + tau)
    return (ws * b).sum() / ws.sum(), np.sqrt(1 / ws.sum()), np.sqrt(tau)


def core_regions(raw, prod):
    """One row per region: distress, within-country z of its score; population; mean rates by cause and period, with absent years as zero."""
    raw, prod = pathlib.Path(raw), pathlib.Path(prod)
    M = {k: read(raw / f"{k}.json").groupby("geo").v.mean() for k in ("unemp", "emp", "edu_low", "edu_high", "ltu", "neet", "gdp", "arop")}
    p11 = read(raw / "pop.json").set_index("geo").v
    later = read(raw / "pop_2014_2016.json").sort_values("year").groupby("geo").v.first()
    pop = p11.combine_first(later)
    d = pd.DataFrame(M).join(pop.rename("pop"))
    print("regions using a 2014-2016 population", int((~d.index.isin(p11.index) & d["pop"].notna()).sum()))
    D = pd.read_csv(prod / "eurostat_drug_deaths_nuts2.csv")
    names = D[D.geo.str.len() == 4].drop_duplicates("geo").set_index("geo").name
    r4 = D[D.geo.str.len() == 4].copy()
    r4["cc"] = r4.geo.str[:2]
    life = r4.groupby("geo").year.agg(["min", "max"])
    nat = D[D.geo.str.len() == 2]
    reporting = {}
    for c in ("TOXICO", "X40-X49"):
        s = pd.concat([nat[nat.cause == c][["geo", "year"]].rename(columns={"geo": "cc"}), r4[r4.cause == c][["cc", "year"]]])
        reporting[c] = s.groupby("cc").year.apply(set).to_dict()
    rate = {(c, g, y): v for c, g, y, v in zip(r4.cause, r4.geo, r4.year, r4.rate_per_100k)}
    d = d[~d.index.str.endswith("X") & ~d.index.str.endswith("Z")]
    d["cc"] = d.index.str[:2]
    d["name"] = names.reindex(d.index)

    def mean_rate(g, causes, a, b):
        if g not in life.index:
            return np.nan
        ys = set(range(max(a, life.loc[g, "min"]), min(b, life.loc[g, "max"]) + 1))
        for c in causes:
            ys &= reporting[c].get(g[:2], set())
        if not ys:
            return np.nan
        return sum(rate.get((c, g, y), 0.0) for c in causes for y in ys) / len(ys)

    for p, (a, b) in PERIODS.items():
        for lab, causes in (("TOXICO", ["TOXICO"]), ("X40-X49", ["X40-X49"]), ("broad", ["TOXICO", "X40-X49"])):
            d[f"{lab}|{p}"] = [mean_rate(g, causes, a, b) for g in d.index]
    n_years = {g: len(set(range(max(2011, life.loc[g, "min"]), min(2023, life.loc[g, "max"]) + 1)) & reporting["TOXICO"].get(g[:2], set())) if g in life.index else 0 for g in d.index}
    d["years_toxico"] = pd.Series(n_years)
    core = d.dropna(subset=["unemp", "emp", "edu_low", "edu_high", "pop"]).copy()
    core = core[~core.cc.isin(["TR", "EU"])]
    core = core[core.groupby("cc").unemp.transform("size") >= 3]
    S = pd.DataFrame({"notemp": 100 - core.emp, "unemp": core.unemp, "low": core.edu_low, "nohigh": 100 - core.edu_high})
    Sw = S.groupby(core.cc).transform(lambda s: (s - s.mean()) / s.std())
    u, s, vt = np.linalg.svd(Sw.to_numpy(), full_matrices=False)
    sg = np.sign(vt[0].sum())
    core["score"] = u[:, 0] * s[0] * sg
    core["distress"] = core.groupby("cc").score.transform(z)
    print("regions with distress", len(core), "countries", core.cc.nunique(), core.groupby("cc").size().to_dict())
    print("loadings", dict(zip(S.columns, np.round(vt[0] * sg, 2))), "variance", round(float(s[0] ** 2 / (s ** 2).sum()), 2))
    return core, names


def pooled_data(sample, y, x):
    k = sample.dropna(subset=[y, x]).copy()
    k = k[(k.groupby("cc")[y].transform("size") >= 3) & (k.groupby("cc")[y].transform("sum") > 0)]
    return k


def pooled_fit(k, y, x):
    fe = pd.get_dummies(k.cc, dtype=float).to_numpy()
    return ppml(k[y].to_numpy(), np.column_stack([k[x].to_numpy(float), fe]), (k["pop"] / k["pop"].mean()).to_numpy(), pd.factorize(k.cc)[0])


def inference(k, y, x, reps=19999):
    """Leave-one-country-out jackknife, and a wild score test with the null imposed, signs flipped by country."""
    cs = sorted(k.cc.unique())
    G = len(cs)
    bs = np.array([pooled_fit(k[k.cc != c], y, x).params[0] for c in cs])
    se = np.sqrt((G - 1) / G * ((bs - bs.mean()) ** 2).sum())
    b = pooled_fit(k, y, x).params[0]
    pj = 2 * tdist.sf(abs(b / se), G - 1)
    fe = pd.get_dummies(k.cc, dtype=float).to_numpy()
    yy, w, xx = k[y].to_numpy(), (k["pop"] / k["pop"].mean()).to_numpy(), k[x].to_numpy(float)
    b0 = ppml(yy, fe, w).params
    mu = np.exp(fe @ b0)
    A = (fe * (w * mu)[:, None]).T @ fe
    xt = xx - fe @ np.linalg.solve(A, (fe * (w * mu)[:, None]).T @ xx)
    lab = pd.factorize(k.cc)[0]
    sc = np.bincount(lab, xt * w * (yy - mu), G)
    t = sc.sum() / np.sqrt((sc ** 2).sum())
    e = np.random.default_rng(SEED).choice([-1.0, 1.0], (reps, G))
    pw = float((np.abs((e * sc).sum(1)) / np.sqrt((sc ** 2).sum()) >= abs(t)).mean())
    return se, pj, pw, bs.min(), bs.max()


def italy_dcsa(core, prod):
    """DCSA's regional overdose counts, with Trentino-Alto Adige's two provinces joined, since DCSA has one row for them in most years."""
    it = pd.read_csv(pathlib.Path(prod) / "it_deaths_region_year.csv")
    norm_ = lambda t: "".join(ch for ch in str(t).split("/")[0].split(" (")[0].lower() if ch.isalpha())
    k = core[core.cc == "IT"].copy()
    nm = {norm_(v): g for g, v in k.name.dropna().items()}
    alias = {norm_("Emilia Romagna"): norm_("Emilia-Romagna"), norm_("Trentino Alto Adige"): "TAA", norm_("Bolzano"): "TAA", norm_("Trento"): "TAA", norm_("Provincia Autonoma di Bolzano"): "TAA", norm_("Provincia Autonoma di Trento"): "TAA"}
    nm["TAA"] = "TAA"
    it["key"] = it.region.map(lambda r: alias.get(norm_(r), norm_(r)))
    it["geo"] = it.key.map(nm)
    print("Italy DCSA unmatched", sorted(set(it.key[it.geo.isna()])))
    q = it[it.year.between(2011, 2021)].groupby("geo").overdose_deaths_all_drugs.sum()
    k["unit"] = np.where(k.index.isin(["ITH1", "ITH2"]), "TAA", k.index)
    g = k.groupby("unit").apply(lambda t: pd.Series(dict(pop=t["pop"].sum(), x=np.average(t.score, weights=t["pop"]))))
    g = g.join(q.rename("y"), how="inner")
    x = z(g.x).to_numpy()
    f = ppml((g.y / (g["pop"] * 11)).to_numpy() * 1e5, np.column_stack([x, np.ones(len(g))]), (g["pop"] / g["pop"].mean()).to_numpy())
    print("Italy DCSA overdoses 2011-2021, units", len(g), "per SD rr", round(float(np.exp(f.params[0])), 3), "b", round(float(f.params[0]), 3), "se", round(float(f.bse[0]), 3))
    return dict(setting="Italy, DCSA overdoses 2011-2021", units=len(g), b=f.params[0], se=f.bse[0], rr=np.exp(f.params[0]))


def main(raw, prod, out):
    core, names = core_regions(raw, prod)
    rows = []

    def pooled(sample, y, x, lab, per, infer=False):
        k = pooled_data(sample, y, x)
        f = pooled_fit(k, y, x)
        r = dict(sample=lab, outcome=y.split("|")[0], period=per, measure=x, b=f.params[0], se=f.bse[0], p=f.pvalues[0], rr=np.exp(f.params[0]), regions=len(k), countries=k.cc.nunique())
        if infer:
            sj, pj, pw, lo, hi = inference(k, y, x)
            r.update(se_jackknife=sj, p_jackknife=pj, p_wild=pw, b_leave_one_low=lo, b_leave_one_high=hi)
        rows.append(r)

    no_big = core[~core.index.isin(core.groupby("cc")["pop"].idxmax())]
    for y in ("TOXICO", "X40-X49", "broad"):
        for per in PERIODS:
            pooled(core, f"{y}|{per}", "distress", "all", per, infer=per == "2011-2023")
        pooled(core[core.cc != "UK"], f"{y}|2011-2023", "distress", "without UK", "2011-2023")
        pooled(no_big, f"{y}|2011-2023", "distress", "without each country's largest region", "2011-2023")
        pooled(core[~core.cc.isin(["DE", "UK", "FR"])], f"{y}|2011-2023", "distress", "without Germany, UK and France", "2011-2023")
        for c in ("unemp", "ltu", "neet", "edu_low", "gdp", "arop"):
            k = core.copy()
            k[c] = k[c] - k.groupby("cc")[c].transform("mean")
            k[c] = k[c] / k[c].std()
            pooled(k, f"{y}|2011-2023", c, "one measure, per pooled SD", "2011-2023")
    each = []
    for y in ("TOXICO", "X40-X49", "broad"):
        col = f"{y}|2011-2023"
        for cc, k in core.dropna(subset=[col]).groupby("cc"):
            if len(k) < 5 or k[col].sum() <= 0:
                continue
            xz = z(k.score).to_numpy()
            w = (k["pop"] / k["pop"].mean()).to_numpy()
            f = ppml(k[col].to_numpy(), np.column_stack([xz, np.ones(len(k))]), w)
            drop = k[k["pop"] < k["pop"].max()]
            fd = ppml(drop[col].to_numpy(), np.column_stack([z(drop.score).to_numpy(), np.ones(len(drop))]), (drop["pop"] / drop["pop"].mean()).to_numpy())
            each.append(dict(outcome=y, cc=cc, regions=len(k), b=f.params[0], se=f.bse[0], rr=np.exp(f.params[0]), b_no_largest=fd.params[0], rr_no_largest=np.exp(fd.params[0]), largest=names.get(k["pop"].idxmax(), k["pop"].idxmax())))
    E = pd.DataFrame(each)
    extra = italy_dcsa(core, prod)
    r = pd.DataFrame(rows).round(4)
    r.to_csv(out, index=False)
    E.round(4).to_csv(str(out).replace(".csv", "_by_country.csv"), index=False)
    pd.set_option("display.width", 230, "display.max_rows", 200, "display.max_colwidth", 40, "display.max_columns", 30)
    print(r.to_string(index=False))
    for y, g in E.groupby("outcome"):
        b, se, tau = meta(g.b.to_numpy(), g.se.to_numpy())
        print(y, "countries", len(g), "positive", int((g.b > 0).sum()), "RE mean", round(b, 3), "se", round(se, 3), "rr", round(float(np.exp(b)), 3), "tau", round(tau, 3))
    print(E[E.outcome == "TOXICO"].round(3).to_string(index=False))
    print(E[E.outcome == "broad"][["cc", "regions", "rr", "se"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
