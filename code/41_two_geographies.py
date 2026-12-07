"""Two geographies. Does the place where drugs are sold set the sign of the distress link between regions, while distress sorts places within them?

Europe: within each country, the drug-dependence death rate (Eurostat, 2011-2023) on regional distress, with and without the capital region, which holds each country's
largest drug market. The capital's own distress should predict the sign of the country's slope; without it, slopes should agree more.
US: fentanyl arrival (the companion study's half-year clock) against state distress, and state fentanyl deaths on both. England and Wales: heroin-era deaths (1993-2000) by region
against regional distress. Canada: the fentanyl share of drug samples against provincial distress.

  python code/41_two_geographies.py <eurostat_regional dir> <products v15 dir> <companion out folder> <ADH dta dir> <england_wales dir> <canada_scotland dir> <out csv>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

HERE = pathlib.Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eu = load("eu", "30_europe_distress.py")

# capital regions, first code present wins (NUTS versions differ by country and year)
CAPITAL = {"AT": ["AT13"], "BE": ["BE10"], "BG": ["BG41"], "CH": ["CH02"], "CZ": ["CZ01"], "DE": ["DE30"], "DK": ["DK01"], "EL": ["EL30"], "ES": ["ES30"],
           "FI": ["FI1B", "FI18"], "FR": ["FR10", "FR1"], "HR": ["HR05", "HR04"], "HU": ["HU11", "HU10"], "IE": ["IE06", "IE02"], "IT": ["ITI4", "ITE4"], "LT": ["LT01"],
           "NL": ["NL32"], "NO": ["NO08", "NO01"], "PL": ["PL91", "PL12"], "PT": ["PT1A", "PT17"], "RO": ["RO32"], "SE": ["SE11"], "SI": ["SI04"], "SK": ["SK01"],
           "UK": ["UKI3", "UKI4", "UKI5", "UKI6", "UKI7"]}
Y = "TOXICO|2011-2023"


def fit(t, x="distress"):
    X = np.column_stack([t[x].to_numpy(float), np.ones(len(t))])
    f = eu.ppml(t[Y].to_numpy(), X, (t["pop"] / t["pop"].mean()).to_numpy())
    return f.params[0], f.bse[0]


def dl(b, se):
    """DerSimonian-Laird mean, its SE, tau, and the share of new settings expected below zero."""
    mu, s, tau = eu.meta(np.asarray(b), np.asarray(se))
    return mu, s, tau, norm.cdf(-mu / np.sqrt(tau ** 2 + s ** 2))


def metareg(b, se, z):
    """Weighted least squares of country slopes on the capital's distress, with a method-of-moments between-country variance."""
    b, se, z = map(np.asarray, (b, se, z))
    X = np.column_stack([np.ones(len(b)), z])
    w = 1 / se ** 2
    beta = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * b))
    q = (w * (b - X @ beta) ** 2).sum()
    P = np.diag(w) - (w[:, None] * X) @ np.linalg.solve(X.T @ (w[:, None] * X), (w[:, None] * X).T)
    tau2 = max(0.0, (q - (len(b) - 2)) / np.trace(P))
    w2 = 1 / (se ** 2 + tau2)
    A = np.linalg.inv(X.T @ (w2[:, None] * X))
    beta = A @ X.T @ (w2 * b)
    return beta[1], np.sqrt(A[1, 1]), np.sqrt(tau2)


def europe(raw, prod, rows):
    core = eu.core_regions(raw, prod)[0]
    k = core.dropna(subset=[Y]).copy()
    k = k[(k.groupby("cc")[Y].transform("size") >= 3) & (k.groupby("cc")[Y].transform("sum") > 0)]
    k["hub"] = 0
    for cc, codes in CAPITAL.items():
        hit = [c for c in codes if c in k.index]
        if cc == "UK":
            hit = [c for c in k.index if c.startswith("UKI")]
        if hit:
            k.loc[(hit if cc == "UK" else hit[:1]), "hub"] = 1
    per = []
    for cc, t in k.groupby("cc"):
        if t.hub.sum() == 0:
            print("no capital found", cc, list(t.index))
            continue
        b, se = fit(t)
        rest = t[t.hub == 0]
        b0, se0 = fit(rest) if len(rest) >= 3 and rest[Y].sum() > 0 else (np.nan, np.nan)
        h = t[t.hub == 1]
        hub_rr = np.average(h[Y], weights=h["pop"]) / np.average(rest[Y], weights=rest["pop"]) if rest[Y].sum() > 0 else np.nan
        per.append(dict(cc=cc, regions=len(t), hub=",".join(h.index), hub_name=str(h.name.iloc[0])[:40], hub_distress=np.average(h.distress, weights=h["pop"]),
                        hub_rate_ratio=hub_rr, b=b, se=se, b_without_hub=b0, se_without_hub=se0))
    p = pd.DataFrame(per)
    print(p.round(3).to_string(index=False))
    ok = p.dropna(subset=["b_without_hub"])
    ok = ok[(ok.se > 0) & (ok.se_without_hub > 0) & (ok.se < 5) & (ok.se_without_hub < 5)]
    for lab, b, se in (("all regions", ok.b, ok.se), ("without the capital", ok.b_without_hub, ok.se_without_hub)):
        mu, s, tau, neg = dl(b, se)
        rows.append(dict(part="Europe", test=f"country slopes, {lab}", n=len(ok), est=mu, se=s, tau=tau, extra=f"positive {int((b > 0).sum())} of {len(b)}; new setting below zero {neg:.2f}"))
    g, gse, tau = metareg(ok.b, ok.se, ok.hub_distress)
    r = spearmanr(ok.b, ok.hub_distress)
    rows.append(dict(part="Europe", test="country slope on the capital's distress (SD within country)", n=len(ok), est=g, se=gse, tau=tau, extra=f"Spearman {r[0]:.2f}, p {r[1]:.3f}"))
    # market geography: are capitals high-rate places, net of distress?
    fe = pd.get_dummies(k.cc, dtype=float).to_numpy()
    w = (k["pop"] / k["pop"].mean()).to_numpy()
    G = pd.factorize(k.cc)[0]
    f0 = eu.ppml(k[Y].to_numpy(), np.column_stack([k.distress.to_numpy(float), fe]), w, G)
    f1 = eu.ppml(k[Y].to_numpy(), np.column_stack([k.distress.to_numpy(float), k.hub.to_numpy(float), fe]), w, G)
    rows.append(dict(part="Europe", test="pooled distress, country effects", n=len(k), est=f0.params[0], se=f0.bse[0], tau=np.nan, extra=f"p {f0.pvalues[0]:.3f}"))
    rows.append(dict(part="Europe", test="pooled distress, country effects and capital", n=len(k), est=f1.params[0], se=f1.bse[0], tau=np.nan, extra=f"p {f1.pvalues[0]:.3f}"))
    rows.append(dict(part="Europe", test="capital, rate ratio net of distress", n=len(k), est=f1.params[1], se=f1.bse[1], tau=np.nan, extra=f"rr {np.exp(f1.params[1]):.2f}, p {f1.pvalues[1]:.3f}"))
    return p


def wls_r2(y, x, w):
    X = np.column_stack([np.ones(len(y))] + list(x))
    b = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    e = y - X @ b
    m = np.average(y, weights=w)
    return 1 - (w * e ** 2).sum() / (w * (y - m) ** 2).sum()


def us_states(onea, dta, rows, out_dir):
    """Between states, does fentanyl's arrival or distress rank 2014-2020 fentanyl deaths? Arrival: the companion study's half-year clock."""
    fu = load("fu", "25_trade_followup.py")
    a = pd.read_csv(pathlib.Path(onea) / "county_analysis.csv", dtype={"fips": str}, usecols=["fips", "econ_distress"]).dropna()
    f = pd.DataFrame(dict(fips=a.fips.str.zfill(5).to_numpy(), x=a.econ_distress.to_numpy(float)))
    f["st"] = f.fips.str[:2].astype(int)
    clock = pd.read_csv(pathlib.Path(onea) / "halfyear/analogue_state_timing.csv").set_index("st_fips").arr_p1_persist
    y, py = fu.read_pooled(fu.POOLED / "mcd_t404_2014_2020_county.tsv", f.fips.to_numpy())
    f["py"] = py
    for b in (1, 9):
        f["y"] = y[b]
        s = f.groupby("st").apply(lambda t: pd.Series(dict(y=t.y.sum(), py=t.py.sum(), x=np.average(t.x, weights=t.py))))
        s["arrival"] = clock.reindex(s.index)
        s = s.dropna()
        s["za"] = -(s.arrival - s.arrival.mean()) / s.arrival.std()  # higher = earlier
        s["zx"] = (s.x - s.x.mean()) / s.x.std()
        w = (s.py / s.py.mean()).to_numpy()
        rate = (s.y / s.py).to_numpy()
        lr = np.log(rate * 1e5)
        for lab, xs in (("earlier arrival", ["za"]), ("distress", ["zx"]), ("both", ["za", "zx"])):
            fit_ = eu.ppml(rate / rate.mean(), np.column_stack([s[xs].to_numpy(float), np.ones(len(s))]), w)
            r2 = wls_r2(lr, [s[c].to_numpy(float) for c in xs], w)
            rows.append(dict(part="US states", test=f"fentanyl deaths 2014-2020 on {lab}, hidden at {b}", n=len(s), est=fit_.params[0], se=fit_.bse[0], tau=np.nan,
                             extra=("; ".join(f"{c} {fit_.params[i]:.3f} ({fit_.bse[i]:.3f})" for i, c in enumerate(xs)) + f"; R2 of log rate {r2:.2f}")))
        rho = spearmanr(s.arrival, s.x)
        rows.append(dict(part="US states", test=f"arrival year against state distress, hidden at {b}", n=len(s), est=rho[0], se=np.nan, tau=np.nan, extra=f"Spearman p {rho[1]:.3f}; positive means later in more distressed states"))
        s.assign(rate_per_100k=rate * 1e5, bound=b).to_csv(pathlib.Path(out_dir) / f"two_geographies_us_states_hidden{b}.csv")


def england_regions(ewraw, rows):
    """Did the heroin market of the 1990s settle in the more distressed regions?"""
    ew = load("ew", "27_england_wales.py")
    d = ew.prepare(ewraw)[0]
    early = [c for c in d.columns if isinstance(c, (int, np.integer)) and 1993 <= c <= 2000]
    late = [c for c in d.columns if isinstance(c, (int, np.integer)) and 2014 <= c <= 2020]
    g = d.groupby("region").apply(lambda t: pd.Series(dict(early=t[early].sum().sum() / (t["pop"].sum() * len(early)), late=t[late].sum().sum() / (t["pop"].sum() * len(late)), x=np.average(t.distress, weights=t["pop"]))))
    for lab, col in (("1993-2000", "early"), ("2014-2020", "late")):
        rho = spearmanr(g.x, g[col])
        rows.append(dict(part="England and Wales regions", test=f"regional distress against opiate deaths {lab}", n=len(g), est=rho[0], se=np.nan, tau=np.nan, extra=f"Spearman p {rho[1]:.3f}"))


def canada(rows, out_dir):
    c = pd.read_csv(out_dir / "canada_supply_spread_results.csv")
    rows.append(dict(part="Canada provinces", test="fentanyl share of drug samples against distress, 2019-2024", n=int(c.provinces.max()), est=c.rank_distress_share.mean(), se=np.nan, tau=np.nan,
                     extra=f"yearly Spearman {c.rank_distress_share.min():.2f} to {c.rank_distress_share.max():.2f}; share against deaths {c.rank_share_deaths.min():.2f} to {c.rank_share_deaths.max():.2f}"))


def main(euraw, prod, onea, dta, ewraw, casc, out):
    rows = []
    us_states(onea, dta, rows, pathlib.Path(out).parent)
    england_regions(pathlib.Path(ewraw), rows)
    canada(rows, pathlib.Path(out).parent)
    p = europe(pathlib.Path(euraw), pathlib.Path(prod), rows)
    p.round(4).to_csv(str(out).replace(".csv", "_europe_countries.csv"), index=False)
    r = pd.DataFrame(rows)
    r.round(4).to_csv(out, index=False)
    pd.set_option("display.width", 200, "display.max_colwidth", 80)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:8])
