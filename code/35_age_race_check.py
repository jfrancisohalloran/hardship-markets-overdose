"""Is the distress link about who lives in these places? Adds county age and race to the national pooled deaths and to the six states' suppression-free fentanyl counts.

Census Vintage 2019, July 2010: shares non-Hispanic Black, Hispanic, ages 25-54 and 65+, on top of each model's controls. Also writes those shares for code/35_age_race_panel.R.

  python code/35_age_race_check.py <companion out folder> <ADH dta dir> <companion data folder> <census_asrh dir> <companion unsuppressed folder> <frame.csv> <demography csv> <out csv>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

spec = importlib.util.spec_from_file_location("fu", pathlib.Path(__file__).resolve().parent / "25_trade_followup.py")
fu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fu)
mdt, ts = fu.mdt, fu.ts
RENAMED = {"46113": "46102", "02270": "02158", "51515": "51019"}
STATES = ["TN", "VA", "WI", "KY", "MN", "MD"]


def demography(path):
    c = pd.read_csv(path, encoding="latin-1", dtype={"STATE": str, "COUNTY": str}, usecols=["STATE", "COUNTY", "YEAR", "AGEGRP", "TOT_POP", "NHBA_MALE", "NHBA_FEMALE", "H_MALE", "H_FEMALE", "NHWA_MALE", "NHWA_FEMALE"])
    c = c[c.YEAR == 3]
    c["fips"] = c.STATE.str.zfill(2) + c.COUNTY.str.zfill(3)
    t = c[c.AGEGRP == 0].set_index("fips")
    d = pd.DataFrame({"black": (t.NHBA_MALE + t.NHBA_FEMALE) / t.TOT_POP, "hisp": (t.H_MALE + t.H_FEMALE) / t.TOT_POP, "white": (t.NHWA_MALE + t.NHWA_FEMALE) / t.TOT_POP})
    d["a2554"] = c[c.AGEGRP.between(6, 11)].groupby("fips").TOT_POP.sum() / t.TOT_POP
    d["a65"] = c[c.AGEGRP.between(14, 18)].groupby("fips").TOT_POP.sum() / t.TOT_POP
    return d


def poisson(y, off, X, groups):
    return sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit(cov_type="cluster", cov_kwds=dict(groups=groups))


def main(onea, dta, data, census, unsup, frame, demo, out):
    D = demography(pathlib.Path(census) / "cc-est2019-alldata.csv")
    m = ts.inputs(onea, dta)
    d = m["d"]
    fips = pd.Series(d["fips"]).map(lambda f: RENAMED.get(f, f))
    G = D.reindex(fips)
    print("national counties", len(fips), "unmatched", list(fips[G.black.isna().to_numpy()])[:10])
    G = G.fillna(G.mean())
    dz = {k: mdt.z(G[k].to_numpy(float)) for k in G.columns}
    pd.DataFrame({"fips": d["fips"], **{k: dz[k] for k in dz}}).to_csv(demo, index=False)
    print("correlation with distress", {k: round(float(np.corrcoef(d["distress"], dz[k])[0, 1]), 2) for k in dz})
    y21, py21 = mdt.read_deaths(data, d["fips"], (("wonder_sr_od_2018_2024.tsv", (2021,)),))
    pool, ppy = fu.read_pooled(fu.POOLED / "ucd_od_2010_2020_county.tsv", d["fips"])
    fp, fpy = fu.read_pooled(fu.POOLED / "mcd_t404_2010_2020_county.tsv", d["fips"])
    f21, pf21 = mdt.read_deaths(data, d["fips"], (("wonder_sr_synth_2018_2024.tsv", (2021,)),))
    ctl = mdt.controls(d)
    st = np.eye(d["state_i"].max() + 1)[d["state_i"]][:, 1:]
    rows = []
    specs = {"model's controls": [], "+ Black, Hispanic": ["black", "hisp"], "+ ages 25-54": ["a2554"], "+ all": ["black", "hisp", "a2554"], "+ all, with 65+": ["black", "hisp", "a2554", "a65"]}
    bare = ctl[:, 2:]  # the model's controls without its non-Hispanic white and 65+ shares
    for out_name, (n, p) in {"all overdoses": (lambda b: pool[b] + y21[b], ppy + py21), "fentanyl": (lambda b: fp[b] + f21[b], fpy + pf21)}.items():
        for b in (1, 9):
            for lab, xs in specs.items():
                X = np.column_stack([d["distress"], np.ones(len(fips)), ctl, st] + [dz[k] for k in xs])
                if lab == "model's controls":
                    fb = poisson(n(b), np.log(p), np.column_stack([d["distress"], np.ones(len(fips)), bare, st]), d["state_i"])
                    rows.append(dict(data="national, state effects", outcome=out_name, bound=b, spec="no age or race at all", distress=fb.params[0], se=fb.bse[0], p=fb.pvalues[0]))
                f = poisson(n(b), np.log(p), X, d["state_i"])
                r = dict(data="national, state effects", outcome=out_name, bound=b, spec=lab, distress=f.params[0], se=f.bse[0], p=f.pvalues[0])
                for i, k in enumerate(xs):
                    r[k] = f.params[-len(xs) + i]
                rows.append(r)
    a = pd.read_csv(f"{unsup}/annual.csv", dtype={"place": str})
    a = a[a.source.isin(STATES) & a.year.between(2021, 2023)]
    y = a.groupby(["source", "place"])[["lo", "hi"]].sum().reset_index()
    y["fips"] = y.place.str.zfill(5)
    fr = pd.read_csv(frame, dtype={"fips": str})
    fr["fips"] = fr.fips.str.zfill(5)  # the companion study's frame drops leading zeros
    f0 = fr[(fr.year == 2020) & (fr.outcome == "all_overdose")].drop_duplicates("fips")
    k = y.merge(f0, on="fips").merge(D.reset_index().rename(columns={"index": "fips"}), on="fips", how="left")
    T = ["econ_distress", "interstate", "mail_near", "rx_log", "urban", "density", "black", "hisp", "a2554", "a65"]
    print("six states: counties", len(k), "missing demography", int(k.black.isna().sum()), "corr distress, Black", round(float(k.econ_distress.corr(k.black)), 2))
    for t in T:
        k[t] = (k[t] - k[t].mean()) / k[t].std()
    fe = pd.get_dummies(k.source, dtype=float).to_numpy()
    lp = np.log(k.wpop).to_numpy()
    base = T[:6]
    for c in ("lo", "hi"):
        for lab, xs in specs.items():
            V = base + xs
            X = np.column_stack([k[V].to_numpy(float), fe, lp - lp.mean()])
            f = sm.GLM(k[c], X, family=sm.families.Poisson(), offset=np.log(k.wpop * 3)).fit(cov_type="HC1")
            r = dict(data="six states, no suppression", outcome="fentanyl", bound=c, spec=lab, distress=f.params[0], se=f.bse[0], p=f.pvalues[0], interstate=f.params[1], interstate_se=f.bse[1])
            for i, x in enumerate(xs):
                r[x] = f.params[len(base) + i]
            rows.append(r)
        # without Baltimore city, Milwaukee and other large Black-majority counties: the five largest by deaths
    top = k.sort_values("hi").fips.tail(5).tolist()
    kk = k[~k.fips.isin(top)]
    for c in ("lo", "hi"):
        V = base + ["black", "hisp", "a2554"]
        lpk = np.log(kk.wpop).to_numpy()
        f = sm.GLM(kk[c], np.column_stack([kk[V].to_numpy(float), pd.get_dummies(kk.source, dtype=float).to_numpy(), lpk - lpk.mean()]), family=sm.families.Poisson(), offset=np.log(kk.wpop * 3)).fit(cov_type="HC1")
        rows.append(dict(data="six states, without five largest by deaths", outcome="fentanyl", bound=c, spec="+ all", distress=f.params[0], se=f.bse[0], p=f.pvalues[0], interstate=f.params[1], interstate_se=f.bse[1], black=f.params[len(base)]))
    r = pd.DataFrame(rows).round(3)
    r.to_csv(out, index=False)
    pd.set_option("display.width", 190, "display.max_rows", 80, "display.max_columns", 20)
    print(r.drop(columns=["data"]).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:9])
