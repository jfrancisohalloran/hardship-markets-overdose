"""Is urbanness the fentanyl rise? Hidden cells drive the urban term in code/29_combined_us.R, so this uses county fentanyl counts with no suppression, from the companion study's state sources (annual.csv, places.csv).

Fentanyl deaths in 2021-2023 against distress, earlier deaths, interstate density, mail closeness, prescribing, urban share and density, with state effects, each per SD among these counties.

  python code/32_urbanness_unsuppressed.py <companion unsuppressed folder> <frame.csv> <earlier deaths csv> <out csv>
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

STATES = ["TN", "VA", "WI", "KY", "MN", "MD"]


def main(unsup, frame, early, out):
    a = pd.read_csv(f"{unsup}/annual.csv", dtype={"place": str})
    p = pd.read_csv(f"{unsup}/places.csv", dtype={"place": str})
    p = p[p.source.isin(STATES) & (p.outcome == "fentanyl")]
    a = a[a.source.isin(STATES) & a.year.between(2021, 2023)]
    y = a.groupby(["source", "place"])[["lo", "hi"]].sum().reset_index()
    y["fips"] = y.place.str.zfill(5)
    f = pd.read_csv(frame, dtype={"fips": str}, usecols=["fips", "st", "urbrur", "econ_distress", "rx_log", "interstate", "mail_near", "urban", "density", "wpop", "year"])
    f["fips"] = f.fips.str.zfill(5)  # the companion study's frame drops leading zeros
    f = f[f.year == 2020].drop_duplicates("fips")
    e = pd.read_csv(early, dtype={"fips": str})
    d = y.merge(f, on="fips").merge(e, on="fips")
    print("counties", len(d), d.source.value_counts().to_dict(), "with a range rather than a count", int((d.lo != d.hi).sum()))
    terms = ["econ_distress", "early_z9", "interstate", "mail_near", "rx_log", "urban", "density"]
    for t in terms:
        d[t] = (d[t] - d[t].mean()) / d[t].std()
    fe = pd.get_dummies(d.source, dtype=float)
    rows = []
    d["early_z1"] = (d.early_z1 - d.early_z1.mean()) / d.early_z1.std()
    specs = {"no urban terms": [t for t in terms if t not in ("urban", "density")], "urban share, no density": [t for t in terms if t != "density"], "all": terms, "all, earlier deaths hidden at 1": ["early_z1" if t == "early_z9" else t for t in terms], "all, no earlier deaths": [t for t in terms if t != "early_z9"], "urban share only": ["urban"], "interstate only": ["interstate"], "distress only": ["econ_distress"]}
    lp = np.log(d.wpop)
    for lab, xs in specs.items():
        for size in (False, True):
            X = np.column_stack([d[xs].to_numpy(float), fe.to_numpy()] + ([(lp - lp.mean()).to_numpy()] if size else []))
            for bound, c in (("low", "lo"), ("high", "hi")):
                m = sm.GLM(d[c], X, family=sm.families.Poisson(), offset=np.log(d.wpop * 3)).fit(cov_type="HC1")
                for i, x in enumerate(xs):
                    rows.append(dict(spec=lab, size_control=size, bound=bound, term=x, b=m.params[i], se=m.bse[i], p=m.pvalues[i], rr=np.exp(m.params[i])))
    r = pd.DataFrame(rows).round(3)
    r.to_csv(out, index=False)
    pd.set_option("display.width", 180, "display.max_rows", 200)
    print(r[r.bound == "low"].pivot_table(index=["spec", "size_control", "term"], values=["b", "se", "p"], sort=False).to_string())
    h = r[(r.bound == "high") & (r.spec == "all") & r.size_control]
    print(h[["term", "b", "se", "p"]].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
