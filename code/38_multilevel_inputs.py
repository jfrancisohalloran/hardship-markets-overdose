"""Build the county panels for code/38_multilevel_us.R. County covariates, the nearest-city drug market, placebo markets, overdose deaths in seven pooled windows, and synthetic-opioid deaths by year.

  python code/38_multilevel_inputs.py <companion out folder> <ADH dta dir> <frame.csv> <earlier deaths csv> <demography csv> <out dir>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("fu", pathlib.Path(__file__).resolve().parent / "25_trade_followup.py")
fu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fu)
mdt, ts = fu.mdt, fu.ts
WINDOWS = [1999, 2002, 2005, 2008, 2011, 2014, 2017]
PLACEBOS = 20
SEED = 20261108


def main(onea, dta, frame, early, demo, out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = ts.inputs(onea, dta)
    d = m["d"]
    z = mdt.z
    c = pd.DataFrame(dict(fips=d["fips"], st=d["state"], market=d["city"], zone=m["cz"][m["inv"]], pop2000=d["pop2000"], cx=d["cx"], distress=z(d["econ_distress"]), age65=z(d["age65_pct"]), nhw=z(d["nhw_pct"]), rx=z(d["rx_log"]), urbrur=d["urbrur"]))
    lp = z(np.log(d["pop2000"]))
    c["lpop"], c["lpop2"] = lp, lp ** 2
    f = pd.read_csv(frame, dtype={"fips": str}, usecols=["fips", "year", "outcome", "deaths", "supp", "wpop", "post", "interstate", "mail_near", "urban", "density"])
    f["fips"] = f.fips.str.zfill(5)  # the companion study's frame drops leading zeros
    x = f[(f.year == 2020) & (f.outcome == "synthetic")].drop_duplicates("fips")[["fips", "interstate", "mail_near", "urban", "density"]]
    c = c.merge(x, on="fips", how="left").merge(pd.read_csv(early, dtype={"fips": str})[["fips", "early_z1", "early_z9"]], on="fips", how="left").merge(pd.read_csv(demo, dtype={"fips": str})[["fips", "black", "hisp", "a2554"]], on="fips", how="left")
    print("counties", len(c), "missing covariates", c.isna().sum()[lambda s: s > 0].to_dict())
    T = mdt.network(onea, d["fips"])[0] if isinstance(mdt.network(onea, d["fips"]), tuple) else mdt.network(onea, d["fips"])
    lab, _ = mdt.placebos(d, T, PLACEBOS, np.random.default_rng(SEED))
    for b in range(PLACEBOS):
        c[f"placebo{b}"] = lab[b]
    c.to_csv(out / "counties.csv", index=False)
    rows = []
    for w in WINDOWS:
        y, py = fu.read_pooled(fu.POOLED / f"ucd_od_{w}_{w + 2}_county.tsv", d["fips"])
        rows.append(pd.DataFrame(dict(fips=d["fips"], t=w, y1=y[1], y9=y[9], py=py)))
    p = pd.concat(rows)
    p["hidden"] = (p.y1 != p.y9).astype(int)
    p["n"] = np.where(p.hidden == 1, np.nan, p.y1)
    p[["fips", "t", "n", "hidden", "py"]].to_csv(out / "panel_windows.csv", index=False)
    print("windows: rows", len(p), "hidden share", round(p.hidden.mean(), 3), "zero person-years", int((p.py <= 0).sum()))
    s = f[f.outcome == "synthetic"].rename(columns={"year": "t", "wpop": "py"})
    s["hidden"] = s.supp.astype(int)
    s["n"] = np.where(s.hidden == 1, np.nan, s.deaths)
    s = s[s.fips.isin(c.fips)]
    s[["fips", "t", "n", "hidden", "py", "post"]].to_csv(out / "panel_years.csv", index=False)
    print("years: rows", len(s), "hidden share", round(s.hidden.mean(), 3), "counties", s.fips.nunique())


if __name__ == "__main__":
    main(*sys.argv[1:7])
