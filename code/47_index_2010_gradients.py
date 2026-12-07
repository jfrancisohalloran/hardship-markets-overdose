"""Does the hardship gradient change if hardship is measured in 2008-2012 instead of 2000?

The county gradient within states, as in code/39 (Poisson of the rate on hardship per SD within the state, state effects, population weights, errors clustered
by state; "with controls" adds age 65+, non-Hispanic white share, prescribing and log population with its square), for:
  - all overdoses 2010-2020 and fentanyl (T40.4) 2014-2020, hidden cells at 1 and 9: the 2000 index, the 2010 index (code/46), and the two together as
    the 2000 index and its change to 2010;
  - all overdoses in each three-year window from 1999-2001 to 2017-2019, with and without controls, under each index.
Also the indices' correlation within states. Coefficients only; no county counts are written.

  python code/47_index_2010_gradients.py <companion out folder> <index_2010 csv> <out csv>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sl = load("sl", "39_scale_ladder.py")
fu, mdt = sl.fu, sl.mdt
WINDOWS = ["1999_2001", "2002_2004", "2005_2007", "2008_2010", "2011_2013", "2014_2016", "2017_2019"]


def inputs(onea):
    """The county measures of code/19's load_inputs, which also checks the companion study's network.npz, a file this Mac doesn't hold and these models don't use.
    The two files read here are checked against the same frozen hashes."""
    import hashlib
    paths = (HERE.parent / "out/county_market.csv", pathlib.Path(onea) / "county_analysis.csv")
    for p in paths:
        if hashlib.md5(p.read_bytes()).hexdigest() != mdt.MD5[p.name]:
            sys.exit(f"{p.name} has changed since the predictions were written")
    cm = pd.read_csv(paths[0], dtype={"fips": str})
    ca = pd.read_csv(paths[1], dtype={"fips": str})
    ca["fips"] = ca.fips.str.zfill(5)
    cm = cm[cm.fips.isin(ca.fips)]
    ca = ca.set_index("fips").reindex(cm.fips)
    d = {"fips": cm.fips.to_numpy(), "state": cm.state.astype(str).to_numpy()}
    for k in ("econ_distress", "rx_log", "age65_pct", "nhw_pct", "pop2000"):
        d[k] = ca[k].to_numpy(float)
    return d


def main(onea, idx, out):
    d = inputs(onea)
    x = pd.read_csv(idx, dtype={"fips": str}).set_index("fips").reindex(d["fips"])
    if x.index_2010.isna().any():
        sys.exit("counties without a 2010 index")
    z = lambda v: (v - v.mean()) / v.std()
    i00 = z(pd.Series(d["econ_distress"], index=d["fips"]))
    i10 = z(x.index_2010)
    chg = i10 - i00
    st = d["state"]
    zc = dict(age65=mdt.z(d["age65_pct"]), nhw=mdt.z(d["nhw_pct"]), rx=mdt.z(d["rx_log"]))
    rows = []
    w00 = i00 - i00.groupby(st).transform("mean")
    w10 = i10 - i10.groupby(st).transform("mean")
    rows.append(dict(outcome="indices", hidden=np.nan, controls="", measure="correlation, all counties", b=np.corrcoef(i00, i10)[0, 1], se=np.nan))
    rows.append(dict(outcome="indices", hidden=np.nan, controls="", measure="correlation within states", b=np.corrcoef(w00, w10)[0, 1], se=np.nan))
    rows.append(dict(outcome="indices", hidden=np.nan, controls="", measure="share of counties whose within-state rank moved by more than a fifth", b=float(
        (pd.Series(w00).groupby(st).rank(pct=True) - pd.Series(w10).groupby(st).rank(pct=True)).abs().gt(0.2).mean()), se=np.nan))
    fips = d["fips"]

    def add(outcome, b, y, py, yrs, ctl_name, ctl):
        for meas, xv, extra in (("2000 index", i00, None), ("2010 index", i10, None), ("2000 index, change held", i00, dict(chg=chg.to_numpy())),
                                ("change 2000 to 2010, 2000 index held", chg, dict(i00=i00.to_numpy()))):
            c = {**(ctl or {}), **(extra or {})} or None
            r = sl.slope("US", outcome, "county", fips, y, py, xv.to_numpy(), st, yrs, c)
            rows.append(dict(outcome=outcome, hidden=b, controls=ctl_name, measure=meas, b=r["b"], se=r["se"]))

    for lab, fn, yrs in (("all overdoses, 2010-2020", "ucd_od_2010_2020_county.tsv", 11), ("fentanyl, 2014-2020", "mcd_t404_2014_2020_county.tsv", 7)):
        y, py = fu.read_pooled(fu.POOLED / fn, fips)
        for b in (1, 9):
            for cn, c in (("none", None), ("yes", zc)):
                add(lab, b, y[b], py, yrs, cn, c)
    for w in WINDOWS:
        y, py = fu.read_pooled(fu.POOLED / f"ucd_od_{w}_county.tsv", fips)
        for b in (1, 9):
            for cn, c in (("none", None), ("yes", zc)):
                for meas, xv in (("2000 index", i00), ("2010 index", i10)):
                    r = sl.slope("US", w, "county", fips, y[b], py, xv.to_numpy(), st, 3, c)
                    rows.append(dict(outcome=f"all overdoses, {w.replace('_', '-')}", hidden=b, controls=cn, measure=meas, b=r["b"], se=r["se"]))
    r = pd.DataFrame(rows)
    r.round(4).to_csv(out, index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
