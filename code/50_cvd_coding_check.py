"""Counts by underlying cause miss drug deaths certified under a cardiovascular
underlying cause (I00-I99) with drug poisoning listed as contributing (Fang et al. 2026). Does the share missed vary across states with hardship or with
fentanyl's arrival, so that it could bias the paper's comparisons?

Four CDC WONDER tables by state of residence (D77, Multiple Cause of Death 1999-2020), copied from the result pages into the source folders (wonder_cvd_drug):
  cvd_x4044_1999_2020   underlying I00-I99, multiple cause X40-X44
  od_1999_2020          underlying X40-X44, X60-X64, X85, Y10-Y14 (the paper's overdose definition)
  cvd_t404_2014_2020    underlying I00-I99, multiple cause T40.4
  od_t404_2014_2020     underlying overdose, multiple cause T40.4 (the paper's synthetic-opioid definition)
Missed share = cardiovascular-coded / (cardiovascular-coded + overdose). States whose cardiovascular-coded count WONDER suppresses (1-9) are left out
and counted; no count is written, only shares and correlations.

  python code/50_cvd_coding_check.py <wonder_cvd_drug dir> <companion out folder> <out csv>
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TABLES = {"cvd_x4044_1999_2020": "od_1999_2020", "cvd_t404_2014_2020": "od_t404_2014_2020"}


def read(d, name):
    """A WONDER result table saved as tab-separated State, State Code, Deaths. Suppressed and missing counts become NaN."""
    t = pd.read_csv(d / f"{name}.tsv", sep="\t", dtype={"state_code": str})
    t["deaths"] = pd.to_numeric(t.deaths, errors="coerce")
    return t.set_index("state_code").deaths


def main(raw, onea, out):
    raw, onea = pathlib.Path(raw), pathlib.Path(onea)
    ca = pd.read_csv(onea / "county_analysis.csv", dtype={"fips": str})
    ca["st"] = ca.fips.str.zfill(5).str[:2]
    z = (ca.econ_distress - ca.econ_distress.mean()) / ca.econ_distress.std()
    hard = (z * ca.pop2000).groupby(ca.st).sum() / ca.pop2000.groupby(ca.st).sum()
    clock = pd.read_csv(onea / "halfyear/analogue_state_timing.csv")
    arr = clock.set_index(clock.st_fips.astype(int).map(lambda s: f"{s:02d}")).arr_p1_persist
    rows = []
    for cvd, od in TABLES.items():
        c, o = read(raw, cvd), read(raw, od)
        s = pd.DataFrame(dict(c=c, o=o)).reindex(hard.index)
        nat = s.dropna()
        ok = s.dropna()
        share = ok.c / (ok.c + ok.o)
        tot = s.c.sum() / (s.c.sum() + s.o.sum())
        rh = spearmanr(share, hard.reindex(share.index))
        ra = spearmanr(share, arr.reindex(share.index), nan_policy="omit")
        w = (ok.c + ok.o)
        rows.append(dict(table=cvd, states=len(ok), states_suppressed=int(s.c.isna().sum()), share_all_states=tot,
                         share_min=share.min(), share_p25=share.quantile(.25), share_median=share.median(), share_p75=share.quantile(.75), share_max=share.max(),
                         spearman_hardship=rh[0], p_hardship=rh[1], spearman_arrival=ra[0], p_arrival=ra[1],
                         share_hardship_slope_per_sd=np.polyfit(hard.reindex(share.index), share, 1, w=np.sqrt(w))[0]))
    r = pd.DataFrame(rows)
    r.round(4).to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(r.round(4).T.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
