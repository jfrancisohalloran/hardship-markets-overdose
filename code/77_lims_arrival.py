"""Arrival dated from a second laboratory system, DEA's LIMS public use file.

This asks for an arrival date that does not rest on the share of NFLIS reports. First detection in NFLIS failed: it falls
in the series' first half-year in 40 of 51 states. DEA's own laboratories analyse exhibits from DEA cases, 2010-2022, by state and month.
This script dates each state's first DEA fentanyl exhibit and reruns the paper's between-state arrival analyses on those dates, with
code/74b's functions unchanged.

Dates, by half-year, per state:
  lims_first1   first half-year with a fentanyl exhibit
  lims_first3   first half-year with at least three
  lims_persist  first of two consecutive half-years with at least one
  lims_share10  first of two consecutive half-years in which fentanyl is at least 10% of fentanyl and heroin exhibits
The file pools North Dakota, Nebraska, South Dakota and Wyoming, so those four are left out; every analysis is also rerun on the paper's 1%
date for the same states. Outputs are dates, counts of states, R2, slopes and correlations.

Outputs in <out dir>: d_lims_dates.csv, d_lims_summary.csv, d_lims_between.csv.
  python3.13 -I code/77_lims_arrival.py $R/dea_lims/20261101/DEA_LIMS_PublicUseFile_README_v4.xlsx \
      $R/wonder_state_year_t404/20261112 $R/wonder_state_month/20261106 out out_ref/strengthen/b_arrival_halfyear.csv out_ref/strengthen
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

xlsx, d77, d176, outdir, dates, out = sys.argv[1:7]
here = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("b74", here / "74b_arrival_dates_between_states.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
out = pathlib.Path(out)

d = pd.read_excel(xlsx, sheet_name="DATA", dtype=str)
d["hy"] = d.Year.astype(int) + np.where(d.Month.astype(int) <= 6, 0.25, 0.75)
ref = pd.read_csv(dates)[["st_fips", "state", "arr_p1_persist", "arr_first1"]]
d = d.merge(ref[["st_fips", "state"]], left_on="State", right_on="state", how="left")
summ = [("exhibits in the file", len(d), ""), ("fentanyl exhibits", int((d["Drug Type"] == "Fentanyl").sum()), ""),
        ("fentanyl exhibits in the pooled four states or 'Other'", int(((d["Drug Type"] == "Fentanyl") & d.st_fips.isna()).sum()), "")]
for y, n in d[d["Drug Type"] == "Fentanyl"].groupby("Year").size().items():
    summ.append((f"fentanyl exhibits, {y}", int(n), ""))
d = d.dropna(subset=["st_fips"])
grid = np.arange(2010.25, 2023, 0.5)
f = d[d["Drug Type"] == "Fentanyl"].groupby(["st_fips", "hy"]).size().unstack(fill_value=0).reindex(columns=grid, fill_value=0)
h = d[d["Drug Type"] == "Heroin"].groupby(["st_fips", "hy"]).size().unstack(fill_value=0).reindex(index=f.index, columns=grid, fill_value=0)
share = f / (f + h).where((f + h) > 0)


def first(mask):
    return mask.apply(lambda r: r.index[r.to_numpy()].min() if r.any() else np.nan, axis=1)


both = lambda m: m & m.shift(-1, axis=1, fill_value=False)
L = pd.DataFrame({"lims_first1": first(f >= 1), "lims_first3": first(f >= 3), "lims_persist": first(both(f >= 1)),
                  "lims_share10": first(both(share.fillna(0) >= 0.10))})
L = L.join(ref.set_index("st_fips"))
L.to_csv(out / "d_lims_dates.csv")
RULES = ["lims_first1", "lims_first3", "lims_persist", "lims_share10"]
for r in RULES + ["arr_first1"]:
    v = L[r].dropna()
    k = L.dropna(subset=[r])
    rho = spearmanr(k[r], k.arr_p1_persist)
    gap = k[r] - k.arr_p1_persist
    summ.append((f"{r}: states dated", len(v), f"at the series' first half-year {int((v == (2010.25 if r.startswith('lims') else 2011.25)).sum())}; distinct dates {v.nunique()}; "
                 f"range {v.min()} to {v.max()}; median {v.median()}"))
    summ.append((f"{r}: Spearman with the 1% date", round(rho[0], 3), f"p {rho[1]:.4f}; median years before the 1% date {-gap.median():.2f}; "
                 f"states dated after the 1% date {int((gap > 0).sum())}"))

rows = []
for b in (1, 5, 9):
    p = B.deaths(pathlib.Path(d77), pathlib.Path(d176), b)
    s = pd.read_csv(pathlib.Path(outdir) / f"two_geographies_us_states_hidden{1 if b == 1 else 9}.csv").set_index("st")
    for r in RULES + ["arr_p1_persist", "arr_first1"]:
        t = s[["py", "zx"]].join(L[[r]], how="inner").dropna()
        B.fixed_span(p, t, r, b, rows)
        if b != 5:
            B.pooled_41(s.drop(columns="arrival").join(L[[r]], how="inner").dropna(subset=[r]), r, b, rows)
r = pd.DataFrame(rows)
r.to_csv(out / "d_lims_between.csv", index=False)
pd.DataFrame(summ, columns=["what", "value", "detail"]).to_csv(out / "d_lims_summary.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 140, "display.max_rows", 500)
print(pd.DataFrame(summ, columns=["what", "value", "detail"]).to_string(index=False))
keep = ["2014-2020 pooled", "the year after the arrival year", "years 1 to 2 after the arrival year", "years 1 to 3 after the arrival year",
        "the arrival year and the two before it", "2022-2024, when every state had been reached"]
print(r[(r.test == "on arrival") & r.span.isin(keep)].pivot_table(index=["span", "rule"], columns="hidden", values=["r2", "rate_ratio_per_year_earlier", "n"]).round(3).to_string())
print(r[r.source == "code/41 route"].pivot_table(index=["test", "rule"], columns="hidden", values=["r2", "ppml_per_sd_earlier", "spearman"]).round(3).to_string())
