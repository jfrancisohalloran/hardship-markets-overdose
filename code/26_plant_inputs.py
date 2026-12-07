"""County Business Patterns long file for code/26_plant_loss.py, manufacturing and all industries, 1998-2016.

CBP shows employment as 0 when withheld for disclosure, with a letter for the size class. Withheld counts are filled at the class midpoint (emp), floor (emp_lo) and ceiling (emp_hi). Old county codes are mapped to their successors.

  python code/26_plant_inputs.py <cbp raw dir> <county_cz.csv> <out pickle>
"""
import pathlib
import sys
import zipfile

import numpy as np
import pandas as pd

LO = dict(A=0, B=20, C=100, E=250, F=500, G=1000, H=2500, I=5000, J=10000, K=25000, L=50000, M=100000)
HI = dict(A=19, B=99, C=249, E=499, F=999, G=2499, H=4999, I=9999, J=24999, K=49999, L=99999, M=150000)
MID = {k: (LO[k] + HI[k] + 1) / 2 for k in LO}
OLD = {"12025": "12086", "51560": "51005"}  # Dade to Miami-Dade; Clifton Forge to Alleghany


def main(raw, czfile, out):
    cz = pd.read_csv(czfile, dtype={"fips": str})
    cz = cz[cz.delineation == "cz1990"].sort_values("weight", ascending=False).drop_duplicates("fips").set_index("fips").cz.astype(int)
    rows = []
    for y in range(1998, 2017):
        z = zipfile.ZipFile(pathlib.Path(raw) / f"cbp{str(y)[2:]}co.zip")
        n = [x for x in z.namelist() if x.lower().endswith((".txt", ".csv"))][0]
        d = pd.read_csv(z.open(n), dtype=str, encoding="latin-1")
        d.columns = [c.lower() for c in d.columns]
        d["fips"] = (d.fipstate.str.zfill(2) + d.fipscty.str.zfill(3)).replace(OLD)
        d = d[d.fipscty != "999"]
        a = d[d.naics.str.strip().isin(["31----", "------"])].copy()
        for c in ("n500_999", "n1000", "n250_499", "emp", "est"):
            a[c] = pd.to_numeric(a[c], errors="coerce").fillna(0)
        flag = a.empflag.astype(str).str.strip()
        held = (a.emp == 0) & flag.isin(LO)
        a["withheld"] = held
        a["emp_shown"] = a.emp
        a["emp_lo"] = np.where(held, flag.map(LO), a.emp).astype(float)
        a["emp_hi"] = np.where(held, flag.map(HI), a.emp).astype(float)
        a["emp"] = np.where(held, flag.map(MID), a.emp).astype(float)
        a["year"] = y
        rows.append(a[["fips", "year", "naics", "n250_499", "n500_999", "n1000", "emp", "emp_lo", "emp_hi", "emp_shown", "withheld", "est"]])
    D = pd.concat(rows)
    D["cz"] = D.fips.map(cz)
    m = D[D.naics.str.startswith("31")]
    print("manufacturing rows withheld, by period", m.groupby(pd.cut(m.year, [1997, 2004, 2010, 2016])).withheld.mean().round(3).to_dict(), "unmapped counties", sorted(D[D.cz.isna()].fips.unique()))
    D.to_pickle(out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
