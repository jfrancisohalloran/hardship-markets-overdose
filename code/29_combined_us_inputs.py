"""County 1985-1998 overdose death rates at suppression bounds 1 and 9, standardized, for code/29_combined_us.R. Commuting-zone rates too, since county rates there are heavily suppressed.

  python code/29_combined_us_inputs.py <companion out folder> <ADH dta dir> <out csv>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("fu", pathlib.Path(__file__).resolve().parent / "25_trade_followup.py")
fu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fu)
m = fu.ts.inputs(sys.argv[1], sys.argv[2])
d = m["d"]
w = [fu.read_pooled(fu.POOLED / f"cmf_od_{k}_county.tsv", d["fips"]) for k in ("1985_1989", "1990_1994", "1995_1998")]
o = dict(fips=d["fips"], cz=m["cz"][m["inv"]], lpop=np.log(d["pop2000"]))
for b in (1, 9):
    n, p = sum(x[0][b] for x in w), sum(x[1] for x in w)
    zn = np.bincount(m["inv"], n, m["k"])[m["inv"]]
    zp = np.bincount(m["inv"], p, m["k"])[m["inv"]]
    o[f"early_c{b}"] = fu.mdt.z(np.log((n + .5) / p))
    o[f"early_z{b}"] = fu.mdt.z(np.log((zn + .5) / zp))
pd.DataFrame(o).to_csv(sys.argv[3], index=False)
