"""Where the economic distress index is high, for the note of Table S53.

The index's correlations with urban share, population density and interstate access across the 3,055 counties and within states, and its
mean by urban class. Every county counts equally. Reads covariates only, no deaths.

  python3.13 -I code/125_index_correlations.py <counties.csv from code/38> <csv to write>
"""
import sys

import numpy as np
import pandas as pd


def main(counties, out):
    c = pd.read_csv(counties, dtype={"fips": str, "st": str})
    assert len(c) == 3055 and c.fips.is_unique
    inside = lambda v: v - v.groupby(c.st).transform("mean")
    rows = []
    for v in ("urban", "density", "interstate"):
        rows.append(dict(what="correlation with the index", item=v, across_counties=np.corrcoef(c.distress, c[v])[0, 1],
                         within_states=np.corrcoef(inside(c.distress), inside(c[v]))[0, 1], counties=len(c)))
    for k, g in c.groupby("urbrur"):
        rows.append(dict(what="mean index by urban class", item=k, across_counties=g.distress.mean(), within_states=np.nan, counties=len(g)))
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False, float_format="%.5f")
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
