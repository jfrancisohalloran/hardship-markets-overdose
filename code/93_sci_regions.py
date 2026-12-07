"""Regions of US counties drawn
from Meta's Social Connectedness Index, to set beside the 22 heroin-market regions and the 200 placebo maps in the multilevel
decomposition of lasting differences (code/38, code/81). The index
measures social ties, not drug supply.

Counties are clustered by average linkage on the distance 1 / scaled SCI between every pair of the 3,055 sample counties, and the
tree is cut at 10, 22 and 50 regions; 22 matches the heroin markets. The index is a recent cross-section (a snapshot from late 2025),
so the regions describe ties as they stand now. Sample counties the index does not list take the region of a successor county or,
failing that, the region most of the index's units in their state fall in (Connecticut's eight counties are listed as planning
regions since 2022); the script prints each one.

  python3.13 -I code/93_sci_regions.py <counties.csv from code/38> <us_counties.csv, the SCI county file> <regions csv to write>
"""
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

KS = (10, 22, 50)
OUTSIDE = {"02", "15", "60", "66", "69", "72", "78"}   # Alaska, Hawaii and the territories
SUCCESSOR = {"51515": "51019", "51560": "51005", "51780": "51083"}   # Bedford city, Clifton Forge, South Boston: merged into their counties


def ari(a, b):
    """Adjusted Rand index of two labelings."""
    t = pd.crosstab(a, b).to_numpy()
    c2 = lambda x: x * (x - 1) / 2
    s, sa, sb, n = c2(t).sum(), c2(t.sum(1)).sum(), c2(t.sum(0)).sum(), c2(t.sum())
    e = sa * sb / n
    return (s - e) / ((sa + sb) / 2 - e)


def main(counties, sci, dst):
    cc = pd.read_csv(counties, dtype={"fips": str})[["fips", "st", "market", "pop2000"]]
    cc["fips"] = cc.fips.str.zfill(5)
    s = pd.read_csv(sci, dtype={"user_region": str, "friend_region": str}, usecols=["user_country", "friend_country", "user_region", "friend_region", "scaled_sci"])
    s = s[(s.user_country == "US") & (s.friend_country == "US")]
    s["user_region"], s["friend_region"] = s.user_region.str.zfill(5), s.friend_region.str.zfill(5)
    s = s[~s.user_region.str[:2].isin(OUTSIDE) & ~s.friend_region.str[:2].isin(OUTSIDE)]   # the sample's 48 states and DC only
    listed = set(s.user_region)
    nodes = sorted(listed)
    print("SCI counties", len(nodes), "; sample counties", len(cc), "; sample counties the index lists", cc.fips.isin(listed).sum())
    ix = {f: i for i, f in enumerate(nodes)}
    S = np.zeros((len(nodes), len(nodes)))
    S[s.user_region.map(ix).to_numpy(), s.friend_region.map(ix).to_numpy()] = s.scaled_sci.to_numpy(float)
    S = np.maximum(S, S.T)
    D = np.where(S > 0, 1.0 / np.where(S > 0, S, 1.0), 1.0)   # pairs with no friendships at the largest distance the index allows
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    out = pd.DataFrame({"fips": nodes})
    insample = np.isin(np.array(nodes), cc.fips.to_numpy())
    for k in KS:   # ties in the tree can skip a count, so cut at the first level that gives at least k regions among sample counties
        for t in range(k, k + 60):
            lab = fcluster(Z, t=t, criterion="maxclust")
            if len(set(lab[insample])) >= k:
                break
        out[f"sci{k}"] = lab
    r = cc.merge(out, on="fips", how="left")
    for i in r.index[r.sci22.isna()]:
        f, st = r.at[i, "fips"], r.at[i, "st"]
        if f in SUCCESSOR and SUCCESSOR[f] in ix:
            src = out.set_index("fips").loc[SUCCESSOR[f]]
            how = f"successor {SUCCESSOR[f]}"
        else:   # every unit the index lists in the state, Connecticut's planning regions included
            same = out[out.fips.str[:2] == f[:2]]
            src = same[[f"sci{k}" for k in KS]].mode().iloc[0]
            how = f"the most common region of the index's {len(same)} units in state {f[:2]}"
        for k in KS:
            r.at[i, f"sci{k}"] = src[f"sci{k}"]
        print("not listed:", f, "->", how)
    for k in KS:
        r[f"sci{k}"] = r[f"sci{k}"].astype(int)
        sizes = r.groupby(f"sci{k}").pop2000.agg(["size", "sum"])
        states = r.groupby(f"sci{k}").st.nunique()
        print(f"{k} regions: counties per region {sizes['size'].min()} to {sizes['size'].max()} (median {sizes['size'].median():.0f}); "
              f"population per region {sizes['sum'].min() / 1e6:.2f} to {sizes['sum'].max() / 1e6:.1f} million; "
              f"regions spanning more than one state {(states > 1).sum()}; agreement with the heroin markets (adjusted Rand) {ari(r[f'sci{k}'], r.market):.2f}")
    r[["fips"] + [f"sci{k}" for k in KS]].to_csv(dst, index=False)
    print("written", dst)


if __name__ == "__main__":
    main(*sys.argv[1:4])
