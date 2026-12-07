"""Placebo maps with 10 and with 50 regions, so that the regions
drawn from social ties (code/93: 10, 22 and 50) each meet placebo maps of their own number of regions. The 200 maps of code/81 have
22 regions each. Same recipe as code/19's placebos(): region centres drawn from the 100 largest counties, half on either side of the
east-west line, each county assigned to its nearest centre by road travel time. Seeds are fixed. A public road network and county
populations only; no deaths.

  python -I code/100_placebo_maps_k.py <folder holding the companion study's network.npz> <counties.csv from code/38> <regions csv to write> [maps per size]
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("mdt", pathlib.Path(__file__).resolve().parent / "19_market_distress_test.py")
mdt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdt)


def main(net, src, dst, n=200):
    n = int(n)
    c = pd.read_csv(src, dtype=str, keep_default_na=False)
    d = dict(fips=c.fips.to_numpy(), pop2000=pd.to_numeric(c.pop2000).to_numpy(float), cx=pd.to_numeric(c.cx).to_numpy(float))
    T = mdt.network(net, d["fips"])
    order = np.argsort(-np.nan_to_num(d["pop2000"]))[:100]
    cook, orleans = np.where(d["fips"] == "17031")[0][0], np.where(d["fips"] == "22071")[0][0]
    line = (d["cx"][cook] + d["cx"][orleans]) / 2
    east, west = order[d["cx"][order] > line], order[d["cx"][order] <= line]
    out = {"fips": c.fips}
    for k in (10, 50):
        rng = np.random.default_rng(20261204 + k)
        for b in range(n):
            s = np.r_[rng.choice(east, k // 2, replace=False), rng.choice(west, k // 2, replace=False)]
            out[f"p{k}_{b}"] = T[:, s].argmin(axis=1)
        print("regions", k, "maps", n, "; east and west pools", len(east), len(west), "; regions used per map", sorted({int(pd.Series(out[f'p{k}_{b}']).nunique()) for b in range(n)})[:3])
    pd.DataFrame(out).to_csv(dst, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:5])
