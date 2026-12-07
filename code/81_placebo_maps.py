"""Extend the 20 placebo market maps in the county file of code/38 to 200.

code/38_multilevel_inputs.py draws its maps one after another from one seeded generator, so 200 draws from the same seed begin with
the 20 already used. This script draws 200 with code/19's own functions, checks that the first 20 equal the saved columns placebo0
to placebo19 county by county, and writes the county file with columns placebo20 to placebo199 added and nothing else changed.
The county file itself holds what the draw needs, the county order, the 2000 population and the centroid's longitude, so the script
runs where the road network is kept.

  python -I code/81_placebo_maps.py <folder holding the companion study's network.npz> <counties.csv from code/38> <counties.csv to write>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("mdt", pathlib.Path(__file__).resolve().parent / "19_market_distress_test.py")
mdt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdt)
SEED, OLD, NEW = 20261108, 20, 200   # the seed and count of code/38_multilevel_inputs.py


def main(net, src, dst):
    c = pd.read_csv(src, dtype=str, keep_default_na=False)   # as text: the existing columns are written back character for character
    d = dict(fips=c.fips.to_numpy(), pop2000=pd.to_numeric(c.pop2000).to_numpy(float), cx=pd.to_numeric(c.cx).to_numpy(float))
    T = mdt.network(net, d["fips"])
    lab, _ = mdt.placebos(d, T, NEW, np.random.default_rng(SEED))
    for b in range(OLD):
        assert (c[f"placebo{b}"].astype(int).to_numpy() == lab[b]).all(), f"placebo{b} is not reproduced"
    new = pd.DataFrame({f"placebo{b}": lab[b] for b in range(OLD, NEW)})
    out = pd.concat([c, new], axis=1)
    out.to_csv(dst, index=False)
    back = pd.read_csv(dst, dtype=str, keep_default_na=False)
    assert back[c.columns].equals(c) and len(back.columns) == len(c.columns) + NEW - OLD, "an existing column changed"
    print("counties", len(out), "maps", NEW, "; first", OLD, "reproduced; markets per new map", sorted({int(new[k].nunique()) for k in new}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
