"""Summarize the no-effect worlds of code/65 (county designs) and code/66 (multilevel models)
into one table, the 5th to 95th percentile band per design, fill and gradient, which is the yardstick shared with the companion county study: a change at
arrival is "beyond the fill" when the observed estimate in that design lies outside that band.

  python -I code/67_sim_summary.py <noeffect_sim_designs_draws.csv from code/65> <folder of ml_noeffect_*.csv from code/66> <out csv>
"""
import pathlib
import sys

import pandas as pd


def main(county_draws, ml_dir, out_csv):
    c = pd.read_csv(county_draws).melt(id_vars=["sim", "design", "fill"], var_name="term").rename(columns={"sim": "world"})
    c["fill"] = c["fill"].astype(str).replace({"0": "nothing hidden"})
    m = pd.concat([pd.read_csv(f) for f in sorted(pathlib.Path(ml_dir).glob("ml_noeffect_*.csv"))], ignore_index=True)
    m = m.drop_duplicates(["world", "fill", "spec"]).melt(id_vars=["world", "fill", "spec"], var_name="term").rename(columns={"spec": "design"})
    m["design"] = m["design"].map({"post_both": "multilevel, no calendar slopes", "cal_both": "multilevel, calendar slopes"})
    m["fill"] = m["fill"].astype(str)
    s = pd.concat([c, m], ignore_index=True).dropna(subset=["value"])
    z = s.groupby(["design", "fill", "term"]).value.agg(worlds="count", mean="mean", q05=lambda v: v.quantile(.05), q95=lambda v: v.quantile(.95)).reset_index()
    z.round(4).to_csv(out_csv, index=False)
    print(z.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
