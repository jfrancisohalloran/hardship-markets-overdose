"""Summary of code/91's random fills of the hidden county-years.

For each kind of draw (poisson: each hidden cell from its own fitted mean, truncated to 1-9; uniform: 1 to 9 equally likely), design
and term, the draws' mean, SD, 2.5th and 97.5th percentiles, minimum and maximum, and the share of draws with a negative change in the
hardship gradient; beside them the fixed fills 1, 3, 5 and 9 refitted by code/91, which reproduce Table S8. Estimates only.

python3.13 -I code/92_random_fills_summary.py out_ref/rfill
"""
import pathlib
import sys

import pandas as pd

d = pathlib.Path(sys.argv[1])
r = pd.concat([pd.read_csv(f) for f in sorted(d.glob("random_fills_[0-9]*_[0-9]*.csv"))], ignore_index=True)
r = r.drop_duplicates(["draw", "kind", "design"])
fx = pd.read_csv(d / "random_fills_fixed_check.csv")
rows = []
for (kind, design), g in r.groupby(["kind", "design"]):
    for term in ("hardship", "interstate", "hardship_by_interstate"):
        x = g[term].dropna()
        if x.empty:
            continue
        f = fx[fx.design == design].set_index("fill")[term]
        rows.append(dict(kind=kind, design=design, term=term, draws=len(x), hidden_mean=g.hidden_mean.mean(), mean=x.mean(), sd=x.std(),
                         q025=x.quantile(.025), q975=x.quantile(.975), min=x.min(), max=x.max(), share_below_zero=(x < 0).mean(),
                         fill1=f.get(1), fill3=f.get(3), fill5=f.get(5), fill9=f.get(9)))
s = pd.DataFrame(rows)
s.to_csv(d / "random_fills_summary.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(s.round(4).to_string(index=False))
