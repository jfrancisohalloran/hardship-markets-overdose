"""How far the later results move without North Carolina's 2023 deaths (section 8.6 of the supplement).

CDC closed its final file for 2023 before the state added an overdose code to more than 900 death certificates, so the state's 2023 deaths
are too low. Two comparisons, in coefficients and shares only:
  1. the gradients after arrival, against the national path and from 2018 to 2024 (code/121; Tables S44, S52, S65 and S69) with every
     state-year and without the state's 2023, which code/121 leaves out when P7_DROP=37:2023 is set;
  2. the shares of the differences between states in 2023 and in 2022-2024 that fentanyl's arrival and economic distress explain (Tables S28
     and S34), by weighted least squares over the 48 contiguous states and the District of Columbia, with and without the state.
Added on 2026-12-24.

  python3.13 -I code/131_without_nc_2023.py out_ref/no_value out_ref/no_value/without_nc_2023 $R/wonder_state_year_t404/20261112 \
      out_h/two_geographies_us_states_hidden1.csv out_ref/no_value/without_nc_2023/moves.csv
"""
import pathlib
import sys

import numpy as np
import pandas as pd

FULL, DROP, RAW, STATES, OUT = map(pathlib.Path, sys.argv[1:6])
rows = []
for part, tables in (("arrival", "S44 and S65"), ("path", "S52"), ("late", "S69")):
    a = pd.read_csv(FULL / f"own_{part}.csv", dtype={"fill": str})
    b = pd.read_csv(DROP / f"own_{part}_est_without_37_2023.csv", dtype={"fill": str})
    keys = [c for c in ("sample", "outcome", "design", "model", "fill", "kind", "e", "term") if c in a and c in b]
    m = a.merge(b, on=keys, suffixes=("", "_without"))
    assert len(m) == len(b), (part, len(m), len(b))
    for (fill, sample), g in m.groupby(["fill", m["sample"] if "sample" in m else pd.Series("all states", m.index)]):
        k = (g.b_without - g.b).abs().idxmax()
        rows.append(dict(result=f"gradient, Table {tables}", fill=fill, group=sample, largest=" ".join(str(g.loc[k, c]) for c in keys if c not in ("fill", "sample")),
                         full=g.b[k], without=g.b_without[k]))

n = pd.read_csv(RAW / "wonder_t404_state_year_2018_2024.tsv", sep="\t", dtype=str)
n["st"] = n.state.str.extract(r"\((\d\d)\)")[0].astype(int)
n["year"] = n.year.str[:4].astype(int)
n["pop"] = n.population.str.replace(",", "").astype(float)
n["y"] = pd.to_numeric(n.deaths.str.replace(",", ""), errors="coerce").where(~n.deaths.eq("Suppressed"), 1)
p = n.set_index(["st", "year"]).sort_index()
s = pd.read_csv(STATES).set_index("st")


def share(y0, y1, x, keep):
    """The share of the variation in log death rates between states that x explains, states weighted by their person-years of 2014-2020."""
    y = np.log(pd.Series({st: p.loc[(st, slice(y0, y1)), "y"].sum() / p.loc[(st, slice(y0, y1)), "pop"].sum() for st in keep}))
    c = np.cov(s.loc[keep, x], y, aweights=s.py[keep])
    return 100 * c[0, 1] ** 2 / (c[0, 0] * c[1, 1])


for lab, y0, y1 in (("2023", 2023, 2023), ("2022-2024", 2022, 2024)):
    for x, name in (("arrival", "arrival"), ("x", "economic distress")):
        rows.append(dict(result=f"share of the differences between states explained by {name}, %", fill="1", group=lab, largest="", full=share(y0, y1, x, s.index),
                         without=share(y0, y1, x, s.index[s.index != 37])))
r = pd.DataFrame(rows)
r["moved"] = r.without - r.full
r.to_csv(OUT, index=False)
print(r.round(4).to_string(index=False))
