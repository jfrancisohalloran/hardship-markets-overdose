"""At a fixed span after arrival, can the arrival date be told
from the calendar period? 

One measure takes each state's rate over years 1 to 3 after its arrival year against the national rate of the same calendar
years, and on it arrival explains 65% (1.31 times per year earlier), against the paper's 9% (1.06). This script
  1. reproduces both;
  2. builds a world with no calendar effect at all: every state follows one common curve of years since arrival, f(k), estimated
     from the pooled states, times its own level (its actual fixed-span rate relative to the curve), and runs the same two
     regressions there. If the national-rate ratio still gives a large share, that share is mechanical: the national rate of early
     calendar years is low because few states had been reached, not because the drug was weaker;
  3. repeats 2 with the levels shuffled across states (500 draws), so arrival is unrelated to level by construction;
  4. measures each state against the states already reached two or more years before it in the same calendar years, which removes
     the mechanical part where such states exist.
Deaths: T40.4 with a drug-poisoning underlying cause, by state and year (WONDER D77 1999-2020, D176 final 2021-2024), hidden cells
at 1 or 9, as code/54. Writes R2 and slopes only.

  python3.13 -I code/97_fixed_span_calendar.py <wonder_state_year_t404 dir> <out_h dir> <out csv>
"""
import pathlib
import sys

import numpy as np
import pandas as pd


def wls(y, X, w):
    X = np.column_stack([np.ones(len(y))] + X)
    b = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    e = y - X @ b
    m = np.average(y, weights=w)
    return 1 - (w * e ** 2).sum() / (w * (y - m) ** 2).sum(), b[1:]


def main(d77, outh, out):
    d77, outh = pathlib.Path(d77), pathlib.Path(outh)
    rows = []
    for b in (1, 9):
        a = pd.read_csv(d77 / "wonder_t404_state_year_1999_2020.tsv", sep="\t", dtype=str)
        n = pd.read_csv(d77 / "wonder_t404_state_year_2018_2024.tsv", sep="\t", dtype=str)
        fr = []
        for x, yrs in ((a, (1999, 2020)), (n, (2021, 2024))):
            x = x.assign(st=x.state.str.extract(r"\((\d\d)\)")[0].astype(int), yr=x.year.str[:4].astype(int), pop=x.population.str.replace(",", "").astype(float))
            x["y"] = pd.to_numeric(x.deaths.str.replace(",", ""), errors="coerce").where(~x.deaths.eq("Suppressed"), b).fillna(b)
            fr.append(x[x.yr.between(*yrs)][["st", "yr", "y", "pop"]])
        p = pd.concat(fr)
        t = pd.read_csv(outh / "two_geographies_us_states_hidden1.csv").set_index("st")
        t["Y"] = np.floor(t.arrival).astype(int)
        p = p[p.st.isin(t.index)].merge(t[["Y", "arrival"]], left_on="st", right_index=True)
        p["k"] = p.yr - p.Y
        w = (t.py / t.py.mean()).to_numpy()
        arr = t.arrival.to_numpy()

        def span(panel, col="y"):
            g = panel[panel.k.between(1, 3)].groupby("st")[[col, "pop"]].sum()
            return (g[col] / g["pop"] * 1e5).reindex(t.index)

        def nat(panel, col="y"):
            g = panel.groupby("yr")[[col, "pop"]].sum()
            return g[col] / g["pop"] * 1e5

        def rel(panel, col="y", mature=False):
            out_ = []
            for st, Y in zip(t.index, t.Y):
                q = panel[panel.yr.between(Y + 1, Y + 3)]
                if mature:
                    q = q[q.Y <= Y - 2]
                    if q.empty:
                        out_.append(np.nan)
                        continue
                out_.append(q[col].sum() / q["pop"].sum() * 1e5)
            return span(panel, col) / np.array(out_)

        def fit(v, lab):
            ok = np.isfinite(np.log(v.to_numpy()))
            r2, bb = wls(np.log(v.to_numpy())[ok], [arr[ok]], w[ok])
            rows.append(dict(hidden=b, world=lab[0], measure=lab[1], states=int(ok.sum()), r2=r2, times_per_year_earlier=float(np.exp(-bb[0]))))
            return r2

        fit(span(p), ("observed", "rate over years 1 to 3"))
        fit(rel(p), ("observed", "against the national rate of the same years"))
        fit(rel(p, mature=True), ("observed", "against states reached two or more years earlier, same years"))
        # 2. one common curve of years since arrival, no calendar effect
        f = p[p.k.between(-8, 10)].groupby("k")[["y", "pop"]].sum()
        f = (f.y / f["pop"] * 1e5)
        base = f.loc[1:3].mean()
        lev = (span(p) / base)                                  # each state's own level, from its actual fixed-span rate
        q = p.copy()
        q["f"] = q.k.clip(-8, 10).map(f)
        q["ys"] = q.f * q.st.map(lev) * q["pop"] / 1e5
        fit(span(q, "ys"), ("common curve, own levels", "rate over years 1 to 3"))
        fit(rel(q, "ys"), ("common curve, own levels", "against the national rate of the same years"))
        fit(rel(q, "ys", mature=True), ("common curve, own levels", "against states reached two or more years earlier, same years"))
        # 3. the same with levels shuffled across states
        rng = np.random.default_rng(20261204)
        got = {m: [] for m in ("rate", "national", "mature")}
        for _ in range(500):
            sh = pd.Series(rng.permutation(lev.to_numpy()), index=lev.index)
            q["ys"] = q.f * q.st.map(sh) * q["pop"] / 1e5
            for m, v in (("rate", span(q, "ys")), ("national", rel(q, "ys")), ("mature", rel(q, "ys", mature=True))):
                ok = np.isfinite(np.log(v.to_numpy()))
                r2, bb = wls(np.log(v.to_numpy())[ok], [arr[ok]], w[ok])
                got[m].append((r2, np.exp(-bb[0])))
        for m, lab in (("rate", "rate over years 1 to 3"), ("national", "against the national rate of the same years"), ("mature", "against states reached two or more years earlier, same years")):
            g = np.array(got[m])
            rows.append(dict(hidden=b, world="common curve, levels shuffled (median of 500)", measure=lab, states=len(t), r2=float(np.median(g[:, 0])),
                             times_per_year_earlier=float(np.median(g[:, 1])), r2_q05=float(np.quantile(g[:, 0], .05)), r2_q95=float(np.quantile(g[:, 0], .95))))
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    with pd.option_context("display.width", 220):
        print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
