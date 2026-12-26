"""Two checks of the between-state and within-state results. Aggregate output only.

A. How much of arrival's between-state share is exposure time? The outcome of code/41 is deaths in 2014-2020, and states reached
   late have few fentanyl years inside that window. Here the pooled count is divided by the years of the window that follow the
   state's arrival. Deaths before arrival are still in the count, which favours late states, so this understates arrival's
   share as the unadjusted figure overstates it. The exact test needs deaths by state and year.
B. Does the within-state hardship gradient survive without work disability? The index is rebuilt as the first principal component
   of the other five parts, and the within-state models are refitted with the six-part index, the five-part index and
   disability alone.

  python3.13 -I code/53_two_checks.py <companion out folder> <wonder_pooled dir> out/two_checks_2026-11-12.csv
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


eu = load("eu", "30_europe_distress.py")
fu = load("fu", "25_trade_followup.py")
PARTS = ["pov", "inc_ratio", "pubassist", "nodegree", "notworking", "workdis"]


def z(v):
    return (v - v.mean()) / v.std()


def wls_r2(y, x, w):
    X = np.column_stack([np.ones(len(y)), x])
    b = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    e = y - X @ b
    m = np.average(y, weights=w)
    return 1 - (w * e ** 2).sum() / (w * (y - m) ** 2).sum(), b[1]


def first_pc(a, cols):
    Z = np.column_stack([z(a[c].to_numpy(float)) for c in cols])
    v = np.linalg.eigh(np.corrcoef(Z.T))[1][:, -1]
    v = v * np.sign(v.sum())
    return z(Z @ v)


def main():
    onea, pooled, out = (pathlib.Path(p) for p in sys.argv[1:4])
    a = pd.read_csv(onea / "county_analysis.csv", dtype={"fips": str}).dropna(subset=["econ_distress"] + PARTS)
    a["fips"] = a.fips.str.zfill(5)
    a["st"] = a.fips.str[:2].astype(int)
    a["six"] = z(a.econ_distress.to_numpy(float))
    a["six_rebuilt"] = first_pc(a, PARTS)
    a["five"] = first_pc(a, [p for p in PARTS if p != "workdis"])
    a["disability"] = z(a.workdis.to_numpy(float))
    rows = [dict(check="B", test="six-part index rebuilt here against the one used", bound="", n=len(a), est=np.corrcoef(a.six, a.six_rebuilt)[0, 1], se=np.nan, note="correlation"),
            dict(check="B", test="five-part index against the six-part index", bound="", n=len(a), est=np.corrcoef(a.six, a.five)[0, 1], se=np.nan, note="correlation"),
            dict(check="B", test="five-part index against work disability", bound="", n=len(a), est=np.corrcoef(a.five, a.disability)[0, 1], se=np.nan, note="correlation")]
    clock = pd.read_csv(onea / "halfyear/analogue_state_timing.csv").set_index("st_fips").arr_p1_persist

    # A. exposure time
    y, py = fu.read_pooled(pooled / "mcd_t404_2014_2020_county.tsv", a.fips.to_numpy())
    for b in (1, 9):
        f = a.assign(y=y[b], py=py)
        s = f.groupby("st").apply(lambda t: pd.Series(dict(y=t.y.sum(), py=t.py.sum())))
        s["arrival"] = clock.reindex(s.index)
        s = s.dropna()
        s["years"] = (2021.0 - s.arrival).clip(0, 7)   # years of 2014-2020 that follow arrival
        w = (s.py / s.py.mean()).to_numpy()
        lr = np.log(s.y / s.py * 1e5).to_numpy()
        r2, _ = wls_r2(lr, s.arrival.to_numpy(), w)
        rows.append(dict(check="A", test="log rate 2014-2020 on arrival, as in the paper", bound=b, n=len(s), est=r2, se=np.nan, note="R2"))
        for floor in (1, 2, 3):
            k = (s.years >= floor).to_numpy()
            t, wk = s[k], w[k]
            raw, _ = wls_r2(lr[k], t.arrival.to_numpy(), wk)
            mech, _ = wls_r2(lr[k], np.log(t.years.to_numpy()), wk)
            adj = lr[k] + np.log(7 / t.years.to_numpy())   # rate per year after arrival
            ar2, slope = wls_r2(adj, t.arrival.to_numpy(), wk)
            rows.append(dict(check="A", test=f"states with {floor}+ years after arrival: log rate on arrival", bound=b, n=int(k.sum()), est=raw, se=np.nan, note="R2, unadjusted"))
            rows.append(dict(check="A", test=f"states with {floor}+ years after arrival: log rate on log years after arrival", bound=b, n=int(k.sum()), est=mech, se=np.nan, note="R2, exposure alone"))
            rows.append(dict(check="A", test=f"states with {floor}+ years after arrival: log rate per year after arrival on arrival", bound=b, n=int(k.sum()), est=ar2, se=np.nan,
                             note=f"R2, adjusted; {np.exp(-slope):.2f} times the rate per year earlier"))

    # B. the gradient without disability, within states
    ctl = np.column_stack([a.age65_pct, a.nhw_pct, np.log(a.pop2000), np.log(a.pop2000) ** 2, a.rx_log] + [(a.rucc == r).astype(float) for r in sorted(a.rucc.unique())[1:]]).astype(float)
    fe = pd.get_dummies(a.st, dtype=float).to_numpy()
    G = pd.factorize(a.st)[0]
    for lab, file in (("fentanyl 2014-2020", "mcd_t404_2014_2020_county.tsv"), ("all overdoses 2010-2020", "ucd_od_2010_2020_county.tsv")):
        y, py = fu.read_pooled(pooled / file, a.fips.to_numpy())
        ok = py > 0
        w = py[ok] / py[ok].mean()
        for b in (1, 9):
            rate = y[b][ok] / py[ok]
            for cl, C in (("no controls", None), ("controls", ctl[ok])):
                for name, cols in (("six-part index", ["six"]), ("five parts, without disability", ["five"]), ("work disability alone", ["disability"]),
                                   ("five-part index and disability together", ["five", "disability"])):
                    X = np.column_stack([a.loc[ok, cols].to_numpy(float)] + ([C] if C is not None else []) + [fe[ok]])
                    X = X[:, np.r_[True, X[:, 1:].std(0) > 0] if len(cols) == 1 else np.r_[True, True, X[:, 2:].std(0) > 0]]
                    f = eu.ppml(rate / rate.mean(), X, w, G[ok])
                    for i, c in enumerate(cols):
                        rows.append(dict(check="B", test=f"{lab}, within states, {cl}: {name}" + (f" ({c})" if len(cols) > 1 else ""), bound=b, n=int(ok.sum()),
                                         est=f.params[i], se=f.bse[i], note=f"{100 * (np.exp(f.params[i]) - 1):+.0f}% per SD"))
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    print(r.assign(est=r.est.round(3), se=r.se.round(3)).to_string(index=False))


if __name__ == "__main__":
    main()
