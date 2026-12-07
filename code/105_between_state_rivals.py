"""Does arrival keep its share of the between-state variation in fentanyl death
rates once state policy timing, and the state's death-investigation system, are in the model? 

The rates are code/54's: deaths with a drug-poisoning underlying cause and T40.4 among the multiple causes, by state and year, 1999-2020
from WONDER D77 and 2021-2024 from the annual D176 file, hidden cells of 1-9 at 1 and 9; arrival and population weights from code/41
(out/two_geographies_us_states_hidden1.csv). Windows: 2014-2020 pooled, and years 1 to 3 after each state's arrival year.

Policies (state_policy_wide.csv, from OPTIC and KFF): any naloxone access law, any Good Samaritan law, a PDMP that prescribers
must check, and Medicaid expansion. For each state and window, each policy is the share of the window's years in which it was in force
by 1 July. A missing date means not in force by the source's coverage end (naloxone and PDMP 2023, Good Samaritan 2021), which is after
every window used here except none.
Death-investigation system (optional last argument): a csv with st and a column system in {state_me, county_me, mixed, coroner}; entered
as indicators against coroner states.

For each window and fill: R2 of arrival alone, of the rivals alone, of both, arrival's added share over the rivals, and arrival's rate
ratio per year earlier with and without them. Output is R2 and slopes only.

  python3.13 -I code/105_between_state_rivals.py <wonder_state_year_t404 dir> <out dir of this paper> <state_policy_wide.csv> <out csv> [<system csv>]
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


def panel(d77, b):
    a = pd.read_csv(d77 / "wonder_t404_state_year_1999_2020.tsv", sep="\t", dtype=str)
    a["st"] = a.state.str.extract(r"\((\d\d)\)")[0].astype(int)
    a["year"] = a.year.str[:4].astype(int)
    a["pop"] = a.population.str.replace(",", "").astype(float)
    a["y"] = pd.to_numeric(a.deaths.str.replace(",", ""), errors="coerce").where(~a.deaths.eq("Suppressed"), b)
    n = pd.read_csv(d77 / "wonder_t404_state_year_2018_2024.tsv", sep="\t", dtype=str)
    n["st"] = n.state.str.extract(r"\((\d\d)\)")[0].astype(int)
    n["year"] = n.year.str[:4].astype(int)
    n["pop"] = n.population.str.replace(",", "").astype(float)
    n["y"] = pd.to_numeric(n.deaths.str.replace(",", ""), errors="coerce").where(~n.deaths.eq("Suppressed"), b)
    late = n[n.year.between(2021, 2024)][["st", "year", "y", "pop"]]
    return pd.concat([a[["st", "year", "y", "pop"]], late]).set_index(["st", "year"]).sort_index()


POL = {"naloxone access law": "nal_any", "Good Samaritan law": "gsl_any", "PDMP prescribers must check": "pdmp_must_access", "Medicaid expansion": "medicaid_expansion"}


def main():
    d77, outdir, polfile, out = (pathlib.Path(p) for p in sys.argv[1:5])
    sysfile = pathlib.Path(sys.argv[5]) if len(sys.argv) > 5 else None
    s = pd.read_csv(outdir / "two_geographies_us_states_hidden1.csv").set_index("st")
    s["Y"] = np.floor(s.arrival).astype(int)
    pol = pd.read_csv(polfile, dtype={"state_fips": str})
    pol["st"] = pol.state_fips.astype(int)
    pol = pol.set_index("st").reindex(s.index)
    assert pol.state.notna().all(), "states without policy rows"
    eff = {k: pd.to_datetime(pol[c], errors="coerce") for k, c in POL.items()}
    sysd = None
    if sysfile is not None:
        sysd = pd.read_csv(sysfile).set_index("st").system.reindex(s.index)
        assert sysd.notna().all(), "states without a death-investigation system"
    w = (s.py / s.py.mean()).to_numpy()
    rows = []
    for b in (1, 9):
        p = panel(d77, b)

        def rate(st, y0, y1):
            k = p.loc[(st, slice(y0, y1)), :]
            return k.y.sum() / k["pop"].sum() * 1e5

        windows = [("2014-2020 pooled", lambda st, Y: (2014, 2020)), ("years 1 to 3 after the arrival year", lambda st, Y: (Y + 1, Y + 3))]
        for lab, win in windows:
            span = [win(st, Y) for st, Y in zip(s.index, s.Y)]
            lr = np.log([rate(st, y0, y1) for st, (y0, y1) in zip(s.index, span)])
            share = {}
            for k, e in eff.items():
                share[k] = np.array([np.mean([(not pd.isna(e[st])) and e[st] <= pd.Timestamp(yy, 7, 1) for yy in range(y0, y1 + 1)]) for st, (y0, y1) in zip(s.index, span)])
            P = [share[k] for k in POL]
            arr = s.arrival.to_numpy()
            r_a, b_a = wls(lr, [arr], w)
            r_p, b_p = wls(lr, P, w)
            r_ap, b_ap = wls(lr, [arr] + P, w)
            rows.append(dict(window=lab, hidden=b, model="arrival alone", r2=r_a, arrival_rr_per_year_earlier=np.exp(-b_a[0])))
            rows.append(dict(window=lab, hidden=b, model="four policies alone", r2=r_p, arrival_rr_per_year_earlier=np.nan))
            rows.append(dict(window=lab, hidden=b, model="arrival and four policies", r2=r_ap, arrival_rr_per_year_earlier=np.exp(-b_ap[0]),
                             added_by_arrival=r_ap - r_p, **{f"coef {k}": v for k, v in zip(POL, b_ap[1:])}))
            for k in POL:
                r_k, _ = wls(lr, [share[k]], w)
                r_ak, b_ak = wls(lr, [arr, share[k]], w)
                rows.append(dict(window=lab, hidden=b, model=f"{k} alone", r2=r_k))
                rows.append(dict(window=lab, hidden=b, model=f"arrival and {k}", r2=r_ak, arrival_rr_per_year_earlier=np.exp(-b_ak[0]), added_by_arrival=r_ak - r_k))
            if sysd is not None:
                D = [(sysd == c).astype(float).to_numpy() for c in ("state_me", "county_me", "mixed")]
                r_s, _ = wls(lr, D, w)
                r_as, b_as = wls(lr, [arr] + D, w)
                r_all, b_all = wls(lr, [arr] + P + D, w)
                r_pd, _ = wls(lr, P + D, w)
                rows.append(dict(window=lab, hidden=b, model="death-investigation system alone", r2=r_s))
                rows.append(dict(window=lab, hidden=b, model="arrival and death-investigation system", r2=r_as, arrival_rr_per_year_earlier=np.exp(-b_as[0]), added_by_arrival=r_as - r_s))
                rows.append(dict(window=lab, hidden=b, model="arrival, four policies and death-investigation system", r2=r_all,
                                 arrival_rr_per_year_earlier=np.exp(-b_all[0]), added_by_arrival=r_all - r_pd))
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    print(r[["window", "hidden", "model", "r2", "arrival_rr_per_year_earlier", "added_by_arrival"]].round(3).to_string(index=False))
    # correlation of each policy with arrival, pooled window: the premise of the check
    print({k: round(float(np.corrcoef(s.arrival, [pd.Timestamp(2020, 7, 1) >= e[st] if not pd.isna(e[st]) else False for st in s.index])[0, 1]), 2) for k, e in eff.items()})


if __name__ == "__main__":
    main()
