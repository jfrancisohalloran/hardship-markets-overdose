"""Post-hoc: which parts of the distress index carry its relation with deaths?

The model of code/19 (catchment effects, same controls, deaths pooled 2010-2021), with the six parts of econ_distress: poverty, income relative to the state, public assistance, no
bachelor's degree, not working, work disability. Reports each part alone; all together; and each part's Shapley share of the deviance that the parts explain beyond the controls,
with a 90% interval from resampling states. Run at suppression bounds 1 and 9, for all overdose and synthetic-opioid deaths. Output is aggregate only.

Usage: python code/22_distress_components.py <companion out folder> <companion data folder> <out csv>
"""
import csv
import importlib.util
import itertools
import math
import pathlib
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("mdt", pathlib.Path(__file__).resolve().parent / "19_market_distress_test.py")
mdt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdt)
PARTS = ["pov", "inc_ratio", "pubassist", "nodegree", "notworking", "workdis"]
LABEL = {"pov": "poverty", "inc_ratio": "income_relative_to_state", "pubassist": "public_assistance", "nodegree": "no_bachelors_degree", "notworking": "not_working", "workdis": "work_disability"}


def deviance(y, mu):
    pos = y > 0
    return 2 * (np.sum(y[pos] * np.log(y[pos] / mu[pos])) - np.sum(y - mu))


def shapley(y, off, Z, ctl, g, k):
    """Each part's share of the deviance all six explain beyond the controls, over all 64 subsets."""
    n = Z.shape[1]
    dev = {}
    for r in range(n + 1):
        for s in itertools.combinations(range(n), r):
            X = np.column_stack([Z[:, list(s)], ctl]) if s else ctl
            _, mu, _ = mdt.fit(y, off, X, g, None, k, iters=12)
            dev[s] = deviance(y, mu)
    full = dev[()] - dev[tuple(range(n))]
    phi = np.zeros(n)
    for j in range(n):
        rest = [i for i in range(n) if i != j]
        for r in range(n):
            for s in itertools.combinations(rest, r):
                w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                phi[j] += w * (dev[s] - dev[tuple(sorted(s + (j,)))])
    return phi / full, full


def main():
    onea, data, out = sys.argv[1:4]
    d = mdt.load_inputs(onea)
    with open(pathlib.Path(onea) / "county_analysis.csv", newline="") as f:
        ca = {r["fips"].zfill(5): r for r in csv.DictReader(f)}
    Z = np.column_stack([mdt.z(np.array([float(ca[x][p]) for x in d["fips"]])) for p in PARTS])
    print("correlations among parts:\n", np.round(np.corrcoef(Z.T), 2))
    Zw = np.linalg.eigh(np.corrcoef(Z.T))[1][:, -1]
    Zw = Zw * np.sign(Zw.sum())
    print("index weights:", dict(zip(PARTS, np.round(Zw, 3))))
    ctl = mdt.controls(d, d["time"])
    g, k, cl = d["city_i"], 22, d["state_i"]
    boots = mdt.boot_indices(d, 199, mdt.SEED + 10)
    rows = []
    for outcome, files in (("all_overdose", mdt.MAIN_FILES), ("synthetic_t404", mdt.SYNTH_FILES)):
        y, py = mdt.read_deaths(data, d["fips"], files)
        off = np.log(py)
        for b in (1, 9):
            bj, _, sej = mdt.fit(y[b], off, np.column_stack([Z, ctl]), g, cl, k)
            sh, full = shapley(y[b], off, Z, ctl, g, k)
            B = []
            for idx in boots:
                s_, _ = shapley(y[b][idx], off[idx], Z[idx], ctl[idx], g[idx], k)
                B.append(s_)
            B = np.array(B)
            for j, p in enumerate(PARTS):
                ba, _, sea = mdt.fit(y[b], off, np.column_stack([Z[:, j], ctl]), g, cl, k)
                rows.append(dict(outcome=outcome, bound=b, part=LABEL[p], alone=round(float(ba[0]), 3), alone_se=round(float(sea[0]), 3), joint=round(float(bj[j]), 3), joint_se=round(float(sej[j]), 3),
                                 shapley=round(float(sh[j]), 3), shapley_lo=round(float(np.percentile(B[:, j], 5)), 3), shapley_hi=round(float(np.percentile(B[:, j], 95)), 3), deviance_all_six=round(float(full), 1)))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["outcome"], r["bound"], r["part"].ljust(26), "alone", r["alone"], "joint", r["joint"], f'({r["joint_se"]})', "share", r["shapley"], f'[{r["shapley_lo"]},{r["shapley_hi"]}]')


if __name__ == "__main__":
    main()
