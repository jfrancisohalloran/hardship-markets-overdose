"""Descriptive items beside the tests of code/19. No test here changes the reading.

Across the 22 catchments: mean distress, market score and pooled death rate at suppression bounds 1 and 9, by population-weighted mean and Spearman correlation.
Residual Moran's I, with the companion study's queen neighbours, from models with state effects, catchment effects, and neither. Output is aggregate only; catchment rates pool thousands of county-years.

Usage: python code/21_market_distress_descriptive.py <companion out folder> <companion data folder> <out csv>
"""
import csv
import importlib.util
import pathlib
import sys

import numpy as np
from scipy import stats

spec = importlib.util.spec_from_file_location("mdt", pathlib.Path(__file__).resolve().parent / "19_market_distress_test.py")
mdt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdt)


def moran(r, pairs):
    z_ = r - r.mean()
    a, b = pairs[:, 0], pairs[:, 1]
    return float(len(r) / len(a) * np.sum(z_[a] * z_[b]) / np.sum(z_ ** 2))


def main():
    onea, data, out = sys.argv[1:4]
    d = mdt.load_inputs(onea)
    y, py = mdt.read_deaths(data, d["fips"])
    off = np.log(py)
    idx = {f: i for i, f in enumerate(d["fips"])}
    with open(pathlib.Path(onea) / "neighbours_queen.csv", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        pairs = np.array([(idx[a.zfill(5)], idx[b.zfill(5)]) for a, b in rd if a.zfill(5) in idx and b.zfill(5) in idx])
    same = np.mean(d["state_i"][pairs[:, 0]] == d["state_i"][pairs[:, 1]])
    print("neighbour pairs", len(pairs), "; same state", round(float(same), 3))
    rows = []
    k = 22
    pm = np.bincount(d["city_i"], py, k)
    distress = np.bincount(d["city_i"], d["distress"] * py, k) / pm
    for b in (1, 9):
        rate = np.bincount(d["city_i"], y[b], k) / pm
        rows.append(dict(item="catchments_spearman_rate_score", bound=b, value=round(float(stats.spearmanr(rate, d["score_city"])[0]), 3)))
        rows.append(dict(item="catchments_spearman_rate_distress", bound=b, value=round(float(stats.spearmanr(rate, distress)[0]), 3)))
        ctl = mdt.controls(d, d["time"])
        Xd = np.column_stack([d["distress"], ctl])
        for name, g, n in (("none", np.zeros(len(d["fips"]), dtype=int), 1), ("state", d["state_i"], d["state_i"].max() + 1), ("catchment", d["city_i"], k)):
            _, mu, _ = mdt.fit(y[b], off, Xd, g, None, n)
            rows.append(dict(item=f"moran_residuals_{name}", bound=b, value=round(moran((y[b] - mu) / np.sqrt(mu), pairs), 3)))
    rows.append(dict(item="catchments_spearman_score_distress", bound="", value=round(float(stats.spearmanr(d["score_city"], distress)[0]), 3)))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "bound", "value"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
