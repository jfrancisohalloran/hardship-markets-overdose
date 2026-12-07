"""Assign each county to its nearest sampled heroin market city by road travel time, and carry the city's 2000-2003 measures.

Runs on a cluster (a public road network and public report tables; no mortality). Inputs: the companion study's network.npz, its county list, and
out/market_city_2000_2003.csv. Each city maps to the county holding its centre. Purity and price are small-sample city averages.
Output: county_market.csv (county, state, nearest city, hours, measures).

Usage: python -I 17_county_market.py <network.npz> <market_city csv> <out csv>
"""
import csv
import sys

import numpy as np

CITY_FIPS = {"ATLANTA": "13121", "BALTIMORE": "24510", "BOSTON": "25025", "CHICAGO": "17031", "DALLAS": "48113", "DENVER": "08031",
             "DETROIT": "26163", "EL PASO": "48141", "HOUSTON": "48201", "LOS ANGELES": "06037", "MIAMI": "12086", "NEW ORLEANS": "22071",
             "NEW YORK": "36061", "NEW YORK CITY": "36061", "NEWARK": "34013", "ORLANDO": "12095", "PHILADELPHIA": "42101", "PHOENIX": "04013",
             "RICHMOND": "51760", "SAN ANTONIO": "48029", "SAN DIEGO": "06073", "SAN FRANCISCO": "06075", "SAN JUAN": "", "SEATTLE": "53033",
             "ST. LOUIS": "29510", "WASHINGTON, DC": "11001"}


def main(npz, city_csv, out):
    z = np.load(npz, allow_pickle=True)
    print("keys", {k: z[k].shape for k in z.files})
    fips_key = next(k for k in z.files if "fips" in k.lower() or "geoid" in k.lower())
    mat_key = next(k for k in z.files if z[k].ndim == 2 and z[k].shape[0] == z[k].shape[1])
    fips = [str(int(x)).zfill(5) if not isinstance(x, str) else x.zfill(5) for x in z[fips_key]]
    T = z[mat_key]
    idx = {f: i for i, f in enumerate(fips)}
    print("matrix", mat_key, T.shape, "median", float(np.nanmedian(T)), "max", float(np.nanmax(T[np.isfinite(T)])))
    cities = list(csv.DictReader(open(city_csv)))
    use, missing = [], []
    for c in cities:
        f = CITY_FIPS.get(c["city"].upper(), "")
        (use if f in idx else missing).append(c | {"fips": f})
    print("cities used", len(use), "not on the network", [m["city"] for m in missing])
    cols = np.array([idx[c["fips"]] for c in use])
    D = T[:, cols]
    D = np.where(np.isfinite(D), D, np.inf)
    near = D.argmin(axis=1)
    hours = D[np.arange(len(fips)), near]
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("fips state nearest_city time_units region sa_share purity_pct price_usd_per_mg_pure".split())
        for i, fp in enumerate(fips):
            c = use[near[i]]
            w.writerow((fp, fp[:2], c["city"], round(float(hours[i]), 3), c["region"], c["sa_share"], c["purity_pct"], c["price_usd_per_mg_pure"]))
    states = {}
    for i, fp in enumerate(fips):
        states.setdefault(fp[:2], set()).add(use[near[i]]["city"])
    n = [len(v) for v in states.values()]
    print("counties", len(fips), "states", len(states), "states with 2+ market cities", sum(x > 1 for x in n), "max", max(n))
    print("median and 95th pct time", float(np.median(hours)), float(np.percentile(hours, 95)))
    # Nearest-city assignment only carries information if near cities resemble each other.
    C = np.array(T[np.ix_(cols, cols)], dtype=float)
    np.fill_diagonal(C, np.inf)
    nb = C.argmin(axis=1)
    for k in ("purity_pct", "price_usd_per_mg_pure", "sa_share"):
        v = np.array([float(c[k]) for c in use])
        print(k, "correlation with nearest other city", round(float(np.corrcoef(v, v[nb])[0, 1]), 3))
        e = np.array([c["region"] == "EAST" for c in use])
        print(k, "same, within east", round(float(np.corrcoef(v[e], v[nb][e])[0, 1]), 3), "n", int(e.sum()))
    print("nearest other", [(use[i]["city"], use[nb[i]]["city"], round(float(C[i, nb[i]]))) for i in range(len(use))])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
