"""Build pre-fentanyl market measures by city, 2000-2003, from the DEA panel, and ask how much east and west explain them.

Pools the years because cells are small. Uses no mortality and none of the 2009-2011 tables. South American share stands in for
white powder, since these tables give origin, not form. Output: out/market_city_2000_2003.csv.

Usage: python3 -I code/16_market_city_measure.py <out dir>
"""
import collections
import csv
import pathlib
import statistics
import sys


def r2(values, groups):
    """Share of variance between cities that the east-west split explains."""
    mean = statistics.mean(values)
    total = sum((v - mean) ** 2 for v in values)
    by = collections.defaultdict(list)
    for v, g in zip(values, groups):
        by[g].append(v)
    between = sum(len(x) * (statistics.mean(x) - mean) ** 2 for x in by.values())
    return between / total if total else float("nan")


def main(out):
    out = pathlib.Path(out)
    rows = [r for r in csv.DictReader(open(out / "dmp_panel.csv")) if 2000 <= int(r["year"]) <= 2003]
    city, regions = collections.defaultdict(lambda: collections.Counter()), {}
    for r in rows:
        n = int(r["exhibits"])
        c = city[r["city"]]
        c["n"] += n
        c["sa"] += n * (r["origin"] == "SA")
        c["mex"] += n * (r["origin"] == "MEX")
        c["swa"] += n * (r["origin"] == "SWA")
        if r["purity_pct"]:
            c["pn"] += n
            c["p"] += n * float(r["purity_pct"])
        if r["price_usd_per_mg_pure"]:
            c["cn"] += n
            c["c"] += n * float(r["price_usd_per_mg_pure"])
        if r["region"]:
            regions[r["city"]] = r["region"]
    table = []
    for name, c in sorted(city.items()):
        if c["n"] < 30:
            continue  # too few exhibits across four years
        table.append((name, regions.get(name, ""), c["n"], round(c["sa"] / c["n"], 3), round(c["mex"] / c["n"], 3), round(c["swa"] / c["n"], 3),
                      round(c["p"] / c["pn"], 1), round(c["c"] / c["cn"], 2)))
    with open(out / "market_city_2000_2003.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("city region exhibits sa_share mex_share swa_share purity_pct price_usd_per_mg_pure".split())
        w.writerows(table)
    groups = [t[1] for t in table]
    print(len(table), "cities; unassigned region:", [t[0] for t in table if not t[1]])
    for label, i in (("South American share", 3), ("Southwest Asian share", 5), ("purity", 6), ("price per mg pure", 7)):
        v = [t[i] for t in table]
        print(f"{label}: east-west explains {r2(v, groups):.0%}; range {min(v)}-{max(v)}")
    east = [t for t in table if t[1] == "EAST"]
    for label, i in (("South American share", 3), ("purity", 6), ("price", 7)):
        v = [t[i] for t in east]
        print(f"within east, {label}: {min(v)} to {max(v)} over {len(v)} cities")


if __name__ == "__main__":
    main(sys.argv[1])
