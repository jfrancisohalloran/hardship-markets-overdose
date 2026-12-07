"""Which counties the 3,055-county frame leaves out, and how poor they were in 2000.

The frame is the shared county base (root code/01_build_county.py, as committed in companion/out/county_base.csv): counties in the
48 contiguous states and the District of Columbia with at least 1,000 non-Hispanic white residents in the 2000 census and with the NCHS
modelled rate, the 2003 urban code and the ERS economic-dependence code. The economic distress index is built on the kept counties only,
so the dropped counties are compared on SAIPE 2000 poverty, the index's poverty item, from the public SAIPE file
  https://www2.census.gov/programs-surveys/saipe/datasets/2000/2000-state-and-county/est00all.dat
Output holds no deaths.

  python -I code/60_dropped_counties.py <est00all.dat> <county_base.csv>
"""
import csv
import sys
from collections import Counter

ST = {1: "AL", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL", 13: "GA", 16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS",
      21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ",
      35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT",
      50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY"}


def saipe(path):
    """{fips: (poverty count, poverty %, implied population)} for counties of the 48 states and DC."""
    out = {}
    for line in open(path, encoding="latin-1"):
        st, co = int(line[0:2]), int(line[3:6])
        if st not in ST or co == 0 and st != 11:
            continue
        if st == 11 and co == 0:
            continue
        n, pct = float(line[7:15]), float(line[34:38])
        out[st * 1000 + co] = (n, pct, n / pct * 100 if pct else float("nan"))
    return out


def main(saipe_path, base_path):
    u = saipe(saipe_path)
    kept = {int(r["fips"]) for r in csv.DictReader(open(base_path))}
    dropped = sorted(set(u) - kept)
    extra = sorted(kept - set(u))
    print("counties in SAIPE 2000, 48 states and DC:", len(u), "| in the frame:", len(kept), "| dropped:", len(dropped), "| in frame, not in SAIPE:", extra)
    print("dropped by state:", dict(Counter(ST[f // 1000] for f in dropped).most_common()))
    # 2026-11-19, from a check of the public NCHS file (rpvx-m2md): NCHS reports Adams, Boulder, Broomfield, Jefferson
    # and Weld, Colorado, as one unit under 08013, and has no rows for Bedford city (51515) or Clifton Forge city (51560), Virginia, which
    # later merged into their counties. code/01 drops counties without an NCHS rate, so these drop for the outcome file, not the rule.
    nchs_missing = [f for f in dropped if f in (8001, 8059, 8123, 51515, 51560)]
    # the 'population' printed here is SAIPE's poverty count over its rounded rate, an implied poverty universe, not the census count
    # (2000 census: Adams 363,857, Jefferson 527,056, Weld 180,936, 1,071,849 together)
    print("dropped because NCHS reports no separate rate:", [(f, round(u[f][2])) for f in nchs_missing], "| Clifton Forge (51560) in SAIPE 2000:", 51560 in u)
    rest = [f for f in dropped if f not in nchs_missing]
    for lab, s in (("kept", [f for f in u if f in kept]), ("dropped", dropped), ("dropped, other than the NCHS gaps", rest)):
        pct = [u[f][1] for f in s]
        pop = [u[f][2] for f in s]
        poor = [u[f][0] for f in s]
        print(f"{lab}: n {len(s)}, mean poverty {sum(pct) / len(pct):.1f}%, population-weighted {100 * sum(poor) / sum(pop):.1f}%, "
              f"median population {sorted(pop)[len(pop) // 2]:,.0f}, total population {sum(pop):,.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
