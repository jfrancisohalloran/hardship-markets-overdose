"""Extract DEA Domestic Monitor Program exhibits by city and origin, 2000-2003, the years before fentanyl.

Input: DEA-03057 (2002 report; 2000 and 2001 appendices) and DEA-04064 (2003 report; 2001 and 2002 appendices),
from the Internet Archive's copies of dea.gov. Each table's exhibit counts are checked against its printed Total,
and 2001, which both reports print, is compared between them.
Output: out/dmp_city_origin_2000_2003.csv and out/dmp_city_share_2000_2003.csv.

Usage: python3 -I code/11_dmp_2000_2003.py <dir holding 03057.pdf and 04064.pdf> <out dir>
"""
import collections
import csv
import html
import pathlib
import re
import subprocess
import sys

NUM = re.compile(r"\$?\.?[\d,]*\.?\d+%?")  # the optional dot admits DEA's misprint "$.1.72" (Atlanta, 2001)
ORIGINS = ["SEA", "SWA", "SA", "MEX"]


def pages(pdf):
    xml = subprocess.run(["/opt/homebrew/bin/pdftotext", "-bbox", str(pdf), "-"], capture_output=True, text=True,
                         errors="replace").stdout
    for n, body in enumerate(re.findall(r"<page[^>]*>(.*?)</page>", xml, re.S), 1):
        yield n, sorted((float(b), float(a), html.unescape(t)) for a, b, t in
                        re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)"[^>]*>(.*?)</word>', body))


def rows_of(words):
    rows, cur, last = [], [], None
    for y, x, t in words:
        if last is not None and y - last > 4:
            rows.append(sorted(cur))
            cur = []
        cur.append((x, t))
        last = y
    return rows + [sorted(cur)]


def table(words):
    """Return the year, the Number column centres, and rows from a page holding an origin table."""
    text = " ".join(w[2] for w in words)
    m = re.search(r"January 1 to December 31, (\d{4})", text)
    if not m or "South American" not in text or "Total" not in text:
        return None
    year = int(m[1])
    region, recs, total = None, [], None
    for r in rows_of(words):
        tokens = [t for _, t in r]
        if any(t in tokens for t in ("East", "West", "EAST", "WEST")) and not any(NUM.fullmatch(t) for t in tokens):
            region = next(t for t in tokens if t in ("East", "West", "EAST", "WEST")).upper()
            continue
        name, vals = [], []
        for x, t in r:
            if NUM.fullmatch(t):
                vals.append((x, t))
            elif not vals:
                name.append(t)
        label = " ".join(name)
        if not vals or len(vals) % 3 or not re.fullmatch(r"[A-Z][A-Za-z.,' ]{2,}", label):
            continue
        triples = [(vals[i][0], int(vals[i][1].replace(",", "")), vals[i + 1][1], vals[i + 2][1]) for i in range(0, len(vals), 3)]
        if label == "Total":
            total = triples
        else:
            recs.append((region, label, triples))
    return (year, recs, total) if total else None


def main(src, out):
    src, out = pathlib.Path(src), pathlib.Path(out)
    found = {}
    for name in ("04064.pdf", "03057.pdf"):
        for n, words in pages(src / name):
            t = table(words)
            if not t:
                continue
            year, recs, total = t
            centres = [c[0] for c in total]
            if len(total) != len(ORIGINS):
                print(f"{name} p{n} {year}: Total has {len(total)} columns, skipped")
                continue
            sums, rows = collections.Counter(), []
            for region, city, triples in recs:
                for x, k, purity, price in triples:
                    o = ORIGINS[min(range(4), key=lambda i: abs(centres[i] - x))]
                    sums[o] += k
                    rows.append((year, name, n, region, city, o, k, purity, price))
            check = " ".join(f"{o} {sums[o]}/{c[1]}{'' if sums[o] == c[1] else ' MISMATCH'}" for o, c in zip(ORIGINS, total))
            print(f"{name} p{n} {year} cities={len(recs)}: {check}")
            found.setdefault(year, []).append((name, rows, all(sums[o] == c[1] for o, c in zip(ORIGINS, total))))
    final = []
    for year, versions in sorted(found.items()):
        versions.sort(key=lambda v: not v[2])  # a table whose counts match its printed Total comes first
        print(f"{year}: using {versions[0][0]}, totals {'match' if versions[0][2] else 'DO NOT MATCH'}")
        final += versions[0][1]
        if len(versions) > 1:
            key = lambda rs: sorted((r[4], r[5], r[6]) for r in rs)
            same = key(versions[0][1]) == key(versions[1][1])
            print(f"{year}: printed in both reports; exhibit counts {'agree' if same else 'DIFFER'}")
    with open(out / "dmp_city_origin_2000_2003.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("year source page region city origin exhibits purity price_per_mg_pure".split())
        w.writerows(final)
    # Appendix tables print no region, so a city takes the region the report gives it elsewhere.
    regions = {r[4]: r[3] for r in final if r[3]}
    agg = collections.defaultdict(collections.Counter)
    for year, _, _, region, city, o, k, _, _ in final:
        key = (regions.get(city, "UNKNOWN"), city)
        agg[key][o] += k
        agg[key]["years" + str(year)] = 1
    with open(out / "dmp_city_share_2000_2003.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("region city years exhibits sa mex swa sea sa_share".split())
        for (region, city), c in sorted(agg.items()):
            n = sum(c[o] for o in ORIGINS)
            w.writerow((region, city, sum(1 for k in c if k.startswith("years")), n, c["SA"], c["MEX"], c["SWA"], c["SEA"], f"{c['SA'] / n:.3f}"))
    for region, city in sorted(agg):
        c = agg[(region, city)]
        print(f"{region:5s}{city:18s} n={sum(c[o] for o in ORIGINS):4d} SA={c['SA'] / sum(c[o] for o in ORIGINS):.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
