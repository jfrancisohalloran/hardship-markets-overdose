"""Extract city-by-origin tables from DEA Heroin Domestic Monitor Program reports, 2013-2016.

Input: the 2016 report (hdmp_2016.pdf, tables for 2016, 2015, 2014) and the 2015 report
(hdmp_2015.pdf, table for 2013), from the Internet Archive's copies of dea.gov. They are public.
Output: out/hdmp_city_origin.csv, out/hdmp_powder_share.csv, and a check of each table's exhibit
counts against its printed TOTAL row.

Usage: python3 -I code/10_hdmp_parse.py <dir holding the PDFs> <out dir>
"""
import collections
import csv
import html
import pathlib
import re
import subprocess
import sys

NUM = re.compile(r"\$?[\d,]*\.?\d+%?")
MEX = ["MEX", "MEX/T", "MEX/BP", "MEX-SA"]
OTHER = ["SWA", "SA", "INC-SA"]
Y2013 = ["SWA", "SA", "MEX", "ALLEGED-MEX-WHITE"]
TABLES = [("hdmp_2016.pdf", 21, 2016, MEX), ("hdmp_2016.pdf", 22, 2016, OTHER), ("hdmp_2016.pdf", 27, 2015, MEX),
          ("hdmp_2016.pdf", 28, 2015, OTHER), ("hdmp_2016.pdf", 29, 2014, MEX), ("hdmp_2016.pdf", 30, 2014, OTHER),
          ("hdmp_2015.pdf", 32, 2013, Y2013)]
# Forms DEA's labels imply: white powder origins against black tar. MEX and MEX/BP are neither.
POWDER = {"SA", "MEX-SA", "INC-SA", "ALLEGED-MEX-WHITE"}
TAR = {"MEX/T"}


def page_rows(pdf, page):
    xml = subprocess.run(["/opt/homebrew/bin/pdftotext", "-bbox", "-f", str(page), "-l", str(page), str(pdf), "-"],
                         capture_output=True, text=True, errors="replace").stdout
    words = sorted((float(b), float(a), html.unescape(t)) for a, b, t in
                   re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)"[^>]*>(.*?)</word>', xml))
    rows, cur, last = [], [], None
    for y, x, t in words:
        if last is not None and y - last > 4:
            rows.append(sorted(cur))
            cur = []
        cur.append((x, t))
        last = y
    return rows + [sorted(cur)]


def parse(pdf, page, cols):
    region, recs, total = None, [], None
    for r in page_rows(pdf, page):
        first = r[0][1].upper()
        if first in ("EAST", "WEST"):
            region = first
        name, vals = [], []
        for x, t in r:
            if NUM.fullmatch(t):
                vals.append((x, t))
            elif not vals:
                name.append(t)
        label = " ".join(name).upper()
        if not vals or len(vals) % 3 or not re.fullmatch(r"[A-Z][A-Z.,'\- ]{3,}", label):
            continue
        triples = [(vals[i][0], int(vals[i][1].replace(",", "")), vals[i + 1][1], vals[i + 2][1]) for i in range(0, len(vals), 3)]
        if label == "TOTAL":
            total = triples
        else:
            recs.append((region, label, triples))
    return recs, total, cols


def main(src, out):
    src, out = pathlib.Path(src), pathlib.Path(out)
    rows, counts = [], collections.defaultdict(lambda: [0, 0])
    for name, page, year, cols in TABLES:
        recs, total, cols = parse(src / name, page, cols)
        if not total or len(total) != len(cols):
            print(f"{year} p{page}: TOTAL row not usable ({len(total or [])} columns)")
            continue
        centres = [t[0] for t in total]
        sums = collections.Counter()
        for region, city, triples in recs:
            for x, n, purity, price in triples:
                c = min(range(len(cols)), key=lambda i: abs(centres[i] - x))
                sums[cols[c]] += n
                rows.append((year, name, page, region, city, cols[c], n, purity, price))
        check = " ".join(f"{c} {sums[c]}/{t[1]}{'' if sums[c] == t[1] else ' MISMATCH'}" for c, t in zip(cols, total))
        print(f"{year} p{page} cities={len(recs)}: {check}")
    with open(out / "hdmp_city_origin.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("year source page region city origin exhibits purity price".split())
        w.writerows(rows)
    for year, _, _, region, city, origin, n, _, _ in rows:
        k = (year, region, city)
        if origin in POWDER:
            counts[k][0] += n
        elif origin in TAR:
            counts[k][1] += n
    with open(out / "hdmp_powder_share.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("year region city powder tar powder_share".split())
        for (year, region, city), (p, t) in sorted(counts.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2])):
            w.writerow((year, region, city, p, t, f"{p / (p + t):.3f}" if p + t else ""))
    for year in (2013, 2014, 2015, 2016):
        for region in ("EAST", "WEST"):
            shares = sorted(p / (p + t) for (y, r, _), (p, t) in counts.items() if y == year and r == region and p + t)
            if shares:
                print(year, region, f"n={len(shares)} min={shares[0]:.2f} median={shares[len(shares) // 2]:.2f} max={shares[-1]:.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
