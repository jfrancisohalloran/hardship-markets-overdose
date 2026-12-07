"""Build one city, origin and year panel of heroin exhibits, purity and price from DEA Domestic Monitor reports.

Years: 2000-2003, 2009-2011, 2013-2016. Column order comes from each page's own header, and each table's exhibit counts are
checked against its printed Total. Prices are nominal dollars per milligram pure, as printed.
Inputs are in <raw dir>; the 2011 report is marked For Official Use Only, so the PDF and this output stay out of git.
Output: out/dmp_panel.csv, out/dmp_panel_checks.csv.

Usage: python3 -I code/12_dmp_panel.py <raw dir> <out dir>
"""
import csv
import html
import pathlib
import re
import subprocess
import sys

NUM = re.compile(r"\$?\.?[\d,]*\.?\d+%?")  # the optional dot admits DEA's misprint "$.1.72" (Atlanta, 2001)
OLD = ["SWA", "SA", "MEX", "SEA"]
Y03 = ["SEA", "SWA", "SA", "MEX"]
MX = ["MEX", "MEX/T", "MEX/BP", "MEX-SA"]
OT = ["SWA", "SA", "INC-SA"]
# report, page or None (find by year), year, columns; the first listed table for a year is the one used
TABLES = [("03057.pdf", 22, 2000, Y03), ("04064.pdf", 24, 2001, Y03), ("04064.pdf", 25, 2002, Y03), ("04064.pdf", 15, 2003, Y03),
          ("DEA-HeroinDMP-2011.pdf", None, 2009, OLD), ("DEA-HeroinDMP-2011.pdf", None, 2010, OLD), ("DEA-HeroinDMP-2011.pdf", None, 2011, OLD),
          ("hdmp_2015.pdf", 32, 2013, ["SWA", "SA", "MEX", "ALLEGED-MEX-WHITE"]), ("hdmp_2015.pdf", 30, 2014, MX), ("hdmp_2015.pdf", 31, 2014, OT),
          ("hdmp_2016.pdf", 27, 2015, MX), ("hdmp_2016.pdf", 28, 2015, OT), ("hdmp_2016.pdf", 21, 2016, MX), ("hdmp_2016.pdf", 22, 2016, OT)]
ALIASES = {"NEW YORK CITY": "NEW YORK", "WASHINGTON, D.C.": "WASHINGTON, DC", "WASHINGTON D.C.": "WASHINGTON, DC", "ST LOUIS": "ST. LOUIS"}


def load(pdf):
    xml = subprocess.run(["/opt/homebrew/bin/pdftotext", "-bbox", str(pdf), "-"], capture_output=True, text=True, errors="replace").stdout
    return [sorted((float(b), float(a), html.unescape(t)) for a, b, t in re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)"[^>]*>(.*?)</word>', body))
            for body in re.findall(r"<page[^>]*>(.*?)</page>", xml, re.S)]


def rows_of(words):
    """Group words into lines, closing a line at a vertical gap, then recover lines DEA's overprinted footers merged."""
    rows, cur, last = [], [], None
    for y, x, t in words:
        if last is not None and y - last > 3.5:
            rows.append(sorted(cur))
            cur = []
        cur.append((x, t))
        last = y
    return rows + [sorted(cur)]


def num(t):
    t = t.replace("$.", "$").replace("$", "").replace("%", "").replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def triples_of(vals):
    """Split a row's numbers into exhibits, purity and price by position, since a cell can print a count alone."""
    out, i = [], 0
    while i < len(vals):
        x0 = vals[i][0]
        group = [vals[i]]
        i += 1
        while i < len(vals) and len(group) < 3 and vals[i][0] - x0 < 100:
            group.append(vals[i])
            i += 1
        out.append((x0, int(float(group[0][1].replace(",", "").replace("$", "").replace("%", ""))),
                    group[1][1] if len(group) > 1 else "", group[2][1] if len(group) > 2 else ""))
    return out


def parse(words, cols):
    region, recs, total, dropped, pending = None, [], None, [], ""
    for r in rows_of(words):
        tokens = [t for _, t in r]
        hit = [t for t in tokens if t in ("East", "West", "EAST", "WEST")]
        if hit and not any(NUM.fullmatch(t) for t in tokens):
            region = hit[0].upper()
            continue
        name, vals = [], []
        for x, t in r:
            if NUM.fullmatch(t):
                vals.append((x, t))
            elif not vals:
                name.append(t)
        label = " ".join(name).upper()
        if not vals:
            pending = label if label.endswith(",") else ""  # a name wrapped over two lines, such as "Washington, / DC"
            continue
        if pending and label in ("", "DC", "D.C."):
            label = "WASHINGTON, DC"
        pending = ""
        if not re.fullmatch(r"[A-Z][A-Z.,' ]{2,}", label):
            dropped.append(label or str(vals[0][1]))
            continue
        triples = triples_of(vals)
        if label == "TOTAL":
            total = triples
        else:
            recs.append((region, ALIASES.get(label, label), triples))
    return recs, total, dropped


def header_centres(words, cols):
    """Column positions from the page header, for a Total row that leaves out an empty column."""
    keys = {"SWA": "Southwest", "SA": "South", "MEX": "Mexican", "SEA": "Southeast"}
    return [next(x for _, x, t in words if t == keys[c]) for c in cols]


def main(raw, out):
    raw, out = pathlib.Path(raw), pathlib.Path(out)
    panel, checks = [], []
    cache = {}
    for name, page, year, cols in TABLES:
        pages = cache.setdefault(name, load(raw / name))
        if page is None:
            page = next(i for i, w in enumerate(pages, 1) if f"January 1 to December 31, {year}" in " ".join(x[2] for x in w)
                        or f"Purchased January 1 to December 31, {year}" in " ".join(x[2] for x in w))
        recs, total, dropped = parse(pages[page - 1], cols)
        if not total:
            print(f"{year} {name} p{page}: no TOTAL row")
            continue
        if len(total) == len(cols):
            centres = [t[0] for t in total]
            printed = dict(zip(cols, (t[1] for t in total)))
        else:
            centres = header_centres(pages[page - 1], cols)
            printed = dict.fromkeys(cols, 0)
            for t in total:
                printed[cols[min(range(len(cols)), key=lambda i: abs(centres[i] - t[0]))]] = t[1]
        sums = dict.fromkeys(cols, 0)
        for region, city, triples in recs:
            for x, n, purity, price in triples:
                o = cols[min(range(len(cols)), key=lambda i: abs(centres[i] - x))]
                sums[o] += n
                panel.append((year, region or "", city, o, n, num(purity), num(price), name, page))
        for o in cols:
            checks.append((year, name, page, o, sums[o], printed[o], sums[o] - printed[o]))
        bad = [f"{o} {sums[o]}/{printed[o]}" for o in cols if sums[o] != printed[o]]
        print(f"{year} {name} p{page} cities={len(recs)} {'all columns match' if not bad else 'MISMATCH ' + ' '.join(bad)}{' dropped ' + ','.join(dropped) if dropped else ''}")
    with open(out / "dmp_panel.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("year region city origin exhibits purity_pct price_usd_per_mg_pure source page".split())
        w.writerows(panel)
    with open(out / "dmp_panel_checks.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("year source page origin parsed printed difference".split())
        w.writerows(checks)
    n = sum(1 for c in checks if c[6] == 0)
    print(f"{n} of {len(checks)} columns match their printed totals; {len(panel)} rows, {len({p[2] for p in panel})} cities, years {sorted({p[0] for p in panel})}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
