"""Extract DEA Domestic Monitor average purity and price by city, 1997-2000, from report DEA-02025, Tables 2 and 3.

These cover all origins together. Output: out/dmp_city_1997_2000.csv.
Usage: python3 -I code/14_dmp_1997_2000.py <02025.pdf> <out dir>
"""
import csv
import pathlib
import re
import subprocess
import sys


def main(pdf, out):
    text = subprocess.run(["/opt/homebrew/bin/pdftotext", "-layout", pdf, "-"], capture_output=True, text=True, errors="replace").stdout
    lines = text.split("\n")
    rows = []
    for table, measure in (("TABLE 2", "purity_pct"), ("TABLE 3", "price_usd_per_mg_pure")):
        starts = [i for i, x in enumerate(lines) if x.strip() == table]
        i = starts[-1]
        n = 0
        for x in lines[i + 1:i + 60]:
            m = re.match(r"\s*([A-Z][A-Za-z.,' ]+?)\s{2,}(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", x)
            if not m:
                continue
            vals = [v.replace("$", "").replace("%", "") for v in m.groups()[1:]]
            if m[1] == "City" or not any(re.fullmatch(r"\d+\.?\d*", v) for v in vals):
                continue
            if m[1].startswith("Metropolitan"):
                break  # the last row of the table
            n += 1
            for year, v in zip((1997, 1998, 1999, 2000), vals):
                if re.fullmatch(r"\d+\.?\d*", v):
                    rows.append((year, m[1].strip(), measure, float(v)))
        print(table, measure, n, "rows")
    with open(pathlib.Path(out) / "dmp_city_1997_2000.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("year city measure value".split())
        w.writerows(rows)
    print(len(rows), "values;", sorted({r[1] for r in rows}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
