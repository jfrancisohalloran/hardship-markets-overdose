"""Extract annual retail heroin price and purity for major cities, 1981-2007, from Fries et al. (IDA, for ONDCP), Appendix C.

Tables C-5 (price per expected pure gram, constant 2007 dollars, for 0.1-1.0 g evaluated at 0.4 g) and C-6 (expected purity).
Both are model estimates from DEA's STRIDE data, with lower and upper bounds.
Output: out/ida_city_heroin.csv. Usage: python3 -I code/13_ida_city_heroin.py <price_purity07.pdf> <out dir>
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
    for table, measure in (("Table C-5.", "price_2007usd_per_pure_g"), ("Table C-6.", "expected_purity_pct")):
        i = next(n for n, x in enumerate(lines) if x.strip().startswith(table) and n > 3000)
        j = next(n for n, x in enumerate(lines) if n > i + 2 and re.match(r"\s*(Atlanta|Chicago)", x))
        cities = [c.strip() for c in re.split(r"\s{2,}", lines[j].strip()) if c.strip()]
        years = 0
        for x in lines[j + 1:j + 60]:
            m = re.match(r"\s*((?:19|20)\d\d)\s+(.*)", x)
            if not m:
                if years >= 27:
                    break
                continue
            vals = [float(v.replace("$", "").replace(",", "").replace("%", "")) for v in re.findall(r"\$?[\d,]+\.?\d*%?", m[2])]
            years += 1
            if len(vals) != 3 * len(cities):
                print(f"{table} {m[1]}: {len(vals)} values for {len(cities)} cities")
                continue
            for k, c in enumerate(cities):
                rows.append((int(m[1]), c, measure, vals[3 * k], vals[3 * k + 1], vals[3 * k + 2]))
        print(f"{table} cities {cities}, {years} years")
    with open(pathlib.Path(out) / "ida_city_heroin.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("year city measure lower estimate upper".split())
        w.writerows(rows)
    print(len(rows), "rows;", "lower <= estimate <= upper in", sum(r[3] <= r[4] <= r[5] for r in rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
