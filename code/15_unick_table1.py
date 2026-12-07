"""Extract MSA means from Unick et al. 2014, Table 1: DEA observations, hospitals, purity and price, 1993-2008.

Each MSA has one mean across the years, so this is a cross-section. The figures are published summaries of restricted STRIDE data.
Output: out/unick_msa_means.csv. Usage: python3 -I code/15_unick_table1.py <Unick2014.pdf> <out dir>
"""
import csv
import pathlib
import re
import subprocess
import sys


def main(pdf, out):
    text = subprocess.run(["/opt/homebrew/bin/pdftotext", "-layout", "-f", "3", "-l", "3", pdf, "-"], capture_output=True, text=True, errors="replace").stdout
    lines = text.split("\n")
    head = next(x for x in lines if "City name" in x)
    print(re.sub(r"\s{2,}", " | ", head.strip())[:200])
    rows = []
    for x in lines:
        m = re.match(r"\s*([A-Z][A-Za-z. ]+?)\s{2,}(CMSA/MSA|PMSA|MSA|CMSA)?\s*(.*)$", x)
        if not m and "Whole sample" not in x:
            continue
        name = m[1].strip() if m else "Whole sample"
        vals = re.findall(r"[–-]|\$?[\d,]+\.?\d*", m[3] if m else x)
        if len(vals) < 4:
            continue
        rows.append([name, m[2] if m else ""] + [v.replace("$", "").replace(",", "").replace("–", "") for v in vals])
    width = max(len(r) for r in rows)
    with open(pathlib.Path(out) / "unick_msa_means.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["msa", "unit"] + [f"col{i}" for i in range(1, width - 1)])
        w.writerows(rows)
    print(len(rows), "rows, up to", width - 2, "value columns")
    for r in rows[:4]:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
