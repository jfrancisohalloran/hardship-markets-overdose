"""What Eurostat's "drug dependence" cause (TOXICO, ICD-10 F11-F16 and F18-F19) captures in each of
the 22 countries of the European analysis, against accidental poisoning (X40-X49, which also holds alcohol and other non-drug poisons).

Reads two JSON-stat files from Eurostat's public dissemination API (no login, no terms), dataset hlth_cd_asdr2, standardised death rate,
both sexes, all ages, one file per cause:
  https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/hlth_cd_asdr2?format=JSON&lang=EN&icd10=<CAUSE>&sex=T&age=TOTAL&unit=RT
Writes, per country (the national geo code): years with data in 2011-2023, the last such year, the mean TOXICO rate, the mean X40-X49 rate,
and TOXICO's share of the two together, all over the years both causes are reported. Rates are per 100,000 and hold no counts.

  python -I code/58_europe_outcome_shares.py <folder with nat_TOXICO.json and nat_X40-X49.json> <out csv> [<LaTeX table for the supplement>]
"""
import csv
import itertools
import json
import pathlib
import sys

COUNTRIES = ["AT", "BE", "BG", "CH", "CZ", "DE", "DK", "EL", "ES", "FI", "FR", "HU", "IE", "IT", "NL", "NO", "PL", "PT", "RO", "SE", "SK", "UK"]
YEARS = range(2011, 2024)


def read(path):
    """JSON-stat 2.0 to {(geo, year): value}."""
    j = json.loads(pathlib.Path(path).read_text())
    ids, size = j["id"], j["size"]
    cats = [sorted(j["dimension"][d]["category"]["index"].items(), key=lambda kv: kv[1]) for d in ids]
    out = {}
    for flat, combo in enumerate(itertools.product(*[[k for k, _ in c] for c in cats])):
        v = j["value"].get(str(flat))
        if v is None:
            continue
        rec = dict(zip(ids, combo))
        out[(rec["geo"], int(rec["time"]))] = float(v)
    assert len(list(itertools.product(*[range(s) for s in size]))) >= len(out)
    return out


def main(folder, out_csv):
    folder = pathlib.Path(folder)
    tox, acc = read(folder / "nat_TOXICO.json"), read(folder / "nat_X40-X49.json")
    rows = []
    for c in COUNTRIES:
        both = [y for y in YEARS if (c, y) in tox and (c, y) in acc]
        any_t = [y for y in YEARS if (c, y) in tox]
        if not both:
            rows.append(dict(country=c, years_both=0, first_year="", last_year="", toxico=" ", x40_x49="", toxico_share=""))
            continue
        t = sum(tox[(c, y)] for y in both) / len(both)
        a = sum(acc[(c, y)] for y in both) / len(both)
        rows.append(dict(country=c, years_both=len(both), first_year=min(both), last_year=max(any_t), toxico=round(t, 2), x40_x49=round(a, 2),
                         toxico_share=round(t / (t + a), 3) if t + a > 0 else ""))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    if tex_out:
        lines = [r"\begin{table}[!htbp]", r"\caption{Europe: what Eurostat's drug-dependence cause captures. Standardised death rates per 100,000, means over the years 2011--2023 that each country reports, for drug dependence (F11--F16, F18--F19) and accidental poisoning (X40--X49), and drug dependence's share of the two.}",
                 r"\label{tab:s_europe_outcome}", r"\centering\footnotesize", r"\begin{tabular}{lrrrrr}", r"\toprule",
                 r"Country & Years & Last year & Drug dependence & Accidental poisoning & Share (\%) \\", r"\midrule"]
        for r in rows:
            lines.append(f"{r['country']} & {r['years_both']} & {r['last_year']} & {r['toxico']:.2f} & {r['x40_x49']:.2f} & {100 * r['toxico_share']:.0f} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  r"\begin{flushleft}\footnotesize Eurostat hlth\_cd\_asdr2, both sexes, all ages, national rows, retrieved 2026-11-19 from the public dissemination API (\texttt{code/58\_europe\_outcome\_shares.py}). Accidental poisoning includes alcohol and other non-drug poisons and leaves out intentional and undetermined poisonings, so the share is a rough guide to how much of drug-induced mortality the drug-dependence cause holds in each country.\end{flushleft}",
                  r"\end{table}"]
        pathlib.Path(tex_out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    tex_out = sys.argv[3] if len(sys.argv) > 3 else None
    main(sys.argv[1], sys.argv[2])
