"""Which of Scotland's 32 council areas enter the Scottish hardship gradient, and why any drop.

code/31_other_settings_distress.py keeps a council only if (1) the Annual Population Survey for 2005-2007 gives all five hardship measures
(the mean over the years present; a measure missing in all three years drops the council), (2) its name matches the NRS table, and, for each
period, (3) NRS gives a count and the council has at least one published rate, from which its population is implied. This script repeats
step (1) on a fresh public Nomis extract and, if the NRS workbook is given, steps (2) and (3), and prints the councils lost at each step.

Nomis extract (public API, no login):
  https://www.nomisweb.co.uk/api/v01/dataset/NM_17_5.data.csv?geography=TYPE432&date=2005-12,2006-12,2007-12&variable=45,84,344,290,1496&measures=20599&select=date_name,geography_name,geography_code,variable,variable_name,obs_value

  python -I code/59_scotland_councils.py <aps csv> [<NRS drug-related deaths workbook with Table_C4>]
"""
import sys

import pandas as pd

VARS = {45: "employment rate", 84: "unemployment rate", 344: "no qualifications", 290: "NVQ4+", 1496: "long-term sick among the inactive"}
FIX = {"Edinburgh, City of": "City of Edinburgh", "Eilean Siar": "Na h-Eileanan Siar", "Na h-Eileanan an Iar": "Na h-Eileanan Siar", "Glasgow": "Glasgow City",
       "Dundee": "Dundee City", "Aberdeen": "Aberdeen City"}


def main(aps_csv, nrs=None):
    a = pd.read_csv(aps_csv)
    a.columns = [c.upper() for c in a.columns]
    s = a[a.GEOGRAPHY_CODE.str.startswith("S12")]
    names = s.drop_duplicates("GEOGRAPHY_CODE").set_index("GEOGRAPHY_CODE").GEOGRAPHY_NAME
    wide = s.pivot_table(index="GEOGRAPHY_CODE", columns="VARIABLE", values="OBS_VALUE", aggfunc="mean").reindex(columns=list(VARS))
    print("Scottish council areas in the APS extract:", len(wide))
    missing = wide[wide.isna().any(axis=1)]
    for code, row in missing.iterrows():
        print("  step 1 drops", code, names[code], "- missing:", ", ".join(VARS[v] for v in row.index[row.isna()]))
    kept = wide.dropna()
    print("councils with all five measures:", len(kept))
    if nrs:
        import openpyxl
        ws = openpyxl.load_workbook(nrs, read_only=True, data_only=True)["Table_C4"]
        rows = list(ws.iter_rows(values_only=True))
        h = next(i for i, r in enumerate(rows) if r[0] == "Council area")
        c = pd.DataFrame([r[:6] for r in rows[h + 1:] if r[0]], columns=["area", "period", "rate", "lo", "hi", "n"])
        c["area"] = c.area.str.strip()
        c["rate"] = pd.to_numeric(c.rate, errors="coerce")
        c["n"] = pd.to_numeric(c.n, errors="coerce")
        c["period"] = c.period.astype(str).str.replace(" ", "")
        k = [FIX.get(n, n) for n in names.reindex(kept.index).str.replace(" & ", " and ").str.strip()]
        unmatched = sorted(set(k) - set(c.area))
        print("step 2, names not in the NRS table:", unmatched)
        has_rate = set(c[c.rate > 0].area)
        print("step 3, councils with no published rate in any period:", sorted(set(k) - has_rate - set(unmatched)))
        for p in ("2000-2004", "2005-2009", "2010-2014", "2015-2019", "2020-2024"):
            cp = c[c.period == p].set_index("area")
            ok = [n for n in k if n in cp.index and pd.notna(cp.n.get(n)) and n in has_rate]
            no_rate = [n for n in k if n in cp.index and pd.isna(cp.rate.get(n))]
            print(f"  {p}: {len(ok)} councils enter the count model (code/31); {len(k) - len(no_rate)} have a published rate "
                  f"(code/39's unit-size ladder needs one); without a rate: {no_rate}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
