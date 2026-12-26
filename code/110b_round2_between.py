"""The states' heroin markets against their region, and arrival's
share at other spans, built as in code/54 and code/96. It feeds Table S64 through code/111.

 1. Is the eastern white-powder flag the same variable as east of the Mississippi? The list of eastern states is typed here by postal
    code and compared with the flag in the 49 units.
 2. At the fixed span (years 1 to 3 after each state's arrival year): R2 of the flag, of the nine Census divisions, and of both.
    The flag must reproduce code/54's .179 and +.36 before anything else is read.
 3. The South American share of DEA's heroin samples, 1998-2007 (code/96's reading of STRIDE), within
    the East and within the West. If market type and not region carries the 18%, the share should predict within each half.
 4. Arrival's share at other spans on the paper's dating: years 1, 1-2, 1-3, 2-4.

Population-weighted least squares of log rates on 48 states and DC, hidden state-year counts at 1 and at 9, as code/54. Writes R2,
slopes and counts of states only.

  python3.13 -I code/110b_round2_between.py <stride_records.csv.gz> <wonder_state_year_t404 dir> <out_h dir> <heroin_market_state.csv> <out csv>
"""
import pathlib
import sys

import numpy as np
import pandas as pd

FIPS = dict(AL=1, AK=2, AZ=4, AR=5, CA=6, CO=8, CT=9, DE=10, DC=11, FL=12, GA=13, HI=15, ID=16, IL=17, IN=18, IA=19, KS=20, KY=21, LA=22, ME=23, MD=24, MA=25,
            MI=26, MN=27, MS=28, MO=29, MT=30, NE=31, NV=32, NH=33, NJ=34, NM=35, NY=36, NC=37, ND=38, OH=39, OK=40, OR=41, PA=42, RI=44, SC=45, SD=46, TN=47,
            TX=48, UT=49, VT=50, VA=51, WA=53, WV=54, WI=55, WY=56)
EAST = "ME NH VT MA RI CT NY NJ PA DE MD DC VA WV NC SC GA FL AL MS TN KY OH IN IL MI WI".split()   # east of the Mississippi; MN and LA west
DIVISION = {"New England": "CT ME MA NH RI VT", "Middle Atlantic": "NJ NY PA", "East North Central": "IL IN MI OH WI", "West North Central": "IA KS MN MO NE ND SD",
            "South Atlantic": "DE DC FL GA MD NC SC VA WV", "East South Central": "AL KY MS TN", "West South Central": "AR LA OK TX",
            "Mountain": "AZ CO ID MT NV NM UT WY", "Pacific": "CA OR WA"}
ORIGIN = {"SA": "sa", "HMM": "mex", "HMT": "mex", "HMP": "mex", "HWA": "swa", "HWB": "swa", "HWC": "swa", "HWS": "swa", "HE4": "sea", "HES": "sea"}


def wls(y, X, w):
    X = np.column_stack([np.ones(len(y))] + list(X))
    b = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    e = y - X @ b
    m = np.average(y, weights=w)
    return 1 - (w * e ** 2).sum() / (w * (y - m) ** 2).sum(), b[1:]


stride, d77, outh, white_csv, out = sys.argv[1:6]
rows = []
east = {FIPS[s] for s in EAST}
div = {FIPS[s]: k for k, v in DIVISION.items() for s in v.split()}

s = pd.read_csv(stride, low_memory=False, usecols=["state", "year", "dr_broad", "signature"])
s = s[s.dr_broad.astype(str).str.lower().str.contains("heroin") & s.signature.notna()]
s["origin"] = s.signature.astype(str).str.strip().map(ORIGIN)
s["state"] = s.state.astype(str).str.strip().replace({"NB": "NE"})
k = s[s.year.between(1998, 2007) & s.origin.notna() & s.state.isin(FIPS)]
c = k.groupby("state").origin.agg(n="size", sa=lambda x: (x == "sa").sum())
c["share"] = c.sa / c.n
c.index = c.index.map(FIPS)

a = pd.read_csv(pathlib.Path(d77) / "wonder_t404_state_year_1999_2020.tsv", sep="\t", dtype=str)
n = pd.read_csv(pathlib.Path(d77) / "wonder_t404_state_year_2018_2024.tsv", sep="\t", dtype=str)
t0 = pd.read_csv(pathlib.Path(outh) / "two_geographies_us_states_hidden1.csv").set_index("st")
white = pd.read_csv(white_csv).set_index("st").white
for fr in (a, n):
    fr["st"] = fr.state.str.extract(r"\((\d\d)\)")[0].astype(int)
    fr["year"] = fr.year.str[:4].astype(int)
    fr["pop"] = fr.population.str.replace(",", "").astype(float)
    fr["hidden"] = fr.deaths.eq("Suppressed")
    fr["d"] = pd.to_numeric(fr.deaths.str.replace(",", ""), errors="coerce")

for b in (1, 9):
    p = pd.concat([a.assign(y=a.d.where(~a.hidden, b))[["st", "year", "y", "pop"]],
                   n[n.year.between(2021, 2024)].assign(y=lambda z: z.d.where(~z.hidden, b))[["st", "year", "y", "pop"]]]).set_index(["st", "year"]).sort_index()
    t = t0.copy()
    t["Y"] = np.floor(t.arrival).astype(int)
    t["w"] = t.py / t.py.mean()
    t["white"] = white.reindex(t.index).astype(float)
    t["east"] = [float(i in east) for i in t.index]
    t["division"] = [div[i] for i in t.index]

    def lr(lo, hi):
        return np.array([np.log(p.loc[(st, slice(y + lo, y + hi)), "y"].sum() / p.loc[(st, slice(y + lo, y + hi)), "pop"].sum() * 1e5) for st, y in zip(t.index, t.Y)])

    y13, w = lr(1, 3), t.w.to_numpy()
    part = f"hidden {b}"
    if b == 1:
        rows.append(dict(part="flag against east of the Mississippi", item="units where the two differ", n=len(t), est=float((t.white != t.east).sum()),
                         note="differ: " + ", ".join(str(i) for i in t.index[t.white != t.east]) + f"; eastern units {int(t.east.sum())}; correlation {np.corrcoef(t.white, t.east)[0, 1]:.3f}"))
    r_w, b_w = wls(y13, [t.white.to_numpy()], w)
    assert abs(r_w - 0.17948) < 5e-4 and abs(b_w[0] - 0.36) < 0.005, (r_w, b_w)
    D = pd.get_dummies(t.division, drop_first=True).to_numpy(float)
    r_d, _ = wls(y13, list(D.T), w)
    r_dw, _ = wls(y13, list(D.T) + [t.white.to_numpy()], w)
    nn, kk = len(t), D.shape[1]
    rows += [dict(part=part, item="years 1-3: white-powder flag (reproduces code/54)", n=nn, est=r_w, note=f"R2; {b_w[0]:+.2f} log points"),
             dict(part=part, item="years 1-3: nine Census divisions", n=nn, est=r_d, note=f"R2; adjusted {1 - (1 - r_d) * (nn - 1) / (nn - kk - 1):.3f}"),
             dict(part=part, item="years 1-3: divisions and flag", n=nn, est=r_dw, note=f"R2; the flag adds {r_dw - r_d:.3f}")]
    u = t.join(c[["n", "share"]], how="left")
    u["lr"] = y13
    for lab, g in (("all states with 20+ records", u[u.n >= 20]), ("East, 20+ records", u[(u.n >= 20) & (u.east == 1)]), ("West, 20+ records", u[(u.n >= 20) & (u.east == 0)])):
        r_s, b_s = wls(g.lr.to_numpy(), [g.share.to_numpy()], g.w.to_numpy())
        rows.append(dict(part=part, item=f"years 1-3: South American share, {lab}", n=len(g), est=r_s,
                         note=f"R2; {b_s[0] / 10:+.3f} log points per 10 points of share; share runs {g.share.min():.2f} to {g.share.max():.2f}, SD {g.share.std():.2f}"))
    for lo, hi in ((1, 1), (1, 2), (1, 3), (2, 4)):
        yy = lr(lo, hi)
        ok = np.isfinite(yy)
        r_a, b_a = wls(yy[ok], [t.arrival.to_numpy()[ok]], w[ok])
        rows.append(dict(part=part, item=f"arrival's share, years {lo} to {hi} after the arrival year", n=int(ok.sum()), est=r_a, note=f"R2; {np.exp(-b_a[0]):.2f} times per year earlier"))
r = pd.DataFrame(rows)
r.to_csv(out, index=False)
with pd.option_context("display.width", 250, "display.max_colwidth", 140):
    print(r.assign(est=r.est.round(3)).to_string(index=False))
