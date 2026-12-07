"""Heroin origin measured from DEA's STRIDE records in place of
the eastern white-powder classification in the between-state model of fentanyl deaths over years 1 to 3 after arrival (code/54,
the paper's +.36 log points and 18%). 

STRIDE as deposited by Galenianos and Gavazza (2017; openICPSR 113059 V2, CC BY 4.0), the source folders tidy copy, a companion study's pull of
2026-12-02. Its heroin signature codes come without a legend, so the readings are tested first against an outside source, DEA's
Domestic Monitor Program reports for 2000-2003 as code/11 parsed them: STRIDE's coded monitor-program purchases of 2000-2003 and the
reports' counts by origin are each summed by state, and the shares compared. Readings tested: SA South American; HMM, HMT, HMP
Mexican; HWA, HWB, HWC, HWS Southwest Asian; HE4, HES Southeast Asian; HUN and INS no origin, left out.

Each state's South American share is then the share of its origin-coded heroin records of 1998-2007 coded SA, from every record (the
monitor program's retail purchases and the signature program's seizures, which include ports of entry) and, as a check, from the
monitor program alone. States with fewer than 20 coded records are left out; a check keeps every state, each share shrunk toward the
national share with the weight of 20 records. The models are code/54's own, rebuilt here: log fentanyl death rate over the three
calendar years after each state's arrival year, population-weighted least squares, 48 states and DC, hidden counts at 1 and at 9;
the white-powder flag must reproduce code/54's R2 and slope before anything else is read. Writes estimates only.

  python3.13 -I code/96_stride_origin.py <stride_records.csv.gz> <out/dmp_city_share_2000_2003.csv> <wonder_state_year_t404 dir>
      <wonder_state_month dir> <out_h dir> <out csv>
"""
import pathlib
import sys

import numpy as np
import pandas as pd

FIPS = dict(AL=1, AK=2, AZ=4, AR=5, CA=6, CO=8, CT=9, DE=10, DC=11, FL=12, GA=13, HI=15, ID=16, IL=17, IN=18, IA=19, KS=20, KY=21, LA=22, ME=23, MD=24, MA=25,
            MI=26, MN=27, MS=28, MO=29, MT=30, NE=31, NV=32, NH=33, NJ=34, NM=35, NY=36, NC=37, ND=38, OH=39, OK=40, OR=41, PA=42, RI=44, SC=45, SD=46, TN=47,
            TX=48, UT=49, VT=50, VA=51, WA=53, WV=54, WI=55, WY=56)
ORIGIN = {"SA": "sa", "HMM": "mex", "HMT": "mex", "HMP": "mex", "HWA": "swa", "HWB": "swa", "HWC": "swa", "HWS": "swa", "HE4": "sea", "HES": "sea"}
DMP_STATE = {"Atlanta": "GA", "Baltimore": "MD", "Boston": "MA", "Chicago": "IL", "Detroit": "MI", "Miami": "FL", "New Orleans": "LA", "New York City": "NY",
             "Newark": "NJ", "Orlando": "FL", "Philadelphia": "PA", "Richmond": "VA", "San Juan": "PR", "Washington, D.C.": "DC", "Washington, DC": "DC", "Washington": "DC", "Dallas": "TX",
             "Denver": "CO", "El Paso": "TX", "Houston": "TX", "Los Angeles": "CA", "Phoenix": "AZ", "San Antonio": "TX", "San Diego": "CA", "San Francisco": "CA",
             "Seattle": "WA", "St. Louis": "MO"}
MIN_N, PRIOR = 20, 20


def wls(y, X, w):   # code/54's
    X = np.column_stack([np.ones(len(y))] + X)
    b = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    e = y - X @ b
    m = np.average(y, weights=w)
    return 1 - (w * e ** 2).sum() / (w * (y - m) ** 2).sum(), b[1:]


def main(stride, dmp, d77, d176, outh, out):
    rows = []
    s = pd.read_csv(stride, low_memory=False, usecols=["state", "year", "dr_broad", "signature", "monflag"])
    s = s[s.dr_broad.astype(str).str.lower().str.contains("heroin") & s.signature.notna()]
    s["code"] = s.signature.astype(str).str.strip()
    s = s[s.code != ""]
    s["state"] = s.state.astype(str).str.strip().replace({"NB": "NE"})
    s["origin"] = s.code.map(ORIGIN)
    print("heroin records with a signature code", len(s), "; with an origin reading", int(s.origin.notna().sum()), "; codes without one", sorted(set(s.code[s.origin.isna()])))

    # 1. the readings against DEA's monitor-program reports, 2000-2003, by state
    r = pd.read_csv(dmp)
    r["state"] = r.city.map(DMP_STATE)
    assert r.state.notna().all(), r.city[r.state.isna()].tolist()
    rep = r.groupby("state")[["sa", "mex", "swa", "sea"]].sum()
    st = s[(s.monflag == "M") & s.year.between(2000, 2003) & s.origin.notna()].groupby(["state", "origin"]).size().unstack(fill_value=0)
    st = st.reindex(columns=["sa", "mex", "swa", "sea"], fill_value=0)
    both = rep.join(st, lsuffix="_report", rsuffix="_stride", how="inner")
    for o in ("sa", "mex", "swa", "sea"):
        a = both[f"{o}_report"] / both.filter(like="_report").sum(1)
        b = both[f"{o}_stride"] / both.filter(like="_stride").sum(1)
        rows.append(dict(part="codes against DEA's monitor-program reports, 2000-2003, by state", item=f"share {o}: correlation", n=len(both), est=float(np.corrcoef(a, b)[0, 1]),
                         note=f"mean report {a.mean():.3f}, mean STRIDE {b.mean():.3f}, largest gap {np.abs(a - b).max():.3f}"))
    rows.append(dict(part="codes against DEA's monitor-program reports, 2000-2003, by state", item="exhibits: report total and STRIDE total", n=len(both),
                     est=float(both.filter(like="_stride").sum().sum() / both.filter(like="_report").sum().sum()), note=f"report {int(both.filter(like='_report').sum().sum())}, STRIDE {int(both.filter(like='_stride').sum().sum())}"))

    # 2. each state's South American share, 1998-2007
    k = s[s.year.between(1998, 2007) & s.origin.notna() & s.state.isin(FIPS)]
    nat = (k.origin == "sa").mean()
    shares = {}
    for lab, g in (("all coded records", k), ("monitor-program purchases only", k[k.monflag == "M"])):
        c = g.groupby("state").origin.agg(n="size", sa=lambda x: (x == "sa").sum())
        c["share"] = c.sa / c.n
        c["shrunk"] = (c.sa + PRIOR * nat) / (c.n + PRIOR)
        c.index = c.index.map(FIPS)
        shares[lab] = c
        rows.append(dict(part="South American share by state, 1998-2007", item=lab, n=int((c.n >= MIN_N).sum()), est=float(c.share[c.n >= MIN_N].median()),
                         note=f"states with any record {len(c)}; national share {nat:.3f}; median of states with {MIN_N}+"))

    # 3. code/54's model of years 1 to 3 after the arrival year
    a = pd.read_csv(pathlib.Path(d77) / "wonder_t404_state_year_1999_2020.tsv", sep="\t", dtype=str)
    a["st"] = a.state.str.extract(r"\((\d\d)\)")[0].astype(int)
    a["year"] = a.year.str[:4].astype(int)
    a["pop"] = a.population.str.replace(",", "").astype(float)
    a["hidden"] = a.deaths.eq("Suppressed")
    a["d"] = pd.to_numeric(a.deaths.str.replace(",", ""), errors="coerce")
    t0 = pd.read_csv(pathlib.Path(outh) / "two_geographies_us_states_hidden1.csv").set_index("st")
    white = pd.read_csv(pathlib.Path(outh).resolve().parent / "companion/out/heroin_market_state.csv").set_index("st").white
    for b in (1, 9):
        ya = a.assign(y=a.d.fillna(b).where(~a.hidden, b))[["st", "year", "y", "pop"]]
        n = pd.read_csv(pathlib.Path(d77) / "wonder_t404_state_year_2018_2024.tsv", sep="\t", dtype=str)
        n["st"] = n.state.str.extract(r"\((\d\d)\)")[0].astype(int)
        n["year"] = n.year.str[:4].astype(int)
        n["pop"] = n.population.str.replace(",", "").astype(float)
        n["y"] = pd.to_numeric(n.deaths.str.replace(",", ""), errors="coerce").where(~n.deaths.eq("Suppressed"), b)
        p = pd.concat([ya, n[n.year.between(2021, 2024)][["st", "year", "y", "pop"]]]).set_index(["st", "year"]).sort_index()
        t = t0.copy()
        t["Y"] = np.floor(t.arrival).astype(int)
        t["lr"] = [np.log(p.loc[(st, slice(y + 1, y + 3)), "y"].sum() / p.loc[(st, slice(y + 1, y + 3)), "pop"].sum() * 1e5) for st, y in zip(t.index, t.Y)]
        t["w"] = t.py / t.py.mean()
        t["white"] = white.reindex(t.index).astype(float)
        r_w, b_w = wls(t.lr.to_numpy(), [t.white.to_numpy()], t.w.to_numpy())
        assert abs(r_w - 0.17948) < 5e-4 and abs(b_w[0] - 0.36) < 0.005, (r_w, b_w)   # code/54's printed result
        rows.append(dict(part=f"years 1 to 3 after arrival, hidden {b}", item="eastern white-powder flag (reproduces code/54)", n=len(t), est=r_w, note=f"R2; {b_w[0]:+.2f} log points"))
        for lab, c in shares.items():
            for ver in ("share", "shrunk"):
                u = t.join(c[["n", ver]].rename(columns={ver: "sa"}), how="left")
                keep = (u.n >= MIN_N) if ver == "share" else u.sa.notna()
                u = u[keep]
                y, w, sa, wh, ar = u.lr.to_numpy(), u.w.to_numpy(), u.sa.to_numpy(), u.white.to_numpy(), u.arrival.to_numpy()
                tag = f"{lab}, {'states with ' + str(MIN_N) + '+ records' if ver == 'share' else 'every state, shrunk'}"
                r_s, b_s = wls(y, [sa], w)
                r_wh, b_wh = wls(y, [wh], w)
                r_sw, b_sw = wls(y, [sa, wh], w)
                r_as, b_as = wls(y, [ar, sa], w)
                # 2026-12-02: the coefficients also as columns, for Table S49: sample, model, share per 10 points, flag, rate ratio per year earlier, correlation
                base = dict(part=f"years 1 to 3 after arrival, hidden {b}", hidden=b, sample=lab, version=ver, n=len(u))
                rows += [dict(base, item=f"{tag}: South American share", model="share", est=r_s, b_share=b_s[0] / 10, corr=np.corrcoef(sa, wh)[0, 1],
                              note=f"R2; {b_s[0] / 10:+.3f} log points per 10 points of share; correlation with the white flag {np.corrcoef(sa, wh)[0, 1]:.2f}"),
                         dict(base, item=f"{tag}: white-powder flag, same states", model="flag", est=r_wh, b_flag=b_wh[0], note=f"R2; {b_wh[0]:+.2f} log points"),
                         dict(base, item=f"{tag}: share and flag together", model="both", est=r_sw, b_share=b_sw[0] / 10, b_flag=b_sw[1],
                              note=f"R2; share {b_sw[0] / 10:+.3f} per 10 points; flag {b_sw[1]:+.2f}"),
                         dict(base, item=f"{tag}: arrival and share", model="arrival and share", est=r_as, b_share=b_as[1] / 10, rr_year=np.exp(-b_as[0]),
                              note=f"R2; {np.exp(-b_as[0]):.2f} times per year earlier; share {b_as[1] / 10:+.3f} per 10 points")]
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(r.assign(est=r.est.round(3)).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:7])
