"""Does fentanyl's arrival date explain differences between states once every state is given
the same span after its own arrival? (2026-11-12; code/53 has the crude version from pooled counts.)

Deaths with a drug-poisoning underlying cause and T40.4 among the multiple causes, by state and year: 1999-2020 from WONDER D77
(dataset wonder_state_year_t404), and 2021-2024 summed from the state-by-month pull of D176 (dataset wonder_state_month, final
data through 2024). Hidden cells of 1-9 are set to 1 and to 9. Rates for 2021-2024 use the 2020 population. Arrival and state
hardship are those of code/41 (out/two_geographies_us_states_hidden1.csv). For a state whose arrival falls in year Y, the fixed
span is the k calendar years Y+1 to Y+k. Output is R2 and slopes only.

  python3.13 -I code/54_arrival_fixed_span.py <wonder_state_year_t404 dir> <wonder_state_month dir> <out dir of this paper> <out csv>
"""
import pathlib
import sys

import numpy as np
import pandas as pd


FIPS = dict(AL=1, AK=2, AZ=4, AR=5, CA=6, CO=8, CT=9, DE=10, DC=11, FL=12, GA=13, HI=15, ID=16, IL=17, IN=18, IA=19, KS=20, KY=21, LA=22, ME=23, MD=24, MA=25,
            MI=26, MN=27, MS=28, MO=29, MT=30, NE=31, NV=32, NH=33, NJ=34, NM=35, NY=36, NC=37, ND=38, OH=39, OK=40, OR=41, PA=42, RI=44, SC=45, SD=46, TN=47,
            TX=48, UT=49, VT=50, VA=51, WA=53, WV=54, WI=55, WY=56)


def wls(y, X, w):
    X = np.column_stack([np.ones(len(y))] + X)
    b = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    e = y - X @ b
    m = np.average(y, weights=w)
    return 1 - (w * e ** 2).sum() / (w * (y - m) ** 2).sum(), b[1:]


def main():
    d77, d176, outdir, out = (pathlib.Path(p) for p in sys.argv[1:5])
    a = pd.read_csv(d77 / "wonder_t404_state_year_1999_2020.tsv", sep="\t", dtype=str)
    a["st"] = a.state.str.extract(r"\((\d\d)\)")[0].astype(int)
    a["year"] = a.year.str[:4].astype(int)
    a["pop"] = a.population.str.replace(",", "").astype(float)
    a["hidden"] = a.deaths.eq("Suppressed")
    a["d"] = pd.to_numeric(a.deaths.str.replace(",", ""), errors="coerce")
    m = pd.read_csv(d176 / "wonder_stage1_opioid.tsv", sep="\t", dtype=str)
    m = m[m["Month Code"].notna() & m["Residence State (without Puerto Rico) Code"].notna()]
    m = pd.DataFrame(dict(st=m["Residence State (without Puerto Rico) Code"].astype(int), year=m["Month Code"].str[:4].astype(int),
                          hidden=m.Deaths.eq("Suppressed"), d=pd.to_numeric(m.Deaths, errors="coerce")))
    s = pd.read_csv(outdir / "two_geographies_us_states_hidden1.csv").set_index("st")
    wfile = outdir.parent / "companion/out/heroin_market_state.csv"
    white = pd.read_csv(wfile).set_index("st").white if wfile.exists() else None
    rows = []
    for b in (1, 9):
        ya = a.assign(y=a.d.fillna(b).where(~a.hidden, b))[["st", "year", "y", "pop"]]
        ym = m.assign(y=m.d.where(~m.hidden, b)).groupby(["st", "year"], as_index=False).y.sum()
        both = ya.merge(ym, on=["st", "year"], suffixes=("", "_m"))
        gap = (both.y_m / both.y - 1).abs()
        rows.append(dict(test="2019-2020, monthly sums against the annual file: largest gap among states with 100+ deaths", hidden=b, n=int((both.y >= 100).sum()),
                         est=gap[both.y >= 100].max(), note="share"))
        pop20 = ya[ya.year == 2020].set_index("st")["pop"]
        late = ym[ym.year.between(2021, 2024)].assign(pop=lambda t: t.st.map(pop20))
        # 2026-11-13: annual counts for 2021-2024 (D176 by state and year) replace the monthly sums, which ran low in small states
        afile = d77 / "wonder_t404_state_year_2018_2024.tsv"
        if afile.exists():
            n = pd.read_csv(afile, sep="\t", dtype=str)
            n["st"] = n.state.str.extract(r"\((\d\d)\)")[0].astype(int)
            n["year"] = n.year.str[:4].astype(int)
            n["pop"] = n.population.str.replace(",", "").astype(float)
            n["y"] = pd.to_numeric(n.deaths.str.replace(",", ""), errors="coerce").where(~n.deaths.eq("Suppressed"), b)
            chk = n.merge(ya, on=["st", "year"], suffixes=("", "_d77"))
            rows.append(dict(test="2018-2020, the provisional file's annual counts against the 1999-2020 file: largest gap among states with 100+ deaths", hidden=b,
                             n=int((chk.y_d77 >= 100).sum()), est=(chk.y / chk.y_d77 - 1).abs()[chk.y_d77 >= 100].max(), note="share"))
            late = n[n.year.between(2021, 2024)][["st", "year", "y", "pop"]]
        p = pd.concat([ya, late]).set_index(["st", "year"]).sort_index()
        t = s.copy()
        t["Y"] = np.floor(t.arrival).astype(int)
        w = (t.py / t.py.mean()).to_numpy()

        def rate(st, y0, y1):
            k = p.loc[(st, slice(y0, y1)), :]
            return k.y.sum() / k["pop"].sum() * 1e5

        specs = [("2014-2020 pooled", lambda r: rate(r.name, 2014, 2020))]
        specs += [("the year after the arrival year" if k == 1 else f"years 1 to {k} after the arrival year", (lambda k: lambda r: rate(r.name, r.Y + 1, r.Y + k))(k)) for k in (1, 2, 3)]
        specs += [("the arrival year and the two before it", lambda r: rate(r.name, r.Y - 2, r.Y)),
                  ("2022-2024, when every state had been reached", lambda r: rate(r.name, 2022, 2024))]
        for lab, fn in specs:
            lr = np.log(t.apply(fn, axis=1).to_numpy(float))
            r_a, b_a = wls(lr, [t.arrival.to_numpy()], w)
            r_x, b_x = wls(lr, [t.zx.to_numpy()], w)
            r_ax, b_ax = wls(lr, [t.arrival.to_numpy(), t.zx.to_numpy()], w)
            rows.append(dict(test=f"log rate, {lab}: on arrival", hidden=b, n=len(t), est=r_a, note=f"R2; {np.exp(-b_a[0]):.2f} times the rate per year earlier"))
            rows.append(dict(test=f"log rate, {lab}: on state hardship", hidden=b, n=len(t), est=r_x, note=f"R2; {100 * (np.exp(b_x[0]) - 1):+.0f}% per SD"))
            rows.append(dict(test=f"log rate, {lab}: on both", hidden=b, n=len(t), est=r_ax,
                             note=f"R2; {np.exp(-b_ax[0]):.2f} times per year earlier; hardship {100 * (np.exp(b_ax[1]) - 1):+.0f}% per SD"))
            # 2026-11-13, from the cross-paper review: without the four states whose arrival date has an SD above a year
            # (Nevada, North Dakota, South Dakota, Utah; the companion county study's arr_p1_persist_sd), and the eastern white-powder heroin
            # markets (the companion county study's heroin_market_state.csv), alone and beside arrival.
            keep = ~t.index.isin([32, 38, 46, 49])
            r_k, b_k = wls(lr[keep], [t.arrival.to_numpy()[keep]], w[keep])
            rows.append(dict(test=f"check, {lab}: on arrival, without four states with uncertain dates", hidden=b, n=int(keep.sum()), est=r_k,
                             note=f"R2; {np.exp(-b_k[0]):.2f} times the rate per year earlier"))
            if white is not None:
                wh = white.reindex(t.index).to_numpy(float)
                r_w, b_w = wls(lr, [wh], w)
                r_aw, b_aw = wls(lr, [t.arrival.to_numpy(), wh], w)
                rows.append(dict(test=f"check, {lab}: on eastern powder market", hidden=b, n=len(t), est=r_w, note=f"R2; {b_w[0]:+.2f} log points"))
                rows.append(dict(test=f"check, {lab}: on arrival and eastern powder market", hidden=b, n=len(t), est=r_aw,
                                 note=f"R2; {np.exp(-b_aw[0]):.2f} times per year earlier; east {b_aw[1]:+.2f} log points"))
        # 2026-11-15: arrival's share year by year
        for yr in range(2014, 2025):
            lr = np.log(t.apply(lambda r: rate(r.name, yr, yr), axis=1).to_numpy(float))
            ok = np.isfinite(lr)
            r_y, b_y = wls(lr[ok], [t.arrival.to_numpy()[ok]], w[ok])
            rows.append(dict(test=f"by year, {yr}: log rate on arrival", hidden=b, n=int(ok.sum()), est=r_y, note=f"R2; {100 * (1 - np.exp(b_y[0])):.0f}% lower per year of later arrival"))
        # 2026-11-13: the three-year span with each state's arrival date drawn from its own uncertainty (the companion county study's
        # out/halfyear/arrival_dates_uncertainty.csv: bootstrap SD of the half-year date), 500 draws.
        ufile = outdir.parent / "companion/out/halfyear/arrival_dates_uncertainty.csv"
        if ufile.exists():
            u = pd.read_csv(ufile)
            u["st"] = u.state.map(FIPS)
            sd = u.set_index("st").arr_p1_persist_sd.reindex(t.index).fillna(0).to_numpy()
            rng = np.random.default_rng(20261113)
            got = []
            for _ in range(500):
                arr = np.clip(t.arrival.to_numpy() + rng.normal(0, sd), 2012.25, 2021.75)
                yy = np.floor(arr).astype(int)
                lr = np.log([rate(st, y + 1, y + 3) for st, y in zip(t.index, yy)])
                got.append(wls(lr, [arr], w)[0])
            got = np.array(got)
            rows.append(dict(test="check, years 1 to 3 after the arrival year: on arrival, dates drawn from their uncertainty", hidden=b, n=len(t), est=np.median(got),
                             note=f"R2, median of 500 draws; 5th to 95th percentile {np.quantile(got, .05):.2f} to {np.quantile(got, .95):.2f}"))
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    print(r.assign(est=r.est.round(3)).to_string(index=False))


if __name__ == "__main__":
    main()
