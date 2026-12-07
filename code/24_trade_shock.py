"""Did the China trade shock raise later overdose deaths?

Commuting zones (Autor, Dorn and Hanson's 1990 zones). Exposure: rise in Chinese imports per worker, 2000-2007 (d_tradeusch_pw, per decade), with their instrument, the same rise in other
high-income countries (d_tradeotch_pw_lag). Outcome: log overdose death rate, 2010-2021, with cells of 1-9 at 1 and at 9. Earlier period: 1999-2001, a difference from which isn't a test of parallel trends.
County deaths come pooled: one WONDER cell per county for 2010-2020 and one for 1999-2001, which suppresses far less than annual cells, plus 2021's annual cell.
Weighted by start-of-period population share (timepwt48), with census division effects and ADH's 2000 controls plus the companion study's age, race and prescribing. Tests use the instrument directly (the reduced form),
by wild cluster sign flips over states, which holds up if the instrument is weak.

Modes:
  python code/24_trade_shock.py inputs <companion out folder> <ADH dta dir>
  python code/24_trade_shock.py sim <companion out folder> <ADH dta dir> <out csv> <reps>     fake outcomes only
  python code/24_trade_shock.py estimate <companion out folder> <ADH dta dir> <companion data folder> <pooled export dir> <out dir>
"""
import csv
import hashlib
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mdt", HERE / "19_market_distress_test.py")
mdt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdt)
SEED = 20261102
CZ = pathlib.Path.home() / "data/ds/products/v7/county_cz.csv"
FROZEN = {"county_cz.csv": "4979645dbe04e2098d5ca5c31f1964e9", "workfile_china.dta": "bdbe44cc79ef4140eff8cf883701f05f", "workfile_china_long.dta": "ee859cd98610a79c0a3a0c3e0969b0f6"}
POOLED = {"ucd_od_1999_2001_county.tsv": "b415bdd1335c30818cd5fca31246ea35", "ucd_od_2010_2020_county.tsv": "d42805d162930370b006721ff8a9c25a"}
ANNUAL = {"wonder_sr_od_2018_2024.tsv": "58bbd8f7fdc48f072244e83f693d1449", "wonder_ucd_od_county_year.tsv": "cf376cf90593b839a73aaf3000c3cf64", "wonder_mcd_synth_t404.tsv": "3a22463a0cbf14d2ad0010e7045c2ce5", "wonder_sr_synth_2018_2024.tsv": "c70a990b0f39edc6344b749a374ba0eb"}
CTL = ["l_shind_manuf_cbp", "l_sh_popedu_c", "l_sh_popfborn", "l_sh_empl_f", "l_sh_routine33", "l_task_outsource"]
DIV = ["reg_midatl", "reg_encen", "reg_wncen", "reg_satl", "reg_escen", "reg_wscen", "reg_mount", "reg_pacif"]


def inputs(onea, dta):
    for path in (CZ, pathlib.Path(dta) / "workfile_china.dta", pathlib.Path(dta) / "workfile_china_long.dta"):
        if hashlib.md5(path.read_bytes()).hexdigest() != FROZEN[path.name]:
            sys.exit(f"{path.name} has changed since the predictions were written")
    d = mdt.load_inputs(onea)
    w = pd.read_stata(pathlib.Path(dta) / "workfile_china.dta")
    w = w[w.yr == 2000].copy()
    w["czone"] = w.czone.astype(int)
    c = pd.read_csv(CZ, dtype={"fips": str})
    c = c[c.delineation == "cz1990"].set_index("fips").cz.astype(int)
    z_ = np.array([c[f] for f in d["fips"]])
    # county weights by 2000 population; a county's zone has it all (weight 1 on the counties in this sample)
    cz, inv = np.unique(z_, return_inverse=True)
    w = w.set_index("czone").reindex(cz)
    if w.d_tradeusch_pw.isna().any():
        sys.exit("zone without trade data")
    pop = d["pop2000"]
    k = len(cz)
    pm = lambda v: np.bincount(inv, v * pop, k) / np.bincount(inv, pop, k)
    lp = mdt.z(np.log(np.bincount(inv, pop, k)))
    Xa = np.column_stack([pm(d["age65_pct"]), pm(d["nhw_pct"]), pm(d["rx_log"]), lp, lp ** 2, lp ** 3])
    X = np.column_stack([np.ones(k), w[CTL + DIV].to_numpy(float), Xa])
    sdist = w.statefip.astype(int).to_numpy()
    cat = np.array([np.bincount(d["city_i"][inv == i], pop[inv == i], 22).argmax() for i in range(k)])
    return dict(d=d, inv=inv, cz=cz, k=k, X=X, Xcat=np.column_stack([np.eye(22)[cat][:, 1:], X[:, 1:len(CTL) + 1], Xa, np.ones(k)]), x=w.d_tradeusch_pw.to_numpy(float), zv=w.d_tradeotch_pw_lag.to_numpy(float),
                wt=w.timepwt48.to_numpy(float), state=np.unique(sdist, return_inverse=True)[1], cat=cat)


def without(m, keep):
    """The design with only the kept zones, their counties mapped to a new index."""
    kz = np.where(keep)[0]
    remap = -np.ones(m["k"], dtype=int)
    remap[kz] = np.arange(len(kz))
    ck = remap[m["inv"]] >= 0
    return dict(m, k=len(kz), X=m["X"][kz], Xcat=m["Xcat"][kz], x=m["x"][kz], zv=m["zv"][kz], wt=m["wt"][kz], state=np.unique(m["state"][kz], return_inverse=True)[1], inv=remap[m["inv"]][ck], cat=m["cat"][kz]), ck


def top_leverage(m, n=5):
    """Mask leaving out the n zones holding most of the instrument's weighted variation after controls."""
    zt = wls_resid(m["zv"], m["X"], np.sqrt(m["wt"]))
    lev = m["wt"] * zt ** 2
    keep = np.ones(m["k"], dtype=bool)
    keep[np.argsort(lev)[-n:]] = False
    return keep, float(np.sort(lev)[-n:].sum() / lev.sum())


def wls_resid(v, X, sw):
    b = np.linalg.lstsq(X * sw[:, None], v * sw, rcond=None)[0]
    return v - X @ b


def rf_test(y, m, X, flips):
    """Reduced form: coefficient on the instrument, wild score test with the null imposed, sign flips over states."""
    sw = np.sqrt(m["wt"])
    zt, yt = wls_resid(m["zv"], X, sw), wls_resid(y, X, sw)
    b = (m["wt"] * zt) @ yt / ((m["wt"] * zt) @ zt)
    s = np.bincount(m["state"], m["wt"] * zt * yt)
    t = s.sum() / np.sqrt(np.sum(s ** 2))
    p = float((1 + np.sum((flips @ s) / np.sqrt(np.sum(s ** 2)) >= t)) / (flips.shape[0] + 1))
    e = yt - b * zt
    u = np.bincount(m["state"], m["wt"] * zt * e)
    se = np.sqrt(np.sum(u ** 2)) / ((m["wt"] * zt) @ zt)
    return float(b), float(se), p


def iv(y, m, X):
    sw = np.sqrt(m["wt"])
    zt, yt, xt = wls_resid(m["zv"], X, sw), wls_resid(y, X, sw), wls_resid(m["x"], X, sw)
    bfs = (m["wt"] * zt) @ xt / ((m["wt"] * zt) @ zt)
    e = xt - bfs * zt
    u = np.bincount(m["state"], m["wt"] * zt * e)
    sefs = np.sqrt(np.sum(u ** 2)) / ((m["wt"] * zt) @ zt)
    return float((m["wt"] * zt) @ yt / ((m["wt"] * zt) @ xt)), float((bfs / sefs) ** 2)


def rate(dv, pyv, m):
    k = m["k"]
    return np.log(np.maximum(np.bincount(m["inv"], dv, k), 0.5) / np.bincount(m["inv"], pyv, k))


def analyze(y, py, ypre, pypre, m, flips, pre_bound_other=None):
    r = {}
    lp = rate(y, py, m)
    r["T1_rf"], r["T1_se"], r["T1_p"] = rf_test(lp, m, m["X"], flips)
    r["T1_iv"], r["F"] = iv(lp, m, m["X"])
    r["T1"] = bool(r["T1_p"] < .05 and r["T1_rf"] > 0)
    r["T2_rf"], r["T2_se"], r["T2_p"] = rf_test(lp, m, m["Xcat"], flips)
    r["T2"] = bool(r["T2_p"] < .05 and r["T2_rf"] > 0)
    lq = rate(ypre, pypre, m)
    r["PRE_rf"], r["PRE_se"], r["PRE_p"] = rf_test(lq, m, m["X"], flips)
    r["T3_rf"], r["T3_se"], r["T3_p"] = rf_test(lp - lq, m, m["X"], flips)
    r["T3"] = bool(r["T3_p"] < .05 and r["T3_rf"] > 0)
    if pre_bound_other is not None:  # the two mixed corners, which assume nothing about how much is hidden in each period
        r["T3_cross_rf"], r["T3_cross_se"], r["T3_cross_p"] = rf_test(lp - rate(pre_bound_other, pypre, m), m, m["X"], flips)
    return r


def reading(r1, r9):
    """The test's settings, fixed in advance."""
    t1 = (r1["T1"], r9["T1"])
    t3 = r1["T3"] and r9["T3"]
    if all(t1):
        if t3:
            return "consistent_within_markets" if r1["T2"] and r9["T2"] else "consistent_not_separable_from_market"
        return "association_only" if not (r1["T3"] or r9["T3"]) else "unsettled"
    if any(t1) or r1["T3"] or r9["T3"]:
        return "unsettled"
    return "no_effect_found"


def sim(onea, dta, out, reps):
    m = inputs(onea, dta)
    d = m["d"]
    n = len(d["fips"])
    flips = mdt.sign_flips(m["state"].max() + 1, 999, SEED + 1)
    z_ = mdt.z(m["zv"])
    pop = d["pop2000"]
    REAL = dict(rate=12e-5, pssd=.25, pzsd=.15)  # about the files' suppressed share, with noise in the later period only
    WORLDS = {"none": dict(), "true_small": dict(b=.03), "true_medium": dict(b=.06), "true_large": dict(b=.10), "true_large_harder": dict(b=.10, ssd=.40, zsd=.25, csd=.50), "already_different": dict(pre=.06), "already_and_true": dict(pre=.06, b=.06),
              "fading_dip": dict(dip=-.12), "true_medium_repeat": dict(b=.06), "catchment_driven": dict(c=.06), "none_harder": dict(ssd=.40, zsd=.25, csd=.50),
              "catchment_strong": dict(c=.40), "already_strong": dict(pre=.12), "common_shock_by_instrument_decile": dict(cs=.20),
              "none_realistic": dict(REAL), "true_medium_realistic": dict(REAL, b=.06), "true_large_realistic": dict(REAL, b=.10), "already_realistic": dict(REAL, pre=.06)}
    decile = np.searchsorted(np.quantile(m["zv"], np.arange(.1, 1, .1)), m["zv"])
    cat_eff = np.bincount(m["cat"], z_ * m["wt"], 22) / np.maximum(np.bincount(m["cat"], m["wt"], 22), 1e-9)
    names = ("consistent_within_markets", "consistent_not_separable_from_market", "association_only", "unsettled", "no_effect_found")

    def cell(lam, rng):
        c = rng.poisson(rng.gamma(5.0, lam / 5.0))
        return {k: np.where((c >= 1) & (c <= 9), k, c) for k in (1, 9)}

    rows = []
    for w, a in WORLDS.items():
        tally = []
        for rep in range(reps):
            rng = np.random.default_rng([SEED, list(WORLDS).index(w), rep])
            eta = np.log(a.get("rate", 20e-5)) + rng.normal(0, a.get("ssd", .25), m["state"].max() + 1)[m["state"]][m["inv"]] + rng.normal(0, a.get("csd", .30), n) + rng.normal(0, a.get("zsd", .15), m["k"])[m["inv"]]
            base = a.get("pre", 0) * z_[m["inv"]]
            post = a.get("b", 0) * z_[m["inv"]] + a.get("c", 0) * mdt.z(cat_eff)[m["cat"]][m["inv"]]
            dip = a.get("dip", 0) * z_[m["inv"]]
            if "pssd" in a:
                post = post + rng.normal(0, a["pssd"], m["state"].max() + 1)[m["state"]][m["inv"]] + rng.normal(0, a["pzsd"], m["k"])[m["inv"]]
            if "cs" in a:
                post = post + rng.normal(0, a["cs"], 10)[decile][m["inv"]]
            lam = np.exp(eta + base + post) * pop
            pooled, one = cell(11 * lam, rng), cell(lam, rng)  # one cell for 2010-2020 and one for 2021
            prior = cell(3 * .35 * np.exp(eta + base + dip) * pop, rng)  # one cell for 1999-2001, at about a third of the later rate
            ys = {k: pooled[k] + one[k] for k in (1, 9)}
            r1 = analyze(ys[1], 12 * pop, prior[1], 3 * pop, m, flips, prior[9])
            r9 = analyze(ys[9], 12 * pop, prior[9], 3 * pop, m, flips, prior[1])
            tally.append(dict(T1=r1["T1"] and r9["T1"], T1_one=r1["T1"] or r9["T1"], T2=r1["T2"] and r9["T2"], T3=r1["T3"] and r9["T3"], v=reading(r1, r9), b1=r1["T1_rf"], b9=r9["T1_rf"], c19=r1["T3_cross_rf"], c91=r9["T3_cross_rf"], s=float(np.mean(pooled[1] == 1)), sp=float(np.mean(prior[1] == 1))))
        row = dict(world=w, T1=round(float(np.mean([x["T1"] for x in tally])), 3), T1_one_bound=round(float(np.mean([x["T1_one"] for x in tally])), 3), T2=round(float(np.mean([x["T2"] for x in tally])), 3), T3=round(float(np.mean([x["T3"] for x in tally])), 3),
                   rf_low=round(float(np.median([x["b1"] for x in tally])), 3), rf_high=round(float(np.median([x["b9"] for x in tally])), 3), cross_post1_pre9=round(float(np.median([x["c19"] for x in tally])), 3), cross_post9_pre1=round(float(np.median([x["c91"] for x in tally])), 3),
                   suppressed_later=round(float(np.mean([x["s"] for x in tally])), 3), suppressed_earlier=round(float(np.mean([x["sp"] for x in tally])), 3))
        for v in names:
            row[v] = round(float(np.mean([x["v"] == v for x in tally])), 3)
        rows.append(row)
        print(row, flush=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def read_pooled(path, fips):
    """One row per county from a pooled WONDER export, tidied to fips, deaths, population. A duplicate county stops the run. A missing county stops it too, and is reported under deviations."""
    idx = {f: i for i, f in enumerate(fips)}
    y = {k: np.zeros(len(fips)) for k in (1, 5, 9)}
    py = np.zeros(len(fips))
    seen = np.zeros(len(fips), dtype=int)
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            fp = r["fips"].zfill(5)
            if fp not in idx:
                continue
            i = idx[fp]
            seen[i] += 1
            py[i] = float(r["population"])
            for k in y:
                y[k][i] = k if r["deaths"] == "Suppressed" else float(r["deaths"])
    if (seen != 1).any():
        sys.exit(f"{(seen != 1).sum()} counties don't have exactly one row in {path}")
    return y, py




def main():
    mode = sys.argv[1]
    if mode == "sim":
        return sim(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    m = inputs(sys.argv[2], sys.argv[3])
    if mode == "inputs":
        sd = m["zv"] - np.average(m["zv"], weights=m["wt"])
        share = np.sort(m["wt"] * sd ** 2)[::-1]
        print("share of instrument's weighted variation in the top 5 zones", round(float(share[:5].sum() / share.sum()), 3))
        print(m["k"], "zones;", m["X"].shape[1], "columns; catchments among zones", len(set(m["cat"])))
        print("mean exposure", round(float(np.average(m["x"], weights=m["wt"])), 2), "; rank of X", np.linalg.matrix_rank(m["X"]), "; rank with catchments", np.linalg.matrix_rank(m["Xcat"]), "of", m["Xcat"].shape[1])
        fake = np.random.default_rng(1).normal(size=m["k"])
        lg = pd.read_stata(pathlib.Path(sys.argv[3]) / "workfile_china_long.dta")
        lg["czone"] = lg.czone.astype(int)
        lg = lg.set_index("czone").reindex(m["cz"])
        keep, lev = top_leverage(m)
        mk, _ = without(m, m["x"] < np.percentile(m["x"], 99))
        mk5, _ = without(m, keep)
        print("first stage F: main", round(iv(fake, m, m["X"])[1], 1), "catchments", round(iv(fake, m, m["Xcat"])[1], 1), "1990-2007", round(iv(fake, dict(m, x=lg.d_tradeusch_pw.to_numpy(float), zv=lg.d_tradeotch_pw_lag.to_numpy(float)), m["X"])[1], 1),
              "unweighted", round(iv(fake, dict(m, wt=np.ones(m["k"])), m["X"])[1], 1), "without top 1%", round(iv(fake[m["x"] < np.percentile(m["x"], 99)], mk, mk["X"])[1], 1), "without top 5 leverage", round(iv(fake[keep], mk5, mk5["X"])[1], 1))
        print("top 5 zones' share of the instrument's weighted variation after controls", round(lev, 3), "; SD of instrument: unweighted", round(float(m["zv"].std()), 2), "weighted", round(float(np.sqrt(np.average(sd ** 2, weights=m["wt"]))), 2))
        return
    if mode != "estimate":
        sys.exit("mode must be inputs, sim or estimate")
    data, exports, out = sys.argv[4], pathlib.Path(sys.argv[5]), pathlib.Path(sys.argv[6])
    d = m["d"]
    for path, h in [(exports / n, v) for n, v in POOLED.items()] + [(pathlib.Path(data) / n, v) for n, v in ANNUAL.items()]:
        if hashlib.md5(path.read_bytes()).hexdigest() != h:
            sys.exit(f"{path.name} has changed since the predictions were written")
    pooled, py0 = read_pooled(exports / "ucd_od_2010_2020_county.tsv", d["fips"])
    yq, pyq = read_pooled(exports / "ucd_od_1999_2001_county.tsv", d["fips"])
    y21, py21 = mdt.read_deaths(data, d["fips"], (("wonder_sr_od_2018_2024.tsv", (2021,)),))
    y = {k: pooled[k] + y21[k] for k in (1, 5, 9)}
    py = py0 + py21
    flips = mdt.sign_flips(m["state"].max() + 1, 9999, SEED + 1)
    rows = []
    for k, o in ((1, 9), (5, 5), (9, 1)):
        r = analyze(y[k], py, yq[k], pyq, m, flips, yq[o])
        r["suppressed_as"] = k
        rows.append(r)
    v = reading(rows[0], rows[2])
    for r in rows:
        r["reading"] = v
    # named sensitivities: reported, not changing the reading
    lg = pd.read_stata(pathlib.Path(sys.argv[3]) / "workfile_china_long.dta")
    lg["czone"] = lg.czone.astype(int)
    lg = lg.set_index("czone").reindex(m["cz"])
    rx_x, rx_c = 1 + len(CTL) + len(DIV) + 2, 21 + len(CTL) + 2  # log prescribing's column, measured 2009-11
    cases = [("exposure_1990_2007", dict(m, x=lg.d_tradeusch_pw.to_numpy(float), zv=lg.d_tradeotch_pw_lag.to_numpy(float)), None, None),
             ("synthetic_t404", m, mdt.SYNTH_FILES, None), ("window_2014_2021", m, mdt.MAIN_FILES, set(range(2014, 2022))),
             ("no_population_weights", dict(m, wt=np.ones(m["k"])), None, None), ("without_later_prescribing", dict(m, X=np.delete(m["X"], rx_x, 1), Xcat=np.delete(m["Xcat"], rx_c, 1)), None, None)]
    srow = []
    for name, mm, files, only in cases:  # None is the pooled main-run deaths; the others are annual cells, so wider bounds than the main run
        ys, pys = (y, py) if files is None else mdt.read_deaths(data, d["fips"], files, only)
        fl = mdt.sign_flips(mm["state"].max() + 1, 9999, SEED + 1)
        for k in (1, 5, 9):
            r = analyze(ys[k], pys, yq[k], pyq, mm, fl)
            if name in ("exposure_1990_2007", "synthetic_t404"):  # T3 has no meaning here: read T1 and T2 only
                r.update({c: None for c in ("PRE_rf", "PRE_se", "PRE_p", "T3_rf", "T3_se", "T3_p", "T3")})
            r["sensitivity"], r["suppressed_as"] = name, k
            srow.append(r)
    for name, keep in (("without_top_1pct_exposure", m["x"] < np.percentile(m["x"], 99)), ("without_top_5_leverage", top_leverage(m)[0])):
        mk, ck = without(m, keep)
        fl = mdt.sign_flips(mk["state"].max() + 1, 9999, SEED + 1)
        for k in (1, 5, 9):
            r = analyze(y[k][ck], py[ck], yq[k][ck], pyq[ck], mk, fl)  # main-run deaths
            r["sensitivity"], r["suppressed_as"] = name, k
            srow.append(r)
    with open(out / "trade_shock_sensitivities.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srow[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(srow)
    with open(out / "trade_shock_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
