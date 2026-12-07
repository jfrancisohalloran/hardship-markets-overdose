"""Follow-up to the trade shock test of code/24.

A1: T1 again, with inference that allows for correlated industry mix (Adao, Kolesar and Morales 2019, null imposed, sectors clustered at 3-digit SIC).
P1: did exposed places already have a rising trend, 1985-1989 to 1990-1994? F1: pooled T40.4 deaths. D1: disabled workers. S1, L1: suicide and alcohol deaths.

Modes:
  python code/25_trade_followup.py inputs <companion out folder> <ADH dta dir>
  python code/25_trade_followup.py sim <companion out folder> <ADH dta dir> <out csv> <reps>     fake outcomes only
  python code/25_trade_followup.py estimate <companion out folder> <ADH dta dir> <companion data folder> <out dir>
"""
import csv
import hashlib
import importlib.util
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ts", HERE / "24_trade_shock.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)
mdt = ts.mdt
SEED = 20261104
RAW = pathlib.Path.home() / "data/ds/raw"
POOLED = RAW / "wonder_pooled/20261102"
SSA = RAW / "ssa_oasdi/20261102/oasdi_state_county_table_4.json"
SSA_STATES = RAW / "ssa_oasdi/20261102/oasdi_state_county_table_2.json"
NCHS = RAW / "nchs_county_model/20261102/nchs_county_model_2003_2021.csv"
SHARES = RAW / "adh/20261102/shiftshare"
FROZEN = {POOLED / "cmf_od_1985_1989_county.tsv": "0bcedbb99de19814f7de1491c623fc3a", POOLED / "cmf_od_1990_1994_county.tsv": "b96870e4feda17e34ee21e5e792e57d4", POOLED / "cmf_od_1995_1998_county.tsv": "171eb03588d2c09e37f9cffdfb04b838",
          POOLED / "ucd_od_1999_2001_county.tsv": "b415bdd1335c30818cd5fca31246ea35", POOLED / "ucd_od_2010_2020_county.tsv": "d42805d162930370b006721ff8a9c25a",
          POOLED / "mcd_t404_2010_2020_county.tsv": "f5e65907f6c9776607da330805410328", POOLED / "mcd_t404_2014_2020_county.tsv": "a534a36e96a51a9a0493e2b00e079b30",
          POOLED / "ucd_suicide_1999_2001_county.tsv": "8422da4616f1a05f1e9d6521cc1ab99e", POOLED / "ucd_suicide_2010_2020_county.tsv": "bab3a4305410ce84a36fb31c52235694",
          POOLED / "ucd_alcohol_1999_2001_county.tsv": "74814af3c524b7ac70215e0748612398", POOLED / "ucd_alcohol_2010_2020_county.tsv": "3c00cf6a98fbd0490f8d3e7db0ffc9f9",
          SSA: "dbcd32b7671bbc9316658b9fe91708be", SSA_STATES: "1bfa1f3735a183b6695824ec629d9c0e", NCHS: "8da3028cc48dba29e83f2c5f10bb2dae"}
ANNUAL_2021 = {"wonder_sr_od_2018_2024.tsv": "58bbd8f7fdc48f072244e83f693d1449", "wonder_sr_synth_2018_2024.tsv": "c70a990b0f39edc6344b749a374ba0eb"}
FROZEN.update({SHARES / "adh_reg.csv": "9117f7838f489486a9442f6c483d1a38", SHARES / "adh_w.csv": "9b32b0722b43fc853662b871f08694d8", SHARES / "adh_sic.csv": "dd44c3e33e9f82406855f3b31e0f151c"})
SPELLING = {"Hitchock": "Hitchcock", "Hillsboro": "Hillsborough", "San Jaun": "San Juan", "Schnectady": "Schenectady", "Mountrial": "Mountrail", "Albermarle": "Albemarle"}


def add_shares(m, sum_control=False):
    """Industry shares in the same zone order, with zero columns dropped. Shocks are those that reproduce the instrument from the shares."""
    r = pd.read_csv(SHARES / "adh_reg.csv")
    W = np.loadtxt(SHARES / "adh_w.csv", delimiter=",")
    sic = pd.read_csv(SHARES / "adh_sic.csv").sic.to_numpy()
    idx = pd.Series(np.arange(len(r)), index=r.czone.astype(int)).reindex(m["cz"]).to_numpy()
    if np.isnan(idx.astype(float)).any() or np.abs(r.IV.to_numpy()[idx] - m["zv"]).max() > 1e-8:
        sys.exit("shares don't line up with the instrument")
    W = W[idx]
    keep = W.sum(0) > 0
    W, sic = W[:, keep], sic[keep]
    if sum_control:
        m = dict(m, X=np.column_stack([m["X"], W.sum(1)]))
    sw = np.sqrt(m["wt"])
    Q = np.linalg.qr(m["X"] * sw[:, None])[0]
    res = lambda v: v - Q @ (Q.T @ v)
    Wt = res(W * sw[:, None])
    zt = res(m["zv"] * sw)
    sect = np.unique([str(s)[:3] for s in sic], return_inverse=True)[1]
    return dict(m, W=W, akm=dict(sw=sw, res=res, Wt=Wt, zt=zt, xhat=np.linalg.pinv(Wt) @ zt, sect=sect))


def akm0(y, m):
    """Coefficient on the instrument and the test of zero with the null imposed: score over its variance across sectors."""
    a = m["akm"]
    yt = a["res"](y * a["sw"])
    num = a["zt"] @ yt
    u = np.bincount(a["sect"], a["xhat"] * (a["Wt"].T @ yt))
    t = num / np.sqrt(np.sum(u ** 2))
    return float(num / (a["zt"] @ a["zt"])), float(t), float(norm.sf(t))


def rise(y, m, flips, X=None):
    b, se, p = ts.rf_test(y, m, m["X"] if X is None else X, flips)
    return dict(b=b, se=se, p=p, holds=bool(p < .05 and b > 0))


def analyze(o, m, flips):
    """O: log rates at one bound for each outcome, and the bound-free disability and model series."""
    r = {}
    r["A1_b"], r["A1_t"], r["A1_p"] = akm0(o["later"], m)
    r["A1"] = bool(r["A1_p"] < .05 and r["A1_b"] > 0)
    for name, v in (("T1_state", o["later"]), ("P1", o["p9094"] - o["p8589"]), ("P_9598", o["p9598"] - o["p9094"]), ("P_long", o["p9598"] - o["p8589"]), ("F1", o["fent"]), ("S1", o["sui"]), ("L1", o["alc"]), ("S_change", o["sui"] - o["sui0"]), ("L_change", o["alc"] - o["alc0"])):
        x = rise(v, m, flips)
        r[name + "_b"], r[name + "_se"], r[name + "_p"], r[name + "_pos"] = x["b"], x["se"], x["p"], x["holds"]
    x = rise(o["fent"], m, flips, m["Xcat"])
    r["F_market_b"], r["F_market_p"] = x["b"], x["p"]
    r["P1"] = not r["P1_pos"]  # P1 holds if there's no detectable earlier rise
    r["F1"], r["S1"], r["L1"] = r["F1_pos"], r["S1_pos"], r["L1_pos"]
    return r


def fixed(m, flips, o):
    """Series with no suppression bound: disability and NCHS's modelled rates."""
    r = {}
    for name, v in (("D1", o["dis"]), ("M_later", o["model"]), ("M_change", o["model_change"])):
        x = rise(v, m, flips)
        r[name + "_b"], r[name + "_se"], r[name + "_p"], r[name + "_pos"] = x["b"], x["se"], x["p"], x["holds"]
    r["D1"] = r["D1_pos"]
    return r


def summary(r1, r9, f):
    """The follow-up's settings, fixed in advance."""
    both = lambda k: r1[k] and r9[k]
    return dict(A1=both("A1"), P1=both("P1"), F1=both("F1"), D1=f["D1"], S1=both("S1"), L1=both("L1"),
                strength="survives" if both("A1") and both("P1") else ("not_survives" if not (r1["A1"] or r9["A1"]) or not (r1["P1"] or r9["P1"]) else "mixed"),
                reach="broad" if both("S1") and both("L1") else ("not_found_beyond" if not (r1["S1"] or r9["S1"] or r1["L1"] or r9["L1"]) else "partial"))


def sim(onea, dta, out, reps):
    m = add_shares(ts.inputs(onea, dta))
    d, k = m["d"], m["k"]
    n = len(d["fips"])
    flips = mdt.sign_flips(m["state"].max() + 1, 999, SEED)
    z = mdt.z(m["zv"])[m["inv"]]
    pop = d["pop2000"]
    base = m["W"].std(0)
    WORLDS = {"none": {}, "true_.06": dict(b=.06), "true_.10": dict(b=.10), "already_rising_.06": dict(tr=.06), "already_rising_.12": dict(tr=.12), "already_rising_and_true": dict(tr=.06, b=.06),
              "sector_shock_.10": dict(sec=.10), "sector_shock_.20": dict(sec=.20), "sector_shock_and_true": dict(sec=.10, b=.10), "fentanyl_only": dict(fb=.15), "bundle": dict(b=.06, sb=.06, ab=.06), "disability": dict(db=.03), "pop_curve": dict(pc=.15), "sector_shock_.50": dict(sec=.50), "sector_shock_1.0": dict(sec=1.0),
              "already_rising_.012": dict(tr=.012), "already_rising_.024": dict(tr=.024), "pop_curve_.05": dict(pc=.05), "pop_curve_.02": dict(pc=.02), "sector_equal_variance_.20": dict(sec=.20, eq=1), "levels_already_different_.06": dict(lv=.06)}
    RATE = dict(later=20e-5, p=2.2e-5, fent=4.0e-5, sui=14e-5, alc=9e-5)  # per year; the earlier and fentanyl rates are set to about the files' suppressed shares
    lp = mdt.z(np.log(pop))
    rows = []

    def cell(lam, rng):
        c = rng.poisson(rng.gamma(5.0, lam / 5.0))
        return {b: np.where((c >= 1) & (c <= 9), b, c) for b in (1, 9)}

    for w, a in WORLDS.items():
        tally = []
        for rep in range(reps):
            rng = np.random.default_rng([SEED, list(WORLDS).index(w), rep])
            nu = rng.normal(0, 1, k)[m["inv"]] * .15 + rng.normal(0, .25, m["state"].max() + 1)[m["state"]][m["inv"]] + rng.normal(0, .30, n)
            shared = 0
            if "sec" in a:
                draw = rng.normal(0, 1, m["W"].shape[1])
                s = m["W"] @ (draw if "eq" in a else draw * np.where(base > 0, 1 / base, 0) / np.sqrt(m["W"].shape[1]))
                shared = a["sec"] * mdt.z(s)[m["inv"]]
            c = a.get("pc", 0) * lp ** 2
            tr = a.get("tr", 0) * z
            eff = a.get("b", 0) * z
            eta = lambda rate, later=0, t=0: np.log(rate) + nu + c + a.get("lv", 0) * z + later + t * tr  # t: years of trend, in steps of five years
            P = {}
            P["p8589"], P["p9094"], P["p9598"] = cell(5 * np.exp(eta(RATE["p"], 0, 0)) * pop, rng), cell(5 * np.exp(eta(RATE["p"], 0, 1)) * pop, rng), cell(4 * np.exp(eta(RATE["p"] * 1.2, 0, 2)) * pop, rng)
            later = cell(11 * np.exp(eta(RATE["later"], eff + shared, 5)) * pop, rng)
            fent = cell(12 * np.exp(eta(RATE["fent"], eff + shared + a.get("fb", 0) * z, 5)) * pop, rng)
            sui, sui0 = cell(11 * np.exp(eta(RATE["sui"], shared + a.get("sb", 0) * z, 0)) * pop, rng), cell(3 * np.exp(eta(RATE["sui"], 0, 0)) * pop, rng)
            alc, alc0 = cell(11 * np.exp(eta(RATE["alc"], shared + a.get("ab", 0) * z, 0)) * pop, rng), cell(3 * np.exp(eta(RATE["alc"], 0, 0)) * pop, rng)
            res = {}
            for b in (1, 9):
                g = lambda x, yrs: ts.rate(x[b], yrs * pop, m)
                o = dict(later=g(later, 11), p8589=g(P["p8589"], 5), p9094=g(P["p9094"], 5), p9598=g(P["p9598"], 4), fent=g(fent, 12), sui=g(sui, 11), sui0=g(sui0, 3), alc=g(alc, 11), alc0=g(alc0, 3))
                res[b] = analyze(o, m, flips)
            dis = a.get("db", 0) * mdt.z(m["zv"]) + rng.normal(0, .10, k) + rng.normal(0, .05, m["state"].max() + 1)[m["state"]]
            f = fixed(m, flips, dict(dis=dis, model=dis, model_change=dis))
            s = summary(res[1], res[9], f)
            tally.append(dict(s, T1=res[1]["T1_state_pos"] and res[9]["T1_state_pos"], sp=float(np.mean(P["p8589"][1] == 1)), sf=float(np.mean(fent[1] == 1))))
        row = dict(world=w)
        for key in ("T1", "A1", "P1", "F1", "D1", "S1", "L1"):
            row[key] = round(float(np.mean([x[key] for x in tally])), 3)
        for v in ("survives", "mixed", "not_survives"):
            row[v] = round(float(np.mean([x["strength"] == v for x in tally])), 3)
        for v in ("broad", "partial", "not_found_beyond"):
            row[v] = round(float(np.mean([x["reach"] == v for x in tally])), 3)
        row["suppressed_earlier"] = round(float(np.mean([x["sp"] for x in tally])), 3)
        row["suppressed_fentanyl"] = round(float(np.mean([x["sf"] for x in tally])), 3)
        rows.append(row)
        print(row, flush=True)
    with open(out, "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def read_pooled(path, fips):
    """As in 24, except that a county WONDER marks Missing counts as no deaths and no person-years in that window."""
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
            if r["deaths"] == "Missing":
                if fp != "04012" or "1985" not in str(path):
                    sys.exit(f"{fp} unexpectedly Missing in {path}")
                continue
            py[i] = float(r["population"])
            for k in y:
                y[k][i] = k if r["deaths"] == "Suppressed" else float(r["deaths"])
    if (seen != 1).any():
        sys.exit(f"{(seen != 1).sum()} counties don't have exactly one row in {path}")
    return y, py


def disability(d, m):
    """Change in log disabled workers per person, December 2000 to the mean of December 2010-2021. County names key 2000, which has no codes.
    From 2010 a county and an independent city share a name, so the code tells them apart. DC appears only in the state table."""
    data = json.loads(SSA.read_text())["data"]
    norm_name = lambda s: re.sub(r"[^a-z]", "", SPELLING.get(s, s).lower().replace("saint", "st").replace("ste.", "st"))
    is_city = lambda a: (a[:2] == "51" and a[2:] >= "500") or a in ("24510", "29510")
    key = {(x["state_or_area"], norm_name(x["county_or_city"] + (" City" if is_city(x["ansi"]) else ""))): x["ansi"] for x in data if x["month"] == "2010-12" and x["ansi"]}
    key[("Virginia", norm_name("Clifton Forge City"))] = "51005"  # merged into Alleghany in 2001
    key.update({("Virginia", norm_name("Poquoson")): "51735", ("Virginia", norm_name("Manassas")): "51683", ("Virginia", norm_name("Manassas City")): "51685"})  # 2000's labels: this last is Manassas Park
    idx = {f: i for i, f in enumerate(d["fips"])}
    early, late = np.zeros(len(idx)), np.zeros(len(idx))
    add = lambda i, yr, v: early.__setitem__(i, early[i] + v) if yr == 2000 else late.__setitem__(i, late[i] + v / 12)
    for x in data:
        yr = int(x["month"][:4])
        if x["county_or_city"] == "State total" or (yr != 2000 and not 2010 <= yr <= 2021):
            continue
        code = x["ansi"] or key.get((x["state_or_area"], norm_name(x["county_or_city"])))
        if code in idx:
            add(idx[code], yr, x["persons_di_workers"] or 0)
    dc = {int(x["month"][:4]): x["persons_di_workers"] for x in json.loads(SSA_STATES.read_text())["data"] if x["state_or_area"] == "District of Columbia"}
    later_dc = [v for y, v in dc.items() if 2010 <= y <= 2021]  # the state table has no 2010 row
    if "11001" in idx:
        early[idx["11001"]], late[idx["11001"]] = dc[2000], sum(later_dc) / len(later_dc)
    return early, late


def model_rates(d):
    """NCHS's modelled rates by county and year."""
    idx = {f: i for i, f in enumerate(d["fips"])}
    t = pd.read_csv(NCHS, dtype={"FIPS": str})
    t["FIPS"] = t.FIPS.str.zfill(5)
    t = t[t.FIPS.isin(idx)]
    t["i"] = t.FIPS.map(idx)
    t["rate"] = pd.to_numeric(t["Model-based Death Rate"].astype(str).str.replace(",", ""), errors="coerce")
    t["pop"] = pd.to_numeric(t["Population"].astype(str).str.replace(",", ""), errors="coerce")
    return t.dropna(subset=["rate", "pop"])




def main():
    mode = sys.argv[1]
    if mode == "sim":
        return sim(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    m = add_shares(ts.inputs(sys.argv[2], sys.argv[3]))
    if mode == "estimate":
        for path, h in FROZEN.items():
            if hashlib.md5(path.read_bytes()).hexdigest() != h:
                sys.exit(f"{path.name} has changed since the predictions were written")
    if mode == "inputs":
        fake = np.random.default_rng(1).normal(size=m["k"])
        a = m["akm"]
        print("sectors", m["W"].shape[1], "clusters", a["sect"].max() + 1, "rank after controls", np.linalg.matrix_rank(a["Wt"]), "shocks reproduce the instrument: max gap", float(np.abs(a["Wt"] @ a["xhat"] - a["zt"]).max()))
        print("fake outcome: coefficient, t, p", akm0(fake, m), "state-clustered", ts.rf_test(fake, m, m["X"], mdt.sign_flips(m["state"].max() + 1, 999, SEED))[:2])
        lev = a["xhat"] ** 2 * np.sum(a["Wt"] ** 2, 0)
        print("top 5 sectors' share of shock variation", round(float(np.sort(lev)[-5:].sum() / lev.sum()), 3))
        early, late = disability(m["d"], m)
        print("disability: counties with none in 2000", int((early == 0).sum()), "in 2010-2021", int((late == 0).sum()), "; national ratio later/2000", round(float(late.sum() / early.sum()), 2))
        ee = np.bincount(m["inv"], early, m["k"])
        print("zones with no disabled workers in 2000", int((ee == 0).sum()))
        return
    if mode != "estimate":
        sys.exit("mode must be inputs, sim or estimate")
    data, out = sys.argv[4], pathlib.Path(sys.argv[5])
    for n, h in ANNUAL_2021.items():
        if hashlib.md5((pathlib.Path(data) / n).read_bytes()).hexdigest() != h:
            sys.exit(f"{n} has changed since the predictions were written")
    d = m["d"]
    flips = mdt.sign_flips(m["state"].max() + 1, 9999, SEED)
    rd = lambda n: read_pooled(POOLED / n, d["fips"])
    y21, py21 = mdt.read_deaths(data, d["fips"], (("wonder_sr_od_2018_2024.tsv", (2021,)),))
    f21, pf21 = mdt.read_deaths(data, d["fips"], (("wonder_sr_synth_2018_2024.tsv", (2021,)),))
    pool, ppy = rd("ucd_od_2010_2020_county.tsv")
    fp, fpy = rd("mcd_t404_2010_2020_county.tsv")
    fq, fqy = rd("mcd_t404_2014_2020_county.tsv")
    win = {w: rd(f"cmf_od_{w}_county.tsv") for w in ("1985_1989", "1990_1994", "1995_1998")}
    s1, s1y = rd("ucd_suicide_2010_2020_county.tsv")
    s0, s0y = rd("ucd_suicide_1999_2001_county.tsv")
    a1, a1y = rd("ucd_alcohol_2010_2020_county.tsv")
    a0, a0y = rd("ucd_alcohol_1999_2001_county.tsv")
    res = {}
    pop = d["pop2000"]
    pm = lambda v: np.bincount(m["inv"], v * pop, m["k"]) / np.bincount(m["inv"], pop, m["k"])
    lc = np.log(pop)
    m_size = add_shares(dict(m, X=np.column_stack([m["X"], pm(lc), pm(lc ** 2)])))  # the county size sensitivity
    m_sum = add_shares(m, sum_control=True)
    m_unw = add_shares(dict(m, wt=np.ones(m["k"])))
    for b in (1, 5, 9):
        o = dict(later=ts.rate(pool[b] + y21[b], ppy + py21, m), p8589=ts.rate(win["1985_1989"][0][b], win["1985_1989"][1], m), p9094=ts.rate(win["1990_1994"][0][b], win["1990_1994"][1], m), p9598=ts.rate(win["1995_1998"][0][b], win["1995_1998"][1], m),
                 fent=ts.rate(fp[b] + f21[b], fpy + pf21, m), sui=ts.rate(s1[b], s1y, m), sui0=ts.rate(s0[b], s0y, m), alc=ts.rate(a1[b], a1y, m), alc0=ts.rate(a0[b], a0y, m))
        res[b] = analyze(o, m, flips)
        res[b]["suppressed_as"] = b
        x = rise(ts.rate(fq[b] + f21[b], fqy + pf21, m), m, flips)
        res[b]["F_2014_b"], res[b]["F_2014_p"] = x["b"], x["p"]
        res[b]["A1_unweighted_b"], _, res[b]["A1_unweighted_p"] = akm0(o["later"], m_unw)
        res[b]["A1_sum_of_shares_b"], _, res[b]["A1_sum_of_shares_p"] = akm0(o["later"], m_sum)
        r2 = analyze(o, m_size, flips)
        res[b].update({"SIZE_" + c: r2[c] for c in ("T1_state_b", "T1_state_p", "A1_b", "A1_p", "F1_b", "F1_p", "S1_b", "S1_p", "L1_b", "L1_p")})
    early, late = disability(d, m)
    pop0, popl = d["pop2000"], (ppy + py21) / 12
    zone = lambda v: np.bincount(m["inv"], v, m["k"])
    dis = np.log(np.maximum(zone(late), .5) / zone(popl)) - np.log(np.maximum(zone(early), .5) / zone(pop0))
    t = model_rates(d)
    def mean_rate(lo, hi):
        g = t[t.Year.between(lo, hi)]
        return np.log(np.bincount(g.i.map(lambda i: m["inv"][i]), g["rate"] * g["pop"], m["k"]) / np.bincount(g.i.map(lambda i: m["inv"][i]), g["pop"], m["k"]))
    later_m, early_m = mean_rate(2010, 2021), mean_rate(2003, 2005)
    fx = fixed(m, flips, dict(dis=dis, model=later_m, model_change=later_m - early_m))
    s = summary(res[1], res[9], fx)
    with open(out / "trade_followup_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[1]), lineterminator="\n")
        w.writeheader()
        w.writerows(res.values())
    with open(out / "trade_followup_fixed.json", "w") as f:
        json.dump(dict(fixed=fx, summary=s), f, indent=1)
    for b in res:
        print(res[b])
    print(fx)
    print(s)


if __name__ == "__main__":
    main()
