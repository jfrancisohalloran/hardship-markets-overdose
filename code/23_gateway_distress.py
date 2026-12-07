"""Does access to mail gateways absorb distress's relation with fentanyl deaths?

Synthetic-opioid deaths (T40.4), pooled by county over 2014-2021, with state effects. Access: minus log(1 + road time) to the nearest of the six lower-48 CBP international mail
facilities, standardized. Placebos: six of the 100 largest counties, 999 draws. Uses the fit, score test, resampling and reading functions of 19_market_distress_test.py.

Modes:
  python code/23_gateway_distress.py inputs <companion out folder>
  python code/23_gateway_distress.py sim <companion out folder> <out csv> <reps> <workers>       fake outcomes only
  python code/23_gateway_distress.py estimate <companion out folder> <companion data folder> <out dir>
"""
import csv
import importlib.util
import multiprocessing as mp
import os
import pathlib
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mdt", HERE / "19_market_distress_test.py")
mdt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdt)
MAIL = ("36081", "34013", "17031", "12086", "06037", "06081")  # Queens (JFK), Essex (Newark), Cook, Miami-Dade, Los Angeles, San Mateo; the companion study's 31_mail_facilities.py
FILES = (("wonder_mcd_synth_t404.tsv", tuple(range(2014, 2021))), ("wonder_sr_synth_2018_2024.tsv", (2021,)))
SEED = 20261102


def access(T, idx):
    return mdt.z(-np.log1p(T[:, idx].min(axis=1)))


def placebo_access(d, T, draws, rng):
    order = np.argsort(-d["pop2000"])[:100]
    return np.column_stack([access(T, rng.choice(order, 6, replace=False)) for _ in range(draws)])


def analyze(y, off, d, a, Ap, flips, boots):
    res = {}
    ctl = mdt.controls(d)
    s_i, k = d["state_i"], d["state_i"].max() + 1
    X0 = np.column_stack([d["distress"], ctl])
    # F1: access within state, given distress: wild score test, and against placebo gateways
    b, _, se = mdt.fit(y, off, np.column_stack([a, X0]), s_i, s_i, k)
    res["F1_beta"], res["F1_se"] = float(b[0]), float(se[0])
    res["F1_wild_p"] = mdt.score_test(y, off, a, X0, s_i, s_i, k, flips)
    _, mu, _ = mdt.fit(y, off, X0, s_i, None, k)
    r = y - mu
    sw = np.bincount(s_i, mu, k)
    S = (a - (np.bincount(s_i, mu * a, k) / sw)[s_i]) @ r
    Sp = (Ap - (np.stack([np.bincount(s_i, mu * Ap[:, j], k) for j in range(Ap.shape[1])], axis=1) / sw[:, None])[s_i]).T @ r
    res["F1_placebo_p"] = float((1 + np.sum(Sp >= S)) / (len(Sp) + 1))
    res["F1"] = bool(res["F1_wild_p"] < 0.05 and res["F1_placebo_p"] < 0.05 and b[0] > 0)
    # FD: distress given access; G: distress without it, both within state
    res["FD_beta"], res["FD_se"] = float(b[1]), float(se[1])
    Xa = np.column_stack([a, ctl])
    res["FD_p"] = mdt.score_test(y, off, d["distress"], Xa, s_i, s_i, k, flips)
    res["FD"] = bool(res["FD_p"] < 0.05 and b[1] > 0)
    b0, _, se0 = mdt.fit(y, off, X0, s_i, s_i, k)
    res["G_beta"], res["G_se"] = float(b0[0]), float(se0[0])
    res["G_p"] = mdt.score_test(y, off, d["distress"], ctl, s_i, s_i, k, flips)
    res["G"] = bool(res["G_p"] < 0.05 and b0[0] > 0)
    res["A"] = float(1 - b[1] / b0[0]) if b0[0] > 0 else float("nan")
    res["A_lo"], res["A_hi"], res["A_undefined"] = float("nan"), float("nan"), float("nan")
    if res["G"]:
        Xf = np.column_stack([a, X0])
        A = []
        for idx in boots:
            g = s_i[idx]
            bf, _, _ = mdt.fit(y[idx], off[idx], Xf[idx], g, None, k, iters=12)
            bn, _, _ = mdt.fit(y[idx], off[idx], X0[idx], g, None, k, iters=12)
            A.append(1 - bf[1] / bn[0] if bn[0] > 0 else np.nan)
        res["A_undefined"] = float(np.mean(np.isnan(A)))
        if res["A_undefined"] < 1:
            res["A_lo"], res["A_hi"] = float(np.nanpercentile(A, 5)), float(np.nanpercentile(A, 95))
    res["reading"] = reading(res)
    return res


def reading(r):
    """G and A are reported, not read: holding access tends to raise distress's coefficient, so A can't show absorption."""
    if r["F1"]:
        return "both" if r["FD"] else "access_only"
    return "distress_only" if r["FD"] else "neither"


WORLDS = {"distress": dict(bd=.20), "access": dict(ba=.30), "both": dict(bd=.20, ba=.30), "realistic_both": dict(bd=.12, ba=.10), "size_only": dict(sz=.30), "urban_only": dict(ur=.40),
          "placebo_gateway": dict(pg=.30), "strong_access": dict(ba=.60), "nothing": dict(), "harder_both": dict(bd=.20, ba=.30, ssd=.40, csd=.50, trend=True), "harder_nothing": dict(ssd=.40, csd=.50, trend=True),
          "real_trend_both": dict(bd=.12, ba=.10, ssd=.50, csd=.60, steep=True), "real_trend_access": dict(ba=.10, ssd=.50, csd=.60, steep=True), "real_trend_distress": dict(bd=.12, ssd=.50, csd=.60, steep=True), "real_trend_nothing": dict(ssd=.50, csd=.60, steep=True)}
G = {}


def init(onea):
    d = mdt.load_inputs(onea)
    T = mdt.network(onea, d["fips"])
    rng = np.random.default_rng(SEED)
    G.update(d=d, T=T, a=access(T, np.where(np.isin(d["fips"], MAIL))[0]), Ap=placebo_access(d, T, 199, rng), flips=mdt.sign_flips(d["state_i"].max() + 1, 999, SEED + 1), boots=mdt.boot_indices(d, 99, SEED + 2))


def one(arg):
    world, rep = arg
    d, a = G["d"], G["a"]
    w = WORLDS[world]
    rng = np.random.default_rng([SEED, list(WORLDS).index(world), rep])
    n, k = len(a), d["state_i"].max() + 1
    # a lower fake rate than all overdoses, as for fentanyl over 8 years, so suppression is heavier
    eta = np.log(10e-5) + rng.normal(0, w.get("ssd", .25), k)[d["state_i"]] + rng.normal(0, w.get("csd", .30), n) + w.get("bd", 0) * d["distress"] + w.get("ba", 0) * a
    if "sz" in w:
        eta += w["sz"] * mdt.z(np.log(d["pop2000"]))
    if "ur" in w:
        eta += w["ur"] * (d["urbrur"] == "lg_metro")
    if "pg" in w:
        eta += w["pg"] * G["Ap"][:, rng.integers(G["Ap"].shape[1])]
    pop = d["pop2000"]
    y = {1: np.zeros(n), 9: np.zeros(n)}
    for t in range(8):
        tr = np.exp(0.8 * (t / 7 - 0.5)) if w.get("trend") else 1.0
        if w.get("steep"):  # rising about 12-fold over the window, as fentanyl deaths did
            tr = np.exp(2.5 * (t / 7 - 0.5))
        c = rng.poisson(rng.gamma(5.0, tr * np.exp(eta) * pop / 5.0))
        for key in y:
            y[key] += np.where((c >= 1) & (c <= 9), key, c)
    off = np.log(8 * pop)
    r1 = analyze(y[1], off, d, a, G["Ap"], G["flips"], G["boots"])
    r9 = analyze(y[9], off, d, a, G["Ap"], G["flips"], G["boots"])
    return dict(world=world, F1=r1["F1"] and r9["F1"], FD=r1["FD"] and r9["FD"], G=r1["G"] and r9["G"], v=mdt.overall(r1["reading"], r9["reading"]), a1=r1["A"], a9=r9["A"], f1=r1["F1_beta"], f9=r9["F1_beta"])




def main():
    mode, onea = sys.argv[1], sys.argv[2]
    if mode == "sim":
        out, reps, workers = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        with mp.get_context("fork").Pool(workers, initializer=init, initargs=(onea,)) as p:
            res = p.map(one, [(w, r) for w in WORLDS for r in range(reps)], chunksize=4)
        rows = []
        for w in WORLDS:
            x = [r for r in res if r["world"] == w]
            row = dict(world=w, F1=round(float(np.mean([r["F1"] for r in x])), 3), FD=round(float(np.mean([r["FD"] for r in x])), 3), G=round(float(np.mean([r["G"] for r in x])), 3),
                       f_low=round(float(np.median([r["f1"] for r in x])), 3), f_high=round(float(np.median([r["f9"] for r in x])), 3), A_low=round(float(np.nanmedian([r["a1"] for r in x])), 3), A_high=round(float(np.nanmedian([r["a9"] for r in x])), 3))
            for v in ("access_only", "both", "distress_only", "neither", "unsettled"):
                row["v_" + v] = round(float(np.mean([r["v"] == v for r in x])), 3)
            rows.append(row)
            print(row)
        with open(out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(rows)
        return
    d = mdt.load_inputs(onea)
    T = mdt.network(onea, d["fips"])
    idx = np.where(np.isin(d["fips"], MAIL))[0]
    a = access(T, idx)
    if mode == "inputs":
        print("gateways found", len(idx), "; corr access, distress", round(float(np.corrcoef(a, d["distress"])[0, 1]), 3), "; corr access, log population", round(float(np.corrcoef(a, np.log(d["pop2000"]))[0, 1]), 3))
        pw = d["pop2000"]
        m = np.bincount(d["state_i"], a * pw) / np.bincount(d["state_i"], pw)
        u = np.bincount(d["state_i"], a) / np.bincount(d["state_i"])
        print("share of access variance within state: unweighted", round(float(np.var(a - u[d["state_i"]]) / np.var(a)), 3), "; population-weighted", round(float(np.average((a - m[d["state_i"]]) ** 2, weights=pw) / np.average((a - np.average(a, weights=pw)) ** 2, weights=pw)), 3))
        return
    if mode != "estimate":
        sys.exit("mode must be inputs, sim or estimate")
    data, out = sys.argv[3], pathlib.Path(sys.argv[4])
    y, py = mdt.read_deaths(data, d["fips"], FILES)
    rng = np.random.default_rng(SEED)
    Ap = placebo_access(d, T, 999, rng)
    flips = mdt.sign_flips(d["state_i"].max() + 1, 9999, SEED + 1)
    boots = mdt.boot_indices(d, 999, SEED + 2)
    rows = []
    for k in (1, 5, 9):
        r = analyze(y[k], np.log(py), d, a, Ap, flips, boots)
        r["suppressed_as"], r["window"] = k, "2014_2021"
        rows.append(r)
    for r in rows:
        r["overall_reading"] = mdt.overall(rows[0]["reading"], rows[2]["reading"])
    ys, pys = mdt.read_deaths(data, d["fips"], FILES, set(range(2014, 2019)))  # named sensitivity: before 2020-21 carry the pooled window
    for k in (1, 5, 9):
        r = analyze(ys[k], np.log(pys), d, a, Ap, flips, boots)
        r["suppressed_as"], r["window"], r["overall_reading"] = k, "2014_2018", mdt.overall(*[analyze(ys[b], np.log(pys), d, a, Ap, flips, boots)["reading"] for b in (1, 9)]) if k == 1 else ""
        rows.append(r)
    with open(out / "gateway_distress_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
