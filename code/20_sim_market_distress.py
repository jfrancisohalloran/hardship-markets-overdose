"""Simulation checks of code/19's tests on fake outcomes, using code/19. Public inputs only; no real death is read.

Each world draws county-year counts over 12 years from a negative binomial, applies WONDER's suppression of 1-9, pools, and runs code/19_market_distress_test.py's analyze().
Reports the share of runs in which each test holds at both suppression bounds, and the reading of the results.

Usage: python code/20_sim_market_distress.py <companion out folder> <out csv> [reps] [workers]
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

spec = importlib.util.spec_from_file_location("mdt", pathlib.Path(__file__).resolve().parent / "19_market_distress_test.py")
mdt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdt)

# Settings: rate 20 per 100,000, state SD .25, county SD .30, negative binomial theta 5, unless a world says otherwise.
# bd: log rate per SD of distress. g: log rate per unit of the score, whose SD across counties is about 1.7. sm: catchment noise. The rest are named below.
WORLDS = {
    "despair": dict(bd=0.25),
    "market": dict(g=0.20, sm=0.20),
    "market_compositional": dict(g=0.20, sm=0.20, bm=0.40),
    "both": dict(bd=0.25, g=0.20, sm=0.20),
    "geography_only": dict(bd=0.25, sp=0.25),
    "east_west": dict(bd=0.25, ew=0.50),
    "smooth_position": dict(bd=0.25, pos=0.30),
    "small_market": dict(bd=0.25, g=0.10, sm=0.10),
    "weak_distress_market": dict(bd=0.08, g=0.20, sm=0.20),
    "weak_distress_only": dict(bd=0.08),
    "market_noise_only": dict(bd=0.25, sm=0.20),
    "size_gradient": dict(sz=-0.25),
    "distress_surface": dict(ds=0.30),
    "market_absorbs": dict(g=0.20, sm=0.20, mix=0.40),
    "realistic_distress": dict(bd=0.12),
    "realistic_distress_market": dict(bd=0.12, g=0.20, sm=0.20),
    "harder_both": dict(bd=0.25, g=0.20, sm=0.20, ssd=0.40, csd=0.50, trend=True),
    "harder_despair": dict(bd=0.25, ssd=0.40, csd=0.50, trend=True),
    "harder_nothing": dict(ssd=0.40, csd=0.50, trend=True),
    "curved_size": dict(q=0.20),
    "nothing": dict(),
}
D = T = LAB = TIM = P = F = B = None


def init(onea):
    global D, T, LAB, TIM, P, F, B
    D = mdt.load_inputs(onea)
    T = mdt.network(onea, D["fips"])
    rng = np.random.default_rng(mdt.SEED)
    LAB, TIM = mdt.placebos(D, T, 199, rng)
    P = mdt.permute_within_region(D["score_city"], D["region_city"], rng, 999)
    F = mdt.sign_flips(D["state_i"].max() + 1, 999, mdt.SEED + 1)
    B = mdt.boot_indices(D, 99, mdt.SEED + 2)


def draw(world, rng):
    n = len(D["fips"])
    w = WORLDS[world]
    k = D["state_i"].max() + 1
    eta = np.log(20e-5) + rng.normal(0, w.get("ssd", 0.25), k)[D["state_i"]] + rng.normal(0, w.get("csd", 0.30), n)
    if "q" in w:
        eta += w["q"] * mdt.z(np.log(D["pop2000"])) ** 2
    eta += w.get("bd", 0) * D["distress"]
    eta += w.get("g", 0) * D["score_city"][D["city_i"]] + rng.normal(0, 1, 22)[D["city_i"]] * w.get("sm", 0)
    if "bm" in w:
        m = np.bincount(D["city_i"], D["distress"], 22) / np.bincount(D["city_i"], minlength=22)
        eta += w["bm"] * m[D["city_i"]] / m.std()
    if "sp" in w:
        eta += rng.normal(0, 1, 22)[LAB[rng.integers(LAB.shape[0])]] * w["sp"]
    if "ew" in w:
        eta += w["ew"] * (D["region_city"][D["city_i"]] == "EAST")
    if "sz" in w:
        eta += w["sz"] * mdt.z(np.log(D["pop2000"]))
    if "ds" in w:  # a smooth surface that resembles distress, with no county effect of distress
        s = np.array([D["distress"][np.argsort(np.abs(D["cx"] - D["cx"][i]))[:150]].mean() for i in range(n)])
        eta += w["ds"] * mdt.z(s)
    if "mix" in w:  # market effects carrying distress: the catchment's population-weighted distress drives deaths, with no within-catchment effect
        pw = np.bincount(D["city_i"], D["distress"] * D["pop2000"], 22) / np.bincount(D["city_i"], D["pop2000"], 22)
        eta += w["mix"] * mdt.z(pw)[D["city_i"]]
    if "pos" in w:
        eta += w["pos"] * mdt.z(D["cx"]) + w["pos"] * rng.normal() * mdt.z(D["cx"]) ** 2
    pop = np.nan_to_num(D["pop2000"], nan=1000.0)
    theta = 5.0
    y = {1: np.zeros(n), 9: np.zeros(n)}
    for yr in range(12):
        tr = np.exp(0.8 * (yr / 11 - 0.5)) if w.get("trend") else 1.0  # rates rising over the window
        lam = rng.gamma(theta, tr * np.exp(eta) * pop / theta)
        c = rng.poisson(lam)
        for key in y:
            y[key] += np.where((c >= 1) & (c <= 9), key, c)
    return y, np.log(12 * pop)


def one(a):
    world, rep = a
    rng = np.random.default_rng([mdt.SEED, list(WORLDS).index(world), rep])
    y, off = draw(world, rng)
    r1 = mdt.analyze(y[1], off, D, LAB, TIM, P, F, B, placebo_a=False)
    r9 = mdt.analyze(y[9], off, D, LAB, TIM, P, F, B, placebo_a=False)
    out = dict(world=world, rep=rep, A1=r1["A"], A9=r9["A"], b1=r1["D1_beta"], b9=r9["D1_beta"], v=mdt.overall(r1["reading"], r9["reading"]))
    for t in ("M1", "M2", "D1", "G"):
        out[t] = r1[t] and r9[t]
    return out


def main():
    onea, out = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    jobs = [(w, r) for w in WORLDS for r in range(reps)]
    with mp.get_context("fork").Pool(workers, initializer=init, initargs=(onea,)) as p:
        res = p.map(one, jobs, chunksize=4)
    rows = []
    for w in WORLDS:
        x = [r for r in res if r["world"] == w]
        row = dict(world=w, reps=len(x))
        for t in ("M1", "M2", "D1", "G"):
            row[t] = round(float(np.mean([r[t] for r in x])), 3)
        row["A_low"] = round(float(np.nanmedian([r["A1"] for r in x])), 3)
        row["A_high"] = round(float(np.nanmedian([r["A9"] for r in x])), 3)
        row["D1_beta_low"] = round(float(np.median([r["b1"] for r in x])), 3)
        row["D1_beta_high"] = round(float(np.median([r["b9"] for r in x])), 3)
        for v in ("market", "both", "despair", "market_no_distress", "neither", "unsettled"):
            row["v_" + v] = round(float(np.mean([r["v"] == v for r in x])), 3)
        rows.append(row)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
