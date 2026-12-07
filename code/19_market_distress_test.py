"""Test of market and distress for US counties.

Deaths: WONDER drug overdose counts by county, pooled over 2010-2021. A cell of 1-9 is suppressed, so each test is run with those cells set to 1, 5 and 9; a prediction
holds only if it holds at both 1 and 9, and the reading is taken at each bound. Poisson model with an offset of person-years; a single set of fixed effects is absorbed by weighted demeaning.
Tests: M1 (market score within state, by permutation), M2 (real catchments against placebo catchments), D1 (distress within market, by wild score bootstrap over states).
Attenuation A has a state-bootstrap interval, and its placebo comparison is descriptive.

Modes:
  python code/19_market_distress_test.py inputs <companion out folder>           input checks only; never reads a death
  python code/19_market_distress_test.py estimate <companion out folder> <companion data folder> <out dir>
  python code/19_market_distress_test.py sens <companion out folder> <companion data folder> <out dir>       the same, for the named sensitivities
"""
import csv
import hashlib
import pathlib
import sys

import numpy as np
from scipy import stats

SEED = 20261102
ROOT = pathlib.Path(__file__).resolve().parent.parent
MD5 = {"market_city_2000_2003.csv": "d1e379e2800eb026764179156d557544", "county_market.csv": "b4ff7c8be7eda616c881e766c5112912", "county_analysis.csv": "441a63b8cc9e076db78e0843d184d18b", "network.npz": "7d5f504cbb4473250ac992eb3a34fa1f"}


def z(x):
    return (x - np.mean(x)) / np.std(x)


def load_inputs(onea):
    """County measures: never reads dr, fentanyl or any death column."""
    onea = pathlib.Path(onea)
    for path in (ROOT / "out/market_city_2000_2003.csv", ROOT / "out/county_market.csv", onea / "county_analysis.csv", onea / "network.npz"):
        if hashlib.md5(path.read_bytes()).hexdigest() != MD5[path.name]:
            sys.exit(f"{path.name} has changed since the predictions were written")
    with open(ROOT / "out/county_market.csv", newline="") as f:
        cm = list(csv.DictReader(f))
    want = ("fips", "st", "econ_distress", "fam_distress", "rx_log", "age65_pct", "nhw_pct", "urbrur", "pop2000", "cx")
    with open(onea / "county_analysis.csv", newline="") as f:
        ca = {r["fips"].zfill(5): {k: r[k] for k in want} for r in csv.DictReader(f)}
    cm = [r for r in cm if r["fips"] in ca]
    d = {"fips": np.array([r["fips"] for r in cm]), "city": np.array([r["nearest_city"] for r in cm]), "state": np.array([r["state"] for r in cm])}
    for k in ("econ_distress", "fam_distress", "rx_log", "age65_pct", "nhw_pct", "pop2000", "cx"):
        d[k] = np.array([float(ca[r["fips"]][k] or "nan") for r in cm])
    d["urbrur"] = np.array([ca[r["fips"]]["urbrur"] for r in cm])
    d["time"] = np.array([float(r["time_units"]) for r in cm])
    cities = sorted(set(d["city"]))
    sa = {r["nearest_city"]: float(r["sa_share"]) for r in cm}
    meas = {r["nearest_city"]: (float(r["purity_pct"]), float(r["price_usd_per_mg_pure"]), r["region"]) for r in cm}
    pur = np.array([meas[c][0] for c in cities])
    pri = np.log([meas[c][1] for c in cities])
    d["cities"] = cities
    d["purity_city"], d["logprice_city"] = pur, pri
    d["sa_city"] = np.array([sa[c] for c in cities])
    d["score_city"] = z(pur) - z(pri)  # purer and cheaper heroin, 2000-2003, unweighted across the 22 cities
    d["region_city"] = np.array([meas[c][2] for c in cities])
    d["city_i"] = np.searchsorted(cities, d["city"])
    d["state_i"] = np.unique(d["state"], return_inverse=True)[1]
    d["distress"] = z(d["econ_distress"])
    return d


def controls(d, with_time=None):
    """Age, race, prescribing, log population with its square and cube, and urban-rural class; optionally log(1 + travel time) to the catchment's city."""
    u = sorted(set(d["urbrur"]))
    lp = z(np.log(d["pop2000"]))
    X = [z(d["age65_pct"]), z(d["nhw_pct"]), z(d["rx_log"]), lp, lp ** 2, lp ** 3]
    X += [(d["urbrur"] == k).astype(float) for k in u[1:]]
    if with_time is not None:
        X.append(z(np.log1p(with_time)))
    return np.column_stack(X)


def fit(y, off, X, group, cluster=None, ngroup=None, iters=30):
    """Poisson with one absorbed set of effects. Returns beta, mu, cluster-robust SEs."""
    ngroup = ngroup or (group.max() + 1)
    mu = np.maximum(y, 0.5)
    eta = np.log(mu)
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        w = mu
        zv = eta - off + (y - mu) / mu
        sw = np.bincount(group, w, ngroup)
        sw[sw == 0] = 1
        dm = lambda v: v - (np.bincount(group, w * v, ngroup) / sw)[group]
        Xd = np.column_stack([dm(X[:, j]) for j in range(X.shape[1])])
        zd = dm(zv)
        A = Xd.T @ (w[:, None] * Xd)
        new = np.linalg.solve(A, Xd.T @ (w * zd))
        fe = (np.bincount(group, w * (zv - X @ new), ngroup) / sw)[group]
        eta = np.clip(X @ new + fe + off, -40, 40)
        mu = np.exp(eta)
        done = np.max(np.abs(new - beta)) < 1e-7
        beta = new
        if done:
            break
    se = None
    if cluster is not None:
        r = y - mu
        k = cluster.max() + 1
        S = np.zeros((k, X.shape[1]))
        for j in range(X.shape[1]):
            S[:, j] = np.bincount(cluster, Xd[:, j] * r, k)
        B = np.linalg.inv(Xd.T @ (mu[:, None] * Xd))
        se = np.sqrt(np.diag(B @ (S.T @ S) @ B) * k / (k - 1))
    return beta, mu, se


def permute_within_region(score, region, rng, draws):
    out = np.tile(score, (draws, 1))
    for g in np.unique(region):
        idx = np.where(region == g)[0]
        out[:, idx] = score[idx][np.argsort(rng.random((draws, len(idx))), axis=1)]
    return out


def sign_flips(k, draws, seed):
    return np.random.default_rng(seed).choice([-1.0, 1.0], size=(draws, k))


def score_test(y, off, x, X, group, cluster, ngroup, flips):
    """One-sided wild score test of x, with the null imposed and sign flips by cluster."""
    _, mu, _ = fit(y, off, X, group, None, ngroup)
    sw = np.bincount(group, mu, ngroup)
    sw[sw == 0] = 1
    dm = lambda v: v - (np.bincount(group, mu * v, ngroup) / sw)[group]
    Xd = np.column_stack([dm(X[:, j]) for j in range(X.shape[1])])
    xd = dm(x)
    xt = xd - Xd @ np.linalg.solve(Xd.T @ (mu[:, None] * Xd), Xd.T @ (mu * xd))
    s = np.bincount(cluster, xt * (y - mu), cluster.max() + 1)
    t = s.sum() / np.sqrt(np.sum(s ** 2))
    tb = (flips @ s) / np.sqrt(np.sum(s ** 2))
    return float((1 + np.sum(tb >= t)) / (flips.shape[0] + 1))


def placebos(d, T, draws, rng, top=100):
    """Catchments from 22 of the 100 largest counties, half either side of the real east-west split by position, with their travel times."""
    order = np.argsort(-np.nan_to_num(d["pop2000"]))[:top]
    cook, orleans = np.where(d["fips"] == "17031")[0][0], np.where(d["fips"] == "22071")[0][0]
    line = (d["cx"][cook] + d["cx"][orleans]) / 2
    east, west = order[d["cx"][order] > line], order[d["cx"][order] <= line]
    lab = np.zeros((draws, len(d["fips"])), dtype=np.int32)
    tim = np.zeros((draws, len(d["fips"])), dtype=np.float32)
    for b in range(draws):
        s = np.r_[rng.choice(east, 11, replace=False), rng.choice(west, 11, replace=False)]
        D = T[:, s]
        lab[b] = D.argmin(axis=1)
        tim[b] = D[np.arange(D.shape[0]), lab[b]]
    return lab, tim


def analyze(y, off, d, lab, tim, P, flips, boot_idx, placebo_a=True, scaled=True):
    """All tests on one version of the deaths. P, flips and boot_idx are shared across bounds, so bounds differ only through the deaths. With lab None, M2 is skipped."""
    res = {}
    n = len(y)
    zero = np.zeros(n, dtype=int)
    k = d["city_i"].max() + 1
    if np.any(np.bincount(d["city_i"], minlength=k) == 0):
        sys.exit("empty catchment")
    # M1: market score within state, from residuals of a model without it; city residual sums scaled by the root of their fitted sums
    Xm = np.column_stack([d["distress"], controls(d, d["time"])])
    _, mu, _ = fit(y, off, Xm, d["state_i"])
    R = np.bincount(d["city_i"], y - mu, k)
    if scaled:
        R = R / np.sqrt(np.bincount(d["city_i"], mu, k))
    S = d["score_city"] @ R
    res["M1_stat"] = float(S)
    res["M1_p"] = float((1 + np.sum(P @ R >= S)) / (P.shape[0] + 1))
    Xs = np.column_stack([d["score_city"][d["city_i"]], Xm])
    b, _, se = fit(y, off, Xs, d["state_i"], d["state_i"])
    res["M1_beta"], res["M1_se"] = float(b[0]), float(se[0])
    res["M1"] = bool(res["M1_p"] < 0.05 and b[0] > 0)
    # M2: do the real catchments explain more, after state, than placebo catchments?
    res["M2_stat"], res["M2_p"], res["M2"] = float("nan"), float("nan"), False
    if lab is not None:
        X0 = np.column_stack([d["distress"], controls(d)])
        _, mu0, _ = fit(y, off, X0, d["state_i"])
        r0 = y - mu0

        def t_stat(g):
            return np.sum(np.bincount(g, r0, k) ** 2 / np.maximum(np.bincount(g, mu0, k), 1e-9))

        t = t_stat(d["city_i"])
        tp = np.array([t_stat(lab[i]) for i in range(lab.shape[0])])
        res["M2_stat"] = float(t)
        res["M2_p"] = float((1 + np.sum(tp >= t)) / (len(tp) + 1))
        res["M2"] = bool(res["M2_p"] < 0.05)
    # D1: distress within market. Baseline G: distress with no catchment effects
    ctl = controls(d, d["time"])
    Xd = np.column_stack([d["distress"], ctl])
    b1, _, se1 = fit(y, off, Xd, d["city_i"], d["state_i"], k)
    b0, _, se0 = fit(y, off, Xd, zero, d["state_i"], 1)
    res["D1_beta"], res["D1_se"], res["D0_beta"], res["D0_se"] = float(b1[0]), float(se1[0]), float(b0[0]), float(se0[0])
    res["D1_p"] = score_test(y, off, d["distress"], ctl, d["city_i"], d["state_i"], k, flips)
    res["D0_p"] = score_test(y, off, d["distress"], ctl, zero, d["state_i"], 1, flips)
    res["D1"] = bool(res["D1_p"] < 0.05 and b1[0] > 0)
    res["G"] = bool(res["D0_p"] < 0.05 and b0[0] > 0)
    # A: attenuation, with a 90% interval from resampling states; defined only where the baseline gate holds
    res["A"] = float(1 - b1[0] / b0[0]) if b0[0] > 0 else float("nan")
    res["A_lo"], res["A_hi"], res["A_undefined"] = float("nan"), float("nan"), float("nan")
    if res["G"]:
        A = []
        for idx in boot_idx:
            bb1, _, _ = fit(y[idx], off[idx], Xd[idx], d["city_i"][idx], None, k, iters=12)
            bb0, _, _ = fit(y[idx], off[idx], Xd[idx], zero[idx], None, 1, iters=12)
            A.append(1 - bb1[0] / bb0[0] if bb0[0] > 0 else np.nan)
        res["A_undefined"] = float(np.mean(np.isnan(A)))
        if res["A_undefined"] < 1:
            res["A_lo"], res["A_hi"] = float(np.nanpercentile(A, 5)), float(np.nanpercentile(A, 95))
    res["A_placebo_pct"] = float("nan")
    if placebo_a and lab is not None and b0[0] > 0:
        Ap = []
        for i in range(lab.shape[0]):
            Xp = np.column_stack([d["distress"], controls(d, tim[i])])
            bp0, _, _ = fit(y, off, Xp, zero, None, 1, iters=12)
            bp, _, _ = fit(y, off, Xp, lab[i], None, k, iters=12)
            if bp0[0] > 0:
                Ap.append(1 - bp[0] / bp0[0])
        res["A_placebo_pct"] = float(np.mean(np.array(Ap) < res["A"]))
    res["reading"] = reading(res)
    return res


def reading(r):
    """The reading at one bound."""
    if not r["G"]:
        if r["D1"]:
            return "unsettled"
        return "market_no_distress" if r["M1"] else "neither"
    if np.isnan(r["A_lo"]) or r["A_undefined"] > 0.05 or r["A_lo"] <= 0.5 <= r["A_hi"]:
        return "unsettled"
    if r["A_lo"] > 0.5:
        return "market" if r["M1"] and not r["D1"] else "unsettled"
    if r["M1"]:
        return "both" if r["D1"] else "unsettled"
    return "despair" if r["D1"] else "neither"


def overall(a, b):
    """Reading across the two bounds."""
    return a if a == b else "unsettled"


def boot_indices(d, draws, seed):
    """County indices for resampling states with replacement."""
    rng = np.random.default_rng(seed)
    k = d["state_i"].max() + 1
    members = [np.where(d["state_i"] == s)[0] for s in range(k)]
    return [np.concatenate([members[s] for s in rng.integers(0, k, k)]) for _ in range(draws)]


MAIN_FILES = (("wonder_ucd_od_county_year.tsv", tuple(range(2010, 2021))), ("wonder_sr_od_2018_2024.tsv", (2021,)))
SYNTH_FILES = (("wonder_mcd_synth_t404.tsv", tuple(range(2010, 2021))), ("wonder_sr_synth_2018_2024.tsv", (2021,)))


def read_deaths(data, fips, files=MAIN_FILES, only=None):
    """Pooled by county over the files' years, or the years in only. Returns counts with suppressed cells at 1, 5, 9, and person-years. Output is never printed by county."""
    data, idx = pathlib.Path(data), {f: i for i, f in enumerate(fips)}
    y = {k: np.zeros(len(fips)) for k in (1, 5, 9)}
    py = np.zeros(len(fips))
    rows = np.zeros(len(fips), dtype=int)
    for name, years in files:
        years = [t for t in years if only is None or t in only]
        with open(data / name, newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                fp = r["fips"].zfill(5)
                if fp not in idx or int(r["year"]) not in years:
                    continue
                i = idx[fp]
                rows[i] += 1
                py[i] += float(r["population"])
                for k in y:
                    y[k][i] += k if r["deaths"] == "Suppressed" else float(r["deaths"])
    want = sum(len([t for t in years if only is None or t in only]) for _, years in files)
    if (rows != want).any():
        sys.exit(f"{(rows != want).sum()} counties don't have {want} rows; stop and report under deviations")
    return y, py




def subset(d, keep):
    """Counties in keep; catchments left with no county are removed, and their city indices compressed. The score isn't re-standardized."""
    out = dict(d)
    for k_ in ("fips", "city", "state", "econ_distress", "fam_distress", "rx_log", "age65_pct", "nhw_pct", "pop2000", "cx", "urbrur", "time", "city_i", "state_i", "distress"):
        out[k_] = d[k_][keep]
    used = np.unique(out["city_i"])
    out["city_i"] = np.searchsorted(used, out["city_i"])
    out["state_i"] = np.unique(out["state_i"], return_inverse=True)[1]
    for k_ in ("score_city", "region_city", "purity_city", "logprice_city", "sa_city"):
        out[k_] = d[k_][used]
    out["cities"] = [d["cities"][i] for i in used]
    return out


def merge_new_york(d):
    """New York and Newark as one catchment: exhibit-weighted purity and log price, score re-standardized across 21 cities; each county keeps its nearer time."""
    with open(ROOT / "out/market_city_2000_2003.csv", newline="") as f:
        n = {r["city"]: float(r["exhibits"]) for r in csv.DictReader(f)}
    c = d["cities"]
    a, b = c.index("NEW YORK"), c.index("NEWARK")
    wa, wb = n["NEW YORK"], n["NEWARK"]
    pur, pri = d["purity_city"].copy(), d["logprice_city"].copy()
    pur[a] = (wa * pur[a] + wb * pur[b]) / (wa + wb)
    pri[a] = (wa * pri[a] + wb * pri[b]) / (wa + wb)
    keep = np.arange(len(c)) != b
    out = dict(d)
    i = d["city_i"].copy()
    i[i == b] = a
    used = np.where(keep)[0]
    out["city_i"] = np.searchsorted(used, i)
    out["cities"] = [c[j] for j in used]
    out["purity_city"], out["logprice_city"] = pur[used], pri[used]
    out["score_city"] = z(pur[used]) - z(pri[used])
    out["sa_city"], out["region_city"] = d["sa_city"][used], d["region_city"][used]
    return out


def sens_specs(d):
    """Name, county data, statistic scaled, files, years. Every sensitivity runs at bounds 1, 5 and 9, without M2."""
    specs = [("family_distress", dict(d, distress=z(d["fam_distress"])), True, MAIN_FILES, None),
             ("purity_only", dict(d, score_city=z(d["purity_city"])), True, MAIN_FILES, None),
             ("price_only", dict(d, score_city=-z(d["logprice_city"])), True, MAIN_FILES, None),
             ("south_american_share", dict(d, score_city=z(d["sa_city"])), True, MAIN_FILES, None),
             ("new_york_newark_merged", merge_new_york(d), True, MAIN_FILES, None),
             ("m1_unscaled", d, False, MAIN_FILES, None),
             ("synthetic_t404", d, True, SYNTH_FILES, None),
             ("window_2010_2013", d, True, MAIN_FILES, set(range(2010, 2014))),
             ("window_2014_2021", d, True, MAIN_FILES, set(range(2014, 2022))),
             ("without_california", subset(d, d["state"] != "06"), True, MAIN_FILES, None)]
    for i, c in enumerate(d["cities"]):
        specs.append(("without_" + c.lower().replace(" ", "_").replace(",", ""), subset(d, d["city_i"] != i), True, MAIN_FILES, None))
    return specs


def run_sens(specs, deaths_for, rng, flip_seed, boot_seed, bounds=(1, 5, 9), perms=9999, boots=199, flip_n=9999):
    rows = []
    for name, dd, scaled, files, only in specs:
        P = permute_within_region(dd["score_city"], dd["region_city"], rng, perms)
        flips = sign_flips(dd["state_i"].max() + 1, flip_n, flip_seed)
        bi = boot_indices(dd, boots, boot_seed)
        y, py = deaths_for(dd, files, only)
        for k_ in bounds:
            r = analyze(y[k_], np.log(py), dd, None, None, P, flips, bi, placebo_a=False, scaled=scaled)
            r["sensitivity"], r["suppressed_as"] = name, k_
            rows.append(r)
    return rows


def network(onea, fips):
    z_ = np.load(pathlib.Path(onea) / "network.npz", allow_pickle=True)
    fk = next(k for k in z_.files if "fips" in k.lower() or "geoid" in k.lower())
    mk = next(k for k in z_.files if z_[k].ndim == 2 and z_[k].shape[0] == z_[k].shape[1])
    f = [str(int(x)).zfill(5) if not isinstance(x, str) else x.zfill(5) for x in z_[fk]]
    pos = {v: i for i, v in enumerate(f)}
    ix = np.array([pos[x] for x in fips])
    T = np.asarray(z_[mk], dtype=float)[np.ix_(ix, ix)]
    return np.where(np.isfinite(T), T, 1e9)


def main():
    mode, onea = sys.argv[1], sys.argv[2]
    d = load_inputs(onea)
    if mode == "inputs":
        print(len(d["fips"]), "counties;", len(d["cities"]), "catchments;", d["state_i"].max() + 1, "states")
        print("missing:", {k: int(np.isnan(d[k]).sum()) for k in ("econ_distress", "fam_distress", "rx_log", "age65_pct", "nhw_pct", "pop2000", "cx")})
        print("urbrur:", {k: int((d["urbrur"] == k).sum()) for k in sorted(set(d["urbrur"]))})
        cs = d["score_city"][d["city_i"]]
        print("score by city:", {c: round(float(s), 2) for c, s in zip(d["cities"], d["score_city"])})
        print("corr distress, county score:", round(float(np.corrcoef(d["distress"], cs)[0, 1]), 3))
        sm = np.array([cs[d["state_i"] == s].mean() for s in d["state_i"]])
        print("share of county score variance within state:", round(float(np.var(cs - sm) / np.var(cs)), 3))
        g = np.array([d["distress"][d["city_i"] == i].mean() for i in range(22)])[d["city_i"]]
        print("share of distress variance between catchments:", round(float(np.var(g) / np.var(d["distress"])), 3))
        g = np.array([d["distress"][d["state_i"] == i].mean() for i in d["state_i"]])
        print("share of distress variance between states:", round(float(np.var(g) / np.var(d["distress"])), 3))
        T = network(onea, d["fips"])
        lab, tim = placebos(d, T, 200, np.random.default_rng(SEED))
        print("placebo catchments: largest share of counties, median", round(float(np.median([np.bincount(l, minlength=22).max() / len(l) for l in lab])), 3), "; real", round(float(np.bincount(d["city_i"]).max() / len(d["city_i"])), 3))
        print("placebo median time", round(float(np.median(tim)), 1), "; real", round(float(np.median(d["time"])), 1))
        print("states spanning 2+ catchments: real", sum(len(set(d["city_i"][d["state_i"] == s])) > 1 for s in range(d["state_i"].max() + 1)))
        return
    if mode not in ("estimate", "sens"):
        sys.exit("mode must be inputs, estimate or sens")
    data, out = sys.argv[3], pathlib.Path(sys.argv[4])
    if mode == "sens":
        rows = run_sens(sens_specs(d), lambda dd, files, only: read_deaths(data, dd["fips"], files, only), np.random.default_rng(SEED + 3), SEED + 1, SEED + 2)
        with open(out / "market_distress_sensitivities.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        return
    y, py = read_deaths(data, d["fips"])
    rng = np.random.default_rng(SEED)
    T = network(onea, d["fips"])
    lab, tim = placebos(d, T, 999, rng)
    P = permute_within_region(d["score_city"], d["region_city"], rng, 9999)
    flips = sign_flips(d["state_i"].max() + 1, 9999, SEED + 1)
    boots = boot_indices(d, 999, SEED + 2)
    rows = []
    for k in (1, 5, 9):
        r = analyze(y[k], np.log(py), d, lab, tim, P, flips, boots)
        r["suppressed_as"] = k
        rows.append(r)
    for r in rows:
        r["overall_reading"] = overall(rows[0]["reading"], rows[2]["reading"])
    with open(out / "market_distress_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("Reading:", overall(rows[0]["reading"], rows[2]["reading"]))
    for t in ("M1", "M2", "D1"):
        print(t, "holds at both bounds:", rows[0][t] and rows[2][t])


if __name__ == "__main__":
    main()
