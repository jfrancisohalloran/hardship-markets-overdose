"""Why one value for every hidden count misleads the multilevel models, and what the model without a value gives
instead (code/118). Prints or writes averages, shares and slopes only, never a count.

  python -I 122_hidden_count_checks.py <data folder> <out folder> <task> [arguments]

The data folder holds counties.csv and panel_windows.csv, as for code/119.

Tasks
  slopes <first> <last>            state bootstrap of hardship's slope, in all windows together and window by window; the draws of code/119's boot
  simulate <first> <last>          data sets drawn from the fitted model, counts of 1 to 9 then hidden: the models with every count seen, with no
                                   value, and with 1, 3, 5 and 9
  windows <first> <last>           the same for the slope window by window, with a slope that is level and one that falls as in the data
  rounds <start> <model> <seed> <rounds>   code/38's imputation run for many rounds, from a start of 1, 5 or 9
  hide <1999-2009 file> <2010-2020 file> <limit> [<limit> ...]   deaths summed over eleven years, with counts up to a higher limit hidden too
  totals <folder of three-year county files> <overdose deaths by state and year>   average hidden count left by the states' published totals
  within <draws>                   the slope within states by window, with a bootstrap that draws states
  summary                          tables of the outputs of simulate, windows, rounds and slopes
"""
import copy
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.special import gammaln

spec = importlib.util.spec_from_file_location("no_value_model", pathlib.Path(__file__).with_name("118_no_value_model.py"))
nv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nv)

CTL = ("age65", "nhw", "lpop", "lpop2", "urbrur", "rx")
SPEC = {"none": (), "controls": CTL, "hardship": CTL + ("distress",)}
ONE = (1, 3, 5, 9)
NAMES = ["county", "county_time", "state", "state_time", "market", "market_time"]


def data(folder):
    c = pd.read_csv(folder / "counties.csv", dtype={"fips": str, "st": str, "market": str})
    p = pd.read_csv(folder / "panel_windows.csv", dtype={"fips": str})
    return c[c.fips.isin(p.fips)], p


def design(pan, name):
    return [pan.periods()] + ([pan.constant(*SPEC[name])] if SPEC[name] else [])


def treatments(y, hid):
    """The same counts with every one seen, with no value for the hidden ones, and with one value for each of them."""
    none = np.zeros_like(hid)
    return [("seen", y, none), ("no value", y, hid)] + [(str(k), np.where(hid, float(k), y), none) for k in ONE]


def slopes(folder, out, first, last):
    c, p = data(folder)
    rows = []
    for r in range(int(first), int(last) + 1):
        cb, pb = nv.resample(c, p, r)
        pan = nv.Panel(cb, pb)
        rows.append((r, "all windows", nv.Model(pan, design(pan, "hardship"), pan.n, pan.hid).fit().b[-1]))
        for t in pan.times:
            q = nv.Panel(cb, pb[pb.t == t])
            rows.append((r, str(t), nv.Model(q, design(q, "hardship"), q.n, q.hid).fit().b[-1]))
        pd.DataFrame(rows, columns=["draw", "window", "slope"]).to_csv(out / f"slopes_{int(first):04d}_{int(last):04d}.csv", index=False)


def draw(pan, eta, v, R):
    """Deaths from the model: random effects at the variances v around the fixed part eta, then Poisson counts."""
    e = lambda k, *d: R.normal(0, v[k] ** .5, d)
    (st, S), (mk, M) = pan.codes["state"], pan.codes["market"]
    eta = pan.off + eta + e("county", pan.N, 1) + e("county_time", pan.N, pan.T) + (e("state", len(S), 1) + e("state_time", len(S), pan.T))[st]
    eta = eta + (e("market", len(M), 1) + e("market_time", len(M), pan.T))[mk]
    y = R.poisson(np.exp(eta)).astype(float)
    return y, (y >= 1) & (y <= 9)


def simulate(folder, out, first, last):
    pan = nv.Panel(*data(folder))
    X = {k: design(pan, k) for k in SPEC}
    true = nv.Model(pan, X["hardship"], pan.n, pan.hid).fit()
    fixed, rows = np.concatenate(X["hardship"], axis=2) @ true.b, []
    for w in range(int(first), int(last) + 1):
        y, hid = draw(pan, fixed, true.v, np.random.default_rng(20261224000 + w))
        for lab, yy, hh in treatments(y, hid):
            for s in SPEC:
                m = nv.Model(pan, X[s], yy, hh).fit(true.v)
                rows.append(dict(world=w, hidden=hid.mean(), treatment=lab, spec=s, time=m.time, **m.v, slope=m.b[-1] if s == "hardship" else np.nan))
        pd.DataFrame(rows).to_csv(out / f"simulate_{int(first):03d}_{int(last):03d}.csv", index=False)


def windows(folder, out, first, last):
    c, p = data(folder)
    pan = nv.Panel(c, p)
    X = design(pan, "hardship")
    true = nv.Model(pan, X, pan.n, pan.hid).fit()
    one = [nv.Panel(c, p[p.t == t]) for t in pan.times]
    Xs = [design(q, "hardship") for q in one]
    seen = np.array([nv.Model(q, x, q.n, q.hid).fit().b[-1] for q, x in zip(one, Xs)])
    H, rest, rows = pan.county("distress")[:, 0], np.concatenate(X, axis=2)[:, :, :-1] @ true.b[:-1], []
    assert all((q.fips == pan.fips).all() for q in one)
    for w in range(int(first), int(last) + 1):
        for name, s in (("level", np.full(pan.T, true.b[-1])), ("falling", seen)):
            y, hid = draw(pan, rest + H[:, None] * s[None], true.v, np.random.default_rng(20261224500 + w))
            for t, q in enumerate(one):
                for lab, yy, hh in treatments(y[:, [t]], hid[:, [t]]):
                    rows.append(dict(world=w, design=name, treatment=lab, window=pan.times[t], true=s[t], slope=nv.Model(q, Xs[t], yy, hh).fit().b[-1]))
        pd.DataFrame(rows).to_csv(out / f"windows_{int(first):03d}_{int(last):03d}.csv", index=False)


def rounds(folder, out, start, name, seed, n):
    pan = nv.Panel(*data(folder))
    X, none, rng, rows = design(pan, name), np.zeros_like(pan.hid), np.random.default_rng(20261224 + int(seed)), []
    y = np.where(pan.hid, float(start), pan.n)
    m = nv.Model(pan, X, y, none).fit()
    for r in range(int(n) + 1):
        if r:
            y = nv.impute(m.eta, pan.hid, y, rng)
            k = nv.Model(pan, X, y, none)
            k.start = m.start
            m = k.fit(m.v)
        rows.append(dict(spec=name, start=int(start), seed=int(seed), round=r, mean_hidden=y[pan.hid].mean(), time=m.time, **m.v, slope=m.b[-1] if name == "hardship" else np.nan))
        pd.DataFrame(rows).to_csv(out / f"rounds_{name}_{start}_{seed}.csv", index=False)


def hide(folder, out, first_file, second_file, *limits):
    c, _ = data(folder)
    two = []
    for t, f in ((1999, first_file), (2010, second_file)):
        x = pd.read_csv(f, sep="\t", dtype=str)
        h = x.deaths.eq("Suppressed")
        two.append(pd.DataFrame(dict(fips=x.fips.str.zfill(5), t=t, n=np.where(h, 5, pd.to_numeric(x.deaths.str.replace(",", ""), errors="coerce")), hidden=h.astype(int),
                                     py=pd.to_numeric(x.population.str.replace(",", ""), errors="coerce"))))
    q = pd.concat(two).dropna()
    q = q[(q.py > 0) & q.fips.isin(c.fips)]
    pan = nv.Panel(c, q[q.groupby("fips").t.transform("size") == 2])
    none, rows = np.zeros_like(pan.hid), []
    for top in map(int, limits):
        hid = pan.hid | ((pan.n >= 1) & (pan.n <= top))
        nv.K = np.arange(1, top + 1)
        nv.LK = gammaln(nv.K + 1)
        for lab, y, hh in (("no value", pan.n, hid), ("lowest", np.where(hid, 1.0, pan.n), none), ("middle", np.where(hid, (top + 1) / 2, pan.n), none), ("highest", np.where(hid, float(top), pan.n), none)):
            m = [nv.Model(pan, design(pan, s), y, hh).fit() for s in SPEC]
            a, b, d = (x.lasting for x in m)
            rows.append(dict(limit=top, hidden=hid.mean(), treatment=lab, lasting=100 * a / (m[0].time + sum(m[0].v.values())), states=100 * m[0].v["state"] / a, controls=100 * (1 - b / a), of_left=100 * (1 - d / b),
                             of_all=100 * (b - d) / a, slope=m[2].b[-1]))
        pd.DataFrame(rows).to_csv(out / f"hide_{limits[0]}.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


def totals(folder, out, county_files, state_file):
    """A state's published total for a window, less the deaths in its counties shown, is the number of deaths in its hidden counties."""
    pan = nv.Panel(*data(folder))
    s = pd.read_csv(state_file, sep="\t", dtype=str)
    s = s[s["State Code"].notna() & s["Year Code"].notna()]
    s = s.assign(st=s["State Code"].str.zfill(2), t=(s["Year Code"].astype(int) - 1999) // 3 * 3 + 1999, d=pd.to_numeric(s.Deaths.str.replace(",", ""), errors="coerce"))
    tot = s[s.t <= 2017].groupby(["st", "t"]).d.agg(lambda v: v.sum(min_count=3))
    rows = []
    for t in pan.times:
        f = pd.read_csv(pathlib.Path(county_files) / f"ucd_od_{t}_{t + 2}_county.tsv", sep="\t", dtype=str)
        f = f.assign(st=f.fips.str[:2], hid=f.deaths.eq("Suppressed"), d=pd.to_numeric(f.deaths.str.replace(",", ""), errors="coerce").fillna(0))
        rows.append(f.groupby("st").agg(shown=("d", "sum"), cells=("hid", "sum")).reset_index().assign(t=t))
    g = pd.concat(rows)
    g = g[g.st.isin(pan.one.st.str.zfill(2))].set_index(["st", "t"])
    g["left"] = tot.reindex(g.index) - g.shown
    g = g[g.cells > 0]
    a = g.groupby("t")[["left", "cells"]].sum()
    m = nv.Model(pan, design(pan, "hardship"), pan.n, pan.hid).fit()
    e = np.full(pan.hid.shape, np.nan)
    e[pan.hid] = nv.expected_hidden(m.eta[pan.hid])
    z = pd.DataFrame({"window": pan.times, "from_state_totals": (a.left / a.cells).to_numpy(), "no_value_model": np.nanmean(e, axis=0)})
    z.loc[len(z)] = ["all", g.left.sum() / g.cells.sum(), np.nanmean(e)]
    z["state_windows"], z["outside_1_to_9"] = len(g), int(((g.left / g.cells < 1) | (g.left / g.cells > 9)).sum())
    z.to_csv(out / "totals.csv", index=False)
    print(z.round(2).to_string())


def within(folder, out, draws):
    """One Poisson model a window with state effects; w is how often each state was drawn."""
    pan = nv.Panel(*data(folder))
    st, S = pan.codes["state"][0], len(pan.codes["state"][1])
    rng = np.random.default_rng(20261224)
    W = np.vstack([np.ones(S), np.array([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(int(draws))])])

    def fit(y, hid, off, X, w, b, a):
        for _ in range(100):
            _, g, h = nv.pieces(off + a[st] + X @ b, y, hid)
            H, G = np.maximum(np.bincount(st, h, S), 1e-9), np.bincount(st, g, S)
            HX = np.column_stack([np.bincount(st, h * X[:, j], S) for j in range(X.shape[1])])
            A = (X * (w[st] * h)[:, None]).T @ X - (HX * (w / H)[:, None]).T @ HX
            db = np.linalg.solve(A + 1e-9 * np.eye(len(A)), X.T @ (w[st] * g) - HX.T @ (w * G / H))
            da = (G - HX @ db) / H
            step = min(1.0, 2 / max(np.abs(db).max(), np.abs(da).max(), 1e-12))
            b, a = b + step * db, a + step * da
            if max(np.abs(db).max(), np.abs(da).max()) < 1e-8:
                break
        return b, a

    rows = []
    for lab, X in (("none", pan.county("distress")), ("controls", pan.county(*CTL, "distress"))):
        for k in ("no value",) + ONE:
            reps = W if k == "no value" else W[:1]
            z = np.zeros((len(reps), pan.T))
            for t in range(pan.T):
                hid = pan.hid[:, t]
                y, hh = (pan.n[:, t], hid) if k == "no value" else (np.where(hid, float(k), pan.n[:, t]), np.zeros_like(hid))
                b0, a0 = np.zeros(X.shape[1]), np.full(S, np.log(np.maximum(y, .5).sum() / np.exp(pan.off[:, t]).sum()))
                for r, w in enumerate(reps):
                    b, a = fit(y, hh, pan.off[:, t], X, w, b0, a0)
                    z[r, t] = b[-1]
                    if r == 0:
                        b0, a0 = b, a
            for name, v in [(str(t), z[:, i]) for i, t in enumerate(pan.times)] + [("1999 to 2017", z[:, -1] - z[:, 0]), ("2005 to 2017", z[:, -1] - z[:, 2])]:
                lo, hi = np.percentile(v[1:], [2.5, 97.5]) if len(v) > 1 else (np.nan, np.nan)
                rows.append(dict(controls=lab, hidden=str(k), window=name, slope=v[0], lo=lo, hi=hi, draws=len(v) - 1))
    pd.DataFrame(rows).to_csv(out / "within.csv", index=False)
    print(pd.DataFrame(rows).pivot(index=["controls", "hidden"], columns="window", values="slope").round(3).to_string())


def shares(d):
    """Shares of variance, and what the controls and hardship remove, by world or round; d has one row a model."""
    keys = [k for k in d.columns if k in ("world", "treatment", "start", "seed", "round")]
    w = d.assign(lasting=d.county + d.state + d.market, all=d[["time"] + NAMES].sum(axis=1)).pivot(index=keys, columns="spec")
    a, b, h = (w["lasting"][k] for k in SPEC)
    return pd.DataFrame(dict(lasting=100 * a / w["all"]["none"], states=100 * w["state"]["none"] / a, controls=100 * (1 - b / a), of_left=100 * (1 - h / b), of_all=100 * (b - h) / a, slope=w["slope"]["hardship"]))


def summary(folder, out):
    read = lambda name: pd.concat([pd.read_csv(f, dtype={"treatment": str}) for f in sorted(out.glob(f"{name}_*.csv"))])
    z = shares(read("simulate"))
    s = z.groupby("treatment").agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    full = z.xs("seen", level="treatment")
    for k in ("of_all", "states"):
        s[f"{k}_below_seen"] = [(z.xs(t, level="treatment")[k] < full[k]).sum() for t in s.index]
    s["worlds"] = len(full)
    s.to_csv(out / "simulate.csv")
    print(s.round(2).to_string())
    v = read("windows").pivot(index=["design", "treatment", "world"], columns="window", values="slope")
    v = v.assign(first_to_last=v[2017] - v[1999], peak_to_last=v[2017] - v[2005]).groupby(["design", "treatment"]).mean()
    v.to_csv(out / "windows.csv")
    print(v.round(3).to_string())
    r = shares(read("rounds"))
    r["average_hidden"] = read("rounds").query("spec == 'none'").set_index(["start", "seed", "round"]).mean_hidden
    r = r.reset_index()
    r = pd.concat([r[r["round"].isin([0, 3, 10])].drop(columns="seed").assign(rounds=lambda x: x["round"].astype(str)),
                   r[r["round"].between(81, 120)].groupby("start").mean().drop(columns="seed").reset_index().assign(rounds="81 to 120")])
    r.drop(columns="round").to_csv(out / "rounds.csv", index=False)
    print(r.round(3).to_string())
    b = read("slopes").drop_duplicates(["draw", "window"]).pivot(index="draw", columns="window", values="slope")
    b = b.assign(**{"1999 to 2017": b["2017"] - b["1999"], "2005 to 2017": b["2017"] - b["2005"], "2005 to 2017, share": 100 * (1 - b["2017"] / b["2005"])})
    b = pd.DataFrame(dict(value=b.loc[0], lo=b.drop(0).quantile(.025), hi=b.drop(0).quantile(.975), draws=len(b) - 1))
    b.to_csv(out / "slopes.csv")
    print(b.round(4).to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    folder = pathlib.Path(a[1])
    folder.mkdir(parents=True, exist_ok=True)
    dict(slopes=slopes, simulate=simulate, windows=windows, rounds=rounds, hide=hide, totals=totals, within=within, summary=summary)[a[2]](pathlib.Path(a[0]), folder, *a[3:])
