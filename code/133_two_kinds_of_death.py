"""The hardship gradient of synthetic-opioid deaths and of overdose deaths without a synthetic opioid, in metropolitan and in
nonmetropolitan counties, for one year at a time.

Why: in 2018 the gradient of all overdose deaths in nonmetropolitan counties was far below that of 2005-2007 (code/132). Did synthetic-opioid deaths, still new there, have no
gradient, or had the gradient of the other deaths fallen too? WONDER shows all overdose deaths and those with a synthetic opioid, so the others are the difference between two counts
that can both be hidden.

Model: each kind of death is a Poisson count with state effects, the controls and a gradient for each group of counties. What WONDER shows limits each pair of counts: all overdose
deaths are known, or 1 to 9; synthetic-opioid deaths are known, or 1 to 9 and never more than all. The fit alternates between the expected counts within those limits and the two Poisson
models (an EM algorithm). "shared": the controls have the same coefficients in both groups of counties; "alone": each group is fitted by itself. Slopes and shares are written, never a count,
except by the task export, whose file holds WONDER counts and stays out of git.

  python -I code/133_two_kinds_of_death.py <data folder> <all-drug county-year tsv> <T40.4 county-year tsv> <out folder> <task> [arguments]

Tasks
  draws <first> <last>       the gradients of 2018, 2022 and 2024, in draws of whole states; draw 0 is the data
  simulate <first> <last>    counts drawn with known gradients, then hidden by WONDER's rule
  shares <folder of state-year totals> <folder of T40.4 state-year totals>     synthetic-opioid deaths as a share of overdose deaths, by group and nationally, and how the two gradients add up
  export <year>              the county rows of one year for the second program (code/135)
  summary                    estimates with 95% intervals, and the averages over the simulated counts
"""
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import gammaln

spec = importlib.util.spec_from_file_location("metro", pathlib.Path(__file__).with_name("132_metro_gradient.py"))
mg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mg)
WHEN = (2018, 2022, 2024)
KINDS = ["other_metro", "other_nonmetro", "synthetic_metro", "synthetic_nonmetro"]
K = np.arange(1, 10)
O2, F2 = map(np.array, zip(*[(a - f, f) for a in range(1, 10) for f in range(1, a + 1)]))     # every pair (other, synthetic) of a county with both counts hidden
LK, LO2, LF2 = gammaln(K + 1), gammaln(O2 + 1), gammaln(F2 + 1)


def counties(a):
    """One row for each county with the controls and hardship as code/118's models hold them; returns the names of the controls too."""
    c, p = mg.data(a.folder)
    q = mg.nv.Panel(c, p[p.t == 2017])
    X = q.county(*mg.CTL, "distress")
    names = [f"x{i}" for i in range(X.shape[1] - 1)]
    return pd.DataFrame(X, columns=names + ["distress"]).assign(fips=q.one.fips.to_numpy(), st=q.one.st.to_numpy(), metro=q.one.metro.to_numpy()), names


def joint(c, a, s):
    """County rows with both counts, and what is known of them: 0 both; 1 all known, synthetic 1 to 9; 2 all 1 to 9, no synthetic; 3 both 1 to 9."""
    z = c.merge(a.merge(s[["fips", "n", "hidden"]], on="fips", suffixes=("", "_f")), on="fips")
    kind = np.select([(z.hidden == 0) & (z.hidden_f == 0), (z.hidden == 0) & (z.hidden_f == 1), (z.hidden == 1) & (z.hidden_f == 0) & (z.n_f == 0), (z.hidden == 1) & (z.hidden_f == 1)], [0, 1, 2, 3], -1)
    assert (kind >= 0).all(), "a pair of counts that cannot be"
    assert (z.n[kind == 0] >= z.n_f[kind == 0]).all(), "more synthetic-opioid deaths than overdose deaths"
    return z.reset_index(drop=True), kind


def expect(z, kind, eo, ef):
    """The expected other and synthetic-opioid deaths of each county within the limits, at the log means eo and ef."""
    A, F = z.n.to_numpy(float), z.n_f.to_numpy(float)
    o, f = np.where(kind == 0, A - F, 0.0), np.where(kind == 0, F, 0.0)

    def weights(q):
        p = np.exp(q - q.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)
    k = kind == 1
    if k.any():
        f[k] = weights((A[k, None] - K) * eo[k, None] - gammaln(A[k, None] - K + 1) + K * ef[k, None] - LK) @ K
        o[k] = A[k] - f[k]
    k = kind == 2
    if k.any():
        o[k] = weights(K * eo[k, None] - LK) @ K
    k = kind == 3
    if k.any():
        p = weights(O2 * eo[k, None] - LO2 + F2 * ef[k, None] - LF2)
        o[k], f[k] = p @ O2, p @ F2
    return o, f


def fit(z, kind, X, slopes=2):
    """The coefficients for other and for synthetic-opioid deaths, and the expected counts. Hardship's slopes are the last columns of X, and the fit stops when they stand still: in a small
    group the level of a state with hardly a synthetic-opioid death can go on falling without moving them."""
    X = mg.varied(X)
    states, st = np.unique(z.st.to_numpy(), return_inverse=True)
    S, off, no = len(states), np.log(z.py.to_numpy(float)), np.zeros(len(z), bool)
    known = z.n.fillna(5).to_numpy()
    eta = [np.log(np.maximum(known * .6, .3)), np.log(np.maximum(known * .4, .3))]
    par, last = [None, None], None
    for step in range(600):
        for i, y in enumerate(expect(z, kind, *eta)):
            b, a = par[i] if step else (np.zeros(X.shape[1]), np.log((np.bincount(st, y, S) + .5) / np.bincount(st, np.exp(off), S)))
            par[i] = mg.poisson(st, S, y, no, off, X, np.ones(S), b, a)[:2]
        eta = [off + a[st] + X @ b for b, a in par]
        now = np.concatenate([b[-slopes:] for b, _ in par])
        if last is not None and np.abs(now - last).max() < 1e-7:
            return par[0][0], par[1][0], expect(z, kind, *eta)
        last = now
    return np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan), None


def blocks(z, names):
    g, d = z.metro.to_numpy(float)[:, None], z.distress.to_numpy()[:, None]
    return np.hstack([z[names].to_numpy(float), d * g, d * (1 - g)])


def every(c, names, a, s, times):
    for t in times:
        z, kind = joint(c, a[a.t == t], s[s.t == t])
        o, f, _ = fit(z, kind, blocks(z, names))
        yield t, "shared", *o[-2:], *f[-2:]
        two = [fit(z[k].reset_index(drop=True), kind[k], z.loc[k, [*names, "distress"]].to_numpy(float), 1) for k in (z.metro.to_numpy(bool), ~z.metro.to_numpy(bool))]
        yield t, "alone", two[0][0][-1], two[1][0][-1], two[0][1][-1], two[1][1][-1]


def draws(a, first, last):
    c, names = counties(a)
    al, sy = mg.years(a.all, c.fips), mg.years(a.syn, c.fips)
    states, rows = np.sort(c.st.unique()), []
    for r in range(int(first), int(last) + 1):
        cb, ab, sb = c, al, sy
        if r:                                                                       # whole states drawn, a state drawn twice entering as two
            take = np.random.default_rng(20261224000 + r).choice(states, len(states))
            again = lambda d, by: pd.concat([d[by == s].assign(fips=lambda v, j=j: v.fips + f"_{j}") for j, s in enumerate(take)])
            cb = pd.concat([c[c.st == s].assign(fips=lambda v, j=j: v.fips + f"_{j}", st=f"{s}_{j}") for j, s in enumerate(take)])
            ab, sb = again(al, al.fips.str[:2]), again(sy, sy.fips.str[:2])
        rows += [(r, *v) for v in every(cb, names, ab, sb, WHEN)]
        pd.DataFrame(rows, columns=["draw", "t", "way", *KINDS]).to_csv(a.out / f"kinds_draws_{int(first):04d}_{int(last):04d}.csv", index=False)


def simulate(a, first, last):
    """2018's counties and controls; hardship's slopes set to .15 and .25 for the other deaths, .22 and 0 for synthetic-opioid deaths; extra variation between counties; counts of 1 to 9 hidden."""
    c, names = counties(a)
    al, sy = mg.years(a.all, c.fips), mg.years(a.syn, c.fips)
    z, kind = joint(c, al[al.t == 2018], sy[sy.t == 2018])
    X, off = mg.varied(blocks(z, names)), np.log(z.py.to_numpy(float))
    st, S = np.unique(z.st.to_numpy(), return_inverse=True)[1], z.st.nunique()
    level = []
    for b, slopes, y in zip(fit(z, kind, X)[:2], ((.15, .25), (.22, .0)), expect(z, kind, off + np.log(1.2e-4), off + np.log(.8e-4))):
        e = off + X @ np.concatenate([b[:-2], slopes])                              # the controls' coefficients as fitted; each state's level from its counts
        level.append(e + np.log(np.maximum(np.bincount(st, y, S), .5) / np.bincount(st, np.exp(e), S))[st])
    rows, mask = [], lambda v: (v > 0) & (v < 10)
    for w in range(int(first), int(last) + 1):
        rng = np.random.default_rng(20261227000 + w)
        u = rng.normal(0, .35, (2, len(z)))
        y1, y2 = rng.poisson(np.exp(level[0] + u[0] - .06)), rng.poisson(np.exp(level[1] + u[1] - .06))
        n = y1 + y2
        v = z.assign(n=np.where(mask(n), np.nan, n), hidden=mask(n).astype(int), n_f=np.where(mask(y2), np.nan, y2), hidden_f=mask(y2).astype(int))
        k = np.select([~mask(n) & ~mask(y2), ~mask(n) & mask(y2), mask(n) & ~mask(y2), mask(n) & mask(y2)], [0, 1, 2, 3])
        o, f, _ = fit(v, k, X)
        rows.append((w, *o[-2:], *f[-2:], mask(n).mean(), mask(y2).mean()))
        pd.DataFrame(rows, columns=["world", *KINDS, "hidden_all", "hidden_synthetic"]).to_csv(a.out / f"kinds_simulate_{int(first):03d}_{int(last):03d}.csv", index=False)


def shares(a, totals, t404):
    """National rows: a state-year count of synthetic-opioid deaths that WONDER hides is set to 1 and then to 9, so the two shares hold the true one between them."""
    def state(f):
        z = pd.read_csv(f, sep="\t", dtype=str).rename(columns={"year": "Year Code", "deaths": "Deaths", "state": "State"})
        z = z[z["Year Code"].fillna("").str.fullmatch(r"\d{4}") & z.State.notna()]
        n = pd.to_numeric(z.Deaths.str.replace(",", ""), errors="coerce")
        assert z.Deaths[n.isna()].eq("Suppressed").all()
        return [n.fillna(k).groupby(z["Year Code"].astype(int)).sum() for k in (1, 9)]
    al, sy = state(pathlib.Path(totals) / "wonder_overdose_all_state_year_1999_2020.tsv"), state(pathlib.Path(t404) / "wonder_t404_state_year_1999_2020.tsv")
    assert al[0].equals(al[1]), "a state-year total of all overdose deaths is hidden"
    rows = [(f"United States, {t}-{t + 2}, hidden state counts at {k}", n.loc[t:t + 2].sum() / al[0].loc[t:t + 2].sum(), np.nan, np.nan, np.nan) for t in mg.WINDOWS for k, n in zip((1, 9), sy)]
    c, names = counties(a)
    al, sy = mg.years(a.all, c.fips), mg.years(a.syn, c.fips)
    for t in WHEN:
        z, kind = joint(c, al[al.t == t], sy[sy.t == t])
        o, f, (yo, yf) = fit(z, kind, blocks(z, names))
        for i, (lab, k) in enumerate((("metropolitan", z.metro.to_numpy(bool)), ("nonmetropolitan", ~z.metro.to_numpy(bool)))):
            s = yf[k].sum() / (yo[k].sum() + yf[k].sum())
            rows.append((f"{lab} counties, {t}", s, o[i - 2], f[i - 2], (1 - s) * o[i - 2] + s * f[i - 2]))
    r = pd.DataFrame(rows, columns=["of", "synthetic_share", "slope_other", "slope_synthetic", "slopes_weighted_by_shares"])
    r.to_csv(a.out / "kinds_shares.csv", index=False)
    print(r.round(3).to_string())


def export(a, t):
    c, names = counties(a)
    al, sy = mg.years(a.all, c.fips), mg.years(a.syn, c.fips)
    z, kind = joint(c, al[al.t == int(t)], sy[sy.t == int(t)])
    z.assign(kind=kind, metro=z.metro.astype(int)).to_csv(a.out / f"RESTRICTED_two_kinds_{t}.csv", index=False)
    print("counties", len(z), "; both counts known, synthetic hidden, all hidden, both hidden:", np.bincount(kind, minlength=4))


def summary(a):
    read = lambda name: pd.concat([pd.read_csv(f) for f in sorted(a.out.glob(f"kinds_{name}_*.csv"))])
    d = read("draws").drop_duplicates(["draw", "t", "way"])
    for g in ("metro", "nonmetro"):
        d[f"gap_{g}"] = d[f"other_{g}"] - d[f"synthetic_{g}"]
    for k in ("other", "synthetic", "gap"):
        d[f"{k}_less"] = d[f"{k}_metro"] - d[f"{k}_nonmetro"]
    rows = []
    for way, g in d.groupby("way"):
        for k, lab in (("other", "overdoses without a synthetic opioid"), ("synthetic", "synthetic opioids"), ("gap", "the first less the second")):
            for group in ("metro", "nonmetro", "less"):
                z = g.pivot(index="draw", columns="t", values=f"{k}_{group}")
                for what, v in [(str(t), z[t]) for t in z] + [("2018 to 2024", z[2024] - z[2018])]:
                    rows.append((lab, way, group, what, *mg.interval(v)))
    r = pd.DataFrame(rows, columns=["deaths", "way", "group", "what", "b", "lo", "hi", "draws"])
    r.to_csv(a.out / "kinds_slopes.csv", index=False)
    print("draws of states:", d.draw.max(), "; fewest behind an interval:", r.draws.min(), "; slopes missing:", int(d[KINDS].isna().sum().sum()), "of", 4 * len(d))
    s = read("simulate")
    s = pd.DataFrame(dict(set_to=[.15, .25, .22, .0], mean=s[KINDS].mean().to_numpy(), sd=s[KINDS].std().to_numpy(), data_sets=len(s), hidden_all=s.hidden_all.mean(), hidden_synthetic=s.hidden_synthetic.mean()), index=KINDS)
    s.to_csv(a.out / "kinds_simulated.csv", index_label="slope")
    print(s.round(4).to_string())
    print(r.assign(text=[f"{b:+.3f} ({x:+.3f} to {y:+.3f})" for b, x, y in zip(r.b, r.lo, r.hi)]).pivot(index=["way", "deaths", "group"], columns="what", values="text").to_string())


if __name__ == "__main__":
    a = SimpleNamespace(folder=sys.argv[1], all=sys.argv[2], syn=sys.argv[3], out=pathlib.Path(sys.argv[4]))
    a.out.mkdir(parents=True, exist_ok=True)
    dict(draws=draws, simulate=simulate, shares=shares, export=export, summary=summary)[sys.argv[5]](a, *sys.argv[6:])
