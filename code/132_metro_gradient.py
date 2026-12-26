"""The hardship gradient of overdose deaths in metropolitan and in nonmetropolitan counties.

Why: with the controls, the gradient fell after 2005-2007 by two fifths in the multilevel model and by a fifth in the Poisson model with state effects
(Tables S7 and S63). The first weights counties more evenly and the second by their deaths, so the two differ if the gradient fell more in small
counties than in large ones. The five urban classes among the controls divide the counties: metropolitan is the large and small metropolitan classes,
nonmetropolitan the other three.

Both kinds of model are fitted to one three-year window (1999-2019) or one year (2018-2024, CDC WONDER's final counts) at a time. A hidden count is a number
from 1 to 9 (code/118). Each is fitted three ways: "shared", one model with a gradient for each group of counties and the same controls in both;
"alone", each group of counties fitted by itself; "one", one gradient for all counties. Slopes and shares are written, never a count.

  python -I code/132_metro_gradient.py <data folder> <all-drug county-year tsv> <T40.4 county-year tsv> <out folder> <task> [arguments]

The data folder holds counties.csv and panel_windows.csv, as for code/119.

Tasks
  draws <first> <last>     every slope, in draws of whole states; draw 0 is the data
  path <first> <last>      simulated data sets in which the gradient takes the same path in every county, counts of 1 to 9 then hidden
  still <first> <last>     simulated data sets in which the gradient is the same in every county and every year, 2018-2024, counts of 1 to 9 then hidden
  states                   the changes without each state in turn (a few minutes)
  population [draws]       the changes with counties grouped by population in 2000 instead, and without the most populous tenth (seconds; about five minutes on four processors with 1000 draws of
                           whole states, which give the intervals)
  later <index_2010.csv>   the slopes with hardship measured in 2008-2012 (code/46) in place of 2000 (under a minute)
  why                      what makes the two kinds of model differ, and synthetic-opioid deaths with a gradient for each state (under a minute)
  shares <folder of state-year totals> <folder of three-year county files>     the nonmetropolitan counties' share of people and of deaths (seconds)
  summary                  estimates with 95% intervals, and the averages over the simulated data sets
"""
import importlib.util
import os
import pathlib
import sys
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("checks", pathlib.Path(__file__).with_name("122_hidden_count_checks.py"))
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)
nv, CTL = ck.nv, ck.CTL
WINDOWS, YEARS = (1999, 2002, 2005, 2008, 2011, 2014, 2017), tuple(range(2018, 2025))
MODELS = ("multilevel", "within states")
CHANGES = ((1999, 2017), (2005, 2017), (2005, 2011), (2011, 2017), (2005, 2014), (2014, 2017), (2018, 2022), (2022, 2024), (2018, 2024), (2005, 2024))


def data(folder):
    c, p = ck.data(pathlib.Path(folder))
    return c.assign(metro=c.urbrur.isin(["lg_metro", "sm_metro"])), p


def years(f, fips):
    """Fips, year, count (missing if hidden), hidden, population. County-years without a population are left out (Connecticut from 2022)."""
    w = pd.read_csv(f, sep="\t", dtype=str)
    code = next(c for c in w if "county" in c.lower() and "code" in c.lower())
    w = w[w[code].fillna("").str.fullmatch(r"\d{5}") & w["Year Code"].fillna("").str.fullmatch(r"20(1[89]|2[0-4])")]
    d = pd.DataFrame(dict(fips=w[code], t=w["Year Code"].astype(int), n=pd.to_numeric(w.Deaths, errors="coerce"), hidden=(w.Deaths == "Suppressed").astype(int), py=pd.to_numeric(w.Population, errors="coerce")))
    return d[d.fips.isin(fips) & (d.py > 0) & ((d.hidden == 1) | d.n.notna())]


def varied(X):
    """The columns that differ between counties: one group can lack an urban class."""
    return X[:, np.ptp(X, axis=0) > 0]


def poisson(st, S, y, hid, off, X, w, b, a):
    """Poisson with state effects a and weights w on states, by Newton steps from b and a; returns b, a and whether the steps settled."""
    for _ in range(200):
        _, g, h = nv.pieces(off + a[st] + X @ b, y, hid)
        H, G = np.maximum(np.bincount(st, h, S), 1e-9), np.bincount(st, g, S)
        HX = np.column_stack([np.bincount(st, h * X[:, j], S) for j in range(X.shape[1])])
        A = (X * (w[st] * h)[:, None]).T @ X - (HX * (w / H)[:, None]).T @ HX
        db = np.linalg.solve(A + 1e-8 * np.eye(len(A)), X.T @ (w[st] * g) - HX.T @ (w * G / H))
        da = np.where(np.bincount(st, minlength=S) > 0, (G - HX @ db) / H, 0)
        step = min(1.0, 2 / max(np.abs(db).max(), np.abs(da).max(), 1e-12))
        b, a = b + step * db, a + step * da
        if max(np.abs(db).max(), np.abs(da).max()) < 1e-8:
            return b, a, True
    return b, a, False


def fit(q, X, model, last=1):
    """The last coefficients of one model for one window or year; a fit that cannot be completed is missing, and summary counts those."""
    if model == "multilevel":
        try:
            return nv.Model(q, [q.periods(), varied(X)[:, None, :]], q.n, q.hid).fit().b[-last:]
        except np.linalg.LinAlgError:
            return np.full(last, np.nan)
    states, st = np.unique(q.one.st.to_numpy(), return_inverse=True)
    some = (np.bincount(st, np.where(q.hid[:, 0], 1, q.n[:, 0])) > 0)[st]             # a state without a death has no level and says nothing about the slopes
    y, hid, off, X, st = q.n[some, 0], q.hid[some, 0], q.off[some, 0], varied(X[some]), np.unique(st[some], return_inverse=True)[1]
    S = st.max() + 1
    b, _, ok = poisson(st, S, y, hid, off, X, np.ones(S), np.zeros(X.shape[1]), np.full(S, np.log(np.maximum(y, .5).sum() / np.exp(off).sum())))
    return b[-last:] if ok else np.full(last, np.nan)


def slopes(c, p, times, controls=True, ways=("shared", "alone", "one")):
    """Rows of window or year, controls, model, way of fitting, the metropolitan gradient and the nonmetropolitan one."""
    for t in times:
        pt = p[p.t == t]
        k = c[c.fips.isin(pt.fips)]
        q = nv.Panel(k, pt)
        g, d, ctl = q.one.metro.to_numpy(float)[:, None], q.county("distress"), q.county(*CTL) if controls else q.one.metro.to_numpy(float)[:, None]
        two = [nv.Panel(z, pt[pt.fips.isin(z.fips)]) for z in (k[k.metro], k[~k.metro])] if "alone" in ways else []
        for m in MODELS:
            if "shared" in ways:                                                     # the controls hold the groups' own levels: the urban classes, or the group itself
                yield t, controls, m, "shared", *fit(q, np.hstack([ctl, d * g, d * (1 - g)]), m, 2)
            if "alone" in ways:
                yield t, controls, m, "alone", *(fit(z, z.county(*(CTL if controls else ()), "distress"), m)[0] for z in two)
            if "one" in ways:
                yield t, controls, m, "one", *np.repeat(fit(q, q.county(*(CTL if controls else ()), "distress"), m), 2)


def draws(a, first, last):
    c, p = data(a.folder)
    all_years, syn_years = years(a.all, c.fips), years(a.syn, c.fips)
    rows = []
    for r in range(int(first), int(last) + 1):
        for deaths, q, runs in (("all overdoses", p, ((WINDOWS, True), ((2005, 2017), False))), ("all overdoses", all_years, ((YEARS, True), ((2018, 2024), False))), ("synthetic opioids", syn_years, (((2018, 2022, 2024), True),))):
            cb, qb = nv.resample(c, q, r)                                            # the same states for the same r, whatever the deaths
            rows += [(r, deaths, *v) for times, controls in runs for v in slopes(cb, qb, times, controls)]
        pd.DataFrame(rows, columns=["draw", "deaths", "t", "controls", "model", "way", "metro", "nonmetro"]).to_csv(a.out / f"metro_draws_{int(first):04d}_{int(last):04d}.csv", index=False)


def simulated(pan, fixed, v, seed):
    y, hid = ck.draw(pan, fixed, v, np.random.default_rng(seed))
    return pd.DataFrame(dict(fips=np.repeat(pan.fips, pan.T), t=np.tile(pan.times, pan.N), n=np.where(hid, np.nan, y).ravel(), hidden=hid.ravel().astype(int), py=np.exp(pan.off).ravel()))


def path(a, first, last):
    """Deaths come from the model of all seven windows, with the gradient of each window as estimated for all counties together."""
    c, p = data(a.folder)
    pan = nv.Panel(c, p)
    X = ck.design(pan, "hardship")
    true = nv.Model(pan, X, pan.n, pan.hid).fit()
    seen = np.array([v[-1] for v in slopes(c, p, pan.times, ways=("one",)) if v[2] == "multilevel"])
    fixed = np.concatenate(X, axis=2)[:, :, :-1] @ true.b[:-1] + pan.county("distress") * seen[None]
    rows = []
    for w in range(int(first), int(last) + 1):
        rows += [(w, *v) for v in slopes(c, simulated(pan, fixed, true.v, 20261226000 + w), (2005, 2017), ways=("shared", "alone"))]
        pd.DataFrame(rows, columns=["world", "t", "controls", "model", "way", "metro", "nonmetro"]).to_csv(a.out / f"metro_path_{int(first):03d}_{int(last):03d}.csv", index=False)


def still(a, first, last):
    """Deaths come from the model of the seven years 2018-2024 with one gradient, for the counties with a population in every year."""
    c, _ = data(a.folder)
    q = years(a.all, c.fips)
    n = q.groupby("fips").t.nunique()
    c = c[c.fips.isin(n[n == len(YEARS)].index)]
    pan = nv.Panel(c, q[q.fips.isin(c.fips)])
    X = ck.design(pan, "hardship")
    true = nv.Model(pan, X, pan.n, pan.hid).fit()
    fixed = np.concatenate(X, axis=2) @ true.b
    rows = []
    for w in range(int(first), int(last) + 1):
        rows += [(w, *v) for v in slopes(c, simulated(pan, fixed, true.v, 20261227000 + w), (2018, 2024))]
        pd.DataFrame(rows, columns=["world", "t", "controls", "model", "way", "metro", "nonmetro"]).to_csv(a.out / f"metro_still_{int(first):03d}_{int(last):03d}.csv", index=False)


def one_out(job):
    c, q, s = job
    k = c[c.st != s]
    return [(s, *v) for v in slopes(k, q[q.fips.isin(k.fips)], (2005, 2017, 2018, 2024))]


def states(a):
    c, p = data(a.folder)
    q = pd.concat([p[p.t.isin((2005, 2017))], years(a.all, c.fips).query("t in (2018, 2024)")])
    with Pool(int(os.environ.get("P7_PROCESSES", 4))) as pool:
        r = pd.DataFrame([v for z in pool.imap_unordered(one_out, [(c, q, s) for s in ("none", *np.sort(c.st.unique()))]) for v in z], columns=["without", "t", "controls", "model", "way", "metro", "nonmetro"])
    r["less"] = r.metro - r.nonmetro
    rows = []
    for (m, w), g in r.groupby(["model", "way"]):
        for k in ("metro", "nonmetro", "less") if w != "one" else ("metro",):
            z = g.pivot(index="without", columns="t", values=k)
            for x, y in ((2005, 2017), (2018, 2024), (2005, 2024)):
                v = (z[y] - z[x]).drop("none")
                rows.append((m, w, "all" if w == "one" else k, f"{x} to {y}", z.loc["none", y] - z.loc["none", x], v.min(), v.idxmin(), v.max(), v.idxmax(), int(v.notna().sum())))
    t = pd.DataFrame(rows, columns=["model", "way", "group", "change", "all_states", "lowest", "lowest_without", "highest", "highest_without", "states"])
    t.to_csv(a.out / "metro_without_one_state.csv", index=False)
    print(t.round(3).to_string())


def by_size(job):
    """One draw of states: the gradients of three groups by population, and one gradient for the counties outside the most populous tenth."""
    c, p, r = job
    c, p = nv.resample(c, p, r)
    rows = []
    for t in (2005, 2017):
        q, rest = nv.Panel(c, p[p.t == t]), c[c.third != SIZES[0]]
        G = np.column_stack([(q.one.third == k).to_numpy(float) for k in SIZES])
        X, z = np.hstack([q.county(*CTL), G[:, :-1], q.county("distress") * G]), nv.Panel(rest, p[(p.t == t) & p.fips.isin(rest.fips)])
        for m in MODELS:
            rows += [(r, t, m, k, v) for k, v in zip((*SIZES, "all but the most populous tenth"), (*fit(q, X, m, 3), *fit(z, z.county(*CTL, "distress"), m)))]
    return rows


SIZES = ("most populous tenth", "next four tenths", "smaller half")


def population(a, last=0):
    """One model for all counties with the controls shared and a gradient for the most populous tenth, the next four tenths and the smaller half; and one gradient without the most populous tenth."""
    c, p = data(a.folder)
    size = c.pop2000.rank(method="first") / len(c)
    c = c.assign(third=np.where(size > .9, SIZES[0], np.where(size > .5, SIZES[1], SIZES[2])))
    with Pool(int(os.environ.get("P7_PROCESSES", 4))) as pool:
        d = pd.DataFrame([v for z in pool.imap_unordered(by_size, [(c, p, r) for r in range(int(last) + 1)]) for v in z], columns=["draw", "t", "model", "group", "b"])
    w = d.pivot(index=["model", "draw", "group"], columns="t", values="b")
    w = w.assign(change=w[2017] - w[2005]).change.unstack("group")
    w["smaller half less the most populous tenth"] = w[SIZES[2]] - w[SIZES[0]]
    e = d[d.draw == 0].set_index(["model", "group", "t"]).b
    rows = []
    for m in MODELS:
        for k in w:
            b, *ends = interval(w.loc[m][k]) if int(last) else (w.loc[(m, 0), k], np.nan, np.nan, 0)
            n = {SIZES[0]: (c.third == SIZES[0]).sum(), SIZES[1]: (c.third == SIZES[1]).sum(), SIZES[2]: (c.third == SIZES[2]).sum(), "all but the most populous tenth": (c.third != SIZES[0]).sum()}.get(k, len(c))
            rows.append((m, k, int(n), *(e.get((m, k, t), np.nan) for t in (2005, 2017)), b, *ends))
    r = pd.DataFrame(rows, columns=["model", "group", "counties", "2005", "2017", "change", "lo", "hi", "draws"])
    r.to_csv(a.out / "metro_population.csv", index=False)
    print(r.round(4).to_string())


def later(a, index):
    """Every slope with the index of 2008-2012, standardized over the same counties."""
    c, p = data(a.folder)
    new = c.fips.map(pd.read_csv(index, dtype={"fips": str}).set_index("fips").index_2010)
    assert new.notna().all(), "a county without the later index"
    q = pd.concat([p[p.t.isin((2005, 2017))], years(a.all, c.fips).query("t in (2018, 2024)")])
    r = pd.DataFrame(slopes(c.assign(distress=(new - new.mean()) / new.std(ddof=0)), q, (2005, 2017, 2018, 2024)), columns=["t", "controls", "model", "way", "metro", "nonmetro"])
    r["less"] = r.metro - r.nonmetro
    rows = []
    for (m, w), g in r.groupby(["model", "way"]):
        for k in ("metro", "nonmetro", "less") if w != "one" else ("metro",):
            z = g.set_index("t")[k]
            rows += [(m, w, "all" if w == "one" else k, what, v) for what, v in [(str(t), z[t]) for t in z.index] + [(f"{x} to {y}", z[y] - z[x]) for x, y in ((2005, 2017), (2018, 2024), (2005, 2024))]]
    r = pd.DataFrame(rows, columns=["model", "way", "group", "what", "b"])
    r.to_csv(a.out / "metro_later_index.csv", index=False)
    print(f"correlation of the two indices {np.corrcoef(c.distress, new)[0, 1]:.3f}")
    print(r.pivot(index=["model", "way", "group"], columns="what", values="b").round(3).to_string())


def each_state(k, q):
    """The change from 2018 to 2022 in the gradient of synthetic-opioid deaths, by a Poisson model with effects for each state and year: with one gradient for all states, and with one for each."""
    y, hid, off, d, C, st, late = [], [], [], [], [], [], []
    for t in (2018, 2022):
        z = q[(q.t == t) & q.fips.isin(k.fips)]
        pan = nv.Panel(k[k.fips.isin(z.fips)], z)
        for v, x in ((y, pan.n[:, 0]), (hid, pan.hid[:, 0]), (off, pan.off[:, 0]), (d, pan.county("distress")[:, 0]), (C, varied(pan.county(*CTL))), (st, pan.one.st.to_numpy()), (late, np.full(pan.N, float(t == 2022)))):
            v.append(x)
    C = np.block([[C[0], np.zeros((len(C[0]), C[1].shape[1]))], [np.zeros((len(C[1]), C[0].shape[1])), C[1]]])
    y, hid, off, d, st, late = map(np.concatenate, (y, hid, off, d, st, late))
    y, name = np.where(hid, 0, y), pd.Series(np.char.add(st.astype(str), late.astype(str)))
    use = (pd.Series(np.where(hid, 1, y)).groupby(name).transform("sum") > 0).to_numpy()      # a state and year without a death has no level and says nothing about the slopes
    y, hid, off, d, st, late, C, name = (v[use] for v in (y, hid, off, d, st, late, C, name.to_numpy()))
    cell = np.unique(name, return_inverse=True)[1]
    S, out = cell.max() + 1, []
    for D in (d[:, None], np.column_stack([d * (st == s) for s in np.unique(st) if np.ptp(d[st == s]) > 0])):
        X = np.column_stack([C, D, d * late])
        b, _, ok = poisson(cell, S, y, hid, off, X, np.ones(S), np.zeros(X.shape[1]), np.full(S, np.log(y.sum() / np.exp(off).sum())))
        out.append(b[-1] if ok else np.nan)
    return out


def why(a):
    """All overdose deaths, 2005-2007 and 2017-2019: the multilevel model with an effect for each state in place of random ones; the weight of a county with 1,000 expected deaths beside one with 10,
    which the variance between counties sets; the weight of the nonmetropolitan counties that the one gradient's change implies beside the two groups'; and how much of the two models'
    disagreement that weight accounts for, beside the groups' own changes (a change is k * nonmetropolitan + (1 - k) * metropolitan, taken apart at the averages of the two models). Then each_state
    for each group, and how far the gradients move without Connecticut, whose counties have no population after 2021."""
    c, p = data(a.folder)
    rows = []
    for t in (2005, 2017):
        q = nv.Panel(c, p[p.t == t])
        st, ctl, d = q.codes["state"][0], q.county(*CTL), q.county("distress")
        m = nv.Model(q, [q.periods(), varied(np.hstack([ctl, d]))[:, None, :]], q.n, q.hid).fit()
        f = nv.Model(q, [q.periods(), varied(np.hstack([ctl, np.eye(st.max() + 1)[st][:, 1:], d]))[:, None, :]], q.n, q.hid, (("market", True),)).fit()
        weight = lambda n: n / (1 + n * m.v["county"])                              # what a county with n expected deaths says about its level, given the variance between counties
        rows += [(f"multilevel model, {t}-{t + 2}", m.b[-1]), (f"multilevel model with an effect for each state, {t}-{t + 2}", f.b[-1]), (f"variance between counties, {t}-{t + 2}", m.v["county"]),
                 (f"weight of a county with 1,000 expected deaths over one with 10, {t}-{t + 2}", weight(1000) / weight(10))]
    s = pd.DataFrame(slopes(c, p, (2005, 2017), ways=("shared", "one")), columns=["t", "controls", "model", "way", "metro", "nonmetro"]).set_index(["model", "way", "t"])[["metro", "nonmetro"]]
    k, two, all_ = {}, {}, {}
    for m in MODELS:
        all_[m], two[m] = (s.loc[(m, w, 2017)] - s.loc[(m, w, 2005)] for w in ("one", "shared"))
        k[m] = (all_[m].metro - two[m].metro) / (two[m].nonmetro - two[m].metro)
        rows.append((f"weight of nonmetropolitan counties in the change of the one gradient, {m}", k[m]))
    (m, w), mean = MODELS, sum(k.values()) / 2
    parts = dict(weight=(k[m] - k[w]) * sum(two[i].nonmetro - two[i].metro for i in MODELS) / 2, metropolitan=(1 - mean) * (two[m].metro - two[w].metro), nonmetropolitan=mean * (two[m].nonmetro - two[w].nonmetro))
    gap = all_[m].metro - all_[w].metro
    assert abs(sum(parts.values()) - gap) < 1e-12
    rows += [(f"share of the two models' disagreement about the change that comes from {lab}", parts[i] / gap)
             for i, lab in (("weight", "the weight of nonmetropolitan counties"), ("metropolitan", "the metropolitan change"), ("nonmetropolitan", "the nonmetropolitan change"))]
    q = years(a.syn, c.fips)
    for name, k in (("metropolitan", c[c.metro]), ("nonmetropolitan", c[~c.metro])):
        rows += [(f"synthetic-opioid deaths, {name}, 2018 to 2022, {lab}", v) for lab, v in zip(("one gradient for all states", "a gradient for each state"), each_state(k, q))]
    z = pd.concat([p[p.t.isin((2005, 2014, 2017))], years(a.all, c.fips).query("t == 2018")])
    every, less = (pd.DataFrame(slopes(k, z[z.fips.isin(k.fips)], (2005, 2014, 2017, 2018)))[[4, 5]].to_numpy() for k in (c, c[c.st != "09"]))
    rows.append(("largest move of any gradient of 2005-2007, 2014-2016, 2017-2019 or 2018 without Connecticut", np.abs(less - every).max()))
    r = pd.DataFrame(rows, columns=["what", "value"])
    r.to_csv(a.out / "metro_why.csv", index=False)
    print(r.round(4).to_string())


def shares(a, totals, windows):
    """Hidden counts: what a state's published total leaves for its hidden counties, divided among them equally and, in the second column, by population, each count from 1 to 9."""
    c, _ = data(a.folder)
    num = lambda v: pd.to_numeric(v.str.replace(",", ""), errors="coerce")
    people = c.set_index("fips").pop2000

    def by_population(n, average):                                                  # the hidden counties of one state: counts in proportion to people, held to 1 to 9 and to the state's sum
        x, lo, hi = people[n.index].to_numpy(float), 0.0, 1e3 / people[n.index].min()
        for _ in range(80):
            k = (lo + hi) / 2
            lo, hi = (k, hi) if np.clip(k * x, 1, 9).sum() < average * len(x) else (lo, k)
        return pd.Series(np.clip(k * x, 1, 9), index=n.index)

    def state(f):
        z = pd.read_csv(pathlib.Path(totals) / f, sep="\t", dtype=str)
        z = z.rename(columns={k: "st" for k in z if "State" in k and k.endswith("Code")})
        z = z[z.st.notna() & z["Year Code"].fillna("").str.fullmatch(r"\d{4}")]
        return z.assign(st=z.st.str.zfill(2), y=z["Year Code"].astype(int), d=num(z.Deaths))
    early, recent = state("wonder_overdose_all_state_year_1999_2020.tsv").query("y <= 2019"), state("wonder_overdose_all_state_year_2018_2024.tsv").query("y <= 2024")
    tot = {**early.assign(t=(early.y - 1999) // 3 * 3 + 1999).groupby(["st", "t"]).d.sum(min_count=3).to_dict(), **{(s, y): d for s, y, d in zip(recent.st, recent.y, recent.d)}}
    w = pd.read_csv(a.all, sep="\t", dtype=str)
    code = next(k for k in w if "county" in k.lower() and "code" in k.lower())
    rows = [("people in 2000", *[float(c[~c.metro].pop2000.sum() / c.pop2000.sum())] * 2, int((~c.metro).sum()), int(c.metro.sum()))]
    for t in WINDOWS + YEARS:
        if t in WINDOWS:
            f = pd.read_csv(pathlib.Path(windows) / f"ucd_od_{t}_{t + 2}_county.tsv", sep="\t", dtype=str)[["fips", "deaths"]]
        else:
            f = w[w[code].fillna("").str.fullmatch(r"\d{5}") & (w["Year Code"] == str(t))].rename(columns={code: "fips", "Deaths": "deaths"})[["fips", "deaths"]]
        f = f.assign(st=f.fips.str[:2], n=num(f.deaths), hid=f.deaths.eq("Suppressed"))
        f = f[f.st.isin(c.fips.str[:2])]
        g = f.groupby("st").agg(shown=("n", "sum"), cells=("hid", "sum"))
        mean = ((pd.Series({s: tot.get((s, t), np.nan) for s in g.index}) - g.shown) / g.cells.where(g.cells > 0)).clip(1, 9)
        f = f[f.fips.isin(c.fips)].set_index("fips")
        far = ~f.index.isin(c[c.metro].fips)
        assert mean[f.st[f.hid].unique()].notna().all(), "a state with hidden counts but no total"
        equal = f.n.where(~f.hid, f.st.map(mean))
        people_first = f.n.fillna(pd.concat([by_population(h.n, mean[s]) for s, h in f[f.hid].groupby("st")]))
        rows.append((f"overdose deaths, {t}" + (f"-{t + 2}" if t in WINDOWS else ""), *(float(n[far].sum() / n.sum()) for n in (equal, people_first)), int(far.sum()), int((~far).sum())))
    r = pd.DataFrame(rows, columns=["of", "nonmetropolitan_share", "nonmetropolitan_share_by_population", "nonmetropolitan_counties", "metropolitan_counties"])
    r.to_csv(a.out / "metro_shares.csv", index=False)
    print(r.round(3).to_string())


def interval(v):
    """V by draw: draw 0 is the estimate, the others the draws of states."""
    b = v.drop(0).dropna()
    return v.loc[0], *np.percentile(b, [2.5, 97.5]), len(b)


def summary(a):
    read = lambda name: pd.concat([pd.read_csv(f) for f in sorted(a.out.glob(f"metro_{name}_*.csv")) if f.stem.split("_")[-1].isdigit()])
    key = ["deaths", "controls", "model", "way"]
    d = read("draws").drop_duplicates(["draw", *key, "t"])
    d["less"] = d.metro - d.nonmetro
    rows = []
    for k, g in d.groupby(key):
        for group in ("metro", "nonmetro", "less") if k[3] != "one" else ("metro",):
            z = g.pivot(index="draw", columns="t", values=group)
            for what, v in [(str(t), z[t]) for t in z] + [(f"{x} to {y}", z[y] - z[x]) for x, y in CHANGES if x in z and y in z]:
                rows.append((*k, "all" if k[3] == "one" else group, what, *interval(v)))
    r = pd.DataFrame(rows, columns=[*key, "group", "what", "b", "lo", "hi", "draws"])
    r.to_csv(a.out / "metro_slopes.csv", index=False)
    print("draws of states:", d.draw.max(), "; fewest behind an interval:", r.draws.min(), "; slopes missing:", int(d[["metro", "nonmetro"]].isna().sum().sum()), "of", 2 * len(d))
    rows = []
    for name, (x, y) in (("path", (2005, 2017)), ("still", (2018, 2024))):
        s = read(name)
        s["less"] = s.metro - s.nonmetro
        for k, g in s.groupby(["model", "way"]):
            for group in ("metro", "nonmetro", "less") if k[1] != "one" else ("metro",):
                z = g.pivot(index="world", columns="t", values=group)
                v = (z[y] - z[x]).dropna()
                rows.append((name, *k, "all" if k[1] == "one" else group, f"{x} to {y}", v.mean(), v.std(ddof=1), len(v)))
    s = pd.DataFrame(rows, columns=["simulated", "model", "way", "group", "change", "mean", "sd", "data_sets"])
    s.to_csv(a.out / "metro_simulated.csv", index=False)
    print(s.round(4).to_string())
    show = r[r.deaths.eq("all overdoses") & r.controls & r.what.isin(["2005", "2014", "2017", "2024", "2005 to 2017", "2018 to 2024"])]
    print(show.assign(text=[f"{b:+.3f} ({x:+.3f} to {y:+.3f})" for b, x, y in zip(show.b, show.lo, show.hi)]).pivot(index=["model", "way", "group"], columns="what", values="text").to_string())


if __name__ == "__main__":
    a = SimpleNamespace(folder=sys.argv[1], all=sys.argv[2], syn=sys.argv[3], out=pathlib.Path(sys.argv[4]))
    a.out.mkdir(parents=True, exist_ok=True)
    dict(draws=draws, path=path, still=still, states=states, population=population, later=later, why=why, shares=shares, summary=summary)[sys.argv[5]](a, *sys.argv[6:])
