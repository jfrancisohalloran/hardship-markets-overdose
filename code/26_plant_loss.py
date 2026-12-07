"""Do overdose deaths rise after a zone loses large manufacturing plants or manufacturing jobs?

County Business Patterns counts manufacturing establishments of 500-999 and 1,000+ workers by county, 1998-2016 (withheld from 2017). Estimated large-plant jobs: 750 and 2,000 per plant.
This measures large plants lost or shrunk below 500, not closures as such. An event is a zone's first three-year window whose mean falls by a set share of the zone's total 2000 employment.
Deaths: WONDER pooled by county in three-year windows, 1999-2019, with suppressed cells at 1, 5 and 9. Each event group is compared with zones that had large plants in 2000 and never had an event,
within census division, with ADH's and the companion study's 2000 controls, on the change in log rate from the window before the event. Tests by state sign flips.

The CBP file comes from code/26_plant_inputs.py, with employment withheld for disclosure filled at the class midpoint, floor or ceiling. "Before" rows run from the prior window to the reference window, so a positive value means already rising.

  python code/26_plant_loss.py <companion out folder> <ADH dta dir> <CBP long pickle> <out csv>
"""
import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ts", HERE / "24_trade_shock.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)
mdt = ts.mdt
spec = importlib.util.spec_from_file_location("fu", HERE / "25_trade_followup.py")
fu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fu)
WINDOWS = [1999, 2002, 2005, 2008, 2011, 2014, 2017]  # first year of each three-year window
NDIV = len(ts.DIV)
SEED = 20261105


def plant_measures(path, cz, col="emp"):
    """Zone by window: estimated large-plant jobs, manufacturing jobs, and total employment in 2000."""
    D = pd.read_pickle(path)
    D = D[(D.year <= 2016) & D.cz.isin(cz)].copy()
    D["emp"] = D[col]
    mf = D[D.naics.str.startswith("31")].groupby(["cz", "year"])[["n500_999", "n1000", "emp"]].sum()
    jobs = (750 * mf.n500_999 + 2000 * mf.n1000).unstack("year").reindex(cz).fillna(0)
    mfg = mf.emp.unstack("year").reindex(cz).fillna(0)
    t0 = D[D.naics.str.startswith("--") & (D.year == 2000)].groupby("cz").emp.sum().reindex(cz).to_numpy(float)
    avg = lambda w: pd.DataFrame({y: w[[y, y + 1, y + 2]].mean(axis=1) for y in WINDOWS[:-1]})
    return avg(jobs), avg(mfg), t0, jobs[2000].to_numpy() > 0


def first_events(jobs, t0, thr):
    """First window start at which large-plant jobs fall by thr of 2000 employment; 0 if never."""
    loss = (-jobs.diff(axis=1)).iloc[:, 1:].div(t0, axis=0)
    hit = loss.to_numpy() >= thr
    return np.where(hit.any(1), np.array(loss.columns)[hit.argmax(1)], 0)


def state_test(y, x, wt, state, X, flips):
    """As rf_test in 24, keeping a slot for states absent from a stack."""
    sw = np.sqrt(wt)
    xt, yt = ts.wls_resid(x, X, sw), ts.wls_resid(y, X, sw)
    b = (wt * xt) @ yt / ((wt * xt) @ xt)
    s = np.bincount(state, wt * xt * yt, flips.shape[1])
    t = s.sum() / np.sqrt(np.sum(s ** 2))
    p = float((1 + np.sum((flips @ s) / np.sqrt(np.sum(s ** 2)) >= t)) / (flips.shape[0] + 1))
    u = np.bincount(state, wt * xt * (yt - b * xt), flips.shape[1])
    return float(b), float(np.sqrt(np.sum(u ** 2)) / ((wt * xt) @ xt)), p


def stacked(Y, g, cohorts, base, m, flips, lead=None, leads=(0,), extra=None, weighted=True, never=None):
    """Change in log rate from the reference window (the one before the event). leads: windows after the reference to average."""
    rows = []
    for s, c in enumerate(cohorts):
        ref = WINDOWS.index(c) - 1
        ks = [ref + k for k in leads if 0 <= ref + k < len(WINDOWS)] if lead is None else [ref + lead]
        if lead is None and len(ks) < len(leads):
            ks = [k for k in ks]
        if not ks or ks[0] < 0 or ks[-1] >= len(WINDOWS):
            continue
        tr = np.where(g == c)[0]
        ctl = np.where(never)[0]
        for grp, D in ((tr, 1.0), (ctl, 0.0)):
            for z_ in grp:
                dy_ = Y[z_, ks].mean() - Y[z_, ref]
                rows.append((z_, s, D, -dy_ if lead is not None and lead < 0 else dy_))  # earlier windows run forward to the reference
    A = np.array(rows)
    if len(A) == 0 or A[:, 2].sum() == 0:
        return None
    zi, st, D, dy = A[:, 0].astype(int), A[:, 1].astype(int), A[:, 2], A[:, 3]
    div = base[zi][:, :NDIV + 1]  # constant and divisions, by stack
    S = np.eye(st.max() + 1)[st]
    Xd = np.column_stack([S[:, j][:, None] * div for j in range(S.shape[1]) if D[st == j].sum() > 0])
    Xd = Xd[:, np.abs(Xd).sum(0) > 0]
    X = np.column_stack([Xd, base[zi][:, NDIV + 1:]] + ([extra[zi]] if extra is not None else []))
    wt = m["wt"][zi] if weighted else np.ones(len(zi))
    b, se, p = state_test(dy, D, wt, m["state"][zi], X, flips)
    return dict(b=b, se=se, p=p, ntr=int(D.sum()), nctl=int((1 - D).sum()))


def main(onea, dta, cbp, out):
    m = ts.inputs(onea, dta)
    d, k = m["d"], m["k"]
    flips = mdt.sign_flips(m["state"].max() + 1, 9999, SEED)
    jobs, mfg, t0, had = plant_measures(cbp, m["cz"])
    # controls ordered constant, divisions, the rest
    n = m["X"].shape[1]
    ctl_idx = list(range(1, 1 + len(ts.CTL)))
    div_idx = list(range(1 + len(ts.CTL), 1 + len(ts.CTL) + NDIV))
    rest = [i for i in range(1, n) if i not in div_idx]
    base = m["X"][:, [0] + div_idx + rest]
    Y = {}
    for b in (1, 5, 9):
        rows = []
        for w in WINDOWS:
            y, py = fu.read_pooled(fu.POOLED / f"ucd_od_{w}_{w + 2}_county.tsv", d["fips"])
            rows.append(ts.rate(y[b], py, m))
        Y[b] = np.column_stack(rows)
    Ybig = {b: Y[b] for b in Y}
    Rs = []

    def add(label, thr, bound, **kw):
        r = stacked(Ybig[bound], kw.pop("g"), kw.pop("cohorts"), base, m, flips, **kw)
        if r:
            Rs.append(dict(run=label, thr=thr, bound=bound, **{a: round(x, 4) if isinstance(x, float) else x for a, x in r.items()}))

    for thr in (.01, .02, .03, .05):
        g = first_events(jobs, t0, thr)
        print("threshold", thr, "zones by event window", {int(c): int((g == c).sum()) for c in np.unique(g)}, "never with plants", int(((g == 0) & had).sum()), flush=True)
        never = (g == 0) & had
        for bound in (1, 5, 9):
            co = [2005, 2008, 2011]
            add("after, windows 1-3, 2005-2011 events", thr, bound, g=g, cohorts=co, leads=(1, 2, 3), never=never)
            add("before: reference vs prior window", thr, bound, g=g, cohorts=co, lead=-1, never=never)
            if thr == .02:
                for L in (-1, 1, 2, 3, 4):
                    add(f"path, window {L}", thr, bound, g=g, cohorts=co, lead=L, never=never)
                add("after, with trade exposure", thr, bound, g=g, cohorts=co, leads=(1, 2, 3), never=never, extra=m["zv"])
                add("after, unweighted", thr, bound, g=g, cohorts=co, leads=(1, 2, 3), never=never, weighted=False)
                add("before, unweighted", thr, bound, g=g, cohorts=co, lead=-1, never=never, weighted=False)
                add("after, all never-event zones as controls", thr, bound, g=g, cohorts=co, leads=(1, 2, 3), never=g == 0)
                add("after, 2002 events, against 1999-2001", thr, bound, g=g, cohorts=[2002], leads=(1, 2, 3, 4), never=never)
                add("after, 2008 events only", thr, bound, g=g, cohorts=[2008], leads=(1, 2, 3), never=never)
                add("before, 2008 events only", thr, bound, g=g, cohorts=[2008], lead=-1, never=never)
                add("after, 2005 events only", thr, bound, g=g, cohorts=[2005], leads=(1, 2, 3), never=never)
                add("after, 2011 events only", thr, bound, g=g, cohorts=[2011], leads=(1, 2), never=never)
    # continuous: 2002-2004 to 2011-2013, with withheld manufacturing jobs at the midpoint, floor and ceiling
    Xc = m["X"]
    for col, tag in (("emp", "midpoint"), ("emp_lo", "floor"), ("emp_hi", "ceiling"), ("emp_shown", "withheld as zero")):
        j2, mf2, t2, _ = plant_measures(cbp, m["cz"], col)
        series = [(f"continuous, manufacturing job loss, withheld at {tag} (per SD)", np.asarray((mf2[2002] - mf2[2011]) / t2, float))]
        if col == "emp":
            series.append(("continuous, large-plant loss 2002-04 to 2011-13 (per SD)", np.asarray((j2[2002] - j2[2011]) / t2, float)))
            a_, b_ = (-j2.diff(axis=1)).iloc[:, 1:].div(t2, axis=0).to_numpy().ravel(), (-mf2.diff(axis=1)).iloc[:, 1:].div(t2, axis=0).to_numpy().ravel()
            print("correlation, fall in large-plant jobs and fall in manufacturing jobs", round(float(np.corrcoef(a_, b_)[0, 1]), 3))
        for lab, x in series:
            x_ = x / np.std(x)
            for bound in (1, 5, 9):
                for lab2, dy in (("later change", Y[bound][:, 4:7].mean(1) - Y[bound][:, 1]), ("earlier change 1999-01 to 2002-04", Y[bound][:, 1] - Y[bound][:, 0])):
                    b, se, p = state_test(dy, x_, m["wt"], m["state"], Xc, flips)
                    Rs.append(dict(run=lab + ": " + lab2, thr="", bound=bound, b=round(b, 4), se=round(se, 4), p=round(p, 4), ntr=k, nctl=""))
    df = pd.DataFrame(Rs)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200, "display.max_colwidth", 60, "display.max_rows", 200)
    print(df.pivot_table(index=["run", "thr"], columns="bound", values=["b", "p"], sort=False, aggfunc="first").to_string())
    print(df.groupby(["run", "thr"], sort=False)[["ntr", "nctl"]].first().head(4).to_string())
    g = first_events(jobs, t0, .02)
    print("trade exposure by event group: mean instrument, event zones vs never", round(float(np.average(m["zv"][np.isin(g, [2005, 2008, 2011])], weights=m["wt"][np.isin(g, [2005, 2008, 2011])])), 3), round(float(np.average(m["zv"][(g == 0) & had], weights=m["wt"][(g == 0) & had])), 3))


if __name__ == "__main__":
    main(*sys.argv[1:5])
