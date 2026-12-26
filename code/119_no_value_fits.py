"""Every multilevel model of the paper with no value given to hidden counts (code/118), beside the same models
with every hidden count at 1, 5 or 9, which code/120 checks against the saved lme4 fits. Variances, coefficients and shares only.

  python -I 119_no_value_fits.py <data folder> <extras folder> <out folder> <task> [arguments]

The data folder holds counties.csv, panel_windows.csv (all overdoses, seven three-year windows) and panel_years.csv (synthetic opioids by
year, with the half-year arrival dates). The extras folder holds border.csv (each county's log travel time by road to the nearest port of entry
on the Mexican border, tt_poe_log, as code/56 reads it), index_2010.csv (code/46), sci_regions.csv (code/93), placebo_k_regions.csv
(code/100) and pooled/ (deaths by county summed over eleven years, and the two placebo outcomes, from CDC WONDER).

Tasks
  fits <hidden> <spec> [<spec> ...]     named models, below; hidden is none, 1, 5 or 9 (3 too, for the pooled models)
  maps <hidden> <map> [<map> ...]       the window model without predictors, with a map in place of the drug markets
  outcomes <hidden> <outcome> <maps>    deaths summed over 2010-2020 (od, alcohol, suicide) with random intercepts for state, region and county
  boot <first> <last>                   state bootstrap of the window models, no value
  subsets <first> <last>                state bootstrap of the 16 subsets of four blocks, no value
  null <first> <last>                   data sets in which the gradients do not change at arrival, refitted with no value
  seen <first> <last>                   the same data sets refitted with every count seen
  gather <folder> [<folder> ...]        the files of these folders joined into fits.csv, maps.csv, outcomes.csv, boot.csv, subsets.csv, null.csv and seen.csv
"""
import importlib.util
import pathlib
import sys
from itertools import combinations

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("no_value_model", pathlib.Path(__file__).with_name("118_no_value_model.py"))
nv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nv)

DEMOG, FOUR, CONN = ("age65", "nhw", "lpop", "lpop2", "urbrur"), ("age65", "nhw", "lpop", "rx"), ("interstate", "mail_near")
CTL = DEMOG + ("rx",)
BLOCKS = {"D": DEMOG, "P": ("rx",), "H": ("distress",), "C": CONN}
DIV = (("state", True), ("market", True), ("division", True))
LEVELS = (("state", True), ("market", False), ("zone", False))     # code/38's split_levels: no market by period, and an intercept for each zone
KEEP = ("distress", "distress10", "interstate", "mail_near", "early", "border", "border2", "d_county", "d_zone", "d_state")

# each model: blocks as (kind, columns); kinds are Panel's methods, and "periods" is always first
C = lambda *c: ("constant", c)
T = lambda *c: ("by_period", c)
A = lambda *c: ("after", c)
WINDOWS = {"base": [], "demog": [C(*DEMOG)], "ctl": [C(*CTL)], "distress": [C(*CTL), C("distress")], "connect": [C(*CTL), C(*CONN)], "early": [C(*CTL), C("early")]}
WINDOWS["all"] = [C(*CTL), C("distress"), C(*CONN), C("early")]
WINDOWS["ctl_t"] = WINDOWS["all"] + [T(*FOUR)]
WINDOWS["distress_t"] = WINDOWS["ctl_t"] + [T("distress")]
WINDOWS["connect_t"] = WINDOWS["ctl_t"] + [T(*CONN)]
WINDOWS["both_t"] = WINDOWS["ctl_t"] + [T("distress"), T(*CONN)]
EXTRA = {"distress10": [C(*CTL), C("distress10")], "border": [C(*CTL), C("border", "border2")], "border_distress": [C(*CTL), C("distress"), C("border", "border2")],
         "base_div": [], "ctl_div": [C(*CTL)], "levels_none": [C("d_county", "d_zone", "d_state")], "levels_ctl": [C("d_county", "d_zone", "d_state"), C(*CTL)]}
SUBSETS = {"o_" + ("".join(s) or "none"): [C(*BLOCKS[b]) for b in s] for k in range(5) for s in combinations("DPHC", k)}
MAIN = [C(*CTL), C("distress"), C(*CONN), C("early")]
CAL = MAIN + [T(*FOUR, "distress", *CONN)]
YEARS = {"post_ctl": MAIN + [A(), A(*FOUR)], "cal_ctl": CAL + [A(), A(*FOUR)]}
for a, b in (("post", "post_ctl"), ("cal", "cal_ctl")):
    YEARS[a + "_distress"] = YEARS[b] + [A("distress")]
    YEARS[a + "_connect"] = YEARS[b] + [A(*CONN)]
    YEARS[a + "_both"] = YEARS[b] + [A("distress"), A(*CONN)]
swap = lambda blocks: [(k, tuple("distress10" if c == "distress" else c for c in cols)) for k, cols in blocks]
YEARS["post_ctl10"], YEARS["post_distress10"] = swap(YEARS["post_ctl"]), swap(YEARS["post_distress"])
YEARS["post_ctl_div"] = YEARS["post_ctl"]
GROUPS = {"base_div": DIV, "ctl_div": DIV, "post_ctl_div": DIV, "levels_none": LEVELS, "levels_ctl": LEVELS}


def read(data, extras):
    c = pd.read_csv(data / "counties.csv", dtype={"fips": str, "st": str, "market": str, "zone": str})
    z = lambda v: (v - v.mean()) / v.std()
    b = pd.read_csv(extras / "border.csv", dtype={"fips": str})
    b["fips"] = b.fips.str.zfill(5)
    c["border"] = z(b.set_index("fips").tt_poe_log.reindex(c.fips)).to_numpy()
    c["border2"] = c.border ** 2
    c["distress10"] = z(pd.read_csv(extras / "index_2010.csv", dtype={"fips": str}).set_index("fips").index_2010.reindex(c.fips)).to_numpy()
    c["division"] = c.st.str.zfill(2).map(nv.DIVISION).astype(str)
    mean = lambda g: (c.distress * c.pop2000).groupby(g).transform("sum") / c.pop2000.groupby(g).transform("sum")
    c["d_state"] = mean(c.st)
    c["d_zone"] = mean(c.zone) - c.d_state
    c["d_county"] = c.distress - mean(c.zone)
    assert not c[["border", "distress10", "division", "d_zone", "early_z1", "early_z9"]].isna().any().any()
    return c


def early(c, hidden):
    """Overdose deaths in 1985-1998 with their own hidden counts at 1, at 9, or the mean of the two, as in code/38."""
    return c.assign(early={"1": c.early_z1, "9": c.early_z9}.get(str(hidden), (c.early_z1 + c.early_z9) / 2))


def blocks(pan, spec):
    X, names = [pan.periods()], [f"period_{t}" for t in pan.times]
    for kind, cols in spec:
        X.append(getattr(pan, kind)(*cols))
        lab = [c for c in cols if c != "urbrur"]
        n = X[-1].shape[2]
        if kind == "after":
            names += [f"{c}:post" for c in cols] if cols else ["post"]
        elif kind == "by_period":
            names += [f"{c}:{t}" for t in pan.times[1:] for c in cols]
        else:
            k = []
            for c in cols:
                k += [c] if c != "urbrur" else [f"urban_{i}" for i in range(n - len(lab))]
            names += k
    assert len(names) == sum(x.shape[2] for x in X), (len(names), [x.shape for x in X])
    return X, names


def add_groups(pan, spec):
    for g, _ in GROUPS.get(spec, ()):
        if g not in pan.codes:
            pan.group(g, pan.one[g])
    return GROUPS.get(spec, nv.DEFAULT)


def record(panel, hidden, name, m, names):
    """The rows a fit leaves: variances, coefficients of interest and their standard errors."""
    rows = [(panel, hidden, name, "variance", "time", m.time, np.nan)] + [(panel, hidden, name, "variance", k, x, np.nan) for k, x in m.v.items()]
    for j, t in enumerate(names):
        if t.split(":")[0] in KEEP or t == "post":
            rows.append((panel, hidden, name, "coefficient", t, m.b[j], m.se[j]))
    rows.append((panel, hidden, name, "fit", "loglik", m.ll, np.nan))
    return rows


COLS = ["panel", "hidden", "spec", "kind", "term", "value", "se"]


def pooled(extras, c, label):
    """Deaths by county summed over years: one period, or two together."""
    files = {"1999-2009": "ucd_od_1999_2009_county.tsv", "2010-2020": "ucd_od_2010_2020_county.tsv", "2011-2013": "ucd_od_2011_2013_county.tsv", "2017-2019": "ucd_od_2017_2019_county.tsv"}
    out = []
    for lab in label.split("+"):
        x = pd.read_csv(extras / "pooled" / files[lab], sep="\t", dtype=str)
        h = x.deaths.eq("Suppressed")
        out.append(pd.DataFrame(dict(fips=x.fips.str.zfill(5), t=int(lab[:4]), n=pd.to_numeric(x.deaths.str.replace(",", ""), errors="coerce").where(~h, -1.0), hidden=h.astype(int),
                                     py=pd.to_numeric(x.population.str.replace(",", ""), errors="coerce"))))
    q = pd.concat(out).dropna()
    q = q[(q.py > 0) & q.fips.isin(c.fips)]
    return q[q.groupby("fips").t.transform("size") == len(out)]


def fits(data, extras, out, hidden, *names):
    c, rows, start, pans = early(read(data, extras), hidden), [], {}, {}
    for name in names:
        panel, spec_name = name.split(":") if ":" in name else (("years" if name in YEARS else "windows"), name)
        if panel not in pans:
            if panel in ("windows", "years"):
                p = pd.read_csv(data / f"panel_{panel}.csv", dtype={"fips": str})
            elif panel.startswith("window"):                                         # one window alone, as code/38's period()
                p = pd.read_csv(data / "panel_windows.csv", dtype={"fips": str}).query("t == @t", local_dict=dict(t=int(panel[6:])))
            else:
                p = pooled(extras, c, panel)
            pans[panel] = nv.Panel(c, p)
        pan = pans[panel]
        X, terms = blocks(pan, {**WINDOWS, **EXTRA, **SUBSETS, **YEARS}[spec_name])
        y, hid = pan.counts(hidden)
        m = nv.Model(pan, X, y, hid, add_groups(pan, spec_name)).fit(start.get(panel), tol=1e-12)
        start[panel] = m.v
        rows += record(panel, hidden, spec_name, m, terms)
        print(panel, hidden, spec_name, "lasting", round(m.lasting, 4), "evaluations", m.evals, flush=True)
    tag = f"{hidden}_{names[0].replace(':', '-').replace('+', 'and')}_{len(names)}"
    pd.DataFrame(rows, columns=COLS).to_csv(out / f"fits_{tag}.csv", index=False)


def region_maps(data, extras, names):
    """County columns for the maps: market, placebo0-199, sci10/22/50 and p10_/p50_0-199."""
    c = pd.read_csv(data / "counties.csv", dtype={"fips": str, "st": str, "market": str, "zone": str})
    for f in ("sci_regions.csv", "placebo_k_regions.csv"):
        k = [n for n in names if n not in c]
        if k:
            s = pd.read_csv(extras / f, dtype=str)
            s["fips"] = s.fips.str.zfill(5)
            c = c.merge(s[["fips"] + [n for n in k if n in s]], on="fips")
    assert len(c) == 3055 and all(n in c for n in names)
    return c


def expand(names):
    """Placebo:0:49 stands for placebo0 to placebo49, and p10_:0:49 for p10_0 to p10_49."""
    out = []
    for n in names:
        if ":" in n:
            s, a, b = n.split(":")
            out += [f"{s}{i}" for i in range(int(a), int(b) + 1)]
        else:
            out.append(n)
    return out


def maps(data, extras, out, hidden, *names):
    tag = f"{hidden}_{names[0].replace(':', '-')}"
    names = expand(names)
    c, p = region_maps(data, extras, names), pd.read_csv(data / "panel_windows.csv", dtype={"fips": str})
    rows = []      # each map starts from the same values and runs to a tight tolerance, since some random maps lie close to the real one
    pan = nv.Panel(c, p)
    y, hid = pan.counts(hidden)
    for name in names:
        pan.group("market", pan.one[name])
        m = nv.Model(pan, [pan.periods()], y, hid).fit(tol=1e-12)
        rows.append(dict(hidden=hidden, map=name, regions=len(pan.codes["market"][1]), time=m.time, **m.v))
        pd.DataFrame(rows).to_csv(out / f"maps_{tag}.csv", index=False)


def outcomes(data, extras, out, hidden, outcome, *names):
    tag = f"{outcome}_{hidden}_{names[0].replace(':', '-')}"
    names = expand(names)
    c = region_maps(data, extras, names)
    x = pd.read_csv(extras / "pooled" / f"ucd_{outcome}_2010_2020_county.tsv", sep="\t", dtype=str)
    x = x[x.deaths != "Missing"]
    h = x.deaths.eq("Suppressed")
    q = pd.DataFrame(dict(fips=x.fips.str.zfill(5), t=2010, n=pd.to_numeric(x.deaths.str.replace(",", ""), errors="coerce").where(~h, -1.0), hidden=h.astype(int),
                          py=pd.to_numeric(x.population.str.replace(",", ""), errors="coerce"))).dropna()
    q = q[(q.py > 0) & q.fips.isin(c.fips)]
    pan = nv.Panel(c, q)
    y, hid = pan.counts(hidden)
    rows = []
    for name in names:
        pan.group("market", pan.one[name])
        m = nv.Model(pan, [pan.periods()], y, hid).fit(tol=1e-12)
        rows.append(dict(outcome=outcome, hidden=hidden, map=name, counties=pan.N, hidden_share=pan.hid.mean(), **m.v))
    pd.DataFrame(rows).to_csv(out / f"outcomes_{tag}.csv", index=False)


def boot(data, extras, out, first, last):
    c = early(read(data, extras), "none")
    p = pd.read_csv(data / "panel_windows.csv", dtype={"fips": str})
    rows = []
    for r in range(int(first), int(last) + 1):
        pan, start = nv.Panel(*nv.resample(c, p, r)), None
        for name in ("base", "ctl", "distress", "connect", "early", "all", "ctl_t", "distress_t", "connect_t", "both_t"):
            m = nv.Model(pan, blocks(pan, WINDOWS[name])[0], pan.n, pan.hid).fit(start)
            start = m.v
            rows.append(dict(draw=r, spec=name, time=m.time, **m.v))
        pd.DataFrame(rows).to_csv(out / f"boot_{int(first):04d}_{int(last):04d}.csv", index=False)


def subsets(data, extras, out, first, last):
    c = early(read(data, extras), "none")
    p = pd.read_csv(data / "panel_windows.csv", dtype={"fips": str})
    rows = []
    for r in range(int(first), int(last) + 1):
        pan, start = nv.Panel(*nv.resample(c, p, r)), None
        for name, s in SUBSETS.items():
            m = nv.Model(pan, blocks(pan, s)[0], pan.n, pan.hid).fit(start)
            start = m.v
            rows.append(dict(draw=r, spec=name, county=m.v["county"], state=m.v["state"], market=m.v["market"]))
        pd.DataFrame(rows).to_csv(out / f"subsets_{int(first):04d}_{int(last):04d}.csv", index=False)


def null(data, extras, out, first, last, kind="null"):
    """Counts drawn from the fitted means of post_ctl, which has no term for hardship or connectivity after arrival; counts of 1 to 9 hidden."""
    c = early(read(data, extras), "none")
    pan = nv.Panel(c, pd.read_csv(data / "panel_years.csv", dtype={"fips": str}))
    m0 = nv.Model(pan, blocks(pan, YEARS["post_ctl"])[0], pan.n, pan.hid).fit()
    mean, rows = np.exp(m0.eta), []
    design = {s: blocks(pan, YEARS[s]) for s in ("post_both", "cal_both")}
    for w in range(int(first), int(last) + 1):
        n = np.random.default_rng(20261224000 + w).poisson(mean).astype(float)
        hid = (n >= 1) & (n <= 9)
        for s, (X, terms) in design.items():
            m = nv.Model(pan, X, *((n, np.zeros_like(hid)) if kind == "seen" else (np.where(hid, -1.0, n), hid))).fit(m0.v)
            rows += [dict(world=w, spec=s, term=t, b=m.b[terms.index(t)], se=m.se[terms.index(t)]) for t in ("distress:post", "interstate:post", "mail_near:post")]
        pd.DataFrame(rows).to_csv(out / f"{kind}_{int(first):04d}_{int(last):04d}.csv", index=False)


def seen(data, extras, out, first, last):
    null(data, extras, out, first, last, "seen")


def gather(data, extras, out, *folders):
    for kind in ("fits", "maps", "outcomes", "boot", "subsets", "null", "seen"):
        files = [f for d in folders for f in sorted(pathlib.Path(d).glob(f"{kind}_*.csv"))]
        if files:
            z = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files])
            z.to_csv(out / f"{kind}.csv", index=False)
            print(kind, len(files), "files", len(z), "rows")


if __name__ == "__main__":
    a = sys.argv[1:]
    folder = pathlib.Path(a[2])
    folder.mkdir(parents=True, exist_ok=True)
    dict(fits=fits, maps=maps, outcomes=outcomes, boot=boot, subsets=subsets, null=null, seen=seen, gather=gather)[a[3]](pathlib.Path(a[0]), pathlib.Path(a[1]), folder, *a[4:])
