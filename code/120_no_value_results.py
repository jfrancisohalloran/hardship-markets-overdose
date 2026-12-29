"""Put the multilevel results without a value for hidden counts (code/119) where the tables and figures read them.

  python -I code/120_no_value_results.py <out_ref> <out_h>

Run after code/57, which links the saved results into out_h. Reads out_ref/no_value/{fits,maps,outcomes,null,seen,boot,subsets}.csv.
1. Compares code/119's fits at 1, 3, 5 and 9 with the saved lme4 fits (code/38, 49, 56, 63, 107 and 108) and stops if any variance differs by
   more than .003 or any coefficient by more than .002.
2. Adds the cell "none" to the files of out_h that hold those fits, so the tables gain a column without a value.
3. Writes the bootstrap intervals, the maps and the data sets without a change at arrival as no_value_*.csv in out_h.
Variances, coefficients and shares only.
"""
import pathlib
import sys
from itertools import permutations

import numpy as np
import pandas as pd

R = {"time": "time", "state": "st", "market": "market", "county": "fips", "state_time": "st:tf", "market_time": "market:tf", "county_time": "fips:tf",
     "division": "division", "division_time": "division:tf"}                                       # code/119's names and lme4's
LAST, DEP = ["state", "market", "county"], ["state_time", "market_time", "county_time"]
BLOCKS = {"D": "demography", "P": "prescribing", "H": "economic distress", "C": "connectivity"}
PULLS = {"1999-2009": "one pull", "2010-2020": "one pull", "1999-2009 + 2010-2020": "across pulls, lasting parts", "2011-2013": "one pull", "2017-2019": "one pull"}
report = []


def agree(name, new, old, limit):
    d = (new - old).abs().stack().dropna() if isinstance(new, pd.DataFrame) else (new - old).abs().dropna()
    assert len(d), f"{name}: nothing to compare"
    report.append(f"{name}: {len(d)} numbers, largest difference {d.max():.4f}")
    assert d.max() <= limit, f"{name}: {d.idxmax()} differs by {d.max():.4f}"


def merge(h, name, rows):
    """Add the rows to a file of out_h, putting a new file in place of the link so that the saved results stay as they are."""
    f = h / name
    old = pd.read_csv(f, dtype={k: str for k in ("cell", "bound", "index", "hidden", "fill")})
    assert set(rows.columns) <= set(old.columns), (name, set(rows.columns) - set(old.columns))
    f.unlink()
    pd.concat([old, rows]).to_csv(f, index=False)


def removed(w, a, b, parts):
    return 100 * (1 - w.loc[b, parts].sum() / w.loc[a, parts].sum())


def order(left):
    """Share of all lasting variance each block removes, first, last and averaged over every order (Shapley); no_rx is hardship
    entered last with prescribing left out, as in code/64. left maps each subset to its lasting variance."""
    share = {k: 100 * (1 - v / left["none"]) for k, v in left.items()}
    key = lambda s: "".join(b for b in "DPHC" if b in s) or "none"
    mean = lambda b: np.mean([share[key(p[: p.index(b) + 1])] - share[key(p[: p.index(b)])] for p in permutations("DPHC")])
    out = {(BLOCKS[b], "first"): share[b] for b in BLOCKS} | {(BLOCKS[b], "last"): share["DPHC"] - share[key(set(BLOCKS) - {b})] for b in BLOCKS}
    out |= {(BLOCKS[b], "shapley"): mean(b) for b in BLOCKS} | {("economic distress", "no_rx"): share["DHC"] - share["DC"], ("all", "all_four"): share["DPHC"]}
    return pd.Series(out)


def main(ref, h):
    ref, h = pathlib.Path(ref), pathlib.Path(h)
    n = ref / "no_value"
    f = pd.read_csv(n / "fits.csv", dtype={"hidden": str}).drop_duplicates(["panel", "hidden", "spec", "kind", "term"])
    v = f[f.kind == "variance"].pivot(index=["panel", "hidden", "spec"], columns="term", values="value")
    c = f[f.kind == "coefficient"].set_index(["panel", "hidden", "spec", "term"])[["value", "se"]].rename(columns={"value": "b"})
    one = lambda panel: v.xs(("none", panel), level=("hidden", "panel"))
    w, y = one("windows"), one("years")
    cells = ["1", "5", "9"]

    # ---- the paper's sequence of models, both panels
    old = pd.read_csv(h / "multilevel_us_variance.csv", dtype={"cell": str})
    rows = []
    for panel, x in (("windows", w), ("years", y)):
        for s in old[old.panel == panel].spec.unique():
            if s not in x.index:
                continue
            r = x.loc[s].rename(R)
            tot = x.loc[s, ["time"] + LAST + DEP].sum()
            pc = lambda *k: 100 * x.loc[s, list(k)].sum() / tot
            rows.append({"panel": panel, "cell": "none", "spec": s, "time": pc("time"), "lasting_place": pc(*LAST), "place_by_time": pc(*DEP), "state": pc("state"), "market": pc("market"), "county": pc("county"),
                         "state_time": pc("state_time"), "market_time": pc("market_time"), "county_time": pc("county_time"), "var_lasting": x.loc[s, LAST].sum(), "var_place_time": x.loc[s, DEP].sum(),
                         "var_time": r["time"], "st": r["st"], "market.1": r["market"], "fips": r["fips"], "st.tf": r["st:tf"], "market.tf": r["market:tf"], "fips.tf": r["fips:tf"]})
    k = old.set_index(["panel", "cell", "spec"])[["var_time", "st", "market.1", "fips", "st.tf", "market.tf", "fips.tf"]]
    k.columns = ["time"] + LAST + DEP
    agree("variances of the main models", v.rename_axis(["panel", "cell", "spec"])[k.columns].reindex(k.index), k, .003)
    merge(h, "multilevel_us_variance.csv", pd.DataFrame(rows))

    old = pd.read_csv(h / "multilevel_us_removed.csv", dtype={"cell": str})
    parts = {"lasting_place": LAST, "place_by_time": DEP, "county": ["county"], "state": ["state"], "market": ["market"], "county_time": ["county_time"], "state_time": ["state_time"], "market_time": ["market_time"]}
    rows = [{"panel": p, "cell": "none", "from": a, "to": b, **{k: removed(x, a, b, z) for k, z in parts.items()}}
            for p, x in (("windows", w), ("years", y)) for a, b in old[old.panel == p][["from", "to"]].drop_duplicates().itertuples(index=False) if a in x.index and b in x.index]
    merge(h, "multilevel_us_removed.csv", pd.DataFrame(rows))

    old = pd.read_csv(h / "multilevel_us_coefs.csv", dtype={"cell": str}).set_index(["panel", "cell", "spec", "term"])[["b", "se"]]
    new = c.rename_axis(["panel", "cell", "spec", "term"])
    agree("coefficients of the main models", new.reindex(old.index).dropna(), old, .002)
    keep = new.xs("none", level="cell", drop_level=False).reset_index()
    merge(h, "multilevel_us_coefs.csv", keep[keep.spec.isin(old.index.get_level_values("spec")) & keep.panel.isin(["windows", "years"])])

    # ---- hardship at the level of county, zone and state; and window by window
    old = pd.read_csv(h / "multilevel_us_split_levels.csv", dtype={"bound": str})
    z = c.loc["windows"].loc[pd.IndexSlice[:, ["levels_none", "levels_ctl"], ["d_county", "d_zone", "d_state"]], :].reset_index().rename(columns={"hidden": "bound"})
    z["controls"] = z.spec.str.replace("levels_", "")
    z = z.assign(panel="windows", era="all").drop(columns="spec")
    ix = ["bound", "controls", "term"]
    agree("hardship by level", z.set_index(ix)[["b", "se"]], old[(old.panel == "windows") & (old.era == "all")].set_index(ix)[["b", "se"]], .002)
    merge(h, "multilevel_us_split_levels.csv", z[z.bound == "none"])
    old = pd.read_csv(h / "multilevel_us_by_period.csv", dtype={"bound": str})
    z = c[c.index.get_level_values("panel").str.startswith("window1") | c.index.get_level_values("panel").str.startswith("window2")].reset_index()
    z = z[z.spec == "distress"].assign(window=lambda d: d.panel.str[6:].astype(int), level="fips").rename(columns={"hidden": "bound", "b": "distress"})[["bound", "window", "level", "distress", "se"]]
    ix = ["bound", "window"]
    agree("hardship by window", z.set_index(ix)[["distress", "se"]], old.drop_duplicates(ix).set_index(ix)[["distress", "se"]], .002)
    merge(h, "multilevel_us_by_period.csv", z[z.bound == "none"])

    # ---- the index of 2008-2012
    def index(hid):
        x, u, rows = v.loc["windows", hid], v.loc["years", hid], []
        for ix_, s, a, b in (("2000", "distress", "post_ctl", "post_distress"), ("2010", "distress10", "post_ctl10", "post_distress10")):
            term = "distress" if ix_ == "2000" else "distress10"
            rows.append(("windows", hid, ix_, "lasting differences between places", removed(x, "ctl", s, LAST), *c.loc[("windows", hid, s, term)]))
            rows += [("years", hid, ix_, f"{k} by year after arrival", removed(u, a, b, [k + "_time"]), *c.loc[("years", hid, b, term + ":post")]) for k in ("state", "market", "county")]
        return pd.DataFrame(rows, columns=["panel", "cell", "index", "part", "removed", "b", "se"])
    ix = ["panel", "cell", "index", "part"]
    old = pd.concat([pd.read_csv(h / g, dtype=str).query(f"panel == '{p}'") for g, p in (("index_2010_multilevel.csv", "windows"), ("ref_index_2010_multilevel.csv", "years"))])
    old = old.set_index(ix)[["b", "se"]].astype(float)
    agree("the index of 2008-2012", pd.concat([index(x) for x in cells]).set_index(ix)[["b", "se"]], old, .002)
    z = index("none")
    merge(h, "index_2010_multilevel.csv", z[z.panel == "windows"])
    merge(h, "ref_index_2010_multilevel.csv", z[z.panel == "years"])

    # ---- travel time to the border
    def border(hid):
        x = v.loc["windows", hid]
        rows = [(hid, s, lab, removed(x, "ctl", s, k), np.nan, np.nan) for s in ("border", "distress", "border_distress") for lab, k in (("lasting place", LAST), ("state", ["state"]), ("market", ["market"]), ("county", ["county"]))]
        rows += [(hid, "border", f"coefficient {t}", np.nan, *c.loc[("windows", hid, "border", t)]) for t in ("border", "border2")]
        return pd.DataFrame(rows, columns=["cell", "spec", "part", "removed", "b", "se"])
    ix = ["cell", "spec", "part"]
    old = pd.read_csv(h / "border_distance_multilevel.csv", dtype={"cell": str}).set_index(ix)
    z = pd.concat([border(x) for x in cells]).set_index(ix)
    agree("travel time to the border, coefficients", z[["b", "se"]], old[["b", "se"]], .002)
    whole = lambda d: d[d.index.get_level_values("part") == "lasting place"][["removed"]]      # the markets' variance is small, so its own % moves with the last digits
    agree("travel time to the border, % of the lasting variance removed", whole(z), whole(old), .5)
    merge(h, "border_distance_multilevel.csv", border("none"))

    # ---- the order of entry, with intervals from resampled states
    def entry(hid):
        x = v.loc["windows", hid]
        return order({s[2:]: x.loc[s, LAST].sum() for s in x.index if s.startswith("o_")})
    old = pd.read_csv(h / "ref_shapley_lasting.csv", dtype={"cell": str})
    long = old.melt(["cell", "block"], ["first", "last", "shapley", "no_rx"]).dropna().set_index(["cell", "block", "variable"]).value
    agree("order of entry, % of lasting variance", pd.concat({x: entry(x) for x in cells}).drop("all", level=1).rename_axis(long.index.names), long, .15)
    e = entry("none")
    wide = e.drop("all", level=0).unstack().rename_axis("block").reset_index().assign(cell="none", all_four=e["all", "all_four"])
    merge(h, "ref_shapley_lasting.csv", wide[old.columns])
    b = pd.read_csv(n / "subsets.csv").drop_duplicates(["draw", "spec"])
    b["left"] = b.county + b.state + b.market
    d = pd.DataFrame({r: order(dict(zip(g.spec.str[2:], g.left))) for r, g in b.groupby("draw")}).T
    assert (d.loc[0] - e.reindex(d.columns)).abs().max() < .1, "draw 0 is not the data"
    d[("prescribing less economic distress", "shapley")] = d["prescribing", "shapley"] - d["economic distress", "shapley"]
    q = d.drop(0).quantile([.025, .975]).T.set_axis(["lo", "hi"], axis=1).assign(value=d.loc[0], draws=len(d) - 1)
    q.rename_axis(["block", "entered"]).reset_index().to_csv(h / "no_value_shapley_intervals.csv", index=False)

    # ---- Census divisions
    div = lambda hid: v.loc[pd.IndexSlice[:, hid, ["base_div", "ctl_div", "post_ctl_div"]], list(R)].rename(columns=R).stack().rename("value").rename_axis(["panel", "cell", "spec", "term"]).reset_index()
    ix = ["panel", "cell", "spec", "term"]
    old = pd.read_csv(h / "ref_division_variance.csv", dtype={"cell": str}).set_index(ix).value
    agree("with Census divisions", pd.concat([div(x) for x in cells]).set_index(ix).value, old, .003)
    merge(h, "ref_division_variance.csv", div("none"))

    # ---- deaths summed over eleven years
    var, hard = [], []
    for pull, model in PULLS.items():
        p = pull.replace(" ", "")
        for hid in ["none", "1", "3", "5", "9"]:
            x = v.loc[p, hid]
            s = x.loc["base", LAST]
            var.append(dict(pull=pull, model=model, fill=hid, state=s.state, market=s.market, county=s.county, between=s.sum(), state_share=s.state / s.sum(), market_share=s.market / s.sum(), county_share=s.county / s.sum()))
            left = x[LAST].sum(axis=1)
            hard.append(dict(pull=pull, fill=hid, lasting_base=left["base"], lasting_ctl=left["ctl"], lasting_distress=left["distress"], controls_removed=1 - left["ctl"] / left["base"], distress_removed_after_controls=1 - left["distress"] / left["ctl"],
                             distress_share_of_lasting=(left["ctl"] - left["distress"]) / left["base"], distress_b=c.loc[(p, hid, "distress", "distress"), "b"], distress_se=c.loc[(p, hid, "distress", "distress"), "se"]))
    var, hard = pd.DataFrame(var).set_index(["pull", "fill"]), pd.DataFrame(hard).set_index(["pull", "fill"])
    old = pd.concat([pd.read_csv(ref / f"pooled/pooled_variance_{k}.csv", dtype={"fill": str}) for k in ("one", "two")]).drop_duplicates(["pull", "model", "fill"])
    old = old[old.model == old.pull.map(PULLS)].set_index(["pull", "fill"])
    k = ["state", "market", "county"]
    agree("eleven-year totals, variances", var[k], old[k], .003)
    oldh = pd.read_csv(ref / "pooled/pooled_hardship_share.csv", dtype={"fill": str}).set_index(["pull", "fill"])
    agree("eleven-year totals, hardship", hard[["distress_b", "distress_se"]], oldh[["distress_b", "distress_se"]], .002)
    hid = old.groupby("pull").hidden_share.first()
    var.xs("none", level="fill", drop_level=False).join(hid).reset_index().to_csv(h / "no_value_pooled_variance.csv", index=False)
    hard.xs("none", level="fill", drop_level=False).join(hid).reset_index().to_csv(h / "no_value_pooled_hardship.csv", index=False)

    # ---- maps of regions: how many random maps hold less of the variance
    m = pd.read_csv(n / "maps.csv").drop_duplicates("map").set_index("map")
    tot = m[["time", "county", "county_time", "state", "state_time", "market", "market_time"]].sum(axis=1)
    fam = {"market": "placebo", "sci10": "p10_", "sci22": "placebo", "sci50": "p50_"}
    rand = {p: m[m.index.str.fullmatch(p + r"\d+")] for p in ("placebo", "p10_", "p50_")}
    assert all(len(x) == 200 for x in rand.values()), {k: len(x) for k, x in rand.items()}
    rows = []
    for k, same in fam.items():
        rows.append(dict(map=k, regions=int(m.regions[k]), region_share=100 * m.market[k] / tot[k], by_window_share=100 * m.market_time[k] / tot[k], maps=200,
                         beaten=int((rand["placebo"].market < m.market[k]).sum()), beaten_by_window=int((rand["placebo"].market_time < m.market_time[k]).sum()),
                         same_size_beaten=int((rand[same].market < m.market[k]).sum()), same_size_beaten_by_window=int((rand[same].market_time < m.market_time[k]).sum()),
                         variance=m.market[k], random_median=rand["placebo"].market.median()))
    pd.DataFrame(rows).to_csv(h / "no_value_maps.csv", index=False)
    o = pd.read_csv(n / "outcomes.csv").drop_duplicates(["outcome", "map"]).set_index(["outcome", "map"]).market
    rows = []
    for oc in ("od", "alcohol", "suicide"):
        r = o[oc][o[oc].index.str.startswith("placebo")]
        assert len(r) == 200
        rows += [dict(outcome=oc, map=k, variance=o[oc, k], maps=200, below=(r < o[oc, k]).mean()) for k in fam]
    pd.DataFrame(rows).to_csv(h / "no_value_map_outcomes.csv", index=False)

    # ---- intervals from resampled states, for the seven windows
    b = pd.read_csv(n / "boot.csv").drop_duplicates(["draw", "spec"]).set_index(["draw", "spec"])
    x = lambda s, k: b.xs(s, level="spec")[k].sum(axis=1)
    tot, L = x("base", ["time"] + LAST + DEP), {s: x(s, LAST) for s in ("base", "ctl", "distress", "connect", "early", "all")}
    D = {s: x(s, DEP) for s in ("ctl_t", "distress_t", "connect_t", "both_t")}
    d = pd.DataFrame({"time": x("base", ["time"]) / tot, "lasting_place": L["base"] / tot, "place_by_time": x("base", DEP) / tot, **{k: x("base", [k]) / tot for k in LAST + DEP}, **{f"{k}_of_lasting": x("base", [k]) / L["base"] for k in LAST},
                      "controls_lasting": 1 - L["ctl"] / L["base"], **{f"{s}_lasting": 1 - L[s] / L["ctl"] for s in ("distress", "connect", "early", "all")}, "distress_of_all_lasting": (L["ctl"] - L["distress"]) / L["base"],
                      **{f"distress_of_all_at_{k}": (x("ctl", [k]) - x("distress", [k])) / L["base"] for k in LAST}, "distress_of_county": 1 - x("distress", ["county"]) / x("ctl", ["county"]),
                      **{f"{s}_place_time": 1 - D[s] / D["ctl_t"] for s in ("distress_t", "connect_t", "both_t")}}) * 100
    s = w.loc["base"]
    assert max(abs(d.loc[0, "lasting_place"] - 100 * s[LAST].sum() / s[["time"] + LAST + DEP].sum()), abs(d.loc[0, "distress_lasting"] - removed(w, "ctl", "distress", LAST))) < .05, "draw 0 is not the data"
    q = d.drop(0).quantile([.025, .975]).T.set_axis(["lo", "hi"], axis=1).assign(value=d.loc[0], draws=len(d) - 1)
    q.rename_axis("part").reset_index().to_csv(h / "no_value_boot.csv", index=False)

    # ---- the change at arrival in data sets without a change
    z = pd.read_csv(n / "null.csv").drop_duplicates(["world", "spec", "term"])
    z = z.groupby(["spec", "term"]).b.agg(worlds="size", mean="mean", q05=lambda s: s.quantile(.05), q95=lambda s: s.quantile(.95)).reset_index()
    z["observed"] = [c.loc[("years", "none", r.spec, r.term), "b"] for r in z.itertuples()]
    k = pd.read_csv(n / "seen.csv").drop_duplicates(["world", "spec", "term"]).groupby(["spec", "term"]).b.agg(["size", "mean"])      # the same data sets with every count seen
    assert (k["size"] == z.worlds.iloc[0]).all()
    z["seen"] = [k["mean"][r.spec, r.term] for r in z.itertuples()]
    z.to_csv(h / "no_value_null.csv", index=False)
    print("\n".join(report))
    print(f"draws: {int(q.draws.iloc[0])} for the shares, {b.index.get_level_values('draw').nunique() - 1} refitted; data sets without a change: {z.worlds.min()}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
